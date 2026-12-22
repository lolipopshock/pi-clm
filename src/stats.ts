/**
 * Prefix-reuse records (`"stats": "on"` in the settings file, or `PI_CLM_STATS=on`): one small
 * `pi-clm-stats` session entry per model reply with the prompt prefix its request reused from
 * earlier requests of the session, and the request's latency. Off by default; when off, no hook is registered.
 *
 * Only this is recorded, because only this needs the payload as sent, which the session file
 * does not store. Everything else a run's cost needs (token counts, the server's cached tokens,
 * Pi's compactions, how the run ended) Pi keeps in the session file already, and
 * `docs/examples/clm_stats.py` reads it there and computes the cost after the run.
 *
 * The prefix match: each payload is split into prompt units (tool definitions and system fields
 * outside the messages, then one unit per message, each keyed by a hash of its JSON) and matched
 * against a trie of earlier requests. Token weights come from the provider's prompt count P: a
 * request's matched path weighs what earlier requests were charged for it (`reusedTokens`,
 * clamped to P), and its new nodes share P − reusedTokens in proportion to their serialized
 * length, so an append-only turn reuses exactly the previous prompt. Each entry carries the
 * trie nodes it added (`prefixOf`, `reusedUnits`, `newUnits`), so the trie is rebuilt from the
 * branch on resume.
 *
 * Accounting only: nothing here changes a request or anything the model sees.
 */

import { createHash } from "node:crypto";

import { promptTokens } from "./usage.ts";

export const STATS_ENTRY = "pi-clm-stats";

/** Version of the entries written now. Version 1 (also usage copies, compactions, ends) is read on restore. */
export const STATS_ENTRY_VERSION = 2;

/** `PI_CLM_STATS`: 1 / true / on / yes turns recording on; anything else (or unset) leaves it off. */
export function statsEnabledFromEnv(env: NodeJS.ProcessEnv = process.env): boolean {
	const raw = env.PI_CLM_STATS?.trim().toLowerCase();
	return raw === "1" || raw === "true" || raw === "on" || raw === "yes";
}

/** A reply whose response reported a prompt size, and the prefix its request reused. */
export interface RequestStatsEntry {
	v: 2;
	kind: "request";
	/** The reply's own `timestamp`, which ties the entry to its assistant message in the session. */
	replyAt?: number;
	/** From handing the payload to the provider (before_provider_request) to the end of the reply, ms. */
	latencyMs?: number;
	/** Prompt tokens of the longest prefix of units shared with an earlier request (≤ the prompt). */
	reusedTokens: number;
	/** Trie rebuild: units matched, the request (1-based) they came from, and the new units' keys and weights. */
	reusedUnits: number;
	prefixOf: number | null;
	newUnits: [string, number][];
}

/** A reply that reported no prompt size (provider error, abort, context-length error). */
export interface NoUsageStatsEntry {
	v: 2;
	kind: "no-usage";
	replyAt?: number;
	latencyMs?: number;
}

export type StatsEntry = RequestStatsEntry | NoUsageStatsEntry;

export function isStatsEntry(value: unknown): value is StatsEntry {
	if (!value || typeof value !== "object") return false;
	const entry = value as Partial<StatsEntry>;
	return entry.v === STATS_ENTRY_VERSION && (entry.kind === "request" || entry.kind === "no-usage");
}

export interface ResponseUsage {
	input?: number;
	output?: number;
	cacheRead?: number;
	cacheWrite?: number;
	totalTokens?: number;
}

interface TrieNode {
	children: Map<string, TrieNode>;
	/** Token weight of the unit that ends at this node, for this exact path. */
	weight: number;
	/** A request whose prompt contains the path to this node as its leading units. */
	request: number;
}

function unitKey(value: unknown): { key: string; size: number } {
	const text = JSON.stringify(value) ?? "";
	return { key: createHash("sha256").update(text).digest("hex").slice(0, 24), size: Math.max(1, text.length) };
}

const HEADER_FIELDS = [
	"system",
	"instructions",
	"systemInstruction",
	"system_instruction",
	"tools",
	"tool_config",
	"toolConfig",
] as const;
const MESSAGE_FIELDS = ["messages", "input", "contents"] as const;
const OUTPUT_CAP_FIELDS = new Set(["max_tokens", "max_completion_tokens", "max_output_tokens", "maxTokens"]);
const OPENAI_RESPONSES_MIN_OUTPUT_TOKENS = 16;

const WARM_CAP_CONTAINERS: readonly [string, readonly string[]][] = [
	["options", ["maxTokens"]],
	["inferenceConfig", ["maxTokens"]],
	["generationConfig", ["maxOutputTokens", "max_output_tokens"]],
	["generation_config", ["max_output_tokens", "maxOutputTokens"]],
	["config", ["maxOutputTokens"]],
];

/**
 * True when a provider request payload carries a CacheWarmer minimum output cap across Pi's
 * provider adapters (`maxTokens: 1`, which OpenAI / Azure Responses normalize to `16`).
 */
export function hasWarmOutputCap(payload: unknown): boolean {
	if (!payload || typeof payload !== "object") return false;
	const record = payload as Record<string, unknown>;
	if (
		record.max_tokens === 1 ||
		record.max_completion_tokens === 1 ||
		record.maxTokens === 1 ||
		record.max_output_tokens === 1 ||
		record.max_output_tokens === OPENAI_RESPONSES_MIN_OUTPUT_TOKENS
	) {
		return true;
	}
	return WARM_CAP_CONTAINERS.some(([containerKey, fieldKeys]) => {
		const nested = record[containerKey];
		if (!nested || typeof nested !== "object") return false;
		const nestedRecord = nested as Record<string, unknown>;
		return fieldKeys.some((fieldKey) => nestedRecord[fieldKey] === 1);
	});
}

/**
 * Stable fingerprint of a provider request's prompt content (system, tools, messages),
 * ignoring output-token caps so a CacheWarmer 1-token replay matches the exact real request
 * it is warming while never colliding with a newer turn's prompt.
 */
export function promptFingerprint(payload: unknown): string {
	if (!payload || typeof payload !== "object") return promptUnits(payload).keys.join("\0");
	const record = payload as Record<string, unknown>;
	if (record.context && typeof record.context === "object" && !Array.isArray(record.context)) {
		const ctx = record.context as Record<string, unknown>;
		const ctxUnits = promptUnits(ctx).keys;
		const sys = typeof ctx.systemPrompt === "string"
			? createHash("sha256").update(ctx.systemPrompt).digest("hex").slice(0, 24)
			: "";
		return `ctx:${sys}\0${ctxUnits.join("\0")}`;
	}
	if (MESSAGE_FIELDS.some((field) => Array.isArray(record[field]))) {
		return promptUnits(record).keys.join("\0");
	}
	const stripped: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(record)) {
		if (OUTPUT_CAP_FIELDS.has(key)) continue;
		if (key === "options" && value && typeof value === "object" && !Array.isArray(value)) {
			const { maxTokens: _ignored, ...rest } = value as Record<string, unknown>;
			stripped[key] = rest;
		} else {
			stripped[key] = value;
		}
	}
	return promptUnits(stripped).keys.join("\0");
}

/**
 * Prompt units of a provider payload, in prompt order: one unit for everything rendered
 * before the conversation (system fields and tool definitions, when present outside the
 * messages), then one per message. A payload without a recognised message list is one unit.
 */
export function promptUnits(payload: unknown): { keys: string[]; sizes: number[] } {
	const keys: string[] = [];
	const sizes: number[] = [];
	const add = (value: unknown) => {
		const unit = unitKey(value);
		keys.push(unit.key);
		sizes.push(unit.size);
	};
	if (!payload || typeof payload !== "object") {
		add(payload);
		return { keys, sizes };
	}
	const record = payload as Record<string, unknown>;
	const messagesField = MESSAGE_FIELDS.find((field) => Array.isArray(record[field]));
	if (!messagesField) {
		add(payload);
		return { keys, sizes };
	}
	const header = Object.fromEntries(HEADER_FIELDS.filter((field) => record[field] !== undefined).map((field) => [field, record[field]]));
	if (Object.keys(header).length > 0) add(header);
	for (const message of record[messagesField] as unknown[]) add(message);
	return { keys, sizes };
}

/** Live recorder of one session branch; see the module comment. */
export class StatsRecorder {
	private root: TrieNode = { children: new Map(), weight: 0, request: 0 };
	private unitsByRequest = new Map<number, string[]>();
	private pending: { keys: string[]; sizes: number[]; sentAtMs: number } | undefined;
	/** Requests with usage on the branch (the trie's request numbers). */
	private calls = 0;

	reset(): void {
		this.root = { children: new Map(), weight: 0, request: 0 };
		this.unitsByRequest.clear();
		this.pending = undefined;
		this.calls = 0;
	}

	/**
	 * Rebuild the trie from the branch's `pi-clm-stats` entries, in order. Version 1 entries
	 * count too: their request numbers also counted compactions with usage.
	 */
	restore(branch: readonly { type?: string; customType?: string; data?: unknown }[]): void {
		this.reset();
		for (const item of branch) {
			if (item.type !== "custom" || item.customType !== STATS_ENTRY || !item.data || typeof item.data !== "object") continue;
			const entry = item.data as { v?: number; kind?: string; promptTokens?: number; reusedUnits?: number; prefixOf?: number | null; newUnits?: [string, number][] };
			if ((entry.v !== 1 && entry.v !== STATS_ENTRY_VERSION) || !entry.kind) continue;
			if (entry.kind === "request" && typeof entry.reusedUnits === "number" && Array.isArray(entry.newUnits)) {
				this.addRestored(entry.reusedUnits, entry.prefixOf ?? null, entry.newUnits);
			} else if (entry.v === 1 && entry.kind === "compaction" && (entry.promptTokens ?? 0) > 0) {
				this.calls += 1;
			}
		}
	}

	private addRestored(reusedUnits: number, prefixOf: number | null, newUnits: readonly [string, number][]): void {
		const request = ++this.calls;
		const base = prefixOf ? (this.unitsByRequest.get(prefixOf) ?? []).slice(0, reusedUnits) : [];
		if (base.length !== reusedUnits) return; // prefix source missing: drop that reuse history
		let node = this.root;
		for (const key of base) node = node.children.get(key) ?? node;
		for (const [key, weight] of newUnits) node = this.child(node, key, weight, request);
		this.unitsByRequest.set(request, [...base, ...newUnits.map(([key]) => key)]);
	}

	/** Remember the payload of the request about to be sent. */
	observeRequest(payload: unknown, nowMs: number): void {
		this.pending = { ...promptUnits(payload), sentAtMs: nowMs };
	}

	/** The reply to the pending request ended: the entry to append. */
	observeResponse(usage: ResponseUsage | undefined, replyAt: number | undefined, nowMs: number): RequestStatsEntry | NoUsageStatsEntry {
		const pending = this.pending;
		this.pending = undefined;
		const at = {
			...(typeof replyAt === "number" && Number.isFinite(replyAt) ? { replyAt } : {}),
			...(pending ? { latencyMs: Math.max(0, nowMs - pending.sentAtMs) } : {}),
		};
		const prompt = promptTokens(usage);
		if (!pending || prompt <= 0) return { v: 2, kind: "no-usage", ...at };

		// Prefix match: walk the trie; matched nodes carry their weights.
		let node = this.root;
		let matchedUnits = 0;
		let matchedTokens = 0;
		for (const key of pending.keys) {
			const next = node.children.get(key);
			if (!next) break;
			node = next;
			matchedUnits += 1;
			matchedTokens += next.weight;
		}
		const prefixOf = node.request;
		const reused = Math.min(matchedTokens, prompt);
		const fresh = prompt - reused;
		// New nodes share the newly prefilled tokens in proportion to their serialized size.
		const newKeys = pending.keys.slice(matchedUnits);
		const newSizes = pending.sizes.slice(matchedUnits);
		const sizeTotal = newSizes.reduce((sum, size) => sum + size, 0);
		const request = ++this.calls;
		const newUnits: [string, number][] = [];
		let assigned = 0;
		newKeys.forEach((key, index) => {
			const weight = index === newKeys.length - 1 ? fresh - assigned : Math.round((fresh * newSizes[index]!) / sizeTotal);
			assigned += weight;
			node = this.child(node, key, weight, request);
			newUnits.push([key, weight]);
		});
		this.unitsByRequest.set(request, [...pending.keys]);
		return {
			v: 2,
			kind: "request",
			...at,
			reusedTokens: reused,
			reusedUnits: matchedUnits,
			prefixOf: matchedUnits > 0 ? prefixOf : null,
			newUnits,
		};
	}

	private child(node: TrieNode, key: string, weight: number, request: number): TrieNode {
		let next = node.children.get(key);
		if (!next) {
			next = { children: new Map(), weight, request };
			node.children.set(key, next);
		}
		return next;
	}
}
