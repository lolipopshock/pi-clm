/**
 * Accounting records: one small `pi-clm-stats` session entry per provider request, per Pi
 * native compaction and per end of a run, appended as it happens so a killed run keeps what
 * it recorded. Off unless `PI_CLM_STATS=on`; when off, no hook is registered.
 *
 * An entry holds only what cannot be rebuilt from the session file afterwards. Cost (prefix-
 * reuse FLOPs from either reuse source), the per-trajectory stats file and RL advantages are
 * computed after the run by `docs/examples/clm_stats.py` and `docs/examples/rl_advantage.py`.
 *
 * The one number that has to be computed live is the prefix match: the session file does not
 * store the payload actually sent, so the leading prompt units (tool definitions and system
 * fields, then each message) are hashed here and matched against a trie of earlier requests.
 * Each request entry carries the trie nodes it added (`prefixOf`, `reusedUnits`, `newUnits`),
 * so the trie is rebuilt from the branch on resume.
 *
 * Prefix-match token weights. P_t is the provider's prompt count. Weights live on the trie of
 * unit paths: a request's matched path weighs what earlier requests were charged for it
 * (`reusedTokens`, clamped to P_t), and the new nodes share P_t − reusedTokens in proportion to
 * their serialized length, so an append-only turn reuses exactly the previous prompt.
 *
 * Accounting only: nothing here changes a request or anything the model sees.
 */

import { createHash } from "node:crypto";

import { promptTokens } from "./usage.ts";

export const STATS_ENTRY = "pi-clm-stats";
/** Entries of the earlier, self-contained FLOPs meter; still read on resume. */
export const LEGACY_FLOPS_ENTRY = "pi-clm-flops";

/** `PI_CLM_STATS`: 1 / true / on / yes turns recording on; anything else (or unset) leaves it off. */
export function statsEnabledFromEnv(env: NodeJS.ProcessEnv = process.env): boolean {
	const raw = env.PI_CLM_STATS?.trim().toLowerCase();
	return raw === "1" || raw === "true" || raw === "on" || raw === "yes";
}

/** Reminders and guard withholdings since the previous response, attached to its entry. */
interface ContextEvents {
	/** Reminder tiers that fired before this request was sent, by label (`75%`, `budget-reserve`). */
	reminders?: string[];
	/** Context passes before this request on which the overflow guard withheld results. */
	guardWithheld?: number;
}

/** A provider request whose response reported a prompt size. */
export interface RequestStatsEntry extends ContextEvents {
	v: 1;
	kind: "request";
	/** When the payload was handed to the provider (before_provider_request), ISO. */
	sentAt?: string;
	/** sentAt to the end of the response (message_end), ms. */
	latencyMs?: number;
	model?: string;
	/** Prompt tokens, input + cache read + cache write (Pi usage). */
	promptTokens: number;
	outputTokens: number;
	/** The server's cached-token count (`usage.cacheRead`); null when the response carried none. */
	cachedTokens: number | null;
	/** Prompt tokens of the longest prefix of units shared with an earlier request (≤ promptTokens). */
	reusedTokens: number;
	/** Trie rebuild: units matched, the request (1-based counted model call) they came from, and the new units' keys and weights. */
	reusedUnits: number;
	prefixOf: number | null;
	newUnits: [string, number][];
}

/** A response that reported no prompt size (provider error, abort, context-length error). */
export interface NoUsageStatsEntry extends ContextEvents {
	v: 1;
	kind: "no-usage";
	sentAt?: string;
	latencyMs?: number;
	model?: string;
}

/** A Pi native compaction; its summarization call never passes through the request hooks. */
export interface CompactionStatsEntry {
	v: 1;
	kind: "compaction";
	/** `threshold`, `overflow` or `manual`. */
	reason?: string;
	model?: string;
	/** 0 when Pi reported no usage for it. */
	promptTokens: number;
	outputTokens: number;
	cachedTokens: number | null;
}

/**
 * End of a run (`agent_end`) or of the session process (`session_shutdown`). Reminders and
 * guard withholdings of a context pass whose request was never answered are attached here.
 */
export interface EndStatsEntry extends ContextEvents {
	v: 1;
	kind: "end";
	reason: "agent_end" | "session_shutdown";
	/** `provider/id`. */
	model?: string;
	/** Enforced context budget (CLM mode) and the model's context window, when known. */
	budget?: number;
	contextWindow?: number;
	/** Largest request prompt on this branch so far. */
	peakPromptTokens?: number;
}

export type StatsEntry = RequestStatsEntry | NoUsageStatsEntry | CompactionStatsEntry | EndStatsEntry;

export function isStatsEntry(value: unknown): value is StatsEntry {
	if (!value || typeof value !== "object") return false;
	const entry = value as Partial<StatsEntry>;
	return entry.v === 1 && (entry.kind === "request" || entry.kind === "no-usage" || entry.kind === "compaction" || entry.kind === "end");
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

const HEADER_FIELDS = ["system", "instructions", "systemInstruction", "tools", "tool_config", "toolConfig"] as const;
const MESSAGE_FIELDS = ["messages", "input", "contents"] as const;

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

function cachedCount(usage: ResponseUsage | undefined): number | null {
	return typeof usage?.cacheRead === "number" && Number.isFinite(usage.cacheRead) ? usage.cacheRead : null;
}

/** Live recorder of one session branch; see the module comment. */
export class StatsRecorder {
	private root: TrieNode = { children: new Map(), weight: 0, request: 0 };
	private unitsByRequest = new Map<number, string[]>();
	private pending: { keys: string[]; sizes: number[]; sentAtMs: number } | undefined;
	private events: { reminders: string[]; guard: number } = { reminders: [], guard: 0 };
	/** Counted model calls on the branch: requests with usage and compactions with usage. */
	private calls = 0;
	private peak: number | undefined;
	/** Entries on the branch (restored or recorded). */
	entries = 0;

	reset(): void {
		this.root = { children: new Map(), weight: 0, request: 0 };
		this.unitsByRequest.clear();
		this.pending = undefined;
		this.events = { reminders: [], guard: 0 };
		this.calls = 0;
		this.peak = undefined;
		this.entries = 0;
	}

	/** Rebuild from the branch's `pi-clm-stats` entries (and legacy `pi-clm-flops` records), in order. */
	restore(branch: readonly { type?: string; customType?: string; data?: unknown }[]): void {
		this.reset();
		for (const item of branch) {
			if (item.type !== "custom") continue;
			if (item.customType === STATS_ENTRY && isStatsEntry(item.data)) {
				const entry = item.data;
				this.entries += 1;
				if (entry.kind === "request") this.addRestored(entry.promptTokens, entry.reusedUnits, entry.prefixOf, entry.newUnits);
				else if (entry.kind === "compaction" && entry.promptTokens > 0) this.calls += 1;
			} else if (item.customType === LEGACY_FLOPS_ENTRY && item.data && typeof item.data === "object") {
				const record = item.data as { kind?: string; withoutUsage?: boolean; promptTokens?: number; reusedUnits?: number; prefixOf?: number | null; newUnits?: [string, number][] };
				if (typeof record.promptTokens !== "number") continue;
				this.entries += 1;
				if (record.kind === "compaction") {
					if (!record.withoutUsage) this.calls += 1;
				} else if (Array.isArray(record.newUnits)) {
					this.addRestored(record.promptTokens, record.reusedUnits ?? 0, record.prefixOf ?? null, record.newUnits);
				}
			}
		}
	}

	private addRestored(prompt: number, reusedUnits: number, prefixOf: number | null, newUnits: readonly [string, number][]): void {
		const request = ++this.calls;
		this.peak = Math.max(this.peak ?? 0, prompt);
		let base = prefixOf ? (this.unitsByRequest.get(prefixOf) ?? []).slice(0, reusedUnits) : [];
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

	noteReminder(label: string): void {
		this.events.reminders.push(label);
	}

	noteGuardWithheld(): void {
		this.events.guard += 1;
	}

	/** The response to the pending request ended: the entry to append. */
	observeResponse(usage: ResponseUsage | undefined, model: string | undefined, nowMs: number): RequestStatsEntry | NoUsageStatsEntry {
		const pending = this.pending;
		this.pending = undefined;
		const timing = pending ? { sentAt: new Date(pending.sentAtMs).toISOString(), latencyMs: Math.max(0, nowMs - pending.sentAtMs) } : {};
		const events = this.takeEvents();
		this.entries += 1;
		const prompt = promptTokens(usage);
		if (!pending || prompt <= 0) return { v: 1, kind: "no-usage", ...timing, ...(model ? { model } : {}), ...events };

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
		this.peak = Math.max(this.peak ?? 0, prompt);
		return {
			v: 1,
			kind: "request",
			...timing,
			...(model ? { model } : {}),
			promptTokens: prompt,
			outputTokens: Math.max(0, usage?.output ?? 0),
			cachedTokens: cachedCount(usage),
			reusedTokens: reused,
			reusedUnits: matchedUnits,
			prefixOf: matchedUnits > 0 ? prefixOf : null,
			newUnits,
			...events,
		};
	}

	/** A native compaction with the usage Pi reported for its summarization call (if any). */
	observeCompaction(usage: ResponseUsage | undefined, details: { reason?: string; model?: string }): CompactionStatsEntry {
		const prompt = promptTokens(usage);
		if (prompt > 0) this.calls += 1;
		this.entries += 1;
		return {
			v: 1,
			kind: "compaction",
			...(details.reason ? { reason: details.reason } : {}),
			...(details.model ? { model: details.model } : {}),
			promptTokens: Math.max(0, prompt),
			outputTokens: prompt > 0 ? Math.max(0, usage?.output ?? 0) : 0,
			cachedTokens: prompt > 0 ? cachedCount(usage) : null,
		};
	}

	end(reason: EndStatsEntry["reason"], info: { model?: string; budget?: number; contextWindow?: number }): EndStatsEntry {
		const events = this.takeEvents();
		this.entries += 1;
		return {
			v: 1,
			kind: "end",
			reason,
			...(info.model ? { model: info.model } : {}),
			...(info.budget !== undefined ? { budget: info.budget } : {}),
			...(info.contextWindow !== undefined ? { contextWindow: info.contextWindow } : {}),
			...(this.peak !== undefined ? { peakPromptTokens: this.peak } : {}),
			...events,
		};
	}

	/** Reminders and guard withholdings since the last entry, cleared. */
	private takeEvents(): ContextEvents {
		const events: ContextEvents = {};
		if (this.events.reminders.length > 0) events.reminders = [...this.events.reminders];
		if (this.events.guard > 0) events.guardWithheld = this.events.guard;
		this.events = { reminders: [], guard: 0 };
		return events;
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
