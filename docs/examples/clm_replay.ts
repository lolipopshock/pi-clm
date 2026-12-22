/**
 * Rebuild, from a Pi session file alone, every request pi-clm sent, and the reused prefix of
 * each (the measure the live stats recorder takes), to check whether the trace is enough.
 *
 * Kept for backward compatibility: sessions run before the `"stats": "on"` option existed, or
 * without it. New runs should turn the option on, and `clm_stats.py` then reads the reused
 * prefix from pi-clm's records. This script may be removed in a future release.
 *
 *   node --import tsx docs/examples/clm_replay.ts <session.jsonl> [--cap <chars>|off] [--header-tokens <n>] > replay.jsonl
 *
 * One JSON line per model request on the session's current branch (one per assistant message,
 * in order), and one per Pi compaction (its summary call, from the compaction entry's usage).
 *
 * What is rebuilt, with pi-clm's own code: Pi's context at the request (buildSessionContext),
 * the projection checkpoint in effect (reconstructLiveContextState + applyProjection), the
 * visible-message filter, the observation cap, and anchored `live-context-notices` entries
 * emitted before prior replies of the active revision. What is not: the system prompt and tool
 * definitions (one constant unit, as they normally do not change in a session; its size is
 * estimated from the first request, or given with --header-tokens), unanchored per-request
 * trailing notices that did not precede an earlier reply, managed continuity (reported as
 * `continuity` when annotations were active), and the rarer recoveries pi-clm makes on resume
 * (a request whose checkpoint the replay cannot apply is reported as `projection: "invalid"`,
 * its numbers not exact).
 *
 * Failed replies: Pi drops a failed reply from its live conversation when it retries it, but
 * keeps it in the session file, so the replay leaves out a failed reply followed by another
 * reply. After a resume they are back in Pi's conversation and pi-clm recovers its checkpoint by
 * dropping the ones its source lacked, or by placing it at the edit's boundary in time (as its
 * context hook does): those requests are reported as `projection: "resumed"`, with `unverified`
 * when pi-clm could not prove the placement (another extension's messages, or a session file
 * that lost entries: it said so in the session at the time).
 *
 * Per message, `messages` holds a content key: sha256 of JSON [role, text] (first 16 hex),
 * where role is the LLM role (user, assistant, toolResult) and text joins the message's text
 * parts (whitespace-only ones skipped, as Pi does not send them), tool calls as
 * `name(JSON.stringify(arguments))`, in order, with "\n". The same key
 * can be computed from a provider payload to compare rebuilt and sent requests.
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { buildSessionContext, convertToLlm, migrateSessionEntries, parseSessionEntries, type SessionEntry } from "@earendil-works/pi-coding-agent";

import { activeContinuityAnnotations, reconstructLiveContextAnnotations } from "../../src/continuity.ts";
import { reconstructAnchoredNotices, weaveAnchoredNotices } from "../../src/notice-anchors.ts";
import { capObservations, resolveObservationCap } from "../../src/observation.ts";
import { selectContextVisibleMessages } from "../../src/policy.ts";
import { applyProjection, recoverProjectionAtEditBoundary, recoverProjectionFromRetryErrors, type ProjectionCheckpoint } from "../../src/projection.ts";
import { canonicalMessage } from "../../src/context-document.ts";
import { CLM_SETTINGS_ENTRY } from "../../src/settings.ts";
import { reconstructLiveContextHistory, reconstructLiveContextState } from "../../src/state.ts";
import type { LiveContextMessage } from "../../src/types.ts";

/** Entries of pi-clm's former live recorder; read only to compare with it. */
const STATS_ENTRY = "pi-clm-stats";

interface TrieNode {
	children: Map<string, TrieNode>;
	/** Token weight of the unit that ends at this node, for this exact path. */
	weight: number;
	/** The model call whose prompt first had the path to this node as its leading units. */
	request: number;
}

function unitKey(value: unknown): { key: string; size: number } {
	const text = JSON.stringify(value) ?? "";
	return { key: createHash("sha256").update(text).digest("hex").slice(0, 24), size: Math.max(1, text.length) };
}

/**
 * Longest reused prefix, by prompt units: the system-and-tools unit, then one unit per message.
 * A request's prompt tokens are split over its new units by serialized size, fixing each unit's
 * weight where it first appears on a path; the reused tokens of a request are the weights of
 * its leading units that also led an earlier request. Same method as pi-clm's former recorder.
 */
class PrefixTrie {
	private root: TrieNode = { children: new Map(), weight: 0, request: 0 };
	private calls = 0;

	/** A model call that did not go through the trie (Pi's compaction summary): count it only. */
	skipCall(): void {
		this.calls += 1;
	}

	add(keyed: { key: string; size: number }[], prompt: number): { reusedTokens: number; reusedUnits: number; prefixOf: number | null } {
		let node = this.root;
		let matched = 0;
		let reused = 0;
		for (const { key } of keyed) {
			const next = node.children.get(key);
			if (!next) break;
			node = next;
			matched += 1;
			reused += next.weight;
		}
		const prefixOf = node.request || null;
		const reusedTokens = Math.min(reused, prompt);
		const fresh = prompt - reusedTokens;
		const rest = keyed.slice(matched);
		const total = rest.reduce((sum, unit) => sum + unit.size, 0);
		const request = ++this.calls;
		let assigned = 0;
		rest.forEach((unit, index) => {
			const weight = index === rest.length - 1 ? fresh - assigned : Math.round((fresh * unit.size) / total);
			assigned += weight;
			const next: TrieNode = { children: new Map(), weight, request };
			node.children.set(unit.key, next);
			node = next;
		});
		return { reusedTokens, reusedUnits: matched, prefixOf };
	}
}

/**
 * The system prompt and tool definitions are not in the session file. They lead every request,
 * so they are one constant unit, and its token weight matters: a request that shares nothing
 * else with an earlier one (the first after an accepted edit) still reuses it. The recorder
 * splits a request's new tokens across its new units by serialized size, so the unit gets a
 * placeholder whose size yields `tokens` of the first counted request's `prompt` tokens, beside
 * messages of `messageChars` serialized characters.
 */
function headerUnit(tokens: number, prompt: number, messageChars: number): { system: string } {
	const header = Math.max(0, Math.min(tokens, prompt - 1));
	const size = header <= 0 ? 1 : Math.max(1, Math.round((header * messageChars) / (prompt - header)));
	return { system: "s".repeat(Math.max(1, size - 13)) }; // 13 = JSON overhead of {"system":""}
}

function usage(value: unknown): { input: number; output: number; cacheRead: number; cacheWrite: number } | undefined {
	if (!value || typeof value !== "object") return undefined;
	const u = value as Record<string, unknown>;
	const n = (key: string) => (typeof u[key] === "number" ? (u[key] as number) : 0);
	return { input: n("input"), output: n("output"), cacheRead: n("cacheRead"), cacheWrite: n("cacheWrite") };
}

export function contentKey(message: { role: string; content?: unknown }): string {
	const parts: string[] = [];
	const content = message.content;
	if (typeof content === "string") parts.push(content);
	else if (Array.isArray(content)) {
		for (const part of content as Record<string, unknown>[]) {
			// Whitespace-only text (a "\n\n" before a tool call) is in the session but not sent.
			if (part?.type === "text" && typeof part.text === "string") {
				if (part.text.trim() !== "") parts.push(part.text);
			}
			else if (part?.type === "toolCall") parts.push(`${String(part.name)}(${JSON.stringify(part.arguments ?? {})})`);
		}
	}
	return createHash("sha256").update(JSON.stringify([message.role, parts.join("\n")])).digest("hex").slice(0, 16);
}

/** The session's current branch: from the last entry back to the root. */
function currentBranch(entries: SessionEntry[]): SessionEntry[] {
	const byId = new Map(entries.map((entry) => [entry.id, entry]));
	const path: SessionEntry[] = [];
	for (let entry = entries.at(-1); entry; entry = entry.parentId ? byId.get(entry.parentId) : undefined) path.push(entry);
	return path.reverse();
}

function capFromSession(entries: SessionEntry[], fallback: number | undefined): number | undefined {
	for (let i = entries.length - 1; i >= 0; i--) {
		const entry = entries[i] as { type: string; customType?: string; data?: { overrides?: { cap?: number | null } } };
		if (entry.type === "custom" && entry.customType === CLM_SETTINGS_ENTRY && entry.data?.overrides && "cap" in entry.data.overrides) {
			return entry.data.overrides.cap ?? undefined;
		}
	}
	return fallback;
}

/**
 * Per message object: its LLM form, prompt unit and content key. Pi's session context hands
 * back the same object for a stored message on every request, so each message is serialized
 * and hashed once, and a replay takes time in proportion to the session file, not to the sum of
 * all its requests. Messages built per request (custom messages, capped tool results) miss.
 */
interface Converted {
	llm: unknown;
	unit: { key: string; size: number };
	content: string;
}
const convertedCache = new WeakMap<object, Converted | null>();
function convertedMessage(message: LiveContextMessage): Converted | undefined {
	const cached = convertedCache.get(message);
	if (cached !== undefined) return cached ?? undefined;
	const llm = convertToLlm([message as unknown as AgentMessage])[0];
	const result = llm === undefined ? null : { llm, unit: unitKey(llm), content: contentKey(llm as { role: string; content?: unknown }) };
	convertedCache.set(message, result);
	return result ?? undefined;
}

/** Canonical hash per message object, for re-checking a checkpoint's source prefix cheaply. */
const fingerprintCache = new WeakMap<object, string>();
function fingerprint(message: LiveContextMessage): string {
	let value = fingerprintCache.get(message);
	if (value === undefined) {
		value = createHash("sha256").update(canonicalMessage(message)).digest("hex");
		fingerprintCache.set(message, value);
	}
	return value;
}

/** How a checkpoint was applied the last time: on which conversation, from which message on. */
interface Placement {
	variant: number;
	/** Messages before the suffix, with their fingerprints: the same prefix places the same way. */
	prefix: string[];
	projection: "applied" | "resumed";
	unverified?: string;
}
const placements = new WeakMap<ProjectionCheckpoint, Placement>();

/**
 * The checkpoint applied to the conversation of a request, as pi-clm's context hook applies
 * it: directly to the conversation as Pi held it (`variants`, most likely first), else, after a
 * resume, through pi-clm's recoveries on the file's conversation (the last variant). Remembered
 * per checkpoint, so later requests with the same prefix need no digest or search.
 */
function place(
	variants: LiveContextMessage[][],
	checkpoint: ProjectionCheckpoint,
	history: () => ProjectionCheckpoint[],
	lostHistory: boolean,
): { projection: string; messages?: LiveContextMessage[]; unverified?: string } {
	const known = placements.get(checkpoint);
	if (known) {
		const raw = variants[known.variant]!;
		if (raw.length >= known.prefix.length && known.prefix.every((value, i) => fingerprint(raw[i]!) === value)) {
			return {
				projection: known.projection,
				messages: [...checkpoint.projectedMessages, ...raw.slice(known.prefix.length)],
				...(known.unverified ? { unverified: known.unverified } : {}),
			};
		}
	}
	const remember = (variant: number, raw: LiveContextMessage[], suffix: LiveContextMessage[], projection: Placement["projection"], unverified?: string) => {
		placements.set(checkpoint, { variant, prefix: raw.slice(0, raw.length - suffix.length).map(fingerprint), projection, ...(unverified ? { unverified } : {}) });
		return { projection, messages: [...checkpoint.projectedMessages, ...suffix], ...(unverified ? { unverified } : {}) };
	};
	for (const [index, raw] of variants.entries()) {
		const applied = applyProjection(raw, checkpoint);
		if (applied.valid) return remember(index, raw, applied.suffix, "applied");
	}
	const file = variants.length - 1;
	const retry = recoverProjectionFromRetryErrors(variants[file]!, checkpoint, history());
	const recovered = retry.valid ? retry : recoverProjectionAtEditBoundary(variants[file]!, checkpoint, { lostHistory });
	if (!recovered.valid) return { projection: "invalid" };
	return remember(file, variants[file]!, recovered.suffix, "resumed", recovered.unverified);
}

export function replay(text: string, options: { cap?: number; headerTokens?: number } = {}): Record<string, unknown>[] {
	const fileEntries = parseSessionEntries(text);
	migrateSessionEntries(fileEntries);
	const branch = currentBranch(fileEntries.filter((entry) => entry.type !== "session") as SessionEntry[]);
	// The branch starts at an entry whose parent is not in the file: the session lost entries
	// (a failed write). pi-clm's recovery then places a checkpoint unverified, as here.
	const ids = new Set(fileEntries.map((entry) => (entry as { id?: string }).id));
	const lostHistory = typeof branch[0]?.parentId === "string" && !ids.has(branch[0].parentId);
	const recorded = branch
		.filter((e) => e.type === "custom" && (e as { customType?: string }).customType === STATS_ENTRY)
		.map((e) => (e as { data?: Record<string, unknown> }).data)
		.filter((d): d is Record<string, unknown> => d?.kind === "request" || d?.kind === "no-usage");
	const trie = new PrefixTrie();
	const lines: Record<string, unknown>[] = [];
	let request = 0;
	let header: { system: string } | undefined;
	branch.forEach((entry, index) => {
		if (entry.type === "compaction") {
			const summary = usage(entry.usage);
			if (summary && summary.input + summary.cacheRead + summary.cacheWrite > 0) trie.skipCall();
			lines.push({ kind: "pi-compaction", entryId: entry.id, tokensBefore: entry.tokensBefore, usage: usage(entry.usage) ?? null });
			return;
		}
		if (entry.type !== "message" || entry.message.role !== "assistant") return;
		request += 1;
		const before = branch.slice(0, index);
		// Pi 1.x keeps its prompt sections as `system` messages and hides them from extensions'
		// context event; they belong to the constant header here.
		const file = (buildSessionContext(before, before.at(-1)?.id ?? null).messages as unknown as LiveContextMessage[])
			.filter((message) => message.role !== "system");
		const failed = (message: LiveContextMessage | undefined) =>
			message?.role === "assistant" && (message as { stopReason?: string }).stopReason === "error";
		// Pi drops a failed reply from its live conversation when it retries it, but keeps it in
		// the session file: a failed reply followed by another reply (the one replayed here, when
		// it is the last message) was retried.
		const liveMessages = file.filter((message, i) => !(failed(message) && (i === file.length - 1 || file[i + 1]?.role === "assistant")));
		const state = reconstructLiveContextState(before as never);
		let messages = liveMessages;
		let projection = "raw";
		let unverified: string | undefined;
		if (state.enabled && state.checkpoint) {
			// The checkpoint was made against the conversation as Pi held it then: failed replies
			// retried (the usual case), all of them (a retry cancelled by a new prompt), or none
			// (the file's; after a resume pi-clm recovers the checkpoint on that one).
			const placed = place(
				[liveMessages, file.filter((message) => !failed(message)), file],
				state.checkpoint,
				() => reconstructLiveContextHistory(before as never)
					.flatMap((snapshot) => (snapshot.checkpoint ? [snapshot.checkpoint as ProjectionCheckpoint] : [])),
				lostHistory,
			);
			projection = placed.projection;
			if (placed.messages) messages = placed.messages;
			if (placed.unverified) unverified = placed.unverified;
		}
		messages = selectContextVisibleMessages(messages);
		const cap = capFromSession(before, options.cap);
		if (state.enabled) {
			messages = capObservations(messages, resolveObservationCap({ maxCharacters: cap }));
			const anchored = reconstructAnchoredNotices(before as never);
			const minRevision = state.checkpoint?.originRevision ?? state.revision;
			// Temporarily append this request's reply so notices anchored immediately before it
			// are woven onto the tail of this request as well, matching what was actually sent.
			const withCurrentReply = weaveAnchoredNotices(
				[...messages, entry.message as unknown as LiveContextMessage],
				anchored,
				minRevision,
			).messages;
			messages = withCurrentReply.slice(0, -1);
		}
		const converted = messages.map(convertedMessage).filter((unit): unit is Converted => unit !== undefined);
		const llm = converted.map((unit) => unit.llm);
		const message = entry.message as { usage?: unknown; model?: string; stopReason?: string };
		const used = usage(message.usage);
		const prompt = used ? used.input + used.cacheRead + used.cacheWrite : 0;
		if (!header && prompt > 0) {
			// Default: the first counted request's prompt minus its messages at ~4 characters a token.
			const messageChars = converted.reduce((sum, unit) => sum + unit.unit.size, 0);
			header = headerUnit(options.headerTokens ?? prompt - Math.ceil(messageChars / 4), prompt, messageChars);
		}
		const stats = prompt > 0 ? trie.add([unitKey(header ?? { system: "" }), ...converted.map((unit) => unit.unit)], prompt) : undefined;
		const live = recorded[request - 1];
		const active = activeContinuityAnnotations(reconstructLiveContextAnnotations(before as never)).length;
		lines.push({
			kind: "request",
			request,
			entryId: entry.id,
			revision: state.revision,
			projection,
			...(unverified ? { unverified } : {}),
			...(active > 0 ? { continuity: active } : {}),
			...(message.stopReason && message.stopReason !== "stop" && message.stopReason !== "toolUse" ? { stopReason: message.stopReason } : {}),
			usage: usage(message.usage) ?? null,
			reusedTokens: stats ? stats.reusedTokens : null,
			reusedUnits: stats ? stats.reusedUnits : null,
			prefixOf: stats ? stats.prefixOf : null,
			recorded: live
				? { kind: live.kind, ...(live.kind === "request" ? { reusedTokens: live.reusedTokens, reusedUnits: live.reusedUnits, prefixOf: live.prefixOf } : {}) }
				: null,
			messages: converted.map((unit) => unit.content),
		});
	});
	return lines;
}

if (process.argv[1] && import.meta.url === new URL(`file://${process.argv[1]}`).href) {
	const args = process.argv.slice(2);
	const file = args.find((arg, i) => !arg.startsWith("--") && !["--cap", "--header-tokens"].includes(args[i - 1] ?? ""));
	if (!file) {
		console.error("usage: node --import tsx docs/examples/clm_replay.ts <session.jsonl> [--cap <chars>|off] [--header-tokens <n>]");
		process.exit(2);
	}
	const value = (flag: string) => (args.includes(flag) ? args[args.indexOf(flag) + 1] : undefined);
	const capArg = value("--cap");
	const cap = capArg === undefined || capArg === "off" ? undefined : Number(capArg);
	const headerArg = value("--header-tokens");
	const headerTokens = headerArg === undefined ? undefined : Number(headerArg);
	for (const line of replay(readFileSync(file, "utf8"), { cap, headerTokens })) process.stdout.write(`${JSON.stringify(line)}\n`);
}
