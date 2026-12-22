/**
 * Anchored `live-context-notice` helpers.
 *
 * Once a transient notice (budget reminder, edit outcome, continuity size warning, pin
 * restoration, or auto-compact prompt) is sent to the model and produces a real assistant
 * reply, removing it on the next request rewrites the history before that reply. On Codex
 * WebSocket (`previous_response_id` delta continuation) and GPT-6.2+ encrypted reasoning,
 * dropping that message breaks incremental continuation, triggers `prefix_mismatch` reasoning
 * drops, and can force a full uncached prefill.
 *
 * Anchoring records those notices against the assistant reply's timestamp (`replyAt`) and
 * weaves them back immediately before that reply on subsequent requests (including after
 * resume or `/tree`) until the next accepted edit, reset, or native compaction advances the
 * active revision boundary.
 */

import type { LiveContextMessage } from "./types.ts";
import { promptTokens } from "./usage.ts";

export const LIVE_CONTEXT_NOTICES = "live-context-notices";
export const LIVE_CONTEXT_NOTICE_TYPE = "live-context-notice";

export type AnchoredNoticeKind = "outcome" | "budget" | "size" | "pin-restore" | "auto-compact";

export interface AnchoredNoticeItem {
	content: string;
	timestamp: number;
	kind?: AnchoredNoticeKind;
}

export interface AnchoredNoticeRecord {
	version: 1;
	revision: number;
	replyAt: number;
	notices: AnchoredNoticeItem[];
}

export interface NoticeAnchorSessionEntryLike {
	type?: string;
	customType?: string;
	data?: unknown;
}

const VALID_KINDS = new Set<AnchoredNoticeKind>(["outcome", "budget", "size", "pin-restore", "auto-compact"]);

function isAnchoredNoticeItem(value: unknown): value is AnchoredNoticeItem {
	if (!value || typeof value !== "object") return false;
	const item = value as Partial<AnchoredNoticeItem>;
	return (
		typeof item.content === "string" &&
		item.content.length > 0 &&
		typeof item.timestamp === "number" &&
		Number.isFinite(item.timestamp) &&
		(item.kind === undefined || VALID_KINDS.has(item.kind))
	);
}

export function isAnchoredNoticeRecord(value: unknown): value is AnchoredNoticeRecord {
	if (!value || typeof value !== "object") return false;
	const record = value as Partial<AnchoredNoticeRecord>;
	return (
		record.version === 1 &&
		Number.isInteger(record.revision) &&
		(record.revision ?? -1) >= 0 &&
		typeof record.replyAt === "number" &&
		Number.isFinite(record.replyAt) &&
		Array.isArray(record.notices) &&
		record.notices.length > 0 &&
		record.notices.every(isAnchoredNoticeItem)
	);
}

/** Rebuild the branch-local `replyAt -> AnchoredNoticeRecord` map from Pi session entries. */
export function reconstructAnchoredNotices(
	entries: readonly NoticeAnchorSessionEntryLike[],
): Map<number, AnchoredNoticeRecord> {
	const map = new Map<number, AnchoredNoticeRecord>();
	for (const entry of entries) {
		if (entry.type !== "custom" || entry.customType !== LIVE_CONTEXT_NOTICES) continue;
		if (!isAnchoredNoticeRecord(entry.data)) continue;
		map.set(entry.data.replyAt, {
			version: 1,
			revision: entry.data.revision,
			replyAt: entry.data.replyAt,
			notices: entry.data.notices.map((item) => ({ ...item })),
		});
	}
	return map;
}

export function toNoticeMessage(item: AnchoredNoticeItem): LiveContextMessage {
	return {
		role: "custom",
		customType: LIVE_CONTEXT_NOTICE_TYPE,
		content: item.content,
		display: false,
		timestamp: item.timestamp,
	};
}

/**
 * Collect all anchored notice items that will be woven before assistant replies in `messages`
 * at or after `minRevision`.
 *
 * Invariant: any assistant reply inside an active checkpoint's replaced prefix predates that
 * edit, so its anchored record has `revision < minRevision` (`originRevision ?? revision`) and
 * is excluded automatically without fragile per-call index arithmetic.
 */
export function collectActiveAnchoredNotices(
	messages: readonly LiveContextMessage[],
	anchored: ReadonlyMap<number, AnchoredNoticeRecord>,
	minRevision: number,
): AnchoredNoticeItem[] {
	if (anchored.size === 0) return [];
	const active: AnchoredNoticeItem[] = [];
	const seenReplies = new Set<number>();
	for (const message of messages) {
		if (!message || message.role !== "assistant" || typeof message.timestamp !== "number") continue;
		if (seenReplies.has(message.timestamp)) continue;
		const record = anchored.get(message.timestamp);
		if (!record || record.revision < minRevision) continue;
		seenReplies.add(message.timestamp);
		active.push(...record.notices);
	}
	return active;
}

/**
 * Weave anchored notices immediately before each matching assistant reply whose record belongs
 * to `minRevision` or newer. Returns the original array reference when nothing is inserted.
 */
export function weaveAnchoredNotices(
	messages: LiveContextMessage[],
	anchored: ReadonlyMap<number, AnchoredNoticeRecord>,
	minRevision: number,
): { messages: LiveContextMessage[]; changed: boolean } {
	if (anchored.size === 0) return { messages, changed: false };
	let changed = false;
	const seenReplies = new Set<number>();
	const output: LiveContextMessage[] = [];
	for (const message of messages) {
		if (message.role === "assistant" && typeof message.timestamp === "number" && !seenReplies.has(message.timestamp)) {
			const record = anchored.get(message.timestamp);
			if (record && record.revision >= minRevision && record.notices.length > 0) {
				seenReplies.add(message.timestamp);
				changed = true;
				for (const item of record.notices) output.push(toNoticeMessage(item));
			}
		}
		output.push(message);
	}
	return changed ? { messages: output, changed: true } : { messages, changed: false };
}

/** True when an assistant `message_end` represents a real reply (excluding error, abort, and blank probe aborts). */
export function isRealAssistantReply(message: {
	role?: string;
	stopReason?: string;
	content?: unknown;
	usage?: { input?: number; cacheRead?: number; cacheWrite?: number; output?: number; totalTokens?: number };
}): boolean {
	if (message.role !== "assistant") return false;
	if (message.stopReason === "error" || message.stopReason === "aborted") return false;
	if (typeof message.content === "string" && message.content.length > 0) return true;
	if (Array.isArray(message.content)) {
		const hasNonEmptyPart = message.content.some((part) => {
			if (!part || typeof part !== "object") return Boolean(part);
			const block = part as { type?: unknown; text?: unknown; thinking?: unknown };
			if (block.type === "text") return typeof block.text === "string" && block.text.length > 0;
			if (block.type === "thinking") return typeof block.thinking === "string" && block.thinking.length > 0;
			return true;
		});
		if (hasNonEmptyPart) return true;
	}
	return (promptTokens(message.usage) ?? 0) > 0;
}
