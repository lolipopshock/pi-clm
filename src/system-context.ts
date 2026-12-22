/**
 * Pi >= 0.87.0 `context_with_system` integration helpers.
 *
 * Pi's legacy `context` hook strips `role: "system"` messages before calling extensions and
 * collapses all mid-conversation system deltas back into index 0 whenever any handler returns
 * a different message array, invalidating prompt caches on notices, active projections, and
 * dynamic tool additions. Handling `context_with_system` directly lets pi-clm preserve
 * mid-conversation system deltas in place while keeping checkpoint/mirror semantics in the
 * non-system conversation space.
 */

import { canonicalMessage } from "./context-document.ts";
import { capObservations, type ObservationCapPolicy } from "./observation.ts";
import { isExcludedBashMessage, selectContextVisibleMessages } from "./policy.ts";
import type { LiveContextMessage } from "./types.ts";

export { isExcludedBashMessage };

export type SystemMessageMerger = (messages: readonly LiveContextMessage[]) => LiveContextMessage | undefined;

/**
 * True when the running Pi host supports `context_with_system` (introduced in Pi 0.87.0)
 * and exposes `getCurrentSystemMessage` to replay prefix system deltas into a leading head.
 */
export function supportsContextWithSystem(version: unknown, getCurrentSystemMessage: unknown): boolean {
	if (typeof version !== "string" || typeof getCurrentSystemMessage !== "function") return false;
	const match = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
	if (!match) return false;
	const major = Number(match[1]);
	const minor = Number(match[2]);
	return major > 0 || minor >= 87;
}

/** True when the running Pi host supports CacheWarmer / `cache_warming_decision` (Pi >= 0.86.0). */
export function supportsCacheWarming(version: unknown): boolean {
	if (typeof version !== "string") return false;
	const match = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
	if (!match) return false;
	const major = Number(match[1]);
	const minor = Number(match[2]);
	return major > 0 || minor >= 86;
}

export interface WeaveWithSystemOptions {
	/** Full transcript received by `context_with_system`, including `role: "system"` deltas. */
	fullMessages: readonly LiveContextMessage[];
	/** Whether an active checkpoint replaced a prefix of the non-system conversation. */
	hasProjection: boolean;
	/** Count of raw non-system messages covered by the projection (including excluded bash). */
	prefixRawCount: number;
	/** Visible, observation-capped messages replacing the prefix (used when `hasProjection`). */
	projectedPrefixVisible: readonly LiveContextMessage[];
	/** Visible, observation-capped messages for the unreplaced conversation or suffix. */
	tailVisible: readonly LiveContextMessage[];
	managedContinuity?: LiveContextMessage;
	editingMode: "conservative" | "clm";
	notices: readonly LiveContextMessage[];
	mergeSystemMessages: SystemMessageMerger;
}

/**
 * Re-weave pi-clm's non-system projection, managed continuity, and trailing notices back into
 * the full `context_with_system` transcript without collapsing mid-conversation system deltas.
 *
 * Returns `undefined` when nothing in `fullMessages` changed so callers can pass through the
 * original array reference untouched.
 */
export function weaveWithSystemMessages(options: WeaveWithSystemOptions): LiveContextMessage[] | undefined {
	const {
		fullMessages,
		hasProjection,
		prefixRawCount,
		projectedPrefixVisible,
		tailVisible,
		managedContinuity,
		editingMode,
		notices,
		mergeSystemMessages,
	} = options;

	if (!hasProjection) {
		let changed = false;
		let tailCursor = 0;
		const output: LiveContextMessage[] = [];
		for (const message of fullMessages) {
			if (message.role === "system") {
				output.push(message);
				continue;
			}
			if (isExcludedBashMessage(message)) {
				changed = true;
				continue;
			}
			const next = tailVisible[tailCursor++];
			if (next === undefined) {
				changed = true;
				continue;
			}
			if (next !== message) changed = true;
			output.push(next);
		}
		if (managedContinuity) {
			changed = true;
			if (editingMode === "clm") {
				const insertAt = output[0]?.role === "system" ? 1 : 0;
				output.splice(insertAt, 0, managedContinuity);
			} else {
				output.push(managedContinuity);
			}
		}
		if (notices.length > 0) {
			changed = true;
			output.push(...notices);
		}
		return changed ? output : undefined;
	}

	let headSystem: LiveContextMessage | undefined;
	let suffixStart = 0;
	if (prefixRawCount <= 0) {
		if (fullMessages[0]?.role === "system") {
			headSystem = fullMessages[0];
			suffixStart = 1;
		}
	} else {
		let seenNonSystem = 0;
		let cutIndex = fullMessages.length - 1;
		for (let index = 0; index < fullMessages.length; index++) {
			if (fullMessages[index]!.role === "system") continue;
			seenNonSystem += 1;
			if (seenNonSystem === prefixRawCount) {
				cutIndex = index;
				break;
			}
		}
		const prefixFullSlice = fullMessages.slice(0, cutIndex + 1);
		suffixStart = cutIndex + 1;
		headSystem = mergeSystemMessages(prefixFullSlice);
	}

	const output: LiveContextMessage[] = [];
	if (headSystem) output.push(headSystem);
	if (managedContinuity && editingMode === "clm") output.push(managedContinuity);
	output.push(...projectedPrefixVisible);

	let tailCursor = 0;
	for (let index = suffixStart; index < fullMessages.length; index++) {
		const message = fullMessages[index]!;
		if (message.role === "system") {
			output.push(message);
			continue;
		}
		if (isExcludedBashMessage(message)) continue;
		const next = tailVisible[tailCursor++];
		if (next !== undefined) output.push(next);
	}

	if (managedContinuity && editingMode !== "clm") output.push(managedContinuity);
	output.push(...notices);
	return output;
}

/**
 * Weave continuity and notices into a full transcript when the mirror store is unavailable
 * (no projection, no excluded-bash rewriting), keeping index 0's leading system message in place.
 */
export function weaveNoStoreWithSystem(
	fullMessages: readonly LiveContextMessage[],
	managedContinuity: LiveContextMessage | undefined,
	editingMode: "conservative" | "clm",
	notices: readonly LiveContextMessage[],
): LiveContextMessage[] | undefined {
	if (!managedContinuity && notices.length === 0) return undefined;
	const output = [...fullMessages];
	if (managedContinuity) {
		if (editingMode === "clm") {
			const insertAt = output[0]?.role === "system" ? 1 : 0;
			output.splice(insertAt, 0, managedContinuity);
		} else {
			output.push(managedContinuity);
		}
	}
	output.push(...notices);
	return output;
}

export interface AlignNonTailRewriteTransitionOptions {
	hasProjection: boolean;
	editingMode: "conservative" | "clm";
	observationCap: ObservationCapPolicy;
	rawMessages: readonly LiveContextMessage[];
	observedCanonicals: readonly string[];
	allNonSystem: LiveContextMessage[];
	projectionMessages: readonly LiveContextMessage[];
	suffixLength: number;
	effectiveMessages: LiveContextMessage[];
}

/**
 * Align the single transition turn where a later `context` extension rewrote, redacted, trimmed,
 * prepended, or mid-inserted messages ahead of `context_with_system`. Returns the effective
 * non-system message body (before continuity and notices are attached):
 * - No active projection: preserve `allNonSystem` verbatim so redactions/trims are never bypassed.
 * - Same-length rewrite: map rewritten messages by pre-extension canonical JSON BEFORE
 *   `observationCap`, failing safe to `allNonSystem` if any rewritten prefix message was lowered
 *   into a modified projection note (same timestamp, changed canonical).
 * - Length-changing rewrite where all original messages survive in order (pure prepend/mid-insert):
 *   apply the active projection immediately (dropping the later insertion on this transition turn
 *   before steady Phase 1 fallback takes over next turn); otherwise fall back to `allNonSystem`.
 */
export function alignNonTailRewriteTransition(
	options: AlignNonTailRewriteTransitionOptions,
): LiveContextMessage[] {
	const {
		hasProjection,
		editingMode,
		observationCap,
		rawMessages,
		observedCanonicals,
		allNonSystem,
		projectionMessages,
		suffixLength,
		effectiveMessages,
	} = options;

	if (!hasProjection) return allNonSystem;

	if (allNonSystem.length === observedCanonicals.length) {
		const rewriteByCanonical = new Map<string, LiveContextMessage>();
		for (let index = 0; index < observedCanonicals.length; index++) {
			const after = allNonSystem[index]!;
			if (canonicalMessage(after) !== observedCanonicals[index]) {
				rewriteByCanonical.set(observedCanonicals[index]!, after);
			}
		}
		const projectedPrefixRaw = projectionMessages.slice(0, projectionMessages.length - suffixLength);
		const prefixCanonicals = new Set(projectedPrefixRaw.map((message) => canonicalMessage(message)));
		const unaligned = rawMessages
			.slice(0, rawMessages.length - suffixLength)
			.some(
				(observed, index) =>
					rewriteByCanonical.has(observedCanonicals[index]!) &&
					!prefixCanonicals.has(observedCanonicals[index]!) &&
					projectedPrefixRaw.some((message) => message.timestamp === observed.timestamp),
			);
		if (unaligned) return allNonSystem;
		const remapped = selectContextVisibleMessages(
			projectionMessages.map((message) => rewriteByCanonical.get(canonicalMessage(message)) ?? message),
		);
		return editingMode === "clm" ? capObservations(remapped, observationCap) : remapped;
	}

	let matched = 0;
	for (const message of allNonSystem) {
		if (matched < observedCanonicals.length && canonicalMessage(message) === observedCanonicals[matched]) {
			matched += 1;
		}
	}
	return matched === observedCanonicals.length ? effectiveMessages : allNonSystem;
}
