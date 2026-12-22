import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import * as piAi from "@earendil-works/pi-ai";
import { StringEnum } from "@earendil-works/pi-ai";
import * as piCodingAgent from "@earendil-works/pi-coding-agent";
import {
	buildSessionContext,
	calculateContextTokens,
	compact,
	DEFAULT_COMPACTION_SETTINGS,
	estimateTokens,
	findCutPoint,
	SettingsManager,
	shouldCompact,
	type CompactionResult,
	type ExtensionAPI,
	type SessionBeforeCompactEvent,
	type ExtensionCommandContext,
	type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

import { applyContextDocument, canonicalMessage, renderContextDocument, renderMessage } from "./context-document.ts";
import {
	CONTINUITY_SIZE_WARNING_TOKENS,
	DEFAULT_RECALL_TOKENS,
	LIVE_CONTEXT_ANNOTATION,
	MAX_PIN_SOURCE_TOKENS,
	MAX_RECALL_TOKENS,
	MIN_RECALL_TOKENS,
	activeContinuityAnnotations,
	ContinuitySizeTracker,
	createAnnotation,
	findEntryById,
	findSourceEntry,
	formatContinuityMessage,
	formatRecall,
	hasInlinePinnedSource,
	messageFromSessionEntry,
	reconstructLiveContextAnnotations,
	resolveAnnotation,
	sourceContentHash,
	validateAnnotationSource,
	type ContinuitySessionEntryLike,
	type LiveContextAnnotation,
	type LiveContextRetention,
} from "./continuity.ts";
import { MirrorStore } from "./mirror-store.ts";
import { promptTokens } from "./usage.ts";
import {
	BudgetTracker,
	EstimateCalibrator,
	budgetNoticeText,
	budgetSummaryLine,
	budgetTiers,
	resolveBudget,
	resolveBudgetPolicy,
	type BudgetPolicyConfig,
	type BudgetReading,
} from "./budget.ts";
import { hasWarmOutputCap, promptFingerprint, StatsRecorder, STATS_ENTRY, type ResponseUsage } from "./stats.ts";
import { classifyMirrorToolCall } from "./mirror-guard.ts";
import { capObservations, resolveObservationCap, type ObservationCapPolicy } from "./observation.ts";
import { isExcludedBashMessage, PressureTracker, selectContextVisibleMessages } from "./policy.ts";
import {
	compositionWarningText,
	contextMode,
	outcomeText,
	pressureNoticeText,
	statusDetails,
	systemGuidance,
	type ObservedUsage,
} from "./presentation.ts";
import {
	applyProjection,
	createProjectionCheckpoint,
	PROJECTION_PREFIX_MISMATCH_REASON,
	PROJECTION_SHORTER_REASON,
	recoverProjectionAtEditBoundary,
	recoverProjectionFromRetryErrors,
	type ProjectionCheckpoint,
	type ProjectionRecovery,
} from "./projection.ts";
import {
	LIVE_CONTEXT_STATE,
	initialLiveContextState,
	reconstructLiveContextHistory,
	reconstructLiveContextState,
	resetProjectionState,
	toOutcomeEntry,
} from "./state.ts";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { bannerHeader, bannerLines, bannerMarkerPath, claimFirstRun } from "./banner.ts";
import { buildCompactPrompt, loadCompactPrompt } from "./compact.ts";
import {
	applyOverrides,
	changedSettings,
	CLM_SETTING_COMMAND_KEYS,
	CLM_SETTINGS,
	CLM_SETTINGS_ENTRY,
	type ClmSettings,
	type ClmSettingsOverrides,
	defaultClmSettings,
	formatTokens,
	isClmSettingsEntry,
	sanitizeOverrides,
	settingDescriptor,
} from "./settings.ts";
import { loadSteeringDocument, steeringPromptSection, type SteeringDocument } from "./steering.ts";
import {
	collectActiveAnchoredNotices,
	isRealAssistantReply,
	LIVE_CONTEXT_NOTICES,
	reconstructAnchoredNotices,
	toNoticeMessage,
	weaveAnchoredNotices,
	type AnchoredNoticeItem,
	type AnchoredNoticeKind,
	type AnchoredNoticeRecord,
} from "./notice-anchors.ts";
import {
	alignNonTailRewriteTransition,
	supportsCacheWarming,
	supportsContextWithSystem,
	weaveNoStoreWithSystem,
	weaveWithSystemMessages,
	type SystemMessageMerger,
} from "./system-context.ts";
import type { LiveContextMessage, TurnBaseline } from "./types.ts";
import {
	buildLiveContextViewModel,
	CLM_VIEW_TABS,
	LIVE_CONTEXT_VIEW_TABS,
	showLiveContextViewer,
	type CurrentContextView,
	type ViewerSettingsController,
} from "./viewer.ts";

const STATUS_KEY = "live-context";
const CONTINUITY_MESSAGE_TYPE = "live-context-continuity";
/** Session entry recording each automatic /clm-compact, each fallback to Pi's compaction and each failed Pi compaction (#39). */
export const LIVE_CONTEXT_COMPACTION = "live-context-compaction";
/**
 * Model requests (not turns) an automatic /clm-compact may take without an accepted edit
 * before Pi's own compaction is let through: enough to read the mirror and write the edit.
 * Near the window there is room for few more: on a 64k window a turn often adds ~11k.
 */
const AUTO_COMPACT_PATIENCE = 4;
/**
 * Room the compaction turn needs above the context it carries: the prompt and the model's
 * reply (pi-ai keeps 4096 tokens free when it sizes the reply).
 */
const AUTO_COMPACT_HEADROOM = 4096;
const EXTENSION_DIR = dirname(fileURLToPath(import.meta.url));

const AnnotationParameters = Type.Object({
	action: StringEnum(["create", "resolve", "list"] as const),
	source: Type.Optional(Type.String({ description: "Current CTX_TURN block ID or active-branch Pi entry ID" })),
	id: Type.Optional(Type.String({ description: "Annotation ID for resolve" })),
	title: Type.Optional(Type.String({ minLength: 1, maxLength: 120 })),
	reason: Type.Optional(Type.String({ minLength: 1, maxLength: 400 })),
	futureAction: Type.Optional(Type.String({ minLength: 1, maxLength: 400 })),
	retention: Type.Optional(StringEnum(["pin", "continuity", "archive"] as const)),
	resolution: Type.Optional(Type.String({ minLength: 1, maxLength: 400 })),
});

const RecallParameters = Type.Object({
	id: Type.String({ description: "Durable live-context annotation ID" }),
	maxTokens: Type.Optional(Type.Integer({ minimum: MIN_RECALL_TOKENS, maximum: MAX_RECALL_TOKENS })),
});

function asLiveMessages(messages: AgentMessage[]): LiveContextMessage[] {
	// SAFETY: LiveContextMessage is a permissive structural view; original Pi objects are retained.
	return messages as unknown as LiveContextMessage[];
}

function asAgentMessages(messages: LiveContextMessage[]): AgentMessage[] {
	// SAFETY: callers reuse Pi messages or validated CLM-lowered messages, never authored wire roles.
	return messages as unknown as AgentMessage[];
}

const tokenEstimateCache = new WeakMap<LiveContextMessage, number>();

function estimateLiveContextTokens(messages: LiveContextMessage[]): number {
	return messages.reduce((total, message) => {
		let tokens = tokenEstimateCache.get(message);
		if (tokens === undefined) {
			// SAFETY: estimates use the same Pi-compatible message objects as the outgoing context.
			tokens = estimateTokens(message as unknown as AgentMessage);
			tokenEstimateCache.set(message, tokens);
		}
		return total + tokens;
	}, 0);
}

function estimateTextTokens(text: string): number {
	return estimateTokens({ role: "user", content: text, timestamp: 0 } as AgentMessage);
}

/**
 * Provider-reported size of the most recent completed request: the usage of the newest
 * successful assistant message. Unlike `ctx.getContextUsage()`, this never blends in
 * harness estimates for trailing messages, so it can be labelled "observed" honestly.
 */
function lastProviderReportedTokens(rawMessages: LiveContextMessage[]): { tokens: number; index: number } | undefined {
	for (let index = rawMessages.length - 1; index >= 0; index--) {
		// SAFETY: rawMessages reuses Pi-sourced messages; restore their union before narrowing the role.
		const message = rawMessages[index] as unknown as AgentMessage;
		if (message.role !== "assistant") continue;
		if (message.stopReason === "aborted" || message.stopReason === "error") continue;
		const usage = message.usage;
		if (!usage) continue;
		const tokens = promptTokens(usage);
		if (tokens > 0) return { tokens, index };
	}
	return undefined;
}

/** `/var/folders/…/T/pi-live-context-01a0ebe3-…/LIVE_CONTEXT.md` → `…/pi-live-context-01a0ebe3…/LIVE_CONTEXT.md`. */
function shortPath(path: string): string {
	const parts = path.split(/[\\/]/);
	const file = parts.at(-1) ?? path;
	const dir = parts.at(-2);
	if (!dir) return path;
	return `…/${dir.length > 24 ? `${dir.slice(0, 24)}…` : dir}/${file}`;
}

function requiredToolText(value: string | undefined, name: string): string {
	const text = value?.replace(/\s+/g, " ").trim();
	if (!text) throw new Error(`${name} is required.`);
	return text;
}

function sameMessageSequence(left: LiveContextMessage[], right: LiveContextMessage[]): boolean {
	return left.length === right.length && left.every((message, index) => message === right[index]);
}

export interface LiveContextExtensionOptions {
	editingMode?: "conservative" | "clm";
	/** CLM-mode budget/reminder policy. Ignored in conservative mode, which keeps the percentage tiers. */
	budget?: Partial<BudgetPolicyConfig>;
	/** CLM-mode cap on each tool result in the effective context. Off unless `maxCharacters` is set. */
	observationCap?: Partial<ObservationCapPolicy>;
	/** CLM-mode steering document appended to the system prompt; strategy lives here, not in the harness. */
	steeringPath?: string;
	/**
	 * CLM-mode policy for Pi's automatic compaction. `auto` (default): at Pi's threshold the
	 * model compacts its own context first (the /clm-compact prompt), and Pi's compaction is
	 * the fallback (#39). `off` cancels every automatic compaction (manual /compact still
	 * works). `on` leaves Pi alone.
	 */
	nativeCompaction?: "auto" | "off" | "on";
	/** Initial estimator calibration factor (≥1); learned from provider counts afterwards. */
	estimateFactor?: number;
	/**
	 * Paper-harness parity: allow exactly one tool call per assistant turn (further calls in
	 * the same turn are blocked with an explanatory error result).
	 */
	oneToolPerTurn?: boolean;
	/** Paper-harness parity: append `[context: ~N of B tokens]` to every tool result. */
	sizeTrailer?: boolean;
	/** `/clm-compact` prompt template (markdown with {{placeholders}}); default is the built-in prompt. */
	compactPromptPath?: string;
	/** What the settings file held that could not be used; shown at session start and in the status until the file is fixed. */
	settingsFileWarning?: string;
	/** Pi's compaction settings; read from Pi's settings files when not given (tests pass them). */
	piCompactionSettings?: { enabled: boolean; reserveTokens: number };
	/**
	 * The summary call of a Pi compaction pi-clm builds from its edited view (see
	 * `session_before_compact`). Default: Pi's own `compact()` with the session's model, auth
	 * and thinking level, as Pi calls it. Tests pass a stub.
	 */
	summarizeCompaction?: (
		preparation: Parameters<typeof compact>[0],
		ctx: ExtensionContext,
		options: { customInstructions?: string; signal?: AbortSignal },
	) => Promise<CompactionResult>;
	/**
	 * CLM-mode banner: on the first session after install, replace Pi's startup header with a
	 * short introduction; `/clm about` shows it again. Off unless enabled, so hosts and tests
	 * never write the marker file (`<agent dir>/pi-clm/welcomed` unless `markerPath` is given).
	 */
	banner?: { enabled?: boolean; markerPath?: string };
	/**
	 * Prefix-reuse records (`src/stats.ts`): one small `pi-clm-stats` session entry per model
	 * reply with the prompt prefix its request reused and its latency. Off unless true (the package entry passes
	 * `"stats"` / `PI_CLM_STATS`); when off, no hook is registered. Never changes a request.
	 */
	stats?: boolean;
}

export default function liveContextExtension(pi: ExtensionAPI, options: LiveContextExtensionOptions = {}): void {
	const editingMode = options.editingMode ?? "conservative";
	const commandName = editingMode === "clm" ? "clm" : "live-context";
	let state = initialLiveContextState();
	let store: MirrorStore | undefined;
	let turnBaseline: TurnBaseline | undefined;
	let lifecycleEpoch = 0;
	/** A /clm-compact waiting for the agent to go idle; a second one is refused instead of racing it. */
	let compactPending = false;
	let pendingNotice: string | undefined;
	let mirrorMutationSeen = false;
	let invalidationStreak = 0;
	let compositionWarned = false;
	let observedUsage: ObservedUsage | undefined;
	let awaitObservationForRevision: number | undefined;
	let currentContextView: CurrentContextView | undefined;
	let annotations: LiveContextAnnotation[] = [];
	let checkpointHistory: ProjectionCheckpoint[] = [];
	/** The reset revision whose revival already failed; the checked prefix cannot change until the state does. */
	let revivalFailedAt: number | undefined;
	/**
	 * An automatic /clm-compact sent at Pi's threshold (#39): the revision it was sent at,
	 * the requests since, and consecutive error/abort failures (so repeated errors still hand
	 * over to Pi's compaction instead of stalling indefinitely).
	 */
	let autoCompact: { revision: number; requests: number; failures: number; threshold: number; lastPromptRequest?: number } | undefined;
	/** Notices emitted on the current in-flight request, awaiting `message_end` to anchor or retry. */
	let stagedNotices:
		| {
			revision: number;
			epoch: number;
			notices: AnchoredNoticeItem[];
			oneShots: AnchoredNoticeItem[];
			countedAutoCompact: boolean;
			autoCompactSentRequest?: number;
		}
		| undefined;
	/** One-shot notices returned by an aborted/failed/probe reply, re-sent on the next same-revision request. */
	let carriedNotices: { revision: number; notices: AnchoredNoticeItem[] } | undefined;
	/** Branch-local notices anchored before the assistant reply (`replyAt`) that followed them. */
	let anchoredNotices = new Map<number, AnchoredNoticeRecord>();
	/** Pi's compaction threshold (window − its reserveTokens), learned from its last threshold event. */
	let compactionThreshold: number | undefined;
	/** The revision the most recent request carried, so its reported size can be attributed. */
	let lastRequestRevision: number | undefined;
	/** Pi's compaction settings (enabled, reserveTokens), so pi-clm can apply Pi's rule itself. */
	let piCompaction = options.piCompactionSettings;
	const pressure = new PressureTracker();
	const continuitySize = new ContinuitySizeTracker();
	const recorder = options.stats === true ? new StatsRecorder() : undefined;
	let budgetPolicy = resolveBudgetPolicy(options.budget);
	let observationCap = resolveObservationCap(options.observationCap);
	const calibrator = new EstimateCalibrator({ initial: options.estimateFactor });
	let oneToolPerTurn = editingMode === "clm" && options.oneToolPerTurn === true;
	let sizeTrailer = editingMode === "clm" && options.sizeTrailer === true;
	let toolCallsThisTurn = 0;
	let maxTokensLifts = 0;
	let lastRealPromptKey: string | undefined;
	const warmCandidatePromptKeys = new Set<string>();
	const preContextSnapshots = new WeakMap<object, { messages: LiveContextMessage[]; canonicals: string[] }>();
	let fallbackToLegacyContextPhase = false;
	let nativeCompaction = options.nativeCompaction ?? "auto";
	let steering: SteeringDocument | undefined;
	let steeringError: string | undefined;
	// CLM settings: defaults come from the options (settings file and environment at load); the panel and
	// `/clm config` store per-session overrides as a branch-local session entry.
	const baseSettings = defaultClmSettings(options);
	let settingsOverrides: ClmSettingsOverrides = {};
	let settings: ClmSettings = baseSettings;
	const bundledSteering = join(EXTENSION_DIR, "..", "steering", "house-brief.md");
	/** Path the current `steering` / `steeringError` belong to; null until first applied. */
	let loadedSteeringPath: string | undefined | null = null;
	const budgetTracker = new BudgetTracker();
	let lastBudgetReading: BudgetReading | undefined;
	/** Saved settings that could not be used at restore, reported in status until settings are saved again. */
	let settingsWarning: string | undefined;
	/**
	 * `/clm reset` or a native compaction replaced the projection since the last request: the
	 * old reading and the session's last provider count describe a context that no longer exists.
	 */
	let projectionReplaced = false;
	if (editingMode === "clm") activateSettings(stageSettings(baseSettings, { strictSteering: false }));

	/** A resolved configuration, ready to activate. */
	interface StagedSettings {
		settings: ClmSettings;
		budgetPolicy: typeof budgetPolicy;
		observationCap: ObservationCapPolicy;
		steering: SteeringDocument | undefined;
		steeringError: string | undefined;
	}

	/**
	 * Resolve `next` without touching the live configuration, so a change can be validated
	 * and persisted before it takes effect. With `strictSteering` (interactive edits), a
	 * steering document or compact prompt that fails to load rejects the whole change;
	 * otherwise a steering failure is recorded and reported, and the rest applies (startup,
	 * resume).
	 */
	function stageSettings(next: ClmSettings, { strictSteering }: { strictSteering: boolean }): StagedSettings {
		let nextSteering = steering;
		let nextSteeringError = steeringError;
		if (next.steering !== loadedSteeringPath) {
			nextSteering = undefined;
			nextSteeringError = undefined;
			if (next.steering) {
				try {
					nextSteering = loadSteeringDocument(next.steering);
				} catch (error) {
					const message = error instanceof Error ? error.message : String(error);
					if (strictSteering) throw new Error(`steering document not loaded: ${message}`);
					nextSteeringError = message;
				}
			}
		}
		// A template that cannot be read is rejected when it is set, not when /clm-compact runs.
		if (strictSteering && next.compactPrompt && next.compactPrompt !== settings.compactPrompt) loadCompactPrompt(next.compactPrompt);
		const sameReminders = next.reminders.join(",") === baseSettings.reminders.join(",");
		const nextBudgetPolicy = resolveBudgetPolicy({
			...options.budget,
			contextBudget: next.budget,
			contextBudgetPercent: next.budgetPercent,
			reserve: next.reserve,
			remindAtFractions: next.reminders,
			remindAtReserve: sameReminders ? options.budget?.remindAtReserve ?? true : next.reminders.length > 0,
		});
		return {
			settings: next,
			budgetPolicy: nextBudgetPolicy,
			observationCap: resolveObservationCap({ maxCharacters: next.cap, headFraction: next.capHead }),
			steering: nextSteering,
			steeringError: nextSteeringError,
		};
	}

	/** Make staged settings the live configuration. */
	function activateSettings(staged: StagedSettings): void {
		const next = staged.settings;
		const budgetChanged =
			next.budget !== settings.budget ||
			next.budgetPercent !== settings.budgetPercent ||
			next.reserve !== settings.reserve ||
			next.reminders.join(",") !== settings.reminders.join(",");
		budgetPolicy = staged.budgetPolicy;
		observationCap = staged.observationCap;
		nativeCompaction = next.compaction;
		oneToolPerTurn = next.oneTool;
		sizeTrailer = next.trailer;
		steering = staged.steering;
		steeringError = staged.steeringError;
		loadedSteeringPath = next.steering;
		settings = next;
		if (budgetChanged) {
			budgetTracker.reset();
			lastBudgetReading = undefined;
		}
	}

	/** Save the overrides as a session entry; throws a user-facing message when that fails. */
	function persistSettings(overrides: ClmSettingsOverrides): void {
		try {
			pi.appendEntry(CLM_SETTINGS_ENTRY, { version: 1, overrides });
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			throw new Error(`Settings unchanged: saving them to the session failed (${message}).`);
		}
	}

	function restoreSettings(branch: readonly { type?: string; customType?: string; data?: unknown }[]): void {
		if (editingMode !== "clm") return;
		const entry = [...branch].reverse().find((candidate) => candidate.type === "custom" && candidate.customType === CLM_SETTINGS_ENTRY);
		const { overrides, ignored } = entry && isClmSettingsEntry(entry.data)
			? sanitizeOverrides(entry.data.overrides)
			: { overrides: {}, ignored: [] as string[] };
		settingsWarning = ignored.length > 0 ? `ignored invalid saved settings: ${ignored.join(", ")}` : undefined;
		try {
			activateSettings(stageSettings(applyOverrides(baseSettings, overrides), { strictSteering: false }));
			settingsOverrides = overrides;
		} catch (error) {
			// Saved settings must never break session start: fall back to the defaults.
			activateSettings(stageSettings(baseSettings, { strictSteering: false }));
			settingsOverrides = {};
			settingsWarning = `ignored saved settings: ${error instanceof Error ? error.message : String(error)}`;
		}
	}

	/** Apply `/clm config <key> <value>` (or a panel change); throws with a user-facing message. */
	function changeSetting(key: string, text: string, ctx: ExtensionContext): string {
		const descriptor = settingDescriptor(key);
		if (!descriptor) throw new Error(`Unknown setting "${key}". Settings: ${CLM_SETTING_COMMAND_KEYS.join(", ")}.`);
		const parsed = descriptor.parse(text, bundledSteering);
		const nextOverrides: ClmSettingsOverrides = { ...settingsOverrides, ...parsed };
		// Store only what differs from the default, so "changed" means changed.
		for (const [name, value] of Object.entries(parsed) as [keyof ClmSettings, unknown][]) {
			const baseValue = baseSettings[name];
			const normalized = value === null ? undefined : value;
			if (JSON.stringify(normalized) === JSON.stringify(baseValue)) delete nextOverrides[name];
		}
		// Validate, persist, then activate: a change that is not saved never takes effect.
		const staged = stageSettings(applyOverrides(baseSettings, nextOverrides), { strictSteering: true });
		persistSettings(nextOverrides);
		activateSettings(staged);
		settingsOverrides = nextOverrides;
		settingsWarning = undefined; // the saved entry is now well-formed
		updateStatus(ctx);
		return `${descriptor.label}: ${descriptor.format(settings, { modelWindow: ctx.model?.contextWindow })}`;
	}

	function resetSettings(ctx: ExtensionContext): void {
		const staged = stageSettings(applyOverrides(baseSettings, {}), { strictSteering: false });
		persistSettings({});
		activateSettings(staged);
		settingsOverrides = {};
		settingsWarning = undefined;
		updateStatus(ctx);
	}

	/**
	 * Calibrated estimate of a request: system prompt, messages and notices. The budget
	 * reading and the status fallback use this one measure, so they never disagree about
	 * what a request contains.
	 */
	function estimateRequestTokens(ctx: ExtensionContext, messages: LiveContextMessage[], notices: readonly string[] = []): number {
		const systemPromptTokens = estimateTextTokens(ctx.getSystemPrompt?.() ?? "");
		const noticeTokens = notices.reduce((total, notice) => total + estimateTextTokens(notice), 0);
		return calibrator.apply(systemPromptTokens + estimateLiveContextTokens(messages) + noticeTokens);
	}

	/**
	 * The session's messages with the current projection applied, placed the way the context
	 * hook places it: the session file can differ from Pi's live conversation (it keeps a retried
	 * failed reply, for example), so a checkpoint that does not apply as is gets the hook's
	 * recoveries, without persisting anything. `undefined` when it cannot be placed.
	 */
	function projectedSessionMessages(ctx: ExtensionContext, raw: LiveContextMessage[]): { messages: LiveContextMessage[]; suffix: LiveContextMessage[] } | undefined {
		if (!state.enabled || !state.checkpoint) return { messages: raw, suffix: [] };
		const projection = applyProjection(raw, state.checkpoint);
		if (projection.valid) return projection;
		const retry = recoverProjectionFromRetryErrors(raw, state.checkpoint, checkpointHistory);
		const recovery = retry.valid ? retry : recoverProjectionAtEditBoundary(raw, state.checkpoint, { lostHistory: branchLostEntries(ctx) });
		return recovery.valid ? recovery : undefined;
	}

	function sessionRawMessages(ctx: ExtensionContext): LiveContextMessage[] {
		return asLiveMessages(
			buildSessionContext(ctx.sessionManager.getEntries(), ctx.sessionManager.getLeafId()).messages,
		).filter((message) => message.role !== "system");
	}

	/**
	 * Pi's live conversation as it now stands: the messages the context hook last received
	 * (which the saved edit was made against), then what the session file added after the last
	 * of them (the reply and its tool results). The session file alone can differ from it: it
	 * keeps a reply Pi dropped when it retried (an error, or a length stop at the window before
	 * Pi's overflow recovery); such a reply is directly followed by the retry's reply. The file's messages when the hook has not run
	 * since the session was loaded, or its last message is not found in the file.
	 */
	function liveConversationFromSession(file: LiveContextMessage[]): LiveContextMessage[] {
		const seen = currentContextView?.rawMessages;
		const last = seen?.at(-1);
		if (!seen || !last) return file;
		const key = JSON.stringify(last);
		for (let index = file.length - 1; index >= 0; index--) {
			const message = file[index]!;
			if (message === last || (message.role === last.role && message.timestamp === last.timestamp && JSON.stringify(message) === key)) {
				// A reply directly followed by another reply was retried, and Pi dropped it (the retry's
				// context call sees the same messages as the failed request's).
				const tail = file.slice(index + 1).filter((message, at, all) => !(message.role === "assistant" && all[at + 1]?.role === "assistant"));
				return [...seen, ...tail];
			}
		}
		return file;
	}

	/**
	 * The next request as the session now stands, with the current projection applied, so an
	 * edit accepted since the last request counts. Calibrated like the reminders. `undefined`
	 * when the projection cannot be placed on the session's messages: the raw history would
	 * overstate the request by everything the edits removed (q53: 268k for a 64k request).
	 */
	function estimateNextRequestFromSession(ctx: ExtensionContext): number | undefined {
		const file = sessionRawMessages(ctx);
		const live = liveConversationFromSession(file);
		const projected = projectedSessionMessages(ctx, live) ?? (live === file ? undefined : projectedSessionMessages(ctx, file));
		if (!projected) return undefined;
		let effective = selectContextVisibleMessages(projected.messages);
		if (editingMode === "clm") effective = capObservations(effective, observationCap);
		const anchoredTexts = state.enabled
			? collectActiveAnchoredNotices(effective, anchoredNotices, activeNoticeMinRevision()).map((item) => item.content)
			: [];
		return estimateRequestTokens(ctx, withManagedContinuity(effective, continuityMessage(ctx, effective)), anchoredTexts);
	}

	/** Calibrated sizes for status text: the next request, and raw vs sent messages. */
	function sizeFigures(ctx: ExtensionContext): {
		next?: number;
		observed?: number;
		budget?: number;
		budgetSource?: "config" | "model-window";
		raw?: number;
		sent?: number;
	} {
		const resolved = resolveBudget(budgetPolicy, ctx.model?.contextWindow);
		const reading = lastBudgetReading && resolved && lastBudgetReading.budget === resolved.budget ? lastBudgetReading : undefined;
		const factor = calibrator.factor;
		const measured = currentContextView !== undefined;
		// After /clm reset or a native compaction, estimate the rebuilt context instead.
		const replaced = projectionReplaced && !measured;
		// Before the first request of this runtime (e.g. after resume), sizes come from the
		// session: the provider's count of the last request, and a rebuilt snapshot.
		const snapshot = measured ? currentContextView! : contextSnapshot(ctx);
		const snapshotAnchoredTexts = state.enabled
			? collectActiveAnchoredNotices(snapshot.effectiveMessages, anchoredNotices, activeNoticeMinRevision()).map((item) => item.content)
			: [];
		const sessionObserved = reading || replaced ? undefined : lastProviderReportedTokens(snapshot.rawMessages ?? []);
		const sessionObservedStale = sessionObserved !== undefined && state.checkpoint !== undefined &&
			sessionObserved.index < state.checkpoint.sourceMessageCount;
		return {
			// Without a reading for the current budget (e.g. just after a settings change), estimate
			// the next request from the context snapshot the same way the reading does.
			next: reading?.estimated ?? (measured || replaced ? estimateRequestTokens(ctx, snapshot.effectiveMessages, snapshotAnchoredTexts) : undefined),
			observed: reading ? (reading.observedStale ? undefined : reading.observed) : sessionObservedStale ? undefined : sessionObserved?.tokens,
			budget: resolved?.budget,
			budgetSource: resolved?.source,
			raw: snapshot ? Math.round(snapshot.rawTokens * factor) : undefined,
			sent: snapshot ? Math.round(snapshot.effectiveTokens * factor) : undefined,
		};
	}

	/** Footer: `clm 346k / 1.0m · r2` (calibrated estimate of the next request against the budget). */
	function clmFooterText(ctx: ExtensionContext): string {
		if (!state.enabled) return `clm off · r${state.revision}`;
		const { next, observed, budget } = sizeFigures(ctx);
		const shown = next ?? observed;
		const size = shown === undefined ? "" : ` ${formatTokens(shown)}${budget ? ` / ${formatTokens(budget)}` : ""}`;
		return `clm${size} · r${state.revision}`;
	}

	function settingsSummary(ctx: ExtensionContext): string {
		const changed = changedSettings(baseSettings, settings);
		if (changed.length === 0) return "settings: defaults";
		return `settings: ${changed.map((key) => {
			const item = CLM_SETTINGS.find((candidate) => candidate.key === key)!;
			return `${item.label.toLowerCase()} ${item.format(settings, { modelWindow: ctx.model?.contextWindow })}`;
		}).join(" · ")}`;
	}

	function warnings(): string[] {
		const lines: string[] = [];
		if (options.settingsFileWarning) lines.push(`⚠ ${options.settingsFileWarning}`);
		if (settingsWarning) lines.push(`⚠ ${settingsWarning}`);
		if (steeringError) lines.push(`⚠ steering document not loaded: ${steeringError}`);
		if (state.lastOutcome?.kind === "rejected") lines.push(`⚠ last edit rejected: ${state.lastOutcome.message}`);
		return lines;
	}

	/** `/clm status`: three lines — size against budget, edits, settings — plus any warnings. */
	function shortStatus(ctx: ExtensionContext): string {
		const { next, observed, budget, raw, sent } = sizeFigures(ctx);
		const of = (tokens: number) => `${budget ? ` of ${formatTokens(budget)} budget (${Math.round((tokens / budget) * 100)}%)` : ""}`;
		const size = next !== undefined
			? `next request ~${formatTokens(next)}${of(next)}`
			: observed !== undefined
				? `last request ${formatTokens(observed)}${of(observed)}, provider count`
				: `${budget ? `budget ${formatTokens(budget)} · ` : ""}no request measured yet`;
		const head = !state.enabled
			? `CLM off · r${state.revision} · the model sees the raw transcript (/clm on)`
			: `CLM on · r${state.revision} · ${size}`;
		const saved = raw && sent !== undefined && raw > sent ? ` (−${Math.round(((raw - sent) / raw) * 100)}%)` : "";
		const outcome = state.lastOutcome
			? ` · last ${state.lastOutcome.kind === "applied" ? "edit" : state.lastOutcome.kind} ${new Date(state.lastOutcome.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`
			: " · no edits yet";
		const messages = raw !== undefined && sent !== undefined ? `messages ~${formatTokens(sent)} sent of ~${formatTokens(raw)} raw${saved}` : "no messages yet";
		return [head, `${messages}${outcome}`, `${settingsSummary(ctx)} · /clm for the panel`, ...warnings()].join("\n");
	}

	/** Grouped details: the text form of the panel's settings page. */
	function settingsDetails(ctx: ExtensionContext): string[] {
		const { next, observed, budget } = sizeFigures(ctx);
		const window = ctx.model?.contextWindow;
		const active = activeContinuityAnnotations(annotations).length;
		const archived = annotations.filter((annotation) => annotation.retention === "archive" && annotation.resolvedAt === undefined).length;
		return [
			`Size      ${[
				next !== undefined ? `next request ~${formatTokens(next)}${budget ? ` of ${formatTokens(budget)}` : ""}` : budget ? `budget ${formatTokens(budget)}` : undefined,
				observed !== undefined ? `last request ${formatTokens(observed)} (provider count)` : undefined,
				next === undefined ? "next request not measured yet" : undefined,
			].filter(Boolean).join(" · ")}`,
			calibrator.sampleCount === 0
				? `          estimate not calibrated yet (characters ÷ 4 until the provider reports a size)`
				: `          estimate ×${calibrator.factor.toFixed(2)}, calibrated from ${calibrator.sampleCount} provider count${calibrator.sampleCount === 1 ? "" : "s"}`,
			`Compact   ${nativeCompaction === "on" ? "Pi's automatic compaction, unchanged" : nativeCompaction === "off" ? "Pi's automatic compaction off" : `at Pi's threshold${compactionThreshold !== undefined ? ` (${formatTokens(compactionThreshold)})` : ""} the model compacts first, Pi's compaction is the fallback`}`,
			// The steering hash identifies an experiment arm exactly (matches `sha256sum`).
			`Records   prefix reuse ${recorder ? "on" : "off"} (read-only: set at startup with "stats" or PI_CLM_STATS)`,
			...(steering ? [`Prompt    steering ${steering.name} (sha256sum ${steering.hash}…) · ${steering.path}`] : []),
			`Files     mirror ${store ? shortPath(store.filePath) : "unavailable"} (full path: /clm path)`,
			`          annotations ${annotations.length === 0 ? "none" : `${active} continuity/pin · ${archived} archive · ${annotations.length} total`}${maxTokensLifts > 0 ? ` · max_tokens clamp lifted on ${maxTokensLifts} request${maxTokensLifts === 1 ? "" : "s"}` : ""}`,
			...warnings(),
		];
	}

	function settingsText(ctx: ExtensionContext): string {
		const rows = [
			`CLM editing: ${state.enabled ? "on" : "off"}`,
			...CLM_SETTINGS.map((item) => `${item.label.padEnd(18)} ${item.format(settings, { modelWindow: ctx.model?.contextWindow })}${changedSettings(baseSettings, settings).includes(item.key) ? "  (changed)" : ""}`),
		];
		return [...settingsDetails(ctx), "", ...rows, "", `Change with /clm config <${CLM_SETTING_COMMAND_KEYS.join("|")}> <value>, or /clm config reset.`].join("\n");
	}

	function settingsController(ctx: ExtensionCommandContext): ViewerSettingsController {
		return {
			items: () => [
				{
					id: "editing",
					label: "CLM editing",
					value: state.enabled ? "on" : "off",
					choices: ["on", "off"],
					description: "Off: the model sees the raw transcript and the mirror is not offered. Same as /clm on | off.",
				},
				...CLM_SETTINGS.map((item) => {
					const value = item.format(settings, { modelWindow: ctx.model?.contextWindow });
					const choices = item.choices && !item.choices.includes(value) ? [value, ...item.choices] : item.choices;
					return {
						id: item.key,
						label: changedSettings(baseSettings, settings).includes(item.key) ? `${item.label} •` : item.label,
						value,
						description: `${item.description} Default: ${item.format(baseSettings, { modelWindow: ctx.model?.contextWindow })}.`,
						...(choices ? { choices } : {}),
						...(item.placeholder ? { placeholder: item.placeholder } : {}),
					};
				}),
				{
					id: "reset",
					label: "Reset to defaults",
					value: Object.keys(settingsOverrides).length === 0 ? "nothing changed" : `${Object.keys(settingsOverrides).length} changed`,
					choices: Object.keys(settingsOverrides).length === 0 ? undefined : [`${Object.keys(settingsOverrides).length} changed`, "reset now"],
					description: "Drop this session's changes; the settings file and environment defaults apply again.",
				},
			],
			apply: (id, value) => {
				try {
					if (id === "editing") {
						setEnabled(value === "on", ctx);
					} else if (id === "reset") {
						if (value === "reset now") resetSettings(ctx);
					} else {
						// Cycled labels like "10k chars" parse like typed values.
						changeSetting(id, value.replace(/ chars.*$/, ""), ctx);
					}
					return undefined;
				} catch (error) {
					return error instanceof Error ? error.message : String(error);
				}
			},
			summary: () => settingsDetails(ctx),
		};
	}

	function setEnabled(enabled: boolean, ctx: ExtensionContext): void {
		if (enabled === state.enabled) return;
		if (enabled) {
			persistOutcome({ ...state, enabled: true, event: { kind: "enabled", at: new Date().toISOString() } });
		} else {
			persistOutcome({ ...state, enabled: false, event: { kind: "disabled", at: new Date().toISOString() } });
			lifecycleEpoch++;
			stagedNotices = undefined;
			carriedNotices = undefined;
			turnBaseline = undefined;
			currentContextView = undefined;
		}
		updateStatus(ctx);
	}

	function updateStatus(ctx: ExtensionContext): void {
		ctx.ui.setStatus(
			STATUS_KEY,
			editingMode === "clm" ? clmFooterText(ctx) : outcomeText(state, observedUsage, currentContextView),
		);
	}

	/** Record the provider-reported size of the first request served by a new revision. */
	function captureObservedUsage(ctx: ExtensionContext): void {
		if (awaitObservationForRevision === undefined) return;
		if (awaitObservationForRevision !== state.revision) {
			awaitObservationForRevision = undefined;
			return;
		}
		const usage = ctx.getContextUsage?.();
		if (!usage || usage.tokens === null || usage.percent === null) return;
		observedUsage = { revision: state.revision, tokens: usage.tokens, percent: usage.percent };
		awaitObservationForRevision = undefined;
		updateStatus(ctx);
	}

	function rememberCheckpoint(checkpoint: ProjectionCheckpoint | undefined): void {
		if (!checkpoint) return;
		checkpointHistory = [
			...checkpointHistory.filter((candidate) => candidate.revision !== checkpoint.revision),
			checkpoint,
		].sort((left, right) => left.revision - right.revision);
	}

	function persist(nextState: typeof state): void {
		pi.appendEntry(LIVE_CONTEXT_STATE, nextState);
		state = nextState;
		rememberCheckpoint(state.checkpoint);
	}

	/** Persistence must succeed before activating even a slim state transition. */
	function persistOutcome(nextState: typeof state): void {
		pi.appendEntry(LIVE_CONTEXT_STATE, toOutcomeEntry(nextState));
		state = nextState;
	}

	async function replaceStore(ctx: ExtensionContext): Promise<void> {
		await store?.cleanup().catch(() => undefined);
		store = undefined;
		const sessionId = ctx.sessionManager.getSessionId();
		try {
			const mirrorParent = join(getAgentDir(), "pi-clm", "mirrors");
			try {
				store = await MirrorStore.create(sessionId, mirrorParent, undefined, {
					legacyParentDirectories: [tmpdir()],
				});
			} catch (primaryError) {
				const code = (primaryError as NodeJS.ErrnoException).code;
				if (code === "EACCES" || code === "EROFS" || code === "EPERM") {
					// Read-only agent directory: fall back to the OS temp directory so mirroring still works.
					store = await MirrorStore.create(sessionId, tmpdir());
				} else {
					throw primaryError;
				}
			}
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			pendingNotice = `[LIVE CONTEXT] Could not initialize the private mirror: ${message}`;
			ctx.ui.notify(pendingNotice, "error");
		}
	}

	function restore(ctx: ExtensionContext): void {
		lifecycleEpoch++;
		const branch = ctx.sessionManager.getBranch() as ContinuitySessionEntryLike[];
		state = reconstructLiveContextState(branch);
		checkpointHistory = reconstructLiveContextHistory(branch)
			.flatMap((snapshot) => snapshot.checkpoint ? [snapshot.checkpoint] : [])
			.filter((checkpoint, index, checkpoints) =>
				checkpoints.findIndex((candidate) => candidate.revision === checkpoint.revision) === index,
			)
			.sort((left, right) => left.revision - right.revision);
		annotations = reconstructLiveContextAnnotations(branch);
		anchoredNotices = reconstructAnchoredNotices(branch);
		stagedNotices = undefined;
		carriedNotices = undefined;
		restoreSettings(branch);
		turnBaseline = undefined;
		currentContextView = undefined;
		observedUsage = undefined;
		awaitObservationForRevision = undefined;
		invalidationStreak = 0;
		compositionWarned = false;
		revivalFailedAt = undefined;
		autoCompact = undefined;
		lastRequestRevision = undefined;
		continuitySize.reset();
		budgetTracker.reset();
		lastBudgetReading = undefined;
		projectionReplaced = false;
		lastRealPromptKey = undefined;
		warmCandidatePromptKeys.clear();
		calibrator.reset();
		recorder?.restore(branch);
		updateStatus(ctx);
	}

	/** The /clm-compact prompt sent automatically at Pi's threshold, or undefined if it cannot be sent. */
	function autoCompactPrompt(ctx: ExtensionContext, current: number, threshold: number): string | undefined {
		if (!store) return undefined;
		let template: string;
		try {
			template = loadCompactPrompt(settings.compactPrompt);
		} catch {
			return undefined;
		}
		const { budget } = sizeFigures(ctx);
		return buildCompactPrompt(template, {
			mirror: store.filePath,
			current,
			budget,
			instructions:
				`pi-clm sent this automatically: the context is near the model's window, where Pi compacts (above ${formatTokens(threshold)} tokens). ` +
				"If the context stays above that, Pi's own summary will replace the older history.",
		});
	}

	/**
	 * Pi's own size for the request about to be sent: the last reply's reported usage plus an
	 * estimate of the messages after it (Pi's estimateContextTokens), unless an edit was
	 * accepted since that reply; then the edited request is estimated instead.
	 */
	function piRuleSize(ctx: ExtensionContext, effective: readonly LiveContextMessage[]): { size: number; source: "pi" | "estimate" } {
		const editedSinceReply = lastRequestRevision !== undefined && state.revision !== lastRequestRevision;
		let lastAssistant = -1;
		for (let index = effective.length - 1; index >= 0; index--) {
			const message = effective[index] as { role?: string; stopReason?: string; usage?: unknown };
			if (message.role === "assistant" && message.usage && message.stopReason !== "aborted" && message.stopReason !== "error") {
				lastAssistant = index;
				break;
			}
		}
		if (editedSinceReply || lastAssistant < 0) {
			return { size: estimateRequestTokens(ctx, [...effective]), source: "estimate" };
		}
		const usage = (effective[lastAssistant] as unknown as { usage: Parameters<typeof calculateContextTokens>[0] }).usage;
		const trailing = asAgentMessages(effective.slice(lastAssistant + 1)).reduce((total, message) => total + estimateTokens(message), 0);
		return { size: calculateContextTokens(usage) + trailing, source: "pi" };
	}

	/** Start an automatic /clm-compact when Pi's rule says compact (see the context hook). */
	function startAutoCompactFromPiRule(ctx: ExtensionContext, effective: readonly LiveContextMessage[]): void {
		const window = ctx.model?.contextWindow;
		if (!window || !piCompaction) return;
		const { size, source } = piRuleSize(ctx, effective);
		const settings = { ...DEFAULT_COMPACTION_SETTINGS, enabled: true, reserveTokens: piCompaction.reserveTokens };
		if (!shouldCompact(size, window, settings)) return;
		const threshold = window - piCompaction.reserveTokens;
		compactionThreshold = threshold;
		const prompt = autoCompactPrompt(ctx, size, threshold);
		// If even this request cannot carry the prompt, nothing pre-send is left to pi-clm: Pi's
		// own handling (its threshold event or its overflow recovery) takes it from here.
		if (!prompt || size + estimateTextTokens(prompt) + AUTO_COMPACT_HEADROOM > window) return;
		autoCompact = { revision: state.revision, requests: 0, failures: 0, threshold };
		recordCompaction(ctx, "clm-compact", size, source, threshold);
		ctx.ui.notify(`pi-clm: the context is near the window (~${formatTokens(size)} of ${formatTokens(window)}); asking the model to compact it.`, "info");
	}

	/** Record an automatic /clm-compact or a fallback to Pi's compaction, so their frequency is in the session file. */
	function recordCompaction(ctx: ExtensionContext, kind: "clm-compact" | "pi-compaction", tokens: number, source: "pi" | "estimate", threshold: number): void {
		pi.appendEntry(LIVE_CONTEXT_COMPACTION, {
			version: 1,
			kind,
			revision: state.revision,
			// Pi's own measure, or pi-clm's estimate when an edit was accepted after the last reply.
			tokens,
			source,
			threshold,
			window: ctx.model?.contextWindow,
			at: new Date().toISOString(),
		});
	}

	function queueOutcomeNotice(message: string): void {
		pendingNotice = `[LIVE CONTEXT] ${message}`;
	}

	/**
	 * The branch begins at an entry whose parent never reached the session file: Pi keeps an
	 * entry it failed to write (e.g. on a full disk), and later entries name it as their parent,
	 * so on resume the rebuilt history stops there and everything before it is missing.
	 */
	function branchLostEntries(ctx: ExtensionContext): boolean {
		const parentId = ctx.sessionManager.getBranch()[0]?.parentId;
		return typeof parentId === "string" &&
			typeof ctx.sessionManager.getEntry === "function" &&
			ctx.sessionManager.getEntry(parentId) === undefined;
	}

	function findHistoricalRecovery(ctx: ExtensionContext, rawMessages: LiveContextMessage[]): {
		target: ProjectionCheckpoint;
		recovery: Extract<ProjectionRecovery, { valid: true }>;
	} | undefined {
		if (state.checkpoint || state.lastOutcome?.kind !== "reset" || revivalFailedAt === state.revision) return undefined;
		// Resets may carry a description after the reason. A shorter history is revived only
		// when the session file lost entries; otherwise it was shortened on purpose.
		const mismatch = state.lastOutcome.message.startsWith(PROJECTION_PREFIX_MISMATCH_REASON);
		const lostHistory = branchLostEntries(ctx);
		if (!mismatch && !(lostHistory && state.lastOutcome.message.startsWith(PROJECTION_SHORTER_REASON))) return undefined;

		const newestFirst = [...checkpointHistory].sort((left, right) => right.revision - left.revision);
		for (const target of newestFirst) {
			const recovery = recoverProjectionFromRetryErrors(rawMessages, target, checkpointHistory);
			if (recovery.valid && recovery.removedErrorCount > 0) return { target, recovery };
		}
		// Only the checkpoint the reset replaced is revived by its edit boundary.
		const newest = newestFirst[0];
		const recovery = newest ? recoverProjectionAtEditBoundary(rawMessages, newest, { lostHistory }) : undefined;
		if (newest && recovery?.valid) return { target: newest, recovery };
		revivalFailedAt = state.revision;
		return undefined;
	}

	function rebaseRecoveredProjection(
		rawMessages: LiveContextMessage[],
		target: ProjectionCheckpoint,
		recovery: Extract<ProjectionRecovery, { valid: true }>,
	): void {
		const revision = state.revision + 1;
		const at = new Date().toISOString();
		// Anchor the rebased checkpoint strictly to the recovered raw prefix rather than absorbing
		// the trailing suffix, so system deltas inside the suffix stay at the exact same cut point
		// on both the recovery turn and every subsequent turn.
		const prefixRawCount = Math.max(0, rawMessages.length - recovery.suffix.length);
		const rebasedSource = rawMessages.slice(0, prefixRawCount);
		const rebasedProjected = target.projectedMessages;
		const beforeTokens = estimateLiveContextTokens(selectContextVisibleMessages(rebasedSource));
		const afterTokens = estimateLiveContextTokens(selectContextVisibleMessages(rebasedProjected));
		const anchor = recovery.anchorRevision === undefined
			? "the session start"
			: `revision ${recovery.anchorRevision}`;
		const message = recovery.unverified === "lost-history"
			? `Recovered projection revision ${target.revision} after resume, unverified: the session file lost entries` +
				` before this branch (a write failed, e.g. on a full disk), so the rebuilt history lacks part of its source;` +
				` its edit's reply is message ${recovery.boundary} of the rebuilt history; rebased as revision ${revision}.`
			: recovery.boundary !== undefined
			? `Recovered projection revision ${target.revision} after resume${recovery.unverified ? ", unverified" : ""}:` +
				` its source ends at message ${recovery.boundary} of the rebuilt history` +
				(recovery.removedErrorCount > 0
					? `, which keeps ${recovery.removedErrorCount} failed response(s) the live conversation had dropped`
					: "") +
				(recovery.unverified === "extension-messages"
					? " (the prefix holds extension messages, which Pi timestamps differently live and in the session file)"
					: "") +
				`; rebased as revision ${revision}.`
			: `Recovered projection revision ${target.revision} after resume by reconciling` +
				` ${recovery.removedErrorCount} persisted retry error response(s) after ${anchor};` +
				` rebased as revision ${revision}.`;
		const checkpoint = createProjectionCheckpoint({
			revision,
			sourceMessages: rebasedSource,
			projectedMessages: rebasedProjected,
			beforeEstimate: beforeTokens,
			afterEstimate: afterTokens,
			estimateUnit: "tokens",
			createdAt: target.createdAt,
			originRevision: target.originRevision ?? target.revision,
			createdAtEditBoundary: Boolean(target.editTrace || target.createdAtEditBoundary),
		});
		persist({
			version: 1,
			enabled: state.enabled,
			revision,
			checkpoint,
			lastOutcome: {
				kind: "applied",
				message,
				beforeEstimate: beforeTokens,
				afterEstimate: afterTokens,
				estimateUnit: "tokens",
				at,
			},
		});
		awaitObservationForRevision = revision;
		queueOutcomeNotice(message);
	}

	function pressureNotice(ctx: ExtensionContext): string | undefined {
		const percent = ctx.getContextUsage?.()?.percent;
		const tier = pressure.observe(percent);
		if (tier === undefined || percent === null || percent === undefined) return undefined;
		return pressureNoticeText(percent, tier, store?.filePath);
	}

	/**
	 * CLM-mode reminder: absolute tokens against a configurable budget. The estimate covers
	 * the request about to be sent (system prompt + effective messages); the observed value is
	 * Pi's provider-reported size of the previous request. Both are reported, neither is
	 * relabelled as the other.
	 */
	function budgetNotice(
		ctx: ExtensionContext,
		rawMessages: LiveContextMessage[],
		modelEffectiveMessages: LiveContextMessage[],
		knownNotices: readonly string[],
	): string | undefined {
		const resolved = resolveBudget(budgetPolicy, ctx.model?.contextWindow);
		if (!resolved) {
			lastBudgetReading = undefined;
			return undefined;
		}
		const observed = lastProviderReportedTokens(rawMessages);
		// An observation is stale when the request it measured was answered inside the raw
		// prefix the active revision replaced: that context no longer exists. Deriving this
		// from positions (not from in-memory flags) keeps it correct after resume and /tree.
		const observedStale =
			observed !== undefined && state.checkpoint !== undefined && observed.index < state.checkpoint.sourceMessageCount;
		const reading: BudgetReading = {
			...resolved,
			estimated: estimateRequestTokens(ctx, modelEffectiveMessages, knownNotices),
			estimateExcludes: "tool schemas and provider framing",
			calibration: calibrator.factor,
			observed: observed?.tokens,
			observedStale,
		};
		lastBudgetReading = reading;
		projectionReplaced = false;
		const tier = budgetTracker.observe(reading, budgetTiers(budgetPolicy, reading.budget, reading.reserve));
		if (!tier) return undefined;
		return budgetNoticeText(reading, tier, store?.filePath);
	}

	function continuitySizeNotice(message: LiveContextMessage | undefined): string | undefined {
		const tokens = message ? estimateLiveContextTokens([message]) : 0;
		if (!continuitySize.observe(tokens)) return undefined;
		return (
			`[LIVE CONTEXT] Active pin/continuity annotations add about ${tokens} estimated tokens` +
			` to every model call (warning threshold ${CONTINUITY_SIZE_WARNING_TOKENS}) and sit outside` +
			" projection shrink accounting. Resolve completed annotations and prefer archive for recall-only sources."
		);
	}

	function replaceAnnotation(annotation: LiveContextAnnotation): void {
		pi.appendEntry(LIVE_CONTEXT_ANNOTATION, annotation);
		const index = annotations.findIndex((candidate) => candidate.id === annotation.id);
		if (index < 0) annotations = [...annotations, annotation];
		else annotations = annotations.map((candidate, candidateIndex) =>
			candidateIndex === index ? annotation : candidate,
		);
	}

	/**
	 * In CLM mode, managed continuity is frozen at the active context-replacement boundary
	 * (the active checkpoint revision, or the newest native compaction when no checkpoint is
	 * active) so creating/resolving annotations mid-conversation never shifts the cached prefix.
	 */
	function resolveClmContinuityBoundary(ctx: ExtensionContext): {
		annotations: LiveContextAnnotation[];
		boundaryMessages: LiveContextMessage[];
		timestamp: number;
	} | undefined {
		if (!state.enabled || annotations.length === 0) return undefined;
		const branch = ctx.sessionManager.getBranch() as ContinuitySessionEntryLike[];
		if (state.checkpoint) {
			const findStateIndex = (targetRevision: number): number => {
				for (let index = branch.length - 1; index >= 0; index--) {
					const entry = branch[index];
					if (entry?.type !== "custom" || entry.customType !== LIVE_CONTEXT_STATE) continue;
					const data = entry.data as { revision?: unknown; checkpoint?: unknown } | undefined;
					if (data && data.revision === targetRevision && data.checkpoint) return index;
				}
				return -1;
			};
			const origin = state.checkpoint.originRevision;
			const boundaryIndex = origin !== undefined
				? (() => {
					const byOrigin = findStateIndex(origin);
					return byOrigin >= 0 ? byOrigin : findStateIndex(state.revision);
				})()
				: findStateIndex(state.revision);
			if (boundaryIndex >= 0) {
				const entry = branch[boundaryIndex]!;
				const parsed = Date.parse(state.checkpoint.createdAt);
				const entryTs = typeof entry.timestamp === "string" ? Date.parse(entry.timestamp) : Number.NaN;
				return {
					annotations: reconstructLiveContextAnnotations(branch.slice(0, boundaryIndex + 1)),
					boundaryMessages: capObservations(
						selectContextVisibleMessages(state.checkpoint.projectedMessages),
						observationCap,
					),
					timestamp: Number.isFinite(parsed) ? parsed : Number.isFinite(entryTs) ? entryTs : 0,
				};
			}
		}
		for (let index = branch.length - 1; index >= 0; index--) {
			const entry = branch[index];
			if (entry?.type !== "compaction") continue;
			const rawAtCompaction = typeof entry.id === "string"
				? asLiveMessages(
					buildSessionContext(ctx.sessionManager.getEntries(), entry.id).messages,
				).filter((message) => message.role !== "system")
				: [];
			const fallbackSummary = rawAtCompaction.length === 0 ? messageFromSessionEntry(entry) : undefined;
			const boundarySource = rawAtCompaction.length > 0 ? rawAtCompaction : fallbackSummary ? [fallbackSummary] : [];
			const entryTs = typeof entry.timestamp === "string" ? Date.parse(entry.timestamp) : Number.NaN;
			return {
				annotations: reconstructLiveContextAnnotations(branch.slice(0, index + 1)),
				boundaryMessages: capObservations(selectContextVisibleMessages(boundarySource), observationCap),
				timestamp: Number.isFinite(entryTs) ? entryTs : 0,
			};
		}
		return undefined;
	}

	function activeNoticeMinRevision(): number {
		return state.checkpoint?.originRevision ?? state.revision;
	}

	function takeCarriedNotices(): AnchoredNoticeItem[] {
		if (!carriedNotices) return [];
		const items = carriedNotices.revision === state.revision ? carriedNotices.notices : [];
		carriedNotices = undefined;
		return items;
	}

	function makeNoticeItem(content: string, kind: AnchoredNoticeKind, timestamp: number): AnchoredNoticeItem {
		return { content, timestamp, kind };
	}

	/**
	 * If any currently active pin (whether created before or after the frozen boundary) lacks
	 * its verbatim source in `effectiveMessages`, is not already embedded in the frozen leading
	 * continuity header, and is not already carried by an inline `live_context_annotate` tool
	 * result or an already-anchored restoration notice, append its exact text as a trailing
	 * restoration notice without mutating the frozen leading header.
	 */
	function missingActivePinNotice(
		ctx: ExtensionContext,
		effectiveMessages: readonly LiveContextMessage[],
		activeAnchored: readonly AnchoredNoticeItem[] = [],
	): string | undefined {
		if (editingMode !== "clm") return undefined;
		const activePins = activeContinuityAnnotations(annotations).filter((annotation) => annotation.retention === "pin");
		if (activePins.length === 0) return undefined;
		const boundary = resolveClmContinuityBoundary(ctx);
		const boundaryActiveIds = boundary
			? new Set(activeContinuityAnnotations(boundary.annotations).map((annotation) => annotation.id))
			: new Set<string>();
		const boundaryHashes = boundary
			? new Set(boundary.boundaryMessages.map(sourceContentHash))
			: new Set<string>();
		const currentHashes = new Set(effectiveMessages.map(sourceContentHash));
		const anchoredTexts = activeAnchored.map((item) => item.content);
		const entries = ctx.sessionManager.getEntries() as ContinuitySessionEntryLike[];
		const sections: string[] = [];
		for (const annotation of activePins) {
			// Skip if the pinned source is still present in effectiveMessages.
			if (currentHashes.has(annotation.source.contentHash)) continue;
			const entry = findEntryById(entries, annotation.source.entryId);
			try {
				const source = validateAnnotationSource(annotation, entry);
				const renderedSource = renderMessage(source);
				// Skip if a kept live_context_annotate tool result still carries the exact verbatim block.
				if (hasInlinePinnedSource(effectiveMessages, renderedSource)) continue;
				// Skip if an anchored restoration notice woven into this request already carries the exact block.
				const anchoredVerbatimBlock = `  <live-context-pinned-source>\n${renderedSource}\n  </live-context-pinned-source>`;
				if (anchoredTexts.some((text) => text.includes(anchoredVerbatimBlock))) continue;
				// Skip if the frozen leading continuity header already embedded this pin's verbatim source
				// (formatContinuityMessage omits the block when the source or inline block was visible at the boundary).
				const embeddedInFrozenHeader =
					boundary !== undefined &&
					boundaryActiveIds.has(annotation.id) &&
					!boundaryHashes.has(annotation.source.contentHash) &&
					!hasInlinePinnedSource(boundary.boundaryMessages, renderedSource);
				if (embeddedInFrozenHeader) continue;
				sections.push(
					`- [${annotation.id}] pin: ${annotation.title}`,
					`  Exact pinned source (${annotation.source.role}):`,
					"  <live-context-pinned-source>",
					renderedSource,
					"  </live-context-pinned-source>",
				);
			} catch (error) {
				const unavailableLine = `- [${annotation.id}] Pin unavailable: ${error instanceof Error ? error.message : String(error)}`;
				if (anchoredTexts.some((text) => text.includes(unavailableLine))) continue;
				sections.push(unavailableLine);
			}
		}
		if (sections.length === 0) return undefined;
		return [
			"[LIVE CONTEXT PIN RESTORATION — pinned source was removed from the active context]",
			...sections,
		].join("\n");
	}

	function continuityMessage(ctx: ExtensionContext, effectiveMessages: LiveContextMessage[]): LiveContextMessage | undefined {
		if (editingMode === "clm") {
			const boundary = resolveClmContinuityBoundary(ctx);
			if (!boundary) return undefined;
			const content = formatContinuityMessage({
				annotations: boundary.annotations,
				entries: ctx.sessionManager.getEntries() as ContinuitySessionEntryLike[],
				effectiveMessages: boundary.boundaryMessages,
			});
			if (!content) return undefined;
			return {
				role: "custom",
				customType: CONTINUITY_MESSAGE_TYPE,
				content,
				display: false,
				timestamp: boundary.timestamp,
			};
		}
		const content = formatContinuityMessage({
			annotations,
			entries: ctx.sessionManager.getEntries() as ContinuitySessionEntryLike[],
			effectiveMessages,
		});
		if (!content) return undefined;
		return {
			role: "custom",
			customType: CONTINUITY_MESSAGE_TYPE,
			content,
			display: false,
			timestamp: Date.now(),
		};
	}

	function withManagedContinuity(
		effectiveMessages: LiveContextMessage[],
		managedContinuity: LiveContextMessage | undefined,
	): LiveContextMessage[] {
		if (!managedContinuity) return effectiveMessages;
		// Leading continuity preserves the serialized request prefix as conversation
		// turns are appended, provided the annotation snapshot remains unchanged.
		return editingMode === "clm"
			? [managedContinuity, ...effectiveMessages]
			: [...effectiveMessages, managedContinuity];
	}

	pi.on("resources_discover", () => ({
		skillPaths: editingMode === "clm" ? [] : [join(EXTENSION_DIR, "skills")],
	}));

	pi.registerTool({
		name: "live_context_annotate",
		label: "Live Context Annotate",
		description:
			editingMode === "clm"
				? "Create, resolve, or list branch-local continuity annotations. Create uses a current mirror block ID or active Pi entry ID. pin keeps a bounded exact textual source visible (delivered inline if already off-context); continuity keeps a durable reason/next-action pointer; archive is recall-only. In CLM mode, the leading continuity header updates at the next context edit or compaction to keep prompt caches stable."
				: "Create, resolve, or list branch-local continuity annotations. Create uses a current mirror block ID or active Pi entry ID. pin keeps a bounded exact textual source visible; continuity keeps a durable reason/next-action pointer; archive is recall-only.",
		promptSnippet: "Create, resolve, or list durable annotations for exact context sources",
		promptGuidelines: [
			"Use live_context_annotate before compacting an exact source that future work must preserve; choose pin only when its exact text must remain visible, continuity for a visible obligation and recall pointer, or archive for recall-only provenance.",
			...(editingMode === "clm" ? [] : ["A live_context_annotate call does not justify broad compression: keep LIVE_CONTEXT.md edits surgical and preserve complete user/assistant exchanges by default."]),
		],
		parameters: AnnotationParameters,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const branch = ctx.sessionManager.getBranch() as ContinuitySessionEntryLike[];
			annotations = reconstructLiveContextAnnotations(branch);
			if (params.action === "list") {
				const display = annotations.slice(-50);
				const lines = display.map((annotation) => {
					const status = annotation.resolvedAt ? `resolved ${annotation.resolvedAt}` : "active";
					return `[${annotation.id}] ${annotation.retention} · ${status} · ${annotation.title}\n  source ${annotation.source.entryId} · next: ${annotation.futureAction}`;
				});
				if (annotations.length > display.length) lines.unshift(`${annotations.length - display.length} older annotations omitted.`);
				return {
					content: [{ type: "text", text: lines.length > 0 ? lines.join("\n") : "No live-context annotations on this branch." }],
					details: { annotations: display, total: annotations.length },
				};
			}

			if (params.action === "resolve") {
				const id = requiredToolText(params.id, "id");
				const existing = annotations.find((annotation) => annotation.id === id);
				if (!existing) throw new Error(`Annotation ${id} is not available on the active branch.`);
				if (existing.resolvedAt) throw new Error(`Annotation ${id} is already resolved.`);
				const resolved = resolveAnnotation(existing, params.resolution?.replace(/\s+/g, " ").trim());
				replaceAnnotation(resolved);
				const resolveText = editingMode === "clm"
					? `Resolved ${resolved.id}: ${resolved.title}. Treat this resolution as authoritative; any earlier frozen continuity header or pin restoration notice will drop it at the next context edit or compaction.`
					: `Resolved ${resolved.id}: ${resolved.title}`;
				return {
					content: [{ type: "text", text: resolveText }],
					details: { annotation: resolved },
				};
			}

			const sourceInput = requiredToolText(params.source, "source");
			const title = requiredToolText(params.title, "title");
			const reason = requiredToolText(params.reason, "reason");
			const futureAction = requiredToolText(params.futureAction, "futureAction");
			const retention = params.retention as LiveContextRetention | undefined;
			if (!retention) throw new Error("retention is required.");

			let sourceEntry = findEntryById(branch, sourceInput);
			let sourceMessage = messageFromSessionEntry(sourceEntry);
			if (!sourceMessage) {
				const block = turnBaseline?.snapshot.blocks.find((candidate) => candidate.id === sourceInput);
				if (!block) {
					throw new Error(
						`Source ${sourceInput} is neither an active-branch Pi entry nor a block in the current live-context mirror.`,
					);
				}
				sourceMessage = block.source;
				sourceEntry = findSourceEntry(branch, sourceMessage);
			}
			if (!sourceEntry || typeof sourceEntry.id !== "string" || !sourceMessage) {
				throw new Error("The selected mirror block does not map to a durable Pi session entry.");
			}
			if (isExcludedBashMessage(sourceMessage)) {
				throw new Error("Excluded bash executions cannot be annotated or re-admitted into context.");
			}
			if (retention === "pin") {
				const sourceTokens = estimateLiveContextTokens([sourceMessage]);
				if (sourceTokens > MAX_PIN_SOURCE_TOKENS) {
					throw new Error(
						`The source is about ${sourceTokens} tokens; pin is limited to ${MAX_PIN_SOURCE_TOKENS}. Use continuity or archive instead.`,
					);
				}
			}
			const sourceHash = sourceContentHash(sourceMessage);
			const annotation = createAnnotation({
				existingIds: annotations.map((candidate) => candidate.id),
				source: {
					sessionId: ctx.sessionManager.getSessionId(),
					entryId: sourceEntry.id,
					revision: state.revision,
					contentHash: sourceHash,
					role: sourceMessage.role,
				},
				title,
				reason,
				futureAction,
				retention,
			});
			replaceAnnotation(annotation);
			let text = `Created ${annotation.retention} annotation ${annotation.id} for ${annotation.source.role} entry ${annotation.source.entryId}.`;
			let pinnedSourceIncluded = false;
			if (editingMode === "clm" && retention === "pin") {
				const visibleMessages = currentContextView?.effectiveMessages
					?? turnBaseline?.effectiveMessages
					?? contextSnapshot(ctx).effectiveMessages;
				const alreadyVisible = visibleMessages.some((message) => sourceContentHash(message) === sourceHash);
				if (!alreadyVisible) {
					pinnedSourceIncluded = true;
					text += `\nExact pinned source (${annotation.source.role}):\n<live-context-pinned-source>\n${renderMessage(sourceMessage)}\n</live-context-pinned-source>`;
				}
			}
			return {
				content: [{ type: "text", text }],
				details: { annotation, ...(pinnedSourceIncluded ? { pinnedSourceIncluded: true } : {}) },
			};
		},
	});

	pi.registerTool({
		name: "live_context_recall",
		label: "Live Context Recall",
		description: `Recall the exact textual source for a branch-local annotation by ID. Output is bounded to ${MIN_RECALL_TOKENS}-${MAX_RECALL_TOKENS} estimated tokens (default ${DEFAULT_RECALL_TOKENS}) and validated against the durable Pi entry's content hash.`,
		promptSnippet: "Recall a bounded exact source from a durable live-context annotation",
		promptGuidelines: [
			"Use live_context_recall only when an active continuity pointer or archived source is needed; request the smallest useful maxTokens bound.",
		],
		parameters: RecallParameters,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const branchAnnotations = reconstructLiveContextAnnotations(
				ctx.sessionManager.getBranch() as ContinuitySessionEntryLike[],
			);
			const annotation = branchAnnotations.find((candidate) => candidate.id === params.id);
			if (!annotation) throw new Error(`Annotation ${params.id} is not available on the active branch.`);
			const entries = ctx.sessionManager.getEntries() as ContinuitySessionEntryLike[];
			const entry = findEntryById(entries, annotation.source.entryId);
			const source = validateAnnotationSource(annotation, entry);
			const recalled = formatRecall({
				annotation,
				source,
				maxTokens: params.maxTokens ?? DEFAULT_RECALL_TOKENS,
				estimateTokens: estimateTextTokens,
			});
			return {
				content: [{ type: "text", text: recalled.text }],
				details: {
					annotationId: annotation.id,
					source: annotation.source,
					truncated: recalled.truncated,
					totalTokens: recalled.totalTokens,
					returnedTokens: recalled.returnedTokens,
				},
			};
		},
	});

	pi.registerCommand(commandName, {
		description:
			editingMode === "clm"
				? "Open the CLM panel (overview · input · edits · settings); or status, about, config [<setting> <value> | reset], on, off, reset, path"
				: "Inspect or control live context: status, on, off, reset, path",
		getArgumentCompletions(prefix: string) {
			const words = editingMode === "clm"
				? [
					...CLM_VIEW_TABS,
					"status",
					"about",
					"config",
					...CLM_SETTING_COMMAND_KEYS.map((key) => `config ${key}`),
					"config reset",
					"on",
					"off",
					"reset",
					"path",
				]
				: ["status", "on", "off", "reset", "path"];
			return words
				.filter((value) => value.startsWith(prefix))
				.map((value) => ({ value, label: value }));
		},
		handler: async (args, ctx) => handleCommand(args, ctx),
	});

	if (editingMode === "clm") {
		// A top-level command so Pi's completion shows it beside its own /compact.
		pi.registerCommand(`${commandName}-compact`, {
			description:
				"Ask the model to compact its own live context now; text after the command is passed along as instructions. (Pi's /compact summarizes the transcript and resets CLM instead.)",
			handler: async (args, ctx) => compactCommand(args, ctx),
		});
	}

	/**
	 * `/clm-compact [instructions]`: send the (configurable) compaction prompt as a user
	 * message. The model does the editing; its edit is validated and committed at turn end
	 * like any other.
	 */
	async function compactCommand(args: string, ctx: ExtensionCommandContext): Promise<void> {
		if (compactPending) {
			ctx.ui.notify("A /clm-compact is already waiting for the current run to finish.", "info");
			return;
		}
		let template: string;
		try {
			template = loadCompactPrompt(settings.compactPrompt);
		} catch (error) {
			ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
			return;
		}
		compactPending = true;
		try {
			// Measure once the agent is idle, so the size in the prompt is the one the model sees.
			if (!ctx.isIdle()) ctx.ui.notify("The model will compact its context when the current run finishes.", "info");
			const epoch = lifecycleEpoch;
			await ctx.waitForIdle();
			// A branch switch, reset, reload or /clm off while waiting: that is a different context.
			if (epoch !== lifecycleEpoch) {
				ctx.ui.notify("The live context changed while /clm-compact was waiting, so nothing was sent. Run it again if you still want it.", "warning");
				return;
			}
			const activeStore = store;
			if (!state.enabled || !activeStore) {
				ctx.ui.notify(
					!state.enabled
						? "CLM is off, so there is no live context to compact. Turn it on with /clm on."
						: "The live-context mirror is unavailable, so the model cannot edit its context.",
					"warning",
				);
				return;
			}
			const { next, observed, budget } = sizeFigures(ctx);
			// No usable measurement (e.g. just after resume): estimate the context that would be sent.
			const effective = next === undefined && observed === undefined ? contextSnapshot(ctx).effectiveMessages : undefined;
			if (effective?.length === 0) {
				ctx.ui.notify("Nothing to compact yet: the context is empty.", "warning");
				return;
			}
			const current = next ?? observed ?? estimateRequestTokens(ctx, effective ?? []);
			const prompt = buildCompactPrompt(template, { mirror: activeStore.filePath, current, budget, instructions: args });
			try {
				pi.sendUserMessage(prompt, ctx.isIdle() ? undefined : { deliverAs: "followUp" });
			} catch (error) {
				ctx.ui.notify(`/clm-compact was not sent: ${error instanceof Error ? error.message : String(error)}`, "warning");
				return;
			}
			ctx.ui.notify(`Asked the model to compact its context (now about ${formatTokens(current)} tokens).`, "info");
		} finally {
			compactPending = false;
		}
	}

	/**
	 * The exact context-hook snapshot when there is one: checkpoints anchor to that message
	 * space, which may differ from the raw session after earlier context handlers. Before
	 * the hook has run (e.g. just after resume), reconstruct its conversation-only message
	 * space from the session: newer Pi stores prompt/tool system messages outside this hook.
	 */
	function contextSnapshot(ctx: ExtensionContext): CurrentContextView & { rawMessages: LiveContextMessage[] } {
		const captured = currentContextView;
		if (captured?.rawMessages) return { ...captured, rawMessages: captured.rawMessages };
		const rawSession = sessionRawMessages(ctx);
		const sessionProjection = projectedSessionMessages(ctx, rawSession);
		const visibleRaw = selectContextVisibleMessages(rawSession);
		let effective = selectContextVisibleMessages(sessionProjection ? sessionProjection.messages : rawSession);
		if (editingMode === "clm") effective = capObservations(effective, observationCap);
		const suffix = sessionProjection
			? selectContextVisibleMessages(sessionProjection.suffix)
			: [];
		const rawTokens = estimateLiveContextTokens(visibleRaw);
		const managedContinuity = continuityMessage(ctx, effective);
		const modelEffective = withManagedContinuity(effective, managedContinuity);
		const snapshotAnchoredTokens = state.enabled
			? collectActiveAnchoredNotices(effective, anchoredNotices, activeNoticeMinRevision())
				.reduce((total, item) => total + estimateTextTokens(item.content), 0)
			: 0;
		return {
			rawMessageCount: rawSession.length,
			rawMessages: [...rawSession],
			effectiveMessages: [...modelEffective],
			suffixMessageCount: suffix.length,
			rawTokens,
			effectiveTokens:
				(sameMessageSequence(visibleRaw, modelEffective) ? rawTokens : estimateLiveContextTokens(modelEffective)) +
				snapshotAnchoredTokens,
			capturedAt: new Date().toISOString(),
		};
	}

	/** Open the panel (CLM) or viewer (conservative) on `tab`; outside the TUI, print that page. */
	async function openViewer(args: string, ctx: ExtensionCommandContext): Promise<void> {
		if (editingMode === "clm" && args.trim() === "settings" && contextMode(ctx) !== "tui") {
			ctx.ui.notify(settingsText(ctx), "info");
			return;
		}
		const current = contextSnapshot(ctx);
		const rawMessages = current.rawMessages;
		const branch = ctx.sessionManager.getBranch();
		const lastMessageTimestamp = [...branch]
			.reverse()
			.find((entry) => entry.type === "message")?.timestamp;
		const model = buildLiveContextViewModel({
			state,
			entries: branch,
			snapshotStale: Boolean(
				typeof lastMessageTimestamp === "string" && lastMessageTimestamp > current.capturedAt,
			),
			tree: ctx.sessionManager.getTree(),
			leafId: ctx.sessionManager.getLeafId(),
			mirrorPath: store?.filePath,
			current,
			rawMessages,
			sessionId: ctx.sessionManager.getSessionId(),
			sessionFile: ctx.sessionManager.getSessionFile() ?? undefined,
			mode: contextMode(ctx),
			...(editingMode === "clm"
				? { budget: resolveBudget(budgetPolicy, ctx.model?.contextWindow)?.budget }
				: {}),
		});
		await showLiveContextViewer(
			ctx,
			model,
			args,
			editingMode === "clm"
				? { tabs: CLM_VIEW_TABS, commandName, settings: settingsController(ctx) }
				: { commandName: `${commandName}-view` },
		);
	}

	// CLM mode has one entry point: `/clm` opens the panel. Conservative mode keeps its viewer command.
	if (editingMode !== "clm") {
		pi.registerCommand(`${commandName}-view`, {
			description: "Open the live-context projection viewer",
			getArgumentCompletions(prefix: string) {
				return LIVE_CONTEXT_VIEW_TABS
					.filter((value) => value.startsWith(prefix))
					.map((value) => ({ value, label: value }));
			},
			handler: async (args, ctx) => openViewer(args, ctx),
		});
	}

	async function configCommand(words: string[], ctx: ExtensionCommandContext): Promise<void> {
		const [key, ...valueWords] = words;
		if (!key) {
			await openViewer("settings", ctx);
			return;
		}
		if (key.toLowerCase() === "reset") {
			try {
				resetSettings(ctx);
				ctx.ui.notify("CLM settings reset to the defaults.", "info");
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
			}
			return;
		}
		const descriptor = settingDescriptor(key);
		if (!descriptor) {
			ctx.ui.notify(`Unknown setting "${key}". Settings: ${CLM_SETTING_COMMAND_KEYS.join(", ")}.`, "warning");
			return;
		}
		if (valueWords.length === 0) {
			ctx.ui.notify(
				`${descriptor.label}: ${descriptor.format(settings, { modelWindow: ctx.model?.contextWindow })} — ${descriptor.description}`,
				"info",
			);
			return;
		}
		try {
			ctx.ui.notify(`CLM ${changeSetting(key, valueWords.join(" "), ctx)}.`, "info");
		} catch (error) {
			ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
		}
	}

	async function handleCommand(args: string, ctx: ExtensionCommandContext): Promise<void> {
		await ctx.waitForIdle();
		const words = args.trim().split(/\s+/).filter(Boolean);
		if (editingMode === "clm") {
			// Values keep their case (steering paths); actions and setting names do not.
			const [first = "", ...rest] = words;
			const verb = first.toLowerCase();
			if (verb === "" || (CLM_VIEW_TABS as readonly string[]).includes(verb)) {
				await openViewer(verb || "overview", ctx);
				return;
			}
			if (verb === "status") {
				ctx.ui.notify(shortStatus(ctx), "info");
				return;
			}
			if (verb === "about") {
				showBanner(ctx, "about");
				return;
			}
			if (verb === "config") {
				await configCommand(rest, ctx);
				return;
			}
			if (verb === "budget") {
				await configCommand(["budget", ...rest], ctx);
				return;
			}
		}
		const [actionWord = "status"] = words.map((word) => word.toLowerCase());
		const action = actionWord;
		switch (action) {
			case "status": {
				// Conservative mode; CLM mode answers `/clm status` above.
				const active = activeContinuityAnnotations(annotations).length;
				const archived = annotations.filter(
					(annotation) => annotation.retention === "archive" && annotation.resolvedAt === undefined,
				).length;
				ctx.ui.notify(
					`${statusDetails(state, store?.filePath, observedUsage, currentContextView)}\nannotations: ${active} active continuity/pin · ${archived} active archive · ${annotations.length} total`,
					"info",
				);
				return;
			}
			case "path":
				ctx.ui.notify(store?.filePath ?? "Live-context mirror is unavailable.", store ? "info" : "warning");
				return;
			case "on":
				persistOutcome({ ...state, enabled: true, event: { kind: "enabled", at: new Date().toISOString() } });
				updateStatus(ctx);
				ctx.ui.notify("Live context enabled.", "info");
				return;
			case "off":
				persistOutcome({ ...state, enabled: false, event: { kind: "disabled", at: new Date().toISOString() } });
				lifecycleEpoch++;
				stagedNotices = undefined;
				carriedNotices = undefined;
				turnBaseline = undefined;
				currentContextView = undefined;
				updateStatus(ctx);
				ctx.ui.notify("Live context disabled. Raw Pi context will be used.", "info");
				return;
			case "reset":
				persist(resetProjectionState(state, "Projection reset by user."));
				lifecycleEpoch++;
				stagedNotices = undefined;
				carriedNotices = undefined;
				turnBaseline = undefined;
				currentContextView = undefined;
				lastBudgetReading = undefined;
				projectionReplaced = true;
				updateStatus(ctx);
				ctx.ui.notify("Live-context projection reset. Raw Pi context will be used.", "info");
				return;
			default:
				break;
		}
		ctx.ui.notify(
			editingMode === "clm"
				? `Usage: /${commandName} [${CLM_VIEW_TABS.join("|")}|status|config [<setting> <value>|reset]|on|off|reset|path]`
				: `Usage: /${commandName} [status|on|off|reset|path]`,
			"warning",
		);
	}

	const bannerEnabled = editingMode === "clm" && options.banner?.enabled === true;

	/** A host that can show a header: the TUI (print/RPC hosts, and older Pi, cannot). */
	function canShowHeader(ctx: ExtensionContext): boolean {
		return contextMode(ctx) === "tui" && ctx.hasUI && typeof ctx.ui.setHeader === "function";
	}

	/** Put the banner in Pi's header for this session; where that is impossible, `about` prints it. */
	function showBanner(ctx: ExtensionContext, reason: "first-run" | "about"): void {
		if (!canShowHeader(ctx)) {
			if (reason === "about") ctx.ui.notify(bannerLines().join("\n"), "info");
			return;
		}
		ctx.ui.setHeader((_tui, theme) => bannerHeader(theme));
	}

	function showBannerIfFirstRun(ctx: ExtensionContext): void {
		if (!bannerEnabled || !canShowHeader(ctx)) return;
		if (claimFirstRun(options.banner?.markerPath ?? bannerMarkerPath(getAgentDir()))) showBanner(ctx, "first-run");
	}

	pi.on("session_start", async (_event, ctx) => {
		if (!options.piCompactionSettings) {
			try {
				const read = SettingsManager.create(ctx.cwd, getAgentDir()).getCompactionSettings();
				piCompaction = { enabled: read.enabled, reserveTokens: read.reserveTokens };
			} catch {
				piCompaction = { enabled: true, reserveTokens: DEFAULT_COMPACTION_SETTINGS.reserveTokens ?? 16_384 };
			}
		}
		pressure.reset();
		budgetTracker.reset();
		mirrorMutationSeen = false;
		restore(ctx);
		if (options.settingsFileWarning) ctx.ui.notify(`pi-clm: ${options.settingsFileWarning}`, "warning");
		if (settingsWarning) ctx.ui.notify(`pi-clm: ${settingsWarning}`, "warning");
		if (steeringError) ctx.ui.notify(`pi-clm: steering document not loaded: ${steeringError}`, "warning");
		await replaceStore(ctx);
		updateStatus(ctx);
		showBannerIfFirstRun(ctx);
	});

	pi.on("before_agent_start", async (event) => {
		if (!state.enabled || !store) return;
		const sections = [systemGuidance(store.filePath, editingMode)];
		if (steering) sections.push(steeringPromptSection(steering));
		const guidance = sections.join("\n\n");
		const options = event.systemPromptOptions as typeof event.systemPromptOptions & {
			sections?: Record<string, string>;
		};
		// A whole-prompt return freezes a forced snapshot on newer Pi, hiding later additions.
		if (options?.sections) {
			options.sections.live_context_management = guidance;
			return;
		}
		// Older Pi exposes read-only options and composes string returns instead.
		return { systemPrompt: [event.systemPrompt, guidance].join("\n\n") };
	});

	const piVersion = (piCodingAgent as { VERSION?: unknown }).VERSION;
	const piGetCurrentSystemMessage = (piAi as { getCurrentSystemMessage?: SystemMessageMerger }).getCurrentSystemMessage;
	const useContextWithSystem = supportsContextWithSystem(piVersion, piGetCurrentSystemMessage);
	const useCacheWarmingGuard = supportsCacheWarming(piVersion);

	async function handleContextTransform(
		event: { messages: AgentMessage[] },
		ctx: ExtensionContext,
		withSystem: boolean,
	): Promise<{ messages: AgentMessage[] } | undefined> {
		const observedSnapshot = withSystem ? preContextSnapshots.get(ctx) : undefined;
		if (withSystem) preContextSnapshots.delete(ctx);

		const fullMessages = asLiveMessages(event.messages);
		let baseFullMessages = fullMessages;
		let laterExtensionTail: LiveContextMessage[] = [];
		let nonTailRewriteTransition: {
			observedCanonicals: string[];
			allNonSystem: LiveContextMessage[];
		} | undefined;
		let rawMessages: LiveContextMessage[];
		if (withSystem) {
			const allNonSystem = fullMessages.filter((message) => message.role !== "system");
			if (observedSnapshot !== undefined) {
				const { messages: observedMessages, canonicals: observedCanonicals } = observedSnapshot;
				const prefixMatches =
					allNonSystem.length >= observedCanonicals.length &&
					observedCanonicals.every(
						(canonical, index) => canonicalMessage(allNonSystem[index]!) === canonical,
					);
				if (prefixMatches && allNonSystem.length > observedCanonicals.length) {
					let remainingTrailing = allNonSystem.length - observedCanonicals.length;
					let laterTailStart = fullMessages.length;
					for (let index = fullMessages.length - 1; index >= 0 && remainingTrailing > 0; index--) {
						if (fullMessages[index]!.role === "system") continue;
						remainingTrailing -= 1;
						if (remainingTrailing === 0) {
							laterTailStart = index;
							break;
						}
					}
					baseFullMessages = fullMessages.slice(0, laterTailStart);
					laterExtensionTail = fullMessages.slice(laterTailStart);
					rawMessages = observedMessages;
				} else if (prefixMatches) {
					rawMessages = allNonSystem;
				} else {
					// A later legacy `context` extension trimmed, mutated in place, redacted,
					// prepended, or inserted non-tail messages (Pi already collapsed system deltas
					// in `restoreSystemMessages()`). Switch to Phase 1 (`context`) for subsequent
					// turns, and align the transition turn's output so redactions/trims are never
					// bypassed while active projections still apply safely.
					fallbackToLegacyContextPhase = true;
					nonTailRewriteTransition = { observedCanonicals, allNonSystem };
					rawMessages = observedMessages;
				}
			} else {
				rawMessages = allNonSystem;
			}
		} else {
			rawMessages = fullMessages;
		}
		stagedNotices = undefined;
		if (!state.enabled) {
			carriedNotices = undefined;
			turnBaseline = undefined;
			continuitySize.observe(0);
			return;
		}
		if (!store) {
			turnBaseline = undefined;
			const minRevision = activeNoticeMinRevision();
			const activeAnchored = collectActiveAnchoredNotices(rawMessages, anchoredNotices, minRevision);
			const carried = takeCarriedNotices();
			const managedContinuity = continuityMessage(ctx, rawMessages);
			const sizeNotice = continuitySizeNotice(managedContinuity);
			const pinRestoreNotice = missingActivePinNotice(ctx, rawMessages, activeAnchored);
			const now = Date.now();
			const oneShots: AnchoredNoticeItem[] = sizeNotice
				? carried.filter((item) => item.kind !== "size")
				: [...carried];
			if (sizeNotice && !oneShots.some((item) => item.content === sizeNotice)) {
				oneShots.push(makeNoticeItem(sizeNotice, "size", now));
			}
			const newNoticeItems: AnchoredNoticeItem[] = [...oneShots];
			if (pinRestoreNotice) newNoticeItems.push(makeNoticeItem(pinRestoreNotice, "pin-restore", now));
			const noticeMessages = newNoticeItems.map(toNoticeMessage);
			if (newNoticeItems.length > 0) {
				stagedNotices = {
					revision: state.revision,
					epoch: lifecycleEpoch,
					notices: newNoticeItems,
					oneShots,
					countedAutoCompact: false,
				};
			}
			if (withSystem) {
				const woven = weaveNoStoreWithSystem(baseFullMessages, managedContinuity, editingMode, noticeMessages);
				const anchored = weaveAnchoredNotices(woven ?? baseFullMessages, anchoredNotices, minRevision);
				if (!woven && !anchored.changed) return undefined;
				return {
					messages: asAgentMessages(laterExtensionTail.length > 0 ? [...anchored.messages, ...laterExtensionTail] : anchored.messages),
				};
			}
			const baseOutput = [...withManagedContinuity(rawMessages, managedContinuity), ...noticeMessages];
			const anchored = weaveAnchoredNotices(baseOutput, anchoredNotices, minRevision);
			return !anchored.changed && baseOutput.length === rawMessages.length
				? undefined
				: { messages: asAgentMessages(anchored.messages) };
		}

		let effectiveMessages = rawMessages;
		let suffixMessages: LiveContextMessage[] = [];
		let projection = applyProjection(rawMessages, state.checkpoint);
		let recovered = false;

		if (!projection.valid && state.checkpoint) {
			const target = state.checkpoint;
			const retry = recoverProjectionFromRetryErrors(rawMessages, target, checkpointHistory);
			const recovery = retry.valid ? retry : recoverProjectionAtEditBoundary(rawMessages, target, { lostHistory: branchLostEntries(ctx) });
			if (recovery.valid) {
				rebaseRecoveredProjection(rawMessages, target, recovery);
				projection = recovery;
				recovered = true;
			} else {
				// Say what differs, so a reset can be diagnosed from the session alone.
				projection = { ...projection, reason: `${projection.reason} ${recovery.reason}` };
			}
		} else if (!state.checkpoint) {
			const historical = findHistoricalRecovery(ctx, rawMessages);
			if (historical) {
				rebaseRecoveredProjection(rawMessages, historical.target, historical.recovery);
				projection = historical.recovery;
				recovered = true;
			}
		}

		if (projection.valid) {
			effectiveMessages = projection.messages;
			suffixMessages = projection.suffix;
			if (state.checkpoint || recovered) {
				invalidationStreak = 0;
				compositionWarned = false;
			}
		} else {
			invalidationStreak += 1;
			persist(resetProjectionState(state, projection.reason));
			let notice = `Discarded a stale projection: ${projection.reason}`;
			if (invalidationStreak >= 2) {
				notice +=
					" Consecutive projections were invalidated before use, so further mirror edits" +
					" will keep being discarded until the raw context prefix is stable again.";
				if (!compositionWarned) {
					compositionWarned = true;
					ctx.ui.notify(compositionWarningText(), "warning");
				}
			}
			queueOutcomeNotice(notice);
		}
		const hasProjection = projection.valid && state.checkpoint !== undefined;
		const visibleRawMessages = selectContextVisibleMessages(rawMessages);
		let projectedPrefixVisible: LiveContextMessage[] = [];
		let tailVisible: LiveContextMessage[];
		if (hasProjection) {
			const projectedPrefixRaw = projection.messages.slice(0, projection.messages.length - suffixMessages.length);
			projectedPrefixVisible = selectContextVisibleMessages(projectedPrefixRaw);
			tailVisible = selectContextVisibleMessages(suffixMessages);
			if (editingMode === "clm") {
				projectedPrefixVisible = capObservations(projectedPrefixVisible, observationCap);
				tailVisible = capObservations(tailVisible, observationCap);
			}
			effectiveMessages = [...projectedPrefixVisible, ...tailVisible];
		} else {
			tailVisible = editingMode === "clm" ? capObservations(visibleRawMessages, observationCap) : visibleRawMessages;
			effectiveMessages = tailVisible;
		}
		// Learn from the provider's count of the previous request before estimating this one.
		if (editingMode === "clm") calibrator.observe(lastProviderReportedTokens(rawMessages));
		const visibleSuffixMessages = selectContextVisibleMessages(suffixMessages);
		const rawTokens = estimateLiveContextTokens(visibleRawMessages);
		const projectionTokens = sameMessageSequence(visibleRawMessages, effectiveMessages)
			? rawTokens
			: estimateLiveContextTokens(effectiveMessages);
		const managedContinuity = continuityMessage(ctx, effectiveMessages);
		const modelEffectiveMessages = withManagedContinuity(effectiveMessages, managedContinuity);
		const minRevision = activeNoticeMinRevision();
		const activeAnchored = collectActiveAnchoredNotices(
			hasProjection ? tailVisible : effectiveMessages,
			anchoredNotices,
			minRevision,
		);
		const activeAnchoredTexts = activeAnchored.map((item) => item.content);
		const activeAnchoredTokens = activeAnchored.reduce((total, item) => total + estimateTextTokens(item.content), 0);
		currentContextView = {
			rawMessageCount: rawMessages.length,
			rawMessages: [...rawMessages],
			effectiveMessages: [...modelEffectiveMessages],
			suffixMessageCount: visibleSuffixMessages.length,
			rawTokens,
			effectiveTokens:
				(managedContinuity ? estimateLiveContextTokens(modelEffectiveMessages) : projectionTokens) + activeAnchoredTokens,
			capturedAt: new Date().toISOString(),
		};
		updateStatus(ctx);

		// Extension-managed continuity stays outside the editable projection so
		// mirror compression cannot silently remove an active obligation or exact pin.
		const snapshot = renderContextDocument(effectiveMessages, {
			revision: state.revision,
			...(editingMode === "clm"
				? {
					protectedIndexes: new Set<number>(),
					// Nonce stays constant until the next accepted edit: header ids read on
					// one call remain valid on the next.
					documentSeed: `${ctx.sessionManager.getSessionId()}:${state.checkpoint?.sourceDigest ?? "raw"}`,
				}
				: {}),
		});
		try {
			await store.write(snapshot.text);
			turnBaseline = {
				rawMessages: [...rawMessages],
				effectiveMessages: [...effectiveMessages],
				snapshot,
			};
		} catch (error) {
			turnBaseline = undefined;
			const message = error instanceof Error ? error.message : String(error);
			queueOutcomeNotice(`Mirror refresh failed: ${message}`);
			ctx.ui.notify(pendingNotice ?? message, "error");
		}

		const carried = takeCarriedNotices();
		const outcomeNotice = pendingNotice;
		const sizeNotice = continuitySizeNotice(managedContinuity);
		const pinRestoreNotice = missingActivePinNotice(ctx, effectiveMessages, activeAnchored);
		// Exclude carried budget notices from `knownNoticeTexts` so a fresh higher-tier budget
		// notice that replaces the carried one is not double-counted when checking tier thresholds.
		const carriedNonBudgetTexts = carried.filter((item) => item.kind !== "budget").map((item) => item.content);
		const knownNoticeTexts = [...activeAnchoredTexts, ...carriedNonBudgetTexts, outcomeNotice, sizeNotice, pinRestoreNotice]
			.filter((notice): notice is string => Boolean(notice));
		const budgetOrPressure = editingMode === "clm"
			? budgetNotice(ctx, rawMessages, modelEffectiveMessages, knownNoticeTexts)
			: pressureNotice(ctx);
		pendingNotice = undefined;

		const now = Date.now();
		let oneShots: AnchoredNoticeItem[] = [...carried];
		const pushOneShot = (content: string | undefined, kind: AnchoredNoticeKind): void => {
			if (!content) return;
			if (kind === "budget" || kind === "size") {
				oneShots = oneShots.filter((item) => item.kind !== kind);
			}
			if (oneShots.some((item) => item.content === content)) return;
			oneShots.push(makeNoticeItem(content, kind, now));
		};
		pushOneShot(outcomeNotice, "outcome");
		pushOneShot(budgetOrPressure, "budget");
		pushOneShot(sizeNotice, "size");

		const newNoticeItems: AnchoredNoticeItem[] = [...oneShots];
		if (pinRestoreNotice) newNoticeItems.push(makeNoticeItem(pinRestoreNotice, "pin-restore", now));

		// Pi's threshold rule, applied here too (#39). Pi checks it before each model call, but in
		// a run that is one long turn it skips silently when the newest tool batch alone exceeds
		// its keepRecentTokens: it finds nothing to summarise and never fires
		// session_before_compact. Same rule, same numbers; pi-clm only stops missing it.
		if (editingMode === "clm" && nativeCompaction === "auto" && state.enabled && !autoCompact && piCompaction?.enabled) {
			startAutoCompactFromPiRule(ctx, modelEffectiveMessages);
		}
		// Pending automatic compaction (#39): send on the first request (and re-prompt once per
		// patience window if the model still has not edited), avoiding duplicate trailing prompts
		// when an anchored auto-compact prompt is already visible in the active conversation.
		let autoCompactSentRequest: number | undefined;
		if (editingMode === "clm" && autoCompact && state.revision === autoCompact.revision) {
			const hasAnchoredAutoCompact = activeAnchored.some((item) => item.kind === "auto-compact");
			const shouldPrompt =
				!hasAnchoredAutoCompact ||
				autoCompact.lastPromptRequest === undefined ||
				autoCompact.requests - autoCompact.lastPromptRequest >= AUTO_COMPACT_PATIENCE;
			if (shouldPrompt) {
				const allTexts = [...activeAnchoredTexts, ...newNoticeItems.map((item) => item.content)];
				const prompt = autoCompactPrompt(ctx, estimateRequestTokens(ctx, modelEffectiveMessages, allTexts), autoCompact.threshold);
				if (prompt) {
					newNoticeItems.push(makeNoticeItem(prompt, "auto-compact", now));
					autoCompactSentRequest = autoCompact.requests;
				}
			}
		}
		const noticeMessages: LiveContextMessage[] = newNoticeItems.map(toNoticeMessage);
		const nonSystemOutput = [...modelEffectiveMessages, ...noticeMessages];
		if (editingMode === "clm") {
			calibrator.record(
				estimateTextTokens(ctx.getSystemPrompt?.() ?? "") +
					estimateLiveContextTokens(nonSystemOutput) +
					activeAnchoredTokens,
				rawMessages.length,
			);
		}
		let countedAutoCompact = false;
		if (autoCompact) {
			autoCompact.requests += 1;
			countedAutoCompact = true;
			// The reported size is the previous request's, so it counts only if that request
			// already carried an edit accepted after the prompt: then the compaction did its job.
			const reported = lastProviderReportedTokens(rawMessages);
			if (compactionThreshold !== undefined && reported !== undefined && reported.tokens < compactionThreshold &&
				lastRequestRevision !== undefined && lastRequestRevision > autoCompact.revision) {
				autoCompact = undefined;
				countedAutoCompact = false;
			}
		}
		if (newNoticeItems.length > 0 || countedAutoCompact) {
			stagedNotices = {
				revision: state.revision,
				epoch: lifecycleEpoch,
				notices: newNoticeItems,
				oneShots,
				countedAutoCompact,
				...(autoCompactSentRequest !== undefined ? { autoCompactSentRequest } : {}),
			};
		}
		lastRequestRevision = state.revision;
		if (withSystem) {
			if (nonTailRewriteTransition) {
				const headSystem = piGetCurrentSystemMessage!(fullMessages);
				const transitionEffective = alignNonTailRewriteTransition({
					hasProjection,
					editingMode,
					observationCap,
					rawMessages,
					observedCanonicals: nonTailRewriteTransition.observedCanonicals,
					allNonSystem: nonTailRewriteTransition.allNonSystem,
					projectionMessages: projection.messages,
					suffixLength: suffixMessages.length,
					effectiveMessages,
				});
				const transitionBody = [...withManagedContinuity(transitionEffective, managedContinuity), ...noticeMessages];
				const wovenTransition = weaveAnchoredNotices(transitionBody, anchoredNotices, minRevision).messages;
				return {
					messages: asAgentMessages(headSystem ? [headSystem, ...wovenTransition] : wovenTransition),
				};
			}
			const woven = weaveWithSystemMessages({
				fullMessages: baseFullMessages,
				hasProjection,
				prefixRawCount: rawMessages.length - suffixMessages.length,
				projectedPrefixVisible,
				tailVisible,
				managedContinuity,
				editingMode,
				notices: noticeMessages,
				mergeSystemMessages: piGetCurrentSystemMessage!,
			});
			const anchored = weaveAnchoredNotices(woven ?? baseFullMessages, anchoredNotices, minRevision);
			if (!woven && !anchored.changed) return undefined;
			return {
				messages: asAgentMessages(laterExtensionTail.length > 0 ? [...anchored.messages, ...laterExtensionTail] : anchored.messages),
			};
		}
		const wovenLegacy = weaveAnchoredNotices(nonSystemOutput, anchoredNotices, minRevision).messages;
		// When running in Phase 1 fallback ahead of a later mutating `context` extension, deep-clone
		// the returned array so in-place mutations by that extension cannot corrupt `turnBaseline`
		// or `state.checkpoint.projectedMessages`.
		return {
			messages: asAgentMessages(fallbackToLegacyContextPhase ? structuredClone(wovenLegacy) : wovenLegacy),
		};
	}

	if (useContextWithSystem) {
		// Read-only observer at pi-clm's load-order position in `context`: returns undefined so
		// Pi never collapses mid-conversation system deltas, while deep-cloning + digesting the
		// pre-extension messages so `context_with_system` detects trailing appends, trims,
		// in-place mutations, prepends, or mid-list insertions by later `context` extensions.
		// Keyed by per-emit `ctx` so concurrent `emitContext()` calls never overwrite each other.
		pi.on("context", (event, ctx) => {
			if (fallbackToLegacyContextPhase) {
				return handleContextTransform(event, ctx, false);
			}
			const observed = asLiveMessages(event.messages);
			preContextSnapshots.set(ctx, {
				messages: structuredClone(observed),
				canonicals: observed.map((message) => canonicalMessage(message)),
			});
			return undefined;
		});
		// SAFETY: `context_with_system` exists in Pi >= 0.87.0; Pi 0.85 type definitions omit this overload.
		(pi.on as (
			event: string,
			handler: (event: { messages: AgentMessage[] }, ctx: ExtensionContext) => Promise<{ messages: AgentMessage[] } | undefined>,
		) => void)("context_with_system", async (event, ctx) => {
			if (fallbackToLegacyContextPhase && !preContextSnapshots.has(ctx)) return undefined;
			return handleContextTransform(event, ctx, true);
		});
	} else {
		pi.on("context", (event, ctx) => handleContextTransform(event, ctx, false));
	}

	// Pi's compaction summarizes the raw session history since its last compaction, which still
	// holds everything the model's edits removed: in long CLM runs many times the window, so the
	// summary request itself overflows and the run dies (830-question run: 22 of 25 deaths).
	// Whenever Pi's compaction goes ahead, pi-clm builds it from the view the model actually has.
	pi.on("session_before_compact", async (event, ctx) => {
		const decision = await decideCompaction(event, ctx);
		if (decision) return decision;
		return compactEditedView(event, ctx);
	});

	/** Whether Pi's compaction may run (`undefined`) or is cancelled. */
	async function decideCompaction(
		event: SessionBeforeCompactEvent,
		ctx: ExtensionContext,
	): Promise<{ cancel: true } | undefined> {
		if (editingMode !== "clm" || nativeCompaction === "on" || event.reason === "manual") return undefined;
		if (nativeCompaction === "off") {
			queueOutcomeNotice(
				`Pi's automatic compaction (${event.reason}) was cancelled: pi-clm manages this context. Edit the mirror to free space.`,
			);
			ctx.ui.notify(`pi-clm: cancelled Pi's ${event.reason} compaction (PI_CLM_NATIVE_COMPACTION=off).`, "info");
			return { cancel: true };
		}
		// auto (#39): Pi decides when to compact; pi-clm only changes what the compaction is.
		// After an overflow error the request has already failed, and /clm-compact would need
		// one more request with the same context, so Pi's own compaction runs.
		if (event.reason !== "threshold") return undefined;
		const window = ctx.model?.contextWindow;
		const reserve = event.preparation?.settings?.reserveTokens;
		if (!window || typeof reserve !== "number" || !state.enabled) return undefined;
		const threshold = window - reserve;
		compactionThreshold = threshold;
		piCompaction = { enabled: true, reserveTokens: reserve };
		// Pi's size is the last reply's reported prompt and output plus an estimate of what came
		// after it. That is right for pi-clm too unless an edit was accepted since that reply:
		// then the usage describes the old, larger context, and the edited request is estimated.
		// If the edit cannot be placed on the session's messages, Pi's (stale, larger) size is the
		// safe one: never the raw history.
		const editedSinceReply = lastRequestRevision !== undefined && state.revision !== lastRequestRevision;
		const piSize = typeof event.preparation?.tokensBefore === "number" ? event.preparation.tokensBefore : undefined;
		const estimated = editedSinceReply ? estimateNextRequestFromSession(ctx) : undefined;
		const size = estimated ?? piSize;
		if (size === undefined) return undefined;
		const sizeSource = estimated !== undefined ? "estimate" : "pi";
		// A false alarm: the edited context is already under Pi's threshold.
		if (estimated !== undefined && size < threshold) return { cancel: true };
		const prompt = autoCompactPrompt(ctx, size, threshold);
		// The next request carries the prompt with this context: if it would not fit, the model
		// cannot compact in it, and Pi's summary is the only way left. Checked on every event,
		// not only the first: while the model ignores the prompt the context keeps growing, and
		// Pi should compact before the request that would be rejected, not after it.
		const fits = prompt !== undefined && size + estimateTextTokens(prompt) + AUTO_COMPACT_HEADROOM <= window;
		if (autoCompact) {
			// The compaction turn itself carries the full context, so its size says nothing yet;
			// only an edit accepted since the prompt shows whether it helped (if it did, the
			// false-alarm check above has cancelled).
			const edited = state.revision !== autoCompact.revision;
			if (fits && !edited && autoCompact.requests < AUTO_COMPACT_PATIENCE && autoCompact.failures < AUTO_COMPACT_PATIENCE) {
				return { cancel: true };
			}
			recordCompaction(ctx, "pi-compaction", size, sizeSource, threshold);
			ctx.ui.notify(
				fits
					? "pi-clm: the model's compaction did not bring the context under the window threshold; Pi's compaction runs."
					: `pi-clm: the model has not compacted and the next request (~${formatTokens(size)} of ${formatTokens(window)}) would not fit; Pi's compaction runs.`,
				"warning",
			);
			return undefined;
		}
		if (!prompt || !fits) {
			recordCompaction(ctx, "pi-compaction", size, sizeSource, threshold);
			ctx.ui.notify(`pi-clm: the context (~${formatTokens(size)} of ${formatTokens(window)}) leaves no room for the model to compact it; Pi's compaction runs.`, "warning");
			return undefined;
		}
		// The prompt is not sent as a message: the context hook appends it as a notice (anchored
		// once a real reply lands, and re-prompted once per patience window until an edit is
		// accepted). Mid-run that is the very next request (Pi checks the threshold just before
		// it); between runs, the next user prompt's. No run is started for it, nothing waits in
		// a queue, and nothing is left over once the context is compacted.
		autoCompact = { revision: state.revision, requests: 0, failures: 0, threshold };
		recordCompaction(ctx, "clm-compact", size, sizeSource, threshold);
		ctx.ui.notify(`pi-clm: the context is near the window (~${formatTokens(size)} of ${formatTokens(window)}); asking the model to compact it instead of Pi's summary.`, "info");
		return { cancel: true };
	}

	/**
	 * Pi's compaction, built from pi-clm's view instead of the raw history: the live conversation
	 * with the saved edit applied (and tool results capped), cut by Pi's own keep-recent rule but
	 * never inside what the edit covers, summarized by Pi's own `compact()`. Pi stores the result
	 * as any compaction, and the `session_compact` handler resets the projection as before.
	 * `undefined` (Pi summarizes the raw history, as before) when pi-clm's view is the raw
	 * history anyway, or when the view cannot be built or summarized; the latter is recorded.
	 */
	async function compactEditedView(
		event: SessionBeforeCompactEvent,
		ctx: ExtensionContext,
	): Promise<{ compaction: CompactionResult } | { cancel: true } | undefined> {
		if (editingMode !== "clm" || !state.enabled || nativeCompaction === "off") return undefined;
		const preparation = event.preparation;
		const entries = event.branchEntries;
		if (!preparation || !Array.isArray(entries)) return undefined;
		const window = ctx.model?.contextWindow;
		// When pi-clm cannot build the summary, Pi's own summary of the raw history is the last
		// resort, but only if that request can fit: a raw history larger than the window is
		// certain to fail and would cost one more request. Recorded either way.
		const rawFallback = (why: string): { cancel: true } | undefined => {
			const rawTokens = [...(preparation.messagesToSummarize ?? []), ...(preparation.turnPrefixMessages ?? [])]
				.reduce((total, message) => total + estimateTokens(message), 0);
			const rawFits = !window || rawTokens < window;
			pi.appendEntry(LIVE_CONTEXT_COMPACTION, {
				version: 1,
				kind: "pi-compaction-raw",
				revision: state.revision,
				reason: event.reason,
				why,
				rawTokens,
				outcome: rawFits ? "pi-summarizes-raw" : "cancelled",
				window,
				at: new Date().toISOString(),
			});
			ctx.ui.notify(
				rawFits
					? `pi-clm: Pi's compaction summarizes the raw history (${why}).`
					: `pi-clm: Pi's compaction was cancelled: ${why}, and the raw history (~${formatTokens(rawTokens)}) cannot fit a summary request.`,
				"warning",
			);
			return rawFits ? undefined : { cancel: true };
		};

		const file = sessionRawMessages(ctx);
		const live = liveConversationFromSession(file);
		const placed = projectedSessionMessages(ctx, live) ?? (live === file ? undefined : projectedSessionMessages(ctx, file));
		if (!placed) return state.checkpoint ? rawFallback("the saved edit could not be placed") : undefined;
		const viewOf = (messages: LiveContextMessage[]) => {
			const visible = selectContextVisibleMessages(messages);
			return editingMode === "clm" ? capObservations(visible, observationCap) : visible;
		};
		const raw = selectContextVisibleMessages(live);
		const view = viewOf([...placed.messages, ...placed.suffix]);
		if (!state.checkpoint && sameMessageSequence(raw, view)) return undefined;

		// The cut: Pi's keep-recent rule, searched only among the entries after the edit's source,
		// so no raw message an edit removed comes back as kept history. Pi's rule returns the start
		// of the range when the range holds no valid cut point, which can be a tool result whose
		// call would be summarized away (an orphan the provider rejects): the cut then moves to
		// the next valid point, and with none left everything is summarized and nothing is kept.
		const entryIndexOf = (message: LiveContextMessage | undefined): number => {
			if (!message) return -1;
			const key = JSON.stringify(message);
			for (let index = entries.length - 1; index >= 0; index--) {
				const entry = entries[index] as { type?: string; message?: LiveContextMessage };
				if (entry.type !== "message" || !entry.message) continue;
				if (entry.message === message || (entry.message.role === message.role && entry.message.timestamp === message.timestamp && JSON.stringify(entry.message) === key)) return index;
			}
			return -1;
		};
		const isCutPoint = (entry: { type?: string; message?: { role?: string } } | undefined) =>
			!!entry && ((entry.type === "message" && entry.message?.role !== "toolResult" && entry.message?.role !== "system") || entry.type === "custom_message" || entry.type === "branch_summary");
		let suffixStart = entries.length;
		if (placed.suffix.length > 0) {
			suffixStart = entryIndexOf(placed.suffix[0]);
			if (suffixStart < 0) return rawFallback("the edit's end was not found in the session");
		}
		const keepRecent = preparation.settings?.keepRecentTokens ?? DEFAULT_COMPACTION_SETTINGS.keepRecentTokens;
		let cutIndex = suffixStart < entries.length ? Math.max(suffixStart, findCutPoint(entries, suffixStart, entries.length, keepRecent).firstKeptEntryIndex) : entries.length;
		while (cutIndex < entries.length && !isCutPoint(entries[cutIndex])) cutIndex++;
		const firstKept = cutIndex < entries.length ? (entries[cutIndex] as { id?: string; message?: LiveContextMessage }) : undefined;
		if (firstKept && !firstKept.id) return rawFallback("no entry to keep from");
		// Everything before the first kept message, in pi-clm's view: the edited prefix and the
		// raw messages after it up to the cut (all of them when nothing is kept).
		const keptMessage = firstKept?.message;
		const keptInSuffix = keptMessage
			? placed.suffix.findIndex((message) => message === keptMessage || (message.role === keptMessage.role && message.timestamp === keptMessage.timestamp))
			: -1;
		if (firstKept && keptInSuffix < 0) return rawFallback("the cut was not found in pi-clm's view");
		const toSummarize = viewOf([...placed.messages, ...(keptInSuffix >= 0 ? placed.suffix.slice(0, keptInSuffix) : placed.suffix)]);
		if (toSummarize.length === 0) return undefined;

		const viewPreparation = {
			...preparation,
			firstKeptEntryId: firstKept?.id ?? preparation.firstKeptEntryId,
			messagesToSummarize: asAgentMessages(toSummarize),
			turnPrefixMessages: [],
			isSplitTurn: false,
			// An earlier summary is part of the view when the model kept it.
			previousSummary: undefined,
		};
		try {
			const result = await (options.summarizeCompaction ?? piSummarize)(viewPreparation, ctx, { customInstructions: event.customInstructions, signal: event.signal });
			if (!result?.summary?.trim()) return rawFallback("the summary came back empty");
			// The size compacted is the view's (what the model saw), not the raw history's.
			const tokensBefore = estimateRequestTokens(ctx, view);
			pi.appendEntry(LIVE_CONTEXT_COMPACTION, {
				version: 1,
				kind: "pi-compaction-view",
				revision: state.revision,
				reason: event.reason,
				summarizedMessages: toSummarize.length,
				summarizedTokens: estimateLiveContextTokens(toSummarize),
				tokensBefore,
				rawTokensBefore: preparation.tokensBefore,
				keptFrom: firstKept?.id ?? null,
				window,
				at: new Date().toISOString(),
			});
			// Nothing kept: keep from this record, which holds no context message, so the context
			// after the compaction is the summary alone (in Pi 0.85 and 1.8 alike).
			const firstKeptEntryId = firstKept?.id ?? ctx.sessionManager.getLeafId();
			if (!firstKeptEntryId) return rawFallback("no entry to keep from");
			ctx.ui.notify(`pi-clm: Pi's compaction summarized the edited context (${toSummarize.length} messages), not the raw history.`, "info");
			// Everything compact() returns (its details, the file lists, included); the cut and the
			// size are pi-clm's.
			return { compaction: { ...result, firstKeptEntryId, tokensBefore } };
		} catch (error) {
			if (event.signal?.aborted) return undefined;
			return rawFallback(`the summary failed: ${(error instanceof Error ? error.message : String(error)).slice(0, 160)}`);
		}
	}

	/** Pi's own summary call, with the session's model and auth, as Pi makes it. */
	async function piSummarize(
		preparation: Parameters<typeof compact>[0],
		ctx: ExtensionContext,
		{ customInstructions, signal }: { customInstructions?: string; signal?: AbortSignal },
	): Promise<CompactionResult> {
		const model = ctx.model;
		if (!model) throw new Error("no model");
		const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
		if (!auth.ok) throw new Error(auth.error);
		// A null header value means "leave this header out".
		const headers = auth.headers
			? Object.fromEntries(Object.entries(auth.headers).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
			: undefined;
		return compact(preparation, model, auth.apiKey, headers, customInstructions, signal, ctx.thinkingLevel, undefined, auth.env);
	}

	pi.on("turn_start", () => {
		mirrorMutationSeen = false;
		toolCallsThisTurn = 0;
	});

	pi.on("tool_call", (event, ctx) => {
		if (oneToolPerTurn && state.enabled) {
			toolCallsThisTurn += 1;
			if (toolCallsThisTurn > 1) {
				return {
					block: true,
					reason:
						`pi-clm paper mode allows exactly one tool call per turn; this ${event.toolName} call (#${toolCallsThisTurn} in the turn) was not executed. ` +
						"Issue it again on its own in your next turn.",
				};
			}
		}
		if (!state.enabled || !store || editingMode === "clm") return;
		if (classifyMirrorToolCall(event.toolName, event.input, ctx.cwd, store.filePath) !== "write") return;
		if (mirrorMutationSeen) {
			return {
				block: true,
				reason: "Live context allows one mirror write per assistant turn. Batch the context edit into one command.",
			};
		}
		mirrorMutationSeen = true;
	});

	function recordWarmCandidate(promptKey: string | undefined): void {
		if (!promptKey) return;
		warmCandidatePromptKeys.delete(promptKey);
		warmCandidatePromptKeys.add(promptKey);
		while (warmCandidatePromptKeys.size > 8) {
			const oldest = warmCandidatePromptKeys.values().next().value;
			if (oldest === undefined) break;
			warmCandidatePromptKeys.delete(oldest);
		}
	}

	function isWarmReplayPayload(payload: unknown): boolean {
		return warmCandidatePromptKeys.size > 0 && hasWarmOutputCap(payload) && warmCandidatePromptKeys.has(promptFingerprint(payload));
	}

	if (useCacheWarmingGuard) {
		// Pi >= 0.86.0 runs CacheWarmer, replaying the most recent real request's exact prompt
		// with a minimum output cap (1, or 16 on OpenAI/Azure Responses) after emitting
		// `cache_warming_decision` (even when another extension overrides `stop` -> `warm`).
		// Because Pi's `before_provider_request` payload does not carry a warm/request-id flag,
		// tagging that prompt's fingerprint lets `before_provider_request` and `StatsRecorder`
		// fail safe by leaving matching warm-capped replays untouched.
		(pi.on as (event: string, handler: () => void) => void)("cache_warming_decision", () => {
			recordWarmCandidate(lastRealPromptKey);
		});
	}

	/**
	 * Pi clamps the request's max output tokens to `window − estimate(raw agent state) − 4096`
	 * (floor 1). That estimate is taken over the *raw* transcript, not the projection this
	 * extension actually sends, so after a big raw turn Pi can hand the model a 1-token answer
	 * even though the provider received a request that fits comfortably. Re-derive the room
	 * from the calibrated effective estimate and lift the clamp when Pi set it lower.
	 */
	pi.on("before_provider_request", (event, ctx) => {
		const payload = event.payload;
		if (!payload || typeof payload !== "object") return undefined;
		if (isWarmReplayPayload(payload)) return undefined;
		// Track real prompts even while `/clm off` so toggling back on mid-session does not miss
		// a warm replay of that request; skip hashing entirely when warming is unused.
		if (useCacheWarmingGuard && (recorder || editingMode === "clm")) {
			lastRealPromptKey = promptFingerprint(payload);
		}
		if (editingMode !== "clm" || !state.enabled) return undefined;
		const window = ctx.model?.contextWindow;
		const modelMax = ctx.model?.maxTokens;
		if (!window || window <= 0 || !modelMax || modelMax <= 0 || !lastBudgetReading) return undefined;
		const room = window - lastBudgetReading.estimated - 4096;
		const desired = Math.min(modelMax, room);
		if (desired <= 1) return undefined;
		const record = payload as Record<string, unknown>;
		let changed = false;
		const patched: Record<string, unknown> = { ...record };
		for (const key of ["max_tokens", "max_completion_tokens", "max_output_tokens"]) {
			const current = record[key];
			if (typeof current === "number" && current < desired) {
				patched[key] = desired;
				changed = true;
			}
		}
		if (!changed) return undefined;
		maxTokensLifts += 1;
		return patched;
	});

	// Commit staged notices to the reply that actually followed them (or return one-shot
	// notices to `carriedNotices` when a request failed, was aborted, or was a blank probe).
	// Pi emits `message_end` to extensions before persisting the assistant message, so the
	// custom entry becomes an ancestor of that reply on every branch containing it.
	pi.on("message_end", (event) => {
		const message = event.message as {
			role?: string;
			stopReason?: string;
			content?: unknown;
			usage?: ResponseUsage;
			timestamp?: number;
		};
		if (message?.role !== "assistant") return undefined;
		const staged = stagedNotices;
		stagedNotices = undefined;
		if (!staged || staged.epoch !== lifecycleEpoch) return undefined;
		if (isRealAssistantReply(message) && typeof message.timestamp === "number" && Number.isFinite(message.timestamp)) {
			if (staged.notices.length > 0) {
				const record: AnchoredNoticeRecord = {
					version: 1,
					revision: staged.revision,
					replyAt: message.timestamp,
					notices: staged.notices.map((item) => ({ ...item })),
				};
				anchoredNotices.set(record.replyAt, record);
				try {
					pi.appendEntry(LIVE_CONTEXT_NOTICES, record);
				} catch {
					// Keep in-memory anchor even if session persistence fails.
				}
			}
			if (autoCompact && autoCompact.revision === staged.revision) {
				autoCompact.failures = 0;
				if (staged.autoCompactSentRequest !== undefined) {
					autoCompact.lastPromptRequest = staged.autoCompactSentRequest;
				}
			}
			return undefined;
		}
		// Non-real reply (error, abort, or blank probe abort): do not anchor; carry one-shot
		// notices forward so they are not lost on retry.
		if (staged.oneShots.length > 0 && staged.revision === state.revision) {
			carriedNotices = {
				revision: staged.revision,
				notices: staged.oneShots.map((item) => ({ ...item })),
			};
		}
		if (staged.countedAutoCompact && autoCompact && autoCompact.revision === staged.revision) {
			if (autoCompact.requests > 0) autoCompact.requests -= 1;
			if (message.stopReason === "error" || message.stopReason === "aborted") {
				autoCompact.failures += 1;
			}
		}
		return undefined;
	});

	// Prefix-reuse records (src/stats.ts): observe each payload as sent, and record the prefix it
	// reused when its reply ends. Accounting only — these handlers never return a change.
	if (recorder) {
		pi.on("before_provider_request", (event) => {
			if (isWarmReplayPayload(event.payload)) return undefined;
			recorder.observeRequest(event.payload, Date.now());
			return undefined;
		});

		pi.on("message_end", (event) => {
			const message = event.message as { role?: string; usage?: ResponseUsage; timestamp?: number };
			if (message?.role !== "assistant") return undefined;
			pi.appendEntry(STATS_ENTRY, recorder.observeResponse(message.usage, message.timestamp, Date.now()));
			return undefined;
		});
	}

	pi.on("tool_result", (event, ctx) => {
		if (!sizeTrailer || !state.enabled) return undefined;
		const resolved = resolveBudget(budgetPolicy, ctx.model?.contextWindow);
		if (!resolved) return undefined;
		const content = Array.isArray(event.content) ? [...event.content] : [];
		const resultTokens = calibrator.apply(
			content.reduce<number>((total, part) => total + (part && typeof part === "object" && (part as { type?: string }).type === "text" ? estimateTextTokens(String((part as { text?: unknown }).text ?? "")) : 0), 0),
		);
		const approx = (lastBudgetReading?.estimated ?? 0) + resultTokens;
		const trailer = `\n[context: ~${approx.toLocaleString("en-US")} of ${resolved.budget.toLocaleString("en-US")} tokens after this result]`;
		const lastText = [...content].reverse().find((part) => part && typeof part === "object" && (part as { type?: string }).type === "text") as { type: "text"; text: string } | undefined;
		if (lastText) {
			const index = content.lastIndexOf(lastText);
			content[index] = { ...lastText, text: `${lastText.text}${trailer}` };
		} else {
			content.push({ type: "text", text: trailer.trim() });
		}
		return { content };
	});

	pi.on("turn_end", async (_event, ctx) => {
		if (!state.enabled || !store) return;
		captureObservedUsage(ctx);
		if (!turnBaseline) return;
		const baseline = turnBaseline;
		const activeStore = store;
		const epoch = lifecycleEpoch;
		turnBaseline = undefined;

		let editedText: string | undefined;
		try {
			editedText = await activeStore.read();
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			queueOutcomeNotice(`Mirror read failed: ${message}`);
			return;
		}
		// A tree move/reset/shutdown during async I/O invalidates the captured draft,
		// even when the newly selected branch happens to have the same revision number.
		if (epoch !== lifecycleEpoch || activeStore !== store || !state.enabled || baseline.snapshot.revision !== state.revision) return;
		if (editedText === undefined || editedText.trim() === baseline.snapshot.text.trim()) return;

		// Pi's provider-independent token estimator is injected as the single acceptance
		// and reporting metric; the core's default character estimate stays for callers
		// that do not provide one.
		const result = applyContextDocument(editedText, baseline.snapshot, {
			editingMode,
			estimate: estimateLiveContextTokens,
			estimateUnit: "tokens",
		});
		const at = new Date().toISOString();
		const beforeTokens = result.beforeEstimate;
		const afterTokens = result.afterEstimate;
		if (!result.accepted) {
			const rejectionMessage = result.reason ?? "Context edit rejected.";
			persistOutcome({
				...state,
				event: undefined,
				lastOutcome: {
					kind: "rejected",
					message: rejectionMessage,
					beforeEstimate: beforeTokens,
					afterEstimate: afterTokens,
					estimateUnit: "tokens",
					at,
				},
			});
			queueOutcomeNotice(`Edit rejected: ${rejectionMessage}`);
			updateStatus(ctx);
			return;
		}

		const revision = state.revision + 1;
		const appliedMessage = `Applied revision ${revision}; estimated tokens ${beforeTokens}→${afterTokens}.`;
		let checkpoint;
		try {
			checkpoint = createProjectionCheckpoint({
				revision,
				sourceMessages: baseline.rawMessages,
				projectedMessages: result.messages,
				beforeEstimate: beforeTokens,
				afterEstimate: afterTokens,
				estimateUnit: "tokens",
				createdAt: at,
				editTrace: result.editTrace,
			});
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			const rejectionMessage = `Projection is not serializable: ${message}`;
			persistOutcome({
				...state,
				event: undefined,
				lastOutcome: {
					kind: "rejected",
					message: rejectionMessage,
					beforeEstimate: beforeTokens,
					afterEstimate: afterTokens,
					estimateUnit: "tokens",
					at,
				},
			});
			queueOutcomeNotice(`Edit rejected: ${rejectionMessage}`);
			updateStatus(ctx);
			return;
		}
		const nextState: typeof state = {
			version: 1,
			enabled: state.enabled,
			revision,
			checkpoint,
			lastOutcome: {
				kind: "applied",
				message: appliedMessage,
				beforeEstimate: beforeTokens,
				afterEstimate: afterTokens,
				estimateUnit: "tokens",
				at,
			},
		};
		try {
			persist(nextState);
		} catch {
			queueOutcomeNotice("Edit was not activated because checkpoint persistence failed. Previous context remains active.");
			ctx.ui.notify("Live-context checkpoint persistence failed; previous revision retained.", "error");
			return;
		}
		const managedContinuity = continuityMessage(ctx, result.messages);
		const modelEffectiveMessages = withManagedContinuity(result.messages, managedContinuity);
		currentContextView = {
			rawMessageCount: baseline.rawMessages.length,
			rawMessages: [...baseline.rawMessages],
			effectiveMessages: [...modelEffectiveMessages],
			suffixMessageCount: 0,
			rawTokens: estimateLiveContextTokens(selectContextVisibleMessages(baseline.rawMessages)),
			effectiveTokens: managedContinuity
				? estimateLiveContextTokens(modelEffectiveMessages)
				: afterTokens,
			capturedAt: at,
		};
		awaitObservationForRevision = revision;
		const restored = result.diagnostics.length > 0 ? ` ${result.diagnostics.join(" ")}` : "";
		queueOutcomeNotice(`${appliedMessage}${restored}`);
		updateStatus(ctx);
	});

	pi.on("session_tree", async (_event, ctx) => {
		restore(ctx);
		queueOutcomeNotice(`Restored live-context state for the selected branch (revision ${state.revision}).`);
	});

	pi.on("session_compact", async (_event, ctx) => {
		autoCompact = undefined;
		stagedNotices = undefined;
		carriedNotices = undefined;
		persist(resetProjectionState(state, "Projection reset after native Pi compaction."));
		lifecycleEpoch++;
		turnBaseline = undefined;
		currentContextView = undefined;
		lastBudgetReading = undefined;
		projectionReplaced = true;
		queueOutcomeNotice("Native Pi compaction became the new raw context baseline.");
		updateStatus(ctx);
	});

	// A failed Pi compaction (its summary request refused or cut off, for example) leaves no
	// trace in the session, so it is recorded here, always, beside the fallbacks above. A
	// cancel (pi-clm's own, or the user's abort) is not a failure.
	pi.on("session_compact_failed", (event, ctx) => {
		if (event.aborted) return;
		pi.appendEntry(LIVE_CONTEXT_COMPACTION, {
			version: 1,
			kind: "pi-compaction-failed",
			revision: state.revision,
			reason: event.reason,
			willRetry: event.willRetry,
			...(event.errorMessage ? { error: event.errorMessage.slice(0, 200) } : {}),
			window: ctx.model?.contextWindow,
			at: new Date().toISOString(),
		});
	});

	pi.on("session_shutdown", async (_event, ctx) => {
		lifecycleEpoch++;
		stagedNotices = undefined;
		carriedNotices = undefined;
		turnBaseline = undefined;
		currentContextView = undefined;
		ctx.ui.setStatus(STATUS_KEY, undefined);
		await store?.cleanup().catch(() => undefined);
		store = undefined;
	});
}
