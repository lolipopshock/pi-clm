/**
 * Trajectory stats file: one small JSON document per session with the cost of the run
 * (prefix-reuse FLOPs, token counts, peak context, context-management counters), rewritten
 * after every measured request, counted native compaction, `agent_end` and
 * `session_shutdown`, so a run that is killed part-way still leaves a current file.
 *
 * Built on the prefix-reuse FLOPs meter (`src/flops.ts`): every number that the meter has is
 * read from it, never recomputed. The per-step columns are derived from the same
 * `pi-clm-flops` records the meter persists, so the column sums equal the meter's totals.
 *
 * Accounting only: nothing here changes a request.
 */

import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, join, parse } from "node:path";

import type { FlopsConstants, FlopsRequestRecord, FlopsSource, FlopsTotals } from "./flops.ts";
import type { LiveContextState } from "./state.ts";

export const STATS_SCHEMA_VERSION = 1;
export const STATS_FILE_SUFFIX = ".clm-stats.json";

export interface StatsConfig {
	/** Write the file at all (`PI_CLM_STATS`). */
	enabled: boolean;
	/** Exact output path (`PI_CLM_STATS_FILE`); default: next to the session file. */
	file?: string;
	/** Include the per-step columns (`PI_CLM_STATS_STEPS`). */
	steps: boolean;
}

/**
 * `PI_CLM_STATS` (on | off; unset = on), `PI_CLM_STATS_FILE` (a path),
 * `PI_CLM_STATS_STEPS` (on | off; unset = on). Any other value throws.
 */
export function statsConfigFromEnv(env: NodeJS.ProcessEnv = process.env): StatsConfig {
	const onOff = (name: string): boolean => {
		const raw = env[name]?.trim().toLowerCase();
		if (!raw || raw === "on") return true;
		if (raw === "off") return false;
		throw new Error(`${name} must be on or off, got ${raw}`);
	};
	const enabled = onOff("PI_CLM_STATS");
	const steps = onOff("PI_CLM_STATS_STEPS");
	const file = env.PI_CLM_STATS_FILE?.trim();
	return { enabled, steps, ...(file ? { file } : {}) };
}

/**
 * Where the file goes: the explicit path, else the session file with its extension replaced
 * by `.clm-stats.json` (`…/<ts>_<id>.jsonl` → `…/<ts>_<id>.clm-stats.json`); undefined when
 * the session has no file and no path is set.
 */
export function statsFilePath(config: Pick<StatsConfig, "file">, sessionFile: string | undefined | null): string | undefined {
	if (config.file) return config.file;
	if (!sessionFile) return undefined;
	const parsed = parse(sessionFile);
	return join(parsed.dir, `${parsed.name}${STATS_FILE_SUFFIX}`);
}

/** Write `text` to `path` atomically: a temporary file in the same directory, then rename. */
export function writeFileAtomic(path: string, text: string): void {
	mkdirSync(dirname(path), { recursive: true });
	const temporary = `${path}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
	try {
		writeFileSync(temporary, text, "utf8");
		renameSync(temporary, path);
	} catch (error) {
		rmSync(temporary, { force: true });
		throw error;
	}
}

/**
 * Per-request facts the meter does not keep, persisted on the request's `pi-clm-flops`
 * record (optional field `stats`) so they survive resume and `/tree`. Reminders and guard
 * withholdings happen before the request is sent; they are attached to the next measured
 * request (carried over a request that failed).
 */
export interface StepStatsAnnotation {
	/** When the request was handed to the provider (before_provider_request), ISO. */
	sentAt?: string;
	/** Request start to response end (message_end), ms. */
	latencyMs?: number;
	/** Reminder tiers that fired since the previous measured request, by label. */
	reminders?: string[];
	/** Requests since the previous measured request on which the overflow guard withheld results. */
	guardWithheldRequests?: number;
}

export type AnnotatedFlopsRecord = FlopsRequestRecord & { stats?: StepStatsAnnotation };

export type StepKind = "request" | "summary";

/** One counted model call. */
export interface StatsStep {
	kind: StepKind;
	promptTokens: number;
	outputTokens: number;
	prefixReusedTokens: number;
	serverCachedTokens: number | null;
	flopsPrefixMatch: number | null;
	flopsServerCached: number | null;
	latencyMs: number | null;
}

export interface StatsSteps {
	kind: StepKind[];
	promptTokens: number[];
	outputTokens: number[];
	prefixReusedTokens: number[];
	serverCachedTokens: (number | null)[];
	flopsPrefixMatch: (number | null)[];
	flopsServerCached: (number | null)[];
	latencyMs: (number | null)[];
}

export type EndReason = "agent_end" | "session_shutdown";

export interface StatsDocument {
	schemaVersion: 1;
	final: boolean;
	endReason: EndReason | null;
	agentRuns: number;
	sessionId: string | null;
	sessionFile: string | null;
	model: string | null;
	startedAt: string | null;
	updatedAt: string;
	wallSeconds: number | null;
	cost: {
		flops: number | null;
		flopsSource: FlopsSource;
		flopsPrefixMatch: number | null;
		flopsServerCached: number | null;
		constants: FlopsConstants | null;
	};
	tokens: {
		requests: number;
		modelCalls: number;
		failedRequests: number;
		promptSum: number;
		outputSum: number;
		totalSum: number;
		reusedSum: number | null;
		prefilledSum: number | null;
		prefixReusedSum: number;
		serverCachedSum: number | null;
	};
	context: {
		budget: number | null;
		contextWindow: number | null;
		peakPromptTokens: number | null;
		peakAtRequest: number | null;
		peakTotalTokens: number | null;
		lastPromptTokens: number | null;
	};
	summaries: {
		count: number;
		promptTokens: number;
		outputTokens: number;
		flopsPrefixMatch: number | null;
		flopsServerCached: number | null;
		withoutUsage: number;
	};
	contextManagement: {
		editsApplied: number;
		editsRejected: number;
		resets: number;
		estimatedTokensRemovedByEdits: number;
		guardWithheldRequests: number;
		reminders: Record<string, number>;
	};
	steps?: StatsSteps;
}

/** What the meter knows; passed in so the document reads the meter instead of recomputing. */
export interface MeterSnapshot {
	totals: FlopsTotals;
	constants: FlopsConstants | null;
	unmeasuredResponses: number;
}

/** Facts about the session that only the host knows, read at write time. */
export interface SessionInfo {
	sessionId?: string;
	sessionFile?: string;
	model?: string;
	budget?: number;
	contextWindow?: number;
}

export type EditOutcome = "applied" | "rejected" | "reset";

/** A step of the `pi-clm-flops` record, or undefined when the record counted nothing. */
export function stepFromRecord(record: AnnotatedFlopsRecord): StatsStep | undefined {
	if (record.kind === "compaction") {
		if (record.withoutUsage) return undefined;
		return {
			kind: "summary",
			promptTokens: record.promptTokens,
			outputTokens: record.outputTokens,
			prefixReusedTokens: record.prefixMatch.reusedTokens,
			serverCachedTokens: record.serverCached?.cachedTokens ?? null,
			flopsPrefixMatch: record.prefixMatch.flops?.total ?? null,
			flopsServerCached: record.serverCached?.flops?.total ?? null,
			latencyMs: null,
		};
	}
	return {
		kind: "request",
		promptTokens: record.promptTokens,
		outputTokens: record.outputTokens,
		prefixReusedTokens: record.prefixMatch.reusedTokens,
		serverCachedTokens: record.serverCached?.cachedTokens ?? null,
		flopsPrefixMatch: record.prefixMatch.flops?.total ?? null,
		flopsServerCached: record.serverCached?.flops?.total ?? null,
		latencyMs: typeof record.stats?.latencyMs === "number" ? record.stats.latencyMs : null,
	};
}

/**
 * Model edits, rejections and resets of a branch from its `live-context-state` entries.
 * An outcome is counted once: slim entries written later (on/off toggles) repeat the last
 * outcome and are skipped. An `applied` outcome counts as an edit only when its checkpoint
 * carries the model's edit trace; a projection recovered after resume has none.
 */
export function editCountsFromStates(states: readonly LiveContextState[]): { applied: number; rejected: number; resets: number; estimatedTokensRemoved: number } {
	const seen = new Set<string>();
	const counts = { applied: 0, rejected: 0, resets: 0, estimatedTokensRemoved: 0 };
	for (const state of states) {
		const outcome = state.lastOutcome;
		if (!outcome) continue;
		const key = `${outcome.kind}\u0000${outcome.at}\u0000${outcome.message}`;
		if (seen.has(key)) continue;
		seen.add(key);
		if (outcome.kind === "rejected") counts.rejected += 1;
		else if (outcome.kind === "reset") counts.resets += 1;
		else if (outcome.kind === "applied" && state.checkpoint?.editTrace) {
			counts.applied += 1;
			counts.estimatedTokensRemoved += (outcome.beforeEstimate ?? 0) - (outcome.afterEstimate ?? 0);
		}
	}
	return counts;
}

/** Running per-trajectory statistics; see the module comment. */
export class TrajectoryStats {
	private steps: StatsStep[] = [];
	private peak: { prompt: number; at: number; total: number } | undefined;
	private lastPrompt: number | undefined;
	private startedAt: string | undefined;
	private lastModel: string | undefined;
	agentRuns = 0;
	final = false;
	endReason: EndReason | null = null;
	private edits = { applied: 0, rejected: 0, resets: 0, estimatedTokensRemoved: 0 };
	private guardWithheld = 0;
	private reminders: Record<string, number> = {};
	/** Events and the send time waiting for the next measured request. */
	private pending: { reminders: string[]; guard: number; sentAtMs?: number } = { reminders: [], guard: 0 };

	constructor(private readonly options: { steps: boolean } = { steps: true }) {}

	reset(): void {
		this.steps = [];
		this.peak = undefined;
		this.lastPrompt = undefined;
		this.startedAt = undefined;
		this.lastModel = undefined;
		this.agentRuns = 0;
		this.final = false;
		this.endReason = null;
		this.edits = { applied: 0, rejected: 0, resets: 0, estimatedTokensRemoved: 0 };
		this.guardWithheld = 0;
		this.reminders = {};
		this.pending = { reminders: [], guard: 0 };
	}

	/**
	 * A request is about to be sent. Returns true when this ends a `final` state (a new run
	 * started after agent_end or session_shutdown), so the caller can rewrite the file.
	 */
	requestStarted(nowMs: number): boolean {
		this.pending.sentAtMs = nowMs;
		this.startedAt ??= new Date(nowMs).toISOString();
		const wasFinal = this.final;
		this.final = false;
		this.endReason = null;
		return wasFinal;
	}

	noteReminder(label: string): void {
		this.reminders[label] = (this.reminders[label] ?? 0) + 1;
		this.pending.reminders.push(label);
	}

	noteGuardWithheld(): void {
		this.guardWithheld += 1;
		this.pending.guard += 1;
	}

	noteEdit(kind: EditOutcome, estimate?: { before: number; after: number }): void {
		if (kind === "applied") {
			this.edits.applied += 1;
			if (estimate) this.edits.estimatedTokensRemoved += estimate.before - estimate.after;
		} else if (kind === "rejected") {
			this.edits.rejected += 1;
		} else {
			this.edits.resets += 1;
		}
	}

	/**
	 * The response to the pending request arrived. With the meter's record (measured), returns
	 * the annotation to persist on it and counts the step; without (unmeasured), clears the
	 * send time and keeps pending events for the next measured request.
	 */
	responseEnded(record: FlopsRequestRecord | undefined, nowMs: number): StepStatsAnnotation | undefined {
		const sentAtMs = this.pending.sentAtMs;
		this.pending.sentAtMs = undefined;
		if (!record) return undefined;
		const annotation: StepStatsAnnotation = {};
		if (sentAtMs !== undefined) {
			annotation.sentAt = new Date(sentAtMs).toISOString();
			annotation.latencyMs = Math.max(0, nowMs - sentAtMs);
		}
		if (this.pending.reminders.length > 0) annotation.reminders = [...this.pending.reminders];
		if (this.pending.guard > 0) annotation.guardWithheldRequests = this.pending.guard;
		this.pending = { reminders: [], guard: 0 };
		this.addRecord({ ...record, stats: annotation });
		return annotation;
	}

	/** A native compaction was counted by the meter. */
	compactionCounted(record: FlopsRequestRecord): void {
		this.addRecord(record);
	}

	agentEnded(): void {
		this.agentRuns += 1;
		this.final = true;
		this.endReason = "agent_end";
	}

	/**
	 * The session closed. A run that already ended keeps `agent_end`, so the reason tells a
	 * finished run from one the session closed on (every one-shot run ends with both events).
	 */
	sessionShutdown(): void {
		if (this.final) return;
		this.final = true;
		this.endReason = "session_shutdown";
	}

	/**
	 * Rebuild from a branch: the `pi-clm-flops` records (steps, peaks, latency, reminders,
	 * guard), the `live-context-state` entries (edits) and the number of
	 * `pi-clm-flops-summary` entries (agent runs that counted something).
	 */
	restore(input: { records: readonly AnnotatedFlopsRecord[]; states: readonly LiveContextState[]; summaryCount: number }): void {
		this.reset();
		for (const record of input.records) {
			this.addRecord(record);
			const stats = record.kind === "compaction" ? undefined : record.stats;
			if (!stats) continue;
			for (const label of Array.isArray(stats.reminders) ? stats.reminders : []) {
				if (typeof label === "string") this.reminders[label] = (this.reminders[label] ?? 0) + 1;
			}
			if (typeof stats.guardWithheldRequests === "number") this.guardWithheld += stats.guardWithheldRequests;
		}
		this.edits = editCountsFromStates(input.states);
		this.agentRuns = input.summaryCount;
	}

	/** True once there is anything to report. */
	hasContent(meter: MeterSnapshot): boolean {
		return meter.totals.requests > 0 || meter.unmeasuredResponses > 0 || meter.totals.compaction.withoutUsage > 0;
	}

	document(meter: MeterSnapshot, info: SessionInfo, now: Date = new Date()): StatsDocument {
		const totals = meter.totals;
		const noFlops = totals.requests === 0 || totals.requestsWithoutFlops === totals.requests;
		const headlineServer = totals.source === "server-cached-tokens";
		const reusedSum = headlineServer ? totals.serverCachedTokens : totals.prefixReusedTokens;
		const updatedAt = now.toISOString();
		const started = this.startedAt ? Date.parse(this.startedAt) : NaN;
		const document: StatsDocument = {
			schemaVersion: STATS_SCHEMA_VERSION,
			final: this.final,
			endReason: this.endReason,
			agentRuns: this.agentRuns,
			sessionId: info.sessionId ?? null,
			sessionFile: info.sessionFile ?? null,
			model: info.model ?? this.lastModel ?? null,
			startedAt: this.startedAt ?? null,
			updatedAt,
			wallSeconds: Number.isFinite(started) ? Math.max(0, now.getTime() - started) / 1000 : null,
			cost: {
				flops: noFlops ? null : totals.flops,
				flopsSource: totals.source,
				flopsPrefixMatch: noFlops ? null : totals.prefixMatchFlops,
				flopsServerCached: noFlops ? null : totals.serverCachedFlops,
				constants: meter.constants,
			},
			tokens: {
				requests: totals.requests - totals.compaction.count,
				modelCalls: totals.requests,
				failedRequests: meter.unmeasuredResponses,
				promptSum: totals.promptTokens,
				outputSum: totals.outputTokens,
				totalSum: totals.promptTokens + totals.outputTokens,
				reusedSum,
				prefilledSum: reusedSum === null ? null : totals.promptTokens - reusedSum,
				prefixReusedSum: totals.prefixReusedTokens,
				serverCachedSum: totals.serverCachedTokens,
			},
			context: {
				budget: info.budget ?? null,
				contextWindow: info.contextWindow ?? null,
				peakPromptTokens: this.peak?.prompt ?? null,
				peakAtRequest: this.peak?.at ?? null,
				peakTotalTokens: this.peak?.total ?? null,
				lastPromptTokens: this.lastPrompt ?? null,
			},
			summaries: {
				count: totals.compaction.count,
				promptTokens: totals.compaction.promptTokens,
				outputTokens: totals.compaction.outputTokens,
				flopsPrefixMatch: noFlops ? null : totals.compaction.prefixMatchFlops,
				flopsServerCached: noFlops ? null : totals.compaction.serverCachedFlops,
				withoutUsage: totals.compaction.withoutUsage,
			},
			contextManagement: {
				editsApplied: this.edits.applied,
				editsRejected: this.edits.rejected,
				resets: this.edits.resets,
				estimatedTokensRemovedByEdits: this.edits.estimatedTokensRemoved,
				guardWithheldRequests: this.guardWithheld,
				reminders: { ...this.reminders },
			},
		};
		if (this.options.steps) document.steps = columns(this.steps);
		return document;
	}

	private addRecord(record: AnnotatedFlopsRecord): void {
		if (record.model) this.lastModel = record.model;
		const step = stepFromRecord(record);
		if (!step) return;
		if (step.kind === "request") {
			if (!this.startedAt) {
				const sent = record.stats?.sentAt ?? record.at;
				if (typeof sent === "string") this.startedAt = sent;
			}
			// `at`: 1-based position among the counted model calls (= the record's request number,
			// = the index into `steps` plus one). The two peaks are independent maxima.
			const total = step.promptTokens + step.outputTokens;
			const peak = this.peak ?? { prompt: -1, at: 0, total: 0 };
			if (step.promptTokens > peak.prompt) Object.assign(peak, { prompt: step.promptTokens, at: record.request });
			peak.total = Math.max(peak.total, total);
			this.peak = peak;
			this.lastPrompt = step.promptTokens;
		}
		this.steps.push(step);
	}
}

function columns(steps: readonly StatsStep[]): StatsSteps {
	return {
		kind: steps.map((step) => step.kind),
		promptTokens: steps.map((step) => step.promptTokens),
		outputTokens: steps.map((step) => step.outputTokens),
		prefixReusedTokens: steps.map((step) => step.prefixReusedTokens),
		serverCachedTokens: steps.map((step) => step.serverCachedTokens),
		flopsPrefixMatch: steps.map((step) => step.flopsPrefixMatch),
		flopsServerCached: steps.map((step) => step.flopsServerCached),
		latencyMs: steps.map((step) => step.latencyMs),
	};
}
