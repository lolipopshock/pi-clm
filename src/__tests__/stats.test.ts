import assert from "node:assert/strict";
import { describe, test } from "node:test";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { FLOPS_PRESETS, PrefixReuseMeter, type FlopsConstants, type FlopsRequestRecord } from "../flops.ts";
import type { LiveContextState } from "../state.ts";
import {
	editCountsFromStates,
	statsConfigFromEnv,
	statsFilePath,
	TrajectoryStats,
	writeFileAtomic,
	type AnnotatedFlopsRecord,
	type StatsDocument,
} from "../stats.ts";

const constants: FlopsConstants = { ...FLOPS_PRESETS["27b"]!, source: "27b" };
const NOW = new Date("2026-01-01T00:10:00.000Z");
const T0 = Date.parse("2026-01-01T00:00:00.000Z");

const user = { role: "user", content: "question" };
const call = { role: "assistant", content: "searching" };
const result = { role: "tool", content: "result" };
const done = { role: "assistant", content: "done" };

interface Run {
	meter: PrefixReuseMeter;
	stats: TrajectoryStats;
	/** Records as persisted (with the stats annotation). */
	records: AnnotatedFlopsRecord[];
	request(messages: unknown[], usage: { input: number; output: number; cacheRead?: number }, latencyMs: number, known?: boolean): void;
	failed(): void;
	compaction(usage: { input: number; output: number; cacheRead?: number } | undefined): void;
	snapshot(): { totals: PrefixReuseMeter["totals"]; constants: FlopsConstants | null; unmeasuredResponses: number };
}

function createRun(options: { steps?: boolean } = {}): Run {
	const meter = new PrefixReuseMeter("auto");
	const stats = new TrajectoryStats({ steps: options.steps ?? true });
	const records: AnnotatedFlopsRecord[] = [];
	let clock = T0;
	return {
		meter,
		stats,
		records,
		request(messages, usage, latencyMs, known = true) {
			stats.requestStarted(clock);
			meter.observeRequest({ messages });
			clock += latencyMs;
			const record = meter.observeResponse(usage, { model: "qwen3.6-27b", constants: known ? constants : undefined });
			const annotation = stats.responseEnded(record, clock);
			if (record) records.push(annotation ? { ...record, stats: annotation } : record);
			clock += 1000;
		},
		failed() {
			stats.requestStarted(clock);
			meter.observeRequest({ messages: [user] });
			clock += 10;
			assert.equal(stats.responseEnded(meter.observeResponse({ input: 0, output: 0 }, { constants }), clock), undefined);
		},
		compaction(usage) {
			const record = meter.observeCompaction(usage, { reason: "overflow", constants });
			records.push(record);
			stats.compactionCounted(record);
		},
		snapshot() {
			return { totals: meter.totals, constants: meter.lastConstants, unmeasuredResponses: meter.unmeasuredResponses };
		},
	};
}

const sum = (values: readonly (number | null)[]) => values.reduce<number>((total, value) => total + (value ?? 0), 0);

/** The invariants the documentation promises. */
function assertInvariants(document: StatsDocument): void {
	const steps = document.steps!;
	assert.equal(sum(steps.promptTokens), document.tokens.promptSum);
	assert.equal(sum(steps.outputTokens), document.tokens.outputSum);
	assert.equal(document.tokens.totalSum, document.tokens.promptSum + document.tokens.outputSum);
	assert.equal(sum(steps.prefixReusedTokens), document.tokens.prefixReusedSum);
	if (document.tokens.serverCachedSum !== null) assert.equal(sum(steps.serverCachedTokens), document.tokens.serverCachedSum);
	if (document.cost.flopsPrefixMatch !== null) assert.equal(sum(steps.flopsPrefixMatch), document.cost.flopsPrefixMatch);
	if (document.cost.flopsServerCached !== null) assert.equal(sum(steps.flopsServerCached), document.cost.flopsServerCached);
	assert.equal(steps.kind.length, document.tokens.modelCalls);
	assert.equal(steps.kind.filter((kind) => kind === "request").length, document.tokens.requests);
	assert.equal(steps.kind.filter((kind) => kind === "summary").length, document.summaries.count);
	for (const column of Object.values(steps)) assert.equal(column.length, steps.kind.length);
}

function threeRequests(run: Run): void {
	run.request([user], { input: 1000, output: 100, cacheRead: 0 }, 400);
	run.request([user, call, result], { input: 300, output: 50, cacheRead: 1000 }, 250);
	run.request([user, call, result, done], { input: 100, output: 900, cacheRead: 1300 }, 600);
}

describe("trajectory stats", () => {
	test("document shape, sum invariants and peaks", () => {
		const run = createRun();
		threeRequests(run);
		run.stats.agentEnded();
		const document = run.stats.document(run.snapshot(), { sessionId: "s1", sessionFile: "/x/s1.jsonl", model: "vllm/qwen3.6-27b", budget: 32_000, contextWindow: 65_536 }, NOW);
		assert.deepEqual(Object.keys(document), [
			"schemaVersion", "final", "endReason", "agentRuns", "sessionId", "sessionFile", "model", "startedAt", "updatedAt", "wallSeconds",
			"cost", "tokens", "context", "summaries", "contextManagement", "steps",
		]);
		assert.equal(document.schemaVersion, 1);
		assert.deepEqual([document.final, document.endReason, document.agentRuns], [true, "agent_end", 1]);
		assert.equal(document.startedAt, new Date(T0).toISOString());
		assert.equal(document.updatedAt, NOW.toISOString());
		assert.equal(document.wallSeconds, 600);
		// The headline is the meter's own number (server cached tokens: every request reported a count).
		assert.equal(document.cost.flops, run.meter.totals.flops);
		assert.equal(document.cost.flopsSource, "server-cached-tokens");
		assert.equal(document.cost.flops, document.cost.flopsServerCached);
		assert.deepEqual(document.cost.constants, constants);
		assert.deepEqual(document.tokens, {
			requests: 3, modelCalls: 3, failedRequests: 0,
			promptSum: 3700, outputSum: 1050, totalSum: 4750,
			reusedSum: 2300, prefilledSum: 1400, prefixReusedSum: 2300, serverCachedSum: 2300,
		});
		assert.deepEqual(document.context, {
			budget: 32_000, contextWindow: 65_536,
			peakPromptTokens: 1400, peakAtRequest: 3, peakTotalTokens: 2300, lastPromptTokens: 1400,
		});
		assert.deepEqual(document.steps!.latencyMs, [400, 250, 600]);
		assert.deepEqual(document.steps!.kind, ["request", "request", "request"]);
		assertInvariants(document);
		assert.doesNotThrow(() => JSON.parse(JSON.stringify(document)));
	});

	test("peak prompt and peak prompt+output are separate maxima", () => {
		const run = createRun();
		run.request([user], { input: 5000, output: 10 }, 1);
		run.request([user, call], { input: 4000, output: 3000 }, 1);
		run.request([user, call, result], { input: 4500, output: 0 }, 1);
		const context = run.stats.document(run.snapshot(), {}, NOW).context;
		assert.deepEqual([context.peakPromptTokens, context.peakAtRequest, context.peakTotalTokens, context.lastPromptTokens], [5000, 1, 7000, 4500]);
	});

	test("an unknown model gives token counts and null FLOPs, never 0", () => {
		const run = createRun();
		run.request([user], { input: 1000, output: 100, cacheRead: 0 }, 1, false);
		run.request([user, call], { input: 1200, output: 100, cacheRead: 1000 }, 1, false);
		const document = run.stats.document(run.snapshot(), {}, NOW);
		assert.deepEqual([document.cost.flops, document.cost.flopsPrefixMatch, document.cost.flopsServerCached, document.cost.constants], [null, null, null, null]);
		assert.deepEqual([document.summaries.flopsPrefixMatch, document.summaries.flopsServerCached], [null, null]);
		assert.deepEqual(document.steps!.flopsPrefixMatch, [null, null]);
		assert.deepEqual(document.steps!.flopsServerCached, [null, null]);
		assert.equal(document.tokens.promptSum, 3200, "prompt = input + cacheRead");
		assert.equal(document.model, "qwen3.6-27b", "falls back to the model id on the records");
		assertInvariants(document);
	});

	test("compaction summaries are steps of kind summary; one without usage is counted apart", () => {
		const run = createRun();
		run.request([user], { input: 1000, output: 100, cacheRead: 0 }, 10);
		run.compaction({ input: 20_000, output: 1_000, cacheRead: 500 });
		run.compaction(undefined);
		run.request([user, call], { input: 900, output: 50, cacheRead: 600 }, 10);
		const document = run.stats.document(run.snapshot(), {}, NOW);
		assert.deepEqual(document.steps!.kind, ["request", "summary", "request"]);
		assert.deepEqual(document.steps!.latencyMs, [10, null, 10]);
		assert.deepEqual(document.steps!.prefixReusedTokens, [0, 0, 1000], "a summary reuses nothing; the next request still extends [user]");
		assert.deepEqual(document.steps!.serverCachedTokens, [0, 500, 600]);
		assert.deepEqual(document.steps!.promptTokens, [1000, 20_500, 1500]);
		assert.deepEqual(document.summaries, {
			count: 1, promptTokens: 20_500, outputTokens: 1_000,
			flopsPrefixMatch: run.meter.totals.compaction.prefixMatchFlops,
			flopsServerCached: run.meter.totals.compaction.serverCachedFlops,
			withoutUsage: 1,
		});
		assert.deepEqual([document.tokens.requests, document.tokens.modelCalls], [2, 3]);
		// Peaks are over agent requests only.
		assert.deepEqual([document.context.peakPromptTokens, document.context.peakAtRequest], [1500, 3], "the index counts the summary step");
		assert.equal(document.cost.flops, run.meter.totals.flops);
		assertInvariants(document);
	});

	test("final is set by agent_end and session_shutdown and cleared by the next request", () => {
		const run = createRun();
		run.request([user], { input: 1000, output: 100 }, 10);
		assert.deepEqual([run.stats.final, run.stats.endReason, run.stats.agentRuns], [false, null, 0]);
		run.stats.agentEnded();
		assert.deepEqual([run.stats.final, run.stats.endReason, run.stats.agentRuns], [true, "agent_end", 1]);
		assert.equal(run.stats.requestStarted(T0 + 99_000), true, "the first request of the next run ends the final state");
		assert.deepEqual([run.stats.final, run.stats.endReason], [false, null]);
		assert.equal(run.stats.requestStarted(T0 + 99_500), false);
		run.stats.responseEnded(undefined, T0 + 99_600);
		run.stats.agentEnded();
		run.stats.sessionShutdown();
		const document = run.stats.document(run.snapshot(), {}, NOW);
		assert.deepEqual([document.final, document.endReason, document.agentRuns], [true, "agent_end", 2], "a finished run keeps agent_end when the session closes");
		assert.equal(run.stats.requestStarted(T0 + 199_000), true);
		run.stats.sessionShutdown();
		assert.deepEqual([run.stats.final, run.stats.endReason, run.stats.agentRuns], [true, "session_shutdown", 2], "the session closed on a run in progress");
	});

	test("failed requests come from the meter's unmeasured responses; pending events carry to the next measured request", () => {
		const run = createRun();
		run.stats.noteReminder("50%");
		run.stats.noteGuardWithheld();
		run.failed();
		run.request([user], { input: 1000, output: 100 }, 10);
		const document = run.stats.document(run.snapshot(), {}, NOW);
		assert.equal(document.tokens.failedRequests, 1);
		assert.deepEqual(run.records[0]!.stats, { sentAt: new Date(T0 + 10).toISOString(), latencyMs: 10, reminders: ["50%"], guardWithheldRequests: 1 });
		assert.equal(document.startedAt, new Date(T0).toISOString(), "the first request sent, even when it failed");
	});

	test("restoring from persisted entries gives the live document's rebuildable fields", () => {
		const run = createRun();
		const states: LiveContextState[] = [];
		const outcome = (kind: "applied" | "rejected" | "reset", at: string, before?: number, after?: number) => ({ kind, message: `${kind} ${at}`, at, ...(before === undefined ? {} : { beforeEstimate: before, afterEstimate: after }) });
		const editTrace = { version: 1 as const, sourceRevision: 0, sourceMessageCount: 1, outputMessageCount: 1, sources: [], additions: [] };
		const checkpoint = (revision: number, trace: boolean) => ({ revision, editTrace: trace ? editTrace : undefined }) as unknown as LiveContextState["checkpoint"];

		run.stats.noteReminder("50%");
		run.request([user], { input: 1000, output: 100, cacheRead: 0 }, 300);
		run.stats.noteEdit("applied", { before: 1100, after: 400 });
		states.push({ version: 1, enabled: true, revision: 1, checkpoint: checkpoint(1, true), lastOutcome: outcome("applied", "a1", 1100, 400) });
		// An on/off toggle repeats the last outcome in a slim entry: not a second edit.
		states.push({ version: 1, enabled: false, revision: 1, event: { kind: "disabled", at: "t" }, lastOutcome: outcome("applied", "a1", 1100, 400) });
		run.stats.noteReminder("75%");
		run.stats.noteGuardWithheld();
		run.request([user, call], { input: 600, output: 40, cacheRead: 400 }, 200);
		run.stats.noteEdit("rejected");
		states.push({ version: 1, enabled: true, revision: 1, lastOutcome: outcome("rejected", "r1") });
		run.compaction({ input: 8000, output: 300 });
		run.stats.noteEdit("reset");
		states.push({ version: 1, enabled: true, revision: 2, lastOutcome: outcome("reset", "z1") });
		// A projection recovered after resume is "applied" without an edit trace: not a model edit.
		states.push({ version: 1, enabled: true, revision: 3, checkpoint: checkpoint(3, false), lastOutcome: outcome("applied", "rec", 900, 900) });
		run.stats.noteReminder("budget-reserve");
		run.request([user, call, result], { input: 700, output: 20, cacheRead: 600 }, 100);
		run.stats.agentEnded();
		const info = { sessionId: "s", sessionFile: "/x/s.jsonl", model: "p/qwen3.6-27b", budget: 10_000, contextWindow: 20_000 };
		const live = run.stats.document(run.snapshot(), info, NOW);
		assert.deepEqual(live.contextManagement, {
			editsApplied: 1, editsRejected: 1, resets: 1, estimatedTokensRemovedByEdits: 700,
			guardWithheldRequests: 1, reminders: { "50%": 1, "75%": 1, "budget-reserve": 1 },
		});

		const meter = new PrefixReuseMeter("auto");
		meter.restore(run.records as FlopsRequestRecord[]);
		const restored = new TrajectoryStats({ steps: true });
		restored.restore({ records: run.records, states, summaryCount: 1 });
		const rebuilt = restored.document({ totals: meter.totals, constants: meter.lastConstants, unmeasuredResponses: 0 }, info, NOW);
		assert.deepEqual(editCountsFromStates(states), { applied: 1, rejected: 1, resets: 1, estimatedTokensRemoved: 700 });
		const { final: _f, endReason: _e, ...liveRest } = live;
		const { final, endReason, ...rebuiltRest } = rebuilt;
		assert.deepEqual([final, endReason], [false, null], "a restored session is not final until a run ends");
		assert.deepEqual(rebuiltRest, liveRest);
		assertInvariants(rebuilt);
	});

	test("restoring records written without the stats annotation (bb3cb87 sessions) leaves latency null", () => {
		const run = createRun();
		run.request([user], { input: 1000, output: 100 }, 300);
		const legacy = run.records.map(({ stats: _stats, ...record }) => record);
		const restored = new TrajectoryStats();
		restored.restore({ records: legacy, states: [], summaryCount: 0 });
		const document = restored.document(run.snapshot(), {}, NOW);
		assert.deepEqual(document.steps!.latencyMs, [null]);
		assert.equal(document.startedAt, null, "legacy records without a response time have no start");
		assert.equal(document.wallSeconds, null);
		assert.deepEqual(document.contextManagement.reminders, {});
	});

	test("PI_CLM_STATS_STEPS=off omits the columns and keeps everything else", () => {
		const withSteps = createRun();
		const without = createRun({ steps: false });
		for (const run of [withSteps, without]) threeRequests(run);
		const full = withSteps.stats.document(withSteps.snapshot(), {}, NOW);
		const slim = without.stats.document(without.snapshot(), {}, NOW);
		assert.equal("steps" in slim, false);
		const { steps: _steps, ...rest } = full;
		assert.deepEqual(slim, rest);
	});

	test("environment parsing and the default file name", () => {
		assert.deepEqual(statsConfigFromEnv({}), { enabled: true, steps: true });
		assert.deepEqual(statsConfigFromEnv({ PI_CLM_STATS: "on", PI_CLM_STATS_STEPS: "off", PI_CLM_STATS_FILE: " /out/a.json " }), { enabled: true, steps: false, file: "/out/a.json" });
		assert.equal(statsConfigFromEnv({ PI_CLM_STATS: "OFF" }).enabled, false);
		assert.throws(() => statsConfigFromEnv({ PI_CLM_STATS: "1" }), /PI_CLM_STATS must be on or off, got 1/);
		assert.throws(() => statsConfigFromEnv({ PI_CLM_STATS_STEPS: "no" }), /PI_CLM_STATS_STEPS must be on or off/);
		assert.equal(statsFilePath({}, "/s/2026-01-01T00-00-00-000Z_abc.jsonl"), "/s/2026-01-01T00-00-00-000Z_abc.clm-stats.json");
		assert.equal(statsFilePath({}, "/s/session"), "/s/session.clm-stats.json");
		assert.equal(statsFilePath({ file: "/out/a.json" }, "/s/x.jsonl"), "/out/a.json");
		assert.equal(statsFilePath({}, undefined), undefined);
		assert.ok(!statsFilePath({}, "/s/x.jsonl")!.endsWith(".jsonl"), "Pi lists *.jsonl as sessions; the sidecar must not match");
	});

	test("atomic write creates parent directories and leaves no temporary file", async () => {
		const directory = await mkdtemp(join(tmpdir(), "pi-clm-stats-"));
		try {
			const path = join(directory, "a", "b", "stats.json");
			writeFileAtomic(path, "{\"x\":1}\n");
			writeFileAtomic(path, "{\"x\":2}\n");
			assert.deepEqual(JSON.parse(await readFile(path, "utf8")), { x: 2 });
			assert.deepEqual(await readdir(join(directory, "a", "b")), ["stats.json"]);
		} finally {
			await rm(directory, { recursive: true, force: true });
		}
	});
});
