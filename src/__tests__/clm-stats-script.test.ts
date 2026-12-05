import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { after, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const script = join(here, "..", "..", "docs", "examples", "clm_stats.py");
const python = spawnSync("python3", ["--version"]);
const skip = python.status !== 0 && "python3 not available";

/** A Pi session file as Pi writes it: header, then entries chained by parentId. */
function sessionLines(entries: Record<string, unknown>[]): string {
	let parentId: string | null = null;
	const lines: Record<string, unknown>[] = [{ type: "session", version: 3, id: "s1", timestamp: "2026-12-01T02:00:00.000Z", cwd: "/w" }];
	entries.forEach((entry, index) => {
		const id = `e${index + 1}`;
		lines.push({ id, parentId, timestamp: new Date(Date.UTC(2026, 11, 1, 2, 0, index + 1)).toISOString(), ...entry });
		parentId = id;
	});
	return lines.map((line) => JSON.stringify(line)).join("\n") + "\n";
}

const usage = (input: number, cacheRead: number, output: number) => ({ input, cacheRead, cacheWrite: 0, output, totalTokens: input + cacheRead + output });
const assistant = (u: ReturnType<typeof usage>, stopReason: string, at: number) => ({
	type: "message",
	message: { role: "assistant", content: [], provider: "vllm", model: "qwen3.6-27b", usage: u, stopReason, timestamp: at },
});
const message = (role: string, at: number) => ({ type: "message", message: { role, content: [{ type: "text", text: role }], timestamp: at } });
const custom = (customType: string, data: unknown) => ({ type: "custom", customType, data });

/** A run: three requests, one Pi compaction between them, one failed request, a final answer. */
const RUN = [
	{ type: "model_change", provider: "vllm", modelId: "qwen3.6-27b" },
	message("user", Date.UTC(2026, 11, 1, 2, 0, 1)),
	assistant(usage(1000, 0, 50), "toolUse", Date.UTC(2026, 11, 1, 2, 0, 2)),
	message("toolResult", Date.UTC(2026, 11, 1, 2, 0, 3)),
	assistant(usage(200, 1000, 30), "toolUse", Date.UTC(2026, 11, 1, 2, 0, 4)),
	{ type: "compaction", summary: "s", firstKeptEntryId: "e4", tokensBefore: 1230, usage: usage(900, 0, 100) },
	assistant(usage(0, 0, 0), "error", Date.UTC(2026, 11, 1, 2, 0, 6)),
	assistant(usage(300, 800, 20), "stop", Date.UTC(2026, 11, 1, 2, 0, 9)),
];

describe("clm_stats.py: cost from the session file alone", () => {
	const directory = mkdtempSync(join(tmpdir(), "pi-clm-stats-"));
	after(() => rmSync(directory, { recursive: true, force: true }));
	let n = 0;
	const write = (entries: Record<string, unknown>[]) => {
		const path = join(directory, `session-${++n}.jsonl`);
		writeFileSync(path, sessionLines(entries));
		return path;
	};
	const run = (path: string, extra: string[] = []) => {
		const out = spawnSync("python3", [script, "-o", "-", ...extra, path], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
		assert.equal(out.status, 0, out.stderr);
		return JSON.parse(out.stdout);
	};

	test("Pi's usage gives the tokens, the compaction's summary call included; a reply without usage is a failed request", { skip }, () => {
		const document = run(write(RUN));
		assert.deepEqual(document.tokens, {
			requests: 3,
			modelCalls: 4,
			failedRequests: 1,
			promptSum: 1000 + 1200 + 900 + 1100,
			outputSum: 200,
			totalSum: 4400,
			cachedSum: 1800,
			prefilledSum: 2400,
		});
		assert.equal(document.cost.decodedTokens, 200);
		assert.equal(document.cost.cachedPositiveCalls, 2);
		assert.deepEqual(document.summaries, {
			count: 1, promptTokens: 900, outputTokens: 100, cachedTokens: 0, flops: document.steps.flops[2], withoutUsage: 0,
		});
		assert.deepEqual(document.steps.kind, ["request", "request", "summary", "request"]);
		assert.deepEqual(document.context, {
			budget: null, contextWindow: null, peakPromptTokens: 1200, peakAtRequest: 2, peakTotalTokens: 1230, lastPromptTokens: 1100,
		});
		assert.deepEqual([document.final, document.endReason, document.model], [true, "stop", "vllm/qwen3.6-27b"]);
		assert.deepEqual([document.startedAt, document.updatedAt, document.wallSeconds], ["2026-12-01T02:00:01.000Z", "2026-12-01T02:00:09.000Z", 8]);
	});

	test("FLOPs use the server's cached tokens as the reused prefix, for every call", { skip }, () => {
		const path = write(RUN);
		// Linear term only: 2 FLOPs per prefilled or generated token.
		const linear = run(path, ["--per-token", "2", "--per-pair", "0"]);
		assert.equal(linear.cost.flops, 2 * (4200 - 1800 + 200));
		const auto = run(path);
		assert.equal(auto.cost.constants.source, "27b", "picked from the model id");
		const { perToken, perAttentionPair } = auto.cost.constants;
		const call = (P: number, R: number, G: number) => perToken * (P - R + G) + perAttentionPair * ((P * P - R * R) / 2 + G * P + (G * G) / 2);
		const want = [call(1000, 0, 50), call(1200, 1000, 30), call(900, 0, 100), call(1100, 800, 20)];
		want.forEach((value, index) => assert.ok(Math.abs(auto.steps.flops[index] - value) < 1, `step ${index}`));
		assert.ok(Math.abs(auto.cost.flops - want.reduce((a, b) => a + b, 0)) < 1);
		assert.ok(Math.abs(auto.cost.flops - auto.cost.flopsLinear - auto.cost.flopsAttention) < 1);
		// A closed model: token counts, no FLOPs.
		const off = run(path, ["--flops-model", "off", "--no-steps", "--budget", "3000", "--context-window", "65536"]);
		assert.deepEqual([off.cost.flops, off.cost.constants, off.summaries.flops, off.cost.decodedTokens], [null, null, null, 200]);
		assert.equal("steps" in off, false);
		assert.deepEqual([off.context.budget, off.context.contextWindow], [3000, 65536]);
	});

	test("a run that died on a context-length refusal did not finish; a compaction without usage counts nowhere", { skip }, () => {
		const document = run(write([
			...RUN.slice(0, 5),
			{ type: "compaction", summary: "s", firstKeptEntryId: "e4", tokensBefore: 1230 },
			assistant(usage(0, 0, 0), "error", Date.UTC(2026, 11, 1, 2, 0, 7)),
		]));
		assert.deepEqual([document.final, document.endReason], [false, "error"]);
		assert.deepEqual([document.tokens.modelCalls, document.tokens.failedRequests, document.summaries.withoutUsage, document.summaries.count], [2, 1, 1, 0]);
	});

	test("pi-clm's own entries: edits, and compactions at Pi's threshold by the model or by Pi", { skip }, () => {
		const compaction = (kind: string, revision: number) =>
			custom("live-context-compaction", { version: 1, kind, revision, tokens: 50_000, source: "pi", threshold: 49_152, window: 65_536 });
		const state = (revision: number, kind: string, at: string) =>
			custom("live-context-state", { version: 1, enabled: true, revision, lastOutcome: { kind, at } });
		const document = run(write([
			...RUN,
			compaction("clm-compact", 10),
			state(11, "applied", "t1"), // the model compacted
			state(11, "applied", "t1"), // the same state saved again does not count twice
			compaction("clm-compact", 11),
			state(11, "rejected", "t2"),
			compaction("pi-compaction", 11), // it did not: Pi's summary ran
			custom("live-context-compaction", { version: 1, kind: "pi-compaction-failed", revision: 11, reason: "overflow", willRetry: true }),
		]));
		assert.deepEqual(document.contextManagement.autoCompactions, { requested: 2, doneByModel: 1, piFallback: 1, piFailed: 1 });
		assert.equal(document.contextManagement.editsRejected, 1);
	});

	test("recorded entries (\"stats\": \"on\") give the reused prefix, matched to replies by timestamp; --replay overrides", { skip }, () => {
		const at = (second: number) => Date.UTC(2026, 11, 1, 2, 0, second);
		const stats = (data: Record<string, unknown>) => custom("pi-clm-stats", { v: 2, ...data });
		const recorded = [
			...RUN.slice(0, 3), stats({ kind: "request", replyAt: at(2), latencyMs: 900, reusedTokens: 0 }),
			...RUN.slice(3, 5), stats({ kind: "request", replyAt: at(4), latencyMs: 400, reusedTokens: 1000 }),
			RUN[5]!,
			RUN[6]!, stats({ kind: "no-usage", replyAt: at(6), latencyMs: 50 }),
			RUN[7]!, stats({ kind: "request", replyAt: at(9), latencyMs: 300, reusedTokens: 700 }),
		];
		const path = write(recorded);
		const document = run(path, ["--per-token", "2", "--per-pair", "0"]);
		assert.deepEqual(document.prefixMatch, { source: "recorded", reusedSum: 1700, missingRequests: 0, inexactRequests: 0 });
		assert.deepEqual(document.latency, { requests: 4, sumMs: 1650, maxMs: 900 });
		assert.deepEqual(document.steps.prefixReusedTokens, [0, 1000, 0, 700], "a summary reuses nothing");
		assert.equal(document.cost.flopsPrefixMatch, 2 * ((1000 + 50) + (1200 - 1000 + 30) + (900 + 100) + (1100 - 700 + 20)));
		// The records change nothing else.
		const plain = run(write(RUN), ["--per-token", "2", "--per-pair", "0"]);
		assert.deepEqual([document.tokens, document.cost.flops], [plain.tokens, plain.cost.flops]);
		assert.equal("prefixMatch" in plain, false);
		assert.equal("latency" in plain, false);

		// A reply whose entry is missing (a run killed between reply and record) counts as missing, not shifted.
		const gap = write(recorded.filter((entry) => !(entry.type === "custom" && ((entry as { data?: { replyAt?: number } }).data?.replyAt === at(4)))));
		const partial = run(gap, ["--per-token", "2", "--per-pair", "0"]);
		assert.deepEqual([partial.prefixMatch.missingRequests, partial.steps.prefixReusedTokens], [1, [0, 0, 0, 700]]);

		// An explicit replay output wins over the records.
		const replayPath = join(directory, "override.replay.jsonl");
		writeFileSync(replayPath, ["e3", "e6", "e11"].map((entryId, i) => JSON.stringify({ kind: "request", entryId, reusedTokens: [0, 900, 800][i] })).join("\n") + "\n");
		const replayed = run(path, ["--per-token", "2", "--per-pair", "0", "--replay", replayPath]);
		assert.equal(replayed.prefixMatch.source, "replay");
		assert.deepEqual(replayed.steps.prefixReusedTokens, [0, 900, 0, 800]);
	});

	test("only the active branch counts; a session without model calls exits 1", { skip }, () => {
		// A second branch from e2: the abandoned replies of the first one are not counted.
		const lines = sessionLines(RUN).trimEnd().split("\n");
		lines.push(JSON.stringify({ id: "b1", parentId: "e2", timestamp: "2026-12-01T03:00:00.000Z", ...assistant(usage(400, 0, 7), "stop", Date.UTC(2026, 11, 1, 3)) }));
		const branched = join(directory, "branched.jsonl");
		writeFileSync(branched, lines.join("\n") + "\n");
		const document = run(branched);
		assert.deepEqual([document.tokens.modelCalls, document.tokens.promptSum, document.cost.decodedTokens], [1, 400, 7]);

		const empty = write([message("user", 1)]);
		const out = spawnSync("python3", [script, empty], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
		assert.equal(out.status, 1);
		assert.match(out.stderr, /no model calls/);
	});
});
