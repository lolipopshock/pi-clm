import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import liveContextExtension from "../index.ts";
import {
	isStatsEntry,
	LEGACY_FLOPS_ENTRY,
	promptUnits,
	statsEnabledFromEnv,
	STATS_ENTRY,
	StatsRecorder,
	type RequestStatsEntry,
} from "../stats.ts";
import { FIXTURE_LAST_MESSAGES, fixturePayload, runFixtureSession } from "./stats-fixture-driver.ts";

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, "fixtures");
const script = join(here, "..", "..", "docs", "examples", "clm_stats.py");

const usage = (input: number, output: number, cacheRead?: number) => ({ input, output, cacheWrite: 0, ...(cacheRead === undefined ? {} : { cacheRead }) });
const tools = [{ type: "function", function: { name: "read" } }];
const payload = (messages: unknown[]) => ({ model: "m", messages, tools });
const user = { role: "user", content: "question" };
const reply = { role: "assistant", content: "looking" };
const result = { role: "tool", content: "x".repeat(300) };

function request(recorder: StatsRecorder, messages: unknown[], input: number, output: number, cacheRead?: number, sentMs = 0, endMs = 0) {
	recorder.observeRequest(payload(messages), sentMs);
	return recorder.observeResponse(usage(input, output, cacheRead), "qwen3.6-27b", endMs);
}

describe("accounting records", () => {
	test("PI_CLM_STATS: on, 1, true or yes turn recording on; unset or anything else leaves it off", () => {
		assert.equal(statsEnabledFromEnv({}), false);
		for (const value of ["on", "1", "true", "yes", " ON "]) assert.equal(statsEnabledFromEnv({ PI_CLM_STATS: value }), true, value);
		for (const value of ["off", "0", "", "maybe"]) assert.equal(statsEnabledFromEnv({ PI_CLM_STATS: value }), false, value);
	});

	test("a request entry holds the counts, timing, prefix match and trie nodes, and nothing computed", () => {
		const recorder = new StatsRecorder();
		const first = request(recorder, [user], 1000, 50, 0, 1_000, 2_500) as RequestStatsEntry;
		assert.deepEqual(Object.keys(first), ["v", "kind", "sentAt", "latencyMs", "model", "promptTokens", "outputTokens", "cachedTokens", "reusedTokens", "reusedUnits", "prefixOf", "newUnits"]);
		assert.deepEqual(
			[first.kind, first.sentAt, first.latencyMs, first.model, first.promptTokens, first.outputTokens, first.cachedTokens, first.reusedTokens, first.reusedUnits, first.prefixOf],
			["request", new Date(1_000).toISOString(), 1_500, "qwen3.6-27b", 1000, 50, 0, 0, 0, null],
		);
		// Header unit (tools) and one unit per message; their weights sum to the prompt.
		assert.equal(first.newUnits.length, 2);
		assert.equal(first.newUnits.reduce((sum, [, weight]) => sum + weight, 0), 1000);
		assert.deepEqual(first.newUnits.map(([key]) => key), promptUnits(payload([user])).keys);
		assert.ok(isStatsEntry(first));
		// Append-only turn: reuses exactly the previous prompt. Prompt = input + cache read.
		const second = request(recorder, [user, reply, result], 400, 20, 900) as RequestStatsEntry;
		assert.deepEqual([second.promptTokens, second.reusedTokens, second.reusedUnits, second.prefixOf, second.cachedTokens], [1300, 1000, 2, 1, 900]);
		assert.equal(second.newUnits.reduce((sum, [, weight]) => sum + weight, 0), 300);
		// An edit in the middle: only the leading units before it are reused.
		const third = request(recorder, [user, { role: "assistant", content: "edited" }, result], 1500, 10) as RequestStatsEntry;
		assert.deepEqual([third.reusedTokens, third.reusedUnits, third.prefixOf, third.cachedTokens], [1000, 2, 1, null], "the matched units were added by request 1");
	});

	test("a response without a prompt count is a no-usage entry; reminders and guard ride on the next entry", () => {
		const recorder = new StatsRecorder();
		recorder.noteReminder("75%");
		recorder.noteGuardWithheld();
		recorder.noteGuardWithheld();
		recorder.observeRequest(payload([user]), 10);
		const failed = recorder.observeResponse({ input: 0, output: 0 }, "m", 30);
		assert.deepEqual(failed, { v: 1, kind: "no-usage", sentAt: new Date(10).toISOString(), latencyMs: 20, model: "m", reminders: ["75%"], guardWithheld: 2 });
		const next = request(recorder, [user], 100, 1) as RequestStatsEntry;
		assert.equal(next.prefixOf, null, "a failed request adds nothing to the trie");
		assert.equal("reminders" in next, false);
		recorder.noteReminder("budget-reserve");
		const end = recorder.end("agent_end", { model: "vllm/m", budget: 3000, contextWindow: 65_536 });
		assert.deepEqual(end, { v: 1, kind: "end", reason: "agent_end", model: "vllm/m", budget: 3000, contextWindow: 65_536, peakPromptTokens: 100, reminders: ["budget-reserve"] });
	});

	test("compaction entries carry the summarization usage; one without usage records zeros", () => {
		const recorder = new StatsRecorder();
		assert.deepEqual(recorder.observeCompaction(usage(6000, 700, 2000), { reason: "threshold", model: "m" }), {
			v: 1, kind: "compaction", reason: "threshold", model: "m", promptTokens: 8000, outputTokens: 700, cachedTokens: 2000,
		});
		assert.deepEqual(recorder.observeCompaction(undefined, { reason: "manual" }), { v: 1, kind: "compaction", reason: "manual", promptTokens: 0, outputTokens: 0, cachedTokens: null });
	});

	test("restore rebuilds the trie from the branch: a resumed session reuses prefixes like an uninterrupted one", () => {
		const turns: unknown[][] = [[user], [user, reply, result], [user, reply, result, reply], [user, reply, result, reply, result]];
		const continuous = new StatsRecorder();
		const branch: { type: string; customType: string; data: unknown }[] = [];
		const record = (entry: unknown) => branch.push({ type: "custom", customType: STATS_ENTRY, data: entry });
		turns.slice(0, 2).forEach((messages, index) => record(request(continuous, messages, 1000 * (index + 1), 10)));
		record(continuous.observeCompaction(usage(500, 50), {})); // a counted model call: numbering continues past it
		record(continuous.observeResponse(undefined, "m", 0)); // no-usage: not counted
		const resumed = new StatsRecorder();
		resumed.restore(branch);
		assert.equal(resumed.entries, 4);
		for (const messages of turns.slice(2)) {
			const a = request(continuous, messages, 5000, 10) as RequestStatsEntry;
			const b = request(resumed, messages, 5000, 10) as RequestStatsEntry;
			assert.deepEqual(b, a);
		}
		// Request numbers count the compaction (3) but not the failed response: the third request
		// is 4 and extends request 2, the fourth extends request 4.
		const again = new StatsRecorder();
		again.restore(branch);
		assert.equal(again.end("session_shutdown", {}).peakPromptTokens, 2000, "peak restored from the entries");
		const next = request(again, turns[2]!, 5000, 10) as RequestStatsEntry;
		assert.deepEqual([next.prefixOf, next.reusedTokens], [2, 2000]);
		const after = request(again, turns[3]!, 6000, 10) as RequestStatsEntry;
		assert.deepEqual([after.prefixOf, after.reusedTokens], [4, 5000]);
	});

	test("restore also reads the pi-clm-flops records of earlier versions, with the same trie", async () => {
		const legacy = readFileSync(join(fixtures, "stats-session.v1.jsonl"), "utf8").trim().split("\n").map((line) => JSON.parse(line));
		assert.ok(legacy.some((entry) => entry.customType === LEGACY_FLOPS_ENTRY));
		const current = await runFixtureSession((pi) => liveContextExtension(pi, { editingMode: "clm", budget: { contextBudget: 3000, reserve: 500 }, stats: true }), "/fixture/session.jsonl");
		const next = (branch: any[]) => {
			const recorder = new StatsRecorder();
			recorder.restore(branch);
			recorder.observeRequest(fixturePayload([...FIXTURE_LAST_MESSAGES, { role: "assistant", content: "done" }]), 0);
			return recorder.observeResponse(usage(1900, 5, 0), "qwen3.6-27b", 0) as RequestStatsEntry;
		};
		const fromLegacy = next(legacy);
		// The last request (7) of the session was prompt 1820; the next one extends all of it.
		assert.deepEqual([fromLegacy.prefixOf, fromLegacy.reusedTokens, fromLegacy.reusedUnits], [7, 1820, 8]);
		assert.deepEqual(next(current), fromLegacy);
	});
});

describe("clm_stats.py", () => {
	const python = spawnSync("python3", ["--version"]);
	const run = (session: string, extra: string[] = []) => {
		const out = spawnSync("python3", [script, "-o", "-", ...extra, session], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
		assert.equal(out.status, 0, out.stderr);
		return JSON.parse(out.stdout);
	};
	const expected = () => {
		const document = JSON.parse(readFileSync(join(fixtures, "stats-session.expected.clm-stats.json"), "utf8"));
		delete document.sessionFile;
		// Added after the fixture was written: generated tokens over all model calls.
		document.cost = { ...document.cost, decodedTokens: document.tokens.outputSum };
		return document;
	};

	test("the recorder's entries give exactly the stats file the live writer produced", { skip: python.status !== 0 && "python3 not available" }, async () => {
		// The expected file was written by the live stats writer (FLOPs meter) of the earlier
		// version on the same driven session; see stats-fixture-driver.ts.
		const directory = mkdtempSync(join(tmpdir(), "pi-clm-stats-"));
		try {
			const lines = await runFixtureSession((pi) => liveContextExtension(pi, { editingMode: "clm", budget: { contextBudget: 3000, reserve: 500 }, stats: true }), "/fixture/session.jsonl");
			assert.ok(lines.every((line) => line.customType !== LEGACY_FLOPS_ENTRY));
			const session = join(directory, "session.jsonl");
			writeFileSync(session, lines.map((line) => JSON.stringify(line)).join("\n") + "\n");
			const document = run(session);
			assert.equal(document.sessionFile, session);
			delete document.sessionFile;
			assert.deepEqual(document, expected());
		} finally {
			rmSync(directory, { recursive: true, force: true });
		}
	});

	test("sessions of the earlier version: the same numbers except the time of the last write", { skip: python.status !== 0 && "python3 not available" }, () => {
		const document = run(join(fixtures, "stats-session.v1.jsonl"), ["--budget", "3000", "--context-window", "65536"]);
		delete document.sessionFile;
		const want = expected();
		// The last live write (session_shutdown) is not in the session; the last entry is 2 ms earlier.
		assert.deepEqual([document.updatedAt, document.wallSeconds], ["2026-12-01T02:00:06.573Z", 6.573]);
		assert.deepEqual([want.updatedAt, want.wallSeconds], ["2026-12-01T02:00:06.575Z", 6.575]);
		for (const key of ["updatedAt", "wallSeconds"]) {
			delete document[key];
			delete want[key];
		}
		assert.deepEqual(document, want);
	});

	test("options: forced source, preset, explicit constants, no steps; nothing recorded exits 1", { skip: python.status !== 0 && "python3 not available" }, () => {
		const session = join(fixtures, "stats-session.v1.jsonl");
		const server = run(session, ["--source", "server"]);
		assert.deepEqual([server.cost.flopsSource, server.cost.flops], ["server-cached-tokens", null], "a request without a cache count makes the server total unknown");
		const nine = run(session, ["--flops-model", "9b", "--no-steps"]);
		assert.equal(nine.cost.constants.source, "9b");
		assert.equal("steps" in nine, false);
		const explicit = run(session, ["--per-token", "2", "--per-pair", "0"]);
		assert.equal(explicit.cost.flopsPrefixMatch, 2 * (explicit.tokens.promptSum - explicit.tokens.prefixReusedSum + explicit.tokens.outputSum));
		const off = run(session, ["--flops-model", "off"]);
		assert.deepEqual([off.cost.flops, off.cost.constants, off.tokens.promptSum], [null, null, 23_820]);
		assert.equal(off.cost.decodedTokens, off.steps.outputTokens.reduce((a: number, b: number) => a + b, 0), "decoded tokens need no constants");
		assert.equal(off.cost.decodedTokens, off.tokens.outputSum);
		const directory = mkdtempSync(join(tmpdir(), "pi-clm-stats-"));
		try {
			const empty = join(directory, "empty.jsonl");
			writeFileSync(empty, `${JSON.stringify({ type: "session", id: "x" })}\n`);
			const out = spawnSync("python3", [script, empty], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
			assert.equal(out.status, 1);
			assert.match(out.stderr, /PI_CLM_STATS=on/);
		} finally {
			rmSync(directory, { recursive: true, force: true });
		}
	});
});
