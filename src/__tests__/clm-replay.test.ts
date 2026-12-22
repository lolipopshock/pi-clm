import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { after, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import { contentKey, replay } from "../../docs/examples/clm_replay.ts";
import { LIVE_CONTEXT_NOTICES } from "../notice-anchors.ts";
import { createProjectionCheckpoint } from "../projection.ts";
import { STATS_ENTRY, StatsRecorder, type RequestStatsEntry } from "../stats.ts";
import type { LiveContextMessage } from "../types.ts";

const here = dirname(fileURLToPath(import.meta.url));
const statsScript = join(here, "..", "..", "docs", "examples", "clm_stats.py");

const usage = (input: number, cacheRead: number, output: number) => ({
	input, cacheRead, cacheWrite: 0, output, totalTokens: input + cacheRead + output,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
});
const user: LiveContextMessage = { role: "user", content: [{ type: "text", text: "Count the lines." }], timestamp: 1 };
const reply = (id: string, u: ReturnType<typeof usage>, stopReason: string, timestamp: number, text?: string): LiveContextMessage => ({
	role: "assistant",
	content: [
		...(text === undefined ? [] : [{ type: "text", text }]),
		...(stopReason === "toolUse" ? [{ type: "toolCall", id, name: "read", arguments: { path: `/w/${id}` } }] : []),
	],
	api: "openai-completions", provider: "vllm", model: "qwen3.6-27b", usage: u, stopReason, timestamp,
});
const result = (id: string, text: string, timestamp: number): LiveContextMessage => ({
	role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text }], isError: false, timestamp,
});

const a1 = reply("c1", usage(1000, 0, 20), "toolUse", 2, "\n\n");
const r1 = result("c1", "x".repeat(4000), 3);
const failedReply = reply("", usage(0, 0, 0), "error", 4);
const a2 = reply("c2", usage(2000, 1000, 30), "toolUse", 5);
const r2 = result("c2", "y".repeat(4000), 6);
const notes: LiveContextMessage = { role: "custom", customType: "live-context-projection", content: "[context role=notes]\nTwo files read; 120 lines.", display: false, timestamp: 7 };
// The model's edit: the live conversation (without the retried failure) became [user, notes].
const checkpoint = createProjectionCheckpoint({
	revision: 1, sourceMessages: [user, a1, r1, a2, r2], projectedMessages: [user, notes],
	beforeEstimate: 2000, afterEstimate: 40, estimateUnit: "tokens", createdAt: "2026-12-01T02:00:07.000Z",
});
const a3 = reply("", usage(200, 900, 10), "stop", 8, "120 lines.");

function session(entries: Record<string, unknown>[]): string {
	let parentId: string | null = null;
	const lines: Record<string, unknown>[] = [{ type: "session", version: 3, id: "s1", timestamp: "2026-12-01T02:00:00.000Z", cwd: "/w" }];
	entries.forEach((entry, index) => {
		const id = `e${index + 1}`;
		lines.push({ id, parentId, timestamp: new Date(Date.UTC(2026, 11, 1, 2, 0, index + 1)).toISOString(), ...entry });
		parentId = id;
	});
	return lines.map((line) => JSON.stringify(line)).join("\n") + "\n";
}
const message = (m: LiveContextMessage) => ({ type: "message", message: m });
const RUN = session([
	message(user),
	message(a1),
	message(r1),
	message(failedReply), // Pi retried it: gone from the live conversation, kept in the file
	message(a2),
	message(r2),
	{ type: "custom", customType: "live-context-state", data: { version: 1, enabled: true, revision: 1, checkpoint, lastOutcome: { kind: "applied", at: "t1" } } },
	message(a3),
]);

describe("clm_replay.ts: requests rebuilt from the session file", () => {
	const requests = replay(RUN, { headerTokens: 500 }).filter((line) => line.kind === "request");

	test("one line per reply; a retried failure is left out of later requests; the checkpoint applies", () => {
		assert.deepEqual(requests.map((line) => [line.entryId, line.projection, (line.messages as string[]).length]), [
			["e2", "raw", 1],
			["e4", "raw", 3],
			["e5", "raw", 3], // user, a1, r1: the failed reply is not in it
			["e8", "applied", 2], // user, notes
		]);
		assert.deepEqual(requests[3]!.messages, [contentKey(user as never), contentKey({ role: "user", content: notes.content })]);
	});

	test("content keys skip whitespace-only text, which Pi does not send", () => {
		assert.equal(contentKey(a1 as never), contentKey({ role: "assistant", content: [{ type: "toolCall", name: "read", arguments: { path: "/w/c1" } }] }));
	});

	test("the reused prefix: an appended turn reuses the whole previous prompt; after an edit, the system-and-tools unit and the first message", () => {
		const [first, failed, second, afterEdit] = requests;
		assert.deepEqual([first!.reusedTokens, first!.reusedUnits, first!.prefixOf], [0, 0, null]);
		assert.equal(failed!.reusedTokens, null, "no usage, no reuse");
		assert.deepEqual([second!.reusedTokens, second!.reusedUnits, second!.prefixOf], [1000, 2, 1]);
		// Request 1 split its 1,000 tokens: 500 for the system prompt and tools (--header-tokens), 500 for the user message.
		assert.deepEqual([afterEdit!.reusedTokens, afterEdit!.reusedUnits, afterEdit!.prefixOf], [1000, 2, 1]);
	});

	test("a failed reply that was not retried (the run stopped there) stays in the conversation", () => {
		const resumedCheckpoint = createProjectionCheckpoint({
			revision: 1, sourceMessages: [user, a1, r1, a2, r2], projectedMessages: [user, notes],
			beforeEstimate: 2000, afterEstimate: 40, estimateUnit: "tokens", createdAt: "2026-12-01T02:00:07.000Z",
		});
		const failedLast = session([
			message(user), message(a1), message(r1), message(a2), message(r2),
			{ type: "custom", customType: "live-context-state", data: { version: 1, enabled: true, revision: 1, checkpoint: resumedCheckpoint, lastOutcome: { kind: "applied", at: "t1" } } },
			message(failedReply), // not retried: the run stopped here
			message({ role: "user", content: [{ type: "text", text: "Go on." }], timestamp: 9 }),
			message(a3),
		]);
		const last = replay(failedLast).filter((line) => line.kind === "request").at(-1)!;
		assert.equal(last.projection, "applied");
		assert.equal((last.messages as string[]).length, 4, "user, notes, the failed reply, the new prompt");
	});
});

describe("clm_stats.py --replay: prefix-match FLOPs", { skip: spawnSync("python3", ["--version"]).status !== 0 && "python3 not available" }, () => {
	const directory = mkdtempSync(join(tmpdir(), "pi-clm-replay-"));
	after(() => rmSync(directory, { recursive: true, force: true }));

	test("the replay's reused prefix becomes R; a summary reuses nothing", () => {
		const path = join(directory, "session.jsonl");
		const replayPath = join(directory, "session.replay.jsonl");
		writeFileSync(path, RUN);
		writeFileSync(replayPath, replay(RUN, { headerTokens: 500 }).map((line) => JSON.stringify(line)).join("\n") + "\n");
		const out = spawnSync("python3", [statsScript, "-o", "-", "--per-token", "2", "--per-pair", "0", "--replay", replayPath, path], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
		assert.equal(out.status, 0, out.stderr);
		const document = JSON.parse(out.stdout);
		assert.deepEqual(document.steps.prefixReusedTokens, [0, 1000, 1000]);
		assert.deepEqual(document.prefixMatch, { source: "replay", reusedSum: 2000, missingRequests: 0, inexactRequests: 0 });
		// Linear term only: 2 FLOPs per prefilled or generated token.
		assert.equal(document.cost.flopsPrefixMatch, 2 * ((1000 - 0 + 20) + (3000 - 1000 + 30) + (1100 - 1000 + 10)));
		assert.equal(document.cost.flops, 2 * ((1000 + 20) + (2000 + 30) + (200 + 10)), "server-cached FLOPs unchanged");
	});
});

describe("recorded and rebuilt reused prefix agree", { skip: spawnSync("python3", ["--version"]).status !== 0 && "python3 not available" }, () => {
	const directory = mkdtempSync(join(tmpdir(), "pi-clm-recorded-"));
	after(() => rmSync(directory, { recursive: true, force: true }));

	test("on one session, the R pi-clm records live equals the R clm_replay.ts rebuilds, and so do the prefix-match FLOPs", () => {
		// What pi-clm sent, in OpenAI form: the request after the edit starts over from [user, notes].
		const tools = [{ type: "function", function: { name: "read", parameters: {} } }];
		const wire = (messages: unknown[]) => ({ model: "qwen3.6-27b", messages: [{ role: "system", content: "You are Pi." }, ...messages], tools });
		const u = { role: "user", content: "Count the lines." };
		const call = (id: string) => ({ role: "assistant", content: null, tool_calls: [{ id, type: "function", function: { name: "read", arguments: JSON.stringify({ path: `/w/${id}` }) } }] });
		const tool = (id: string, text: string) => ({ role: "tool", tool_call_id: id, content: text });
		const sent: [unknown, LiveContextMessage][] = [
			[wire([u]), a1],
			[wire([u, call("c1"), tool("c1", "x".repeat(4000))]), failedReply],
			[wire([u, call("c1"), tool("c1", "x".repeat(4000))]), a2], // Pi's retry of the failed request
			[wire([u, { role: "user", content: notes.content }]), a3],
		];
		const recorder = new StatsRecorder();
		const records = sent.map(([payload, answer]) => {
			recorder.observeRequest(payload, 0);
			return recorder.observeResponse((answer as unknown as { usage: ReturnType<typeof usage> }).usage, answer.timestamp as number, 0);
		});

		// The session file with the records after each reply, as the extension appends them.
		const stats = (index: number) => ({ type: "custom", customType: STATS_ENTRY, data: records[index] });
		const recordedRun = session([
			message(user),
			message(a1), stats(0),
			message(r1),
			message(failedReply), stats(1),
			message(a2), stats(2),
			message(r2),
			{ type: "custom", customType: "live-context-state", data: { version: 1, enabled: true, revision: 1, checkpoint, lastOutcome: { kind: "applied", at: "t1" } } },
			message(a3), stats(3),
		]);
		// The system prompt and tools unit: the replay estimates it; give it the weight the recorder charged.
		const headerTokens = (records[0] as RequestStatsEntry).newUnits[0]![1];
		const rebuilt = replay(recordedRun, { headerTokens }).filter((line) => line.kind === "request");
		assert.deepEqual(
			records.map((entry) => (entry.kind === "request" ? entry.reusedTokens : null)),
			rebuilt.map((line) => line.reusedTokens),
		);
		assert.deepEqual(records.map((entry) => (entry.kind === "request" ? entry.reusedTokens : null)), [0, null, 1000, 1000]);

		const path = join(directory, "session.jsonl");
		const replayPath = join(directory, "session.replay.jsonl");
		writeFileSync(path, recordedRun);
		writeFileSync(replayPath, rebuilt.map((line) => JSON.stringify(line)).join("\n") + "\n");
		const runStats = (extra: string[]) => {
			const out = spawnSync("python3", [statsScript, "-o", "-", "--per-token", "2", "--per-pair", "1e-3", ...extra, path], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
			assert.equal(out.status, 0, out.stderr);
			return JSON.parse(out.stdout);
		};
		const fromRecords = runStats([]);
		const fromReplay = runStats(["--replay", replayPath]);
		assert.equal(fromRecords.prefixMatch.source, "recorded");
		assert.equal(fromReplay.prefixMatch.source, "replay");
		assert.deepEqual(fromRecords.steps.prefixReusedTokens, fromReplay.steps.prefixReusedTokens);
		assert.equal(fromRecords.cost.flopsPrefixMatch, fromReplay.cost.flopsPrefixMatch);
	});

	test("replays anchored live-context-notices on the emitting request and subsequent turns, and retires them on next revision", () => {
		const u1: LiveContextMessage = { role: "user", content: "check budget", timestamp: 1 };
		const r1Reply = reply("", usage(1000, 0, 20), "stop", 10, "working");
		const u2: LiveContextMessage = { role: "user", content: "continue", timestamp: 11 };
		const r2Reply = reply("", usage(1200, 0, 20), "stop", 20, "done");
		const u3: LiveContextMessage = { role: "user", content: "after reset", timestamp: 21 };
		const r3Reply = reply("", usage(500, 0, 20), "stop", 30, "fresh");
		const run = session([
			message(u1),
			{
				type: "custom",
				customType: LIVE_CONTEXT_NOTICES,
				data: { version: 1, revision: 0, replyAt: 10, notices: [{ content: "[CLM BUDGET] 50%", timestamp: 9, kind: "budget" }] },
			},
			message(r1Reply),
			message(u2),
			message(r2Reply),
			{
				type: "custom",
				customType: "live-context-state",
				data: { version: 1, enabled: true, revision: 1, lastOutcome: { kind: "reset", message: "reset", at: "t1" } },
			},
			message(u3),
			message(r3Reply),
		]);
		const rebuilt = replay(run, { headerTokens: 100 }).filter((line) => line.kind === "request");
		assert.equal(rebuilt.length, 3);
		// Turn 1 includes its own trailing anchored notice so reusedUnits on turn 2 matches StatsRecorder.
		assert.deepEqual(rebuilt[0]!.messages, [
			contentKey(u1 as never),
			contentKey({ role: "user", content: "[CLM BUDGET] 50%" }),
		]);
		assert.deepEqual(rebuilt[1]!.messages, [
			contentKey(u1 as never),
			contentKey({ role: "user", content: "[CLM BUDGET] 50%" }),
			contentKey(r1Reply as never),
			contentKey(u2 as never),
		]);
		assert.equal(rebuilt[1]!.reusedUnits, 3, "header + u1 + anchored notice are all reused");
		// After revision advances to 1, revision-0 anchored notice is retired.
		assert.deepEqual(rebuilt[2]!.messages, [
			contentKey(u1 as never),
			contentKey(r1Reply as never),
			contentKey(u2 as never),
			contentKey(r2Reply as never),
			contentKey(u3 as never),
		]);
	});
});
