import assert from "node:assert/strict";
import { describe, test } from "node:test";

import liveContextExtension from "../index.ts";
import {
	isStatsEntry,
	promptUnits,
	statsEnabledFromEnv,
	STATS_ENTRY,
	StatsRecorder,
	type RequestStatsEntry,
} from "../stats.ts";

const usage = (input: number, output: number, cacheRead?: number) => ({ input, output, cacheWrite: 0, ...(cacheRead === undefined ? {} : { cacheRead }) });
const tools = [{ type: "function", function: { name: "read" } }];
const payload = (messages: unknown[]) => ({ model: "m", messages, tools });
const user = { role: "user", content: "question" };
const reply = { role: "assistant", content: "looking" };
const result = { role: "tool", content: "x".repeat(300) };

function request(recorder: StatsRecorder, messages: unknown[], input: number, output: number, cacheRead?: number, replyAt?: number, sentMs = 0, endMs = 0) {
	recorder.observeRequest(payload(messages), sentMs);
	return recorder.observeResponse(usage(input, output, cacheRead), replyAt, endMs);
}

describe("prefix-reuse records", () => {
	test("PI_CLM_STATS: on, 1, true or yes turn recording on; unset or anything else leaves it off", () => {
		assert.equal(statsEnabledFromEnv({}), false);
		for (const value of ["on", "1", "true", "yes", " ON "]) assert.equal(statsEnabledFromEnv({ PI_CLM_STATS: value }), true, value);
		for (const value of ["off", "0", "", "maybe"]) assert.equal(statsEnabledFromEnv({ PI_CLM_STATS: value }), false, value);
	});

	test("a request entry holds only the reused prefix, the trie nodes, the latency and the reply it belongs to", () => {
		const recorder = new StatsRecorder();
		const first = request(recorder, [user], 1000, 50, 0, 1_700_000_000_000, 1_000, 2_500) as RequestStatsEntry;
		assert.deepEqual(Object.keys(first), ["v", "kind", "replyAt", "latencyMs", "reusedTokens", "reusedUnits", "prefixOf", "newUnits"]);
		assert.deepEqual([first.v, first.kind, first.replyAt, first.latencyMs, first.reusedTokens, first.reusedUnits, first.prefixOf], [2, "request", 1_700_000_000_000, 1_500, 0, 0, null]);
		// Header unit (tools) and one unit per message; their weights sum to the prompt.
		assert.equal(first.newUnits.length, 2);
		assert.equal(first.newUnits.reduce((sum, [, weight]) => sum + weight, 0), 1000);
		assert.deepEqual(first.newUnits.map(([key]) => key), promptUnits(payload([user])).keys);
		assert.ok(isStatsEntry(first));
		// Append-only turn: reuses exactly the previous prompt (prompt = input + cache read).
		const second = request(recorder, [user, reply, result], 400, 20, 900) as RequestStatsEntry;
		assert.deepEqual([second.reusedTokens, second.reusedUnits, second.prefixOf], [1000, 2, 1]);
		assert.equal(second.newUnits.reduce((sum, [, weight]) => sum + weight, 0), 300);
		assert.equal("replyAt" in second, false, "omitted when the reply has no timestamp");
		// An edit in the middle: only the leading units before it are reused.
		const third = request(recorder, [user, { role: "assistant", content: "edited" }, result], 1500, 10) as RequestStatsEntry;
		assert.deepEqual([third.reusedTokens, third.reusedUnits, third.prefixOf], [1000, 2, 1], "the matched units were added by request 1");
	});

	test("a reply without a prompt count is a no-usage entry and adds nothing to the trie", () => {
		const recorder = new StatsRecorder();
		recorder.observeRequest(payload([user]), 10);
		assert.deepEqual(recorder.observeResponse({ input: 0, output: 0 }, 5, 30), { v: 2, kind: "no-usage", replyAt: 5, latencyMs: 20 });
		const next = request(recorder, [user], 100, 1) as RequestStatsEntry;
		assert.equal(next.prefixOf, null);
	});

	test("restore rebuilds the trie from the branch: a resumed session reuses prefixes like an uninterrupted one", () => {
		const turns: unknown[][] = [[user], [user, reply, result], [user, reply, result, reply], [user, reply, result, reply, result]];
		const continuous = new StatsRecorder();
		const branch: { type: string; customType: string; data: unknown }[] = [];
		const record = (entry: unknown) => branch.push({ type: "custom", customType: STATS_ENTRY, data: entry });
		turns.slice(0, 2).forEach((messages, index) => record(request(continuous, messages, 1000 * (index + 1), 10)));
		record(continuous.observeResponse(undefined, undefined, 0)); // no-usage: not counted
		const resumed = new StatsRecorder();
		resumed.restore(branch);
		for (const messages of turns.slice(2)) {
			const a = request(continuous, messages, 5000, 10) as RequestStatsEntry;
			const b = request(resumed, messages, 5000, 10) as RequestStatsEntry;
			assert.deepEqual(b, a);
		}
	});

	test("restore also reads version 1 entries, whose request numbers counted compactions with usage", () => {
		const fresh = new StatsRecorder();
		const one = request(fresh, [user], 1000, 10) as RequestStatsEntry;
		const v1 = (data: Record<string, unknown>) => ({ type: "custom", customType: STATS_ENTRY, data: { v: 1, ...data } });
		const branch = [
			v1({ kind: "request", promptTokens: 1000, reusedUnits: 0, prefixOf: null, newUnits: one.newUnits }),
			v1({ kind: "compaction", promptTokens: 500 }), // request number 2
			v1({ kind: "end", reason: "agent_end" }),
		];
		const resumed = new StatsRecorder();
		resumed.restore(branch);
		const next = request(resumed, [user, reply], 1200, 10) as RequestStatsEntry;
		assert.deepEqual([next.prefixOf, next.reusedTokens, next.reusedUnits], [1, 1000, 2]);
		const after = request(resumed, [user, reply, result], 1500, 10) as RequestStatsEntry;
		assert.equal(after.prefixOf, 3, "numbering continued past the v1 compaction");
	});
});
