import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
	collectActiveAnchoredNotices,
	isAnchoredNoticeRecord,
	isRealAssistantReply,
	LIVE_CONTEXT_NOTICE_TYPE,
	LIVE_CONTEXT_NOTICES,
	reconstructAnchoredNotices,
	weaveAnchoredNotices,
	type AnchoredNoticeRecord,
} from "../notice-anchors.ts";
import type { LiveContextMessage } from "../types.ts";

describe("notice-anchors helpers", () => {
	test("reconstructAnchoredNotices validates records, ignores malformed entries, and keeps latest per replyAt", () => {
		const valid1: AnchoredNoticeRecord = {
			version: 1,
			revision: 1,
			replyAt: 100,
			notices: [{ content: "first", timestamp: 95, kind: "budget" }],
		};
		const valid1Updated: AnchoredNoticeRecord = {
			version: 1,
			revision: 1,
			replyAt: 100,
			notices: [{ content: "updated", timestamp: 96, kind: "budget" }],
		};
		const validNoKind: AnchoredNoticeRecord = {
			version: 1,
			revision: 2,
			replyAt: 200,
			notices: [{ content: "legacy-no-kind", timestamp: 199 }],
		};

		const map = reconstructAnchoredNotices([
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: valid1 },
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: { version: 1, revision: -1, replyAt: 50, notices: [{ content: "bad", timestamp: 1 }] } },
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: { version: 1, revision: 1, replyAt: 51, notices: [] } },
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: { version: 1, revision: 1, replyAt: 52, notices: [{ content: "bad-kind", timestamp: 1, kind: "unknown" }] } },
			{ type: "custom", customType: "other", data: valid1 },
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: valid1Updated },
			{ type: "custom", customType: LIVE_CONTEXT_NOTICES, data: validNoKind },
		]);

		assert.equal(map.size, 2);
		assert.deepEqual(map.get(100), valid1Updated);
		assert.deepEqual(map.get(200), validNoKind);
		assert.equal(isAnchoredNoticeRecord(valid1), true);
		assert.equal(isAnchoredNoticeRecord({ version: 2, revision: 0, replyAt: 1, notices: [{ content: "x", timestamp: 1 }] }), false);
	});

	test("weaveAnchoredNotices inserts immediately before matching assistant replies, respects minRevision, and preserves identity when unchanged", () => {
		const u0: LiveContextMessage = { role: "user", content: "start", timestamp: 1 };
		const a1: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "r1" }], timestamp: 10 };
		const sys1: LiveContextMessage = { role: "system", content: "delta", timestamp: 15 };
		const a2: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "r2" }], timestamp: 20 };
		const dupA2: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "r2-dup" }], timestamp: 20 };

		const anchored = new Map<number, AnchoredNoticeRecord>([
			[10, { version: 1, revision: 0, replyAt: 10, notices: [{ content: "old-rev", timestamp: 9, kind: "outcome" }] }],
			[20, {
				version: 1,
				revision: 1,
				replyAt: 20,
				notices: [
					{ content: "n1", timestamp: 18, kind: "outcome" },
					{ content: "n2", timestamp: 19, kind: "budget" },
				],
			}],
		]);

		const messages = [u0, a1, sys1, a2, dupA2];

		// minRevision = 1 filters out revision 0 record, inserts both notices in exact order after sys1 and before a2, and does not duplicate on dupA2.
		const woven = weaveAnchoredNotices(messages, anchored, 1);
		assert.equal(woven.changed, true);
		assert.equal(woven.messages.length, 7);
		assert.equal(woven.messages[0], u0);
		assert.equal(woven.messages[1], a1);
		assert.equal(woven.messages[2], sys1);
		assert.deepEqual(woven.messages[3], { role: "custom", customType: LIVE_CONTEXT_NOTICE_TYPE, content: "n1", display: false, timestamp: 18 });
		assert.deepEqual(woven.messages[4], { role: "custom", customType: LIVE_CONTEXT_NOTICE_TYPE, content: "n2", display: false, timestamp: 19 });
		assert.equal(woven.messages[5], a2);
		assert.equal(woven.messages[6], dupA2);

		// No matching revision returns original array reference untouched.
		const unchanged = weaveAnchoredNotices(messages, anchored, 2);
		assert.equal(unchanged.changed, false);
		assert.equal(unchanged.messages, messages);

		// collectActiveAnchoredNotices matches the exact items woven for the same minRevision.
		assert.deepEqual(
			collectActiveAnchoredNotices(messages, anchored, 1).map((item) => item.content),
			["n1", "n2"],
		);
	});

	test("isRealAssistantReply rejects errors, aborts, and blank probe aborts while accepting real content or usage", () => {
		assert.equal(isRealAssistantReply({ role: "user", content: "hi" }), false);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "error", content: [{ type: "text", text: "x" }] }), false);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "aborted", content: [{ type: "text", text: "x" }] }), false);
		// SilentProbe.blankProbeAbort rewrites probe abort as stopReason:"stop", content:[] with zero usage.
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [], usage: { input: 0, cacheRead: 0, cacheWrite: 0 } }), false);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [{ type: "text", text: "" }], usage: { input: 0, cacheRead: 0, cacheWrite: 0 } }), false);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [] }), false);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: "plain reply" }), true);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [{ type: "text", text: "ok" }] }), true);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [], usage: { input: 100 } }), true);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "stop", content: [], usage: { totalTokens: 120, output: 20 } }), true);
		assert.equal(isRealAssistantReply({ role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "c1", name: "read", arguments: {} }] }), true);
	});
});
