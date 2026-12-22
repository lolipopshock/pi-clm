import assert from "node:assert/strict";
import { describe, test } from "node:test";

import * as piAi from "@earendil-works/pi-ai";
import {
	supportsCacheWarming,
	supportsContextWithSystem,
	weaveNoStoreWithSystem,
	weaveWithSystemMessages,
	type SystemMessageMerger,
} from "../system-context.ts";
import type { LiveContextMessage } from "../types.ts";

// Pi >= 0.87.0 exports `getCurrentSystemMessage`; fall back to an equivalent local merger when
// running the test matrix against Pi 0.85.0 so typecheck and unit tests both stay green.
const fallbackMergeSystem: SystemMessageMerger = (messages) => {
	const systemMessages = messages.filter((message) => message.role === "system");
	if (systemMessages.length === 0) return undefined;
	const sections: Record<string, string> = {};
	const tools = new Map<string, Record<string, unknown>>();
	let content = "";
	for (const message of systemMessages) {
		if (typeof message.content === "string" && message.content.length > 0) content = message.content;
		const msgSections = message.sections as Record<string, string | null | undefined> | undefined;
		if (msgSections) {
			for (const [key, value] of Object.entries(msgSections)) {
				if (value === null || value === undefined) delete sections[key];
				else sections[key] = value;
			}
		}
		for (const name of (message.toolsRemoved as string[] | undefined) ?? []) tools.delete(name);
		for (const tool of (message.toolsAdded as Array<Record<string, unknown>> | undefined) ?? []) {
			if (typeof tool.name === "string") tools.set(tool.name, tool);
		}
	}
	return {
		role: "system",
		content,
		...(Object.keys(sections).length > 0 ? { sections } : {}),
		...(tools.size > 0 ? { toolsAdded: [...tools.values()] } : {}),
		timestamp: systemMessages[0]!.timestamp,
	};
};

const piMerge = (piAi as { getCurrentSystemMessage?: SystemMessageMerger }).getCurrentSystemMessage;
const mergeSystem: SystemMessageMerger = piMerge ?? fallbackMergeSystem;

describe("supportsContextWithSystem and supportsCacheWarming", () => {
	test("gates cleanly on Pi >= 0.87.0 (context_with_system) and Pi >= 0.86.0 (cache_warming_decision)", () => {
		assert.equal(supportsContextWithSystem("0.85.0", mergeSystem), false);
		assert.equal(supportsContextWithSystem("0.86.9", mergeSystem), false);
		assert.equal(supportsContextWithSystem("0.87.0", mergeSystem), true);
		assert.equal(supportsContextWithSystem("1.8.0", mergeSystem), true);
		assert.equal(supportsContextWithSystem("1.10.0-beta.1", mergeSystem), true);
		assert.equal(supportsContextWithSystem("1.10.0", undefined), false);
		assert.equal(supportsContextWithSystem(undefined, mergeSystem), false);
		assert.equal(supportsContextWithSystem("not-a-version", mergeSystem), false);

		assert.equal(supportsCacheWarming("0.85.0"), false);
		assert.equal(supportsCacheWarming("0.86.0"), true);
		assert.equal(supportsCacheWarming("0.87.0"), true);
		assert.equal(supportsCacheWarming("1.10.0"), true);
		assert.equal(supportsCacheWarming(undefined), false);
	});
});

describe("weaveWithSystemMessages", () => {
	const sys0: LiveContextMessage = {
		role: "system",
		content: "",
		sections: { preamble: "base", live_context_management: "mirror v1" },
		toolsAdded: [{ name: "read", description: "read", parameters: {} }],
		timestamp: 0,
	};
	const sysTools: LiveContextMessage = {
		role: "system",
		content: "",
		toolsAdded: [{ name: "web_search", description: "search", parameters: {} }],
		timestamp: 10,
	};
	const sysDelta: LiveContextMessage = {
		role: "system",
		content: "",
		sections: { live_context_management: "mirror v2" },
		timestamp: 20,
	};

	test("returns undefined when no projection, cap, exclusion, continuity, or notice changes anything", () => {
		const u1: LiveContextMessage = { role: "user", content: "hi", timestamp: 1 };
		const a1: LiveContextMessage = { role: "assistant", content: "hello", timestamp: 2 };
		const full = [sys0, u1, sysTools, a1, sysDelta];
		const result = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: false,
			prefixRawCount: 0,
			projectedPrefixVisible: [],
			tailVisible: [u1, a1],
			editingMode: "clm",
			notices: [],
			mergeSystemMessages: mergeSystem,
		});
		assert.equal(result, undefined);
	});

	test("preserves mid-conversation system deltas in place when appending a budget notice", () => {
		const u1: LiveContextMessage = { role: "user", content: "hi", timestamp: 1 };
		const a1: LiveContextMessage = { role: "assistant", content: "hello", timestamp: 2 };
		const notice: LiveContextMessage = { role: "custom", customType: "live-context-notice", content: "[CLM BUDGET]", display: false, timestamp: 30 };
		const full = [sys0, u1, sysTools, a1, sysDelta];
		const result = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: false,
			prefixRawCount: 0,
			projectedPrefixVisible: [],
			tailVisible: [u1, a1],
			editingMode: "clm",
			notices: [notice],
			mergeSystemMessages: mergeSystem,
		});
		assert.deepEqual(result, [sys0, u1, sysTools, a1, sysDelta, notice]);
		assert.equal(result![0], sys0);
		assert.equal(result![2], sysTools);
		assert.equal(result![4], sysDelta);
	});

	test("drops excluded bash executions without shifting mid-convo system deltas", () => {
		const u1: LiveContextMessage = { role: "user", content: "hi", timestamp: 1 };
		const excludedBash: LiveContextMessage = { role: "bashExecution", command: "ls", output: "a", excludeFromContext: true, timestamp: 2 };
		const u2: LiveContextMessage = { role: "user", content: "next", timestamp: 3 };
		const full = [sys0, u1, excludedBash, sysTools, u2];
		const result = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: false,
			prefixRawCount: 0,
			projectedPrefixVisible: [],
			tailVisible: [u1, u2],
			editingMode: "clm",
			notices: [],
			mergeSystemMessages: mergeSystem,
		});
		assert.deepEqual(result, [sys0, u1, sysTools, u2]);
		assert.equal(result![2], sysTools);
	});

	test("merges prefix system deltas into headSystem while keeping post-cut system deltas in suffix", () => {
		const u1: LiveContextMessage = { role: "user", content: "task", timestamp: 1 };
		const a1: LiveContextMessage = { role: "assistant", content: "old", timestamp: 2 };
		const u2: LiveContextMessage = { role: "user", content: "after edit", timestamp: 25 };
		const tr: LiveContextMessage = { role: "toolResult", toolCallId: "c1", content: [{ type: "text", text: "raw" }], timestamp: 26 };
		const trCapped: LiveContextMessage = { ...tr, content: [{ type: "text", text: "capped" }] };
		const proj: LiveContextMessage = { role: "custom", customType: "live-context-projection", content: "summary", timestamp: 5 };
		// sysTools is inside the replaced prefix; sysDelta arrives immediately after the last prefix message (before u2).
		const full = [sys0, u1, sysTools, a1, sysDelta, u2, tr];
		const result = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: true,
			prefixRawCount: 2,
			projectedPrefixVisible: [u1, proj],
			tailVisible: [u2, trCapped],
			editingMode: "clm",
			notices: [],
			mergeSystemMessages: mergeSystem,
		});
		assert.ok(result);
		// Head merges sys0 + sysTools, NOT sysDelta.
		assert.equal(result[0]!.role, "system");
		assert.deepEqual((result[0]!.sections as Record<string, string>).live_context_management, "mirror v1");
		assert.deepEqual(
			(result[0]!.toolsAdded as Array<{ name: string }>).map((t) => t.name),
			["read", "web_search"],
		);
		// Prefix projection follows head, then sysDelta stays verbatim in suffix, then u2 and capped tr!
		assert.equal(result[1], u1);
		assert.equal(result[2], proj);
		assert.equal(result[3], sysDelta);
		assert.equal(result[4], u2);
		assert.equal(result[5], trCapped);
		// Full replay of woven output equals full replay of original transcript.
		assert.deepEqual(mergeSystem(result), mergeSystem(full));
	});

	test("handles zero-length prefix without merging subsequent system deltas", () => {
		const u1: LiveContextMessage = { role: "user", content: "after", timestamp: 5 };
		const note: LiveContextMessage = { role: "custom", customType: "live-context-projection", content: "seed", timestamp: 1 };
		const full = [sys0, sysDelta, u1];
		const result = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: true,
			prefixRawCount: 0,
			projectedPrefixVisible: [note],
			tailVisible: [u1],
			editingMode: "clm",
			notices: [],
			mergeSystemMessages: mergeSystem,
		});
		assert.deepEqual(result, [sys0, note, sysDelta, u1]);
		assert.equal(result![0], sys0);
		assert.equal(result![2], sysDelta);
	});

	test("keeps leading system message at index 0 when CLM continuity is inserted", () => {
		const u1: LiveContextMessage = { role: "user", content: "hi", timestamp: 1 };
		const cont: LiveContextMessage = { role: "custom", customType: "live-context-continuity", content: "pin", display: false, timestamp: 1 };
		const full = [sys0, u1, sysDelta];
		const withStore = weaveWithSystemMessages({
			fullMessages: full,
			hasProjection: false,
			prefixRawCount: 0,
			projectedPrefixVisible: [],
			tailVisible: [u1],
			managedContinuity: cont,
			editingMode: "clm",
			notices: [],
			mergeSystemMessages: mergeSystem,
		});
		assert.deepEqual(withStore, [sys0, cont, u1, sysDelta]);

		const withoutStore = weaveNoStoreWithSystem(full, cont, "clm", []);
		assert.deepEqual(withoutStore, [sys0, cont, u1, sysDelta]);
	});
});
