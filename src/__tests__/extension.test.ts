import assert from "node:assert/strict";
import { after, describe, test } from "node:test";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import * as piAi from "@earendil-works/pi-ai";
import type { Model } from "@earendil-works/pi-ai";
import { convertResponsesMessages } from "@earendil-works/pi-ai/api/openai-responses-shared";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import * as piCodingAgent from "@earendil-works/pi-coding-agent";
import { convertToLlm, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

import { LIVE_CONTEXT_ANNOTATION, sourceContentHash } from "../continuity.ts";
import liveContextExtension from "../index.ts";
import clmExtension from "../../index.ts";
import { MirrorStore } from "../mirror-store.ts";
import { LIVE_CONTEXT_NOTICES } from "../notice-anchors.ts";
import {
	createProjectionCheckpoint,
	PROJECTION_PREFIX_MISMATCH_REASON,
	PROJECTION_SHORTER_REASON,
	recoverProjectionAtEditBoundary,
} from "../projection.ts";
import { LIVE_CONTEXT_STATE } from "../state.ts";
import { supportsCacheWarming, supportsContextWithSystem } from "../system-context.ts";
import type { LiveContextMessage } from "../types.ts";

const PI_VERSION = (piCodingAgent as { VERSION?: unknown }).VERSION;
const HAS_CONTEXT_WITH_SYSTEM = supportsContextWithSystem(
	PI_VERSION,
	(piAi as { getCurrentSystemMessage?: unknown }).getCurrentSystemMessage,
);
const HAS_CACHE_WARMING = supportsCacheWarming(PI_VERSION);

// The entry point reads `<agent dir>/pi-clm/settings.json`; keep the developer's own file out of these tests.
const TEST_AGENT_DIR = await mkdtemp(join(tmpdir(), "pi-clm-test-agent-"));
process.env.PI_CODING_AGENT_DIR = TEST_AGENT_DIR;
after(() => rm(TEST_AGENT_DIR, { recursive: true, force: true }));

type Handler = (event: any, ctx: any) => any;

type Harness = {
	pi: ExtensionAPI;
	handlers: Map<string, Handler[]>;
	commands: Map<string, any>;
	tools: Map<string, any>;
	branch: any[];
	notifications: string[];
	statuses: Map<string, string | undefined>;
	/** `pi.sendUserMessage` calls. */
	sentUserMessages: Array<{ content: unknown; options?: unknown }>;
	ctx: any;
	setUsage(percent: number | undefined): void;
};

/** `/clm config` printed as text (as outside the TUI). */
async function clmSettingsText(harness: Harness): Promise<string> {
	const mode = harness.ctx.mode;
	harness.ctx.mode = "rpc";
	try {
		await harness.commands.get("clm").handler("config", harness.ctx);
	} finally {
		harness.ctx.mode = mode;
	}
	return harness.notifications.at(-1)!;
}

function createHarness(initialBranch: any[] = []): Harness {
	const handlers = new Map<string, Handler[]>();
	const commands = new Map<string, any>();
	const tools = new Map<string, any>();
	const branch = initialBranch;
	let usagePercent: number | undefined;
	const notifications: string[] = [];
	const statuses = new Map<string, string | undefined>();
	const sentUserMessages: Array<{ content: unknown; options?: unknown }> = [];

	const pi = {
		on(name: string, handler: Handler) {
			handlers.set(name, [...(handlers.get(name) ?? []), handler]);
		},
		registerCommand(name: string, command: any) {
			commands.set(name, command);
		},
		registerTool(tool: any) {
			tools.set(tool.name, tool);
		},
		appendEntry(customType: string, data: unknown) {
			branch.push({
				type: "custom",
				id: `custom-${branch.length + 1}`,
				parentId: branch.at(-1)?.id ?? null,
				timestamp: new Date().toISOString(),
				customType,
				data,
			});
		},
		sendUserMessage(content: unknown, options?: unknown) {
			sentUserMessages.push({ content, options });
		},
	} as unknown as ExtensionAPI;

	const ctx = {
		mode: "tui",
		hasUI: true,
		cwd: process.cwd(),
		ui: {
			setStatus(key: string, value: string | undefined) {
				statuses.set(key, value);
			},
			notify(message: string) {
				notifications.push(message);
			},
		},
		sessionManager: {
			getSessionId: () => "extension-test-session",
			getSessionFile: () => "/tmp/extension-test-session.jsonl",
			getBranch: () => [...branch],
			getEntries: () => [...branch],
			getEntry: (id: string) => branch.find((entry) => entry.id === id),
			buildContextEntries: () => [],
			getTree: () => [],
			getLeafId: () => null,
		},
		waitForIdle: async () => {},
		isIdle: () => true,
		getContextUsage: () =>
			usagePercent === undefined
				? undefined
				: { tokens: Math.round(usagePercent * 1_000), contextWindow: 100_000, percent: usagePercent },
	};

	return {
		pi,
		handlers,
		commands,
		tools,
		branch,
		notifications,
		statuses,
		sentUserMessages,
		ctx,
		setUsage(percent: number | undefined) {
			usagePercent = percent;
		},
	};
}

async function emit(harness: Harness, name: string, event: any): Promise<any[]> {
	const dispatchToContextWithSystem =
		name === "context" && harness.handlers.has("context_with_system");
	if (dispatchToContextWithSystem) {
		for (const observer of harness.handlers.get("context") ?? []) {
			await observer(event, harness.ctx);
		}
	}
	const actualName = dispatchToContextWithSystem ? "context_with_system" : name;
	const results: any[] = [];
	for (const handler of harness.handlers.get(actualName) ?? []) {
		const result = await handler(event, harness.ctx);
		// Legacy tests emit `context` and read `result[0].messages` directly; when the extension
		// returns `undefined` (unchanged) mimic Pi's ExtensionRunner keeping `event.messages`.
		results.push(
			dispatchToContextWithSystem && result === undefined && event && "messages" in event
				? { messages: event.messages }
				: result,
		);
	}
	return results;
}

function rawConversation(): LiveContextMessage[] {
	return [
		{ role: "user", content: "Solve the task", timestamp: 1 },
		{
			role: "assistant",
			content: [{ type: "text", text: `Old investigation\n${"large output\n".repeat(100)}` }],
			api: "test",
			provider: "test",
			model: "test",
			usage: { cost: { total: 0 } },
			stopReason: "stop",
			timestamp: 2,
		},
	];
}

const continuityModel: Model<"openai-codex-responses"> = {
	provider: "openai-codex",
	api: "openai-codex-responses",
	id: "continuity-fixture",
	name: "Offline continuity fixture",
	baseUrl: "https://example.invalid",
	input: ["text"],
	reasoning: false,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 100_000,
	maxTokens: 4096,
};

/** Real Responses input serialization: request-local custom timestamps are not wire fields. */
function responsesInput(messages: LiveContextMessage[]): string[] {
	return convertResponsesMessages(
		continuityModel,
		{ messages: convertToLlm(messages as AgentMessage[]) } as Parameters<typeof convertResponsesMessages>[1],
		new Set(["openai-codex"]),
		// Pi 0.85 needs the option to leave out the system prompt; Pi 1.x has no such option and
		// sends none when the context has none (as here).
		{ includeSystemPrompt: false } as Parameters<typeof convertResponsesMessages>[3],
	).map((item) => JSON.stringify(item));
}

function compactSecondTurn(document: string): string {
	return document.replace(
		/(\[\[CTX_TURN document=[a-f0-9]{64} index=2 role=assistant[^\n]*\]\]\n)[\s\S]*$/,
		"$1Investigation complete: parser.ts is the only relevant file.",
	);
}

/** Pi's default compaction settings, so the tests do not depend on the developer's own Pi settings. */
const PI_COMPACTION = { enabled: true, reserveTokens: 16_384 };

describe("live-context extension lifecycle", () => {
	test("applies a mirror edit as a non-destructive projection on the next context call", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });

		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base prompt",
			prompt: "task",
			systemPromptOptions: {},
		});
		const systemPrompt = before[0].systemPrompt as string;
		const pathMatch = systemPrompt.match(/mirrored at `([^`]+)`/);
		assert.ok(pathMatch);
		const mirrorPath = pathMatch[1];

		const raw = rawConversation();
		const firstContext = await emit(harness, "context", { type: "context", messages: raw });
		assert.deepEqual(firstContext[0].messages, raw);
		const mirror = await readFile(mirrorPath, "utf8");
		await writeFile(mirrorPath, compactSecondTurn(mirror), "utf8");

		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		const persisted = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(persisted.data.lastOutcome.kind, "applied");
		assert.equal(persisted.data.revision, 1);
		assert.equal(persisted.data.checkpoint.estimateUnit, "tokens");
		assert.equal(persisted.data.checkpoint.editTrace.sources[1].kind, "edited");

		const suffix = {
			role: "assistant",
			content: [{ type: "text", text: "New work after compaction" }],
			api: "test",
			provider: "test",
			model: "test",
			usage: { cost: { total: 0 } },
			stopReason: "stop",
			timestamp: 3,
		};
		const secondContext = await emit(harness, "context", {
			type: "context",
			messages: [...raw, suffix],
		});
		const visible = secondContext[0].messages as LiveContextMessage[];
		assert.equal(visible[0], raw[0]);
		assert.match(JSON.stringify(visible[1].content), /parser\.ts is the only relevant file/);
		assert.doesNotMatch(JSON.stringify(visible), /large output/);
		assert.equal(visible[2], suffix);
		assert.equal(visible.at(-1)?.customType, "live-context-notice");

		// The raw event input remains untouched and auditable.
		assert.match(JSON.stringify(raw), /large output/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
		await assert.rejects(readFile(mirrorPath, "utf8"));

		// A fresh extension instance reconstructs the checkpoint from the same branch.
		const resumed = createHarness(harness.branch);
		liveContextExtension(resumed.pi);
		await emit(resumed, "session_start", { type: "session_start", reason: "resume" });
		const resumedContext = await emit(resumed, "context", { type: "context", messages: [...raw, suffix] });
		assert.doesNotMatch(JSON.stringify(resumedContext[0].messages), /large output/);
		assert.match(JSON.stringify(resumedContext[0].messages), /New work after compaction/);
		await emit(resumed, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("uses estimated tokens for both acceptance and reporting", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "Task", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: "abcd" }], timestamp: 2 },
			{ role: "user", content: "Continue", timestamp: 3 },
		];
		await emit(harness, "context", { type: "context", messages: raw });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		const mirror = await readFile(mirrorPath, "utf8");
		const edited = mirror.replace(/(\[\[CTX_TURN[^\n]*index=2[^\n]*\]\]\n)abcd/, "$1a");
		assert.notEqual(edited, mirror);
		await writeFile(mirrorPath, edited, "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const latest = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(latest.data.lastOutcome.kind, "rejected");
		assert.equal(latest.data.lastOutcome.estimateUnit, "tokens");
		assert.equal(latest.data.lastOutcome.beforeEstimate, latest.data.lastOutcome.afterEstimate);
		assert.match(latest.data.lastOutcome.message, /did not reduce.*estimated tokens/);
		assert.equal("checkpoint" in latest.data, false);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("a stale source prefix fails closed and persists a reset", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw = rawConversation();
		await emit(harness, "context", { type: "context", messages: raw });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const changedRaw = rawConversation();
		changedRaw[1] = { ...changedRaw[1], content: "externally changed raw history" };
		const result = await emit(harness, "context", { type: "context", messages: changedRaw });
		const visible = result[0].messages as LiveContextMessage[];
		assert.equal(visible[0], changedRaw[0]);
		assert.equal(visible[1], changedRaw[1]);
		assert.equal(visible.at(-1)?.customType, "live-context-notice");
		const latest = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(latest.data.checkpoint, undefined);
		assert.equal(latest.data.lastOutcome.kind, "reset");
		assert.ok(latest.data.lastOutcome.message.startsWith(`${PROJECTION_PREFIX_MISMATCH_REASON} `), "the reset says what differs");
		assert.match(latest.data.lastOutcome.message, /counts agree, so a message before that point changed/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("resume recovers checkpoints invalidated only by persisted auto-retry errors", async () => {
		const anchorSource: LiveContextMessage[] = [
			{ role: "user", content: "task", timestamp: 1 },
			{ role: "assistant", content: "initial answer", stopReason: "stop", timestamp: 2 },
		];
		const anchor = createProjectionCheckpoint({
			revision: 5,
			sourceMessages: anchorSource,
			projectedMessages: anchorSource,
			beforeEstimate: 20,
			afterEstimate: 20,
		});
		const successfulRetry: LiveContextMessage = {
			role: "assistant",
			content: "retry succeeded",
			stopReason: "stop",
			timestamp: 4,
		};
		const targetProjection: LiveContextMessage[] = [
			anchorSource[0],
			{ role: "custom", customType: "live-context-projection", content: "completed summary", timestamp: 4 },
		];
		const target = createProjectionCheckpoint({
			revision: 6,
			sourceMessages: [...anchorSource, successfulRetry],
			projectedMessages: targetProjection,
			beforeEstimate: 30,
			afterEstimate: 10,
		});
		const initialBranch = [
			{
				type: "custom",
				id: "anchor-state",
				parentId: null,
				customType: LIVE_CONTEXT_STATE,
				data: { version: 1, enabled: true, revision: 5, checkpoint: anchor },
			},
			{
				type: "custom",
				id: "target-state",
				parentId: "anchor-state",
				customType: LIVE_CONTEXT_STATE,
				data: { version: 1, enabled: true, revision: 6, checkpoint: target },
			},
			{
				type: "custom",
				id: "failed-resume-reset",
				parentId: "target-state",
				customType: LIVE_CONTEXT_STATE,
				data: {
					version: 1,
					enabled: true,
					revision: 7,
					lastOutcome: {
						kind: "reset",
						message: PROJECTION_PREFIX_MISMATCH_REASON,
						at: "2026-08-30T00:00:00.000Z",
					},
				},
			},
		];
		const harness = createHarness(initialBranch);
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "resume" });
		const retryError: LiveContextMessage = {
			role: "assistant",
			content: [],
			stopReason: "error",
			errorMessage: "fetch failed",
			timestamp: 3,
		};
		const suffix: LiveContextMessage = { role: "user", content: "continue", timestamp: 5 };
		const resumedRaw = [...anchorSource, retryError, successfulRetry, suffix];
		const result = await emit(harness, "context", { type: "context", messages: resumedRaw });
		const visible = result[0].messages as LiveContextMessage[];

		assert.match(JSON.stringify(visible), /completed summary/);
		assert.match(JSON.stringify(visible), /continue/);
		assert.doesNotMatch(JSON.stringify(visible), /fetch failed/);
		const recovered = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
		assert.equal(recovered.revision, 8);
		assert.ok(recovered.checkpoint);
		assert.equal(recovered.lastOutcome.kind, "applied");
		assert.match(recovered.lastOutcome.message, /Recovered projection revision 6 after resume/);
		assert.match(JSON.stringify(visible), /Recovered projection revision 6 after resume/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("resume recovers a checkpoint whose prefix lost retried failures, also after a mismatch reset", async () => {
		const at = (seconds: number) => 1_790_000_000_000 + seconds * 1_000;
		const failure = (seconds: number): LiveContextMessage => ({ role: "assistant", content: [], stopReason: "error", errorMessage: "429 rate limited", timestamp: at(seconds) });
		// As in a long session: three retried 429s Pi dropped live, the final one it kept, then the edit turn.
		const rebuilt: LiveContextMessage[] = [
			{ role: "user", content: "task", timestamp: at(1) },
			{ role: "assistant", content: "first answer", stopReason: "stop", timestamp: at(2) },
			{ role: "user", content: "next step", timestamp: at(10) },
			failure(11), failure(13), failure(17), failure(25),
			{ role: "user", content: "please compact", timestamp: at(100) },
			{ role: "assistant", content: "editing the mirror", stopReason: "toolUse", timestamp: at(101) },
			{ role: "toolResult", content: "mirror written", toolCallId: "call-1", timestamp: at(102) },
			{ role: "user", content: "continue after resume", timestamp: at(500) },
		];
		const live = [rebuilt[0]!, rebuilt[1]!, rebuilt[2]!, rebuilt[6]!, rebuilt[7]!];
		const checkpoint = createProjectionCheckpoint({
			revision: 4,
			sourceMessages: live,
			projectedMessages: [rebuilt[0]!, { role: "custom", customType: "notes", content: "summary of the work so far", timestamp: at(2) }],
			beforeEstimate: 400,
			afterEstimate: 40,
			estimateUnit: "tokens",
			createdAt: new Date(at(103)).toISOString(),
			editTrace: { version: 1, sourceRevision: 3, sourceMessageCount: 5, outputMessageCount: 2, sources: [], additions: [] },
		});
		const checkpointEntry = { type: "custom", id: "edit-state", parentId: null, customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 4, checkpoint } };
		const mismatchReset = {
			type: "custom",
			id: "mismatch-reset",
			parentId: "edit-state",
			customType: LIVE_CONTEXT_STATE,
			data: {
				version: 1,
				enabled: true,
				revision: 5,
				lastOutcome: { kind: "reset", message: `${PROJECTION_PREFIX_MISMATCH_REASON} The edit's request starts after message 8 of the rebuilt history.`, at: "2026-11-08T17:30:32.000Z" },
			},
		};
		for (const [label, branch, revivedRevision] of [["active checkpoint", [checkpointEntry], 5], ["after a mismatch reset", [checkpointEntry, mismatchReset], 6]] as const) {
			const harness = createHarness([...branch]);
			liveContextExtension(harness.pi, { editingMode: "clm" });
			await emit(harness, "session_start", { type: "session_start", reason: "resume" });
			try {
				const result = await emit(harness, "context", { type: "context", messages: rebuilt });
				const visible = JSON.stringify(result[0].messages);
				assert.match(visible, /summary of the work so far/, label);
				assert.match(visible, /continue after resume/, label);
				assert.doesNotMatch(visible, /next step|429 rate limited/, `${label}: the replaced prefix stays out`);
				const recovered = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
				assert.equal(recovered.revision, revivedRevision, label);
				assert.equal(recovered.lastOutcome.kind, "applied", label);
				assert.match(recovered.lastOutcome.message, /Recovered projection revision 4 after resume: its source ends at message 8 of the rebuilt history, which keeps 3 failed response\(s\)/, label);
				// The rebased checkpoint matches the rebuilt history exactly from now on.
				const again = await emit(harness, "context", { type: "context", messages: rebuilt });
				assert.match(JSON.stringify(again[0].messages), /summary of the work so far/, label);
				assert.equal(harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data.revision, revivedRevision, `${label}: no further state`);
			} finally { await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" }); }
		}
	});

	test("resume places a checkpoint at its edit's reply when the session file lost earlier entries, also after a reset", async () => {
		const at = (seconds: number) => 1_790_000_000_000 + seconds * 1_000;
		const full: LiveContextMessage[] = [
			{ role: "user", content: "task", timestamp: at(1) },
			{ role: "assistant", content: "first answer", stopReason: "stop", timestamp: at(2) },
			{ role: "user", content: "next step", timestamp: at(10) },
			{ role: "assistant", content: "editing the mirror", stopReason: "toolUse", timestamp: at(20) },
			{ role: "toolResult", content: "mirror written", toolCallId: "call-1", timestamp: at(21) },
			{ role: "user", content: "continue after resume", timestamp: at(500) },
		];
		// The disk filled up: Pi kept an entry it could not write and later entries name it as
		// their parent, so the rebuilt branch starts at "next step".
		const rebuilt = full.slice(2);
		const checkpoint = createProjectionCheckpoint({
			revision: 7,
			sourceMessages: full.slice(0, 3),
			projectedMessages: [{ role: "custom", customType: "notes", content: "summary of the work so far", timestamp: at(2) }],
			beforeEstimate: 400,
			afterEstimate: 40,
			estimateUnit: "tokens",
			createdAt: new Date(at(22)).toISOString(),
			editTrace: { version: 1, sourceRevision: 6, sourceMessageCount: 3, outputMessageCount: 1, sources: [], additions: [] },
		});
		const edit = (parentId: string | null) => ({ type: "custom", id: "edit-state", parentId, customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 7, checkpoint } });
		const shorterReset = {
			type: "custom",
			id: "shorter-reset",
			parentId: "edit-state",
			customType: LIVE_CONTEXT_STATE,
			data: { version: 1, enabled: true, revision: 8, lastOutcome: { kind: "reset", message: PROJECTION_SHORTER_REASON, at: "2026-11-08T17:30:32.000Z" } },
		};
		const latestState = (harness: Harness) => harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
		for (const [label, branch, revivedRevision] of [
			["active checkpoint", [edit("never-written")], 8],
			["after a shorter-history reset", [edit("never-written"), shorterReset], 9],
		] as const) {
			const harness = createHarness([...branch]);
			liveContextExtension(harness.pi, { editingMode: "clm" });
			await emit(harness, "session_start", { type: "session_start", reason: "resume" });
			try {
				const result = await emit(harness, "context", { type: "context", messages: rebuilt });
				const visible = JSON.stringify(result[0].messages);
				assert.match(visible, /summary of the work so far/, label);
				assert.match(visible, /editing the mirror.*continue after resume/, label);
				assert.doesNotMatch(visible, /next step/, `${label}: the replaced prefix stays out`);
				const recovered = latestState(harness);
				assert.equal(recovered.revision, revivedRevision, label);
				assert.equal(recovered.lastOutcome.kind, "applied", label);
				assert.match(recovered.lastOutcome.message, /Recovered projection revision 7 after resume, unverified: the session file lost entries before this branch/, label);
			} finally { await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" }); }
		}

		// The same history with nothing lost changed some other way: it still resets, once.
		const harness = createHarness([edit(null)]);
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { type: "session_start", reason: "resume" });
		try {
			await emit(harness, "context", { type: "context", messages: rebuilt });
			const reset = latestState(harness);
			assert.equal(reset.lastOutcome.kind, "reset");
			assert.match(reset.lastOutcome.message, /^Raw context prefix no longer matches the projection checkpoint\. The edit's request starts after message \d+ of the rebuilt history/);
			assert.doesNotMatch(reset.lastOutcome.message, /unverified/);
			await emit(harness, "context", { type: "context", messages: rebuilt });
			assert.equal(latestState(harness).revision, reset.revision, "the next request adds no state");
		} finally { await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" }); }
	});

	test("a user-initiated reset is never revived by retry recovery", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw = rawConversation();
		await emit(harness, "context", { type: "context", messages: raw });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const command = harness.commands.get("live-context");
		await command.handler("reset", harness.ctx);
		const resetEntry = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(resetEntry.data.lastOutcome.message, "Projection reset by user.");
		const stateEntryCount = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).length;

		const retryError: LiveContextMessage = {
			role: "assistant",
			content: [],
			stopReason: "error",
			errorMessage: "fetch failed",
			timestamp: 1.5,
		};
		const resumedRaw = [raw[0], retryError, raw[1]];
		const result = await emit(harness, "context", { type: "context", messages: resumedRaw });
		const visible = result[0].messages as LiveContextMessage[];

		assert.match(JSON.stringify(visible), /large output/);
		assert.doesNotMatch(JSON.stringify(visible), /parser\.ts is the only relevant file/);
		assert.equal(
			harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).length,
			stateEntryCount,
		);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("commands toggle and reset state without deleting history", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const command = harness.commands.get("live-context");
		assert.ok(command);

		await command.handler("off", harness.ctx);
		assert.match(harness.statuses.get("live-context") ?? "", /off/);
		assert.equal(harness.branch.at(-1).data.event.kind, "disabled");
		await command.handler("on", harness.ctx);
		assert.equal(harness.branch.at(-1).data.event.kind, "enabled");
		await command.handler("reset", harness.ctx);
		const latest = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(latest.data.enabled, true);
		assert.equal(latest.data.checkpoint, undefined);
		assert.equal(latest.data.lastOutcome.kind, "reset");
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("a rejected edit records the outcome without re-persisting the checkpoint", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw = rawConversation();
		await emit(harness, "context", { type: "context", messages: raw });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const suffix: LiveContextMessage = {
			role: "assistant",
			content: [{ type: "text", text: "New work after compaction" }],
			stopReason: "stop",
			timestamp: 3,
		};
		await emit(harness, "context", { type: "context", messages: [...raw, suffix] });
		const grown = `${await readFile(mirrorPath, "utf8")}\nAppended detail that grows the projection.`;
		await writeFile(mirrorPath, grown, "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const latest = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(latest.data.lastOutcome.kind, "rejected");
		assert.equal("checkpoint" in latest.data, false);

		const resumed = createHarness(harness.branch);
		liveContextExtension(resumed.pi);
		await emit(resumed, "session_start", { type: "session_start", reason: "resume" });
		const resumedContext = await emit(resumed, "context", { type: "context", messages: [...raw, suffix] });
		assert.doesNotMatch(JSON.stringify(resumedContext[0].messages), /large output/);
		await emit(resumed, "session_shutdown", { type: "session_shutdown", reason: "quit" });
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("context-excluded bash executions stay out of the mirror and the projection", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "Solve the task", timestamp: 1 },
			{
				role: "bashExecution",
				command: "cat local-notes.txt",
				output: "excluded private output",
				excludeFromContext: true,
				timestamp: 2,
			},
			{ role: "bashExecution", command: "ls", output: "visible output", timestamp: 3 },
		];
		const result = await emit(harness, "context", { type: "context", messages: raw });
		const mirror = await readFile(mirrorPath, "utf8");
		assert.doesNotMatch(mirror, /excluded private output/);
		assert.match(mirror, /visible output/);
		assert.doesNotMatch(JSON.stringify(result[0].messages), /excluded private output/);
		assert.match(JSON.stringify(result[0].messages), /visible output/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("consecutive invalidations raise one composition warning", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];

		function variantConversation(tag: string): LiveContextMessage[] {
			const raw = rawConversation();
			raw[1] = {
				...raw[1],
				content: [{ type: "text", text: `Old investigation ${tag}\n${"large output\n".repeat(100)}` }],
			};
			return raw;
		}
		async function acceptEdit(messages: LiveContextMessage[]): Promise<void> {
			await emit(harness, "context", { type: "context", messages });
			await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
			await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		}
		const warnings = () => harness.notifications.filter((n) => /consecutive projections were invalidated/.test(n));

		await acceptEdit(variantConversation("a"));
		await acceptEdit(variantConversation("b"));
		assert.equal(warnings().length, 0);
		await acceptEdit(variantConversation("c"));
		assert.equal(warnings().length, 1);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("status reports observed usage for the active revision", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const before = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await emit(harness, "context", { type: "context", messages: rawConversation() });
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		assert.doesNotMatch(harness.statuses.get("live-context") ?? "", /obs/);

		harness.setUsage(31);
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		assert.match(harness.statuses.get("live-context") ?? "", /obs 31\.0k tok/);

		const command = harness.commands.get("live-context");
		await command.handler("status", harness.ctx);
		assert.match(harness.notifications.at(-1) ?? "", /observed: 31\.0k tokens for revision 1 · Pi window estimate 31\.0%/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("live-context-view falls back to a display report outside the interactive TUI", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		await emit(harness, "context", { type: "context", messages: rawConversation() });
		const command = harness.commands.get("live-context-view");
		assert.ok(command);
		// A display command must prefer the exact context-hook snapshot rather than a
		// newer raw-session message space and must not replace runtime state.
		harness.branch.push(
			{ type: "message", id: "m1", parentId: null, timestamp: "2026-08-29T00:00:00.000Z", message: { role: "user", content: "one", timestamp: 1 } },
			{ type: "message", id: "m2", parentId: "m1", timestamp: "2026-08-29T00:00:01.000Z", message: { role: "user", content: "two", timestamp: 2 } },
			{ type: "message", id: "m3", parentId: "m2", timestamp: "2026-08-29T00:00:02.000Z", message: { role: "user", content: "session-only suffix", timestamp: 3 } },
		);
		harness.ctx.sessionManager.getLeafId = () => "m3";
		harness.ctx.mode = "print";
		let waitedForIdle = false;
		harness.ctx.waitForIdle = async () => {
			waitedForIdle = true;
		};
		await command.handler("overview", harness.ctx);
		assert.equal(waitedForIdle, false, "the read-only viewer should snapshot immediately");
		assert.match(harness.notifications.at(-1) ?? "", /Live context/);
		assert.match(harness.notifications.at(-1) ?? "", /messages: 2 raw -> 2 effective/);
		await command.handler("unknown", harness.ctx);
		assert.match(harness.notifications.at(-1) ?? "", /Usage: \/live-context-view/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("tree navigation restores only the checkpoint inherited by the selected branch", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw = rawConversation();
		await emit(harness, "context", { type: "context", messages: raw });
		const prompt = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(prompt[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		const checkpointEntry = harness.branch.at(-1);

		// A branch whose selected head predates the checkpoint uses raw Pi context.
		harness.branch.splice(0);
		await emit(harness, "session_tree", { type: "session_tree", oldLeafId: "old", newLeafId: "early" });
		const early = await emit(harness, "context", { type: "context", messages: raw });
		assert.match(JSON.stringify(early[0].messages), /large output/);

		// A branch descending from the checkpoint restores the projected prefix.
		harness.branch.push(checkpointEntry);
		await emit(harness, "session_tree", { type: "session_tree", oldLeafId: "early", newLeafId: "late" });
		const late = await emit(harness, "context", { type: "context", messages: raw });
		assert.doesNotMatch(JSON.stringify(late[0].messages), /large output/);
		assert.match(JSON.stringify(late[0].messages), /parser\.ts is the only relevant file/);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("native Pi compaction resets the projection and becomes the new baseline", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const raw = rawConversation();
		await emit(harness, "context", { type: "context", messages: raw });
		const prompt = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(prompt[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await writeFile(mirrorPath, compactSecondTurn(await readFile(mirrorPath, "utf8")), "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });
		assert.ok(harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data.checkpoint);

		await emit(harness, "session_compact", { type: "session_compact", reason: "threshold" });
		const latest = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
		assert.equal(latest.data.checkpoint, undefined);
		assert.equal(latest.data.lastOutcome.kind, "reset");

		const compactedRaw: LiveContextMessage[] = [
			{ role: "compactionSummary", summary: "Native Pi summary", tokensBefore: 10_000, timestamp: 4 },
			{ role: "user", content: "Continue", timestamp: 5 },
		];
		const next = await emit(harness, "context", { type: "context", messages: compactedRaw });
		assert.equal(next[0].messages[0], compactedRaw[0]);
		assert.equal(next[0].messages[1], compactedRaw[1]);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("registers its skill, pressure nudges re-arm, and duplicate mirror mutations are blocked", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });

		const resources = await emit(harness, "resources_discover", {
			type: "resources_discover",
			cwd: process.cwd(),
			reason: "startup",
		});
		assert.match(resources[0].skillPaths[0], /src\/skills$/);

		harness.setUsage(80);
		const first = await emit(harness, "context", { type: "context", messages: rawConversation() });
		assert.equal(
			(first[0].messages as LiveContextMessage[]).filter((message) => message.customType === "live-context-notice").length,
			1,
		);
		const second = await emit(harness, "context", { type: "context", messages: rawConversation() });
		assert.equal(
			(second[0].messages as LiveContextMessage[]).filter((message) => message.customType === "live-context-notice").length,
			0,
		);
		harness.setUsage(40);
		await emit(harness, "context", { type: "context", messages: rawConversation() });
		harness.setUsage(80);
		const rearmed = await emit(harness, "context", { type: "context", messages: rawConversation() });
		assert.equal(
			(rearmed[0].messages as LiveContextMessage[]).filter((message) => message.customType === "live-context-notice").length,
			1,
		);

		const prompt = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(prompt[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await emit(harness, "turn_start", { type: "turn_start", turnIndex: 1, timestamp: Date.now() });
		const firstMutation = await emit(harness, "tool_call", {
			type: "tool_call",
			toolName: "write",
			toolCallId: "one",
			input: { path: mirrorPath, content: "one" },
		});
		assert.equal(firstMutation[0], undefined);
		const duplicateMutation = await emit(harness, "tool_call", {
			type: "tool_call",
			toolName: "edit",
			toolCallId: "two",
			input: { path: mirrorPath, oldText: "one", newText: "two" },
		});
		assert.equal(duplicateMutation[0].block, true);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("warns once when aggregate model-visible continuity crosses its size threshold", async () => {
		const source: LiveContextMessage = { role: "user", content: "Source obligation", timestamp: 1 };
		const sourceEntry = {
			type: "message",
			id: "source-obligation",
			parentId: null,
			timestamp: "2026-08-30T00:00:00.000Z",
			message: source,
		};
		const annotationEntries = Array.from({ length: 100 }, (_, index) => ({
			type: "custom",
			id: `annotation-${index}`,
			parentId: index === 0 ? sourceEntry.id : `annotation-${index - 1}`,
			timestamp: new Date(index + 1).toISOString(),
			customType: LIVE_CONTEXT_ANNOTATION,
			data: {
				version: 1,
				id: `lc-${index.toString(16).padStart(12, "0")}`,
				source: {
					sessionId: "extension-test-session",
					entryId: sourceEntry.id,
					revision: 0,
					contentHash: sourceContentHash(source),
					role: "user",
				},
				title: `Obligation ${index}`,
				reason: Array.from({ length: 25 }, (_, word) => `reason-${index}-${word}`).join(" "),
				futureAction: Array.from({ length: 25 }, (_, word) => `action-${index}-${word}`).join(" "),
				retention: "continuity",
				createdAt: new Date(index + 1).toISOString(),
			},
		}));
		const harness = createHarness([sourceEntry, ...annotationEntries]);
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });

		const first = await emit(harness, "context", { type: "context", messages: [source] });
		const firstNotices = (first[0].messages as LiveContextMessage[]).filter(
			(message) => message.customType === "live-context-notice",
		);
		assert.equal(firstNotices.length, 1);
		assert.match(String(firstNotices[0].content), /Active pin\/continuity annotations add about/);

		const second = await emit(harness, "context", { type: "context", messages: [source] });
		assert.equal(
			(second[0].messages as LiveContextMessage[]).filter(
				(message) => message.customType === "live-context-notice",
			).length,
			0,
		);
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});

	test("preserves a continuity obligation across a revision and recalls its exact source", async () => {
		const exactRequest = "Build live-context-agent after the viewer and preserve this request exactly.";
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "Initial objective", timestamp: 1 },
			{ role: "assistant", content: "Initial analysis", timestamp: 2 },
			{ role: "user", content: exactRequest, timestamp: 3 },
			{ role: "assistant", content: `Long investigation\n${"stale detail\n".repeat(150)}`, timestamp: 4 },
			{ role: "user", content: "Continue with the current task", timestamp: 5 },
		];
		const branch = raw.map((message, index) => ({
			type: "message",
			id: `m${index + 1}`,
			parentId: index === 0 ? null : `m${index}`,
			timestamp: new Date(index * 1_000).toISOString(),
			message,
		}));
		const harness = createHarness(branch);
		liveContextExtension(harness.pi);
		await emit(harness, "session_start", { type: "session_start", reason: "startup" });
		const prompt = await emit(harness, "before_agent_start", {
			type: "before_agent_start",
			systemPrompt: "base",
			prompt: "task",
			systemPromptOptions: {},
		});
		const mirrorPath = String(prompt[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
		await emit(harness, "context", { type: "context", messages: raw });
		const mirror = await readFile(mirrorPath, "utf8");
		const sourceId = mirror.match(/\[\[CTX_TURN [^\n]* index=3 [^\n]* id=([^ ]+) /)?.[1];
		assert.ok(sourceId);

		const annotate = harness.tools.get("live_context_annotate");
		const recall = harness.tools.get("live_context_recall");
		assert.ok(annotate);
		assert.ok(recall);
		const created = await annotate.execute("annotate-1", {
			action: "create",
			source: sourceId,
			title: "Retain the live-context-agent follow-up",
			reason: "It is the next task after the viewer.",
			futureAction: "Recall it before implementing agent spawning.",
			retention: "continuity",
		}, undefined, undefined, harness.ctx);
		const annotationId = created.details.annotation.id as string;
		const persisted = harness.branch.find((entry) => entry.customType === LIVE_CONTEXT_ANNOTATION);
		assert.equal(persisted.data.source.entryId, "m3");

		const headerMatches = [...mirror.matchAll(/^\[\[CTX_TURN [^\n]+\]\]$/gm)];
		const sourceHeader = headerMatches.find((match) => match[0].includes(` id=${sourceId} `));
		assert.ok(sourceHeader?.index !== undefined);
		const followingHeader = headerMatches.find((match) => (match.index ?? -1) > sourceHeader.index!);
		assert.ok(followingHeader?.index !== undefined);
		let edited = mirror.slice(0, sourceHeader.index) + mirror.slice(followingHeader.index!);
		edited = edited.replace(
			/(\[\[CTX_TURN [^\n]* index=4 [^\n]*\]\]\n)[\s\S]*?(?=\n\n\[\[CTX_TURN )/,
			"$1Investigation complete; implementation remains deferred.",
		);
		await writeFile(mirrorPath, edited, "utf8");
		await emit(harness, "turn_end", { type: "turn_end", message: {}, toolResults: [] });

		const projected = await emit(harness, "context", { type: "context", messages: raw });
		const projectedMessages = projected[0].messages as LiveContextMessage[];
		assert.doesNotMatch(JSON.stringify(projectedMessages), new RegExp(exactRequest.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
		assert.match(JSON.stringify(projectedMessages), new RegExp(annotationId));
		assert.ok(projectedMessages.some((message) => message.customType === "live-context-continuity"));

		const recalled = await recall.execute(
			"recall-1",
			{ id: annotationId, maxTokens: 512 },
			undefined,
			undefined,
			harness.ctx,
		);
		assert.match(recalled.content[0].text, new RegExp(exactRequest.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
		assert.equal(recalled.details.source.entryId, "m3");
		assert.equal(recalled.details.truncated, false);

		const pinned = await annotate.execute("annotate-2", {
			action: "create",
			source: "m3",
			title: "Exact follow-up request",
			reason: "Verify explicit exact retention.",
			futureAction: "Resolve after this check.",
			retention: "pin",
		}, undefined, undefined, harness.ctx);
		const pinnedContext = await emit(harness, "context", { type: "context", messages: raw });
		assert.match(JSON.stringify(pinnedContext[0].messages), new RegExp(exactRequest.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
		await annotate.execute(
			"annotate-3",
			{ action: "resolve", id: pinned.details.annotation.id, resolution: "Pin behavior verified." },
			undefined,
			undefined,
			harness.ctx,
		);
		const afterResolve = await emit(harness, "context", { type: "context", messages: raw });
		assert.doesNotMatch(JSON.stringify(afterResolve[0].messages), new RegExp(exactRequest.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
		await emit(harness, "session_shutdown", { type: "session_shutdown", reason: "quit" });
	});
});

describe("pi-clm continuity placement", () => {
	for (const editingMode of ["clm", "conservative"] as const) {
		for (const noStore of [false, true]) {
			test(`${editingMode}: continuity ordering ${noStore ? "without" : "with"} a mirror preserves conversation and tool pairs`, async (t) => {
				if (noStore) t.mock.method(MirrorStore, "create", async () => { throw new Error("mirror unavailable"); });
				const source: LiveContextMessage = { role: "user", content: "Keep the parser follow-up", timestamp: 1 };
				const initialBranch: any[] = [{ type: "message", id: "m1", parentId: null, message: source }];
				if (editingMode === "clm") {
					// In CLM mode, continuity is frozen at a replacement boundary (checkpoint or compaction)
					// rather than prepended mid-conversation before any compaction occurs.
					initialBranch.push({
						type: "custom",
						id: "annot-1",
						parentId: "m1",
						timestamp: "2026-08-30T00:00:01.000Z",
						customType: LIVE_CONTEXT_ANNOTATION,
						data: {
							version: 1,
							id: "lc-000000000001",
							source: {
								sessionId: "extension-test-session",
								entryId: "m1",
								revision: 0,
								contentHash: sourceContentHash(source),
								role: "user",
							},
							title: "Parser follow-up",
							reason: "Still open",
							futureAction: "Verify the parser",
							retention: "continuity",
							createdAt: "2026-08-30T00:00:01.000Z",
						},
					});
					const cp = createProjectionCheckpoint({
						revision: 1,
						sourceMessages: [source],
						projectedMessages: [source],
						beforeEstimate: 10,
						afterEstimate: 10,
						estimateUnit: "tokens",
						createdAt: "2026-08-30T00:00:02.000Z",
					});
					initialBranch.push({
						type: "custom",
						id: "state-1",
						parentId: "annot-1",
						timestamp: "2026-08-30T00:00:02.000Z",
						customType: LIVE_CONTEXT_STATE,
						data: { version: 1, enabled: true, revision: 1, checkpoint: cp },
					});
				}
				const harness = createHarness(initialBranch);
				liveContextExtension(harness.pi, { editingMode });
				await emit(harness, "session_start", { reason: "startup" });
				try {
					if (editingMode === "conservative") {
						await harness.tools.get("live_context_annotate").execute("annotate", {
							action: "create", source: "m1", title: "Parser follow-up", reason: "Still open",
							futureAction: "Verify the parser", retention: "continuity",
						}, undefined, undefined, harness.ctx);
					}
					const first = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
					assert.equal(first.length, 2, "no transient notices in the continuation fixture");
					const continuityIndex = editingMode === "clm" ? 0 : 1;
					assert.equal(first[continuityIndex].role, "custom");
					assert.equal(first[continuityIndex].customType, "live-context-continuity");
					assert.equal(first[continuityIndex].display, false);
					assert.equal(JSON.parse(responsesInput(first)[continuityIndex]).role, "user");
					assert.equal(first[editingMode === "clm" ? 1 : 0], source);

					const call: LiveContextMessage = {
						role: "assistant", api: continuityModel.api, provider: continuityModel.provider, model: continuityModel.id,
						content: [{ type: "toolCall", id: "call_parser|fc_parser", name: "read", arguments: { path: "parser.ts" } }],
						stopReason: "toolUse", timestamp: 2,
					};
					const result: LiveContextMessage = {
						role: "toolResult", toolCallId: "call_parser|fc_parser", toolName: "read",
						content: [{ type: "text", text: "Parser source" }], isError: false, timestamp: 3,
					};
					const second = (await emit(harness, "context", { messages: [source, call, result] }))[0].messages as LiveContextMessage[];
					assert.equal(second.length, 4);
					assert.deepEqual(second.filter((m) => m.customType !== "live-context-continuity"), [source, call, result]);
					assert.equal(second[editingMode === "clm" ? 1 : 0], source);
					assert.equal(second.indexOf(result), second.indexOf(call) + 1);
					assert.equal(second[second.indexOf(call)], call);
					assert.equal(second[second.indexOf(result)], result);
					// Pi's WS baseline is previous input + previous assistant output, not just input.
					const callOutput = responsesInput([call]).filter((item) => JSON.parse(item).type !== "function_call_output");
					const baseline = [...responsesInput(first), ...callOutput];
					assert.equal(JSON.stringify(responsesInput(second).slice(0, baseline.length)) === JSON.stringify(baseline), editingMode === "clm");
					const answer: LiveContextMessage = {
						...call, content: [{ type: "text", text: "Parser verified", textSignature: "msg_parser_verified" }],
						stopReason: "stop", timestamp: 4,
					};
					const third = (await emit(harness, "context", { messages: [source, call, result, answer, { role: "user", content: "Continue", timestamp: 5 }] }))[0].messages;
					const nextBaseline = [...responsesInput(second), ...responsesInput([answer])];
					assert.equal(JSON.stringify(responsesInput(third).slice(0, nextBaseline.length)) === JSON.stringify(nextBaseline), editingMode === "clm");
					if (!noStore) {
						const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
						const mirror = await readFile(prompt.match(/mirrored at `([^`]+)`/)[1], "utf8");
						assert.doesNotMatch(mirror, /LIVE CONTEXT CONTINUITY|live-context-continuity/);
					}
				} finally { await emit(harness, "session_shutdown", {}); }
			});
		}
	}

	test("CLM: annotations do not bust prefix before replacement; frozen at checkpoint and compaction boundaries", async () => {
		const source: LiveContextMessage = { role: "user", content: "Source task", timestamp: 1 };
		const harness = createHarness([{ type: "message", id: "m1", parentId: null, message: source }]);
		harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
		harness.ctx.mode = "rpc";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
			const mirrorPath = prompt.match(/mirrored at `([^`]+)`/)[1];
			const annotate = harness.tools.get("live_context_annotate");
			const created = await annotate.execute("create", {
				action: "create", source: "m1", title: "Original obligation", reason: "Open task",
				futureAction: "Finish it", retention: "continuity",
			}, undefined, undefined, harness.ctx);
			// Before any checkpoint or compaction, creating an annotation injects nothing at head (0 prefix bust).
			const beforeEdit = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.equal(
				beforeEdit.some((message) => message.customType === "live-context-continuity"),
				false,
				"no head continuity injection before a replacement boundary",
			);

			// Commit a mirror edit (rev 1) -> Original obligation is now frozen at head.
			const mirror1 = await readFile(mirrorPath, "utf8");
			await writeFile(mirrorPath, mirror1.replace("Source task", "Edited task"), "utf8");
			await emit(harness, "turn_end", {});
			await emit(harness, "context", { messages: [source] }); // consume accepted-edit notice
			const atRev1 = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.equal(atRev1[0]!.customType, "live-context-continuity");
			assert.match(String(atRev1[0]!.content), /Original obligation/);
			const frozenWire = responsesInput(atRev1);

			// Post-boundary create & resolve must NOT mutate the frozen leading header (preserves cached prefix).
			await annotate.execute("create-post", {
				action: "create", source: "m1", title: "Post-boundary obligation", reason: "Added later",
				futureAction: "Wait for next edit", retention: "continuity",
			}, undefined, undefined, harness.ctx);
			const resolveRes = await annotate.execute("resolve", {
				action: "resolve", id: created.details.annotation.id, resolution: "Done",
			}, undefined, undefined, harness.ctx);
			assert.match(resolveRes.content[0].text, /authoritative/);
			const stillFrozen = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.deepEqual(responsesInput(stillFrozen), frozenWire, "post-boundary annotate/resolve keeps leading prefix byte-identical");

			// Next mirror edit (rev 2) merges the post-boundary changes cleanly.
			const mirror2 = await readFile(mirrorPath, "utf8");
			await writeFile(mirrorPath, mirror2.replace("Edited task", "Edited task v2"), "utf8");
			await emit(harness, "turn_end", {});
			await emit(harness, "context", { messages: [source] }); // consume accepted-edit notice
			const atRev2 = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.match(String(atRev2[0]!.content), /Post-boundary obligation/);
			assert.doesNotMatch(String(atRev2[0]!.content), /Original obligation/);

			// /clm reset with no native compaction clears the frozen boundary (must not resurrect rev 2).
			await harness.commands.get("clm").handler("reset", harness.ctx);
			await emit(harness, "context", { messages: [source] }); // consume reset notice
			const afterReset = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.equal(
				afterReset.some((message) => message.customType === "live-context-continuity"),
				false,
				"reset with no compaction drops frozen continuity",
			);

			// Native Pi compaction establishes a new boundary that preserves active pins/continuity even after checkpoint reset.
			const compactEntry = {
				type: "compaction",
				id: "compact-1",
				parentId: harness.branch.at(-1)?.id ?? null,
				timestamp: "2026-08-30T01:00:00.000Z",
				summary: "Compacted summary",
				firstKeptEntryId: "m1",
				tokensBefore: 10_000,
			};
			harness.branch.push(compactEntry);
			await emit(harness, "session_compact", {});
			await emit(harness, "context", { messages: [source] }); // consume compaction notice
			const atCompaction = (await emit(harness, "context", { messages: [source] }))[0].messages as LiveContextMessage[];
			assert.equal(atCompaction[0]!.customType, "live-context-continuity");
			assert.match(String(atCompaction[0]!.content), /Post-boundary obligation/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: a mirror edit cannot erase a pin; checkpoint excludes continuity and subsequent input is stable", async () => {
		const raw = rawConversation();
		const harness = createHarness(raw.map((message, index) => ({ type: "message", id: `m${index + 1}`, parentId: index ? "m1" : null, message })));
		harness.ctx.mode = "rpc";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
			const path = prompt.match(/mirrored at `([^`]+)`/)[1];
			await harness.tools.get("live_context_annotate").execute("pin", {
				action: "create", source: "m1", title: "Keep the objective", reason: "Exact wording matters",
				futureAction: "Complete the objective", retention: "pin",
			}, undefined, undefined, harness.ctx);
			// Before the mirror edit commits, the pin does not shift index 0 of the raw conversation.
			const before = (await emit(harness, "context", { messages: raw }))[0].messages;
			assert.equal(before.length, raw.length);
			assert.equal(before[0], raw[0]);
			const mirror = await readFile(path, "utf8");
			assert.doesNotMatch(mirror, /LIVE CONTEXT CONTINUITY|live-context-continuity/);
			await writeFile(path, mirror.replace("Solve the task", "Revised objective"));
			await emit(harness, "turn_end", {});
			const state = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
			assert.equal(state.lastOutcome.kind, "applied");
			assert.equal(state.checkpoint.sourceMessageCount, raw.length);
			assert.doesNotMatch(JSON.stringify(state.checkpoint), /LIVE CONTEXT CONTINUITY|live-context-continuity/);
			await harness.commands.get("clm").handler("input", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /current input \(3 messages\):\n#1 custom/);
			// Consume the unchanged, out-of-scope accepted-edit notice before checking continuation.
			await emit(harness, "context", { messages: raw });
			const edited = (await emit(harness, "context", { messages: raw }))[0].messages;
			assert.equal(edited.length, 3);
			assert.match(edited[0].content, /<live-context-pinned-source>[\s\S]*Solve the task/);
			assert.equal(edited[1].content, "Revised objective");
			const answer: LiveContextMessage = {
				role: "assistant", api: continuityModel.api, provider: continuityModel.provider, model: continuityModel.id,
				content: [{ type: "text", text: "Ready", textSignature: "msg_ready" }], stopReason: "stop", timestamp: 3,
			};
			const next = (await emit(harness, "context", { messages: [...raw, answer, { role: "user", content: "Continue", timestamp: 4 }] }))[0].messages;
			const baseline = [...responsesInput(edited), ...responsesInput([answer])];
			assert.deepEqual(responsesInput(next).slice(0, baseline.length), baseline);
			const resumed = createHarness([...harness.branch]);
			resumed.ctx.sessionManager.getLeafId = () => resumed.branch.at(-1)?.id ?? null;
			resumed.ctx.mode = "rpc";
			liveContextExtension(resumed.pi, { editingMode: "clm" });
			await emit(resumed, "session_start", { reason: "resume" });
			try {
				await resumed.commands.get("clm").handler("input", resumed.ctx);
				assert.match(resumed.notifications.at(-1)!, /current input \(3 messages\):\n#1 custom/);
				assert.deepEqual(responsesInput((await emit(resumed, "context", { messages: raw }))[0].messages), responsesInput(edited));
			} finally { await emit(resumed, "session_shutdown", {}); }
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: off-context pin returns exact source exempt from observationCap, and rejects excluded bash", async () => {
		const longExact = `EXACT_SPEC_START ${"detail ".repeat(120)} EXACT_SPEC_END`;
		const m1: LiveContextMessage = { role: "user", content: longExact, timestamp: 1 };
		const m2: LiveContextMessage = { role: "user", content: "Later message", timestamp: 2 };
		const excluded: LiveContextMessage = { role: "bashExecution", command: "secret", output: "top-secret", excludeFromContext: true, timestamp: 3 };
		const cp = createProjectionCheckpoint({
			revision: 1,
			sourceMessages: [m1],
			projectedMessages: [{ role: "custom", customType: "live-context-projection", content: "Compacted", timestamp: 1 }],
			beforeEstimate: 300,
			afterEstimate: 10,
			estimateUnit: "tokens",
		});
		const harness = createHarness([
			{ type: "message", id: "m1", parentId: null, message: m1 },
			{ type: "custom", id: "st-1", parentId: "m1", customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint: cp } },
			{ type: "message", id: "m2", parentId: "st-1", message: m2 },
			{ type: "message", id: "m3", parentId: "m2", message: excluded },
		]);
		liveContextExtension(harness.pi, { editingMode: "clm", observationCap: { maxCharacters: 250 } });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "context", { messages: [m1, m2] });
			const annotate = harness.tools.get("live_context_annotate");
			// Excluded bash cannot be annotated or re-admitted.
			await assert.rejects(
				annotate.execute("bad-pin", {
					action: "create", source: "m3", title: "Leak bash", reason: "test", futureAction: "none", retention: "pin",
				}, undefined, undefined, harness.ctx),
				/Excluded bash executions cannot be annotated/,
			);
			// Pinning an already-compacted entry delivers its exact text in the tool result.
			const pinned = await annotate.execute("off-pin", {
				action: "create", source: "m1", title: "Exact spec", reason: "Need verbatim text",
				futureAction: "Verify spec", retention: "pin",
			}, undefined, undefined, harness.ctx);
			assert.match(pinned.content[0].text, /<live-context-pinned-source>[\s\S]*EXACT_SPEC_START[\s\S]*EXACT_SPEC_END/);
			assert.equal(pinned.details.pinnedSourceIncluded, true);
			// observationCap must NOT truncate this bounded pin payload when sent back in suffix.
			const toolResultMsg: LiveContextMessage = {
				role: "toolResult",
				toolCallId: "off-pin",
				toolName: "live_context_annotate",
				content: pinned.content,
				details: pinned.details,
				isError: false,
				timestamp: 4,
			};
			const next = (await emit(harness, "context", { messages: [m1, m2, toolResultMsg] }))[0].messages as LiveContextMessage[];
			const delivered = next.find((msg) => msg.role === "toolResult" && msg.toolCallId === "off-pin");
			assert.equal(delivered, toolResultMsg, "pinned source tool result bypasses observationCap truncation");
		} finally { await emit(harness, "session_shutdown", {}); }
	});
});

describe("pi-clm entry point", () => {
	for (const mode of ["mixed", "all-stale"]) {
		void test(`CLM ${mode} mirror edit preserves raw input and delivers a truthful stale-header notice on the next context`, async () => {
			const harness = createHarness();
			clmExtension(harness.pi);
			await emit(harness, "session_start", { reason: "startup" });
			try {
				const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
				const pathMatch = String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/);
				assert.ok(pathMatch, "CLM guidance supplies the real mirror path");
				const path = pathMatch[1];
				const raw: LiveContextMessage[] = [
					{ role: "user", content: "Keep the task.", timestamp: 1 },
					{ role: "assistant", content: "Current body.", timestamp: 2 },
					{ role: "assistant", content: "Stale body.", timestamp: 3 },
				];
				await emit(harness, "context", { messages: raw });
				const original = await readFile(path, "utf8");
				const headers = original.match(/^\[\[CTX_TURN [^\n]+\]\]$/gm);
				assert.ok(headers, "disk mirror contains current block headers");
				assert.equal(headers.length, 3);
				const staleHeaders = headers.map((header) => header.replace(/document=[a-f0-9]+ /, "document=00000000deadbeef "));
				const edited = mode === "mixed"
					? original.replace(headers[2], staleHeaders[2])
					: original.replace(/^\[\[CTX_TURN [^\n]+\]\]$/gm,
						(header) => header.replace(/document=[a-f0-9]+ /, "document=00000000deadbeef "));
				assert.notEqual(edited, original);
				await writeFile(path, edited, "utf8");
				await emit(harness, "turn_end", {});
				const persisted = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1);
				assert.equal(persisted.data.lastOutcome.kind, "applied", "CLM checkpoint accepts the diagnostic-only edit");
				assert.equal(persisted.data.revision, 1);
				assert.ok(persisted.data.checkpoint);

				const next = await emit(harness, "context", { messages: raw });
				const visible: LiveContextMessage[] = next[0].messages;
				assert.equal(visible[0], raw[0]);
				assert.equal(visible.length, 3);
				if (mode === "mixed") {
					assert.deepEqual(visible[1].content, [
						{ type: "text", text: `Current body.\n\n${staleHeaders[2]}\nStale body.` },
					]);
					assert.equal(visible[1].timestamp, 2);
				} else {
					assert.equal(visible[1].customType, "live-context-projection");
					assert.equal(visible[1].content,
						`[context role=notes]\n${staleHeaders[0]}\nKeep the task.\n\n${staleHeaders[1]}\nCurrent body.\n\n${staleHeaders[2]}\nStale body.`);
				}
				assert.deepEqual(raw, [
					{ role: "user", content: "Keep the task.", timestamp: 1 },
					{ role: "assistant", content: "Current body.", timestamp: 2 },
					{ role: "assistant", content: "Stale body.", timestamp: 3 },
				]);
				const notice = visible.find((message) => message.customType === "live-context-notice");
				assert.ok(notice, "next context delivers an acceptance notice");
				const text = String(notice.content);
				assert.doesNotMatch(text, /not applied|earlier context revision/i,
					"consumer notice must not claim retained content was discarded or infer an earlier revision");
				assert.match(text, /Unrecognized stale-nonce header/,
					"consumer notice must include stale diagnostics for both accepted paths");
				assert.match(text, /text and following body/);
				assert.match(text, /message body.*notes/);
				assert.match(text, /copy.*current mirror/i);
				if (mode === "all-stale") {
					assert.match(text, /Accepted a headerless rewrite/);
				}
			} finally {
				await emit(harness, "session_shutdown", {});
			}
		});
	}

	test("failed persistence leaves the previous projection active", async () => {
		const harness = createHarness();
		clmExtension(harness.pi);
		await emit(harness, "session_start", {});
		try {
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			const raw = rawConversation();
			await emit(harness, "context", { messages: raw });
			const original = await readFile(path, "utf8");
			await writeFile(path, original.replace("Solve the task", "not committed"));
			harness.pi.appendEntry = () => { throw new Error("simulated disk error"); };
			await emit(harness, "turn_end", {});
			const next = await emit(harness, "context", { messages: raw });
			assert.equal(next[0].messages[0].content, "Solve the task");
			assert.match(JSON.stringify(next[0].messages), /persistence failed/);
			assert.equal(harness.branch.length, 0);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("tree navigation during mirror read invalidates an equal-revision draft", async (t) => {
		const harness = createHarness();
		clmExtension(harness.pi);
		await emit(harness, "session_start", {});
		try {
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			const raw = rawConversation();
			await emit(harness, "context", { messages: raw });
			const candidate = (await readFile(path, "utf8")).replace("Solve the task", "old branch draft");
			let finish!: (value: string) => void;
			const read = t.mock.method(MirrorStore.prototype, "read", () => new Promise<string>(resolve => { finish = resolve; }));
			const pending = emit(harness, "turn_end", {});
			await emit(harness, "session_tree", {});
			finish(candidate);
			await pending;
			read.mock.restore();
			assert.equal(harness.branch.length, 0);
			const next = await emit(harness, "context", { messages: raw });
			assert.equal(next[0].messages[0].content, "Solve the task");
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("registers clm commands, allows multiple writes, commits growth and restores on resume", async () => {
		const harness = createHarness();
		clmExtension(harness.pi);
		assert.ok(harness.commands.has("clm"));
		assert.equal(harness.commands.has("clm-view"), false, "one entry point: /clm opens the panel");
		assert.equal(harness.commands.has("live-context"), false);
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const resources = await emit(harness, "resources_discover", {});
			assert.deepEqual(resources[0].skillPaths, []);
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			const raw = rawConversation();
			await emit(harness, "context", { messages: raw });
			const original = await readFile(path, "utf8");
			assert.doesNotMatch(original, /protected=true/);
			for (let i = 0; i < 2; i++) {
				const calls = await emit(harness, "tool_call", { toolName: "write", input: { path, content: "candidate" } });
				assert.ok(calls.every(result => !result?.block));
			}
			await writeFile(path, original.replace("Solve the task", "expanded task ".repeat(100)));
			await emit(harness, "turn_end", {});
			assert.equal(harness.branch.at(-1)?.data.lastOutcome.kind, "applied");
			const projected = await emit(harness, "context", { messages: raw });
			assert.equal(projected[0].messages[0].content, "expanded task ".repeat(100).trim());
			const resumed = createHarness([...harness.branch]);
			clmExtension(resumed.pi);
			await emit(resumed, "session_start", { reason: "resume" });
			try {
				const restored = await emit(resumed, "context", { messages: raw });
				assert.equal(restored[0].messages[0].content, projected[0].messages[0].content);
			} finally { await emit(resumed, "session_shutdown", {}); }
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM budget reminders state both measurements, fire once per tier, and skip stale observations", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5] } });
		harness.ctx.model = { contextWindow: 200_000 };
		harness.ctx.getSystemPrompt = () => "system";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			const small: LiveContextMessage[] = [{ role: "user", content: "hi", timestamp: 1 }];
			const first = await emit(harness, "context", { messages: small });
			assert.equal(JSON.stringify(first[0]?.messages ?? small).includes("[CLM BUDGET]"), false);

			// A large assistant turn with provider usage above 50% of the configured budget.
			const raw: LiveContextMessage[] = [
				...small,
				{
					role: "assistant",
					content: [{ type: "text", text: "x".repeat(40) }],
					api: "test", provider: "test", model: "test",
					usage: { input: 700, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 710, cost: { total: 0 } },
					stopReason: "stop",
					timestamp: 2,
				},
				{ role: "user", content: "next", timestamp: 3 },
			];
			const crossed = await emit(harness, "context", { messages: raw });
			const notice = crossed[0].messages.find((m: any) => typeof m.content === "string" && m.content.startsWith("[CLM BUDGET]"));
			assert.ok(notice, "expected a budget notice");
			assert.match(notice.content, /crossed 50% of a 1,000-token budget/);
			assert.match(notice.content, /the provider reported 700 for the previous one/);
			assert.match(notice.content, /estimated \d+ tokens for the next request/);
			// Same tier does not fire twice.
			const again = await emit(harness, "context", { messages: raw });
			assert.equal(again[0].messages.some((m: any) => typeof m.content === "string" && m.content.startsWith("[CLM BUDGET]")), false);

			// Compaction edit accepted: the old observation must not re-trigger the reminder.
			const document = await readFile(path, "utf8");
			await writeFile(path, document.replace("x".repeat(40), "compacted"));
			await emit(harness, "turn_end", {});
			const after = await emit(harness, "context", { messages: raw });
			assert.equal(after[0].messages.some((m: any) => typeof m.content === "string" && m.content.startsWith("[CLM BUDGET]")), false);

			const details = await clmSettingsText(harness);
			assert.match(details, /Budget +1k\n/);
			assert.match(details, /Reserve +100\n/);
			// The 700-token prompt observation predates the accepted edit: it is not shown as current.
			assert.match(details, /Size +next request ~\d+ of 1k\n/);
			assert.doesNotMatch(details, /last request 700/);

			await harness.commands.get("clm").handler("budget 500", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /CLM Budget: 500\./);
			await harness.commands.get("clm").handler("budget nonsense", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /expected a number of tokens/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM: an observation from before the active revision stays stale after resume and /tree", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5] } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "task", timestamp: 1 },
			{
				role: "assistant", content: [{ type: "text", text: "large".repeat(100) }], api: "test", provider: "test", model: "test",
				usage: { input: 600, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 600, cost: { total: 0 } }, stopReason: "stop", timestamp: 2,
			},
		];
		const budgetNotices = (result: any[]) => result[0].messages.filter((m: any) => typeof m.content === "string" && m.content.startsWith("[CLM BUDGET]"));
		try {
			const before = await emit(harness, "before_agent_start", { systemPrompt: "" });
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			assert.equal(budgetNotices(await emit(harness, "context", { messages: raw })).length, 1, "600-token observation crosses 50% of 1000");
			const text = await readFile(path, "utf8");
			await writeFile(path, text.replace(/(\[\[CTX_TURN[^\n]+index=2[^\n]+\]\]\n)[\s\S]*$/, "$1tiny"));
			await emit(harness, "turn_end", {});
			assert.equal(budgetNotices(await emit(harness, "context", { messages: raw })).length, 0, "same runtime: stale observation ignored");

			const resumed = createHarness([...harness.branch]);
			liveContextExtension(resumed.pi, { editingMode: "clm", budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5] } });
			resumed.ctx.model = { contextWindow: 100_000 };
			resumed.ctx.getSystemPrompt = () => "";
			await emit(resumed, "session_start", { reason: "resume" });
			try {
				assert.equal(budgetNotices(await emit(resumed, "context", { messages: raw })).length, 0, "after resume: still stale");
				await emit(resumed, "session_tree", {});
				assert.equal(budgetNotices(await emit(resumed, "context", { messages: raw })).length, 0, "after /tree: still stale");
				// A new request answered after the revision is fresh and governs again.
				const grown: LiveContextMessage[] = [...raw, { ...raw[1], timestamp: 3, usage: { input: 700, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 700, cost: { total: 0 } } } as LiveContextMessage];
				const fresh = budgetNotices(await emit(resumed, "context", { messages: grown }));
				assert.equal(fresh.length, 1);
				assert.match(fresh[0].content, /provider reported 700 for the previous one\./);
				assert.match(fresh[0].content, /excluding tool schemas and provider framing/);
			} finally { await emit(resumed, "session_shutdown", {}); }
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: /clm budget takes effect immediately in status and the viewer model", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 1000, reserve: 100 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		harness.ctx.sessionManager.getLeafId = () => null;
		harness.ctx.sessionManager.getTree = () => [];
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "context", { messages: [{ role: "user", content: "hi", timestamp: 1 }] });
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /of 1k budget/);
			await harness.commands.get("clm").handler("budget 500", harness.ctx);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /of 500 budget/);
			assert.doesNotMatch(harness.notifications.at(-1)!, /1k/);
			assert.match(harness.statuses.get("live-context") ?? "", /^clm \d+ \/ 500 · r0$/, "footer follows the new budget");
			harness.ctx.mode = "rpc";
			harness.branch.push({ type: "message", id: "m1", parentId: null, timestamp: new Date().toISOString(), message: { role: "assistant", stopReason: "stop", usage: { totalTokens: 600 } } });
			await harness.commands.get("clm").handler("overview", harness.ctx);
			// 600-token peak with a 500 budget: the budget line is drawn (it would be off-scale at 1,000).
			const report = harness.notifications.at(-1)!;
			assert.match(report, /600 ┤/);
			assert.match(report, /┼/);
			assert.doesNotMatch(report, /above scale/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: non-TUI /clm reports the requested page", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm" });
		harness.ctx.mode = "rpc";
		harness.ctx.sessionManager.getLeafId = () => null;
		harness.ctx.sessionManager.getTree = () => [];
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const raw = rawConversation();
			await emit(harness, "context", { messages: raw });
			await harness.commands.get("clm").handler("", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /No completed requests on this branch yet|requests? 1/);
			await harness.commands.get("clm").handler("input", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /current input \(\d+ messages\):\n#1 user/);
			await harness.commands.get("clm").handler("edits", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /no accepted context edits on this branch/);
			await harness.commands.get("clm").handler("settings", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Budget +model window/);
			await harness.commands.get("clm").handler("tree", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Usage: \/clm \[overview\|input\|edits\|settings\|status\|config/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM: steering document reaches the system prompt and status; observation cap bounds tool results in the mirror", async () => {
		const { mkdtempSync, writeFileSync } = await import("node:fs");
		const { tmpdir } = await import("node:os");
		const { join } = await import("node:path");
		const dir = mkdtempSync(join(tmpdir(), "pi-clm-ext-steering-"));
		const steeringPath = join(dir, "brief.md");
		writeFileSync(steeringPath, "Keep a tracker block at the top.");
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", steeringPath, observationCap: { maxCharacters: 400 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			assert.match(before[0].systemPrompt, /## Editable context[\s\S]*## Context-management guidance \(brief\.md\)\n\nKeep a tracker block at the top\./);
			const path = before[0].systemPrompt.match(/mirrored at `([^`]+)`/)[1];
			const raw: LiveContextMessage[] = [
				{ role: "user", content: "read it", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "read", arguments: {} }], api: "t", provider: "t", model: "t", usage: { cost: { total: 0 } }, stopReason: "toolUse", timestamp: 2 },
				{ role: "toolResult", toolCallId: "c1", toolName: "read", content: [{ type: "text", text: "x".repeat(5000) }], isError: false, timestamp: 3 },
			];
			const result = await emit(harness, "context", { messages: raw });
			const sent = result[0].messages.find((m: any) => m.role === "toolResult");
			assert.ok(sent.content[0].text.length < 700, "tool result capped in the effective context");
			assert.match(sent.content[0].text, /observation cap: 400 of 5,000 characters shown/);
			const mirror = await readFile(path, "utf8");
			assert.match(mirror, /observation cap: 400 of 5,000/);
			assert.equal((raw[2]!.content as { text: string }[])[0]!.text.length, 5000, "raw message untouched");
			const details = await clmSettingsText(harness);
			assert.match(details, /steering brief\.md \(sha256sum [a-f0-9]{12}…\)/);
			assert.match(details, /Observation cap +400 chars/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: a missing steering document warns once and keeps the protocol-only prompt", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", steeringPath: "/nonexistent/steering.md" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			assert.match(harness.notifications.at(-1)!, /steering document not loaded/);
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			assert.doesNotMatch(before[0].systemPrompt, /Context-management guidance/);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /⚠ steering document not loaded/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM: generated output does not inflate prompt calibration or cross a budget tier", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5] } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const raw: LiveContextMessage[] = [{ role: "user", content: "task ".repeat(240), timestamp: 1 }];
			await emit(harness, "context", { messages: raw });
			const answer = {
				role: "assistant", content: [{ type: "text", text: "ok" }], api: "t", provider: "t", model: "t",
				usage: { input: 100, cacheRead: 150, cacheWrite: 50, output: 2000, totalTokens: 2300, cost: { total: 0 } },
				stopReason: "stop", timestamp: 2,
			} as LiveContextMessage;
			const sent = (await emit(harness, "context", { messages: [...raw, answer] }))[0].messages;
			assert.equal(sent.some((m: any) => JSON.stringify(m.content).includes("[CLM BUDGET]")), false);
			assert.match(await clmSettingsText(harness), /estimate ×1\.00, calibrated from 1 provider count/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: provider counts calibrate the estimator; a threshold compaction is cancelled when an edit brought the context under it", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 6000, reserve: 1000, remindAtFractions: [], remindAtReserve: false } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const big = (id: string) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: "q".repeat(4000) }], isError: false, timestamp: 3 }) as LiveContextMessage;
			const call = (ids: string[]) => ({ role: "assistant", content: ids.map((id) => ({ type: "toolCall", id, name: "read", arguments: {} })), api: "t", provider: "t", model: "t", usage: { cost: { total: 0 } }, stopReason: "toolUse", timestamp: 2 }) as LiveContextMessage;
			const raw1: LiveContextMessage[] = [{ role: "user", content: "go", timestamp: 1 }, call(["a", "b", "c", "d"]), big("a"), big("b"), big("c"), big("d")];
			await emit(harness, "context", { messages: raw1 });
			// The provider reports that request at 2.5× our estimate.
			const answer = { role: "assistant", content: [{ type: "text", text: "ok" }], api: "t", provider: "t", model: "t", usage: { input: 10_000, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 10_005, cost: { total: 0 } }, stopReason: "stop", timestamp: 4 } as LiveContextMessage;
			const raw2: LiveContextMessage[] = [...raw1, answer, { role: "user", content: "more", timestamp: 5 }];
			const second = await emit(harness, "context", { messages: raw2 });
			// Tool results are never withheld any more: the model sees them all (#39).
			assert.equal(second[0].messages.filter((m: any) => m.role === "toolResult").length, 4);
			const details = await clmSettingsText(harness);
			assert.match(details, /estimate ×2\.\d\d, calibrated from 1 provider count\n/);
			assert.match(details, /Compact +at Pi's threshold the model compacts first/);
			assert.match(details, /Pi compaction +auto/);
			// The model has edited since the last reply, so Pi's size (from that reply) is stale; the
			// edited request is estimated, it is under Pi's threshold, and the event is a false alarm.
			await harness.commands.get("clm").handler("reset", harness.ctx);
			const notices = harness.notifications.length;
			const cancelled = await emit(harness, "session_before_compact", {
				reason: "threshold",
				willRetry: false,
				preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: 150_000 },
				branchEntries: [{ type: "message", message: { role: "assistant", stopReason: "stop", usage: { input: 5_000, output: 10, cacheRead: 0, cacheWrite: 0 } } }],
			});
			assert.deepEqual(cancelled[0], { cancel: true });
			assert.equal(harness.notifications.length, notices, "a false alarm is cancelled silently");
			// Manual and overflow compactions are left alone.
			assert.equal((await emit(harness, "session_before_compact", { reason: "manual", willRetry: false }))[0], undefined);
			assert.equal((await emit(harness, "session_before_compact", { reason: "overflow", willRetry: true }))[0], undefined);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	for (const stopReason of ["error", "length"] as const) test(`CLM: after an edit, Pi's threshold event never estimates the raw history when the session file keeps a reply Pi dropped (${stopReason}; q53)`, async () => {
		// Pi drops a retried failed reply from its live conversation but keeps it in the session
		// file. As in q53 (a length stop at the window, Pi's overflow recovery, its retry), the
		// failure lies inside the history a later edit was made against: the saved edit does not
		// apply to the file's messages as they are.
		const big = (id: string) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: `${id}:` + "z".repeat(120_000) }], isError: false, timestamp: 3 }) as LiveContextMessage;
		const call = (id: string, input: number) => ({
			role: "assistant", content: [{ type: "toolCall", id, name: "read", arguments: {} }], api: "t", provider: "t", model: "t",
			usage: { input, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: input + 10, cost: { total: 0 } }, stopReason: "toolUse", timestamp: 2,
		}) as LiveContextMessage;
		const failed = { role: "assistant", content: [], api: "t", provider: "t", model: "t", usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { total: 0 } }, stopReason, ...(stopReason === "error" ? { errorMessage: "503" } : {}), timestamp: 4 } as LiveContextMessage;
		const user: LiveContextMessage = { role: "user", content: "Count the lines.", timestamp: 1 };
		const live = [user, call("a", 1_000), big("a"), call("b", 16_000), big("b")];
		const file = [user, live[1]!, live[2]!, failed, live[3]!, live[4]!];
		const harness = createHarness(file.map((message, index) => ({ type: "message", id: `m${index + 1}`, parentId: index ? `m${index}` : null, message })));
		harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
		harness.ctx.mode = "rpc";
		harness.ctx.model = { contextWindow: 65_536 };
		harness.ctx.getSystemPrompt = () => "";
		liveContextExtension(harness.pi, { editingMode: "clm", piCompactionSettings: PI_COMPACTION });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
			const path = prompt.match(/mirrored at `([^`]+)`/)[1];
			await emit(harness, "context", { messages: live });
			// The model replaces both large results with a note: the edited request is small.
			const mirror = await readFile(path, "utf8");
			await writeFile(path, mirror.replace(`a:${"z".repeat(120_000)}`, "a: 120 lines").replace(`b:${"z".repeat(120_000)}`, "b: 80 lines"));
			await emit(harness, "turn_end", {});
			assert.equal(harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data.lastOutcome.kind, "applied");

			// Pi's size is the last reply's (stale after the edit) plus the result after it.
			const result = await emit(harness, "session_before_compact", {
				reason: "threshold", willRetry: false,
				preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: 50_000 },
				branchEntries: [],
			});
			assert.deepEqual(result[0], { cancel: true }, "the edited request is under the threshold: a false alarm");
			assert.deepEqual(harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data), [], "no compaction recorded");

			// When neither Pi's live conversation nor the file can be placed (here the file no longer
			// holds the hook's last message, and the task itself differs), Pi's own size is used,
			// never the raw history.
			harness.branch[0].message = { ...user, content: "A different task." };
			harness.branch[5].message = { ...big("b"), timestamp: 7 };
			await emit(harness, "session_before_compact", {
				reason: "threshold", willRetry: false,
				preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: 50_000 },
				branchEntries: [],
			});
			const recorded = harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data);
			assert.deepEqual(recorded.map((entry) => [entry.kind, entry.source, entry.tokens]), [["clm-compact", "pi", 50_000]]);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: Pi's compaction summarizes the edited view, not the raw history, and keeps nothing the edit removed (830-run deaths)", async () => {
		// The raw history is several times the window; the model's edits made the view small.
		const huge = (id: string) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: `${id}:` + "z".repeat(400_000) }], isError: false, timestamp: 10 }) as LiveContextMessage;
		const call = (id: string, at: number) => ({
			role: "assistant", content: [{ type: "toolCall", id, name: "read", arguments: {} }], api: "t", provider: "t", model: "t",
			usage: { input: 30_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 30_010, cost: { total: 0 } }, stopReason: "toolUse", timestamp: at,
		}) as LiveContextMessage;
		const small = (id: string, at: number) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: `${id}: 12 lines` }], isError: false, timestamp: at }) as LiveContextMessage;
		const user: LiveContextMessage = { role: "user", content: "Find the parser bug.", timestamp: 1 };
		const edited = [user, call("a", 2), { ...huge("a"), timestamp: 3 }, call("b", 4), { ...huge("b"), timestamp: 5 }];
		const after = [call("c", 6), small("c", 7)]; // the turn after the edit, kept raw
		const make = (summarize?: any) => {
			const harness = createHarness([...edited, ...after].map((message, index) => ({ type: "message", id: `m${index + 1}`, parentId: index ? `m${index}` : null, message })));
			harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
			harness.ctx.mode = "rpc";
			harness.ctx.model = { contextWindow: 65_536 };
			harness.ctx.getSystemPrompt = () => "";
			liveContextExtension(harness.pi, { editingMode: "clm", piCompactionSettings: PI_COMPACTION, ...(summarize ? { summarizeCompaction: summarize } : {}) });
			return harness;
		};
		const editBigResults = async (harness: Harness) => {
			await emit(harness, "session_start", { reason: "startup" });
			const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
			const path = prompt.match(/mirrored at `([^`]+)`/)[1];
			await emit(harness, "context", { messages: edited });
			const mirror = await readFile(path, "utf8");
			await writeFile(path, mirror.replace(`a:${"z".repeat(400_000)}`, "a: 120 lines").replace(`b:${"z".repeat(400_000)}`, "b: 80 lines"));
			await emit(harness, "turn_end", {});
			assert.equal(harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data.lastOutcome.kind, "applied");
			await emit(harness, "context", { messages: [...edited, ...after] }); // the request after the edit
		};
		const compactEvent = (harness: Harness, reason: string, tokensBefore: number, messagesToSummarize: unknown[] = edited) => ({
			type: "session_before_compact", reason, willRetry: reason === "overflow",
			...(reason === "manual" ? { customInstructions: "focus on the parser" } : {}),
			preparation: { firstKeptEntryId: "m2", messagesToSummarize, turnPrefixMessages: [], isSplitTurn: false, tokensBefore, fileOps: { read: new Set(), written: new Set(), edited: new Set() }, settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 } },
			branchEntries: [...harness.branch],
			signal: new AbortController().signal,
		});

		for (const reason of ["overflow", "threshold", "manual"]) {
			const calls: any[] = [];
			const callOptions: any[] = [];
			const details = { readFiles: ["/w/parser.ts"], modifiedFiles: [] };
			const harness = make(async (preparation: any, _ctx: unknown, options: any) => {
				calls.push(preparation);
				callOptions.push(options);
				return { summary: "The parser bug is in tokenize().", firstKeptEntryId: "ignored", tokensBefore: 0, details, usage: { input: 900, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 950 } };
			});
			try {
				await editBigResults(harness);
				// At the threshold Pi's size (64k) leaves no room for the model to compact: handover.
				const result = (await emit(harness, "session_before_compact", compactEvent(harness, reason, 64_000)))[0];
				assert.equal(calls.length, 1, reason);
				const summarized = JSON.stringify(calls[0].messagesToSummarize);
				assert.ok(summarized.length < 5_000, `${reason}: the summary request carries the edited view (${summarized.length} chars), not 800k of raw history`);
				assert.match(summarized, /a: 120 lines/);
				assert.equal(calls[0].previousSummary, undefined);
				assert.equal(callOptions[0].customInstructions, reason === "manual" ? "focus on the parser" : undefined, "a /compact argument is passed on");
				// Kept from the first message after the edit's source (m6), never inside it; the size
				// is the view's, not the raw history's; compact()'s details are kept.
				const { tokensBefore, ...rest } = result.compaction;
				assert.deepEqual(rest, { summary: "The parser bug is in tokenize().", firstKeptEntryId: "m6", details, usage: { input: 900, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 950 } });
				assert.ok(tokensBefore > 0 && tokensBefore < 2_000, `${reason}: tokensBefore ${tokensBefore} is the view's size`);
				const recorded = harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data).filter((entry) => entry.kind === "pi-compaction-view");
				assert.deepEqual(recorded.map((entry) => [entry.reason, entry.keptFrom, entry.tokensBefore, entry.rawTokensBefore]), [[reason, "m6", tokensBefore, 64_000]], "the success is recorded");
				// Pi stores it; pi-clm's projection resets as with any Pi compaction.
				await emit(harness, "session_compact", { compactionEntry: { usage: {} }, reason, fromExtension: true, willRetry: false });
				const state = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
				assert.equal(state.checkpoint, undefined, `${reason}: the saved edit is reset`);
			} finally { await emit(harness, "session_shutdown", {}); }
		}

		// A failing summary: Pi summarizes the raw history only if that request can fit; a raw
		// history larger than the window would certainly fail, so the compaction is cancelled.
		// Recorded either way.
		for (const [toSummarize, expected, outcome] of [[edited, { cancel: true }, "cancelled"], [[user], undefined, "pi-summarizes-raw"]] as const) {
			const failing = make(async () => { throw new Error("401 no key"); });
			try {
				await editBigResults(failing);
				const result = (await emit(failing, "session_before_compact", compactEvent(failing, "overflow", 64_000, [...toSummarize])))[0];
				assert.deepEqual(result, expected);
				const recorded = failing.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data);
				assert.deepEqual(recorded.map((entry) => [entry.kind, entry.reason, entry.why, entry.outcome]), [["pi-compaction-raw", "overflow", "the summary failed: 401 no key", outcome]]);
			} finally { await emit(failing, "session_shutdown", {}); }
		}

		// Without an edit (and no cap), pi-clm's view is the raw history: Pi compacts as before.
		const untouched: any[] = [];
		const plain = make(async (preparation: any) => { untouched.push(preparation); return { summary: "x", firstKeptEntryId: "m1", tokensBefore: 0 }; });
		try {
			await emit(plain, "session_start", { reason: "startup" });
			await emit(plain, "context", { messages: [...edited, ...after] });
			assert.equal((await emit(plain, "session_before_compact", compactEvent(plain, "overflow", 64_000)))[0], undefined);
			assert.equal(untouched.length, 0);
		} finally { await emit(plain, "session_shutdown", {}); }
	});

	test("CLM: the edited-view compaction never keeps a tool result whose call it summarized (edit, then only tool results; or nothing after the edit)", async () => {
		const huge = { role: "toolResult", toolCallId: "a", toolName: "read", content: [{ type: "text", text: "a:" + "z".repeat(400_000) }], isError: false, timestamp: 3 } as LiveContextMessage;
		const call = (id: string, at: number) => ({
			role: "assistant", content: [{ type: "toolCall", id, name: "read", arguments: {} }], api: "t", provider: "t", model: "t",
			usage: { input: 30_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 30_010, cost: { total: 0 } }, stopReason: "toolUse", timestamp: at,
		}) as LiveContextMessage;
		const result = (id: string, at: number) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: `${id}: 12 lines` }], isError: false, timestamp: at }) as LiveContextMessage;
		const user: LiveContextMessage = { role: "user", content: "Find the parser bug.", timestamp: 1 };
		const conversation = [user, call("a", 2), huge, call("b", 4), result("b", 5), result("c", 6)];
		// seen: what the context hook received for the request whose turn made the edit.
		for (const [label, seen] of [["only tool results after the edit", conversation.slice(0, 5)], ["nothing after the edit", conversation]] as const) {
			const calls: any[] = [];
			const harness = createHarness(conversation.map((message, index) => ({ type: "message", id: `m${index + 1}`, parentId: index ? `m${index}` : null, message })));
			harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
			harness.ctx.mode = "rpc";
			harness.ctx.model = { contextWindow: 65_536 };
			harness.ctx.getSystemPrompt = () => "";
			liveContextExtension(harness.pi, {
				editingMode: "clm", piCompactionSettings: PI_COMPACTION,
				summarizeCompaction: async (preparation: any) => { calls.push(preparation); return { summary: "s", firstKeptEntryId: "x", tokensBefore: 0 }; },
			});
			await emit(harness, "session_start", { reason: "startup" });
			try {
				const prompt = (await emit(harness, "before_agent_start", { systemPrompt: "base" }))[0].systemPrompt;
				const path = prompt.match(/mirrored at `([^`]+)`/)[1];
				await emit(harness, "context", { messages: [...seen] });
				const mirror = await readFile(path, "utf8");
				await writeFile(path, mirror.replace(`a:${"z".repeat(400_000)}`, "a: 120 lines"));
				await emit(harness, "turn_end", {});
				const compaction = (await emit(harness, "session_before_compact", {
					type: "session_before_compact", reason: "overflow", willRetry: true,
					preparation: { firstKeptEntryId: "m2", messagesToSummarize: conversation, turnPrefixMessages: [], isSplitTurn: false, tokensBefore: 120_000, fileOps: { read: new Set(), written: new Set(), edited: new Set() }, settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 } },
					branchEntries: [...harness.branch.filter((entry) => entry.type === "message")],
					signal: new AbortController().signal,
				}))[0].compaction;
				assert.equal(calls.length, 1, label);
				// Everything is summarized, the last tool result included, and nothing visible is kept.
				assert.equal(calls[0].messagesToSummarize.at(-1).timestamp, 6, `${label}: the last message is summarized`);
				const kept = harness.branch.slice(harness.branch.findIndex((entry) => entry.id === compaction.firstKeptEntryId));
				assert.ok(kept.length > 0, `${label}: keeps from an entry on the branch`);
				assert.deepEqual(kept.filter((entry) => entry.type === "message"), [], `${label}: no message is kept, so no orphan tool result`);
			} finally { await emit(harness, "session_shutdown", {}); }
		}
	});

	test("CLM: at Pi's threshold the model compacts its own context first, and Pi's compaction is the fallback", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", piCompactionSettings: PI_COMPACTION });
		// Rulin's setting: a 64k window and Pi's default reserve, so the threshold is 49,152.
		harness.ctx.model = { contextWindow: 65_536 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		const reply = (input: number): LiveContextMessage => ({
			role: "assistant", content: [{ type: "text", text: "ok" }], stopReason: "stop", timestamp: 2,
			usage: { input, output: 10, cacheRead: 0, cacheWrite: 0 },
		} as LiveContextMessage);
		// Pi's own size: the last reply's usage plus an estimate of what came after it.
		const threshold = (piSize: number, lastInput = piSize) => emit(harness, "session_before_compact", {
			reason: "threshold",
			willRetry: false,
			preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: piSize },
			branchEntries: [{ type: "message", message: reply(lastInput) }],
		});
		const recorded = () => harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data.kind);
		const request = async (input: number) =>
			(await emit(harness, "context", { messages: [{ role: "user", content: "task", timestamp: 1 }, reply(input)] }))[0].messages as any[];
		const asked = (messages: any[]) => messages.filter((m) => typeof m.content === "string" && /Compact your live context now/.test(m.content));
		try {
			await request(40_000);
			// Review row 1: the last reply was 45k + 2k, then a 22k tool result. No edit since that
			// reply, so Pi's ~69k is right; it is over the window, so a compaction turn could not be
			// sent either. Pi's compaction runs at once, and that is recorded.
			assert.equal((await threshold(69_000, 45_000))[0], undefined);
			assert.equal(asked(await request(20_000)).length, 0);
			assert.deepEqual(recorded(), ["pi-compaction"]);

			// The last reply was under the threshold, but what came after it is not, and nothing was
			// edited: no false alarm. Nothing is sent as a message; the next request carries the prompt.
			assert.deepEqual((await threshold(52_000, 40_000))[0], { cancel: true });
			assert.equal(harness.sentUserMessages.length, 0, "no message queued in Pi");
			const next = await request(52_000);
			assert.equal(asked(next).length, 1);
			assert.match(asked(next)[0].content, /sent this automatically[\s\S]*above 49,152 tokens|above 49\.2k tokens/);
			assert.deepEqual(recorded(), ["pi-compaction", "clm-compact"]);
			const entry = harness.branch.filter((item) => item.customType === "live-context-compaction").at(-1)!.data;
			assert.deepEqual([entry.tokens, entry.source, entry.threshold, entry.window], [52_000, "pi", 49_152, 65_536]);

			// While the model works on it (no accepted edit yet), every request asks, once, and Pi's
			// compaction stays cancelled.
			assert.deepEqual((await threshold(53_000))[0], { cancel: true });
			assert.equal(asked(await request(53_000)).length, 1);
			assert.deepEqual(recorded(), ["pi-compaction", "clm-compact"], "asked once, not recorded again");
			// The model never edits: after the patience (4 requests) Pi's compaction runs.
			for (let index = 0; index < 2; index++) await request(53_000);
			assert.equal((await threshold(53_000))[0], undefined);
			assert.deepEqual(recorded(), ["pi-compaction", "clm-compact", "pi-compaction"]);
			// The model ignores the prompt and the context keeps growing: as soon as the next request
			// would not fit, Pi compacts before sending it, not after a rejected request.
			await emit(harness, "session_compact", { compactionEntry: { id: "c0" }, fromExtension: false });
			await request(40_000);
			assert.deepEqual((await threshold(52_000, 40_000))[0], { cancel: true });
			assert.equal(asked(await request(52_000)).length, 1);
			assert.equal((await threshold(63_000))[0], undefined, "one more turn would pass the window");
			assert.deepEqual(recorded(), ["pi-compaction", "clm-compact", "pi-compaction", "clm-compact", "pi-compaction"]);
			// Pi's compaction ends the request: nothing is left over to arrive later.
			await emit(harness, "session_compact", { compactionEntry: { id: "c1" }, fromExtension: false });
			assert.equal(asked(await request(10_000)).length, 0);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: an edit since the last reply is measured, not Pi's stale size; the request stops once the edit is in", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", piCompactionSettings: PI_COMPACTION });
		harness.ctx.model = { contextWindow: 65_536 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		const reply = (input: number): LiveContextMessage => ({
			role: "assistant", content: [{ type: "text", text: "ok" }], stopReason: "stop", timestamp: 2,
			usage: { input, output: 10, cacheRead: 0, cacheWrite: 0 },
		} as LiveContextMessage);
		const threshold = (piSize: number) => emit(harness, "session_before_compact", {
			reason: "threshold",
			willRetry: false,
			preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: piSize },
			branchEntries: [{ type: "message", message: reply(piSize) }],
		});
		const recorded = () => harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data.kind);
		const request = async (input: number) =>
			(await emit(harness, "context", { messages: [{ role: "user", content: "task", timestamp: 1 }, reply(input)] }))[0].messages as any[];
		const asked = (messages: any[]) => messages.filter((m) => typeof m.content === "string" && /Compact your live context now/.test(m.content));
		const edit = () => harness.commands.get("clm").handler("reset", harness.ctx);
		try {
			// After the final answer of a run: Pi's compaction is cancelled and no run is started;
			// the next user prompt's request carries the prompt.
			await request(50_000);
			assert.deepEqual((await threshold(50_000))[0], { cancel: true });
			await new Promise((resolve) => setTimeout(resolve, 5));
			assert.equal(harness.sentUserMessages.length, 0);
			assert.equal(asked(await request(50_000)).length, 1);

			// The model edits: the request stops at once. Pi still measures the pre-edit reply;
			// pi-clm estimates the edited request (small here) and cancels as a false alarm.
			await edit();
			assert.deepEqual((await threshold(50_500))[0], { cancel: true });
			assert.equal(asked(await request(50_000)).length, 0);
			assert.deepEqual(recorded(), ["clm-compact"]);

			// A reply under the threshold to a request that carried the edit clears the mark, so a
			// later real event asks again.
			await request(20_000);
			await request(50_000);
			assert.deepEqual((await threshold(50_000))[0], { cancel: true });
			assert.equal(asked(await request(50_000)).length, 1);
			assert.deepEqual(recorded(), ["clm-compact", "clm-compact"]);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: Pi's threshold rule is applied to each request, so the model is asked even when Pi skips its event", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", piCompactionSettings: PI_COMPACTION });
		harness.ctx.model = { contextWindow: 65_536 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		const asked = (messages: any[]) => messages.filter((m) => typeof m.content === "string" && /Compact your live context now/.test(m.content));
		const recorded = () => harness.branch.filter((entry) => entry.customType === "live-context-compaction").map((entry) => entry.data);
		const call = (ids: string[], input: number) => ({
			role: "assistant", content: ids.map((id) => ({ type: "toolCall", id, name: "search", arguments: {} })),
			api: "t", provider: "t", model: "t", stopReason: "toolUse", timestamp: 2,
			usage: { input, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: input + 10, cost: { total: 0 } },
		}) as LiveContextMessage;
		const result = (id: string, characters: number) =>
			({ role: "toolResult", toolCallId: id, toolName: "search", content: [{ type: "text", text: "r".repeat(characters) }], isError: false, timestamp: 3 }) as LiveContextMessage;
		try {
			// q120: the last reply reported 36,519; three search results add ~21k tokens. Pi's own
			// rule says compact (57.7k > 49,152), but Pi finds nothing to summarise in the batch and
			// fires no event. The request itself carries the prompt.
			const sent = (await emit(harness, "context", { messages: [
				{ role: "user", content: "question", timestamp: 1 },
				call(["a", "b", "c"], 36_519), result("a", 28_000), result("b", 28_000), result("c", 28_640),
			] }))[0].messages as any[];
			assert.equal(asked(sent).length, 1);
			assert.deepEqual(recorded().map((entry) => [entry.kind, entry.source, entry.threshold]), [["clm-compact", "pi", 49_152]]);
			assert.ok(recorded()[0].tokens > 49_152 && recorded()[0].tokens < 60_000, String(recorded()[0].tokens));
			// Pi's own event, if it does come, finds the request pending and keeps its compaction cancelled.
			const event = await emit(harness, "session_before_compact", {
				reason: "threshold", willRetry: false,
				preparation: { settings: { reserveTokens: 16_384 }, tokensBefore: 57_700 },
				branchEntries: [],
			});
			assert.deepEqual(event[0], { cancel: true });
			assert.equal(recorded().length, 1, "not asked twice");

			// A failed Pi compaction is recorded, always; a cancelled one is not.
			await emit(harness, "session_compact_failed", { type: "session_compact_failed", reason: "threshold", aborted: true, willRetry: false, fromExtension: true });
			await emit(harness, "session_compact_failed", { type: "session_compact_failed", reason: "overflow", aborted: false, willRetry: true, fromExtension: false, errorMessage: "400 maximum context length is 65536 tokens" });
			const failed = recorded().slice(1);
			assert.equal(failed.length, 1);
			assert.deepEqual([failed[0].kind, failed[0].reason, failed[0].willRetry, failed[0].error, failed[0].window], ["pi-compaction-failed", "overflow", true, "400 maximum context length is 65536 tokens", 65_536]);

			// Under Pi's rule nothing happens, and with Pi's compaction disabled neither does pi-clm.
			const quiet = createHarness();
			liveContextExtension(quiet.pi, { editingMode: "clm", piCompactionSettings: { enabled: false, reserveTokens: 16_384 } });
			quiet.ctx.model = { contextWindow: 65_536 };
			quiet.ctx.getSystemPrompt = () => "";
			await emit(quiet, "session_start", { reason: "startup" });
			const quietSent = (await emit(quiet, "context", { messages: [
				{ role: "user", content: "question", timestamp: 1 },
				call(["a"], 36_519), result("a", 84_640),
			] }))[0].messages as any[];
			assert.equal(asked(quietSent).length, 0);
			await emit(quiet, "session_shutdown", {});
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: nativeCompaction=off cancels every automatic compaction but not /compact", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", nativeCompaction: "off" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			assert.deepEqual((await emit(harness, "session_before_compact", { reason: "overflow", willRetry: true }))[0], { cancel: true });
			assert.deepEqual((await emit(harness, "session_before_compact", { reason: "threshold", willRetry: false }))[0], { cancel: true });
			assert.equal((await emit(harness, "session_before_compact", { reason: "manual", willRetry: false }))[0], undefined);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM paper parity: one tool call per turn, size trailer on results, status labels", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 20_000 }, oneToolPerTurn: true, sizeTrailer: true });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "turn_start", {});
			const first = await emit(harness, "tool_call", { toolName: "read", toolCallId: "c1", input: {} });
			assert.equal(first[0], undefined, "first call runs");
			const second = await emit(harness, "tool_call", { toolName: "bash", toolCallId: "c2", input: {} });
			assert.equal(second[0]?.block, true);
			assert.match(second[0].reason, /exactly one tool call per turn; this bash call \(#2 in the turn\)/);
			await emit(harness, "turn_start", {});
			assert.equal((await emit(harness, "tool_call", { toolName: "bash", toolCallId: "c3", input: {} }))[0], undefined, "counter resets per turn");

			await emit(harness, "context", { messages: [{ role: "user", content: "hi", timestamp: 1 }] });
			const patched = await emit(harness, "tool_result", { toolName: "read", toolCallId: "c1", input: {}, content: [{ type: "text", text: "file body" }], isError: false });
			assert.match(patched[0].content[0].text, /^file body\n\[context: ~\d[\d,]* of 20,000 tokens after this result\]$/);
			const empty = await emit(harness, "tool_result", { toolName: "read", toolCallId: "c4", input: {}, content: [], isError: false });
			assert.match(empty[0].content[0].text, /^\[context: ~/);

			const details = await clmSettingsText(harness);
			assert.match(details, /One tool per turn +on/);
			assert.match(details, /Size trailer +on/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM settings: /clm config changes apply now, persist on the branch, survive resume, and reset", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 10_000 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await harness.commands.get("clm").handler("config budget 200k", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /CLM Budget: 200k\./);
			await harness.commands.get("clm").handler("config compaction off", harness.ctx);
			await harness.commands.get("clm").handler("config steering house", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /CLM Steering: house-brief\.md\./);
			const before = await emit(harness, "before_agent_start", { systemPrompt: "base" });
			assert.match(before[0].systemPrompt, /## Context-management guidance \(house-brief\.md\)/, "steering applies without a restart");

			let details = await clmSettingsText(harness);
			assert.match(details, /Budget +200k {2}\(changed\)/);
			assert.match(details, /Pi compaction +off {2}\(changed\)/);
			assert.match(details, /Compact +Pi's automatic compaction off/);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /settings: budget 200k · pi compaction off · steering house-brief\.md/);

			// Stored as a branch-local session entry holding only the differences.
			const saved = harness.branch.filter((entry) => entry.customType === "pi-clm-settings").at(-1);
			assert.equal(saved.data.overrides.budget, 200_000);
			assert.equal(saved.data.overrides.compaction, "off");
			assert.equal("reserve" in saved.data.overrides, false);

			// Setting a value back to its default drops the override.
			await harness.commands.get("clm").handler("config budget 10k", harness.ctx);
			assert.equal("budget" in harness.branch.filter((entry) => entry.customType === "pi-clm-settings").at(-1).data.overrides, false);

			await harness.commands.get("clm").handler("config budget lots", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /expected a number of tokens/);
			await harness.commands.get("clm").handler("config steering /nonexistent/brief.md", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /steering document not loaded/);
			assert.match(await clmSettingsText(harness), /Steering +house-brief\.md/, "a failed change keeps the previous value");
			await harness.commands.get("clm").handler("config colour blue", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Unknown setting "colour"/);
			await harness.commands.get("clm").handler("config cap", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Observation cap: off — Keep at most/);

			const resumed = createHarness([...harness.branch]);
			liveContextExtension(resumed.pi, { editingMode: "clm", budget: { contextBudget: 10_000 } });
			resumed.ctx.model = { contextWindow: 100_000 };
			resumed.ctx.getSystemPrompt = () => "";
			await emit(resumed, "session_start", { reason: "resume" });
			try {
				details = await clmSettingsText(resumed);
				assert.match(details, /Pi compaction +off {2}\(changed\)/, "overrides survive resume");
				assert.match(details, /Budget +10k\n/);
				await resumed.commands.get("clm").handler("config reset", resumed.ctx);
				assert.match(resumed.notifications.at(-1)!, /reset to the defaults/);
				details = await clmSettingsText(resumed);
				assert.doesNotMatch(details, /\(changed\)/);
				const prompt = await emit(resumed, "before_agent_start", { systemPrompt: "base" });
				assert.doesNotMatch(prompt[0].systemPrompt, /Context-management guidance/);
			} finally { await emit(resumed, "session_shutdown", {}); }
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM settings: a change that cannot be saved does not take effect", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 10_000 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		const append = harness.pi.appendEntry.bind(harness.pi);
		let failSettingsSaves = false;
		(harness.pi as any).appendEntry = (customType: string, data: unknown) => {
			if (failSettingsSaves && customType === "pi-clm-settings") throw new Error("disk full");
			append(customType, data);
		};
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await harness.commands.get("clm").handler("config budget 200k", harness.ctx);
			failSettingsSaves = true;
			await harness.commands.get("clm").handler("config compaction off", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Settings unchanged: saving them to the session failed \(disk full\)/);
			await harness.commands.get("clm").handler("config reset", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /Settings unchanged/);
			const details = await clmSettingsText(harness);
			assert.match(details, /Pi compaction +auto\n/, "the unsaved change is not active");
			assert.match(details, /Budget +200k {2}\(changed\)/, "the unsaved reset is not active");
			assert.equal(harness.branch.filter((entry) => entry.customType === "pi-clm-settings").length, 1);

			failSettingsSaves = false;
			await harness.commands.get("clm").handler("config compaction off", harness.ctx);
			assert.match(await clmSettingsText(harness), /Pi compaction +off {2}\(changed\)/, "saving works again");
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM settings: a malformed saved entry is ignored with a warning instead of breaking session start", async () => {
		const harness = createHarness([
			{ type: "custom", id: "s1", parentId: null, timestamp: new Date().toISOString(), customType: "pi-clm-settings", data: { version: 1, overrides: { reminders: "50/75", compaction: "off" } } },
		]);
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 10_000 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "resume" });
		try {
			assert.match(harness.notifications.join("\n"), /pi-clm: ignored invalid saved settings: reminders/);
			await harness.commands.get("clm").handler("path", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /LIVE_CONTEXT\.md$/, "session start finished: the mirror exists");
			const details = await clmSettingsText(harness);
			assert.match(details, /Pi compaction +off {2}\(changed\)/, "the well-formed part still applies");
			assert.match(details, /Reminders +50\/75\/90%\n/);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /⚠ ignored invalid saved settings: reminders/);
			await harness.commands.get("clm").handler("config reminders 75/90", harness.ctx);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.doesNotMatch(harness.notifications.at(-1)!, /ignored/, "saving settings again clears the warning");
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: after /clm reset, status and footer estimate the rebuilt context, not the old projection", async () => {
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "x".repeat(40_000), timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: "done" }], api: "test", provider: "test", model: "test", stopReason: "stop", timestamp: 2, usage: { input: 10_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 10_010, cost: { total: 0 } } } as any,
		];
		const checkpoint = createProjectionCheckpoint({
			revision: 1,
			sourceMessages: raw,
			projectedMessages: [{ role: "user", content: "saved context ".repeat(1_000), timestamp: 1 }],
			beforeEstimate: 10_010,
			afterEstimate: 3_000,
		});
		const harness = createHarness([
			...raw.map((message, index) => ({ type: "message", id: `m${index}`, parentId: index ? "m0" : null, message })),
			{ type: "custom", id: "checkpoint", parentId: "m1", customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint } },
		]);
		harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "resume" });
		try {
			await emit(harness, "context", { messages: raw });
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /next request ~3\.5k of 100k/);
			await harness.commands.get("clm").handler("reset", harness.ctx);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /next request ~10k of 100k/, "the raw context is what goes out now");
			assert.equal(harness.statuses.get("live-context"), "clm 10k / 100k · r2");
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: after a settings change, status and footer still count the system prompt", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 1000 } });
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "s".repeat(8000);
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "context", { messages: [{ role: "user", content: "hi", timestamp: 1 }] });
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /next request ~2k of 1k budget/);
			// The budget change drops the reading; the next-request estimate must not drop to the messages alone.
			await harness.commands.get("clm").handler("config budget 4k", harness.ctx);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /next request ~2k of 4k budget \(50%\)/);
			assert.equal(harness.statuses.get("live-context"), "clm 2k / 4k · r0");
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: prefix-reuse records are off by default: no entries, nothing on the request path", async () => {
		const names = ["PI_CLM_STATS"] as const;
		const saved = process.env.PI_CLM_STATS;
		const drive = async (register: (harness: Harness) => void) => {
			const harness = createHarness();
			harness.ctx.model = { id: "qwen3.6-27b", provider: "vllm", contextWindow: 65_536, maxTokens: 4096 };
			harness.ctx.getSystemPrompt = () => "";
			register(harness);
			await emit(harness, "session_start", { reason: "startup" });
			try {
				await emit(harness, "before_provider_request", { payload: { messages: [{ role: "user", content: "hi" }] } });
				await emit(harness, "message_end", { message: { role: "assistant", content: [], usage: { input: 10, output: 2, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { total: 0 } }, stopReason: "stop", timestamp: 1 } });
				await emit(harness, "session_compact", { compactionEntry: { usage: { input: 5, output: 1 } }, reason: "manual" });
				await emit(harness, "agent_end", { messages: [] });
			} finally { await emit(harness, "session_shutdown", {}); }
			return harness.branch.filter((entry) => entry.customType === "pi-clm-stats" || entry.customType === "pi-clm-flops");
		};
		try {
			delete process.env.PI_CLM_STATS;
			assert.deepEqual(await drive((harness) => liveContextExtension(harness.pi, { editingMode: "clm" })), []);
			assert.deepEqual(await drive((harness) => clmExtension(harness.pi)), [], "PI_CLM_STATS unset");
			process.env.PI_CLM_STATS = "off";
			assert.deepEqual(await drive((harness) => clmExtension(harness.pi)), []);
			// Off registers no accounting handler at all.
			const off = createHarness();
			const on = createHarness();
			liveContextExtension(off.pi, { editingMode: "clm" });
			liveContextExtension(on.pi, { editingMode: "clm", stats: true });
			for (const name of ["before_provider_request", "message_end"]) {
				assert.equal((on.handlers.get(name)?.length ?? 0) - (off.handlers.get(name)?.length ?? 0), 1, name);
			}
			for (const name of ["session_compact", "session_compact_failed", "agent_end", "session_shutdown"]) {
				assert.equal(on.handlers.get(name)?.length ?? 0, off.handlers.get(name)?.length ?? 0, name);
			}
			process.env.PI_CLM_STATS = "on";
			const entries = await drive((harness) => clmExtension(harness.pi));
			assert.deepEqual(entries.map((entry) => entry.data), [{ v: 2, kind: "request", replyAt: 1, latencyMs: entries[0]!.data.latencyMs, reusedTokens: 0, reusedUnits: 0, prefixOf: null, newUnits: entries[0]!.data.newUnits }]);
			assert.equal(typeof entries[0]!.data.latencyMs, "number");
		} finally {
			for (const name of names) {
				if (saved === undefined) delete process.env[name];
				else process.env[name] = saved;
			}
		}
	});

	test("CLM: with stats on, one entry per model reply with the reused prefix; payloads and model-visible output unchanged", async () => {
		const make = (withStats: boolean) => {
			const harness = createHarness();
			harness.ctx.model = { id: "qwen3.6-27b", provider: "vllm", contextWindow: 65_536, maxTokens: 4096 };
			harness.ctx.getSystemPrompt = () => "system";
			liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 3000, reserve: 500 }, stats: withStats });
			return harness;
		};
		const withStats = make(true);
		const without = make(false);
		const big = (id: string) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: "z".repeat(8000) }], isError: false, timestamp: 3 });
		const raw: any[] = [
			{ role: "user", content: "read all", timestamp: 1 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "read", arguments: {} }, { type: "toolCall", id: "c2", name: "read", arguments: {} }], api: "t", provider: "t", model: "t", usage: { cost: { total: 0 } }, stopReason: "toolUse", timestamp: 2 },
			big("c1"), big("c2"),
		];
		const visible: Record<string, string[]> = { withStats: [], without: [] };
		const mirrorDirectory = async (harness: Harness) => {
			await harness.commands.get("clm").handler("path", harness.ctx);
			return harness.notifications.at(-1)!.replace(/\/[^/]*$/, "");
		};
		const step = async (name: string, event: any) => {
			for (const [key, harness] of [["withStats", withStats], ["without", without]] as const) {
				const payloadBefore = event.payload ? JSON.stringify(event.payload) : undefined;
				const copy = structuredClone(event);
				const results = await emit(harness, name, copy);
				if (name === "before_provider_request") {
					assert.ok(results.every((value) => value === undefined), "the payload is never replaced");
					assert.equal(JSON.stringify(copy.payload), payloadBefore, "the payload is never mutated");
				}
				const directory = await mirrorDirectory(harness);
				visible[key]!.push(JSON.stringify(results.filter((value) => value !== undefined)).replaceAll(directory, "<mirror>").replace(/"timestamp":\d+/g, "\"timestamp\":0"));
			}
		};
		const payload = (messages: any[]) => ({ model: "qwen3.6-27b", messages, max_tokens: 4096 });
		const reply = (input: number, cacheRead: number | undefined, output: number) => ({
			type: "message_end",
			message: { role: "assistant", content: [], usage: { input, output, ...(cacheRead === undefined ? {} : { cacheRead }), cacheWrite: 0, totalTokens: 0, cost: { total: 0 } }, stopReason: "toolUse", timestamp: 1 },
		});
		await emit(withStats, "session_start", { reason: "startup" });
		await emit(without, "session_start", { reason: "startup" });
		const entries = () => withStats.branch.filter((entry) => entry.customType === "pi-clm-stats").map((entry) => entry.data);
		try {
			await step("before_agent_start", { systemPrompt: "base" });
			await step("context", { messages: raw });
			await step("before_provider_request", { payload: payload(raw) });
			assert.deepEqual(entries(), [], "nothing before the response");
			await step("message_end", reply(2000, 0, 50));
			const first = entries()[0];
			assert.deepEqual([first.v, first.kind, first.replyAt, first.reusedTokens, first.prefixOf], [2, "request", 1, 0, null]);
			assert.equal(typeof first.latencyMs, "number");
			for (const absent of ["promptTokens", "outputTokens", "cachedTokens", "sentAt", "model", "reminders", "flops"]) assert.equal(absent in first, false, absent);

			const raw2 = [...raw, { role: "assistant", content: [{ type: "text", text: "done" }], api: "t", provider: "t", model: "t", usage: { cost: { total: 0 } }, stopReason: "stop", timestamp: 4 }];
			await step("context", { messages: raw2 });
			await step("before_provider_request", { payload: payload(raw2) });
			await step("message_end", reply(2100, undefined, 20)); // no cache count reported
			await step("before_provider_request", { payload: payload(raw2) });
			await step("message_end", reply(0, 0, 0)); // failed: no usage
			const compactionEntry = { type: "compaction", id: "compaction-1", parentId: null, timestamp: new Date(5).toISOString(), summary: "s", firstKeptEntryId: "x", tokensBefore: 9000, usage: { input: 4000, output: 300, cacheRead: 1000, cacheWrite: 0, totalTokens: 0 } };
			await step("session_compact", { type: "session_compact", compactionEntry, fromExtension: false, reason: "threshold", willRetry: false });
			// A cancelled compaction is not a failure; a refused summary request is.
			await step("session_compact_failed", { type: "session_compact_failed", reason: "threshold", aborted: true, willRetry: false, fromExtension: true });
			await step("session_compact_failed", { type: "session_compact_failed", reason: "overflow", aborted: false, willRetry: true, fromExtension: false, errorMessage: "400 maximum context length is 65536 tokens" });
			await step("agent_end", { messages: [] });
			assert.deepEqual(visible.withStats, visible.without, "model-visible output is identical with and without accounting");
			const all = entries();
			assert.deepEqual(all.map((entry) => entry.kind), ["request", "request", "no-usage"], "compactions and run ends are not recorded");
			assert.deepEqual([all[1].reusedTokens, all[1].prefixOf], [2000, 1]);
			assert.equal(without.branch.some((entry) => entry.customType === "pi-clm-stats"), false);
		} finally {
			await emit(withStats, "session_shutdown", {});
			await emit(without, "session_shutdown", {});
		}
		assert.equal(entries().length, 3, "nothing at shutdown");
	});

	test("CLM: prefix-reuse records resume from the branch: the trie continues and nothing is recorded twice", async () => {
		const first = createHarness();
		first.ctx.model = { id: "qwen3.6-27b", contextWindow: 65_536, maxTokens: 4096 };
		first.ctx.getSystemPrompt = () => "";
		liveContextExtension(first.pi, { editingMode: "clm", stats: true });
		const user = { role: "user", content: "question" };
		const call = { role: "assistant", content: "searching" };
		const toolResult = { role: "tool", content: "result" };
		const ask = async (harness: Harness, messages: unknown[], input: number, cacheRead: number) => {
			await emit(harness, "before_provider_request", { payload: { messages, tools: [{ name: "search" }] } });
			await emit(harness, "message_end", { message: { role: "assistant", content: [], usage: { input, output: 5, cacheRead, cacheWrite: 0, totalTokens: 0, cost: { total: 0 } }, stopReason: "stop", timestamp: 1 } });
		};
		await emit(first, "session_start", { reason: "startup" });
		await ask(first, [user], 1000, 0);
		await ask(first, [user, call, toolResult], 300, 1000);
		await emit(first, "agent_end", { messages: [] });
		await emit(first, "session_shutdown", {});
		const recorded = first.branch.filter((entry) => entry.customType === "pi-clm-stats").length;
		assert.equal(recorded, 2);

		const resumed = createHarness([...first.branch]);
		resumed.ctx.model = first.ctx.model;
		resumed.ctx.getSystemPrompt = () => "";
		liveContextExtension(resumed.pi, { editingMode: "clm", stats: true });
		await emit(resumed, "session_start", { reason: "resume" });
		assert.equal(resumed.branch.filter((entry) => entry.customType === "pi-clm-stats").length, recorded, "restore appends nothing");
		try {
			await ask(resumed, [user, call, toolResult, { role: "assistant", content: "done" }], 100, 1300);
			const third = resumed.branch.filter((entry) => entry.customType === "pi-clm-stats").at(-1)!.data;
			assert.deepEqual([third.kind, third.reusedTokens, third.reusedUnits, third.prefixOf], ["request", 1300, 4, 2]);
		} finally { await emit(resumed, "session_shutdown", {}); }
	});

	test("CLM: /clm-compact sends a fixed prompt asking the model to compact its own context", async (t) => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 100_000 } });
		harness.ctx.model = { contextWindow: 200_000 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const compact = (args: string) => harness.commands.get("clm-compact").handler(args, harness.ctx);
			assert.ok(harness.commands.has("clm-compact"), "a top-level command, so completion lists it beside Pi's /compact");
			await compact("");
			assert.match(harness.notifications.at(-1)!, /Nothing to compact yet/);
			assert.equal(harness.sentUserMessages.length, 0);

			await emit(harness, "context", { messages: [{ role: "user", content: "x".repeat(40_000), timestamp: 1 }] });
			await harness.commands.get("clm").handler("path", harness.ctx);
			const mirror = harness.notifications.at(-1)!;
			await compact("");
			const sent = harness.sentUserMessages.at(-1)!;
			assert.equal(sent.options, undefined, "idle: sent now");
			const prompt = String(sent.content);
			assert.match(prompt, /^Compact your live context now\./);
			assert.ok(prompt.includes(`about 10k tokens (budget 100k). Your context is mirrored at \`${mirror}\``), prompt);
			assert.doesNotMatch(prompt, /\{\{|Also:/);
			assert.match(harness.notifications.at(-1)!, /Asked the model to compact its context \(now about 10k tokens\)/);

			await compact("keep the PR numbers");
			assert.match(String(harness.sentUserMessages.at(-1)!.content), /\n\nAlso: keep the PR numbers\n\n/);

			// Busy: say so, wait for the run to finish, then send.
			harness.ctx.isIdle = () => false;
			harness.ctx.waitForIdle = async () => { harness.ctx.isIdle = () => true; };
			await compact("");
			assert.match(harness.notifications.at(-2)!, /when the current run finishes/);
			assert.equal(harness.sentUserMessages.length, 3);
			assert.equal(harness.sentUserMessages.at(-1)!.options, undefined);

			// A custom template replaces the prompt; a file that cannot be read is rejected when it is set.
			const directory = await mkdtemp(join(tmpdir(), "clm-compact-"));
			t.after(() => rm(directory, { recursive: true, force: true }));
			const template = join(directory, "compact.md");
			await writeFile(template, "Shrink {{mirror}} ({{current}}). {{instructions}}");
			await harness.commands.get("clm").handler(`config compact-prompt ${template}`, harness.ctx);
			assert.match(harness.notifications.at(-1)!, /CLM Compact prompt: compact\.md\./);
			await harness.commands.get("clm").handler("config compact-prompt /nonexistent/compact.md", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /compact prompt not loaded/);
			await compact("tidy up");
			assert.equal(String(harness.sentUserMessages.at(-1)!.content), `Shrink ${mirror} (10k). Also: tidy up`);

			await harness.commands.get("clm").handler("off", harness.ctx);
			await compact("");
			assert.match(harness.notifications.at(-1)!, /CLM is off/);
			assert.equal(harness.sentUserMessages.length, 4);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: /clm-compact estimates a resumed context whose last usage predates its checkpoint", async () => {
		const raw: LiveContextMessage[] = [
			{ role: "user", content: "x".repeat(40_000), timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: "done" }], api: "test", provider: "test", model: "test", stopReason: "stop", timestamp: 2, usage: { input: 10_000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 10_010, cost: { total: 0 } } } as any,
		];
		const checkpoint = createProjectionCheckpoint({
			revision: 1,
			sourceMessages: raw,
			projectedMessages: [{ role: "user", content: "saved context ".repeat(1_000), timestamp: 1 }],
			beforeEstimate: 10_010,
			afterEstimate: 3_000,
		});
		const harness = createHarness([
			...raw.map((message, index) => ({ type: "message", id: `m${index}`, parentId: index ? "m0" : null, message })),
			{ type: "custom", id: "checkpoint", parentId: "m1", customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint } },
		]);
		harness.ctx.sessionManager.getLeafId = () => "checkpoint";
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "resume" });
		try {
			await harness.commands.get("clm-compact").handler("", harness.ctx);
			assert.equal(harness.sentUserMessages.length, 1, "a nonempty restored context is compacted");
			assert.match(String(harness.sentUserMessages[0]!.content), /about 3\.5k tokens/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: a waiting /clm-compact is dropped if the context changes, and a second one is refused", async () => {
		const harness = createHarness();
		harness.ctx.model = { contextWindow: 100_000 };
		harness.ctx.getSystemPrompt = () => "";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "context", { messages: [{ role: "user", content: "original branch", timestamp: 1 }] });
			let release!: () => void;
			harness.ctx.isIdle = () => false;
			harness.ctx.waitForIdle = () => new Promise<void>((resolve) => { release = resolve; });

			// A branch switch while waiting: nothing is sent into the new branch.
			const stale = harness.commands.get("clm-compact").handler("keep original branch facts", harness.ctx);
			await emit(harness, "session_tree", {});
			await emit(harness, "context", { messages: [{ role: "user", content: "different branch", timestamp: 2 }] });
			harness.ctx.isIdle = () => true;
			release();
			await stale;
			assert.equal(harness.sentUserMessages.length, 0);
			assert.match(harness.notifications.at(-1)!, /live context changed while \/clm-compact was waiting/);

			// Two while one run is busy: Pi still reports idle for a moment after the first send, so a
			// second send would throw "Agent is already processing a prompt"; it is refused instead.
			let processing = false;
			(harness.pi as any).sendUserMessage = (content: unknown, options?: { deliverAs?: string }) => {
				if (processing && !options?.deliverAs) throw new Error("Agent is already processing a prompt");
				processing = true;
				harness.sentUserMessages.push({ content, options });
			};
			harness.ctx.isIdle = () => false;
			harness.ctx.waitForIdle = () => new Promise<void>((resolve) => { release = resolve; });
			const first = harness.commands.get("clm-compact").handler("", harness.ctx);
			await harness.commands.get("clm-compact").handler("", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /already waiting for the current run/);
			harness.ctx.isIdle = () => true;
			release();
			await first;
			assert.equal(harness.sentUserMessages.length, 1);

			// A send Pi refuses anyway is reported, not thrown.
			harness.ctx.waitForIdle = async () => {};
			await harness.commands.get("clm-compact").handler("", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /\/clm-compact was not sent: Agent is already processing a prompt/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM: PI_CLM_COMPACT_PROMPT sets the default compact prompt", async () => {
		const saved = process.env.PI_CLM_COMPACT_PROMPT;
		try {
			for (const [value, shown] of [["/somewhere/team-compact.md", "team-compact.md"], ["default", "default"], ["none", "default"]] as const) {
				process.env.PI_CLM_COMPACT_PROMPT = value;
				const harness = createHarness();
				clmExtension(harness.pi);
				await emit(harness, "session_start", { reason: "startup" });
				try {
					assert.match(await clmSettingsText(harness), new RegExp(`Compact prompt +${shown.replace(".", "\\.")}\\n`), value);
				} finally { await emit(harness, "session_shutdown", {}); }
			}
		} finally {
			if (saved === undefined) delete process.env.PI_CLM_COMPACT_PROMPT;
			else process.env.PI_CLM_COMPACT_PROMPT = saved;
		}
	});

	test("CLM: the settings file sets the defaults, and session changes and reset are measured against them", async () => {
		const settingsFile = join(TEST_AGENT_DIR, "pi-clm", "settings.json");
		await mkdir(join(TEST_AGENT_DIR, "pi-clm"), { recursive: true });
		await writeFile(settingsFile, JSON.stringify({ budget: "200k", reminders: "off", cap: "10k" }));
		const harness = createHarness();
		try {
			clmExtension(harness.pi);
			await emit(harness, "session_start", { reason: "startup" });
			let details = await clmSettingsText(harness);
			assert.match(details, /Budget +200k\n/);
			assert.match(details, /Reminders +off\n/);
			assert.match(details, /Observation cap +10k chars\n/);

			await harness.commands.get("clm").handler("config budget 50k", harness.ctx);
			assert.match(await clmSettingsText(harness), /Budget +50k {2}\(changed\)/);
			await harness.commands.get("clm").handler("config reset", harness.ctx);
			details = await clmSettingsText(harness);
			assert.match(details, /Budget +200k\n/, "reset returns to the file's default");
			assert.match(details, /Records +prefix reuse off \(read-only/, "the recording option is shown, not offered as a choice");
			assert.equal(JSON.parse(await readFile(settingsFile, "utf8")).budget, "200k", "the file is never written");

			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.doesNotMatch(harness.notifications.join("\n"), /settings file/, "a file used in full is not mentioned");
		} finally {
			await rm(settingsFile, { force: true });
			await emit(harness, "session_shutdown", {});
		}
	});

	test("CLM: a mistake in the settings file is skipped and reported at session start and in the status", async () => {
		const settingsFile = join(TEST_AGENT_DIR, "pi-clm", "settings.json");
		await mkdir(join(TEST_AGENT_DIR, "pi-clm"), { recursive: true });
		const harness = createHarness();
		try {
			await writeFile(settingsFile, JSON.stringify({ budgte: "200k", cap: "10k" }));
			clmExtension(harness.pi);
			await emit(harness, "session_start", { reason: "startup" });
			const atStart = harness.notifications.find((message) => message.startsWith("pi-clm: settings file"));
			assert.match(atStart ?? "", /settings\.json\): ignored unknown setting "budgte"\. Settings: budget, /);
			const details = await clmSettingsText(harness);
			assert.match(details, /Observation cap +10k chars\n/, "the rest of the file applies");
			assert.match(details, /Budget +model window\n/);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /⚠ settings file .*unknown setting "budgte"/);
			// A session change does not clear it: the file is still wrong.
			await harness.commands.get("clm").handler("config reserve 4k", harness.ctx);
			await harness.commands.get("clm").handler("status", harness.ctx);
			assert.match(harness.notifications.at(-1)!, /⚠ settings file /);

			await writeFile(settingsFile, "{ not json");
			const broken = createHarness();
			clmExtension(broken.pi);
			await emit(broken, "session_start", { reason: "startup" });
			try {
				assert.ok(broken.notifications.some((message) => /^pi-clm: settings file ignored .*not valid JSON/.test(message)));
				assert.match(await clmSettingsText(broken), /Observation cap +off\n/);
			} finally { await emit(broken, "session_shutdown", {}); }
		} finally {
			await rm(settingsFile, { force: true });
			await emit(harness, "session_shutdown", {});
		}
	});

	test("CLM without parity switches leaves tool calls and results alone", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "turn_start", {});
			await emit(harness, "tool_call", { toolName: "read", toolCallId: "c1", input: {} });
			assert.equal((await emit(harness, "tool_call", { toolName: "read", toolCallId: "c2", input: {} }))[0], undefined);
			assert.equal((await emit(harness, "tool_result", { toolName: "read", toolCallId: "c1", input: {}, content: [{ type: "text", text: "x" }], isError: false }))[0], undefined);
			const details = await clmSettingsText(harness);
			assert.match(details, /One tool per turn +off/);
			assert.match(details, /Size trailer +off/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
	test("CLM: lifts Pi's raw-history max_tokens clamp using the effective estimate", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", budget: { contextBudget: 30_000 } });
		harness.ctx.model = { contextWindow: 32_768, maxTokens: 4096 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			// No reading yet → leave the payload alone.
			assert.equal((await emit(harness, "before_provider_request", { payload: { max_tokens: 1 } }))[0], undefined);
			await emit(harness, "context", { messages: [{ role: "user", content: "small effective context", timestamp: 1 }] });
			// Pi clamped to 1 based on a large raw transcript; effective is tiny → lift to model max.
			const lifted = await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1 } });
			assert.deepEqual(lifted[0], { model: "m", max_tokens: 4096 });
			const responses = await emit(harness, "before_provider_request", { payload: { max_output_tokens: 1 } });
			assert.deepEqual(responses[0], { max_output_tokens: 4096 });
			// Already generous → untouched.
			assert.equal((await emit(harness, "before_provider_request", { payload: { max_tokens: 4096 } }))[0], undefined);
			// Non-numeric or absent fields → untouched.
			assert.equal((await emit(harness, "before_provider_request", { payload: { temperature: 0 } }))[0], undefined);
			if (HAS_CACHE_WARMING) {
				// Cache-warming replays of the previous real prompt stay untouched across warm,
				// overridden stop->warm, nested warm payloads, and overlapping new real turns.
				const turn1Messages = [{ role: "user", content: "small effective context" }];
				const turn2Messages = [...turn1Messages, { role: "user", content: "second turn" }];
				assert.deepEqual(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: turn1Messages } }))[0],
					{ model: "m", max_tokens: 4096, messages: turn1Messages },
				);
				await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "warm" });
				assert.equal((await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: turn1Messages } }))[0], undefined);
				assert.equal((await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: turn1Messages } }))[0], undefined, "nested/second warm payload stays 1");
				// Direction A: old warm decision firing `stop` AFTER turn 2's context still lets turn 2 lift to 4096!
				await emit(harness, "context", { messages: [{ role: "user", content: "small effective context", timestamp: 1 }, { role: "user", content: "second turn", timestamp: 2 }] });
				await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "stop" });
				assert.deepEqual(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: turn2Messages } }))[0],
					{ model: "m", max_tokens: 4096, messages: turn2Messages },
					"new turn lifts even if old warm fired stop after context",
				);
				// Direction B: overlapping old warm replay of turn 1 arriving AFTER turn 2's context STILL stays at 1!
				assert.equal(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: turn1Messages } }))[0],
					undefined,
					"overlapping older warm replay stays 1 even after newer context ran",
				);
				// OpenAI Responses normalizes warm maxTokens: 1 -> max_output_tokens: 16; warm replay must stay 16!
				const responsesInput = [{ role: "user", content: "responses turn 1" }];
				assert.deepEqual(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_output_tokens: 16, input: responsesInput } }))[0],
					{ model: "m", max_output_tokens: 4096, input: responsesInput },
					"real Responses request clamped to 16 lifts to 4096",
				);
				await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "warm" });
				assert.equal(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_output_tokens: 16, input: responsesInput } }))[0],
					undefined,
					"OpenAI Responses warm replay normalized to max_output_tokens: 16 stays 16",
				);
				// Even if the same context runs again while an older warm is still in flight, the
				// in-flight warm replay MUST NOT be amplified from 1 -> 4096.
				const retryConv: LiveContextMessage[] = [{ role: "user", content: "overlap same context", timestamp: 99 }];
				const retryMsgs = [{ role: "user", content: "overlap same context" }];
				await emit(harness, "context", { messages: retryConv });
				assert.deepEqual(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: retryMsgs } }))[0],
					{ model: "m", max_tokens: 4096, messages: retryMsgs },
				);
				await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "warm" });
				await emit(harness, "context", { messages: retryConv });
				assert.equal(
					(await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: retryMsgs } }))[0],
					undefined,
					"in-flight warm replay arriving after same-context transform stays at 1 (never amplified to 4096)",
				);
			}
			// Disabled → untouched.
			await harness.commands.get("clm").handler("off", harness.ctx);
			assert.equal((await emit(harness, "before_provider_request", { payload: { max_tokens: 1 } }))[0], undefined);
		} finally { await emit(harness, "session_shutdown", {}); }
	});

	test("CLM stats: cache_warming_decision skips StatsRecorder even for overridden stop->warm and non-max_tokens payloads", { skip: !HAS_CACHE_WARMING }, async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm", stats: true, budget: { contextBudget: 30_000 } });
		harness.ctx.model = { contextWindow: 32_768, maxTokens: 4096 };
		harness.ctx.getSystemPrompt = () => "";
		await emit(harness, "session_start", { reason: "startup" });
		try {
			await emit(harness, "context", { messages: [{ role: "user", content: "hi", timestamp: 1 }] });
			await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 4096, messages: [{ role: "user", content: "hi" }] } });
			await emit(harness, "message_end", { message: { role: "assistant", usage: { input: 100, cacheRead: 0, cacheWrite: 0 }, timestamp: 2 } });
			// Simulate stop->warm override replaying request 1's exact prompt (both standard and pi-messages shapes).
			await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "stop" });
			await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 1, messages: [{ role: "user", content: "hi" }] } });
			// Also verify pi-messages shape (`context` + `options.maxTokens: 1`) and Google Interactions
			// (`generation_config.max_output_tokens: 1`) do not pollute StatsRecorder.
			await emit(harness, "before_provider_request", { payload: { model: "m", context: { systemPrompt: "s", messages: [{ role: "user", content: "pi-msg" }] }, options: { maxTokens: 4096 } } });
			await emit(harness, "message_end", { message: { role: "assistant", usage: { input: 80, cacheRead: 0, cacheWrite: 0 }, timestamp: 2 } });
			await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "stop" });
			await emit(harness, "before_provider_request", { payload: { model: "m", context: { systemPrompt: "s", messages: [{ role: "user", content: "pi-msg" }] }, options: { maxTokens: 1 } } });
			await emit(harness, "before_provider_request", { payload: { model: "g", system_instruction: "A", input: [{ role: "user", content: "g-int" }], generation_config: { max_output_tokens: 4096 } } });
			await emit(harness, "message_end", { message: { role: "assistant", usage: { input: 90, cacheRead: 0, cacheWrite: 0 }, timestamp: 3 } });
			await emit(harness, "cache_warming_decision", { type: "cache_warming_decision", action: "warm" });
			await emit(harness, "before_provider_request", { payload: { model: "g", system_instruction: "A", input: [{ role: "user", content: "g-int" }], generation_config: { max_output_tokens: 1 } } });
			// Changing system_instruction ("A" -> "B") produces a distinct prompt fingerprint, so it is a real request, not a warm replay.
			await emit(harness, "before_provider_request", { payload: { model: "g", system_instruction: "B", input: [{ role: "user", content: "g-int" }], generation_config: { max_output_tokens: 1 } } });
			await emit(harness, "message_end", { message: { role: "assistant", usage: { input: 95, cacheRead: 0, cacheWrite: 0 }, timestamp: 4 } });
			// Next real request must still match request 1's prefix (`hi`) and NOT be polluted by warm replays.
			await emit(harness, "context", { messages: [{ role: "user", content: "hi", timestamp: 1 }, { role: "user", content: "next", timestamp: 5 }] });
			await emit(harness, "before_provider_request", { payload: { model: "m", max_tokens: 4096, messages: [{ role: "user", content: "hi" }, { role: "user", content: "next" }] } });
			await emit(harness, "message_end", { message: { role: "assistant", usage: { input: 150, cacheRead: 0, cacheWrite: 0 }, timestamp: 6 } });
			const statsEntries = harness.branch.filter((entry) => entry.customType === "pi-clm-stats").map((entry) => entry.data);
			assert.equal(statsEntries.length, 5);
			assert.equal(statsEntries[3].kind, "request", "Google Interactions with changed system_instruction recorded as real request");
			assert.equal(statsEntries[4].reusedUnits, 1);
			assert.equal(statsEntries[4].reusedTokens, 100);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
});

describe("native prompt sections", () => {
	for (const editingMode of ["clm", "conservative"] as const) {
		test(`${editingMode}: contributes its section without forcing a prompt snapshot`, async () => {
			const harness = createHarness();
			liveContextExtension(harness.pi, { editingMode });
			await emit(harness, "session_start", { reason: "startup" });
			try {
				const sections: Record<string, string> = { third_party: "Keep sibling guidance" };
				const event = { systemPrompt: "base prompt", systemPromptOptions: { sections } };
				const result = await emit(harness, "before_agent_start", event);
				assert.equal(result[0], undefined);
				assert.equal(event.systemPrompt, "base prompt");
				assert.equal(sections.third_party, "Keep sibling guidance");
				assert.match(sections.live_context_management, /mirrored at `[^`]+`/);
				assert.doesNotMatch(sections.live_context_management, /base prompt/);
				sections.later_extension = "Later contributions must remain composable";
				assert.equal(event.systemPromptOptions.sections.later_extension, "Later contributions must remain composable");
			} finally { await emit(harness, "session_shutdown", {}); }
		});
	}

	test("does not clear another extension's intentional forced prompt", async () => {
		const harness = createHarness();
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "startup" });
		try {
			const sections: Record<string, string> = {};
			const options = { sections, forceSystemPrompt: "INTENTIONAL_OVERRIDE", selectedTools: ["read"] };
			const result = await emit(harness, "before_agent_start", {
				systemPrompt: "INTENTIONAL_OVERRIDE", systemPromptOptions: options,
			});
			assert.equal(result[0], undefined);
			assert.equal(options.forceSystemPrompt, "INTENTIONAL_OVERRIDE");
			assert.deepEqual(options.selectedTools, ["read"]);
			assert.match(sections.live_context_management, /Editable context/);
		} finally { await emit(harness, "session_shutdown", {}); }
	});
});

describe("restored native snapshots", () => {
	test("ignores Pi-owned system messages when validating a resumed conversation checkpoint", async () => {
		const raw = rawConversation();
		const projected: LiveContextMessage[] = [
			raw[0],
			{ role: "custom", customType: "live-context-projection", content: "PROJECTED_NOTES_MARKER",
				display: false, timestamp: 3 },
		];
		const checkpoint = createProjectionCheckpoint({
			revision: 1, sourceMessages: raw, projectedMessages: projected,
			beforeEstimate: 1200, afterEstimate: 30, estimateUnit: "tokens",
		});
		const harness = createHarness([
			{ type: "message", id: "system-1", parentId: null,
				message: { role: "system", content: "Native prompt and tool state", timestamp: 0 } },
			{ type: "message", id: "m1", parentId: "system-1", message: raw[0] },
			{ type: "message", id: "m2", parentId: "m1", message: raw[1] },
			{ type: "custom", id: "saved", parentId: "m2", customType: LIVE_CONTEXT_STATE,
				data: { version: 1, enabled: true, revision: 1, checkpoint } },
		]);
		harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
		harness.ctx.mode = "rpc";
		liveContextExtension(harness.pi, { editingMode: "clm" });
		await emit(harness, "session_start", { reason: "resume" });
		try {
			await harness.commands.get("clm").handler("input", harness.ctx);
			const input = harness.notifications.at(-1)!;
			assert.match(input, /current input \(2 messages\)/);
			assert.match(input, /PROJECTED_NOTES_MARKER/);
			assert.doesNotMatch(input, /Old investigation/);
			assert.equal(harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).length, 1,
				"viewing a restored snapshot must not reset or rewrite the saved checkpoint");
		} finally { await emit(harness, "session_shutdown", {}); }
	});
});

type ClmSessionOptions = {
	branch?: any[];
	config?: Parameters<typeof liveContextExtension>[1];
	reason?: "startup" | "resume";
	model?: any;
	mode?: string;
	emptySystemPrompt?: boolean;
	leafToEnd?: boolean;
};

async function withClmSession<T>(opts: ClmSessionOptions, fn: (harness: Harness) => Promise<T>): Promise<T> {
	const harness = createHarness(opts.branch);
	if (opts.mode) harness.ctx.mode = opts.mode;
	if (opts.model) harness.ctx.model = opts.model;
	if (opts.emptySystemPrompt) harness.ctx.getSystemPrompt = () => "";
	if (opts.leafToEnd) harness.ctx.sessionManager.getLeafId = () => harness.branch.at(-1)?.id ?? null;
	liveContextExtension(harness.pi, { editingMode: "clm", ...opts.config });
	await emit(harness, "session_start", { reason: opts.reason ?? "startup" });
	try {
		return await fn(harness);
	} finally {
		await emit(harness, "session_shutdown", {});
	}
}

async function mirrorPathOf(harness: Harness, systemPrompt = "base"): Promise<string> {
	const before = await emit(harness, "before_agent_start", { systemPrompt, systemPromptOptions: {} });
	return String(before[0].systemPrompt).match(/mirrored at `([^`]+)`/)![1];
}

async function contextMessages(
	harness: Harness,
	messages: LiveContextMessage[],
	event: "context" | "context_with_system" = "context",
): Promise<LiveContextMessage[]> {
	const payload = event === "context_with_system" ? { type: "context_with_system", messages } : { messages };
	return ((await emit(harness, event, payload))[0]?.messages ?? messages) as LiveContextMessage[];
}

async function runTwoPhaseContext(
	harness: Harness,
	sys0: LiveContextMessage,
	conv: LiveContextMessage[],
	laterTransform: (messages: LiveContextMessage[]) => LiveContextMessage[],
	callCtx: any = Object.create(harness.ctx),
): Promise<LiveContextMessage[]> {
	const input = structuredClone(conv);
	const phase1 = await harness.handlers.get("context")![0]!({ type: "context", messages: input }, callCtx);
	const afterLater = laterTransform((phase1?.messages ?? input) as LiveContextMessage[]);
	const phase2 = await harness.handlers.get("context_with_system")![0]!({
		type: "context_with_system",
		messages: [sys0, ...afterLater],
	}, callCtx);
	return (phase2?.messages ?? [sys0, ...afterLater]) as LiveContextMessage[];
}

function annotationEntry(opts: {
	id: string;
	parentId: string | null;
	annotId: string;
	entryId: string;
	source?: LiveContextMessage;
	contentHash?: string;
	role?: string;
	title: string;
	retention: "pin" | "continuity";
	createdAt?: string;
	revision?: number;
}) {
	const createdAt = opts.createdAt ?? "2026-08-30T00:10:00.000Z";
	return {
		type: "custom",
		id: opts.id,
		parentId: opts.parentId,
		timestamp: createdAt,
		customType: LIVE_CONTEXT_ANNOTATION,
		data: {
			version: 1,
			id: opts.annotId,
			source: {
				sessionId: "extension-test-session",
				entryId: opts.entryId,
				revision: opts.revision ?? 0,
				contentHash: opts.contentHash ?? sourceContentHash(opts.source!),
				role: opts.role ?? opts.source?.role ?? "user",
			},
			title: opts.title,
			reason: "test",
			futureAction: "keep",
			retention: opts.retention,
			createdAt,
		},
	};
}

function createRebaseFixture(at: (seconds: number) => number) {
	const u0: LiveContextMessage = { role: "user", content: "start", timestamp: at(1) };
	const a0: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "old" }], stopReason: "stop", timestamp: at(2) };
	const failure: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "err" }], stopReason: "error", timestamp: at(11) };
	const u1: LiveContextMessage = { role: "user", content: "please compact", timestamp: at(100) };
	const editCall: LiveContextMessage = {
		role: "assistant",
		content: [{ type: "toolCall", id: "e1", name: "edit", arguments: {} }],
		stopReason: "toolUse",
		timestamp: at(101),
	};
	const editRes: LiveContextMessage = {
		role: "toolResult", toolCallId: "e1", toolName: "edit",
		content: [{ type: "text", text: "done" }], isError: false, timestamp: at(102),
	};
	const checkpoint = createProjectionCheckpoint({
		revision: 1,
		sourceMessages: [u0, a0, u1],
		projectedMessages: [u0, { role: "custom", customType: "notes", content: "SUMMARY", timestamp: at(2) }],
		beforeEstimate: 300, afterEstimate: 30, estimateUnit: "tokens",
		createdAt: new Date(at(103)).toISOString(),
		editTrace: { version: 1, sourceRevision: 0, sourceMessageCount: 3, outputMessageCount: 2, sources: [], additions: [] },
	});
	const stateEntry = {
		type: "custom", id: "st-1", parentId: null, customType: LIVE_CONTEXT_STATE,
		data: { version: 1, enabled: true, revision: 1, checkpoint },
	};
	return { u0, a0, failure, u1, editCall, editRes, checkpoint, stateEntry };
}

describe("context_with_system cache preservation", { skip: !HAS_CONTEXT_WITH_SYSTEM }, () => {
	test("registers read-only context observer and context_with_system transformer on Pi >= 0.87.0, returning undefined when unchanged", async () => {
		await withClmSession({}, async (harness) => {
			assert.equal(harness.handlers.get("context")?.length ?? 0, 1);
			assert.equal(harness.handlers.get("context_with_system")?.length ?? 0, 1);
			const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, timestamp: 0 };
			const sysDelta: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "web_search", description: "s", parameters: {} }], timestamp: 2 };
			const user1: LiveContextMessage = { role: "user", content: "hello", timestamp: 1 };
			const observerRes = await harness.handlers.get("context")![0]!({ type: "context", messages: [user1] }, harness.ctx);
			assert.equal(observerRes, undefined, "context observer must return undefined so Pi never collapses system deltas");
			const res = await emit(harness, "context_with_system", { type: "context_with_system", messages: [sys0, user1, sysDelta] });
			assert.equal(res[0], undefined, "unchanged transcripts return undefined to preserve object references");
		});
	});

	test("load-order compatibility: a later context extension appending varying trailing reminders does not invalidate CLM checkpoints", async () => {
		await withClmSession({}, async (harness) => {
			const mirrorPath = await mirrorPathOf(harness);
			const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, timestamp: 0 };
			const raw = rawConversation();
			const appendCloned = (text: string) => (msgs: LiveContextMessage[]) => [
				...structuredClone(msgs),
				{ role: "custom", customType: "later-ext-notice", content: text, display: false, timestamp: Date.now() },
			];

			await runTwoPhaseContext(harness, sys0, raw, appendCloned("ephemeral reminder turn 1"));
			const mirror = await readFile(mirrorPath, "utf8");
			assert.doesNotMatch(mirror, /ephemeral reminder turn 1/, "later extension's trailing message stays out of mirror");
			await writeFile(mirrorPath, compactSecondTurn(mirror), "utf8");
			await emit(harness, "turn_end", {});

			const uNext: LiveContextMessage = { role: "user", content: "follow-up", timestamp: 10 };
			const turn2 = await runTwoPhaseContext(harness, sys0, [...raw, uNext], appendCloned("different ephemeral reminder turn 2"));
			const text = JSON.stringify(turn2);
			assert.doesNotMatch(text, /Discarded a stale projection/);
			assert.match(text, /Investigation complete: parser\.ts is the only relevant file/);
			assert.match(text, /different ephemeral reminder turn 2/);

			// Concurrent emitContext calls with distinct `ctx` objects must not clobber each other's snapshot.
			const ctxA = Object.create(harness.ctx);
			const ctxB = Object.create(harness.ctx);
			const convA = [...raw, uNext];
			const convB = [...raw, uNext, { role: "user", content: "extra-b", timestamp: 11 } as LiveContextMessage];
			const ephA: LiveContextMessage = { role: "custom", customType: "later-ext", content: "tail-A", display: false, timestamp: 12 };
			const ephB: LiveContextMessage = { role: "custom", customType: "later-ext", content: "tail-B", display: false, timestamp: 13 };
			await harness.handlers.get("context")![0]!({ type: "context", messages: convA }, ctxA);
			await harness.handlers.get("context")![0]!({ type: "context", messages: convB }, ctxB);
			const resA = await harness.handlers.get("context_with_system")![0]!({ type: "context_with_system", messages: [sys0, ...convA, ephA] }, ctxA);
			const resB = await harness.handlers.get("context_with_system")![0]!({ type: "context_with_system", messages: [sys0, ...convB, ephB] }, ctxB);
			assert.doesNotMatch(JSON.stringify(resA.messages), /Discarded a stale projection/);
			assert.match(JSON.stringify(resA.messages), /tail-A/);
			assert.doesNotMatch(JSON.stringify(resB.messages), /Discarded a stale projection/);
			assert.match(JSON.stringify(resB.messages), /tail-B/);
		});
	});

	test("prefix excluded bash and prefix/suffix observationCap keep cut points and system deltas exact", async () => {
		await withClmSession({ config: { observationCap: { maxCharacters: 250 } } }, async (harness) => {
			const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, toolsAdded: [{ name: "read", description: "r", parameters: {} }], timestamp: 0 };
			const sysSuffix: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "later_tool", description: "l", parameters: {} }], timestamp: 10 };
			const u1: LiveContextMessage = { role: "user", content: "task", timestamp: 1 };
			const excludedBash: LiveContextMessage = { role: "bashExecution", command: "secret", output: "hidden", excludeFromContext: true, timestamp: 2 };
			const bigPrefixTool: LiveContextMessage = { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "P".repeat(600) }], isError: false, timestamp: 3 };
			const bigSuffixTool: LiveContextMessage = { role: "toolResult", toolCallId: "c2", toolName: "bash", content: [{ type: "text", text: "S".repeat(600) }], isError: false, timestamp: 11 };

			const cp = createProjectionCheckpoint({
				revision: 1, sourceMessages: [u1, excludedBash], projectedMessages: [u1, bigPrefixTool],
				beforeEstimate: 100, afterEstimate: 50, estimateUnit: "tokens",
			});
			harness.branch.push({ type: "custom", id: "st-1", parentId: null, customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint: cp } });
			await emit(harness, "session_tree", {});

			const out = await contextMessages(harness, [sys0, u1, excludedBash, sysSuffix, bigSuffixTool], "context_with_system");
			assert.deepEqual((out[0]!.toolsAdded as Array<{ name: string }>).map((t) => t.name), ["read"]);
			assert.equal(out.includes(sysSuffix), true);
			assert.match(JSON.stringify(out.find((m) => m.toolCallId === "c1")), /observation cap/);
			assert.match(JSON.stringify(out.find((m) => m.toolCallId === "c2")), /observation cap/);
		});
	});

	test("load-order fallback: later context extension trimming (cloned or in-place), prepending, or inserting mid-list preserves accepted CLM edits including on resume/tree first turn", async () => {
		const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, timestamp: 0 };
		const u0: LiveContextMessage = { role: "user", content: "Solve the task", timestamp: 1 };
		const a0: LiveContextMessage = {
			role: "assistant",
			content: [{ type: "toolCall", id: "tc-big", name: "bash", arguments: { command: "cat big.log" } }],
			stopReason: "toolUse",
			timestamp: 2,
		};
		const bigToolRes: LiveContextMessage = {
			role: "toolResult", toolCallId: "tc-big", toolName: "bash",
			content: [{ type: "text", text: "HUGE_REMOVED_TOOL_OUTPUT_".repeat(400) }], isError: false, timestamp: 3,
		};
		const a1: LiveContextMessage = { role: "assistant", content: "Investigated big.log", stopReason: "stop", timestamp: 4 };
		const baseConv: LiveContextMessage[] = [u0, a0, bigToolRes, a1];

		for (const mode of ["trim-clone", "trim-inplace", "prepend", "mid-insert"] as const) {
			let turnCounter = 0;
			const laterTransform = (msgs: LiveContextMessage[]): LiveContextMessage[] => {
				turnCounter += 1;
				if (mode === "trim-clone") {
					return msgs.map((m) => (m.role === "toolResult" ? { ...m, content: [{ type: "text", text: "trimmed-clone" }] } : m));
				}
				if (mode === "trim-inplace") {
					for (const m of msgs) {
						if (m.role === "toolResult" && Array.isArray(m.content) && m.content[0]) {
							(m.content[0] as { text: string }).text = `mutated-in-place-${turnCounter}`;
						}
					}
					return msgs;
				}
				if (mode === "prepend") {
					return [{ role: "custom", customType: "dyn-header", content: `hdr-${turnCounter}`, display: false, timestamp: turnCounter }, ...msgs];
				}
				const insertAt = Math.max(0, msgs.length - 1);
				return [...msgs.slice(0, insertAt), { role: "custom", customType: "mid", content: `mid-${turnCounter}`, display: false, timestamp: turnCounter }, ...msgs.slice(insertAt)];
			};

			const assertCompacted = (msgs: LiveContextMessage[], label: string) => {
				const text = JSON.stringify(msgs);
				assert.doesNotMatch(text, /Discarded a stale projection/, `${mode}: ${label} keeps checkpoint`);
				assert.match(text, /COMPACTED_SUMMARY_OK/, `${mode}: ${label} applies projection`);
				assert.doesNotMatch(text, /HUGE_REMOVED_TOOL_OUTPUT_/, `${mode}: ${label} omits removed huge toolResult`);
			};

			await withClmSession({}, async (harness) => {
				const mirrorPath = await mirrorPathOf(harness);
				await runTwoPhaseContext(harness, sys0, baseConv, laterTransform);
				const mirror = await readFile(mirrorPath, "utf8");
				const compacted = mirror
					.split(/(?=^\[\[CTX_TURN )/m)
					.filter((b, idx) => idx === 0 || (!b.includes("HUGE_REMOVED_TOOL_OUTPUT_") && !b.includes("cat big.log")))
					.join("")
					.replace("Investigated big.log", "COMPACTED_SUMMARY_OK");
				await writeFile(mirrorPath, compacted, "utf8");
				await emit(harness, "turn_end", {});

				const u2: LiveContextMessage = { role: "user", content: "follow-up", timestamp: 10 };
				assertCompacted(await runTwoPhaseContext(harness, sys0, [...baseConv, u2], laterTransform), "turn 2");

				// Fresh resumed instance + session_tree + post-fallback mirror edit (with in-place mutation).
				await withClmSession({ branch: [...harness.branch], reason: "resume" }, async (resumed) => {
					assertCompacted(await runTwoPhaseContext(resumed, sys0, [...baseConv, u2], laterTransform), "resume turn 1");

					await emit(resumed, "session_tree", {});
					const u3: LiveContextMessage = { role: "user", content: "after tree", timestamp: 11 };
					assertCompacted(await runTwoPhaseContext(resumed, sys0, [...baseConv, u2, u3], laterTransform), "session_tree turn 1");

					const tc2: LiveContextMessage = {
						role: "assistant",
						content: [{ type: "toolCall", id: "tc-2", name: "bash", arguments: { command: "echo hi" } }],
						stopReason: "toolUse",
						timestamp: 11.5,
					};
					const tr2: LiveContextMessage = {
						role: "toolResult", toolCallId: "tc-2", toolName: "bash",
						content: [{ type: "text", text: "raw-tool-result-2" }], isError: false, timestamp: 11.6,
					};
					await runTwoPhaseContext(resumed, sys0, [...baseConv, u2, u3, tc2, tr2], laterTransform);
					const resumedMirrorPath = await mirrorPathOf(resumed);
					const mirrorAfterFallback = await readFile(resumedMirrorPath, "utf8");
					await writeFile(resumedMirrorPath, mirrorAfterFallback.replace("after tree", "EDITED_AFTER_FALLBACK"), "utf8");
					await emit(resumed, "turn_end", {});

					const u4: LiveContextMessage = { role: "user", content: "post-fallback edit check", timestamp: 12 };
					const postFallbackText = JSON.stringify(await runTwoPhaseContext(resumed, sys0, [...baseConv, u2, u3, tc2, tr2, u4], laterTransform));
					assert.doesNotMatch(postFallbackText, /Discarded a stale projection/, `${mode}: edit after fallback remains valid`);
					assert.match(postFallbackText, /EDITED_AFTER_FALLBACK/, `${mode}: edit made after fallback applies cleanly`);
				});
			});
		}
	});

	test("transition turn preserves later redaction extension both without and with an active checkpoint", async () => {
		const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, timestamp: 0 };
		const u0: LiveContextMessage = { role: "user", content: "check logs", timestamp: 1 };
		const a0: LiveContextMessage = { role: "assistant", content: "Old verbose step", stopReason: "stop", timestamp: 2 };
		const secretTool: LiveContextMessage = {
			role: "toolResult", toolCallId: "sec-1", toolName: "bash",
			content: [{ type: "text", text: "token=SECRET_KEY_123" }], isError: false, timestamp: 3,
		};
		const redact = (msgs: LiveContextMessage[]): LiveContextMessage[] =>
			msgs.map((m) =>
				m.role === "toolResult" && Array.isArray(m.content)
					? { ...m, content: m.content.map((p: any) => (typeof p?.text === "string" ? { ...p, text: p.text.replace(/SECRET_KEY_123/g, "[REDACTED]") } : p)) }
					: m,
			);
		const assertRedacted = (msgs: LiveContextMessage[], label: string) => {
			const text = JSON.stringify(msgs);
			assert.doesNotMatch(text, /SECRET_KEY_123/, `${label}: must never leak unredacted secret`);
			assert.match(text, /\[REDACTED\]/, `${label}: preserves redaction`);
			return text;
		};

		// 1. Without checkpoint.
		await withClmSession({}, async (noCp) => {
			assertRedacted(await runTwoPhaseContext(noCp, sys0, [u0, secretTool], redact), "no-checkpoint transition");
		});

		// 2. With active checkpoint, and 3. with active checkpoint + observationCap.
		const cp = createProjectionCheckpoint({
			revision: 1,
			sourceMessages: [u0, a0],
			projectedMessages: [u0, { role: "custom", customType: "notes", content: "COMPACT_PREFIX", timestamp: 2 }],
			beforeEstimate: 100, afterEstimate: 20, estimateUnit: "tokens",
		});
		const cpEntry = { type: "custom", id: "st-1", parentId: null, customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint: cp } };
		await withClmSession({ branch: [cpEntry], reason: "resume" }, async (withCp) => {
			const text = assertRedacted(await runTwoPhaseContext(withCp, sys0, [u0, a0, secretTool], redact), "checkpoint transition");
			assert.match(text, /COMPACT_PREFIX/);
			assert.doesNotMatch(text, /Old verbose step/);
		});

		const longSecretTool: LiveContextMessage = {
			role: "toolResult", toolCallId: "sec-long", toolName: "bash",
			content: [{ type: "text", text: `token=SECRET_KEY_123 ${"x".repeat(800)}` }], isError: false, timestamp: 4,
		};
		await withClmSession({ branch: [cpEntry], config: { observationCap: { maxCharacters: 250 } }, reason: "resume" }, async (withCap) => {
			const text = assertRedacted(await runTwoPhaseContext(withCap, sys0, [u0, a0, longSecretTool], redact), "observationCap + checkpoint transition");
			assert.match(text, /COMPACT_PREFIX/);
		});

		// 4. Mirror edit lowering a secret-bearing toolResult into a `custom` note + resume fails safe.
		const secretCall: LiveContextMessage = {
			role: "assistant",
			content: [{ type: "toolCall", id: "sec-1", name: "bash", arguments: { command: "env" } }],
			stopReason: "toolUse",
			timestamp: 2.5,
		};
		await withClmSession({}, async (editor) => {
			const mirrorPath = await mirrorPathOf(editor);
			await contextMessages(editor, [sys0, u0, secretCall, secretTool], "context_with_system");
			const mirror = await readFile(mirrorPath, "utf8");
			await writeFile(mirrorPath, mirror.replace("token=SECRET_KEY_123", "edited token=SECRET_KEY_123"), "utf8");
			await emit(editor, "turn_end", {});

			await withClmSession({ branch: [...editor.branch], reason: "resume" }, async (resumed) => {
				assertRedacted(await runTwoPhaseContext(resumed, sys0, [u0, secretCall, secretTool], redact), "lowered custom-note secret");
			});
		});
	});

	test("preserves mid-conversation system deltas across budget notices and after an active checkpoint", async () => {
		await withClmSession({
			config: { budget: { contextBudget: 500, remindAtFractions: [0.5], remindAtReserve: false } },
			model: { contextWindow: 500, maxTokens: 256 },
			emptySystemPrompt: true,
		}, async (harness) => {
			const mirrorPath = await mirrorPathOf(harness);
			const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, toolsAdded: [{ name: "read", description: "r", parameters: {} }], timestamp: 0 };
			const sysTools: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "web_search", description: "s", parameters: {} }], timestamp: 2 };
			const raw = rawConversation();

			const withNotice = await contextMessages(harness, [sys0, raw[0], sysTools, raw[1]], "context_with_system");
			[sys0, raw[0], sysTools, raw[1]].forEach((expected, i) => assert.equal(withNotice[i], expected));
			assert.equal(withNotice[4]?.customType, "live-context-notice");

			const mirror = await readFile(mirrorPath, "utf8");
			await writeFile(mirrorPath, compactSecondTurn(mirror), "utf8");
			await emit(harness, "turn_end", {});

			const afterEdit: LiveContextMessage = { role: "user", content: "next", timestamp: 20 };
			const sysLater: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "mcp_extra", description: "e", parameters: {} }], timestamp: 19 };
			await contextMessages(harness, [sys0, raw[0], sysTools, raw[1]], "context_with_system"); // consume outcome notice
			const turnAfter = await contextMessages(harness, [sys0, raw[0], sysTools, raw[1], sysLater, afterEdit], "context_with_system");
			assert.deepEqual((turnAfter[0]!.toolsAdded as Array<{ name: string }>).map((t) => t.name), ["read", "web_search"]);
			assert.equal(turnAfter.at(-2), sysLater, "post-cut system delta stays verbatim in suffix");
			assert.equal(turnAfter.at(-1), afterEdit);

			const sysEvenLater: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "mcp_second", description: "e2", parameters: {} }], timestamp: 30 };
			const turnLater = await contextMessages(
				harness,
				[sys0, raw[0], sysTools, raw[1], sysLater, afterEdit, sysEvenLater, { role: "user", content: "more", timestamp: 31 }],
				"context_with_system",
			);
			assert.deepEqual(turnLater[0], turnAfter[0], "headSystem remains byte-identical across subsequent suffix deltas");
			assert.equal(turnLater[turnLater.length - 2], sysEvenLater);
		});
	});

	test("rebaseRecoveredProjection preserves the same prefix cut point across recovery turn, next turn, and second resume", async () => {
		const at = (seconds: number) => 1_790_000_000_000 + seconds * 1_000;
		const { u0, a0, failure, u1, editCall, editRes, checkpoint, stateEntry } = createRebaseFixture(at);
		const sys0: LiveContextMessage = { role: "system", content: "", sections: { preamble: "base" }, toolsAdded: [{ name: "read", description: "r", parameters: {} }], timestamp: at(0) };
		const sysSuffix: LiveContextMessage = { role: "system", content: "", toolsAdded: [{ name: "mcp_suffix", description: "s", parameters: {} }], timestamp: at(400) };
		const uAfter: LiveContextMessage = { role: "user", content: "continue", timestamp: at(500) };
		const postBoundaryAnnot = annotationEntry({
			id: "annot-after-edit", parentId: "st-1", annotId: "lc-000000000099", entryId: "m-post",
			source: uAfter, title: "Post-edit annotation", retention: "continuity",
			createdAt: new Date(at(300)).toISOString(), revision: 1,
		});
		const fullWithSuffix: LiveContextMessage[] = [sys0, u0, a0, failure, u1, editCall, editRes, sysSuffix, uAfter];

		await withClmSession({ branch: [stateEntry, postBoundaryAnnot], reason: "resume" }, async (harness) => {
			const turn1 = await contextMessages(harness, fullWithSuffix, "context_with_system");
			const head1 = turn1[0]!;
			assert.deepEqual((head1.toolsAdded as Array<{ name: string }>).map((t) => t.name), ["read"]);
			assert.ok(turn1.includes(sysSuffix), "recovery turn keeps suffix system delta in suffix");
			assert.doesNotMatch(JSON.stringify(turn1), /Post-edit annotation/, "rebase recovery must NOT absorb post-boundary annotations");

			const rebasedState = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_STATE).at(-1).data;
			assert.equal(rebasedState.checkpoint.originRevision, 1);
			assert.equal(rebasedState.checkpoint.createdAt, checkpoint.createdAt);
			assert.equal(rebasedState.checkpoint.createdAtEditBoundary, true);

			const secondLostRecovery = recoverProjectionAtEditBoundary([u1, editCall, editRes, uAfter], rebasedState.checkpoint, { lostHistory: true });
			assert.equal(secondLostRecovery.valid, true);
			if (secondLostRecovery.valid) {
				assert.equal(secondLostRecovery.boundary, 1, "prefers editCall (lastReplyAtOrBefore) over end of history");
				assert.deepEqual(secondLostRecovery.suffix, [editCall, editRes, uAfter]);
			}

			const uNext: LiveContextMessage = { role: "user", content: "one more", timestamp: at(600) };
			const turn2 = await contextMessages(harness, [...fullWithSuffix, uNext], "context_with_system");
			assert.deepEqual(turn2[0], head1, "next turn after recovery keeps the exact same headSystem");
			assert.ok(turn2.includes(sysSuffix));

			await withClmSession({ branch: [...harness.branch], reason: "resume" }, async (resumedAgain) => {
				const turn3 = await contextMessages(resumedAgain, [...fullWithSuffix, uNext], "context_with_system");
				assert.deepEqual(turn3[0], head1, "second resume keeps the exact same headSystem and cut point");
				assert.ok(turn3.includes(sysSuffix));
			});
		});
	});
});

describe("CLM continuity boundary and pin visibility", () => {
	test("off-context pin kept in toolResult after an edit is not duplicated in the frozen header", async () => {
		const m1: LiveContextMessage = { role: "user", content: "OFF_CONTEXT_EXACT_SOURCE", timestamp: 1 };
		const u2: LiveContextMessage = { role: "user", content: "next turn", timestamp: 2 };
		await withClmSession({
			branch: [
				{ type: "message", id: "m1", parentId: null, message: m1 },
				{ type: "message", id: "u2", parentId: "m1", message: u2 },
			],
		}, async (harness) => {
			const mirrorPath = await mirrorPathOf(harness);
			await contextMessages(harness, [u2]);
			const offPin = await harness.tools.get("live_context_annotate").execute("p-off", {
				action: "create", source: "m1", title: "Off-context exact pin", reason: "need exact", futureAction: "keep", retention: "pin",
			}, undefined, undefined, harness.ctx);
			assert.equal(offPin.details.pinnedSourceIncluded, true);
			const pinCall: LiveContextMessage = {
				role: "assistant",
				content: [{ type: "toolCall", id: "p-off", name: "live_context_annotate", arguments: { action: "create", source: "m1" } }],
				stopReason: "toolUse",
				timestamp: 2.5,
			};
			const pinToolRes: LiveContextMessage = {
				role: "toolResult", toolCallId: "p-off", toolName: "live_context_annotate",
				content: offPin.content, details: offPin.details, isError: false, timestamp: 3,
			};
			await contextMessages(harness, [u2, pinCall, pinToolRes]);
			const mirror = await readFile(mirrorPath, "utf8");
			await writeFile(mirrorPath, mirror.replace("next turn", "edited next turn"), "utf8");
			await emit(harness, "turn_end", {});

			const turn3 = await contextMessages(harness, [u2, pinCall, pinToolRes, { role: "user", content: "turn 3", timestamp: 4 }]);
			const frozenHeader = String(turn3[0]!.content);
			assert.doesNotMatch(frozenHeader, /OFF_CONTEXT_EXACT_SOURCE/, "frozen header must not duplicate pin already inline in kept toolResult");
			assert.match(frozenHeader, /already present in the projected conversation/);
			assert.equal(JSON.stringify(turn3).match(/OFF_CONTEXT_EXACT_SOURCE/g)?.length, 1, "exact source appears once, not twice");
		});
	});

	test("compaction boundary freezes only pre-compaction annotations and checks pin visibility against compaction messages", async () => {
		const m1: LiveContextMessage = { role: "user", content: "COMPACTED_AWAY_EXACT", timestamp: 1 };
		const m2: LiveContextMessage = { role: "user", content: "KEPT_AFTER_COMPACT", timestamp: 2 };
		const summaryMsg: LiveContextMessage = { role: "compactionSummary", summary: "Summary of earlier turns", tokensBefore: 10_000, timestamp: 100 };
		const branch = [
			{ type: "message", id: "m1", parentId: null, message: m1 },
			{ type: "message", id: "m2", parentId: "m1", message: m2 },
			annotationEntry({ id: "annot-gone", parentId: "m2", annotId: "lc-000000000010", entryId: "m1", source: m1, title: "Pin compacted source", retention: "pin", createdAt: "2026-08-30T00:10:00.000Z" }),
			annotationEntry({ id: "annot-kept", parentId: "annot-gone", annotId: "lc-000000000011", entryId: "m2", source: m2, title: "Pin kept source", retention: "pin", createdAt: "2026-08-30T00:11:00.000Z" }),
			{ type: "compaction", id: "compact-1", parentId: "annot-kept", timestamp: "2026-08-30T01:00:00.000Z", summary: "Summary of earlier turns", firstKeptEntryId: "m2", tokensBefore: 10_000 },
			annotationEntry({ id: "annot-post", parentId: "compact-1", annotId: "lc-000000000012", entryId: "m2", source: m2, title: "Post-compaction obligation", retention: "continuity", createdAt: "2026-08-30T02:00:00.000Z" }),
		];

		await withClmSession({ branch, reason: "resume" }, async (harness) => {
			const annotate = harness.tools.get("live_context_annotate");
			const out = await contextMessages(harness, [summaryMsg, m2]);
			const header = String(out[0]!.content);
			assert.match(header, /<live-context-pinned-source>[\s\S]*COMPACTED_AWAY_EXACT/, "compacted-away pin embeds verbatim source");
			assert.match(header, /Pin kept source[\s\S]*already present in the projected conversation/, "kept pin avoids duplicating verbatim source");
			assert.doesNotMatch(header, /Post-compaction obligation/, "post-compaction annotation stays out of frozen header");

			// Pinning a currently visible entry must NOT duplicate verbatim text in tool result.
			const visiblePin = await annotate.execute("vis-pin", {
				action: "create", source: "m2", title: "Visible pin", reason: "check", futureAction: "none", retention: "pin",
			}, undefined, undefined, harness.ctx);
			assert.doesNotMatch(visiblePin.content[0].text, /<live-context-pinned-source>/);
			assert.equal(visiblePin.details.pinnedSourceIncluded, undefined);

			// Native context_edit removing m2 restores m2 via trailing notice without mutating the frozen header.
			const afterEdit = await contextMessages(harness, [summaryMsg]);
			assert.equal(afterEdit[0]!.content, header);
			assert.match(String(afterEdit.find((m) => m.customType === "live-context-notice")?.content ?? ""), /<live-context-pinned-source>[\s\S]*KEPT_AFTER_COMPACT/);

			// Resolving only the pre-compaction pin still restores m2 while the post-compaction pin is active.
			await annotate.execute("res-kept", { action: "resolve", id: "lc-000000000011" }, undefined, undefined, harness.ctx);
			const afterFirstResolve = await contextMessages(harness, [summaryMsg]);
			assert.equal(afterFirstResolve[0]!.content, header);
			assert.match(String(afterFirstResolve.find((m) => m.customType === "live-context-notice")?.content ?? ""), /<live-context-pinned-source>[\s\S]*KEPT_AFTER_COMPACT/);

			// Once both pins on m2 are resolved, m2 is no longer restored.
			await annotate.execute("res-vis", { action: "resolve", id: visiblePin.details.annotation.id }, undefined, undefined, harness.ctx);
			const afterAllResolved = await contextMessages(harness, [summaryMsg]);
			assert.equal(afterAllResolved[0]!.content, header);
			assert.equal(afterAllResolved.some((m) => m.customType === "live-context-notice" && String(m.content).includes("KEPT_AFTER_COMPACT")), false);

			// Offline pin whose toolResult body is later shortened while keeping details.pinnedSourceIncluded must restore.
			const offlinePin = await annotate.execute("off-pin", {
				action: "create", source: "m2", title: "Offline pin after removal", reason: "need exact", futureAction: "keep", retention: "pin",
			}, undefined, undefined, harness.ctx);
			assert.equal(offlinePin.details.pinnedSourceIncluded, true);
			const intactToolRes: LiveContextMessage = {
				role: "toolResult", toolCallId: "off-pin", toolName: "live_context_annotate",
				content: offlinePin.content, details: offlinePin.details, isError: false, timestamp: 150,
			};
			const withIntact = await contextMessages(harness, [summaryMsg, intactToolRes]);
			assert.equal(withIntact.some((m) => m.customType === "live-context-notice" && String(m.content).includes("KEPT_AFTER_COMPACT")), false);

			const shortenedToolRes: LiveContextMessage = { ...intactToolRes, content: [{ type: "text", text: "shortened" }] };
			const withShortened = await contextMessages(harness, [summaryMsg, shortenedToolRes]);
			assert.match(String(withShortened.find((m) => m.customType === "live-context-notice")?.content ?? ""), /<live-context-pinned-source>[\s\S]*KEPT_AFTER_COMPACT/);
		});
	});

	test("legacy annotations pointing at excluded bash entries cannot leak through frozen header or recall", async () => {
		const excluded: LiveContextMessage = { role: "bashExecution", command: "cat .env", output: "SUPER_SECRET_TOKEN", excludeFromContext: true, timestamp: 1 };
		const u1: LiveContextMessage = { role: "user", content: "continue", timestamp: 2 };
		const cp = createProjectionCheckpoint({
			revision: 1, sourceMessages: [u1], projectedMessages: [u1], beforeEstimate: 10, afterEstimate: 10, estimateUnit: "tokens",
		});
		const branch = [
			{ type: "message", id: "ex-1", parentId: null, message: excluded },
			annotationEntry({ id: "legacy-pin", parentId: "ex-1", annotId: "lc-000000000077", entryId: "ex-1", source: excluded, title: "Legacy excluded pin", retention: "pin", createdAt: "2026-08-30T00:00:01.000Z" }),
			{ type: "custom", id: "st-1", parentId: "legacy-pin", customType: LIVE_CONTEXT_STATE, data: { version: 1, enabled: true, revision: 1, checkpoint: cp } },
		];
		await withClmSession({ branch, reason: "resume" }, async (harness) => {
			const out = await contextMessages(harness, [u1]);
			assert.doesNotMatch(JSON.stringify(out), /SUPER_SECRET_TOKEN|cat \.env/);
			assert.match(String(out[0]!.content), /Pin unavailable:.*excluded from model context/);
			await assert.rejects(
				harness.tools.get("live_context_recall").execute("recall-ex", { id: "lc-000000000077" }, undefined, undefined, harness.ctx),
				/excluded from model context/,
			);
		});
	});
});

describe("CLM anchored notices", () => {
	test("preserves exact OpenAI Responses prefix across budget/outcome notices, system deltas, resume, /tree, edits, reset, and compaction", { skip: !HAS_CONTEXT_WITH_SYSTEM }, async () => {
		const at = (n: number) => 1_750_000_000_000 + n * 1000;
		const toWireInput = (messages: LiveContextMessage[], supportsAdditionalTools = true) =>
			convertResponsesMessages(
				continuityModel,
				{ messages: convertToLlm(messages as unknown as AgentMessage[]) } as Parameters<typeof convertResponsesMessages>[1],
				new Set(["openai-codex-responses"]),
				{ includeSystemPrompt: false, supportsMidConvoSystemMessages: true, supportsAdditionalTools } as Parameters<typeof convertResponsesMessages>[3],
			);
		const budgetConfig = { budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5] } };

		await withClmSession({ config: budgetConfig, model: { contextWindow: 100_000 }, emptySystemPrompt: true }, async (harness) => {
			const mirrorPath = await mirrorPathOf(harness, "");
			const sys0: LiveContextMessage = { role: "system", content: "base", timestamp: at(0) };
			const u0: LiveContextMessage = { role: "user", content: "investigate issue", timestamp: at(1) };
			const a0: LiveContextMessage = {
				role: "assistant", content: [{ type: "text", text: "checked initial state" }],
				api: "openai-codex-responses", provider: "openai-codex", model: continuityModel.id,
				usage: { input: 600, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 610, cost: { total: 0 } },
				stopReason: "stop", timestamp: at(2),
			};
			const sysMid: LiveContextMessage = {
				role: "system", content: "mid-convo delta before turn N",
				toolsAdded: [{ name: "search", description: "search", parameters: { type: "object", properties: {} } }],
				timestamp: at(3),
			};
			const u1: LiveContextMessage = { role: "user", content: "continue", timestamp: at(4) };
			const sysBeforeReply: LiveContextMessage = { role: "system", content: "delta at end of turn N", timestamp: at(5) };

			// Trigger a rejected edit outcomeNotice alongside budgetNotice.
			await contextMessages(harness, [sys0, u0], "context_with_system");
			await writeFile(mirrorPath, (await readFile(mirrorPath, "utf8")).replace("revision=0", "revision=99"));
			await emit(harness, "turn_end", {});

			const turnNFull = [sys0, u0, a0, sysMid, u1, sysBeforeReply];
			const turnNOut = await contextMessages(harness, turnNFull, "context_with_system");
			const turnNNotices = turnNOut.filter((m) => m.customType === "live-context-notice");
			assert.equal(turnNNotices.length, 2, "turn N carries both rejected outcomeNotice and 50% budgetNotice");
			assert.match(String(turnNNotices[0]!.content), /Edit rejected/);
			assert.match(String(turnNNotices[1]!.content), /\[CLM BUDGET\]/);
			assert.equal(turnNOut.at(-3), sysBeforeReply, "notices come strictly after turn N's trailing system delta");
			assert.doesNotMatch(await readFile(mirrorPath, "utf8"), /\[CLM BUDGET\]|Edit rejected/);

			const a1: LiveContextMessage = {
				role: "assistant",
				content: [{ type: "toolCall", id: "call_1|fc_1", name: "search", arguments: { q: "x" } }],
				api: "openai-codex-responses", provider: "openai-codex", model: continuityModel.id,
				usage: { input: 620, output: 15, cacheRead: 600, cacheWrite: 0, totalTokens: 635, cost: { total: 0 } },
				stopReason: "toolUse", timestamp: at(10),
			};
			await emit(harness, "message_end", { type: "message_end", message: a1 });
			const anchorEntries = harness.branch.filter((entry) => entry.customType === LIVE_CONTEXT_NOTICES);
			assert.equal(anchorEntries.length, 1);
			assert.equal(anchorEntries[0].data.replyAt, at(10));
			assert.equal(anchorEntries[0].data.notices.length, 2);

			const tr1: LiveContextMessage = {
				role: "toolResult", toolCallId: "call_1|fc_1", toolName: "search",
				content: [{ type: "text", text: "match" }], isError: false, timestamp: at(11),
			};
			const sysAfterReply: LiveContextMessage = { role: "system", content: "delta on turn N+1", timestamp: at(12) };
			const turnN1Full = [...turnNFull, a1, tr1, sysAfterReply];
			const turnN1Out = await contextMessages(harness, turnN1Full, "context_with_system");

			// Codex WebSocket continuation invariant: currentInput extends [...lastRequestBody.input, ...lastResponseItems].
			const a1ResponseItem = {
				type: "function_call", id: "fc_1", call_id: "call_1", name: "search",
				status: "completed", arguments: JSON.stringify({ q: "x" }),
			};
			for (const supportsAdditionalTools of [true, false]) {
				const expectedBaseline = [...toWireInput(turnNOut, supportsAdditionalTools), a1ResponseItem];
				const actualNext = toWireInput(turnN1Out, supportsAdditionalTools);
				assert.ok(actualNext.length > expectedBaseline.length);
				assert.deepEqual(actualNext.slice(0, expectedBaseline.length), expectedBaseline);
			}
			const expectedBaseline = [...toWireInput(turnNOut, true), a1ResponseItem];

			// /resume reproduces identical wire prefix; /tree before reply drops anchored notice.
			await withClmSession({ branch: [...harness.branch], config: budgetConfig, reason: "resume", model: { contextWindow: 100_000 }, emptySystemPrompt: true }, async (resumed) => {
				const resumedOut = await contextMessages(resumed, turnN1Full, "context_with_system");
				assert.deepEqual(toWireInput(resumedOut).slice(0, expectedBaseline.length), expectedBaseline);

				resumed.branch.length = 0;
				await emit(resumed, "session_tree", {});
				const afterTreeBefore = await contextMessages(resumed, [sys0, u0], "context_with_system");
				assert.equal(afterTreeBefore.some((m) => String(m.content).includes("[CLM BUDGET]")), false);
			});

			// /clm reset advances revision -> old anchored notices are retired.
			await harness.commands.get("clm").handler("reset", harness.ctx);
			const afterReset = (await emit(harness, "context_with_system", { type: "context_with_system", messages: turnN1Full }))[0]?.messages as LiveContextMessage[] | undefined;
			assert.equal((afterReset ?? turnN1Full).some((m) => String(m.content).includes("Edit rejected")), false);
		});
	});

	test("non-real replies (error, abort, blank probe abort) do not anchor and carry one-shot notices forward; /clm off clears staged", async () => {
		const at = (n: number) => 1_750_000_100_000 + n * 1000;
		await withClmSession({ model: { contextWindow: 100_000 }, emptySystemPrompt: true }, async (harness) => {
			const mirrorPath = await mirrorPathOf(harness, "");
			const u0: LiveContextMessage = { role: "user", content: "x".repeat(400), timestamp: at(1) };
			await contextMessages(harness, [u0]);
			await writeFile(mirrorPath, (await readFile(mirrorPath, "utf8")).replace("x".repeat(400), "short"));
			await emit(harness, "turn_end", {});

			const hasApplied = (msgs: LiveContextMessage[]) =>
				msgs.some((m) => m.customType === "live-context-notice" && String(m.content).includes("Applied revision 1"));

			assert.equal(hasApplied(await contextMessages(harness, [u0])), true);

			// Error, abort, and SilentProbe.blankProbeAbort must NOT anchor and must carry one-shot notice forward.
			const nonRealReplies: LiveContextMessage[] = [
				{ role: "assistant", stopReason: "error", content: [{ type: "text", text: "rate limit" }], timestamp: at(2) },
				{ role: "assistant", stopReason: "aborted", content: [], timestamp: at(3) },
				{ role: "assistant", stopReason: "stop", content: [], usage: { input: 0, cacheRead: 0, cacheWrite: 0 }, timestamp: at(4) },
			];
			for (const reply of nonRealReplies) {
				await emit(harness, "message_end", { message: reply });
				assert.equal(harness.branch.filter((e) => e.customType === LIVE_CONTEXT_NOTICES).length, 0);
				assert.equal(hasApplied(await contextMessages(harness, [u0])), true);
			}

			// Real reply commits the anchor; next turn weaves it immediately before realReply without duplicating.
			const realReply: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "done" }], stopReason: "stop", timestamp: at(5) };
			await emit(harness, "message_end", { message: realReply });
			assert.equal(harness.branch.filter((e) => e.customType === LIVE_CONTEXT_NOTICES).length, 1);

			const afterCommit = await contextMessages(harness, [u0, realReply, { role: "user", content: "next", timestamp: at(6) }]);
			const noticeIdx = afterCommit.findIndex((m) => m.customType === "live-context-notice" && String(m.content).includes("Applied revision 1"));
			assert.ok(noticeIdx >= 0 && noticeIdx === afterCommit.indexOf(realReply) - 1);
			assert.equal(afterCommit.filter((m) => m.customType === "live-context-notice").length, 1);

			// /clm off clears staged notices so a reply during off does not commit stale staged notices.
			await emit(harness, "session_compact", { compactionEntry: { id: "c-off" }, fromExtension: false });
			assert.ok((await contextMessages(harness, [u0])).some((m) => m.customType === "live-context-notice" && String(m.content).includes("Native Pi compaction")));
			await harness.commands.get("clm").handler("off", harness.ctx);
			await emit(harness, "message_end", { message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "off reply" }], timestamp: at(20) } });
			assert.equal(harness.branch.filter((e) => e.customType === LIVE_CONTEXT_NOTICES && e.data.replyAt === at(20)).length, 0);
		});
	});

	test("pin restoration deduplicates across turns, survives resolve until next edit/compaction, and works under observationCap + excluded bash", async () => {
		const at = (n: number) => 1_750_000_200_000 + n * 1000;
		const uPinned: LiveContextMessage = { role: "user", content: "CRITICAL_PIN_FACT_789", timestamp: at(1) };
		const compactMsg: LiveContextMessage = { role: "compactionSummary", summary: "compacted", tokensBefore: 5000, timestamp: at(2) };
		const bashExcluded: LiveContextMessage = { role: "bashExecution", command: "secret", output: "hidden", excludeFromContext: true, timestamp: at(3) };
		const bigTool: LiveContextMessage = { role: "toolResult", toolCallId: "t1", toolName: "read", content: [{ type: "text", text: "Z".repeat(2000) }], isError: false, timestamp: at(4) };
		const branch = [
			{ type: "message", id: "e-pin", parentId: null, timestamp: new Date(at(1)).toISOString(), message: uPinned },
			{ type: "compaction", id: "c-1", parentId: "e-pin", timestamp: new Date(at(2)).toISOString(), summary: "compacted", tokensBefore: 5000, firstKeptEntryId: "e-pin" },
		];
		const pinNotices = (msgs: LiveContextMessage[]) =>
			msgs.filter((m) => m.customType === "live-context-notice" && String(m.content).includes("CRITICAL_PIN_FACT_789"));

		await withClmSession({ branch, config: { observationCap: { maxCharacters: 300 } }, model: { contextWindow: 100_000 }, emptySystemPrompt: true }, async (harness) => {
			const annotate = harness.tools.get("live_context_annotate");
			await contextMessages(harness, [compactMsg, uPinned]);
			const created = await annotate.execute("c1", {
				action: "create", source: "e-pin", title: "Pin fact", reason: "needed", futureAction: "keep", retention: "pin",
			}, undefined, undefined, harness.ctx);

			const turn1Raw = [compactMsg, bashExcluded, bigTool];
			const turn1 = await contextMessages(harness, turn1Raw);
			assert.equal(pinNotices(turn1).length, 1);
			assert.equal(turn1.some((m) => m.role === "bashExecution"), false);

			const reply1: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "ack1" }], stopReason: "stop", timestamp: at(10) };
			await emit(harness, "message_end", { message: reply1 });

			const turn2Raw = [...turn1Raw, reply1, { role: "user", content: "next", timestamp: at(11) } as LiveContextMessage];
			const turn2 = await contextMessages(harness, turn2Raw);
			assert.equal(pinNotices(turn2).length, 1, "anchored pin restoration notice is not duplicated");
			assert.equal(turn2.indexOf(pinNotices(turn2)[0]!), turn2.indexOf(reply1) - 1);

			const resolved = await annotate.execute("c2", { action: "resolve", id: created.details.annotation.id, resolution: "done" }, undefined, undefined, harness.ctx);
			assert.match(resolved.content[0].text, /pin restoration notice/);
			assert.equal(pinNotices(await contextMessages(harness, turn2Raw)).length, 1, "resolved pin's anchored notice stays until edit/compaction");

			await emit(harness, "session_compact", { compactionEntry: { id: "c-2" }, fromExtension: false });
			assert.equal(pinNotices(await contextMessages(harness, turn2Raw)).length, 0, "compaction retires old anchored restoration notice");
		});
	});

	test("auto-compact prompt does not stack, re-prompts per patience and after resume, retries once without burning patience, and hands over after repeated errors", async () => {
		const at = (n: number) => 1_750_000_300_000 + n * 1000;
		const asked = (messages: LiveContextMessage[]) =>
			messages.filter((m) => m.customType === "live-context-notice" && /Compact your live context now/.test(String(m.content)));
		const heavyReply = (ts: number, input: number): LiveContextMessage => ({
			role: "assistant", content: [{ type: "text", text: "working" }], stopReason: "stop",
			timestamp: ts, usage: { input, output: 10, cacheRead: 0, cacheWrite: 0 },
		});
		const fireThreshold = (h: Harness, r: LiveContextMessage, tokensBefore: number) =>
			emit(h, "session_before_compact", {
				reason: "threshold", willRetry: false,
				preparation: { settings: { reserveTokens: 16_384 }, tokensBefore },
				branchEntries: [{ type: "message", message: r }],
			});
		const opts: ClmSessionOptions = { config: { piCompactionSettings: PI_COMPACTION }, model: { contextWindow: 65_536 }, emptySystemPrompt: true };

		await withClmSession(opts, async (harness) => {
			const u0: LiveContextMessage = { role: "user", content: "task", timestamp: at(1) };
			const r0 = heavyReply(at(2), 52_000);
			assert.deepEqual((await fireThreshold(harness, r0, 52_000))[0], { cancel: true });

			// Request 1 emits auto-compact prompt, fails with error -> re-sends on retry without burning patience.
			assert.equal(asked(await contextMessages(harness, [u0, r0])).length, 1);
			await emit(harness, "message_end", { message: { role: "assistant", stopReason: "error", content: [], timestamp: at(3) } });
			assert.equal(asked(await contextMessages(harness, [u0, r0])).length, 1);

			// Real replies 1..3 keep a single anchored prompt (no stacking) and stay within patience.
			const replies = [heavyReply(at(4), 53_000), heavyReply(at(5), 53_000), heavyReply(at(6), 53_000)];
			const conv = [u0, r0];
			for (const [i, r] of replies.entries()) {
				await emit(harness, "message_end", { message: r });
				conv.push(r);
				assert.deepEqual((await fireThreshold(harness, r, 53_000))[0], { cancel: true });
				const req = await contextMessages(harness, conv);
				assert.equal(asked(req).length, 1, `turn ${i + 2} keeps single anchored prompt`);
				if (i === 0) assert.equal(req.indexOf(asked(req)[0]!), req.indexOf(r) - 1);
			}

			// 5th request hits patience -> re-prompts once at tail, then hands over to Pi compaction.
			const r4 = heavyReply(at(7), 53_000);
			await emit(harness, "message_end", { message: r4 });
			assert.equal(asked(await contextMessages(harness, [...conv, r4])).length, 2);
			assert.equal((await fireThreshold(harness, r4, 53_000))[0], undefined);

			// Resume with existing anchored prompt re-prompts once immediately, then stops stacking.
			await withClmSession({ ...opts, branch: [...harness.branch], reason: "resume" }, async (resumed) => {
				assert.deepEqual((await fireThreshold(resumed, replies[0]!, 53_000))[0], { cancel: true });
				assert.equal(asked(await contextMessages(resumed, [u0, r0, replies[0]!])).length, 2);
				const rRes1 = heavyReply(at(20), 53_000);
				await emit(resumed, "message_end", { message: rRes1 });
				assert.equal(asked(await contextMessages(resumed, [u0, r0, replies[0]!, rRes1])).length, 2);
			});

			// 4 consecutive error replies hand over to Pi compaction instead of stalling forever.
			await withClmSession(opts, async (failing) => {
				assert.deepEqual((await fireThreshold(failing, r0, 52_000))[0], { cancel: true });
				for (let attempt = 0; attempt < 4; attempt++) {
					await contextMessages(failing, [u0, r0]);
					await emit(failing, "message_end", { message: { role: "assistant", stopReason: "error", content: [], timestamp: at(40 + attempt) } });
				}
				assert.equal((await fireThreshold(failing, r0, 52_000))[0], undefined);
			});
		});
	});

	test("survives rebase recovery across resume, works in no-store mode, and weaves on Phase 1 transition & fallback", { skip: !HAS_CONTEXT_WITH_SYSTEM }, async () => {
		const at = (n: number) => 1_750_000_400_000 + n * 1000;
		const { u0, a0, failure, u1, editCall, editRes, stateEntry } = createRebaseFixture(at);
		const sys0: LiveContextMessage = { role: "system", content: "base", timestamp: at(0) };
		const postReply: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "after notice" }], stopReason: "stop", timestamp: at(200) };
		const uAfter: LiveContextMessage = { role: "user", content: "follow-up", timestamp: at(201) };
		const noticeEntry = {
			type: "custom", id: "nt-1", parentId: "st-1", customType: LIVE_CONTEXT_NOTICES,
			data: { version: 1, revision: 1, replyAt: at(200), notices: [{ content: "[CLM BUDGET] 50% anchored", timestamp: at(199), kind: "budget" }] },
		};
		const full = [sys0, u0, a0, failure, u1, editCall, editRes, postReply, uAfter];
		const assertAnchoredBefore = (msgs: LiveContextMessage[], text: string, replyTs: number, label: string) => {
			const replyIdx = msgs.findIndex((m) => m.role === "assistant" && m.timestamp === replyTs);
			const noticeIdx = msgs.findIndex((m) => m.customType === "live-context-notice" && String(m.content).includes(text));
			assert.ok(replyIdx > 0 && noticeIdx === replyIdx - 1, label);
		};

		await withClmSession({ branch: [stateEntry, noticeEntry], reason: "resume" }, async (harness) => {
			assertAnchoredBefore(await contextMessages(harness, full, "context_with_system"), "50% anchored", postReply.timestamp!, "rebased checkpoint keeps originRevision anchored notice");

			await withClmSession({ branch: [...harness.branch], reason: "resume" }, async (resumed) => {
				assertAnchoredBefore(await contextMessages(resumed, full, "context_with_system"), "50% anchored", postReply.timestamp!, "second resume after rebase preserves anchored notice");
			});

			// Phase 1 transition (later extension prepends) + steady Phase 1 fallback both weave anchored notice.
			const nonSysFull = full.filter((m) => m.role !== "system");
			const prepended: LiveContextMessage = { role: "custom", customType: "hdr", content: "HDR", display: false, timestamp: at(999) };
			await harness.handlers.get("context")![0]({ type: "context", messages: nonSysFull }, harness.ctx);
			assertAnchoredBefore(
				await contextMessages(harness, [sys0, prepended, ...nonSysFull], "context_with_system"),
				"50% anchored", postReply.timestamp!, "transition turn weaves anchored notice",
			);
			const phase1Out = (await harness.handlers.get("context")![0]({ type: "context", messages: nonSysFull }, harness.ctx)).messages as LiveContextMessage[];
			assertAnchoredBefore(phase1Out, "50% anchored", postReply.timestamp!, "Phase 1 fallback weaves anchored notice");
		});

		// No-store mode (`session_start` never called) still weaves persisted notices and deduplicates `Pin unavailable`.
		const noStoreHarness = createHarness([
			{
				type: "custom", id: "nt-ns", parentId: null, customType: LIVE_CONTEXT_NOTICES,
				data: { version: 1, revision: 0, replyAt: at(200), notices: [{ content: "no-store-anchored", timestamp: at(199), kind: "size" }] },
			},
			annotationEntry({
				id: "annot-missing-ns", parentId: null, annotId: "lc-000000000088", entryId: "gone-entry",
				contentHash: "0".repeat(64), role: "user", title: "Missing source", retention: "pin",
				createdAt: new Date(at(50)).toISOString(),
			}),
		]);
		liveContextExtension(noStoreHarness.pi, { editingMode: "clm" });
		await emit(noStoreHarness, "session_tree", {});
		const noStoreOut = await contextMessages(noStoreHarness, [sys0, u0, postReply, uAfter], "context_with_system");
		assertAnchoredBefore(noStoreOut, "no-store-anchored", postReply.timestamp!, "no-store path weaves anchored notices");
		assert.equal(noStoreOut.filter((m) => m.customType === "live-context-notice" && String(m.content).includes("Pin unavailable")).length, 1);

		const nsReply: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "ns-ack" }], stopReason: "stop", timestamp: at(250) };
		await emit(noStoreHarness, "message_end", { message: nsReply });
		const noStoreOut2 = await contextMessages(noStoreHarness, [sys0, u0, postReply, uAfter, nsReply], "context_with_system");
		assert.equal(noStoreOut2.filter((m) => m.customType === "live-context-notice" && String(m.content).includes("Pin unavailable")).length, 1);
	});

	test("replaces carried budget notice when a higher tier crosses, and accounts for anchored notice tokens in status before first request", async () => {
		const at = (n: number) => 1_750_000_500_000 + n * 1000;
		const u0: LiveContextMessage = { role: "user", content: "start", timestamp: at(1) };

		await withClmSession({
			config: { budget: { contextBudget: 1000, reserve: 100, remindAtFractions: [0.5, 0.75] } },
			model: { contextWindow: 100_000 }, emptySystemPrompt: true,
		}, async (harness) => {
			const a550: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "r1" }], stopReason: "stop", timestamp: at(2), usage: { input: 550, output: 10, cacheRead: 0, cacheWrite: 0 } };
			assert.ok((await contextMessages(harness, [u0, a550])).some((m) => String(m.content).includes("crossed 50%")));
			await emit(harness, "message_end", { message: { role: "assistant", stopReason: "error", content: [], timestamp: at(3) } });

			const a800: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "r2" }], stopReason: "stop", timestamp: at(4), usage: { input: 800, output: 10, cacheRead: 0, cacheWrite: 0 } };
			const second = await contextMessages(harness, [u0, a550, a800]);
			const budgetMsgs = second.filter((m) => m.customType === "live-context-notice" && String(m.content).includes("[CLM BUDGET]"));
			assert.equal(budgetMsgs.length, 1, "higher-tier budget notice replaces carried lower-tier budget notice");
			assert.match(String(budgetMsgs[0]!.content), /crossed 75%/);
		});

		const bigReply: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "ok" }], stopReason: "stop", timestamp: at(10) };
		const branch = [
			{ type: "message", id: "m-u", parentId: null, timestamp: new Date(at(1)).toISOString(), message: u0 },
			{
				type: "custom", id: "nt-big", parentId: "m-u", timestamp: new Date(at(9)).toISOString(),
				customType: LIVE_CONTEXT_NOTICES,
				data: { version: 1, revision: 0, replyAt: at(10), notices: [{ content: "A".repeat(4000), timestamp: at(9), kind: "pin-restore" }] },
			},
			{ type: "message", id: "m-a", parentId: "nt-big", timestamp: new Date(at(10)).toISOString(), message: bigReply },
		];
		await withClmSession({
			branch, config: { budget: { contextBudget: 10_000, reserve: 100 } },
			reason: "resume", model: { contextWindow: 100_000 }, emptySystemPrompt: true, leafToEnd: true,
		}, async (resumed) => {
			await resumed.commands.get("clm").handler("status", resumed.ctx);
			assert.match(resumed.notifications.at(-1) ?? "", /1(?:\.\d)?k|1,\d{3}/, "status before first context includes anchored notice tokens");

			await resumed.commands.get("clm").handler("off", resumed.ctx);
			await resumed.commands.get("clm").handler("status", resumed.ctx);
			assert.doesNotMatch(resumed.notifications.at(-1) ?? "", /1(?:\.\d)?k|1,\d{3}/, "disabled CLM status must not count anchored notices");
		});
	});

	test("historical checkpoint revival (originRevision stepping back) retains prior revision anchored notices", async () => {
		const at = (n: number) => 1_750_000_600_000 + n * 1000;
		const { u0, a0, failure, u1, editCall, editRes, stateEntry } = createRebaseFixture(at);
		const postReply: LiveContextMessage = { role: "assistant", content: [{ type: "text", text: "reply under rev 1" }], stopReason: "stop", timestamp: at(200) };
		const uAfter: LiveContextMessage = { role: "user", content: "after revival", timestamp: at(201) };
		// Rev 1 checkpoint + anchored notice, then rev 2 reset; resume revives r1 as r3 with originRevision=1.
		const branch = [
			stateEntry,
			{
				type: "custom", id: "nt-1", parentId: "st-1", customType: LIVE_CONTEXT_NOTICES,
				data: { version: 1, revision: 1, replyAt: at(200), notices: [{ content: "[CLM BUDGET] rev1 survives revival", timestamp: at(199), kind: "budget" }] },
			},
			{
				type: "custom", id: "st-2", parentId: "nt-1", customType: LIVE_CONTEXT_STATE,
				data: { version: 1, enabled: true, revision: 2, lastOutcome: { kind: "reset", message: PROJECTION_PREFIX_MISMATCH_REASON, at: new Date(at(250)).toISOString() } },
			},
		];
		await withClmSession({ branch, reason: "resume" }, async (harness) => {
			const out = await contextMessages(harness, [u0, a0, failure, u1, editCall, editRes, postReply, uAfter]);
			const noticeIdx = out.findIndex((m) => m.customType === "live-context-notice" && String(m.content).includes("rev1 survives revival"));
			assert.ok(noticeIdx >= 0 && noticeIdx === out.indexOf(postReply) - 1, "revived checkpoint keeps rev 1 anchored notice");
		});
	});
});
