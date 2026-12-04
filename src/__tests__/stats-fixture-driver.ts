/**
 * A synthetic two-process session driven through the extension's hooks with a mocked clock:
 * measured requests with growing prefixes, a response without usage, pressure reminders, the
 * overflow guard, a user reset, native compactions with and without usage, two agent runs, a
 * shutdown and a resume that continues the prefix trie. Used to check that the stats script
 * (docs/examples/clm_stats.py) reproduces, from the session file alone, the stats file the
 * extension used to write live (fixtures/stats-session.expected.clm-stats.json was generated
 * by the live writer of the FLOPs meter before the recorder replaced it).
 */

import { mock } from "node:test";

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

type Handler = (event: any, ctx: any) => any;

export const FIXTURE_SESSION_ID = "fixture-session";
export const FIXTURE_START_MS = Date.UTC(2026, 11, 1, 2, 0, 0);

interface DriverHarness {
	pi: ExtensionAPI;
	ctx: any;
	handlers: Map<string, Handler[]>;
	commands: Map<string, any>;
	branch: any[];
}

function harness(branch: any[], sessionFile: string): DriverHarness {
	const handlers = new Map<string, Handler[]>();
	const commands = new Map<string, any>();
	let nextId = branch.length;
	const append = (entry: any) => {
		nextId += 1;
		branch.push({ id: `e${nextId}`, parentId: branch.at(-1)?.id ?? null, timestamp: new Date().toISOString(), ...entry });
	};
	const pi = {
		on(name: string, handler: Handler) {
			handlers.set(name, [...(handlers.get(name) ?? []), handler]);
		},
		registerCommand(name: string, command: any) {
			commands.set(name, command);
		},
		registerTool() {},
		appendEntry(customType: string, data: unknown) {
			append({ type: "custom", customType, data });
		},
		sendUserMessage() {},
	} as unknown as ExtensionAPI;
	const ctx = {
		mode: "rpc",
		hasUI: false,
		cwd: process.cwd(),
		model: { id: "qwen3.6-27b", provider: "vllm", contextWindow: 65_536, maxTokens: 4096 },
		ui: { setStatus() {}, notify() {} },
		sessionManager: {
			getSessionId: () => FIXTURE_SESSION_ID,
			getSessionFile: () => sessionFile,
			getBranch: () => [...branch],
			getEntries: () => [...branch],
			getEntry: (id: string) => branch.find((entry) => entry.id === id),
			buildContextEntries: () => [],
			getTree: () => [],
			getLeafId: () => null,
		},
		getSystemPrompt: () => "system",
		waitForIdle: async () => {},
		isIdle: () => true,
		getContextUsage: () => undefined,
		appendMessage: append,
	};
	return { pi, ctx, handlers, commands, branch };
}

const big = (id: string, size: number) => ({ role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: "z".repeat(size) }], isError: false, timestamp: 3 });
const call = (ids: string[]) => ({ role: "assistant", content: ids.map((id) => ({ type: "toolCall", id, name: "read", arguments: {} })), api: "t", provider: "t", model: "t", usage: { cost: { total: 0 } }, stopReason: "toolUse", timestamp: 2 });
const tools = [{ type: "function", function: { name: "read" } }];
const user = { role: "user", content: "read all", timestamp: 1 };
const m4 = [user, { role: "user", content: "summary", timestamp: 9 }, call(["c4"]), big("c4", 1200)];
const m5 = [...m4, { role: "user", content: "again", timestamp: 10 }];
/** Messages of the session's last request (process 2). */
export const FIXTURE_LAST_MESSAGES = [...m5, { role: "assistant", content: "ok", timestamp: 11 }, { role: "user", content: "more", timestamp: 12 }];

/** The provider payload the driver sends for `messages`. */
export function fixturePayload(messages: unknown[]): unknown {
	return { model: "qwen3.6-27b", messages: structuredClone(messages), tools, max_tokens: 4096 };
}

async function emit(h: DriverHarness, name: string, event: any): Promise<void> {
	for (const handler of h.handlers.get(name) ?? []) await handler(event, h.ctx);
}

/**
 * Drive the session; `register` installs the extension under test on a fresh `pi`. Returns
 * the session file lines (header, model change, then the branch).
 */
export async function runFixtureSession(register: (pi: ExtensionAPI) => void, sessionFile: string): Promise<any[]> {
	mock.timers.enable({ apis: ["Date"], now: FIXTURE_START_MS });
	try {
		const tick = (ms: number) => mock.timers.tick(ms);
		const branch: any[] = [
			{ type: "model_change", id: "e1", parentId: null, timestamp: new Date().toISOString(), provider: "vllm", modelId: "qwen3.6-27b" },
		];
		const header = { type: "session", version: 3, id: FIXTURE_SESSION_ID, timestamp: new Date().toISOString(), cwd: "/fixture" };


		const request = async (h: DriverHarness, messages: any[], usage: Record<string, number> | undefined, latency: number) => {
			h.ctx.getContextUsage = () => undefined;
			await emit(h, "context", { type: "context", messages: structuredClone(messages) });
			await emit(h, "before_provider_request", { type: "before_provider_request", payload: fixturePayload(messages) });
			const startedAt = Date.now();
			tick(latency);
			const message = {
				role: "assistant", content: [], api: "openai-completions", provider: "vllm", model: "qwen3.6-27b",
				usage: usage ? { cacheWrite: 0, totalTokens: 0, cost: { total: 0 }, ...usage } : { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { total: 0 } },
				stopReason: usage ? "toolUse" : "error", timestamp: startedAt,
			};
			await emit(h, "message_end", { type: "message_end", message });
			h.ctx.appendMessage({ type: "message", message });
			tick(7);
		};
		const compaction = async (h: DriverHarness, usage: Record<string, number> | undefined, reason: string) => {
			const entry = { type: "compaction", summary: "s", firstKeptEntryId: "e1", tokensBefore: 50_000, ...(usage ? { usage: { cacheWrite: 0, totalTokens: 0, ...usage } } : {}) };
			h.ctx.appendMessage(entry);
			await emit(h, "session_compact", { type: "session_compact", compactionEntry: branch.at(-1), fromExtension: false, reason, willRetry: false });
			tick(5);
		};

		// Process 1.
		const first = harness(branch, sessionFile);
		register(first.pi);
		await emit(first, "session_start", { type: "session_start", reason: "startup" });
		await emit(first, "before_agent_start", { type: "before_agent_start", systemPrompt: "base", prompt: "read all" });
		const m1 = [user];
		await request(first, m1, { input: 1200, cacheRead: 0, output: 80 }, 900);
		const m2 = [...m1, call(["c1", "c2"]), big("c1", 8000), big("c2", 8000)];
		await request(first, m2, { input: 3300, cacheRead: 1100, output: 60 }, 1300);
		const m3 = [...m2, call(["c3"]), big("c3", 600)];
		await request(first, m3, undefined, 400); // provider error: no usage
		await request(first, m3, { input: 900, cacheRead: 4300, output: 45 }, 1100);
		await first.commands.get("clm").handler("reset", first.ctx);
		await compaction(first, { input: 6000, cacheRead: 2000, output: 700 }, "threshold");
		await request(first, m4, { input: 1500, output: 30 }, 700); // no cacheRead reported
		await emit(first, "agent_end", { type: "agent_end", messages: [] });
		tick(11);
		await compaction(first, undefined, "manual"); // without usage
		await request(first, m5, { input: 200, cacheRead: 1500, output: 20 }, 600);
		await emit(first, "agent_end", { type: "agent_end", messages: [] });
		tick(3);
		await emit(first, "session_shutdown", { type: "session_shutdown", reason: "quit" });
		tick(1000);

		// Process 2: resume and continue the same conversation (reuses process 1's prefixes).
		const second = harness(branch, sessionFile);
		register(second.pi);
		await emit(second, "session_start", { type: "session_start", reason: "resume" });
		await request(second, FIXTURE_LAST_MESSAGES, { input: 120, cacheRead: 1700, output: 15 }, 500);
		await emit(second, "agent_end", { type: "agent_end", messages: [] });
		tick(2);
		await emit(second, "session_shutdown", { type: "session_shutdown", reason: "quit" });
		return [header, ...branch];
	} finally {
		mock.timers.reset();
	}
}
