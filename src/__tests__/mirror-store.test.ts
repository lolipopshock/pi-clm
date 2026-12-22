import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { describe, test } from "node:test";
import { access, lstat, mkdir, mkdtemp, readFile, rm, stat, symlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { MirrorStore } from "../mirror-store.ts";

const execFileAsync = promisify(execFile);

async function withParent<T>(fn: (parent: string) => Promise<T>): Promise<T> {
	const parent = await mkdtemp(join(tmpdir(), "live-context-store-test-"));
	try {
		return await fn(parent);
	} finally {
		await rm(parent, { recursive: true, force: true });
	}
}

describe("MirrorStore", () => {
	test("writes atomically with private directory and file modes", async () => {
		await withParent(async (parent) => {
			const store = await MirrorStore.create("session/with unsafe chars", parent);
			await store.write("revision one");
			assert.equal(await store.read(), "revision one");
			assert.equal(await readFile(store.filePath, "utf8"), "revision one");
			assert.equal((await stat(store.directory)).mode & 0o777, 0o700);
			assert.equal((await stat(store.filePath)).mode & 0o777, 0o600);

			await store.write("revision two");
			assert.equal(await store.read(), "revision two");
			await store.cleanup();
			await assert.rejects(access(store.directory));
		});
	});

	test("reuses the exact deterministic mirror path across clean resume or reload", async () => {
		await withParent(async (parent) => {
			const first = await MirrorStore.create("01a27285-0356-715a-a9af-bbaa04cb969c", parent);
			const firstPath = first.filePath;
			await first.write("before resume");
			await first.cleanup();

			const second = await MirrorStore.create("01a27285-0356-715a-a9af-bbaa04cb969c", parent);
			try {
				assert.equal(second.filePath, firstPath);
				await second.write("after resume");
				assert.equal(await second.read(), "after resume");
			} finally {
				await second.cleanup();
			}
		});
	});

	test("distinct session IDs sharing a 48-character prefix do not collide", async () => {
		await withParent(async (parent) => {
			const prefix = "a".repeat(48);
			const left = await MirrorStore.create(`${prefix}-one`, parent);
			const right = await MirrorStore.create(`${prefix}-two`, parent);
			try {
				assert.notEqual(left.directory, right.directory);
				await left.write("left");
				await right.write("right");
				assert.equal(await left.read(), "left");
				assert.equal(await right.read(), "right");
			} finally {
				await Promise.all([left.cleanup(), right.cleanup()]);
			}
		});
	});

	test("uses unique directories for concurrent sessions", async () => {
		await withParent(async (parent) => {
			const left = await MirrorStore.create("same-session", parent);
			const right = await MirrorStore.create("same-session", parent);
			assert.notEqual(left.directory, right.directory);
			await Promise.all([left.cleanup(), right.cleanup()]);
		});
	});

	test("reclaims a deterministic directory left behind by a dead PID", async () => {
		await withParent(async (parent) => {
			const seed = await MirrorStore.create("crashed-session", parent);
			const expectedDir = seed.directory;
			const expectedFile = seed.filePath;
			await seed.cleanup();

			await mkdir(expectedDir, { mode: 0o700 });
			await writeFile(join(expectedDir, "LIVE_CONTEXT.md"), "stale body");
			await writeFile(join(expectedDir, ".owner.json"), JSON.stringify({ version: 1, pid: 999_999_999, token: "dead-token" }));

			const reclaimed = await MirrorStore.create("crashed-session", parent);
			try {
				assert.equal(reclaimed.directory, expectedDir);
				assert.equal(reclaimed.filePath, expectedFile);
				await reclaimed.write("fresh body");
				assert.equal(await reclaimed.read(), "fresh body");
			} finally {
				await reclaimed.cleanup();
			}
		});
	});

	test("falls back to a unique directory instead of following a symlink at the deterministic path", async () => {
		await withParent(async (parent) => {
			const seed = await MirrorStore.create("symlink-session", parent);
			const deterministicDir = seed.directory;
			await seed.cleanup();

			const target = join(parent, "victim");
			await mkdir(target, { mode: 0o700 });
			await writeFile(join(target, "keep.txt"), "precious");
			await symlink(target, deterministicDir);

			const store = await MirrorStore.create("symlink-session", parent);
			try {
				assert.notEqual(store.directory, deterministicDir);
				assert.equal((await lstat(deterministicDir)).isSymbolicLink(), true);
				assert.equal(await readFile(join(target, "keep.txt"), "utf8"), "precious");
			} finally {
				await store.cleanup();
			}
		});
	});

	test("cleanup refuses to remove a directory whose owner token no longer matches", async () => {
		await withParent(async (parent) => {
			const store = await MirrorStore.create("token-guarded", parent);
			await store.write("content");
			await writeFile(join(store.directory, ".owner.json"), JSON.stringify({ version: 1, pid: process.pid, token: "another-owner" }));
			await store.cleanup();
			assert.equal(await readFile(store.filePath, "utf8"), "content");
		});
	});

	test("creation sweeps stale mirror directories and keeps recent or live-owned ones", async () => {
		await withParent(async (parent) => {
			const stale = join(parent, "pi-live-context-crashed-abc123");
			await mkdir(stale);
			await writeFile(join(stale, "LIVE_CONTEXT.md"), "orphaned");
			const past = new Date(Date.now() - 8 * 24 * 60 * 60 * 1000);
			await utimes(stale, past, past);

			const liveOld = join(parent, "pi-live-context-live-old-12345678");
			await mkdir(liveOld);
			await writeFile(join(liveOld, ".owner.json"), JSON.stringify({ version: 1, pid: process.pid, token: "live-old-token" }));
			await utimes(liveOld, past, past);

			const recent = join(parent, "pi-live-context-running-def456");
			await mkdir(recent);
			const unrelated = join(parent, "unrelated-directory");
			await mkdir(unrelated);

			const store = await MirrorStore.create("session", parent);
			await assert.rejects(access(stale));
			// liveOld has pid === process.pid but its token is not in activeTokens, so it is treated as abandoned and swept.
			await assert.rejects(access(liveOld));
			await assert.doesNotReject(access(recent));
			await assert.doesNotReject(access(unrelated));
			await store.cleanup();
		});
	});

	test("reclaims a same-PID directory whose owner token is no longer active (e.g. PID-1 restart or uncleaned reload)", async () => {
		await withParent(async (parent) => {
			const seed = await MirrorStore.create("same-pid-stale", parent);
			const expectedDir = seed.directory;
			await seed.cleanup();

			await mkdir(expectedDir, { mode: 0o700 });
			await writeFile(join(expectedDir, ".owner.json"), JSON.stringify({ version: 1, pid: process.pid, token: "abandoned-same-pid" }));

			const reclaimed = await MirrorStore.create("same-pid-stale", parent);
			try {
				assert.equal(reclaimed.directory, expectedDir);
			} finally {
				await reclaimed.cleanup();
			}
		});
	});

	test("falls back immediately when the sibling .lock directory is held, and sweeps stale locks, trash, and legacy parents", async () => {
		await withParent(async (parent) => {
			await withParent(async (legacyParent) => {
				const seed = await MirrorStore.create("locked-session", parent);
				const dirName = seed.directory.split(/[\\/]/).at(-1)!;
				const activeLock = join(parent, `.${dirName}.lock`);
				await seed.cleanup();

				// Active (non-empty) lock forces immediate fallback to a unique random directory without touching mainDir.
				await mkdir(activeLock, { mode: 0o700 });
				await writeFile(join(activeLock, "owner-active.json"), JSON.stringify({ version: 1, pid: process.ppid, token: "active" }));
				const staleLock = join(parent, ".pi-live-context-stale-00000000.lock");
				const liveOldLock = join(parent, ".pi-live-context-live-00000001.lock");
				const staleTrash = join(parent, ".pi-live-context-trash-old");
				const staleLockstage = join(parent, ".pi-live-context-lockstage-dead");
				const liveOldLockstage = join(parent, ".pi-live-context-lockstage-live");
				const legacyOld = join(legacyParent, "pi-live-context-legacy-abc123");
				await mkdir(staleLock, { mode: 0o700 });
				await writeFile(join(staleLock, "owner-dead-lock.json"), JSON.stringify({ version: 1, pid: 999_999_999, token: "dead-lock" }));
				await mkdir(liveOldLock, { mode: 0o700 });
				await writeFile(join(liveOldLock, "owner-live-parent-lock.json"), JSON.stringify({ version: 1, pid: process.ppid, token: "live-parent-lock" }));
				await mkdir(staleTrash, { mode: 0o700 });
				await mkdir(staleLockstage, { mode: 0o700 });
				await writeFile(join(staleLockstage, "owner-dead-stage.json"), JSON.stringify({ version: 1, pid: 999_999_999, token: "dead-stage" }));
				await mkdir(liveOldLockstage, { mode: 0o700 });
				await writeFile(join(liveOldLockstage, "owner-live-stage.json"), JSON.stringify({ version: 1, pid: process.ppid, token: "live-stage" }));
				await mkdir(legacyOld, { mode: 0o700 });
				const twoMinAgo = new Date(Date.now() - 2 * 60 * 1000);
				const eightDaysAgo = new Date(Date.now() - 8 * 24 * 60 * 60 * 1000);
				await utimes(staleLock, twoMinAgo, twoMinAgo);
				await utimes(liveOldLock, twoMinAgo, twoMinAgo);
				await utimes(staleTrash, twoMinAgo, twoMinAgo);
				await utimes(staleLockstage, twoMinAgo, twoMinAgo);
				await utimes(liveOldLockstage, twoMinAgo, twoMinAgo);
				await utimes(legacyOld, eightDaysAgo, eightDaysAgo);

				const fallback = await MirrorStore.create("locked-session", parent, undefined, {
					legacyParentDirectories: [legacyParent],
				});
				try {
					assert.notEqual(fallback.directory, seed.directory);
					await assert.doesNotReject(access(activeLock), "fresh lock must not be swept");
					await assert.doesNotReject(access(liveOldLock), "old lock held by a live PID must NEVER be broken");
					await assert.doesNotReject(access(liveOldLockstage), "old lockstage held by a live PID must NEVER be swept");
					await assert.rejects(access(staleLock), "stale >60s dead-owner lock must be swept");
					await assert.rejects(access(staleTrash), "stale >60s trash must be swept");
					await assert.rejects(access(staleLockstage), "stale >60s dead lockstage must be swept");
					await assert.rejects(access(legacyOld), "stale legacy tmpdir mirror must be swept");
				} finally {
					await fallback.cleanup();
					await rm(activeLock, { recursive: true, force: true });
					await rm(liveOldLock, { recursive: true, force: true });
					await rm(liveOldLockstage, { recursive: true, force: true });
				}
			});
		});
	});

	test("cleanup still removes an owned deterministic directory if the sibling lock is stuck", async () => {
		await withParent(async (parent) => {
			const store = await MirrorStore.create("stuck-lock-cleanup", parent);
			await store.write("sensitive transcript");
			const dirName = store.directory.split(/[\\/]/).at(-1)!;
			const lockPath = join(parent, `.${dirName}.lock`);
			await mkdir(lockPath, { mode: 0o700 });
			await writeFile(join(lockPath, "owner-stuck.json"), JSON.stringify({ version: 1, pid: process.ppid, token: "stuck" }));
			try {
				await store.cleanup();
				await assert.rejects(access(store.directory), "owned mirror dir must be deleted even when lock acquisition times out");
			} finally {
				await rm(lockPath, { recursive: true, force: true });
			}
		});
	});

	test("multi-process contention never shares or deletes a live sibling's directory", async () => {
		await withParent(async (parent) => {
			const seed = await MirrorStore.create("race-session", parent);
			const deterministicDir = seed.directory;
			await seed.cleanup();
			// Plant a dead-PID directory so both child processes race to reclaim it simultaneously.
			await mkdir(deterministicDir, { mode: 0o700 });
			await writeFile(join(deterministicDir, ".owner.json"), JSON.stringify({ version: 1, pid: 999_999_999, token: "dead-race" }));

			const workerScript = `
				import { access, writeFile } from "node:fs/promises";
				import { join } from "node:path";
				import { MirrorStore } from ${JSON.stringify(new URL("../mirror-store.ts", import.meta.url).href)};
				(async () => {
					const [parent, idx] = [process.argv[1], process.argv[2]];
					const store = await MirrorStore.create("race-session", parent);
					await store.write("worker-" + process.pid);
					await writeFile(join(parent, "ready-" + idx), "1");
					const releasePath = join(parent, "release");
					for (let i = 0; i < 400; i++) {
						try { await access(releasePath); break; } catch { await new Promise((r) => setTimeout(r, 10)); }
					}
					const readBack = await store.read();
					const dir = store.directory;
					await store.cleanup();
					console.log(JSON.stringify({ dir, readBack, expected: "worker-" + process.pid }));
				})();
			`;
			const tsxBin = join(process.cwd(), "node_modules", ".bin", "tsx");
			const workers = [0, 1, 2].map((idx) => execFileAsync(tsxBin, ["-e", workerScript, parent, String(idx)]));
			// Wait until all 3 workers simultaneously hold their mirror directories before releasing them.
			for (let attempt = 0; attempt < 400; attempt++) {
				const ready = await Promise.all([0, 1, 2].map((idx) => access(join(parent, `ready-${idx}`)).then(() => true, () => false)));
				if (ready.every(Boolean)) break;
				await new Promise((resolve) => setTimeout(resolve, 10));
			}
			await writeFile(join(parent, "release"), "go");
			const results = await Promise.all(workers);
			const parsed = results.map((res) => JSON.parse(res.stdout.trim()) as { dir: string; readBack: string; expected: string });
			const dirs = new Set(parsed.map((item) => item.dir));
			assert.equal(dirs.size, 3, "every concurrent process must hold a distinct mirror directory");
			assert.ok(dirs.has(deterministicDir), "exactly one contender claims the deterministic directory");
			for (const item of parsed) {
				assert.equal(item.readBack, item.expected, "sibling writes must never overwrite or delete each other");
			}
		});
	});

	test("cleanup is idempotent and disposed stores reject writes", async () => {
		await withParent(async (parent) => {
			const store = await MirrorStore.create("session", parent);
			await store.cleanup();
			await store.cleanup();
			assert.equal(await store.read(), undefined);
			await assert.rejects(store.write("late write"), /disposed/);
		});
	});
});
