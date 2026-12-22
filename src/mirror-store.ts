import { chmod, lstat, mkdir, mkdtemp, readdir, readFile, rename, rm, rmdir, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { threadId } from "node:worker_threads";

const STALE_MIRROR_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const STALE_LOCK_AGE_MS = 60 * 1000;
const OWNER_FILE = ".owner.json";
const ACTIVE_TOKENS_SYMBOL = Symbol.for("pi-clm.mirror-store.active-tokens");

interface MirrorOwner {
	version: 1;
	pid: number;
	token: string;
	/** Worker thread id within `pid`, preventing same-PID worker realms from reclaiming each other. */
	threadId?: number;
}

export interface MirrorStoreCreateOptions {
	/** Additional directories (such as legacy `os.tmpdir()`) to sweep for stale mirrors. */
	legacyParentDirectories?: readonly string[];
}

function activeTokens(): Set<string> {
	const host = globalThis as Record<PropertyKey, unknown>;
	let tokens = host[ACTIVE_TOKENS_SYMBOL] as Set<string> | undefined;
	if (!tokens) {
		tokens = new Set<string>();
		host[ACTIVE_TOKENS_SYMBOL] = tokens;
	}
	return tokens;
}

function safeSessionId(sessionId: string): string {
	const safe = sessionId.replace(/[^a-zA-Z0-9_-]/g, "-").slice(0, 48);
	return safe || "session";
}

function sessionDirName(sessionId: string): string {
	const hash = createHash("sha256").update(sessionId).digest("hex").slice(0, 8);
	return `pi-live-context-${safeSessionId(sessionId)}-${hash}`;
}

function isProcessAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch (error) {
		return (error as NodeJS.ErrnoException).code !== "ESRCH";
	}
}

function isOwnerAlive(owner: MirrorOwner): boolean {
	if (owner.pid === process.pid) {
		if (owner.threadId !== undefined && owner.threadId !== threadId) return true;
		return activeTokens().has(owner.token);
	}
	return isProcessAlive(owner.pid);
}

async function readOwnerFile(filePath: string): Promise<MirrorOwner | undefined> {
	try {
		const raw = await readFile(filePath, "utf8");
		const parsed = JSON.parse(raw) as Partial<MirrorOwner>;
		if (
			parsed &&
			parsed.version === 1 &&
			typeof parsed.pid === "number" &&
			Number.isInteger(parsed.pid) &&
			parsed.pid > 0 &&
			typeof parsed.token === "string" &&
			parsed.token.length > 0 &&
			(parsed.threadId === undefined || (typeof parsed.threadId === "number" && Number.isInteger(parsed.threadId) && parsed.threadId >= 0))
		) {
			return {
				version: 1,
				pid: parsed.pid,
				token: parsed.token,
				...(parsed.threadId !== undefined ? { threadId: parsed.threadId } : {}),
			};
		}
		return undefined;
	} catch {
		return undefined;
	}
}

async function readOwner(directory: string): Promise<MirrorOwner | undefined> {
	return readOwnerFile(join(directory, OWNER_FILE));
}

async function writeOwner(directory: string, owner: MirrorOwner): Promise<void> {
	const targetPath = join(directory, OWNER_FILE);
	const tempPath = join(directory, `.owner.${randomUUID()}.tmp`);
	try {
		await writeFile(tempPath, JSON.stringify(owner), { encoding: "utf8", mode: 0o600, flag: "wx" });
		await rename(tempPath, targetPath);
		await chmod(targetPath, 0o600);
	} catch (error) {
		await rm(tempPath, { force: true }).catch(() => undefined);
		throw error;
	}
}

async function sleep(ms: number): Promise<void> {
	await new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Serialize create/reclaim/cleanup on one deterministic directory across processes by
 * atomically publishing a pre-populated staging directory (`owner-<lockToken>.json`) onto
 * `lockDirectory` via `rename()`. Because POSIX `rename(nonEmptyDir, existingNonEmptyDir)`
 * fails atomically with `ENOTEMPTY`/`EEXIST` and `lockDirectory` is never published empty,
 * concurrent acquirers and stale-lock sweepers can never produce dual ownership.
 */
async function withDirLock<T>(
	lockDirectory: string,
	fn: () => Promise<T>,
	retries = 0,
): Promise<{ acquired: true; value: T } | { acquired: false }> {
	const parent = dirname(lockDirectory);
	for (let attempt = 0; attempt <= retries; attempt++) {
		const lockToken = randomUUID();
		const lockOwner: MirrorOwner = { version: 1, pid: process.pid, token: lockToken, threadId };
		const stagingDir = join(parent, `.pi-live-context-lockstage-${lockToken}`);
		const stagingOwnerPath = join(stagingDir, `owner-${lockToken}.json`);
		const lockOwnerPath = join(lockDirectory, `owner-${lockToken}.json`);
		activeTokens().add(lockToken);
		try {
			await mkdir(stagingDir, { mode: 0o700 });
			await writeFile(stagingOwnerPath, JSON.stringify(lockOwner), { encoding: "utf8", mode: 0o600, flag: "wx" });
			try {
				await rename(stagingDir, lockDirectory);
			} catch (error) {
				const code = (error as NodeJS.ErrnoException).code;
				await rm(stagingDir, { recursive: true, force: true }).catch(() => undefined);
				activeTokens().delete(lockToken);
				if (code === "ENOTEMPTY" || code === "EEXIST" || code === "EPERM" || code === "EACCES") {
					if (attempt < retries) {
						await sleep(20);
						continue;
					}
				}
				return { acquired: false };
			}
		} catch {
			await rm(stagingDir, { recursive: true, force: true }).catch(() => undefined);
			activeTokens().delete(lockToken);
			return { acquired: false };
		}
		try {
			const current = await readOwnerFile(lockOwnerPath);
			if (current?.token !== lockToken) {
				return { acquired: false };
			}
			return { acquired: true, value: await fn() };
		} finally {
			try {
				await rm(lockOwnerPath, { force: true }).catch(() => undefined);
				await rmdir(lockDirectory).catch(() => undefined);
			} finally {
				activeTokens().delete(lockToken);
			}
		}
	}
	return { acquired: false };
}

async function removeDirectoryAtomically(directory: string): Promise<void> {
	const trash = join(dirname(directory), `.pi-live-context-trash-${randomUUID()}`);
	try {
		await rename(directory, trash);
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
		throw error;
	}
	await rm(trash, { recursive: true, force: true }).catch(() => undefined);
}

/**
 * Best-effort removal of mirror directories left behind by sessions that never reached
 * shutdown. Live sessions rewrite their mirror every turn and record a live owner PID, so
 * directories whose owner is alive or whose mtime is recent are never touched.
 */
async function sweepStaleMirrors(parentDirectory: string, keepDirectory: string, maxAgeMs: number): Promise<void> {
	let names: string[];
	try {
		names = await readdir(parentDirectory);
	} catch {
		return;
	}
	const now = Date.now();
	const cutoff = now - maxAgeMs;
	const lockCutoff = now - STALE_LOCK_AGE_MS;
	for (const name of names) {
		const entryPath = join(parentDirectory, name);
		if (name.startsWith(".pi-live-context-trash-")) {
			try {
				const info = await lstat(entryPath);
				if (info.isDirectory() && info.mtimeMs < lockCutoff) {
					await rm(entryPath, { recursive: true, force: true }).catch(() => undefined);
				}
			} catch {
				// Ignored: opportunistic hygiene only.
			}
			continue;
		}
		if (name.startsWith(".pi-live-context-lockstage-")) {
			try {
				const info = await lstat(entryPath);
				if (!info.isDirectory() || info.mtimeMs >= lockCutoff) continue;
				const children = await readdir(entryPath);
				let live = false;
				for (const child of children) {
					if (!child.startsWith("owner-") || !child.endsWith(".json")) continue;
					const stageOwner = await readOwnerFile(join(entryPath, child));
					if (stageOwner && isOwnerAlive(stageOwner)) {
						live = true;
						break;
					}
				}
				// Never touch a staging dir held by a live process, and always rename dead staging
				// dirs out of the way atomically before recursive removal so no empty dir is ever renamed live.
				if (live) continue;
				await removeDirectoryAtomically(entryPath).catch(() => undefined);
			} catch {
				// Ignored: opportunistic hygiene only.
			}
			continue;
		}
		if (name.startsWith(".pi-live-context-") && name.endsWith(".lock")) {
			try {
				const info = await lstat(entryPath);
				if (!info.isDirectory() || info.mtimeMs >= lockCutoff) continue;
				const children = await readdir(entryPath);
				let safeToRemove = true;
				const removableChildren: string[] = [];
				for (const child of children) {
					const childPath = join(entryPath, child);
					const childInfo = await lstat(childPath).catch(() => undefined);
					if (!childInfo || !childInfo.isFile()) {
						safeToRemove = false;
						break;
					}
					if (child.startsWith("owner-") && child.endsWith(".json")) {
						const lockOwner = await readOwnerFile(childPath);
						// Never break a lock held by a live process, regardless of elapsed time.
						if (lockOwner && isOwnerAlive(lockOwner)) {
							safeToRemove = false;
							break;
						}
						// Unparseable owner file may still be mid-write unless itself stale.
						if (!lockOwner && childInfo.mtimeMs >= lockCutoff) {
							safeToRemove = false;
							break;
						}
						removableChildren.push(childPath);
					} else if (childInfo.mtimeMs < lockCutoff) {
						removableChildren.push(childPath);
					} else {
						safeToRemove = false;
						break;
					}
				}
				if (!safeToRemove) continue;
				for (const childPath of removableChildren) {
					await unlink(childPath).catch(() => undefined);
				}
				// `rmdir` only removes an empty directory, so a concurrently acquired live lock is untouched.
				await rmdir(entryPath).catch(() => undefined);
			} catch {
				// Ignored: opportunistic hygiene only.
			}
			continue;
		}
		if (!name.startsWith("pi-live-context-")) continue;
		if (entryPath === keepDirectory) continue;
		try {
			const info = await lstat(entryPath);
			if (!info.isDirectory() || info.mtimeMs >= cutoff) continue;
			const lockDirectory = join(parentDirectory, `.${name}.lock`);
			await withDirLock(lockDirectory, async () => {
				const rechecked = await lstat(entryPath).catch(() => undefined);
				if (!rechecked || !rechecked.isDirectory() || rechecked.mtimeMs >= cutoff) return;
				const owner = await readOwner(entryPath);
				if (owner && isOwnerAlive(owner)) return;
				await removeDirectoryAtomically(entryPath);
			});
		} catch {
			// Ignored: sweeping is opportunistic hygiene only.
		}
	}
}

export class MirrorStore {
	readonly directory: string;
	readonly filePath: string;
	private readonly token: string;
	private readonly lockDirectory?: string;
	private disposed = false;

	private constructor(directory: string, token: string, lockDirectory?: string) {
		this.directory = directory;
		this.filePath = join(directory, "LIVE_CONTEXT.md");
		this.token = token;
		this.lockDirectory = lockDirectory;
	}

	static async create(
		sessionId: string,
		parentDirectory = tmpdir(),
		staleAgeMs = STALE_MIRROR_AGE_MS,
		options: MirrorStoreCreateOptions = {},
	): Promise<MirrorStore> {
		if (parentDirectory !== tmpdir()) {
			await mkdir(parentDirectory, { recursive: true, mode: 0o700 });
			await chmod(parentDirectory, 0o700).catch(() => undefined);
		}
		const dirName = sessionDirName(sessionId);
		const mainDir = join(parentDirectory, dirName);
		const lockDir = join(parentDirectory, `.${dirName}.lock`);
		const token = randomUUID();
		const owner: MirrorOwner = { version: 1, pid: process.pid, token, threadId };
		// Register before owner.json becomes visible so concurrent same-process readers see it live.
		activeTokens().add(token);

		let directory: string | undefined;
		let lockDirectory: string | undefined;
		try {
			const claimed = await withDirLock(lockDir, async () => {
				const existing = await lstat(mainDir).catch((error: NodeJS.ErrnoException) => {
					if (error.code === "ENOENT") return undefined;
					throw error;
				});
				if (existing) {
					if (!existing.isDirectory()) return false;
					const currentOwner = await readOwner(mainDir);
					if (!currentOwner || isOwnerAlive(currentOwner)) {
						return false;
					}
					await removeDirectoryAtomically(mainDir);
				}
				await mkdir(mainDir, { mode: 0o700 });
				try {
					await chmod(mainDir, 0o700);
					await writeOwner(mainDir, owner);
				} catch (error) {
					await removeDirectoryAtomically(mainDir).catch(() => undefined);
					throw error;
				}
				return true;
			});

			if (claimed.acquired && claimed.value) {
				directory = mainDir;
				lockDirectory = lockDir;
			} else {
				const randomDir = await mkdtemp(join(parentDirectory, `${dirName}-`));
				try {
					await chmod(randomDir, 0o700);
					await writeOwner(randomDir, owner);
				} catch (error) {
					await removeDirectoryAtomically(randomDir).catch(() => undefined);
					throw error;
				}
				directory = randomDir;
			}
		} catch (error) {
			if (directory) {
				await removeDirectoryAtomically(directory).catch(() => undefined);
			}
			activeTokens().delete(token);
			throw error;
		}

		await sweepStaleMirrors(parentDirectory, directory, staleAgeMs).catch(() => undefined);
		for (const legacy of options.legacyParentDirectories ?? []) {
			if (legacy && legacy !== parentDirectory) {
				await sweepStaleMirrors(legacy, directory, staleAgeMs).catch(() => undefined);
			}
		}
		return new MirrorStore(directory, token, lockDirectory);
	}

	async write(content: string): Promise<void> {
		if (this.disposed) throw new Error("Mirror store has been disposed.");
		const temporaryPath = join(this.directory, `.${basename(this.filePath)}.${randomUUID()}.tmp`);
		try {
			await writeFile(temporaryPath, content, { encoding: "utf8", mode: 0o600, flag: "wx" });
			await rename(temporaryPath, this.filePath);
			await chmod(this.filePath, 0o600);
		} catch (error) {
			await rm(temporaryPath, { force: true }).catch(() => undefined);
			throw error;
		}
	}

	async read(): Promise<string | undefined> {
		if (this.disposed) return undefined;
		try {
			return await readFile(this.filePath, "utf8");
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
			throw error;
		}
	}

	async cleanup(): Promise<void> {
		if (this.disposed) return;
		this.disposed = true;
		const removeIfOwned = async (): Promise<void> => {
			const currentOwner = await readOwner(this.directory);
			if (!currentOwner || currentOwner.token !== this.token) return;
			await removeDirectoryAtomically(this.directory);
		};
		try {
			if (this.lockDirectory) {
				const locked = await withDirLock(this.lockDirectory, removeIfOwned, 20);
				if (!locked.acquired) {
					// Safe fallback while `this.token` is still registered in `activeTokens()` and
					// our PID is alive: no other store or sweeper can reclaim `this.directory`
					// until `finally` unregisters the token.
					await removeIfOwned();
				}
			} else {
				await removeIfOwned();
			}
		} finally {
			activeTokens().delete(this.token);
		}
	}
}
