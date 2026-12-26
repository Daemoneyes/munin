/**
 * Munin × OMP Thin Connector Extension
 *
 * Responsibilities (strictly raw-first & pointer-only, zero concrete fact / L0 wiki injection):
 * 1. Every user turn (`before_agent_start`): pipe `{prompt, repo_scope}` via stdin to
 *    `munin probe` (local FTS5/Vec + `[decision]` gatekeeper, configurable timeout default 1.5s);
 *    inject <=120-token navigation pointers ONLY when approved, else 0 tokens.
 * 2. `agent_end` (60s trailing-edge debounce) & `session_shutdown`: async single-file
 *    `munin ingest-omp --session-file <path>` (zero LLM, serialized via flock).
 *
 * Install via user auto-discovery ONLY:
 *   ~/.omp/agent/extensions/munin-connector/index.ts
 * Do NOT also list this file in ~/.omp/agent/config.yml (avoids double registration).
 */

import { execFile, execFileSync, spawn } from "node:child_process";
import { closeSync, existsSync, openSync, readdirSync, readSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";

type BeforeAgentStartEvent = {
	prompt?: string;
	userPrompt?: string;
	input?: string;
};

type HookContext = {
	cwd?: string;
	sessionId?: string;
	sessionFile?: string;
};

type ExtensionAPI = {
	on(
		event: "before_agent_start",
		handler: (
			event: BeforeAgentStartEvent,
			ctx: HookContext,
		) => Promise<{
			message?: {
				customType: string;
				content: string;
				display: boolean;
				details: Record<string, unknown>;
				attribution: "user" | "agent";
			};
		} | void>,
	): void;
	on(event: "agent_end" | "session_shutdown", handler: (_event: unknown, ctx: HookContext) => Promise<void> | void): void;
};

const HOME = homedir();
const SESSIONS_DIR = process.env.MUNIN_OMP_SESSIONS_DIR || join(HOME, ".omp", "agent", "sessions");
const DATA_DIR = process.env.MUNIN_DATA_DIR || join(HOME, ".local", "share", "munin");
const CANONICAL_REPO =
	process.env.MUNIN_CANONICAL_REPO ||
	(existsSync(join(HOME, "munin-memory"))
		? join(HOME, "munin-memory")
		: join(HOME, "workspace", "private", "munin-memory"));
const DECISION_TIMEOUT = process.env.MUNIN_DECISION_TIMEOUT || "1.5";
const INGEST_DEBOUNCE_MS = 60_000;

function resolveMuninCmd(subArgs: string[]): { cmd: string; args: string[] } {
	if (process.env.MUNIN_BIN) {
		return { cmd: process.env.MUNIN_BIN, args: subArgs };
	}
	const repoDir = process.env.MUNIN_REPO_DIR || join(HOME, "workspace", "private", "munin");
	const venvMunin = join(repoDir, ".venv", "bin", "munin");
	if (existsSync(venvMunin)) {
		return { cmd: venvMunin, args: subArgs };
	}
	if (existsSync(join(repoDir, "pyproject.toml"))) {
		const uvBin = existsSync("/opt/homebrew/bin/uv") ? "/opt/homebrew/bin/uv" : "uv";
		return { cmd: uvBin, args: ["--directory", repoDir, "run", "--no-sync", "munin", ...subArgs] };
	}
	return { cmd: "munin", args: subArgs };
}

function readSessionIdFromFileHeader(sessionFile?: string): string | undefined {
	if (!sessionFile || !existsSync(sessionFile)) return undefined;
	let fd: number | undefined;
	try {
		fd = openSync(sessionFile, "r");
		const buf = Buffer.alloc(2048);
		const n = readSync(fd, buf, 0, buf.length, 0);
		if (n <= 0) return undefined;
		const firstLine = buf.subarray(0, n).toString("utf8").split("\n", 1)[0]?.trim();
		if (!firstLine) return undefined;
		const header = JSON.parse(firstLine) as { id?: unknown; session_id?: unknown };
		const candidate = typeof header.id === "string" ? header.id : typeof header.session_id === "string" ? header.session_id : "";
		return candidate.trim() || undefined;
	} catch {
		return undefined;
	} finally {
		if (fd !== undefined) {
			try {
				closeSync(fd);
			} catch {
				// ignore close error
			}
		}
	}
}

function resolveCurrentSessionId(ctx?: HookContext): string | undefined {
	const direct = typeof ctx?.sessionId === "string" ? ctx.sessionId.trim() : "";
	if (direct) return direct;
	return readSessionIdFromFileHeader(ctx?.sessionFile);
}

function runMunin(subArgs: string[], stdinPayload: string | null, timeoutMs: number): Promise<string> {
	const { promise, resolve: done } = Promise.withResolvers<string>();
	const { cmd, args } = resolveMuninCmd(subArgs);
	const child = execFile(cmd, args, { timeout: timeoutMs, maxBuffer: 256 * 1024 }, (err, stdout) => {
		if (err) {
			done("");
			return;
		}
		done(stdout.trim());
	});
	if (stdinPayload !== null && child.stdin) {
		child.stdin.write(stdinPayload);
		child.stdin.end();
	}
	return promise;
}

const REPO_SCOPE_CACHE = new Map<string, string>();

function normalizeRepoScope(cwd?: string): string {
	const target = resolve(cwd || process.cwd());
	const cached = REPO_SCOPE_CACHE.get(target);
	if (cached) return cached;
	let canonical = target;
	if (existsSync(target)) {
		try {
			const out = execFileSync(
				"git",
				[
					"-c",
					"core.fsmonitor=false",
					"-c",
					"core.autocrlf=false",
					"-C",
					target,
					"rev-parse",
					"--path-format=absolute",
					"--git-common-dir",
				],
				{ timeout: 500, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] },
			).trim();
			if (out) {
				const common = resolve(out);
				canonical = basename(common) === ".git" ? dirname(common) : common;
			}
		} catch {
			// non-git directory or git timeout: keep resolved target path
		}
	}
	const norm = canonical.replace(/^\/+|\/+$/g, "");
	REPO_SCOPE_CACHE.set(target, norm);
	return norm;
}

function findLatestMainSessionFile(sessionsRoot: string): string | null {
	if (!existsSync(sessionsRoot)) return null;
	let latestPath: string | null = null;
	let latestMtime = 0;

	const scanDir = (dir: string, depth: number): void => {
		if (depth > 2) return;
		let entries;
		try {
			entries = readdirSync(dir, { withFileTypes: true });
		} catch {
			return;
		}
		for (const ent of entries) {
			const full = join(dir, ent.name);
			if (ent.isDirectory() && depth < 1) {
				scanDir(full, depth + 1);
			} else if (ent.isFile() && ent.name.endsWith(".jsonl") && ent.name !== "changes.jsonl") {
				try {
					const st = statSync(full);
					if (st.mtimeMs > latestMtime) {
						latestMtime = st.mtimeMs;
						latestPath = full;
					}
				} catch {
					// ignore racing unlink
				}
			}
		}
	};

	scanDir(sessionsRoot, 0);
	return latestPath;
}

export default function (pi: ExtensionAPI): void {
	let lastIngestAt = 0;
	let pendingTimer: NodeJS.Timeout | undefined;

	const triggerSingleFileIngest = (ctx: HookContext): void => {
		const sessionFile = ctx.sessionFile || findLatestMainSessionFile(SESSIONS_DIR);
		if (!sessionFile || !existsSync(sessionFile)) return;
		const subArgs = [
			"ingest-omp",
			"--session-file",
			sessionFile,
			"--data-dir",
			DATA_DIR,
			...(existsSync(CANONICAL_REPO) ? ["--canonical-repo", CANONICAL_REPO] : []),
		];
		const { cmd, args } = resolveMuninCmd(subArgs);
		try {
			const child = spawn(cmd, args, { detached: true, stdio: "ignore" });
			child.on("error", () => {
				// fail-open: prevent unhandled async 'error' events from crashing OMP
			});
			child.unref();
		} catch {
			// fail-open: never disrupt OMP loop
		}
	};

	pi.on("before_agent_start", async (event, ctx) => {
		const repoScope = normalizeRepoScope(ctx?.cwd);
		const currentSessionId = resolveCurrentSessionId(ctx);
		const blocks: string[] = [];

		// Per-turn FTS5/Vec + [decision] pointer probe (stdin JSON, never argv)
		const prompt = String(event?.prompt ?? event?.userPrompt ?? event?.input ?? "").trim();
		if (prompt.length >= 8) {
			const probeTimeoutMs = Math.max(1500, Math.round(Number(DECISION_TIMEOUT) * 1000) + 1200);
			const probePayload: Record<string, string> = { prompt, repo_scope: repoScope };
			if (currentSessionId) {
				probePayload.current_session_id = currentSessionId;
			}
			const raw = await runMunin(
				[
					"probe",
					"--data-dir",
					DATA_DIR,
					"--decision-timeout",
					DECISION_TIMEOUT,
					...(existsSync(CANONICAL_REPO) ? ["--canonical-repo", CANONICAL_REPO] : []),
				],
				JSON.stringify(probePayload),
				probeTimeoutMs,
			);
			if (raw) {
				try {
					const parsed = JSON.parse(raw) as { inject?: boolean; pointer_text?: string };
					if (parsed.inject && parsed.pointer_text) {
						blocks.push(parsed.pointer_text);
					}
				} catch {
					// ignore malformed output
				}
			}
		}

		if (blocks.length === 0) return;
		return {
			message: {
				customType: "munin.memory_pointers",
				content: blocks.join("\n\n"),
				display: false,
				details: { repoScope },
				attribution: "agent",
			},
		};
	});

	pi.on("agent_end", (_event, ctx) => {
		const now = Date.now();
		if (now - lastIngestAt >= INGEST_DEBOUNCE_MS) {
			lastIngestAt = now;
			triggerSingleFileIngest(ctx);
			return;
		}
		// Trailing-edge debounce so the final turn is never dropped
		clearTimeout(pendingTimer);
		pendingTimer = setTimeout(() => {
			pendingTimer = undefined;
			lastIngestAt = Date.now();
			triggerSingleFileIngest(ctx);
		}, INGEST_DEBOUNCE_MS - (now - lastIngestAt));
	});

	pi.on("session_shutdown", (_event, ctx) => {
		clearTimeout(pendingTimer);
		pendingTimer = undefined;
		triggerSingleFileIngest(ctx);
	});
}
