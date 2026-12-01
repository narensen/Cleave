import { spawn } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const PLATFORM_PACKAGES = {
  "linux-x64": "cleave-ctx-linux-x64",
  "linux-arm64": "cleave-ctx-linux-arm64",
  "darwin-arm64": "cleave-ctx-darwin-arm64",
  "darwin-x64": "cleave-ctx-darwin-x64",
  "win32-x64": "cleave-ctx-win32-x64",
};

export class CleaveError extends Error {
  constructor(message) {
    super(message);
    this.name = "CleaveError";
  }
}

/**
 * Locate the bundled or installed `cleave` binary.
 *
 * Search order:
 * 1. Explicit `binary` option
 * 2. `CLEAVE_BIN` environment variable
 * 3. Platform-specific npm optionalDependency (`cleave-ctx-<os>-<arch>`)
 * 4. System `PATH`
 * 5. Repo-local Cargo `target/release` or `target/debug` (source checkouts)
 *
 * @param {string} [explicit]
 * @returns {string}
 */
export function resolveBinary(explicit) {
  if (explicit) {
    if (fs.existsSync(explicit)) return explicit;
    throw new CleaveError(`cleave binary not found at ${explicit}`);
  }

  if (process.env.CLEAVE_BIN && fs.existsSync(process.env.CLEAVE_BIN)) {
    return process.env.CLEAVE_BIN;
  }

  const exe = process.platform === "win32" ? "cleave.exe" : "cleave";

  const platKey = `${process.platform}-${process.arch}`;
  const platPkg = PLATFORM_PACKAGES[platKey];
  if (platPkg) {
    try {
      const require = createRequire(import.meta.url);
      const cand = require.resolve(`${platPkg}/bin/${exe}`);
      if (fs.existsSync(cand)) return cand;
    } catch {
      // Optional dependency not installed; fall through to PATH / local target
    }
  }

  const pathDirs = (process.env.PATH || "").split(path.delimiter);
  for (const dir of pathDirs) {
    if (!dir) continue;
    const cand = path.join(dir, exe);
    if (fs.existsSync(cand)) return cand;
  }

  const here = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(here, "..", "..", "..");
  for (const profile of ["release", "debug"]) {
    const cand = path.join(repoRoot, "target", profile, exe);
    if (fs.existsSync(cand)) return cand;
  }

  throw new CleaveError(
    `Could not locate the \`cleave\` binary for ${platKey}. ` +
      "Reinstall `cleave-ctx` without `--no-optional`, install via `cargo install cleave-ctx`, " +
      "or set CLEAVE_BIN=/path/to/cleave."
  );
}

/**
 * Stateful, zero-GPU repository context manager backed by a persistent Rust `cleave` worker.
 */
export class Cleave {
  /**
   * @param {string} root Primary repository directory
   * @param {{ workspaces?: string[], binary?: string }} [options]
   */
  constructor(root, options = {}) {
    this.root = path.resolve(root);
    this.workspaces = (options.workspaces || []).map((w) => path.resolve(w));
    this.binary = resolveBinary(options.binary);
    this._proc = null;
    this._rl = null;
    this._stderr = "";
    this._reqId = 0;
    this._pending = new Map();
    this._initPromise = null;
  }

  async _ensureStarted() {
    if (this._proc && this._proc.exitCode === null) {
      if (this._initPromise) await this._initPromise;
      return;
    }

    const args = ["mcp", this.root];
    for (const ws of this.workspaces) {
      args.push("--workspace", ws);
    }

    const proc = spawn(this.binary, args, {
      stdio: ["pipe", "pipe", "pipe"],
    });
    this._proc = proc;
    this._stderr = "";

    proc.stderr.on("data", (chunk) => {
      this._stderr += chunk.toString();
    });

    const rl = readline.createInterface({ input: proc.stdout });
    this._rl = rl;
    rl.on("line", (line) => {
      if (!line.trim()) return;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        return;
      }
      const pending = this._pending.get(msg.id);
      if (!pending) return;
      this._pending.delete(msg.id);
      if (msg.error) {
        pending.reject(new CleaveError(msg.error.message || JSON.stringify(msg.error)));
      } else {
        pending.resolve(msg.result);
      }
    });

    proc.on("exit", (code) => {
      const err = new CleaveError(
        `cleave worker exited (code ${code}): ${this._stderr.trim()}`
      );
      for (const [, p] of this._pending) {
        p.reject(err);
      }
      this._pending.clear();
      this._proc = null;
      this._initPromise = null;
    });

    this._initPromise = this._sendRpc("initialize", {});
    await this._initPromise;
  }

  _sendRpc(method, params) {
    return new Promise((resolve, reject) => {
      if (!this._proc || !this._proc.stdin.writable) {
        reject(new CleaveError("cleave worker is not running"));
        return;
      }
      const id = ++this._reqId;
      this._pending.set(id, { resolve, reject });
      const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params });
      this._proc.stdin.write(payload + "\n");
    });
  }

  async _callTool(name, args) {
    await this._ensureStarted();
    const res = await this._sendRpc("tools/call", { name, arguments: args });
    const text = res?.content?.[0]?.text ?? "";
    if (res?.isError) {
      throw new CleaveError(text || `cleave tool \`${name}\` failed`);
    }
    return { text, data: res?.structuredContent ?? {} };
  }

  async locate(query, options = {}) {
    const { data } = await this._callTool("cleave_locate", {
      query,
      limit: options.limit ?? 10,
      ablation: options.ablation ?? "auto",
    });
    return data.files ?? [];
  }

  async context(query, options = {}) {
    const { text, data } = await this._callTool("smart_context", {
      query,
      budget: options.budget ?? 4800,
      depth: options.depth ?? 2,
      include_tests: options.includeTests ?? true,
    });
    return {
      query: data.query ?? query,
      budgetChars: data.budget_chars ?? (options.budget ?? 4800),
      text,
      focus: data.focus ?? [],
      relations: data.relations ?? [],
      affectedTests: data.affected_tests ?? [],
      omitted: data.omitted ?? 0,
      stats: data.stats ?? {
        delivered_chars: 0,
        delivered_tokens_est: 0,
        naive_chars: 0,
        naive_tokens_est: 0,
        saved_pct: 0,
      },
      raw: data,
    };
  }

  async search(query, options = {}) {
    const { data } = await this._callTool("cleave_search", {
      query,
      limit: options.limit ?? 20,
    });
    return data.hits ?? [];
  }

  async impact(target, options = {}) {
    const { data } = await this._callTool("cleave_impact", {
      target,
      depth: options.depth ?? 3,
      limit: options.limit ?? 40,
    });
    return data;
  }

  async taint(target, options = {}) {
    const args = { depth: options.depth ?? 4 };
    if (target) args.target = target;
    const { data } = await this._callTool("cleave_taint", args);
    return data;
  }

  async source(symbolId) {
    const { data } = await this._callTool("cleave_source", { id: symbolId });
    return data;
  }

  async updateFiles(relPaths) {
    const { data } = await this._callTool("cleave_update", {
      paths: Array.from(relPaths),
    });
    return data;
  }

  async reindex() {
    const { data } = await this._callTool("cleave_reindex", {});
    return data.reports ?? [];
  }

  async close() {
    if (!this._proc) return;
    const proc = this._proc;
    this._proc = null;
    this._initPromise = null;
    if (this._rl) {
      this._rl.close();
      this._rl = null;
    }
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        proc.kill();
        resolve();
      }, 2000);
      proc.once("exit", () => {
        clearTimeout(timer);
        resolve();
      });
      proc.stdin.end();
    });
  }

  async [Symbol.asyncDispose]() {
    await this.close();
  }
}
