# Cleave

Zero-GPU polyglot code localization and token-budgeted context management for **Rust**, **Python**, **JavaScript/TypeScript**, **CLI**, and **MCP**.

Cleave parses repositories locally on CPU with native `tree-sitter` grammars (Python, TypeScript/JavaScript/TSX/JSX, two-pass Rust) plus a polyglot AST-lite fallback (Go, Java, C/C++, Ruby, and 25+ extensions), stores deterministic content-addressed JSON shards under `.cleave/files/`, and maintains a derived gitignored SQLite cache (`.cleave/index.sqlite`) with zero external daemons, vector databases, or GPU requirements.

> **Documentation:** **[Full Docs Site](https://narensen.github.io/Cleave/)** · **[Rust API (docs.rs)](https://docs.rs/cleave-ctx)** · **[Local Markdown Docs](docs/index.md)**  
> **Packages:** [`crates.io/cleave-ctx`](https://crates.io/crates/cleave-ctx) · [`PyPI/cleave-ctx`](https://pypi.org/project/cleave-ctx/) · [`npm/cleave-ctx`](https://www.npmjs.com/package/cleave-ctx)  
> **Research & SIGIR 2027 Paper:** The full benchmark suite (`857` SWE-bench Lite / Verified OOD / Multi-SWE-bench issues), evaluation logs, scripts, and SIGIR 2027 manuscript live on [`research-branch`](../../tree/research-branch).

---

## What Cleave Gives Your Agent or Tool

- **Fast AST + BM25F File Localization (`locate`)**: Ranks candidate files in milliseconds on CPU — ready for standalone use or as a top-$K$ candidate stage for lazy neural reranking.
- **Token-Budgeted Dependency Context (`context` / `smart_context`)**: Assembles exact focus symbol spans (~65% of budget) plus 1–2 hop caller/callee/type/test signatures (~35% of budget) with exact token-savings accounting.
- **Federated Symbol Search (`search`)**: Hybrid BM25F + structural centrality search across one or multiple repositories.
- **Blast Radius & Static Taint (`impact`, `taint`)**: Reverse transitive callers, entrypoints, affected tests, and source-to-sink call-chain tracing.
- **Incremental Updates (`update_files`, `reindex`)**: Skips unchanged files via `git_blob_sha` and updates single edited paths in milliseconds while keeping graphs resident in RAM.

---

## Quickstart

### 1. Build the Rust Core & Binary

```bash
cargo build --release
# Binary is at ./target/release/cleave (optionally copy to PATH or set CLEAVE_BIN)
```

### 2. Rust Library

Add `cleave` to `Cargo.toml` and use the stateful [`Cleave`](src/client.rs) client:

```rust
use cleave::{Cleave, ContextOptions};

fn main() -> anyhow::Result<()> {
    let mut ctx = Cleave::open(".")?;

    // 1. Locate top-10 candidate files on CPU
    let files = ctx.locate("verify_jwt_token authentication", 10)?;
    for hit in &files {
        println!("{} (score={:.2})", hit.path, hit.score);
    }

    // 2. Assemble a ~1,200-token dependency-aware context bundle
    let bundle = ctx.context(
        "verify_jwt_token",
        ContextOptions::default().with_budget(4800).with_depth(2),
    )?;
    println!("{}", bundle.text);
    println!("Tokens saved: {:.1}%", bundle.result.stats.saved_pct);

    // 3. Incrementally re-index edited files
    ctx.update_files(&["src/auth.rs"])?;
    Ok(())
}
```

### 3. Python SDK (`pip install cleave-ctx`)

Zero runtime dependencies (Python 3.9+); prebuilt platform wheels bundle the native `cleave` binary directly — **no Rust or Cargo required**:

```bash
pip install cleave-ctx
```

```python
from cleave_ctx import Cleave

with Cleave(".") as ctx:
    files = ctx.locate("verify_jwt_token", limit=10)
    print(files[0].path, files[0].score)

    bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
    print(bundle.text)
    print(f"Saved {bundle.stats.saved_pct:.1f}% tokens")

    ctx.update_files(["src/auth.py"])
```

### 4. JavaScript / TypeScript SDK (`npm install cleave-ctx`)

Zero runtime dependencies (Node 18+, ESM + full `.d.ts` types, supports `await using`); prebuilt platform binaries are installed automatically via `optionalDependencies` — **no Rust or Cargo required**:

```bash
npm install cleave-ctx
```

```ts
import { Cleave } from "cleave-ctx";

const ctx = new Cleave(".");
try {
  const files = await ctx.locate("verifySessionCookie", { limit: 10 });
  console.log(files[0].path, files[0].score);

  const bundle = await ctx.context("verifySessionCookie", {
    budget: 4800,
    depth: 2,
  });
  console.log(bundle.text);

  await ctx.updateFiles(["src/auth.ts"]);
} finally {
  await ctx.close();
}
```

### 5. CLI & Stdio MCP Server

```bash
# Build / incrementally refresh .cleave/
cleave build . --json

# Rank candidate files
cleave locate . "verify_jwt_token" --limit 10 --json

# Assemble budgeted context slice
cleave smart . "verify_jwt_token" --budget 4800 --depth 2 --json

# Blast radius & taint trace
cleave impact . verify_jwt_token --depth 3 --json
cleave taint . verify_jwt_token --depth 4 --json

# Persistent in-memory MCP stdio server (8 tools with structuredContent)
cleave mcp .
```

---

## Repository Layout

```text
.
├── Cargo.toml                 # Rust crate & `cleave` CLI binary
├── src/
│   ├── client.rs              # High-level stateful `Cleave` Rust API
│   ├── lib.rs                 # Public crate exports
│   ├── mcp.rs                 # Persistent stdio MCP JSON-RPC 2.0 server (with structuredContent)
│   ├── search.rs              # AST-fielded BM25F + file BM25 + RRF fusion
│   ├── retrieval.rs           # smart_context, blast_radius, trace_taint, federation
│   ├── parse/                 # tree-sitter (Python/TS/JS/Rust) + polyglot fallback
│   ├── resolve.rs             # Cross-file import, call, and type resolution
│   ├── store.rs               # Deterministic JSON shards + SQLite cache
│   ├── update.rs              # Incremental build/update/verify via git_blob_sha
│   └── bin/cleave.rs          # Standalone CLI entrypoint
└── bindings/
    ├── python/                # `cleave-ctx` Python SDK + unittest suite
    └── js/                    # `cleave-ctx` JS/TS ESM SDK + TypeScript types + node:test suite
```

---

## Running All Test Suites

```bash
# Rust tests + clippy
cargo test
cargo clippy --all-targets -- -D warnings

# Python SDK live tests
PYTHONPATH=bindings/python python3 -W error -m unittest discover -s bindings/python/tests -v

# JavaScript / TypeScript SDK live tests
npm test --prefix bindings/js
```

## License

MIT
