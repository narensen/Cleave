<p align="right">
  <a href="https://crates.io/crates/cleave-ctx"><img src="https://img.shields.io/crates/v/cleave-ctx?style=flat-square&logo=rust&label=crates.io" alt="crates.io"></a>
  <a href="https://pypi.org/project/cleave-ctx/"><img src="https://img.shields.io/pypi/v/cleave-ctx?style=flat-square&logo=pypi&logoColor=white&label=PyPI" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/cleave-ctx"><img src="https://img.shields.io/npm/v/cleave-ctx?style=flat-square&logo=npm&label=npm" alt="npm"></a>
  <a href="https://docs.rs/cleave-ctx"><img src="https://img.shields.io/docsrs/cleave-ctx?style=flat-square&logo=docsdotrs&label=docs.rs" alt="docs.rs"></a>
  <a href="https://github.com/narensen/Cleave/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/narensen/Cleave/ci.yml?branch=main&style=flat-square&logo=github&label=CI" alt="CI"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License: MIT"></a>
</p>

# Cleave

**Zero-GPU polyglot code localization and token-budgeted context management for Rust, Python, JavaScript/TypeScript, CLI, and MCP.**

Cleave builds a deterministic, parser-backed code knowledge graph locally on CPU — with **zero GPUs, zero vector databases, zero external daemons, and zero LLM calls**. Prebuilt Python and npm packages bundle the native Rust engine binary directly, so end users do not need Rust or Cargo installed.

[Documentation](docs/index.md) · [Getting Started](docs/getting-started.md) · [Rust API (`docs.rs`)](https://docs.rs/cleave-ctx) · [CLI & MCP](docs/cli-and-mcp.md) · [Architecture](docs/architecture.md) · [SIGIR 2027 Research (`research-branch`)](../../tree/research-branch)

---

## Installation

```bash
# Python SDK + bundled `cleave` CLI (Linux x64/arm64, macOS arm64/x64, Windows x64 — no Cargo needed)
pip install cleave-ctx

# JavaScript / TypeScript SDK + bundled platform binary (no Cargo needed)
npm install cleave-ctx

# Standalone Rust CLI binary
cargo install cleave-ctx

# Rust library crate
cargo add cleave-ctx
```

---

## Core Capabilities

| Capability | API / Command | Description |
| --- | --- | --- |
| **AST + BM25F File Localization** | `locate` | Ranks candidate files in milliseconds on CPU — standalone or as a top-$K$ candidate stage for lazy neural reranking. |
| **Token-Budgeted Context** | `context` / `smart` | Packages focus symbol source spans (~65% of budget) plus 1–2 hop caller, callee, type, and test signatures (~35%) with exact token-savings metrics. |
| **Federated Symbol Search** | `search` | Hybrid BM25F + structural centrality symbol search across one or multiple repositories. |
| **Blast Radius Analysis** | `impact` | Reverse transitive callers, entrypoints, and affected tests for any symbol or file. |
| **Static Taint Tracing** | `taint` | Lightweight source-to-sink call-chain risk tracing across resolved edges. |
| **Incremental Updates** | `update_files` / `reindex` | Skips unchanged files via `git_blob_sha` and updates edited paths in milliseconds while keeping graphs resident in RAM. |

---

## Quickstart

### Python

```python
from cleave_ctx import Cleave

with Cleave(".") as ctx:
    # 1. Rank candidate files on CPU
    files = ctx.locate("verify_jwt_token authentication", limit=10)
    print(files[0].path, files[0].score)

    # 2. Assemble a ~1,200-token dependency-aware context bundle
    bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
    print(bundle.text)
    print(f"Saved {bundle.stats.saved_pct:.1f}% tokens")

    # 3. Incrementally re-index edited files
    ctx.update_files(["src/auth.py"])
```

### JavaScript / TypeScript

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

> Supports `await using ctx = new Cleave(".")` on Node 24+ / TypeScript 5.2+.

### Rust

```rust
use cleave::{Cleave, ContextOptions};

fn main() -> anyhow::Result<()> {
    let mut ctx = Cleave::open(".")?;

    let files = ctx.locate("verify_jwt_token authentication", 10)?;
    for hit in &files {
        println!("{:.2}  {}", hit.score, hit.path);
    }

    let bundle = ctx.context(
        "verify_jwt_token",
        ContextOptions::default().with_budget(4800).with_depth(2),
    )?;
    println!("{}", bundle.text);
    println!("Tokens saved: {:.1}%", bundle.result.stats.saved_pct);

    ctx.update_files(&["src/auth.rs"])?;
    Ok(())
}
```

### CLI

```bash
cleave build . --json
cleave locate . "verify_jwt_token" --limit 10 --json
cleave smart . "verify_jwt_token" --budget 4800 --depth 2 --json
cleave impact . verify_jwt_token --depth 3 --json
cleave taint . verify_jwt_token --depth 4 --json
```

### MCP Server (Claude Desktop, Cursor, Windsurf, VS Code)

`cleave mcp` exposes 8 persistent in-memory tools (`cleave_locate`, `smart_context`, `cleave_search`, `cleave_impact`, `cleave_taint`, `cleave_source`, `cleave_update`, `cleave_reindex`) with both markdown `content` and typed `structuredContent`:

```json
{
  "mcpServers": {
    "cleave": {
      "command": "cleave",
      "args": ["mcp", "/absolute/path/to/your/repo"]
    }
  }
}
```

---

## Supported Languages

| Parser Backend | Languages |
| --- | --- |
| **Native `tree-sitter`** | Python, TypeScript / TSX, JavaScript / JSX, Rust (two-pass struct/trait/impl resolution) |
| **Polyglot AST-lite** | Go, Java, C / C++, C#, Ruby, PHP, Swift, Kotlin, and 25+ additional source extensions |

---

## Development & Testing

```bash
# Rust tests, clippy, and release binary
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release

# Python SDK integration tests
PYTHONPATH=bindings/python python3 -W error -m unittest discover -s bindings/python/tests -v

# JavaScript / TypeScript SDK integration tests
npm test --prefix bindings/js
```

## License

MIT
