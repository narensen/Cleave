# Cleave

Cleave builds a code knowledge graph on CPU and uses it for two jobs: ranking the files most relevant to a query, and packing a character-budgeted slice of the focus symbols plus their callers, callees, types and tests.
It parses Python, TypeScript/JavaScript and Rust with `tree-sitter` and 37 other source extensions with a brace/indentation fallback, writes one deterministic JSON shard per file under `.cleave/files/`, and serves the graph from a derived SQLite cache. There is no daemon, embedding model or GPU.

Research evaluation (857 SWE-bench Lite / Verified OOD / Multi-SWE-bench issues, logs and the SIGIR 2027 manuscript) is on [`research-branch`](https://github.com/narensen/Cleave/tree/research-branch). The `cleave` library, CLI and MCP server ship as the `cleave-ctx` packages.

## Architecture

```text
source files --git ls-files / walk--> parse -----------> resolve ------------> store
  (skip 15 vendor/build dirs,        tree-sitter:        imports, calls,       .cleave/files/<path>.json
   files > 512 KB, unchanged           py ts tsx js jsx rs  inheritance,         (sorted, deterministic)
   git blob SHA-1)                   fallback: 37 exts    tests; confidence     .cleave/index.sqlite
                                                          Exact/Import/Name     (derived, gitignored)
                                                                              |
   queries: locate (AST-fielded BM25F + file BM25 + RRF) <----------------------+-- SQLite cache
            smart_context (focus spans 65% of budget + signatures of neighbours up to `depth` hops, 1-3)
            search / impact (reverse callers) / taint (source-to-sink over call chains)
            update (re-parse listed paths only)
                 |
   surfaces: Rust `Cleave` client | CLI `cleave` | stdio MCP (8 tools) | Python + JS SDKs (worker subprocess)
```

| File | What it implements |
| --- | --- |
| [`src/search.rs`](src/search.rs) | Field-weighted BM25F over AST nodes (name 5.5, signature 2.2, ...), top-4 symbol aggregation per file, fusion with whole-file BM25 and RRF; ablation profiles and the per-language default (`no_trigram` on Python, `bm25_ast` otherwise). |
| [`src/retrieval.rs`](src/retrieval.rs) | `smart_context` budget split and BFS neighbour packing, `blast_radius`, `trace_taint` (sink and sanitizer name lists), federated search across workspaces. |
| [`src/resolve.rs`](src/resolve.rs) | Cross-file resolution of imports, calls and type relations into typed edges with confidence levels. |
| [`src/store.rs`](src/store.rs) | Deterministic shard writes, the shard fingerprint, and rebuild of `.cleave/index.sqlite` when it is missing, corrupt or stale. |
| [`src/update.rs`](src/update.rs) | File discovery, `git_blob_sha` skip of unchanged files, `build`, `update_files`, `verify_all`. |
| [`src/mcp.rs`](src/mcp.rs) | Persistent stdio JSON-RPC MCP server exposing 8 tools with `structuredContent`. |

## Benchmark

File localization on 857 real issues (300 SWE-bench Lite, 407 held-out SWE-bench Verified, 150 Multi-SWE-bench Go/Rust/TypeScript; 22 repositories). Acc@1 / Acc@5 / MRR:

| Method | Device | SWE-bench Lite (300) | Verified OOD (407) | Multi-SWE-bench (150) |
| --- | --- | --- | --- | --- |
| Cleave `bm25_ast` | CPU | 53.3 / 77.0 / 0.631 | 54.3 / 85.7 / 0.672 | 43.3 / 73.3 / 0.548 |
| Cleave `no_trigram` (default on Python) | CPU | 54.3 / 77.7 / 0.638 | 57.7 / 85.0 / 0.691 | 40.0 / 72.0 / 0.533 |
| BM25 on source text | CPU | 46.0 / 67.7 / 0.555 | 42.8 / 77.2 / 0.566 | 38.0 / 64.7 / 0.499 |
| Model2Vec `potion-retrieval-32M` | CPU | 26.0 / 51.7 / 0.369 | 28.5 / 53.6 / 0.390 | 30.7 / 54.7 / 0.404 |
| CodeRankEmbed, full file | GPU | 53.7 / 82.0 / 0.660 | 58.2 / 87.5 / 0.711 | 53.3 / 78.7 / 0.642 |
| SweRankEmbed-Small, full file | GPU | 58.7 / 87.7 / 0.711 | n/a | 56.0 / 79.3 / 0.663 |

- **Cold indexing:** mean Cleave build 1,293 ms per Python repo and 363 ms per Multi-SWE repo, versus 29,774 ms and 12,989 ms for CodeRankEmbed (geometric-mean speedups 20.6x and 33.2x).
- **Hardware (recorded on `research-branch`):** Intel Core i7-12650H (10 cores / 16 threads), 14 GiB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB), GPU baselines in FP16 at batch size 16.
- **Source and repro:** numbers are copied from [`grok-bot/LOCKED_NUMBERS_AND_CLAIMS.md`](https://github.com/narensen/Cleave/blob/research-branch/grok-bot/LOCKED_NUMBERS_AND_CLAIMS.md), reconciled from `docs/logs/`. On `research-branch`: `python3 eval/sigir_analysis.py`.
- **Limitation:** GPU code embedders score higher on Acc@1 in every split (for example 58.7 vs 54.3 on Lite). Cleave's case is CPU-only indexing at much lower cold cost, and Acc@5 on Verified OOD is close (85.7 vs 87.5). None of the evaluation scripts or logs are on the default branch, and the default branch is `master`, which is behind `main` (1.0.0 vs 1.1.0).

The binary also has a built-in suite, `cleave bench [--repo <dir>]`, which compares `smart_context` with full-file, grep, exact-graph, BM25 and trigram baselines on generated polyglot repos. It prints results and commits none, so no numbers from it are quoted here.

## Quickstart

```bash
git clone https://github.com/narensen/Cleave && cd Cleave
cargo build --release                      # ./target/release/cleave
./target/release/cleave locate . "hybrid locate files bm25" --limit 3
./target/release/cleave smart . "smart_context" --budget 4800 --depth 2 --json
```

The published packages are `cleave-ctx` on [crates.io](https://crates.io/crates/cleave-ctx) and [PyPI](https://pypi.org/project/cleave-ctx/) (1.0.0 and 1.1.0) and [npm](https://www.npmjs.com/package/cleave-ctx) (latest 1.0.0). On this branch the Python and JS SDKs do not bundle the binary; they find `cleave` through `CLEAVE_BIN`, `PATH`, or `target/{release,debug}`.

Rust, after `cargo add cleave-ctx`:

```rust
use cleave::{Cleave, ContextOptions};

fn main() -> anyhow::Result<()> {
    let mut ctx = Cleave::open(".")?;
    for hit in ctx.locate("verify_jwt_token authentication", 10)? {
        println!("{:.2}  {}", hit.score, hit.path);
    }
    let bundle = ctx.context(
        "verify_jwt_token",
        ContextOptions::default().with_budget(4800).with_depth(2),
    )?;
    println!("{}", bundle.text);
    ctx.update_files(&["src/auth.rs"])?;
    Ok(())
}
```

Python, JS/TS, CLI and MCP usage: [docs/GUIDE.md](docs/GUIDE.md).

## Core Guarantees & Known Limits

- **Shards are the source of truth.** `.cleave/files/*.json` are written in sorted, deterministic form. `.cleave/index.sqlite` is derived and rebuilt automatically when missing, corrupt, or out of date with the shard fingerprint (path, length and mtime of each shard).
- **Incremental builds skip unchanged files** by comparing the git blob SHA-1 of the bytes on disk. `cleave verify <dir>` lists stale files and exits 1 if any are stale.
- **Budgets are characters, not tokens.** `--budget` / `with_budget` count characters, clamped to 600–24,000 (default 4,800). Token counts in `stats` are estimates of `ceil(chars / 4)`.
- **`saved_pct` compares against whole referenced files.** The naive baseline is the byte size of every file the bundle references, so savings look large (99.1% for `smart . "smart_context" --budget 4800` on this repo). It is not a comparison with another retrieval method.
- **Taint tracing is name matching.** Sinks and sanitizers are fixed lists of substrings (`subprocess`, `eval(`, `innerHTML`, `sanitize`, ...), traced along resolved call edges. It is not dataflow analysis.
- **Fallback parsing is syntactic only.** The 37 non-tree-sitter extensions get a brace/indentation scan, so symbol and edge extraction there is weaker than for Python, TS/JS and Rust.

## Development

```bash
cargo test
cargo clippy --all-targets -- -D warnings
PYTHONPATH=bindings/python python3 -W error -m unittest discover -s bindings/python/tests -v
npm test --prefix bindings/js
```

At `master` (`04229d6`) these pass locally: 31 Rust unit tests plus 1 doctest, 1 Python test, 1 JS test. `.github/workflows/ci.yml` triggers only on pushes and PRs to `main`.

## License

MIT, as declared in `Cargo.toml`. No `LICENSE` file is committed.
