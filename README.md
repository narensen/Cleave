# Cleave

> Anonymous Artifact Submission — ACM SIGIR 2027  
> *"Cleave: Ranking–Slicing Decoupling for Zero-GPU Agentic Code Retrieval"*

`cleave` is a standalone, single-binary Rust code knowledge graph, field-weighted AST BM25F file localizer, and token-budgeted context slicer. It builds and persists content-addressed shards under `.cleave/files/*.json` alongside a derived `.cleave/index.sqlite` index with zero external daemons or GPU dependencies.

## Build & Test

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

The release binary is built at `target/release/cleave`.

## CLI & MCP Usage

```bash
# Build or incrementally refresh .cleave/
./target/release/cleave build /path/to/repo

# Rank candidate files (auto language policy: no_trigram on Python, bm25_ast on non-Python)
./target/release/cleave locate /path/to/repo "BlockMatrix MatrixSymbol element" --ablation auto --limit 10

# Assemble a token-budgeted context slice (focus symbols + 1-hop graph neighbors + tests)
./target/release/cleave smart /path/to/repo "MigrationRecorder allow_migrate" --depth 1 --budget 4800

# Run persistent in-memory stdio MCP server (7 tools: smart_context, cleave_locate, cleave_search,
# cleave_impact, cleave_taint, cleave_source, cleave_reindex)
./target/release/cleave mcp /path/to/repo
```

## Reproducing Paper Tables & Statistics

All saved retrieval logs (`857` real issues across Python, TypeScript, Rust, and Go), uncapped GPU baseline logs (`CodeRankEmbed Full-File <= 512 KB`), and controlled E2E Docker agent logs (`78` runs) are packaged under `data/`. Reproduce all tables, identifier-present vs. identifier-absent splits, Holm-Bonferroni significance tests, and 10,000-resample E2E bootstrap CIs in one command:

```bash
python3 eval/sigir_analysis.py
```

### Repository Structure

- `src/` — Standalone Rust implementation (`search.rs`, `retrieval.rs`, `parse/`, `resolve.rs`, `store.rs`, `update.rs`, `mcp.rs`, `agent_tool.rs`, `core.rs`, `bin/cleave.rs`).
- `eval/` — Evaluation harnesses and statistical analysis scripts (`sigir_analysis.py`, `swebench_300_eval.py`, `verified_ood_eval.py`, `verified_ood_loo.py`, `multiswe_eval.py`, `dense_eval.py`, `modern_dense_eval.py`, `coderank_fullfile_eval.py`, `weight_sensitivity.py`, `e2e_harness.py`).
- `data/` — Saved benchmark results (`857` retrieval issues + `CodeRankEmbed Full-File` + `78` E2E runs + precomputed identifier split map `id_split_857.jsonl`).
