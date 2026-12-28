# Cleave

**Find the file behind a GitHub issue. A CPU-only code localizer in Rust: no GPU, no server, no LLM.**

Cleave builds a deterministic, parser-backed code knowledge graph locally on CPU, and uses it to rank the files that match a bug report. It also runs from Python, JavaScript/TypeScript, Rust and MCP.

## Install

=== "Rust (crates.io)"

    ```bash
    # Install the standalone `cleave` CLI + MCP binary
    cargo install cleave-ctx

    # Or add as a library dependency in your Rust project
    cargo add cleave-ctx
    ```

=== "Python (PyPI)"

    ```bash
    # Bundles the native `cleave` binary — no Rust or Cargo needed
    pip install cleave-ctx
    ```

=== "JavaScript / TypeScript (npm)"

    ```bash
    # Version 1.0.0 needs the `cleave` binary on PATH (install it with pip or cargo)
    npm install cleave-ctx
    ```

## Core Capabilities

| Capability | Method | What It Does |
| --- | --- | --- |
| **AST + BM25F File Localization** | `locate` | Ranks candidate files for a bug report or symbol query on CPU — standalone or as a top-$K$ candidate stage for lazy neural reranking. |
| **Token-Budgeted Dependency Context** | `context` / `smart_context` | Packages top focus symbol spans (~65% of budget) plus 1–2 hop caller/callee/type/test signatures (~35%) with an estimate of the tokens saved against sending whole files. |
| **Federated Symbol Search** | `search` | Hybrid BM25F + structural centrality search across one or multiple repositories. |
| **Blast Radius Analysis** | `impact` | Reverse transitive callers, entrypoints, and affected tests for any symbol or file. |
| **Static Taint Tracing** | `taint` | Source-to-sink trace over the call graph, by matching names. Not a dataflow analysis. |
| **Incremental Indexing** | `update_files` / `reindex` | Skips unchanged files via `git_blob_sha` and updates edited paths in milliseconds while keeping graphs cached in RAM. |

## Links

- **Rust API Reference (docs.rs):** <https://docs.rs/cleave-ctx>
- **crates.io:** <https://crates.io/crates/cleave-ctx>
- **PyPI:** <https://pypi.org/project/cleave-ctx/>
- **npm:** <https://www.npmjs.com/package/cleave-ctx>
- **Source & Issues:** <https://github.com/narensen/Cleave>
- **Evaluation:** results on 857 GitHub issues are in the [README](https://github.com/narensen/Cleave#results), and the logs behind them in [`replay/`](https://github.com/narensen/Cleave/tree/main/replay).
