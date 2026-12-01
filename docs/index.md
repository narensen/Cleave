# Cleave

**Zero-GPU polyglot code localization and token-budgeted context management for Rust, Python, JavaScript/TypeScript, CLI, and MCP.**

Cleave builds a deterministic, parser-backed code knowledge graph locally on CPU — with **zero GPUs, zero vector databases, zero external daemons, and zero LLM calls**.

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
    cargo install cleave-ctx   # installs the Rust engine binary
    pip install cleave-ctx     # zero-dependency Python SDK
    ```

=== "JavaScript / TypeScript (npm)"

    ```bash
    cargo install cleave-ctx   # installs the Rust engine binary
    npm install cleave-ctx     # zero-dependency ESM + TypeScript SDK
    ```

## Core Capabilities

| Capability | Method | What It Does |
| --- | --- | --- |
| **AST + BM25F File Localization** | `locate` | Ranks candidate files for a bug report or symbol query on CPU — standalone or as a top-$K$ candidate stage for lazy neural reranking. |
| **Token-Budgeted Dependency Context** | `context` / `smart_context` | Packages top focus symbol spans (~65% of budget) plus 1–2 hop caller/callee/type/test signatures (~35%) with exact token-savings metrics. |
| **Federated Symbol Search** | `search` | Hybrid BM25F + structural centrality search across one or multiple repositories. |
| **Blast Radius Analysis** | `impact` | Reverse transitive callers, entrypoints, and affected tests for any symbol or file. |
| **Static Taint Tracing** | `taint` | Lightweight source-to-sink call-chain risk trace across resolved edges. |
| **Incremental Indexing** | `update_files` / `reindex` | Skips unchanged files via `git_blob_sha` and updates edited paths in milliseconds while keeping graphs cached in RAM. |

## Links

- **Rust API Reference (docs.rs):** <https://docs.rs/cleave-ctx>
- **crates.io:** <https://crates.io/crates/cleave-ctx>
- **PyPI:** <https://pypi.org/project/cleave-ctx/>
- **npm:** <https://www.npmjs.com/package/cleave-ctx>
- **Source & Issues:** <https://github.com/narensen/Cleave>
- **Research & SIGIR 2027 Paper:** See [`research-branch`](https://github.com/narensen/Cleave/tree/research-branch) for the full 857-issue evaluation suite, logs, and manuscript.
