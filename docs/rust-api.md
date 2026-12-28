# Rust Library Reference

The `cleave-ctx` crate exposes its Rust library module as `cleave`. Full auto-generated Rustdoc is hosted at **[docs.rs/cleave-ctx](https://docs.rs/cleave-ctx)**.

## Installation

```toml
[dependencies]
cleave-ctx = "1.0"
```

Optional Cargo feature flags (all enabled by default):

- `python` — native `tree-sitter-python` parser
- `typescript` — native `tree-sitter-typescript` and `tree-sitter-javascript` parsers
- `rust` — native two-pass `tree-sitter-rust` parser

Disable unused tree-sitter grammars to shrink binary size:

```toml
cleave-ctx = { version = "1.0", default-features = false, features = ["rust"] }
```

## High-Level `Cleave` Client

`cleave::Cleave` keeps `.cleave/index.sqlite` node and edge vectors resident in memory and automatically reloads them if `.cleave/index.sqlite`'s modification timestamp changes on disk.

### Opening & Multi-Workspace Federation

```rust
use cleave::Cleave;

// Auto-builds .cleave/ if missing
let mut ctx = Cleave::open("/path/to/repo")?;

// Force an incremental build and inspect BuildReport
let (mut ctx, report) = Cleave::build_and_open("/path/to/repo")?;
println!("indexed {} files, {} nodes", report.total_files, report.total_nodes);

// Attach secondary repositories for federated symbol search & cross-repo context
let mut multi = Cleave::open("/path/to/app")?
    .with_workspace("/path/to/shared-lib")?;
```

### File Localization (`locate`)

```rust
use cleave::SearchConfig;

// Uses auto-selected language policy (no_trigram on Python, bm25_ast on polyglot)
let hits = ctx.locate("Subquery as_sql expressions", 10)?;
for hit in hits {
    println!("{} score={:.3} symbols={:?}", hit.path, hit.score, hit.top_symbols);
}

// Or supply an explicit ablation / weight configuration
let custom = ctx.locate_with_config(
    "Subquery as_sql",
    20,
    SearchConfig::from_ablation("bm25_ast"),
)?;
```

### Budgeted Dependency Context (`context`)

```rust
use cleave::ContextOptions;

let opts = ContextOptions::default()
    .with_budget(4_800)   // characters (~1,200 tokens); cap is 24,000
    .with_depth(2)        // 1-2 hop graph BFS for callers/callees/types
    .include_tests(true); // include graph-linked test symbols

let bundle = ctx.context("verify_jwt_token", opts)?;
println!("{}", bundle.text);
println!(
    "Delivered ~{} tokens vs ~{} naive ({:.1}% saved)",
    bundle.result.stats.delivered_tokens_est,
    bundle.result.stats.naive_tokens_est,
    bundle.result.stats.saved_pct,
);
```

### Symbol Search, Impact, Taint, & Source Slices

```rust
// Federated hybrid symbol search
let symbols = ctx.search("MigrationRecorder", 20)?;

// Reverse transitive blast radius (callers, entrypoints, impacted tests)
let impact = ctx.impact("verify_jwt_token", 3, 40)?;

// Static source-to-sink taint tracing (optional target filter)
let taint = ctx.taint(Some("handle_login"), 4)?;

// Read exact line span for a symbol ID
if let Some(first) = symbols.first() {
    let slice = ctx.source(&first.hit.node.id)?;
    println!("{}:{}-{}\n{}", slice.path, slice.span[0], slice.span[1], slice.code);
}
```

### Incremental Updates & Freshness

```rust
// Re-parse only edited files (milliseconds) and reload in-memory graph
let upd = ctx.update_files(&["src/auth.rs", "src/routes.rs"])?;

// Check for stale files without mutating .cleave/
let stale: Vec<String> = ctx.verify()?;

// Full incremental reindex across primary repo
let report = ctx.reindex()?;
```

## Low-Level Modules

For custom pipelines, all core modules are re-exported from `cleave`:

- `cleave::update::{build, update_files, verify_all, ensure_fresh}`
- `cleave::search::{hybrid_locate_files_in_tree_with_config, hybrid_search_with_config, SearchConfig}`
- `cleave::retrieval::{smart_context_with_graph, blast_radius_with_graph, trace_taint_with_graph, federated_search_graphs}`
- `cleave::store::CleaveDb`
- `cleave::mcp::serve_stdio`
