# CLI & MCP Server Reference

## Command-Line Interface

Every retrieval and indexing command supports `--json` for machine-readable output.

```bash
# Build or incrementally refresh .cleave/
cleave build <dir> [--json]

# Incrementally update specific edited relative paths
cleave update <dir> <rel-path>... [--json]

# Verify index freshness (exits 0 if fresh, 1 if stale)
cleave verify <dir> [--json]

# Rank candidate files (AST+BM25F)
cleave locate <dir> <query> [--limit <n>] [--ablation <mode>] [--json]

# Assemble token-budgeted context slice (focus spans + dependency signatures)
cleave smart <dir> <query-or-id> [--budget <n>] [--depth <k>] [--ablation <mode>] [--workspace <dir>]... [--json]

# Federated hybrid symbol search
cleave search <dir> <query> [--limit <n>] [--workspace <dir>]... [--json]

# Reverse transitive blast radius & impacted tests
cleave impact <dir> <target> [--depth <k>] [--limit <n>] [--json]

# Static source-to-sink taint trace
cleave taint <dir> [<target>] [--depth <k>] [--json]

# Run persistent in-memory stdio MCP server
cleave mcp <dir> [--workspace <dir>]...

# Run one graph operation with JSON arguments
cleave query <dir> <smart_context|locate|search|find|node|neighbors|source|impact|taint|batch> [json-args] [--json]

# Built-in benchmark on generated repositories (prints results, stores none)
cleave bench [--repo <dir>] [--json]
```

`--budget` counts characters, not tokens. It is clamped to 600 to 24,000 and defaults to 4,800.

`--ablation` picks the ranking profile. Without it, Cleave uses `no_trigram` when the repository is mostly Python and `bm25_ast` otherwise. It accepts `all`, `bm25_only`, `bm25_ast`, `no_anchors`, `no_trigram`, `no_graph`, `no_ast` and `no_file_bm25`.

Three more commands, `seed`, `unit-map` and `env`, serve planning tools that write their own data into `.cleave/`. Run `cleave --help` for their arguments.

## Model Context Protocol (MCP) Server

`cleave mcp <dir>` runs a persistent newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout. It loads `.cleave/index.sqlite` into RAM once, automatically refreshes if `.cleave/index.sqlite` changes on disk, and returns both `content[0].text` (for LLMs) and `structuredContent` (typed JSON for programmatic clients).

### Client Configuration (Claude Desktop / Cursor / Windsurf / VS Code)

Add `cleave` to your MCP server configuration:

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

To federate multiple repositories in one MCP server, append `--workspace`:

```json
{
  "mcpServers": {
    "cleave": {
      "command": "cleave",
      "args": [
        "mcp",
        "/absolute/path/to/app",
        "--workspace",
        "/absolute/path/to/shared-lib"
      ]
    }
  }
}
```

### Exposed MCP Tools (8 Tools)

| Tool Name | Key Arguments | Description |
| --- | --- | --- |
| `cleave_locate` | `query`, `limit?`, `ablation?` | Rank candidate source files via AST+BM25F. |
| `smart_context` | `query`, `budget?`, `depth?`, `include_tests?` | Assemble a budgeted context slice (focus code + 1–2 hop dependency signatures + tests). |
| `cleave_search` | `query`, `limit?` | Hybrid symbol search across primary and federated workspaces. |
| `cleave_impact` | `target`, `depth?`, `limit?` | Reverse transitive callers, entrypoints, and affected tests. |
| `cleave_taint` | `target?`, `depth?` | Static source-to-sink call-chain taint trace. |
| `cleave_source` | `id` or `ids` | Exact AST source line span for symbol node ID(s). |
| `cleave_update` | `paths: string[]` | Incrementally re-parse edited relative paths and refresh in-memory graph. |
| `cleave_reindex` | *(none)* | Incrementally rebuild `.cleave/` across all loaded workspaces. |
