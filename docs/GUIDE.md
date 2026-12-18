# Cleave usage guide

Moved from `README.md`. Commands checked against `master` (`04229d6`, crate 1.0.0).

## Build

```bash
cargo build --release
# Binary: ./target/release/cleave. Put it on PATH or set CLEAVE_BIN=/path/to/cleave.
```

## Python SDK (`bindings/python`)

Python 3.9+, no runtime dependencies. Starts a persistent `cleave` worker and talks stdio JSON-RPC 2.0.

```bash
pip install -e bindings/python
```

```python
from cleave_ctx import Cleave

with Cleave(".") as ctx:
    files = ctx.locate("verify_jwt_token", limit=10)
    print(files[0].path, files[0].score)

    bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
    print(bundle.text)
    print(f"Saved {bundle.stats.saved_pct:.1f}% vs whole referenced files")

    ctx.update_files(["src/auth.py"])
```

## JavaScript / TypeScript SDK (`bindings/js`)

Node 18+, ESM, bundled `.d.ts` types, no runtime dependencies.

```bash
npm install ./bindings/js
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

## CLI

```text
cleave build <dir> [--json]
cleave update <dir> <rel-path>... [--json]
cleave verify <dir> [--json]
cleave locate <dir> <query> [--limit <n>] [--ablation <mode>] [--json]
cleave smart <dir> <query-or-id> [--budget <n>] [--depth <k>] [--ablation <mode>] [--workspace <dir>]... [--json]
cleave search <dir> <query> [--limit <n>] [--workspace <dir>]... [--json]
cleave impact <dir> <target> [--depth <k>] [--limit <n>] [--json]
cleave taint <dir> [<target>] [--depth <k>] [--json]
cleave mcp <dir> [--workspace <dir>]...
cleave query <dir> <smart_context|locate|search|find|node|neighbors|source|impact|taint|batch> [json-args] [--json]
cleave seed <dir> <plan.json>
cleave unit-map <dir> <unit-id> [--owned <csv>] [--contracts <csv>] [--budget <n>] [--stats]
cleave bench [--repo <dir>] [--json]
cleave env <dir>
```

`--budget` is in characters (clamped to 600–24,000). `--ablation` accepts `all`, `bm25_only`, `bm25_ast`, `no_anchors`, `no_trigram`, `no_graph`, `no_ast`, `no_file_bm25`.

## MCP server

`cleave mcp <dir>` serves 8 tools over stdio: `smart_context`, `cleave_locate`, `cleave_search`, `cleave_impact`, `cleave_taint`, `cleave_source`, `cleave_reindex`, `cleave_update`.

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

## Source layout

```text
.
├── Cargo.toml                 # crate `cleave-ctx`, library `cleave`, binary `cleave`
├── src/
│   ├── client.rs              # stateful `Cleave` Rust API
│   ├── lib.rs                 # public crate exports
│   ├── mcp.rs                 # stdio MCP JSON-RPC server
│   ├── search.rs              # AST-fielded BM25F + file BM25 + RRF fusion
│   ├── retrieval.rs           # smart_context, blast_radius, trace_taint, federation
│   ├── parse/                 # tree-sitter (Python/TS/JS/Rust) + fallback parser
│   ├── resolve.rs             # cross-file import, call and type resolution
│   ├── store.rs               # deterministic JSON shards + SQLite cache
│   ├── update.rs              # build/update/verify via git_blob_sha
│   ├── query.rs, render.rs    # graph query ops, unit maps and repo summaries
│   ├── core.rs, env.rs        # plan seeds, recorded environment facts
│   ├── eval.rs                # built-in `cleave bench` suite
│   ├── agent_tool.rs          # tool schema and ablation policy for agents
│   └── bin/cleave.rs          # CLI entrypoint
└── bindings/
    ├── python/                # `cleave-ctx` Python SDK + unittest suite
    └── js/                    # `cleave-ctx` JS/TS ESM SDK + node:test suite
```
