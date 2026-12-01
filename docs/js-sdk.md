# JavaScript / TypeScript SDK Reference (`cleave-ctx`)

Zero external runtime dependencies (Node.js 18+, native ESM, full `.d.ts` TypeScript declarations, and `Symbol.asyncDispose` support). Backed by a persistent `cleave mcp` Rust worker over stdio JSON-RPC 2.0.

## Installation

Platform-specific prebuilt binaries (`cleave-ctx-linux-x64`, `cleave-ctx-linux-arm64`, `cleave-ctx-darwin-arm64`, `cleave-ctx-darwin-x64`, `cleave-ctx-win32-x64`) are installed automatically via `optionalDependencies` — **no Rust or Cargo needed**:

```bash
npm install cleave-ctx
```

## Quickstart

```ts
import { Cleave } from "cleave-ctx";

const ctx = new Cleave("/path/to/repo");
try {
  const files = await ctx.locate("verifySessionCookie", { limit: 10 });
  console.log(files[0].path, files[0].score);

  const bundle = await ctx.context("verifySessionCookie", {
    budget: 4800,
    depth: 2,
  });
  console.log(bundle.text);
  console.log(`Saved ${bundle.stats.saved_pct.toFixed(1)}% tokens`);
} finally {
  await ctx.close();
}
```

### Explicit Resource Management (Node 24+ / TypeScript 5.2+)

```ts
await using ctx = new Cleave("/path/to/repo");
const files = await ctx.locate("handleCheckout", { limit: 10 });
```

## API Reference

### `new Cleave(root, options?)`

```ts
interface CleaveOptions {
  workspaces?: string[]; // extra repositories for federated search & context
  binary?: string;       // explicit path to `cleave` executable
}
```

### `locate(query, options?) -> Promise<FileHit[]>`

```ts
const hits = await ctx.locate("stripe webhook signature", {
  limit: 10,        // default: 10
  ablation: "auto", // "auto" | "bm25_ast" | "no_trigram" | "bm25_only" | "all"
});
```

Each `FileHit` contains `{ path: string, score: number, hit_count: number, top_symbols: string[] }`.

### `context(query, options?) -> Promise<ContextBundle>`

```ts
const bundle = await ctx.context("verifySessionCookie", {
  budget: 4800,       // max characters (default: 4800, cap: 24000)
  depth: 2,           // graph BFS hops (default: 2)
  includeTests: true, // include graph-linked test symbols (default: true)
});
```

Returns `ContextBundle`:

- `bundle.text` — prompt-ready markdown with exact line spans and dependency signatures
- `bundle.focus` — array of focus symbol slices
- `bundle.relations` — 1–2 hop callers, callees, imports, and types
- `bundle.affectedTests` — impacted test nodes
- `bundle.omitted` — count of budget-omitted neighbors
- `bundle.stats` — `{ delivered_chars, delivered_tokens_est, naive_chars, naive_tokens_est, saved_pct }`

### `search(query, options?) -> Promise<Record<string, unknown>[]>`

```ts
const symbols = await ctx.search("RateLimiter", { limit: 20 });
```

### `impact(target, options?) -> Promise<Record<string, unknown>>`

```ts
const blast = await ctx.impact("verifySessionCookie", { depth: 3, limit: 40 });
```

### `taint(target?, options?) -> Promise<Record<string, unknown>>`

```ts
const findings = await ctx.taint("handleRequest", { depth: 4 });
```

### `source(symbolId) -> Promise<Record<string, unknown>>`

```ts
const slice = await ctx.source("ts:src/auth.ts::verifySessionCookie");
```

### `updateFiles(relPaths) -> Promise<UpdateReport>`

```ts
const upd = await ctx.updateFiles(["src/auth.ts", "src/handler.ts"]);
```

### `reindex() -> Promise<BuildReport[]>`

```ts
const reports = await ctx.reindex();
```

### `close() -> Promise<void>`

Cleanly closes stdin on the persistent Rust worker and waits for shutdown.

### Error Handling

All engine errors reject with `CleaveError` (subclass of `Error`):

```ts
import { Cleave, CleaveError } from "cleave-ctx";

try {
  await ctx.locate("");
} catch (err) {
  if (err instanceof CleaveError) {
    console.error("Cleave error:", err.message);
  }
}
```
