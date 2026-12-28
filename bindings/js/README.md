# cleave-ctx (JavaScript / TypeScript SDK)

Zero-GPU polyglot code localization and token-budgeted context management powered by [Cleave](https://github.com/narensen/Cleave).

Prebuilt platform binary packages (`cleave-ctx-linux-x64`, `cleave-ctx-linux-arm64`, `cleave-ctx-darwin-arm64`, `cleave-ctx-darwin-x64`, `cleave-ctx-win32-x64`) are installed automatically via `optionalDependencies` — **no Rust or Cargo installation required**.

## Install

```bash
npm install cleave-ctx
```

## Quickstart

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

The bundled `cleave` CLI and MCP server are also available directly via `npx`:

```bash
npx cleave locate . "verifySessionCookie" --limit 10
npx cleave mcp .
```
