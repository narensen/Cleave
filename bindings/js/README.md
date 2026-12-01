# cleave-ctx (JavaScript / TypeScript SDK)

Zero-GPU polyglot code localization and token-budgeted context management powered by [Cleave](https://github.com/narensen/Cleave).

## Install

```bash
# 1. Install the Rust engine binary
cargo install cleave-ctx

# 2. Install the JS/TS SDK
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
