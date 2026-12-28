# Getting Started

This guide takes you from installation to your first localized files and budgeted context bundle in under two minutes.

## 1. Install

The Python wheel includes the compiled `cleave` binary (Linux x64/arm64, macOS arm64/x64, Windows x64), so you don't need Rust:

```bash
pip install cleave-ctx     # Python SDK + bundled `cleave` CLI
npm install cleave-ctx     # JS/TS SDK (see the note below)
cargo install cleave-ctx   # Standalone Rust CLI / crate
```

!!! note
    npm currently has version 1.0.0, which doesn't include the binary. Install `cleave` with `pip` or `cargo` first, so that it is on your `PATH`, or set `CLEAVE_BIN`. Version 1.1.0 of the npm package will bring its own binary.

### Binary Discovery Order (Python & JS SDKs)

Both `cleave-ctx` SDKs locate the `cleave` binary automatically in this order:

1. Explicit `binary` option passed to `Cleave(root, binary=...)` / `new Cleave(root, { binary })`.
2. Environment variable `CLEAVE_BIN=/path/to/cleave`.
3. Bundled binary shipped with the package (Python wheel scripts dir / npm `cleave-ctx-<os>-<arch>` optionalDependency).
4. `cleave` on your system `PATH` (e.g., from `cargo install cleave-ctx`).
5. Repo-local `target/release/cleave` or `target/debug/cleave` when running inside a source checkout.

## 2. Run Your First Query

=== "Rust"

    ```rust
    use cleave::{Cleave, ContextOptions};

    fn main() -> anyhow::Result<()> {
        let mut ctx = Cleave::open(".")?;
        let files = ctx.locate("authentication middleware", 10)?;
        for f in &files {
            println!("{:.2}  {}", f.score, f.path);
        }

        let bundle = ctx.context(
            "verify_jwt_token",
            ContextOptions::default().with_budget(4800).with_depth(2),
        )?;
        println!("{}", bundle.text);
        Ok(())
    }
    ```

=== "Python"

    ```python
    from cleave_ctx import Cleave

    with Cleave(".") as ctx:
        files = ctx.locate("authentication middleware", limit=10)
        for f in files:
            print(f"{f.score:.2f}  {f.path}")

        bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
        print(bundle.text)
        print(f"Saved {bundle.stats.saved_pct:.1f}% tokens")
    ```

=== "JavaScript / TypeScript"

    ```ts
    import { Cleave } from "cleave-ctx";

    const ctx = new Cleave(".");
    try {
      const files = await ctx.locate("authentication middleware", { limit: 10 });
      for (const f of files) {
        console.log(`${f.score.toFixed(2)}  ${f.path}`);
      }

      const bundle = await ctx.context("verify_jwt_token", {
        budget: 4800,
        depth: 2,
      });
      console.log(bundle.text);
    } finally {
      await ctx.close();
    }
    ```

=== "CLI"

    ```bash
    cleave build .
    cleave locate . "authentication middleware" --limit 10
    cleave smart . "verify_jwt_token" --budget 4800 --depth 2
    ```

## 3. What Gets Created on Disk

Running `build` or opening a repository for the first time creates a `.cleave/` directory at the repository root:

- `.cleave/files/<path>.json` — sorted, deterministic per-file AST/edge shards (content-addressed by `git_blob_sha`).
- `.cleave/meta.json` — schema and builder metadata.
- `.cleave/index.sqlite` — derived SQLite index (automatically gitignored via `.cleave/.gitignore` and rebuilt on demand when shard fingerprints change).

You can safely add `.cleave/` to your repository's `.gitignore` if you treat the index as purely local ephemeral state.
