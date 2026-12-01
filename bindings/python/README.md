# cleave-ctx (Python SDK)

Zero-GPU polyglot code localization and token-budgeted context management powered by [Cleave](https://github.com/narensen/Cleave).

## Install

```bash
# 1. Install the Rust engine binary
cargo install cleave-ctx

# 2. Install the Python SDK
pip install cleave-ctx
```

## Quickstart

```python
from cleave_ctx import Cleave

with Cleave(".") as ctx:
    files = ctx.locate("verify_jwt_token", limit=10)
    print(files[0].path, files[0].score)

    bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
    print(bundle.text)
    print(f"Saved {bundle.stats.saved_pct:.1f}% tokens")

    ctx.update_files(["src/auth.py"])
```
