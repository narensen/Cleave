# Contributing

Thanks for helping. Two kinds of report are the most useful:

- **A ranking that went wrong.** Give the repository, the commit, the exact `cleave locate` command, and the file that should have ranked higher.
- **A crash or a wrong symbol.** Give the smallest source file that shows it.

## Setting up

You need Rust (stable), Python 3.9 or later and Node 18 or later.

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release

PYTHONPATH=bindings/python python3 -W error -m unittest discover -s bindings/python/tests -v
npm test --prefix bindings/js
```

These are the checks that CI runs. The two SDK tests use the binary in `target/`.

## Pull requests

- Keep one change per pull request, and add a test for it.
- **Changes to ranking need evidence.** The published results belong to version 1.1.0. If you change weights, tokenization or fusion, say which issues you tested on and show results before and after. Don't tune on the SWE-bench Verified or Multi-SWE-bench issues.
- Don't edit the files in `replay/logs/`. They are the record behind the published numbers.

By contributing, you agree that your work is released under the [MIT license](LICENSE).
