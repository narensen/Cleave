<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img src="assets/banner-light.svg" width="100%" alt="Cleave. Find the file behind a GitHub issue. A CPU-only code localizer in Rust: no GPU, no server, no LLM. Example: for the issue “Module imported twice under import-mode=importlib”, Cleave ranks src/_pytest/pathlib.py first.">
</picture>

<p>
  <a href="https://pypi.org/project/cleave-ctx/"><img src="https://img.shields.io/pypi/v/cleave-ctx?style=flat-square&label=PyPI" alt="PyPI version"></a>
  <a href="https://crates.io/crates/cleave-ctx"><img src="https://img.shields.io/crates/v/cleave-ctx?style=flat-square&label=crates.io" alt="crates.io version"></a>
  <a href="https://www.npmjs.com/package/cleave-ctx"><img src="https://img.shields.io/npm/v/cleave-ctx?style=flat-square&label=npm" alt="npm version"></a>
  <a href="https://github.com/narensen/Cleave/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/narensen/Cleave/ci.yml?branch=main&style=flat-square&label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT license"></a>
</p>

Give Cleave an issue title or a few terms from a bug report, and it ranks the repository's files by how well they match. From a fresh checkout, that took about a second for most of the 22 projects we timed, on a CPU.

[Install](#install) · [Results](#results) · [How it works](#how-it-works) · [Python, JavaScript, Rust, MCP](#use-it-from) · [Replay logs](#replay-logs) · [Limits](#limits)

## Install

```bash
pip install cleave-ctx
```

This installs the `cleave` command and the Python SDK. The wheel holds a compiled binary for Linux (x64, arm64), macOS (Apple silicon, Intel) and Windows (x64), so you don't need Rust. With Rust installed, `cargo install cleave-ctx` works too.

## Try it on a real issue

This is a real pytest bug, at the commit just before it was fixed:

```bash
git clone https://github.com/pytest-dev/pytest && cd pytest
git checkout 2f7415cfbc4b6ca62f9013f1abd27136f46b9653

cleave build .
cleave locate . "Module imported twice under import-mode=importlib" --limit 3
```

```text
built .cleave at .: 257 files, 5501 nodes, 15238 edges (parsed 257, removed 0, unchanged 0)

locate `Module imported twice under import-mode=importlib` (3 files):
- src/_pytest/pathlib.py (score=1.27, hits=13, top=py:src/_pytest/pathlib.py#insert_missing_modules, …)
- src/_pytest/config/__init__.py (score=1.05, hits=46, top=py:src/_pytest/config/__init__.py#PytestPluginManager._getconftestmodules, …)
- src/_pytest/_py/path.py (score=0.96, hits=34, top=py:src/_pytest/_py/path.py#LocalPath.pyimport, …)
```

The fix changed `src/_pytest/pathlib.py`. The symbol lists are shortened here (`…`); the rest is the real output. This issue was chosen because Cleave gets it right. The results below show how often it does.

The index goes into a `.cleave/` folder in the repository. Add that folder to your `.gitignore`.

## Results

How often the right file came first, on 857 real GitHub issues from 22 repositories:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" width="760" alt="Right file ranked first, percent of 857 issues: CodeRankEmbed on a GPU 55.8, Cleave on a CPU 52.3, semble on a CPU 44.0, BM25 on a CPU 42.8.">
</picture>

| Tool | Runs on | Right file first | In the top 5 | MRR |
| --- | --- | ---: | ---: | ---: |
| **Cleave** 1.1.0 | CPU | **52.3%** | **80.6%** | **0.637** |
| [semble](https://pypi.org/project/semble/) 0.9.2 | CPU | 44.0% | 72.8% | 0.564 |
| BM25 | CPU | 42.8% | 71.4% | 0.551 |
| [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed), full index | GPU | 55.8% | 84.0% | 0.681 |

MRR is the mean of 1 / rank of the first right file, counted to rank 10. The three CPU tools got the same query: up to 20 terms from the issue, code-like terms first. CodeRankEmbed read the first 1,500 characters of the issue.

**What this shows, and what it doesn't**

- **Cleave ranks better than semble on these issues.** The MRR gap is 0.073, with a 95% interval of 0.044 to 0.090 when whole repositories are resampled.
- **Not on every language.** On the 150 Go, Rust and TypeScript issues the gap (0.557 against 0.511) is within chance.
- **Some of the issues were used for tuning.** Cleave's weights were tuned on the 300 SWE-bench Lite issues. On the 407 SWE-bench Verified issues outside that set, from the same 12 Python projects, it is 0.672 against 0.603.
- **GPU encoders score higher.** With a full index, CodeRankEmbed leads by 0.043 MRR and SweRankEmbed-Small by 0.092 (0.729). Encoding only Cleave's top 30 files, 15% of the code, keeps both within 0.02 MRR of their full index.
- **The query matters.** With the raw issue text in place of picked terms, Cleave drops to 0.592 and semble to 0.524.
- **This is about finding files for issues.** We did not test code search in general.

**Speed.** From a fresh checkout, `cleave build` plus `cleave locate` took 1.43 s on average over the 22 repositories, on a 4-core cloud machine. `semble search` took 2.56 s, which includes starting Python and loading its models. With its models already loaded, semble took 1.53 s, so the two are about equally fast at the work itself.

These rows use Cleave's `bm25_ast` profile. By default, Cleave adds two more signals on mostly-Python repositories, which scored slightly higher (0.638 on Lite, 0.691 on Verified). Every number here comes from the [replay logs](#replay-logs).

## How it works

1. **Parse.** `cleave build` lists the files that git tracks and splits them into classes, functions, methods, types and constants. Python, TypeScript, JavaScript and Rust use tree-sitter. Go, Java, C, C++ and other languages use a simpler parser based on braces and indentation.
2. **Score each file twice.** Once with BM25 on the whole file, and once with BM25F on its symbols, where a match in a name counts more than one in a docstring.
3. **Fuse.** The two scores and the two rankings are added with fixed weights. No model is involved, so the same input gives the same ranking.

Unchanged files are skipped on the next build. Details are in [docs/architecture.md](docs/architecture.md).

## Use it from

<details open>
<summary><b>Python</b></summary>

```python
from cleave_ctx import Cleave

with Cleave(".") as repo:
    for hit in repo.locate("Module imported twice under import-mode=importlib", limit=3):
        print(f"{hit.score:.2f}  {hit.path}")
```

```text
1.27  src/_pytest/pathlib.py
1.05  src/_pytest/config/__init__.py
0.96  src/_pytest/_py/path.py
```

[Python reference](docs/python-sdk.md)
</details>

<details>
<summary><b>JavaScript and TypeScript</b></summary>

```bash
npm install cleave-ctx
```

npm currently has version 1.0.0, which doesn't include the binary. Install that with `pip` or `cargo` first, so that `cleave` is on your `PATH`, or set `CLEAVE_BIN` to its location.

```js
import { Cleave } from "cleave-ctx";

const repo = new Cleave(".");
try {
  const hits = await repo.locate("Module imported twice under import-mode=importlib", { limit: 3 });
  for (const hit of hits) console.log(hit.score.toFixed(2), hit.path);
} finally {
  await repo.close();
}
```

[JavaScript reference](docs/js-sdk.md)
</details>

<details>
<summary><b>Coding agents (MCP)</b></summary>

`cleave mcp <dir>` is an MCP server over stdio with 8 tools. For Claude Code:

```bash
claude mcp add cleave -- cleave mcp /absolute/path/to/repo
```

For clients that read a JSON file:

```json
{
  "mcpServers": {
    "cleave": {
      "command": "cleave",
      "args": ["mcp", "/absolute/path/to/repo"]
    }
  }
}
```

[Command line and MCP reference](docs/cli-and-mcp.md)
</details>

<details>
<summary><b>Rust</b></summary>

```bash
cargo add cleave-ctx
```

The library is called `cleave`:

```rust
use cleave::{Cleave, ContextOptions};

let mut ctx = Cleave::open(".")?;
let files = ctx.locate("authentication middleware", 10)?;
let bundle = ctx.context("verify_jwt_token", ContextOptions::default())?;
```

[Rust reference](docs/rust-api.md)
</details>

## Once you have the file

The same index answers a few follow-up questions. These run in the pytest checkout from above:

| Command | What you get |
| --- | --- |
| `cleave smart . import_path --budget 4800` | The code of the best-matching symbols, with one-line signatures of what they call and what calls them, cut to a character budget |
| `cleave impact . import_path` | What calls or imports a symbol, directly or through others, and the tests that reach it |
| `cleave search . "import mode"` | Matching functions, classes and methods instead of files |

Add `--json` to any of them.

## Replay logs

[`replay/`](replay/) holds the per-issue logs behind the results: ranked files from Cleave, BM25 and semble, the score that two GPU encoders gave each candidate, and timings. You can test a cut-off, a fusion rule or a router on a laptop, without a GPU or a clone of any repository.

```bash
git clone https://github.com/narensen/Cleave && cd Cleave/replay
pip install numpy
python3 analysis/reproduce_tables.py --out results.json
```

That rebuilds every result table in under a minute. [`replay/README.md`](replay/README.md) shows how to score your own rule, and [`replay/DATA_CARD.md`](replay/DATA_CARD.md) describes every field.

## Limits

- **It matches words.** If the issue and the code share no terms, Cleave won't find the file. Queries with identifiers, option names or error names work best.
- **Expect to look at more than one file.** The right file is first about half the time and in the top 5 about four times out of five.
- **Packed context is not a search method.** At the same number of characters, reading the top-ranked files covers the right file more often than `cleave smart` does (75.5% against 55.1%).
- **Symbols are weaker outside Python, TypeScript, JavaScript and Rust**, where there is no full parser.
- **Large files are skipped.** Files over 512 KB and vendored folders such as `node_modules` are not indexed.

More in [docs/limits.md](docs/limits.md).

## Contributing

Bug reports are welcome, above all issues where Cleave ranks the wrong file. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Cite

Please cite the software. GitHub's "Cite this repository" button gives you BibTeX, taken from [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE). The benchmarks, repositories and models behind the replay logs keep their own licenses.
