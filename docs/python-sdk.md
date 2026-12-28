# Python SDK Reference (`cleave-ctx`)

Zero external runtime dependencies (Python 3.9+). Communicates with a persistent `cleave mcp` Rust worker over stdio JSON-RPC 2.0, keeping the AST and dependency graph resident in memory across calls.

## Installation

Prebuilt wheels bundle the native `cleave` Rust binary directly (Linux x64/arm64, macOS arm64/x64, Windows x64) — **no Rust or Cargo needed**:

```bash
pip install cleave-ctx
```

## `Cleave` Client

```python
from cleave_ctx import Cleave

with Cleave("/path/to/repo") as ctx:
    files = ctx.locate("verify_jwt_token", limit=10)
    bundle = ctx.context("verify_jwt_token", budget=4800, depth=2)
```

### Constructor

```python
Cleave(
    root: str | os.PathLike[str],
    *,
    workspaces: Sequence[str | os.PathLike[str]] = (),
    binary: Optional[str | os.PathLike[str]] = None,
)
```

- `root` — primary repository directory (auto-builds `.cleave/` on first open if absent).
- `workspaces` — optional extra repositories attached for federated `search()` and cross-repo `context()`.
- `binary` — optional explicit path to the `cleave` executable (defaults to `CLEAVE_BIN` / `PATH` / repo `target/`).

Always use `with Cleave(...) as ctx:` or call `ctx.close()` when finished so the background Rust worker exits cleanly.

## Methods

### `locate(query, *, limit=10, ablation="auto") -> list[FileHit]`

Ranks candidate files for a natural-language or code query using AST+BM25F fusion.

- `ablation`: `"auto"` (recommended: disables trigrams on Python, uses `bm25_ast` on polyglot), `"bm25_ast"`, `"no_trigram"`, `"bm25_only"`, `"all"`.
- Returns `list[FileHit]` with fields `.path`, `.score`, `.hit_count`, `.top_symbols`, `.raw`.

### `context(query, *, budget=4800, depth=2, include_tests=True) -> ContextBundle`

Packages top focus symbol source spans plus 1–2 hop structural neighbor signatures within a character budget (`budget <= 24000`).

Returns `ContextBundle`:

- `.text: str` — ready-to-paste prompt markdown
- `.focus: list[dict]` — selected focus symbol slices (`node`, `span`, `code`, `truncated`)
- `.relations: list[dict]` — 1–2 hop neighbor edges and nodes
- `.affected_tests: list[dict]` — graph-linked test symbols
- `.omitted: int` — count of truncated/dropped neighbors
- `.stats: TokenSavings` — `.delivered_chars`, `.delivered_tokens_est`, `.naive_chars`, `.naive_tokens_est`, `.saved_pct`

### `search(query, *, limit=20) -> list[dict]`

Searches ranked AST symbols across the primary repository and any attached `workspaces`.

### `impact(target, *, depth=3, limit=40) -> dict`

Computes reverse transitive callers, entrypoints, and affected tests for a symbol name, symbol ID, or file path.

### `taint(target=None, *, depth=4) -> dict`

Runs static source-to-sink call-chain taint tracing (optionally scoped to `target`).

### `source(symbol_id) -> dict`

Fetches the exact AST line span (`path`, `span`, `code`) for a symbol node ID.

### `update_files(rel_paths) -> UpdateReport`

Incrementally re-parses only the specified relative file paths (e.g., `["src/auth.py"]`) and refreshes the in-memory worker graph.

### `reindex() -> list[BuildReport]`

Runs an incremental rebuild across all loaded workspaces and returns `BuildReport` objects (`.total_files`, `.total_nodes`, `.total_edges`, `.parsed`, `.removed`, `.unchanged`).

## Recipe: Lazy Top-$K$ Dense Reranking

Use Cleave as a CPU first stage and encode **only the top-$K$ candidate files** with a neural code embedder, instead of indexing the whole repository. In the [replay logs](https://github.com/narensen/Cleave/tree/main/replay), the top 20 or 30 files kept CodeRankEmbed within 0.02 MRR of a full index over 857 issues. The same did not hold for SweRankEmbed-Small.

This example needs `sentence-transformers` and `numpy`. It is a sketch, not the evaluation code:

```python
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from cleave_ctx import Cleave

repo = Path("/path/to/repo")
query = "BlockMatrix indexing returns wrong block when nested"

# Stage 1: CPU candidates (20 files held about 11% of the chunks in the evaluation)
with Cleave(repo) as ctx:
    candidates = ctx.locate(query, limit=20)

# Stage 2: Lazily encode only those K candidate files on GPU
model = SentenceTransformer("nomic-ai/CodeRankEmbed", trust_remote_code=True)
q_vec = model.encode(query, normalize_embeddings=True)

scored = []
for hit in candidates:
    text = (repo / hit.path).read_text(errors="ignore")
    chunks = [f"File: {hit.path}\n{text[i:i+1600]}" for i in range(0, len(text), 1600)]
    c_vecs = model.encode(chunks, batch_size=16, normalize_embeddings=True)
    score = float(np.max(c_vecs @ q_vec))
    scored.append((score, hit.path))

scored.sort(reverse=True)
for score, path in scored[:5]:
    print(f"{score:.4f}  {path}")
```
