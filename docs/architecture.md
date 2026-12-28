# Architecture

Cleave is a compiled, zero-daemon Rust engine (`~15.5K` LOC) engineered for cold-start speed on ephemeral checkouts, developer laptops, CI sandboxes, and multi-worktree coding agents.

## 1. Four-Stage Indexing Pipeline (`cleave build`)

1. **Source Ingestion & Incremental Skip:** Enumerates tracked source files via `git ls-files` (falling back to directory walk outside Git repos), skips 15 generated/vendor directories (`node_modules`, `target`, `.venv`, `dist`, `vendor`, etc.) and files `> 512 KB`, and skips unchanged files via `git_blob_sha` equality.
2. **Polyglot AST Parsing:**
   - **Native `tree-sitter` grammars:** Python, TypeScript/TSX, JavaScript/JSX, and two-pass Rust (structs/traits/functions followed by inherent and trait `impl` blocks).
   - **AST-lite fallback:** Brace/indentation parser covering Go, Java, C/C++, Ruby, C#, PHP, Swift, Kotlin, and 25+ extensions.
   - Extracts typed symbol nodes (`Class`, `Function`, `Method`, `Type`, `Const`), imports, call sites, and up to 24 lexical anchors per symbol (quoted literals, `PascalCase`, `ALL_CAPS`, and long `snake_case` identifiers).
3. **Cross-File Resolution:** Resolves imports, type relations, inheritance, and function calls across shards with typed confidence levels (`Exact`, `Import`, `Name`).
4. **Dual Persistence:** Writes deterministically sorted JSON shards to `.cleave/files/<path>.json` and builds a derived gitignored cache at `.cleave/index.sqlite` that rebuilds automatically only when `shards_fingerprint()` (SHA-256 over shard lengths and timestamps) changes.

## 2. Stage-1 File Localization (`locate`)

Queries are split across `camelCase`, `PascalCase`, and `snake_case` boundaries (`tokenize_terms`) and scored over AST nodes via field-weighted BM25F (`k1 = 1.2`, `b = 0.75`):

- **Field weights:** `name = 5.5`, `sig = 2.2`, `doc = 2.0`, `parent_doc = 1.5`, `path = 1.4`, `anchors = 1.35`, `parent = 0.5` (exact token matches get full weight; prefix/substring matches of length `>= 4` get `0.65x`), scaled by query-term coverage `1 + 0.4(|M|/|Q|)`.
- **File aggregation:** Combines each file's top-4 symbol hits (`top1 + 0.35 * sum(top2..4)`, down-weighting non-production/test files by `0.08`) and fuses with whole-file BM25 (`fast_file_bm25`, `3x` path weighting) via:

$$
S(f) = w_{\text{bm25}}\frac{\text{BM25}(f)}{\max \text{BM25}} + w_{\text{ast}}\frac{\text{AST}(f)}{\max \text{AST}} + w_{\text{rrf}}\left(\frac{1}{k+r_{\text{ast}}(f)} + \frac{1}{k+r_{\text{bm25}}(f)}\right)
$$

with default weights `(0.58, 0.42, 3.5, 25)`.

## 3. Stage-2 Budgeted Dependency Packaging (`context` / `smart_context`)

Rather than dumping entire files into an LLM prompt, `smart_context`:

1. Selects the top 1–3 focus symbols via AST+BM25F.
2. Allocates **~65%** of the character budget (default `4,800` chars ≈ `1,200` tokens) to exact focus symbol source spans.
3. Runs 1–2 hop BFS over `Calls`, `Imports`, `Inherits`, `Implements`, and `Tests` edges to pack compact 1-line dependency signatures into the remaining **~35%** budget.

## 4. Where Things Live

| File | What it holds |
| --- | --- |
| `src/search.rs` | BM25F over symbols, whole-file BM25, the fusion, and the ablation profiles |
| `src/retrieval.rs` | Context packing, impact, taint and search across workspaces |
| `src/resolve.rs` | Imports, calls and type relations resolved across files |
| `src/store.rs`, `src/update.rs` | JSON shards, the SQLite cache, and incremental builds |
| `src/parse/` | tree-sitter parsers (Python, TypeScript/JavaScript, Rust) and the fallback parser |
| `src/mcp.rs`, `src/client.rs`, `src/bin/cleave.rs` | MCP server, Rust client, command line |

## 5. Evaluation

Results on 857 GitHub issues are in the [README](https://github.com/narensen/Cleave#results). The logs and the scripts that rebuild every table are in [`replay/`](https://github.com/narensen/Cleave/tree/main/replay).
