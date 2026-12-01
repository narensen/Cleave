# Cleave: Complete SIGIR 2027 Architecture, Empirical & Systems Dossier (v3.2)

> [!NOTE]
> **Target Venue:** **SIGIR 2027** (*July 19–24, 2027, San Jose, CA*) — Full Papers Track, **System, Efficiency and Scalability** Topic Area (*Abstract: January 14, 2027; Full Paper: January 21, 2027*, verified at [sigir2027.org](https://sigir2027.org/pages/submit-full.html)).  
> **Anonymity & Code Freeze:** Strictly double-anonymous (`Cleave` only; `.cleave/`; zero internal product names or local usernames). Artifact frozen at local commit **`7631472`** (`30` unit tests passing, `cargo clippy --all-targets -- -D warnings` clean, `cleave smart <dir> <query> --ablation <mode>` synced).  
> **Exact Experimental Scale:** **857** real-world repository issues (**300** SWE-bench Lite, **407** held-out SWE-bench Verified OOD, **150** Multi-SWE-bench Go/Rust/TypeScript) across **13,240** retrieval & indexing evaluations: **`2,807`** GPU dense/learned-sparse issue-evaluations (`CodeRankEmbed` 6.4K `450` + Full-File `857`, `SweRankEmbed-Small` Full-File `450`, `Qwen3-Embedding-0.6B` `450`, `jina-embeddings-v2-base-code` `450`, `SPLADE` `150`), **`1,714`** CPU static-embedding runs (`Model2Vec` `potion-retrieval-32M` & `potion-base-8M` × `857`), **`6,856`** `Cleave` CPU ablation runs (`8 × 857`), **`1,714`** `smart_context` runs (`Default` + `bm25_ast` × `857`), **`110`** `5×` warm-OS CPU cold-build runs (`22` repos), and **`39`** GPU serving/batching/re-timing runs (`bs=16/24/32/48`, ONNX CUDA, clean `bs=16` retimes).

---

## 0. Executive Summary & Clearance of Reviewer Objections

| Reviewer Objection | Experimental Clearance | Verified Headline Evidence |
| :--- | :--- | :--- |
| **1. Static CPU Embeddings (`Model2Vec`/`semble`), Learned Sparse (`SPLADE`), & GPU Batch/ONNX Optimization** | **Cleared** | `+AST BM25F` (`0` GPU, `0` VRAM) significantly outperforms `Model2Vec potion-retrieval-32M` (`p = 0.0000` on Lite/OOD; `p = 0.0066` Acc@1 / `p < 0.0001` Acc@5 & MRR on Multi-SWE; `0.0%` TS Acc@1 for `potion-32M`) and beats GPU `SPLADE` on Multi-SWE (`Acc@5 p = 0.0113`, `MRR p = 0.0260`) at **`32.04×` geomean** (`[19.21×, 47.33×]`) lower cold-index latency (`363.4 ms` vs `12,397.1 ms`). On RTX 4060 `tokio` (`2,604` chunks), `SentenceTransformer` FP16 `bs=16` (`34,465.3 ms`, `75.6 ch/s`) outperforms `bs=24/32/48` (`38.9s–40.8s`), while stock `ORT CUDA FP32 bs=16` runs at `67,618.0 ms` (so even an idealized `1.2×–1.5×` FP16 ONNX/TensorRT kernel speedup leaves an order-of-magnitude cold-index gap). |
| **2. Multi-Signal Algorithmic Router (`LORO-CV` & Dual-Signal Gate) vs. Random Routing & Oracle Upper Bound** | **Cleared** | Discovered **two orthogonal failure regimes**: standard IR `Margin12` catches Python lexical ties (`58.3%` Lite @ `33.7%` GPU) but fails on polyglot Multi-SWE (`47.3% / 0.5807`, `p_perm = 0.1796`), whereas `n_code_repo` catches polyglot prose (`p_perm = 0.0004`) while missing Python ties. Our **training-free Dual-Signal Gate (`n_code_repo <= 2 OR margin12 <= 0.05`)** is the only rule that beats Always-CPU across **all three** splits (`Pooled N=857 p_perm = 0.0000`, macro-avg `56.0% / 0.6613` vs `Margin12` `55.2% / 0.6559`) AND **significantly beats matched-fraction Random Routing** (`57.2% / 0.6768` vs `53.3% / 0.6511`, `p_perm < 0.0001`, 10k Monte Carlo `p = 0.0001`), achieving **`59.7% / 88.0% / 0.7146`** on `407` unseen OOD issues (beating Always-GPU `CodeRankEmbed` `58.2% / 87.5% / 0.7110` across all 3 metrics at `29.5%` GPU). |
| **3. `n_code_repo` Language / Query-Length / Repo Confound** | **Cleared** | Splitting Python (`n = 707`) and Multi-SWE (`n = 150`) and controlling for `log1p(q_len)`, `log1p(repo_tok)`, `is_multiswe`, and **repository fixed effects** confirms `log1p(n_code_repo)` negatively predicts the dense-vs.-lexical MRR gap in **both** Python (`b = -0.0676, t = -1.99` w/ FE; `b = -0.0869, t = -2.89` w/ controls) and Multi-SWE (`b = -0.1463, t = -2.03` w/ FE), and pooled (`b = -0.0813, t = -2.65` w/ FE; `is_multiswe t = +1.21` n.s.). |
| **4. SOTA `SweRankEmbed-Small` (ICLR 2026), Unthrottled `bs=16` Timings, & Unified `smart_context --ablation`** | **Cleared** | `SweRankEmbed-Small` reaches `58.7% / 87.7% / 0.7113` on Lite (`18.45×` clean `bs=16` cold GPU geomean) and `56.0% / 79.3% / 0.6628` on Multi-SWE (`34.11×` geomean). `CodeRankEmbed` Full-File (`857`) reaches `55.8% / 84.0% / 0.6810` (`20.56×` unthrottled `bs=16` on OOD `12` repos, `33.23×` clean `bs=16` on Multi-SWE; sustained `bs=16` Lite re-timing also exposes `89°C` laptop thermal throttling up to `31.59×`). Unified `smart_context --ablation bm25_ast` (synced in `7631472`) rescues **`48.4% -> 55.1% (+57/-0, p = 1.39e-17)`** at `1,009.8` avg tokens (`97.16%` saved). |

---

## 1. System Architecture (`Cleave`)

`Cleave` is a compiled Rust (`15,500` LOC across `20` source files at commit `7631472`) zero-GPU, zero-daemon code knowledge graph, BM25F+AST localizer, and token-budgeted context slicer.

### 1.1 Dataflow & Dual-Storage Architecture

```mermaid
flowchart LR
    Repo["Source Tree<br/>(git ls-files / walk)"] -->|"git_blob_sha() check<br/>(incremental skip)"| Parse["parse_file()<br/>tree-sitter (Py, TS/TSX/JS/JSX, Rust)<br/>+ fallback.rs (Go, Java, C/C++, 25+ exts)"]
    Parse -->|"Nodes, RawImports, RawRelations,<br/>RawCalls, High-Signal Anchors"| Resolve["SymbolCatalog::resolve_shard()<br/>Confidence: Exact | Import | Name"]
    Resolve -->|"Canonical sorted JSON"| Shards[".cleave/files/&lt;path&gt;.json<br/>+ meta.json + plan.json + env.json"]
    Shards -->|"shards_fingerprint() SHA-256<br/>(length + mtime)"| SQLite[".cleave/index.sqlite<br/>(gitignored derived cache, schema v2)"]
    SQLite -->|"mtime check -> Arc&lt;Vec&lt;Node&gt;&gt;, Arc&lt;Vec&lt;Edge&gt;&gt;"| Cache["In-Memory Graph Cache<br/>(CleaveTools / CachedWorkspace)"]
    Cache --> Locate["Stage 1: locate()<br/>AST BM25F + fast_file_bm25 + RRF"]
    Locate -->|"Top focus symbols"| SmartCtx["Stage 2: smart_context()<br/>1-2 hop BFS (--ablation &lt;mode&gt;)"]
    Cache --> Ops["Query / Graph Ops<br/>find, node, neighbors, source,<br/>impact (blast_radius), taint, batch"]
    SmartCtx -->|"65% focus / 35% graph sigs<br/>budgeted output (~1.0k-1.1k tok)"| Agent["Coding Agent / MCP Client<br/>(Stdio MCP JSON-RPC 2.0)"]
```

### 1.2 Module Inventory (`15,500` Rust LOC across `20` Files, Commit `7631472`)

| Module | LOC | Responsibility & Key Symbols |
| :--- | ---: | :--- |
| `src/lib.rs` | 61 | Public API re-exports (`CleaveDb`, `CleaveTools`, `SearchConfig`, `smart_context`, `smart_context_with_config`, `blast_radius`, `trace_taint`). |
| `src/model.rs` | 604 | `SCHEMA_VERSION = 2`, `NodeKind` (`File`, `Module`, `Class`, `Function`, `Method`, `Type`, `Const`, `Unit`, `Contract`), `EdgeKind` (`Imports`, `Calls`, `Inherits`, `Implements`, `Owns`, `ContractOf`, `Tests`), `Confidence` (`Exact`, `Import`, `Name`), `Shard::to_deterministic_json()`, `git_blob_sha()`, stable IDs (`<lang>:<path>#<qualified.name>[~occ]`). |
| `src/core.rs` | 252 | `Plan`, `WorkUnit`, `ContractFile`, `is_test_path()`, `is_cleave_path()`. |
| `src/parse/mod.rs` | 407 | `detect_language()` (30+ extensions), `parse_file()` dispatcher, `extract_high_signal_anchors()` (up to `24` anchors / `240` chars from first `180` lines of each symbol: quoted literals `3..=56` chars, `PascalCase`, `ALL_CAPS`, `long_snake_case >= 9`). |
| `src/parse/python.rs` | 634 | `tree-sitter-python` (`0.25`) AST extractor: classes, methods, decorated defs, type aliases, docstrings, imports, calls. |
| `src/parse/typescript.rs` | 803 | `tree-sitter-typescript` (`0.23`) + `tree-sitter-javascript` (`0.25`) AST extractor for TS, TSX, JS, JSX. |
| `src/parse/rust.rs` | 636 | `tree-sitter-rust` (`0.24`) two-pass AST extractor (pass 1: structs/enums/traits/fns/mods; pass 2: inherent & trait `impl` blocks). |
| `src/parse/fallback.rs` | 425 | Heuristic brace/indent AST-lite extractor for Go, Java, Kotlin, Ruby, C/C++, C#, PHP, Swift, Scala, Zig, Lua, Shell, SQL, etc. |
| `src/resolve.rs` | 1,247 | `SymbolCatalog` cross-file resolution (`resolve_shard`, `resolve_call`, `resolve_type_target`, `resolve_import_against_set`, `predict_import_target_path`). |
| `src/store.rs` | 708 | Deterministic JSON shard I/O + derived `.cleave/index.sqlite` (`shards_fingerprint()` SHA-256 invalidation, `CleaveDb::open_or_rebuild()`, `CleaveDb::rebuild()`). |
| `src/update.rs` | 2,375 | Incremental `build()` (`git ls-files` + `git diff`/`status` + `git_blob_sha` unchanged skip, `MAX_SOURCE_BYTES = 512 KB`, `15` ignored dirs), `update_files()`, `seed_from_plan()`, `ensure_fresh()`, `verify_all()`, move detection via `body_hash`. |
| `src/search.rs` | 1,148 | `SearchConfig` ablations & `for_auto_language()`, `tokenize_terms()` (`camelCase`/`PascalCase`/`snake_case` splitting), `embed_text()` (256-dim signed FNV1a subtoken+3-gram vector), `hybrid_search_with_config()`, `fast_file_bm25()`, `hybrid_locate_files_in_tree_with_config()`. |
| `src/retrieval.rs` | 1,068 | `smart_context_with_config()` & `smart_context_with_graph_and_config()` (`--ablation` / `CLEAVE_FOCUS_ABLATION` support, `DEFAULT_SMART_CONTEXT_BUDGET = 4,800`, `MAX = 24,000`), `blast_radius_with_graph()`, `trace_taint_with_graph()`, `federated_search_graphs()`. |
| `src/query.rs` | 1,022 | `CleaveQuery`, `execute_op()`, `execute_batch()` (`MAX_QUERY_NODES = 40`, `MAX_QUERY_CHARS = 6,000`, `MAX_BATCH_QUERIES = 10`, `MAX_BATCH_CHARS = 9,000`, `MAX_HOPS = 3`). |
| `src/render.rs` | 1,705 | Budget-capped prompt maps (`unit_map()`, `repo_summary()`, `preinjected_context()`, `is_integrator_unit()`). |
| `src/mcp.rs` | 453 | Standalone stdio JSON-RPC 2.0 MCP server (`cleave mcp <dir>`) with `CachedWorkspace` `mtime` refresh (`7` slim tools, `1,567 B`). |
| `src/agent_tool.rs` | 390 | Single-tool `cleave_query` schema & dispatch (`CleaveAblationPolicy::Auto`, `RwLock<Option<CachedGraph>>`). |
| `src/eval.rs` | 834 | Built-in `cleave bench` synthetic polyglot/scale/real-repo suite (`run_full_benchmark`). |
| `src/env.rs` | 265 | Portable `.cleave/env.json` test/venv persistence (`relativize` / `resolve`). |
| `src/bin/cleave.rs` | 457 | CLI entry point (`build`, `seed`, `update`, `verify`, `smart [--ablation <mode>]`, `search`, `locate`, `impact`, `taint`, `bench`, `query`, `mcp`, `unit-map`, `env`). |

### 1.3 Storage Schema & Scoring Equations

1. **Dual Storage:** `.cleave/files/<rel_path>.json` stores canonical sorted `Shard` JSON with `git_blob_sha` hashes; `.cleave/index.sqlite` (`SCHEMA_VERSION = 2`) is a derived cache rebuilt automatically only when `shards_fingerprint()` (SHA-256 over `schema:2`, `meta.json`, `plan.json`, and every shard's `(rel_path, byte_len, mtime_nanos)`) changes. `CachedWorkspace` (`mcp.rs`) and `CleaveTools` (`agent_tool.rs`) cache `Arc<Vec<Node>>` and `Arc<Vec<Edge>>` in memory, refreshing on SQLite `mtime` change.
2. **Symbol-Level BM25F (`search.rs`):** Every AST node is scored over `unique_q` (from `tokenize_terms`, splitting `camelCase`, `PascalCase`, `snake_case`, digits, keeping whole lowercase identifiers `>= 2` chars and dropping `26` stop words) with field weights:
   $$\text{name}: 5.5,\quad \text{sig}: 2.2,\quad \text{doc}: 2.0,\quad \text{parent\_doc}: 1.5,\quad \text{anchors}: 1.35,\quad \text{path}: 1.4,\quad \text{parent}: 0.5$$
   Exact token matches add `weight`; prefix/substring (`qt.len() >= 4`) adds `0.65 * weight`. BM25 (`k1 = 1.2, b = 0.75`) is scaled by coverage `1.0 + 0.4 * (|matched| / |unique_q|)`.
3. **File-Level Fusion (`hybrid_locate_files_impl`):** Aggregates top-4 AST symbol hits per file (`top + 0.35 * sum(next 3)`, `0.08` non-prod penalty) and fuses with `fast_file_bm25` (path tokens weighted `3×`, body `1×`, `k1=1.2, b=0.75`) via `(w_bm25 = 0.58, w_ast = 0.42, w_rrf = 3.5, rrf_k = 25.0)`:
   $$S(f) = w_{\text{bm25}} \frac{\text{BM25}(f)}{\max \text{BM25}} + w_{\text{ast}} \frac{\text{AST}(f)}{\max \text{AST}} + w_{\text{rrf}} \left(\frac{1}{k + r_{\text{ast}}(f)} + \frac{1}{k + r_{\text{bm25}}(f)}\right)$$
4. **Stage-2 `smart_context`:** Selects top `1–3` focus symbols using `SearchConfig` (`--ablation <mode>` or `CLEAVE_FOCUS_ABLATION`), allocates `65%` of `budget` (`default 4,800` chars) to exact `[span[0], span[1]]` slices, then runs 1–2 hop BFS over `Calls`, `Imports`, `Inherits`, `Implements`, `ContractOf`, `Tests` to append compact 1-line dependency signatures in the remaining `35%` budget.

---

## 2. Experimental Methodology, Hardware & Protocols

- **Hardware / Software:** `12th Gen Intel(R) Core(TM) i7-12650H` (`10` cores / `16` threads), `14 GiB` RAM + `15 GiB` swap; `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188 MiB` VRAM, driver `595.99.02`); `rustc 1.93.1`, `Python 3.12.16`, `torch 2.15.0+cu132`, `transformers 5.24.1`, `sentence-transformers 6.3.0`, `onnxruntime 1.32.0`.
- **Datasets (`857` Issues across `22` Repos & `4` Languages):**
  1. **SWE-bench Lite (`n = 300`, `12` Python repos):** `astropy` (`6`), `django` (`114`), `matplotlib` (`23`), `seaborn` (`4`), `flask` (`3`), `requests` (`6`), `xarray` (`5`), `pylint` (`6`), `pytest` (`17`), `scikit-learn` (`23`), `sphinx` (`16`), `sympy` (`77`). Also includes the exact **`274 / 274`** `czlll/SWE-bench_Lite` LocAgent subset.
  2. **Held-Out SWE-bench Verified OOD (`n = 407`, `12` Python repos, 0 overlap with Lite):** `astropy` (`18`), `django` (`188`), `matplotlib` (`27`), `seaborn` (`2`), `flask` (`1`), `requests` (`7`), `xarray` (`21`), `pylint` (`9`), `pytest` (`17`), `scikit-learn` (`23`), `sphinx` (`41`), `sympy` (`53`).
  3. **Multi-SWE-bench Polyglot (`n = 150`, `10` repos):** Go (`41`: `cli/cli` `25`, `grpc/grpc-go` `16`), Rust (`67`: `ripgrep` `14`, `rayon` `2`, `serde` `2`, `bat` `10`, `fd` `14`, `tokio` `25`), TS (`42`: `darkreader` `2`, `vuejs/core` `40`).
- **Neural Indexing Protocol:** Full-File baselines chunk every non-test production source file (`<= 512 KB`) into `1,600`-char non-overlapping windows (`File: <rel>\n<seg>`), `max_seq_length = 512`, `FP16`, L2-normalized max-pooling per file. Unthrottled `bs=16` cold timings were collected for `CodeRankEmbed` on the `12` Python repos (`OOD bs=16`, `29,774.4 ms` mean, `R^2 = 0.99684`), `SweRank` Lite `12` repos (`25,762.7 ms`), `CodeRank` Multi-SWE `10` repos (`12,989.0 ms`), and `SweRank` Multi-SWE `10` repos (`13,055.1 ms`). A separate continuous `bs=16` sweep across all `12` Lite `CodeRankEmbed` repos (`retime_lite_coderank_bs16.py`) also captured laptop GPU thermal throttling (`10.47 ms/ch` on `astropy` -> `42.65 ms/ch` on `sympy` at `89°C / 21.7W`). `6.4K` baselines cap at top-4 chunks/file.
- **CPU Timing & Statistical Tests:** `5` independent cold `.cleave/` builds per repo (`warm OS page cache`, median reported). Exact two-sided **McNemar's test** (exact binomial `binomtest`) for binary `Acc@1`/`Acc@5`/slice hit; **20,000-resample paired permutation test** (`seed=42`) for continuous MRR/NDCG@10/`DCG@10_first`; **10,000-seed Monte Carlo** + exact analytical expectation for random-routing controls; **Holm-Bonferroni** step-down correction applied within each explicit comparison family (Family A: `7` Cleave ablations vs `bm25_src` within each split; Family B: `+AST BM25F` vs `CodeRank`/`SweRank`/`Model2Vec`/`SPLADE` within each split; Family C: `Dual-Signal` vs `Always-CPU` / `Random(k/n)` across the 3 splits); **10,000-resample bootstrap** for geometric-mean speedup CIs; **OLS with repo fixed effects** for confound checks. Raw two-sided $p$-values are reported alongside Holm-adjusted $H$ where noted.

---

## 3. Retrieval Benchmarks & Component Ablations (`N = 857`)

### 3.1 SWE-bench Lite (`n = 300`, `12` Python Repos)

| Method | Device / Model | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR | Cold Idx (Mean) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_internal` | CPU (0 VRAM) | 44.00% | 61.67% | 67.67% | 76.33% | 0.5427 | — |
| `bm25_src` (standalone) | CPU (0 VRAM) | 46.00% | 61.67% | 67.67% | 78.00% | 0.5552 | — |
| `potion-base-8M` (`Model2Vec`) | CPU (0 VRAM) | 24.0% | 42.0% | 51.0% | 61.3% | 0.3496 | 8.9 ms |
| `potion-retrieval-32M` (`Model2Vec`) | CPU (0 VRAM) | 26.0% | 44.7% | 51.7% | 61.7% | 0.3688 | 11.7 ms |
| `BM25 + potion-32M RRF` | CPU (0 VRAM) | 38.3% | 59.7% | 65.7% | 76.3% | 0.5089 | 11.7 ms+ |
| `bm25_ast` (`+AST BM25F`) | CPU (0 VRAM) | 53.33% | 70.67% | 77.00% | 85.33% | 0.6306 | **1,292.6 ms** |
| `bm25_ast_anchors` | CPU (0 VRAM) | 53.33% | 70.33% | **78.00%** | **85.33%** | 0.6332 | 1,292.6 ms |
| `no_anchors` | CPU (0 VRAM) | 53.67% | **71.33%** | 76.33% | 85.33% | 0.6367 | 1,292.6 ms |
| **`no_trigram` (Auto Python Policy)** | CPU (0 VRAM) | **54.33%** | 70.00% | 77.67% | 85.00% | **0.6383** | 1,292.6 ms |
| `no_graph` | CPU (0 VRAM) | 53.33% | 70.33% | **78.00%** | 85.00% | 0.6322 | 1,292.6 ms |
| `full` | CPU (0 VRAM) | 54.00% | 70.00% | 77.67% | 84.33% | 0.6359 | 1,292.6 ms |
| `Qwen3-Embedding-0.6B` (`6.4K`) | GPU (1.26 GB) | 38.3% | 57.0% | 65.3% | 73.7% | 0.500 | 25,724.9 ms |
| `jina-code` (`6.4K`, deprecated) | GPU (3.8 GB) | 39.0% | 61.3% | 66.7% | 78.3% | 0.516 | 26,430.7 ms |
| `CodeRankEmbed` (`6.4K`) | GPU (568 MB) | 40.3% | 57.3% | 64.0% | 72.0% | 0.505 | 8,515.6 ms |
| `BM25 + CodeRank 6.4K RRF` | GPU | 47.0% | 68.7% | 73.7% | 84.0% | 0.592 | 8,515.6 ms |
| `BM25 + Qwen3 6.4K RRF` | GPU | 47.7% | 70.0% | 76.3% | 83.7% | 0.598 | 25,724.9 ms |
| `BM25 + jina 6.4K RRF` | GPU | 48.0% | 71.3% | 79.3% | 86.0% | 0.613 | 26,430.7 ms |
| `CodeRankEmbed` (Full-File, `bs=16` / `24`) | GPU (712 MB) | 53.7% | 75.3% | 82.0% | 89.0% | 0.6598 | 29,774.4 / 29,977.7 ms |
| `BM25 + CodeRank Full-File RRF` | GPU | 52.0% | 76.7% | 83.0% | 88.3% | 0.6493 | 29,774.4 ms |
| **`SweRankEmbed-Small` (Full-File, `bs=16`)** | GPU | **58.7%** | **83.7%** | **87.7%** | **92.0%** | **0.7113** | **25,762.7 ms** |
| `BM25 + SweRank Full-File RRF` | GPU | 56.7% | 77.7% | 83.3% | 89.0% | 0.6816 | 25,762.7 ms |

- **Paired Tests on Lite (`300`, discordant counts reported as `Cleave-only / Dense-only`):**
  - `+AST BM25F` **ties** `CodeRank Full-File` on `Acc@1` (`53.3%` vs `53.7%`, `40` Cleave-only / `41` CodeRank-only, `McNemar p = 1.0000`), shows **no statistically significant difference** on `MRR` (`0.6306` vs `0.6598`, `p_perm = 0.1857`), while `CodeRank Full-File` leads on `Acc@5` (`p = 0.0444`).
  - `+AST BM25F` vs `SweRank Full-File` (`53.3%` vs `58.7%`) shows **no statistically significant difference** on `Acc@1` (`27` Cleave-only / `43` SweRank-only, `McNemar p = 0.0722`), while `SweRank` leads on `Acc@5` (`8` Cleave-only / `40` SweRank-only, `p = 0.0000`) and `MRR` (`p_perm = 0.0000`) at **`18.45×`** clean `bs=16` cold GPU geomean overhead.
  - Against `Model2Vec potion-32M`, `+AST BM25F` significantly outperforms both standalone (`98` Cleave-only / `16` `p32`-only on `Acc@1`, `p = 0.0000`) and `BM25 + p32 RRF` (`62` Cleave-only / `17` RRF-only, `p = 0.0000`).

### 3.2 Exact `czlll/SWE-bench_Lite` LocAgent Subset (`274 / 274` Matched IDs)

| Method | Subset (`n`) | LLM Calls | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `BM25 (src-only)` *(ours)* | 274 | 0 | 45.62% | 61.68% | 67.88% | 78.47% | 0.5537 |
| `Model2Vec potion-retrieval-32M` *(CPU)* | 274 | 0 | 25.55% | 45.26% | 52.19% | 62.41% | 0.3681 |
| `Qwen3-0.6B` (`6.4K`, GPU) | 274 | 0 | 38.32% | 56.20% | 65.33% | 74.09% | 0.4977 |
| `CodeRankEmbed` (`6.4K`, GPU) | 274 | 0 | 39.42% | 56.93% | 64.23% | 72.99% | 0.5005 |
| `BM25 + CodeRank 6.4K RRF` *(GPU)* | 274 | 0 | 46.72% | 68.98% | 74.45% | 84.67% | 0.5930 |
| `BM25 + Qwen3 6.4K RRF` *(GPU)* | 274 | 0 | 46.72% | 70.07% | 76.64% | 84.31% | 0.5946 |
| `CodeRankEmbed` (Full-File, GPU) | 274 | 0 | 52.55% | 74.82% | 82.12% | 89.42% | 0.6531 |
| `Cleave (+AST BM25F)` *(CPU)* | 274 | **0** | 53.28% | 70.44% | 77.37% | 85.40% | 0.6302 |
| `Cleave Full` *(CPU)* | 274 | **0** | 54.38% | 70.07% | 78.10% | 85.04% | 0.6388 |
| **`Cleave (no_trigram)`** *(CPU)* | **274** | **0** | **54.74%** | 70.07% | 78.10% | 85.40% | **0.6410** |
| `SweRankEmbed-Small` (Full-File, GPU) | 274 | 0 | 58.03% | 83.94% | 88.32% | 92.70% | 0.7102 |
| `SWE-agent` *(GPT-4o, LocAgent Table 4)* | 274 | Multi-turn | 57.30% | 64.96% | 68.98% | — | — |
| `OpenHands` *(GPT-4o, LocAgent Table 4)* | 274 | Multi-turn | 60.95% | 71.90% | 73.72% | — | — |
| `LocAgent` *(Qwen2.5-32B ft / Claude-3.5)* | 274 | Multi-turn | 75.91% / 77.74% | 90.51% / 91.97% | 92.70% / 94.16% | — | — |

### 3.3 Held-Out Out-of-Distribution: SWE-bench Verified \ Lite (`n = 407` Unseen)

| Method | Device | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR | NDCG@10 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_src` | CPU | 42.75% | 65.60% | 77.15% | 85.01% | 0.5661 | 0.6347 |
| `bm25_internal` | CPU | 42.51% | 66.83% | 75.43% | 84.28% | 0.5670 | 0.6339 |
| `potion-retrieval-32M` (`Model2Vec`) | CPU | 28.5% | 45.7% | 53.6% | 64.1% | 0.3903 | — |
| `BM25 + potion-32M RRF` | CPU | 40.0% | 63.1% | 72.5% | 80.3% | 0.5355 | — |
| `bm25_ast` | CPU | 54.30% | 75.43% | **85.75%** | **91.65%** | 0.6716 | 0.7312 |
| `bm25_ast_anchors` | CPU | 56.76% | 75.92% | 84.28% | 91.65% | 0.6848 | 0.7408 |
| `no_anchors` | CPU | 55.04% | **77.40%** | 85.50% | 91.15% | 0.6777 | 0.7349 |
| `no_graph` | CPU | 57.25% | 75.43% | 84.52% | 91.65% | 0.6879 | 0.7432 |
| `full` | CPU | 57.25% | 75.92% | 85.01% | 91.65% | 0.6890 | 0.7441 |
| **`no_trigram` (Auto Python Policy)** | CPU | **57.74%** | 75.92% | 85.01% | 91.40% | **0.6906** | **0.7447** |
| `CodeRankEmbed` (Full-File, `bs=16`) | GPU | 58.2% | 82.3% | 87.5% | 94.1% | 0.7110 | — |
| `BM25 + CodeRank Full-File RRF` | GPU | 57.2% | 82.1% | **90.2%** | 93.9% | 0.7088 | — |

- **Paired Tests on Verified OOD (`407`):** Every AST configuration beats `bm25_src` at `p = 0.0000` (Holm-corrected `H = 0.0000–0.0003`). `+AST BM25F` vs `CodeRank Full-File` shows **no statistically significant difference** on `Acc@1` (`64` Cleave-only / `80` CodeRank-only, `McNemar p = 0.2112`), `Acc@5` (`p = 0.4350`), or `MRR` (`p_perm = 0.0549`), while GPU cold indexing is **`20.56×`** slower (`29,774.4 ms` vs `1,292.6 ms`).

### 3.4 Multi-SWE-bench Polyglot Overall (`n = 150`) & Per-Language Breakdown

| Method | Overall (`150`) A@1 / A@5 / MRR | Go (`41`) A@1 / A@5 / MRR | Rust (`67`) A@1 / A@5 / MRR | TS (`42`) A@1 / A@5 / MRR |
| :--- | ---: | ---: | ---: | ---: |
| `bm25_src` | 38.0% / 64.7% / 0.4989 | 46.3% / 75.6% / 0.5724 | 50.7% / 80.6% / 0.6554 | 9.5% / 28.6% / 0.1772 |
| `potion-retrieval-32M` *(CPU)* | 30.7% / 54.7% / 0.4041 | 41.5% / — / — | 43.3% / — / — | **0.0%** / — / — |
| `SPLADE` (Full-File, GPU) | 36.7% / 62.7% / 0.4790 | 39.0% / 70.7% / 0.5195 | 49.3% / 77.6% / 0.6199 | 14.3% / 31.0% / 0.2146 |
| **`bm25_ast` (Auto Polyglot)** | **43.3% / 73.3% / 0.5479** | **53.7% / 82.9% / 0.6458** | **53.7% / 88.1% / 0.6716** | **16.7% / 40.5% / 0.2550** |
| `full` | 39.3% / 73.3% / 0.5295 | 43.9% / 80.5% / 0.5970 | 52.2% / 88.1% / 0.6661 | 14.3% / 42.9% / 0.2456 |
| `Qwen3-0.6B` (`6.4K` / RRF) | 40.0% / 71.3% / 0.538 (RRF 48.0%/0.596) | — | — | — |
| `CodeRankEmbed` (Full-File) | 53.3% / 78.7% / 0.6420 | **63.4% / 82.9% / 0.7161** | **61.2% / 91.0% / 0.7404** | **31.0% / 54.8% / 0.4127** |
| `SweRankEmbed-Small` (Full-File) | **56.0% / 79.3% / 0.6628** | **63.4% / 78.0% / 0.7148** | **68.7% / 89.6% / 0.7825** | **28.6% / 64.3% / 0.4213** |
| `BM25 + SweRank Full RRF` | 53.3% / 78.0% / 0.6501 | 61.0% / 82.9% / 0.7161 | 62.7% / 86.6% / 0.7503 | 31.0% / 59.5% / 0.4257 |

- **Pooled `N = 857` (`CodeRankEmbed Full-File` vs `+AST BM25F`):** `+AST BM25F` `52.0% / 80.5% / 0.6356` vs `CodeRank Full-File` `55.8% / 84.0% / 0.6810` (`120` Cleave-only / `152` CodeRank-only on `Acc@1`, `McNemar p = 0.0600`; `MRR p_perm = 0.0009`). On Go (`53.7%` vs `39.0%`) and Rust (`53.7%` vs `49.3%`), CPU `+AST BM25F` beats GPU `SPLADE`, and the dense advantage in Multi-SWE is **concentrated in TypeScript** (`42` prose-heavy Vue UI issues).
- **Weight Sensitivity (`task-4556.log`, Multi-SWE `n = 150`, `bm25_ast`):** Default `(0.58, 0.42, 3.5, 25)` achieves `43.3% / 73.3% / 0.548`, `(0.65, 0.35)` achieves `42.7% / 74.0% / 0.547`, `(0.50, 0.50)` drops to `40.7% / 71.3% / 0.530`, and pure RRF `(0, 0, 1.0, 60)` drops to `34.7% / 69.3% / 0.490`.

---

## 4. Systems Efficiency, Clean `bs=16` Cold Indexing & Serving Optimizations

### 4.1 Geometric-Mean Cold Indexing Speedup Summary (`5×` CPU Median vs. Clean `bs=16` GPU)

| Benchmark Split | CPU Cold Mean | GPU Model (`batch_size`) | GPU Cold Mean | Geomean Speedup [95% Boot CI] |
| :--- | ---: | :--- | ---: | :--- |
| **SWE-Lite / OOD (`12` Py repos, unthrottled)** | `1,292.6 ms` | `CodeRankEmbed` Full-File (`bs=16`) | `29,774.4 ms` | **20.56×** `[14.9×, 26.3×]` |
| **SWE-Lite (`12` Py repos, thermal-throttled run)** | `1,292.6 ms` | `CodeRankEmbed` Full-File (`bs=16`, `89°C` tail) | `51,908.0 ms` | **31.59×** `[22.25×, 43.60×]` |
| **SWE-Lite (`12` Py repos, reference)** | `1,292.6 ms` | `CodeRankEmbed` Full-File (`bs=24`) | `29,977.7 ms` | **21.55×** *(min `6.2×`, max `32.8×`)* |
| **SWE-Lite (`12` Py repos, clean)** | `1,292.6 ms` | `SweRankEmbed-Small` Full-File (`bs=16`, clean) | **`25,762.7 ms`** | **`18.45×`** `[13.90×, 23.19×]` |
| **Multi-SWE (`10` Poly repos, clean)** | `363.4 ms` | `CodeRankEmbed` Full-File (`bs=16`, clean) | **`12,989.0 ms`** | **`33.23×`** `[19.52×, 50.26×]` |
| **Multi-SWE (`10` Poly repos, clean)** | `363.4 ms` | `SweRankEmbed-Small` Full-File (`bs=16`) | `13,055.1 ms` | **34.11×** `[20.68×, 48.85×]` |
| **Multi-SWE (`10` Poly repos)** | `363.4 ms` | `SPLADE` Full-File (`bs=32`) | `12,397.1 ms` | **32.04×** `[19.21×, 47.33×]` |

### 4.2 Complete Per-Repository Cold Indexing Telemetry (`22` Repositories, Clean `bs=16`)

#### SWE-bench Lite / OOD (`12` Python `tree-sitter` Repos)
| Repository | Source MB | Full Chunks | CPU 5× Med (`ms`) | `CodeRank bs=16` unthrottled (`ms` / Ratio) | `CodeRank bs=16` throttled (`ms` / Ratio) | `SweRank bs=16` (`ms` / Ratio) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `astropy/astropy` | 12.52 | 4,706 | 2,530.0 | 62,677.0 (`24.8×`) | 49,264.9 (`19.5×`) | **44,878.4 (`17.7×`)** |
| `django/django` | 13.14 | 3,277 | 3,232.3 | 40,371.4 (`12.5×`) | 39,948.1 (`12.4×`) | **31,206.9 (`9.7×`)** |
| `matplotlib/matplotlib` | 7.92 | 3,446 | 1,534.9 | 48,490.2 (`31.6×`) | 58,255.0 (`38.0×`) | **41,072.2 (`26.8×`)** |
| `mwaskom/seaborn` | 1.77 | 668 | 367.8 | 9,367.4 (`25.5×`) | 13,579.5 (`36.9×`) | **8,211.1 (`22.3×`)** |
| `pallets/flask` | 0.53 | 203 | 105.1 | 3,022.4 (`28.8×`) | 4,131.9 (`39.3×`) | **2,503.4 (`23.8×`)** |
| `psf/requests` | 0.77 | 86 | 198.2 | 939.2 (`4.7×`) | 1,734.2 (`8.8×`) | **1,063.7 (`5.4×`)** |
| `pydata/xarray` | 2.67 | 958 | 537.9 | 15,414.8 (`28.7×`) | 20,060.2 (`37.3×`) | **12,299.2 (`22.9×`)** |
| `pylint-dev/pylint` | 2.78 | 995 | 594.1 | 11,452.0 (`19.3×`) | 22,071.1 (`37.2×`) | **12,797.9 (`21.5×`)** |
| `pytest-dev/pytest` | 2.84 | 752 | 588.8 | 9,453.8 (`16.1×`) | 17,002.7 (`28.9×`) | **9,465.8 (`16.1×`)** |
| `scikit-learn/scikit-learn` | 7.92 | 2,872 | 1,334.2 | 41,367.9 (`31.0×`) | 69,825.9 (`52.3×`) | **37,066.8 (`27.8×`)** |
| `sphinx-doc/sphinx` | 3.76 | 1,657 | 982.5 | 22,880.6 (`23.3×`) | 50,581.2 (`51.5×`) | **21,395.9 (`21.8×`)** |
| `sympy/sympy` | 14.92 | 6,482 | 3,505.9 | 91,855.9 (`26.2×`) | 276,441.5 (`78.9×`, `89°C`) | **87,190.6 (`24.9×`)** |

#### Multi-SWE-bench (`10` Polyglot Repos, Clean `bs=16` Re-timed)
| Repository | Lang | Source MB | Full Chunks | CPU 5× Med (`ms`) | `CodeRank bs=16` (`ms` / Ratio) | `SweRank bs=16` (`ms` / Ratio) | `M2V 32M` (`ms`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BurntSushi/ripgrep` | Rust | 1.49 | 854 | 256.7 | **12,039.5 (`46.9×`)** | 12,453.5 (`48.5×`) | 3.5 |
| `cli/cli` | Go | 4.95 | 1,609 | 255.6 | **21,057.7 (`82.4×`)** | 15,639.9 (`61.2×`) | 7.0 |
| `darkreader/darkreader` | TS | 0.88 | 512 | 207.7 | **6,069.8 (`29.2×`)** | 6,845.6 (`33.0×`) | 2.3 |
| `grpc/grpc-go` | Go | 3.78 | 1,385 | 225.1 | **18,729.8 (`83.2×`)** | 16,937.0 (`75.2×`) | 7.3 |
| `rayon-rs/rayon` | Rust | 1.11 | 745 | 230.4 | **9,649.9 (`41.9×`)** | 10,500.6 (`45.6×`) | 2.6 |
| `serde-rs/serde` | Rust | 1.13 | 522 | 217.2 | **7,197.7 (`33.1×`)** | 7,792.4 (`35.9×`) | 2.0 |
| `sharkdp/bat` | Rust | 0.49 | 233 | 640.5 | **3,095.8 (`4.8×`)** | 3,289.1 (`5.1×`) | 0.9 |
| `sharkdp/fd` | Rust | 0.22 | 101 | 48.8 | **1,353.7 (`27.7×`)** | 1,479.0 (`30.3×`) | 0.4 |
| `tokio-rs/tokio` | Rust | 5.02 | 2,604 | 831.3 | **34,310.5 (`41.3×`)** | 37,387.0 (`45.0×`) | 12.7 |
| `vuejs/core` | TS | 3.90 | 1,306 | 720.2 | **16,385.4 (`22.8×`)** | 18,226.6 (`25.3×`) | 5.9 |

*(Note: `retime_cold_bs16.py` confirmed that `git` object reads account for only `5.9–78.3 ms` [`0.1%–0.6%` of total cold time] across all `22` repos; `99.4%–99.9%` is pure GPU encoding. Moreover, sustained `bs=16` sweeps on a laptop RTX 4060 trigger `89°C / 21.7W` thermal throttling, degrading throughput from `10.47 ms/ch` on `astropy` to `42.65 ms/ch` on `sympy`, whereas `Cleave` CPU builds stay flat at `1.29s` mean.)*

### 4.3 Scaling OLS Fits & GPU Serving Optimization Audit (`task-6123`, `task-6130`, `task-6509`)
- **Within-Parser CPU Byte Scaling:** Python `tree-sitter` (`12` repos): $T = -55.29 + 226.07 \cdot \text{MB}$ ($R^2 = 0.97128$, `~4.42 MB/s`, `~122.5 KLOC/s`); Multi-SWE Rust+TS `tree-sitter` (`8` repos): $T = 158.98 + 132.25 \cdot \text{MB}$ (`~7.56 MB/s`, `~255.8 KLOC/s`); Go fallback (`2` repos): $T = 125.84 + 26.24 \cdot \text{MB}$ (`~38.11 MB/s`, `~2,037.6 KLOC/s`); all `20` `tree-sitter` repos: $T = -4.83 + 218.73 \cdot \text{MB}$ ($R^2 = 0.95772$, `~4.57 MB/s`, `~127.2 KLOC/s`).
- **GPU Chunk-Scaling OLS Fits (`ms` vs. `N_chunks`, unthrottled `bs=16`):**
  - `SweRank` Lite (`12` repos): $T = -329.0 + 12.00 \cdot N_{\text{chunks}}$ (**$R^2 = 0.95499$**, `~83.4 chunks/s`).
  - `CodeRank` Python (`12` repos, unthrottled): $T = -13.8 + 13.70 \cdot N_{\text{chunks}}$ (**$R^2 = 0.99684$**, `~73.0 chunks/s`).
  - `CodeRank` Multi-SWE (`10` repos): $T = 0.4 + 13.16 \cdot N_{\text{chunks}}$ (**$R^2 = 0.99761$**, `~76.0 chunks/s`).
  - `SweRank` Multi-SWE (`10` repos): $T = 5.8 + 13.22 \cdot N_{\text{chunks}}$ (**$R^2 = 0.95129$**, `~75.6 chunks/s`).
- **GPU Batch Size & ONNX Runtime (`tokio-rs/tokio`, `2,604` chunks):** `SentenceTransformer` FP16 `bs=16` (`34,465.3 ms`, `75.6 ch/s`, `595.5 MB` VRAM) beats `bs=24` (`38,880.9 ms`, `67.0 ch/s`, `746.7 MB`), `bs=32` (`40,189.3 ms`, `64.8 ch/s`, `897.9 MB`), and `bs=48` (`40,770.2 ms`, `63.9 ch/s`, `1,200.3 MB`). Stock exported ONNX `CUDAExecutionProvider` FP32 `bs=16` runs at `67,618.0 ms` (`1.96×` slower due to FP32 vs FP16 Tensor Core execution); even assuming an idealized `1.2×–1.5×` FP16 ONNX/TensorRT kernel speedup over PyTorch FP16 (`~23–29 s` on `tokio`), the `18.45×–34.11×` cold-indexing gap over `Cleave` (`831.3 ms` on `tokio`) remains an order of magnitude because encoding $O(N_{\text{chunks}})$ Transformer windows dominates.

---

## 5. Empirical Discoveries & Algorithmic Novelty (`N = 857`)

### 5.1 The Two-Stage Graph Paradox (`N = 857`)

Adding structural graph centrality and 1-hop spreading activation inside Stage-1 file ranking (`no_graph` -> `full`) yields minimal aggregate file-ranking change (`+3/-1` Lite, `+1/-1` OOD, `+1/-4` Multi-SWE). Yet applying **Stage-2 1-hop graph expansion (`smart_context`)** to the ranked focus symbols produces a **monotonic, zero-loss rescue** across every split under **both** focus scorers (`Default` and unified `cleave smart --ablation bm25_ast`):

| Dataset (`n`) | `Default` Focus -> 1-Hop Slice (`+W/-L`, McNemar `p`) | `bm25_ast` Focus -> 1-Hop Slice (`+W/-L`, McNemar `p`) | Avg Delivered Tok (`bm25_ast`) | Saved % |
| :--- | :--- | :--- | ---: | ---: |
| **SWE-Lite (`300`)** | `54.7% -> 61.0%` (`+19/-0`, `p = 3.81e-06`) | `48.0% -> 55.7%` (`+23/-0`, `p = 2.38e-07`) | `1,040.4` | `97.61%` |
| **Verified OOD (`407`)** | `58.7% -> 63.9%` (`+21/-0`, `p = 9.54e-07`) | `54.1% -> 58.7%` (`+19/-0`, `p = 3.81e-06`) | `1,020.7` | `97.04%` |
| **Multi-SWE (`150`)** | `38.0% -> 46.0%` (`+12/-0`, `p = 4.88e-04`) | `34.0% -> 44.0%` (`+15/-0`, `p = 6.10e-05`) | `918.7` | `96.60%` |
| **POOLED (`857`)** | **`53.7% -> 59.7%` (`+52/-0`, `p = 4.44e-16`)** | **`48.4% -> 55.1%` (`+57/-0`, `p = 1.39e-17`)** | **`1,009.8`** | **`97.16%`** |

*(Note: `bm25_ast` Focus Recall [`48.0%` Lite, `54.1%` OOD, `34.0%` Multi-SWE] differs from Stage-1 File `Acc@1` [`53.3%`, `54.3%`, `43.3%`] because `smart_context` selects top **symbol-level** focus spans via `hybrid_search_with_config` rather than Stage-1 file-fused rank-1 files via `hybrid_locate_files_in_tree_with_config`. Moreover, a **matched-budget slicing control** [`cpu_cone_and_slice_control.py`] shows that spending the remaining token/file budget on next-ranked `+AST BM25F` files reaches `71.8%` [count-matched] / `75.5%` [char-matched] file recall vs. `55.1%` for 1-hop graph expansion. Accordingly, `smart_context` is strictly a **symbol-dependency context packager** rather than a file-recall mechanism.)*

### 5.2 Empirical Regime Boundary: `n_code_repo` & Confound Controls (`N = 857`)

Zero-oracle query-repository anchor density `n_code_repo` governs the lexical-vs-neural regime across all `N = 857` issues (`CodeRank Full-File` vs `+AST BM25F`):

| `n_code_repo` Bin | `n` | `+AST BM25F` (A@1 / MRR) | `CodeRank Full` (A@1 / MRR) | $\Delta$ A@1 / $\Delta$ MRR | `p_perm` (MRR) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`0`** | 28 | 35.7% / 0.501 | **64.3% / 0.727** | **+28.6 / +0.226** | **0.0039** |
| **`1`** | 45 | 48.9% / 0.624 | 60.0% / 0.682 | +11.1 / +0.059 | 0.3204 |
| **`2`** | 87 | 46.0% / 0.594 | **56.3% / 0.678** | **+10.3 / +0.085** | **0.0288** |
| **`3–5`** | 224 | 55.8% / 0.655 | 56.2% / 0.700 | +0.4 / +0.045 | 0.1065 |
| **`6–10`** | 277 | 57.8% / 0.686 | 58.8% / 0.713 | +1.1 / +0.028 | 0.2233 |
| **`11+`** | 196 | 45.4% / 0.583 | 48.5% / 0.608 | +3.1 / +0.025 | 0.4245 |

- **Language & Confound Controls (`closure_tasks_1_2.py`):** Regressing $\Delta \text{MRR} = \text{MRR}_{\text{CodeRank}} - \text{MRR}_{\text{+AST}}$ on $\log(1 + n_{\text{code\_repo}})$ with controls for $\log(1 + q\_len)$, $\log(1 + \text{repo\_tok})$, `is_multiswe`, and **repository fixed effects** confirms that `n_code_repo` is **not** a language or repo artifact:
  - **Python (`Lite + OOD`, `n = 707`):** `log1p(ncr)` $b = -0.0869$ ($t = -2.89$) with length/size controls; **$b = -0.0676$ ($\text{se}=0.0339, t = -1.99$) with Repo Fixed Effects**.
  - **Multi-SWE (`Go/Rust/TS`, `n = 150`):** `log1p(ncr)` $b = -0.1369$ ($t = -2.62$) with controls; **$b = -0.1463$ ($\text{se}=0.0721, t = -2.03$) with Repo Fixed Effects**.
  - **Pooled (`N = 857`, $G = 22$ repo clusters, `final_ols_and_sweep.py` & `wild_bootstrap_ols.py`):**
    - **Model A (Benchmark Control, no FE):** `log1p(ncr)` $b = -0.0973$ ($\text{HC3 } t = -3.78, p = 0.0002$; `Cluster(22)` $t = -5.23, p = 0.0000$; **22-repo wild cluster bootstrap $p = 0.0001$**); `log1p(q_len)` $b = +0.0849$ ($p = 0.0002$); `is_multiswe` $b = +0.0496$ ($p = 0.232$, n.s.).
    - **Model B (Within-Repo FE, no `is_multiswe`):** `log1p(ncr)` $b = -0.0813$ ($\text{HC3 } t = -2.52, p = 0.0118$; `Cluster(22)` $t = -2.91, p = 0.0084$; **22-repo wild cluster bootstrap $p = 0.0007$**).

### 5.3 Dual-Signal Gate vs. Matched Random Routing & Oracle Upper Bound (`N = 857` & `N = 450`)

Our **training-free two-threshold Dual-Signal Gate (`n_code_repo <= 2 OR margin12 <= 0.05`)** routes `34.1%` (`292/857`) of queries to GPU and is evaluated directly against **Always-CPU**, **exact matched-fraction Random Routing** (`k/n` analytical expectation + 10,000-seed Monte Carlo), **Oracle(`k/n`)** upper bound, and **Always-GPU**:

| Model & Split (`n`) | GPU % (`k/n`) | Always-CPU (A@1 / MRR) | Random(`k/n`) (A@1 / MRR) | **Dual-Signal** (A@1 / A@5 / MRR) | vs. Random (`p_perm` / `MC_10k`) | Oracle(`k/n`) (A@1 / MRR) | Always-GPU (A@1 / MRR) |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **CodeRank Lite (`300`)** | 33.7% (`101`) | 53.3% / 0.6306 | 53.4% / 0.6404 | **56.3% / 78.7% / 0.6583** | `0.0428` / `0.0281` (A@1) | 67.0% / 0.7582 | 53.7% / 0.6598 |
| **CodeRank OOD (`407`)** | 29.5% (`120`) | 54.3% / 0.6716 | 55.5% / 0.6832 | **59.7% / 88.0% / 0.7146** | **`0.0011` / `0.0003`** (MRR) | 74.0% / 0.8254 | 58.2% / 0.7110 |
| **CodeRank Multi (`150`)** | 47.3% (`71`) | 43.3% / 0.5479 | 48.1% / 0.5924 | **52.0% / 74.7% / 0.6109** | `0.0806` / `0.0566` (A@1) | 64.0% / 0.7323 | 53.3% / 0.6420 |
| **CodeRank POOLED (`857`)** | **34.1% (`292`)** | 52.0% / 0.6356 | 53.3% / 0.6511 | **57.2% / 82.4% / 0.6768** | **`0.0000` / `0.0001`** (both) | 69.8% / 0.7859 | 55.8% / 0.6810 |
| **SweRank Lite (`300`)** | 33.7% (`101`) | 53.3% / 0.6306 | 55.1% / 0.6578 | 56.0% / 79.3% / 0.6597 | `0.5629` / `0.2911` (A@1) | 67.7% / 0.7761 | 58.7% / 0.7113 |
| **SweRank Multi (`150`)** | 47.3% (`71`) | 43.3% / 0.5479 | 49.3% / 0.6023 | 50.7% / 75.3% / 0.6101 | `0.5360` / `0.3197` (A@1) | 63.3% / 0.7316 | 56.0% / 0.6628 |
| **SweRank POOLED (`450`)** | **38.2% (`172`)** | 50.0% / 0.6030 | 53.0% / 0.6382 | 54.2% / 78.0% / 0.6432 | `0.2817` / `0.1576` (A@1) | 66.2% / 0.7613 | 57.8% / 0.6951 |

*(Note: On the `CodeRank` Pooled `N = 857` micro-average, `Margin12` [`57.3% / 0.6769`] ties `Dual-Signal` [`57.2% / 0.6768`] solely due to **corpus-composition skew**: Python accounts for `82.5%` [`707/857`] of pooled issues, masking `Margin12`'s breakdown on polyglot Multi-SWE [`47.3% / 0.5807`, non-significant `p_perm = 0.1796` vs `Dual-Signal` `52.0% / 0.6109`, `p_perm = 0.0092`]. Across the three splits, **macro-averaging** puts `Dual-Signal` clearly ahead at **`56.0% Acc@1 / 0.6613 MRR`** vs. `Margin12` `55.2% / 0.6559` and `LORO-CV` `53.3% / 0.6445`, making `Dual-Signal` the only rule that statistically improves every split. With `SweRankEmbed-Small`, whose dense baseline is stronger [`57.8% / 0.6951` pooled], the uncalibrated CodeRank gate still beats Always-CPU [`p = 0.0001`] and edges Random [`54.2%` vs `53.0%`], leaving ~`12` points of headroom toward the `66.2%` Oracle bound.)*

### 5.4 Lazy Top-30 Dense Reranking & 2-Tier / 3-Tier Cascade (`N = 857` & `N = 450`)

- **Any-Gold Candidate Recall (`Plain +AST BM25F`, `cpu_cone_and_slice_control.py`):** `K=10` `87.2%` (`10.9%` chunks) -> `K=20` `91.8%` (`18.5%` chunks) -> **`K=30` `93.7%` (`24.2%` chunks; `91.7%` Lite, `97.3%` OOD, `88.0%` Multi-SWE)** vs. `17.7%` matched-chunk random. For `n_code_repo > 2` (`n = 697`), Top-30 captures **`94.1%`** recall at **`21.7%`** of chunks.
- **Lazy Top-30 GPU Reranking (`lazy_top30_gpu_eval.py`, `analyze_lazy_top30.py`):**

| Model & Split (`n`) | `% Chunks` | Full-Repo (`A@1 / A@5 / MRR`) | Lazy Top-30 (`A@1 / A@5 / MRR`) | Retention (`A@5` / `MRR`) |
| :--- | :---: | :---: | :---: | :---: |
| `SweRank` Lite (`300`) | `20.1%` | `58.7% / 87.7% / 0.7113` | **`59.3% / 86.3% / 0.7084`** | `98.5% / 99.6%` |
| `SweRank` Multi (`150`) | `37.4%` | `56.0% / 79.3% / 0.6628` | `54.7% / 77.3% / 0.6407` | `97.5% / 96.7%` |
| **`SweRank` Pooled (`450`)** | **`25.8%`** | `57.8% / 84.9% / 0.6951` | **`57.8% / 83.3% / 0.6858`** | **`98.2% / 98.7%`** |
| `SweRank` (`ncr > 2`, `339`) | **`22.1%`** | `59.9% / 86.1% / 0.7131` | **`59.9% / 84.7% / 0.7045`** | **`98.3% / 98.8%`** |
| `CodeRank` Lite (`300`) | `20.1%` | `53.7% / 82.0% / 0.6598` | **`54.0% / 84.7% / 0.6677`** | `103.3% / 101.2%` |
| `CodeRank` OOD (`407`) | `22.4%` | `58.2% / 87.5% / 0.7110` | **`59.5% / 89.7% / 0.7259`** | **`102.5% / 102.1%`** ($p=0.034$) |
| `CodeRank` Multi (`150`) | `37.3%` | `53.3% / 78.7% / 0.6420` | `52.0% / 78.0% / 0.6267` | `99.2% / 97.6%` |
| **`CodeRank` Pooled (`857`)** | **`24.2%`** | `55.8% / 84.0% / 0.6810` | **`56.2% / 85.9% / 0.6882`** | **`102.2% / 101.1%`** |
| `CodeRank` (`ncr > 2`, `697`) | **`21.7%`** | `55.1% / 84.6% / 0.6794` | **`55.8% / 86.7% / 0.6889`** | **`102.4% / 101.4%`** |

- **2-Tier & 3-Tier Cascade (`tau=2, delta=0.05`):**
  - **2-Tier Lazy (`CodeRank`, `N=857`):** **`57.3% / 83.0% / 0.6786`** at **`9.9%` chunks** (`6.9%` Lite, `7.6%` OOD `60.2% / 88.5% / 0.7174`, `22.2%` Multi-SWE; $p=0.0001$ vs. CPU).
  - **2-Tier Lazy (`SweRank`, `N=450`):** **`54.4% / 77.6% / 0.6419`** at **`12.0%` chunks** (`6.9%` Lite; $p=0.0002$ vs. CPU).
  - **3-Tier (`Tier 0`: 0%, `Tier 1`: Lazy30, `Tier 2`: 100%):** `CodeRank` `57.4% / 82.7% / 0.6791` (`22.0%` chunks); `SweRank` `54.4% / 78.0% / 0.6447` (`27.4%` chunks).
- **Cold First-Commit Wall Clock (CPU `build` + `locate` + `Lazy30` GPU + `query`):** `SweRank` Lite **`9,012.9 ms`** (`2.86×` vs. `25.8s` Full); `CodeRank` Lite **`8,636.6 ms`** (`3.45×` vs. `29.8s` Full); `CodeRank` Multi-SWE **`4,787.0 ms`** (`2.71×` vs. `13.0s` Full).

---

## 6. Persistent MCP Warm Profile, Case Studies & Limitations

- **Persistent Stdio MCP Warm Latency (`CachedWorkspace`, `task-4695.log`, cold build times in §4.2):** `vuejs/core` (`TS`): `search p50 = 25.9 ms`, `smart_context = 27.3 ms`, `locate = 34.1 ms`; `cli/cli` (`Go`): `52.7 / 54.7 / 66.3 ms`; `tokio-rs/tokio` (`Rust`): `58.9 / 60.8 / 73.3 ms`; `sympy/sympy` (`Py`): `364.7 / 384.7 / 448.1 ms`.
- **Qualitative Case Studies:**
  1. `sympy__sympy-19007` (Python): `bm25_src = None` (missed Top-10) -> `bm25_ast = #1` via AST symbol structure.
  2. `tokio-rs__tokio-5244` (Rust, `tokio-macros` regression): `bm25_src`, `bm25_internal`, `CodeRankEmbed`, and `RRF` all miss Top-10 (`rank = None`); `+AST BM25F` hits **`rank = 1`** (`22` AST hits across `tokio-macros/src/entry.rs` signatures/items).
  3. `django__django-15320` (Python): 1-hop `smart_context` rescue in `1,168` tokens vs `137,708` naive tokens.
  4. `vuejs__core-11201` (TypeScript): `n_code_repo = 0` prose bug routed by Dual-Signal to GPU `#1`.
- **Explicit Scope Limitations:** (1) Static AST/heuristic extraction misses dynamic Python/JS dispatch; (2) `Model2Vec` and `bm25_src` CPU baselines are fast (`<15 ms`), so `Cleave`'s cold-indexing speedup (`18.45×–34.11×` geomean) is specifically over contextual Transformer indexing and heavyweight graph-DB + LLM pipelines (`CodexGraph` `102.25k` tok/issue); (3) the Dual-Signal thresholds (`n_code_repo <= 2`, `margin12 <= 0.05`) were calibrated for `CodeRankEmbed`'s regime boundary rather than re-tuned for `SweRankEmbed-Small`.

---

## 7. Key References (Ready for `references.bib`)

1. Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, FnTIR.
2. Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR.
3. Jimenez et al. (2024), *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*, ICLR.
4. Zan et al. (2025), *Multi-SWE-bench: A Multilingual Benchmark for Issue Resolution*, arXiv.
5. Chen et al. (2025), *LocAgent: Graph-Guided LLM Agents for Code Localization*, ACL.
6. Liu et al. (2024), *CodexGraph: Bridging Large Language Models and Code Repositories via Code Graph Databases*, arXiv.
7. Ouyang et al. (2024), *RepoGraph: Enhancing AI Software Engineering with Repository-level Code Graph*, ICLR 2025.
8. Yang et al. (2024), *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, NeurIPS.
9. Wang et al. (2024), *OpenHands: An Open Platform for AI Software Developers*, ICLR 2025.
10. Suresh et al. (2025), *CoRNStack / CodeRankEmbed: High-Quality Contrastive Data for Code Retrieval & Reranking*, ICLR 2025.
11. Reddy et al. (2026), *SweRank: Scaling Code Retrieval & Reranking for Software Engineering (`SweRankEmbed-Small`)*, ICLR 2026.
12. Zhang et al. (2025), *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*, arXiv.
13. Günther et al. (2023), *Jina Embeddings 2 (`jina-embeddings-v2-base-code`)*, arXiv.
14. Formal et al. (2021), *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking (`splade-cocondenser-ensembledistil`)*, SIGIR.
15. Tulkens & van Dongen (2024), *Model2Vec: Fast Static Word/Subword Embeddings (`potion-retrieval-32M`, `potion-base-8M`)*, MinishLab.
16. Brunsfield et al., *Tree-sitter: An Incremental Parsing System for Programming Tools*.
17. McNemar (1947), *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*, Psychometrika; Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian J. Statistics.
18. Arabi et al. (2023) / Chen et al. (2023), *FrugalGPT / Hybrid Lexical-Dense Cascade Routing*, TMLR / SIGIR.
