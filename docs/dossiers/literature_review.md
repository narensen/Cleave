# Literature Review: Repository-Level Context Management & Graph-Guided Code Retrieval (2023–2026)

> [!NOTE]
> Synthesizes major repository-level code context and localization paradigms (2023–2026), positioning `tm-flow` against published SOTA and **1,350 local neural GPU baseline runs** (`nomic-ai/CodeRankEmbed` 137M, `Qwen/Qwen3-Embedding-0.6B`, and `jinaai/jina-embeddings-v2-base-code` + `BM25 RRF`) across **857 real issues** (`300` SWE-bench Lite, `407` unseen SWE-bench Verified OOD, `150` Multi-SWE-bench TS/Rust/Go).

---

## 1. Taxonomy of Repository-Level Context Systems

```mermaid
flowchart TD
    Root["Repository-Level Context Systems"] --> P1["1. Iterative & Dual-Context RAG"]
    Root --> P2["2. Structure-Aware AST Chunking"]
    Root --> P3["3. Code Graph Databases & Graph Agents"]
    Root --> P4["4. Graph-Injected Open LLMs"]
    Root --> P5["5. Repo Maps & Localization Workflows"]

    P1 --> RC["RepoCoder (EMNLP 2023)"]
    P1 --> RF["RepoFuse (2024)"]
    P1 --> CC["CoCoMIC (2024)"]

    P2 --> CAST["cAST / ASTChunk (EMNLP 2025)"]

    P3 --> GC["GraphCoder (ASE 2024)"]
    P3 --> RH["RepoHyper (ICSE-FORGE 2024/25)"]
    P3 --> CG["CodexGraph (NAACL 2025)"]
    P3 --> RG["RepoGraph (ICLR 2025)"]
    P3 --> LA["LocAgent (ACL 2025)"]
    P3 --> TMF["tm-flow (This Work)"]

    P4 --> CGM["CodeFuse-CGM (NeurIPS)"]

    P5 --> AIDER["Aider PageRank RepoMap"]
    P5 --> ACR["AutoCodeRover"]
    P5 --> AGL["Agentless"]
    P5 --> SWEA["SWE-agent"]
```

---

## 2. Detailed Survey by Paradigm

### Paradigm 1: Iterative & Dual-Context RAG
* **RepoCoder** *(Zhang et al., EMNLP 2023)* — Iterative retrieval-generation refinement on RepoEval (**~55%–57% EM / ~74%–75% ES**). Multi-turn LLM generation; blind to explicit call/inheritance graphs.
* **CrossCodeEval** *(Ding et al., NeurIPS 2023)* — Multilingual cross-file completion (**Python, Java, TypeScript, C#**).
* **CoCoMIC** *(Ding et al., 2024)* & **RepoFuse** *(Liang et al., 2024)* — Dual-context (in-file + cross-file / analogy + rationale) with RTG compression on CrossCodeEval.

### Paradigm 2: Structure-Aware AST Chunking, Dense & Static Code Retrieval (2024–2026)
* **cAST / ASTChunk** *(Zhang et al., EMNLP 2025)* — Recursive `tree-sitter` AST splitting + sibling merging (**+4.3 Recall@5** RepoEval; **+2.67 Pass@1** SWE-bench). Optimizes intra-file chunking for embeddings without cross-file `calls/imports/inherits/tests` edges.
* **Open-Weight Neural Code Embeddings (`CodeRankEmbed` 137M, `Qwen3-Embedding-0.6B`, & deprecated `jina-embeddings-v2-base-code` 161M + `BM25 RRF`):** Measured directly on RTX 4060 FP16 (`modern_dense_eval.py` / `dense_eval.py`):
  - **`nomic-ai/CodeRankEmbed` (137M, CoRNStack, 567.9 MB VRAM):** On `n=300` SWE-bench Lite (`8,515.6 ms` avg cold GPU index), reaches `40.3% / 64.0% / 0.505` standalone and `47.0% / 73.7% / 0.592` with `BM25 RRF` (`n=274` LocAgent subset: `39.42% / 64.23%` standalone, `46.72% / 74.45%` RRF). On `n=150` Multi-SWE-bench (`4,705.3 ms` cold GPU index), reaches `46.7% / 74.7% / 0.588` standalone and `56.0% / 76.0% / 0.656` with `BM25 RRF`.
  - **`Qwen/Qwen3-Embedding-0.6B` (0.6B, 1,255.3 MB VRAM):** On `n=300` SWE-bench Lite (`25,724.9 ms` avg cold GPU index), reaches `38.3% / 65.3% / 0.500` standalone and `47.7% / 76.3% / 0.598` with `BM25 RRF` (`n=274` LocAgent subset: `38.32% / 65.33%` standalone, `46.72% / 76.64%` RRF). On `n=150` Multi-SWE-bench (`19,752.2 ms` cold GPU index), reaches `40.0% / 71.3% / 0.538` standalone and `48.0% / 74.0% / 0.596` with `BM25 RRF` *(outperformed by CPU `tm-flow` at 0 VRAM on SWE-bench Lite and Multi-SWE standalone, and statistically tied vs RRF)*.
  - **`jinaai/jina-embeddings-v2-base-code` (161M, deprecated Feb 2024, 3.8 GB VRAM):** Legacy baseline on SWE-L (`39.0% / 66.7%` standalone; `48.0% / 79.3%` RRF, `24.7s` cold) and Multi-SWE (`46.7% / 75.3%`; `56.7% / 77.3%` RRF, `23.8s` cold). All three neural dense baselines prove decisive primarily on identifier-sparse TypeScript UI issues (`vuejs/core`).
* **SweRank** *(ICLR 2026, Salesforce AI Research)* — Two-stage issue-localization retrieve-and-rerank pipeline (`SweRankEmbed-Small` initialized from `CodeRankEmbed` 137M, `SweRankEmbed-Large` 7B, and instruction-tuned listwise `SweRankLLM`) trained on the curated **SweLoc** GitHub issue-to-modification dataset, outperforming general code retrievers without heavy multi-step agent loops.
* **CORE-Bench** *(EMNLP, ACL Anthology)* — Three-level agentic code retrieval benchmark (L1 Code Understanding, L2 Issue-to-Edit Localization, L3 Broader Context Retrieval). Demonstrates that off-the-shelf dense retrievers (`CodeRankEmbed`, `Qwen3-Embedding`) drop sharply from snippet search to requirement-driven repository localization, while in-domain PR supervised fine-tuning (SFT) on Qwen3 embeddings improves navigation.
* **`semble`** *(MinishLab, 2025–2026)* — CPU-only static distilled embeddings (`Model2Vec`) fused with BM25 for local code search via MCP/CLI. Achieves **~240–500 ms** CPU indexing, **~0.69 ms** warm query latency, and **~0.85 NDCG@10** matching `CodeRankEmbed` (137M) on semantic search without GPU inference, validating fast CPU lexical-dense hybrids.

### Paradigm 3: Code Graph Databases & Graph Agents (2024–2026)
* **GraphCoder** *(Liu et al., ASE 2024)* — Code Context Graph (CCG) + coarse-to-fine retrieval (**+5.93%–6.06% EM** over RepoCoder on Python/Java).
* **RepoHyper** *(Phan et al., ICSE-FORGE 2024/2025)* — Repo-level Semantic Graph (RSG) with *Search-Expand-Refine* on RepoBench.
* **CodexGraph** *(Liu et al., NAACL/ACL 2025, arXiv:2408.03910)* — External **Neo4j** + **2nd Cypher translator LLM**. **27.90% EM** CrossCodeEval (`8.30%` w/o translator); **22.96%** SWE-bench Lite; **102.25k** avg tokens on SWE-bench Lite.
* **RepoGraph** *(Ouyang et al., ICLR 2025)* — Python AST line/entity graph module (**29.67%** SWE-bench Lite with Agentless, `+32.8%` relative).
* **LocAgent** *(Chen et al., ACL 2025)* — Directed heterogeneous AST graph searched by multi-turn LLM agents on `czlll/SWE-bench_Lite` (`n=274` existing-function subset): **75.91% Acc@1 / 92.70% Acc@5** (`Qwen2.5-32B`), **77.74% / 94.16%** (`Claude-3.5`).
* **RepoMem** *(ICLR 2026, Improving Code Localization with Repository Memory)* — Augments graph frameworks like `LocAgent` with non-parametric episodic/semantic repository memory extracted from historical commits, issues, and actively evolving file summaries.
* **ARISE** *(May 2026, Agentic Repository-level Issue Solving Engine)* — Extends repository graphs to statement-level nodes with intra-procedural definition-use edges, exposing a first-class **data-flow slicing API** primitive to trace variable definitions and consumptions in one tool call.
* **LARGER** *(May 2026, Lexically Anchored Repository Graph Exploration and Retrieval)* — Anchors fast lexical (`grep`) matches directly into a repository graph and performs confidence-filtered local expansions inside the agent loop without external graph databases. *(Closely aligned with `tm-flow`'s finding that lexical/AST ranking feeds 1-hop structural expansion.)*
* **Small Coding Agents & Graph Hop Depth** *(Bellam)* — Empirical study on SWE-bench Verified evaluating open-weight models (`Qwen`/`Gemma`) with structured code-graph and embedding tools stratified by hop distance, showing how small models struggle to chain multi-hop graph navigation.

### Paradigm 4: Graph-Injected LLMs & Benchmarks (2025–2026)
* **CodeFuse-CGM** *(Tao et al., NeurIPS)* — Graph adapters injected into Qwen2.5-72B attention (**43.00%** SWE-bench Lite; model-coupled).
* **Agentic Workflows:** **Aider RepoMap** (~26.3%), **AutoCodeRover** (~19–22.3%), **Agentless** (32.0%, $0.70/issue), **SWE-agent** / **OpenHands** (LocAgent Table 4 GPT-4o `n=274`: `57.30% / 68.98%` and `60.95% / 73.72%`).
* **2026 Localization & Multilingual Benchmarks:** **SWE-Explore** (**848 issues**, **10 languages**, **203 repositories**, line-budgeted exploration/ranking evaluation highlighting line-level context coverage beyond file matching) and **SWE-bench++** (**7,000+ instances** across **9 languages**, public 500-task subset, mitigating Python bias and contamination).

---

## 3. Master Comparative Matrix

| System | Store / Index | Query Interface | Languages | Key Benchmark Figures | Cost / Resource Profile |
| --- | --- | --- | --- | --- | --- |
| **CodexGraph** | External **Neo4j** | 2nd LLM -> Cypher | Python-centric | **27.90%** CCE EM; **22.96%** SWE-L | **102.25k tok/issue**; Cypher errors (`8.3%` w/o translator) |
| **RepoGraph** | Python AST graph | Plug-in Python API | Python | **29.67%** SWE-L (+Agentless) | Moderate; Python-only |
| **LocAgent** | AST graph | Multi-turn LLM + API | Python | **75.91–77.74% Acc@1 / 92.7–94.2% Acc@5** (`n=274`) | ~86% cost cut vs baseline agent; requires LLM hops |
| **`CodeRankEmbed + BM25 RRF`** *(137M, GPU)* | GPU embeddings + BM25 | Vector + sparse RRF | Polyglot | **47.0% / 73.7%** SWE-L; **56.0% / 76.0%** Multi-SWE (`40.3%/64.0%` & `46.7%/74.7%` dense-only) | **4.71–8.52s** GPU cold index; **567.9 MB VRAM** |
| **`Qwen3-Emb-0.6B + BM25 RRF`** *(0.6B, GPU)* | GPU embeddings + BM25 | Vector + sparse RRF | Polyglot | **47.7% / 76.3%** SWE-L; **48.0% / 74.0%** Multi-SWE (`38.3%/65.3%` & `40.0%/71.3%` dense-only) | **19.75–25.72s** GPU cold index; **1,255.3 MB VRAM** |
| **`jina-code + BM25 RRF`** *(deprecated 2024)* | GPU embeddings + BM25 | Vector + sparse RRF | Polyglot | **48.0% / 79.3%** SWE-L; **56.7% / 77.3%** Multi-SWE | **23.8–24.7s** GPU index; **3.8 GB VRAM** |
| **`tm-flow` (Ours)** | Zero-daemon JSONL shards + SQLite `v2` | Typed MCP / CLI (`locate`, `smart_context`, `impact`, `taint`) | **Python, TS/JS, Rust, Go + 25 exts** | **54.0% / 77.7% / 84.3%** (`n=300` SWE-L, `0` LLM); **57.2% / 85.0% / 91.6%** (`n=407` OOD); **43.3% / 73.3% / 78.7%** (`n=150` Multi-SWE `+AST BM25F`) | **0.51–3.38s** CPU cold index (**0 VRAM**); **1.1K tok/issue** (**61.0%–63.9%** in-slice file recall via 1-hop graph); **0%** query errors |

---

## 4. Exact-Denominator SWE-bench Lite SOTA Comparison (`n=274` & `n=300`)

Evaluated identically against all **274 / 274** instance IDs from `czlll/SWE-bench_Lite` (plus full `300/300` SWE-bench Lite and `407/407` unseen SWE-bench Verified OOD):

| Method | Subset (`n`) | LLM Queries | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **BM25 (src-only)** *(ours)* | **274** | 0 | 45.62% | 61.68% | 67.88% | 78.47% | 0.554 |
| **Dense (`CodeRankEmbed` 137M)** *(ours, GPU)* | **274** | 0 | 39.42% | 56.93% | 64.23% | 72.99% | 0.500 |
| **BM25 + `CodeRankEmbed` RRF** *(ours, GPU)* | **274** | 0 | 46.72% | 68.98% | 74.45% | 84.67% | 0.593 |
| **Dense (`Qwen3-Emb-0.6B`)** *(ours, GPU)* | **274** | 0 | 38.32% | 56.20% | 65.33% | 74.09% | 0.498 |
| **BM25 + `Qwen3-Emb-0.6B` RRF** *(ours, GPU)* | **274** | 0 | 46.72% | 70.07% | 76.64% | 84.31% | 0.595 |
| **Dense (`jina-code`, deprecated)** *(ours, GPU)* | **300** | 0 | 39.00% | 61.30% | 66.70% | 78.30% | 0.516 |
| **BM25 + `jina-code` RRF** *(ours, GPU)* | **300** | 0 | 48.00% | 71.30% | 79.30% | 86.00% | 0.613 |
| **`tm-flow (+ AST BM25F)`** *(ours, CPU)* | **274** | **0** | 53.28% | **70.44%** | 77.37% | **85.40%** | 0.630 |
| **`tm-flow Full`** *(ours, CPU)* | **274** | **0** | **54.38%** | **70.07%** | **78.10%** | **85.04%** | **0.639** |
| **`tm-flow Full`** *(unfiltered Lite)* | 300 | 0 | 54.00% | 70.00% | 77.70% | 84.30% | 0.636 |
| **`tm-flow Full`** *(unseen Verified OOD)* | 407 | 0 | **57.20%** | **75.90%** | **85.00%** | **91.60%** | **0.689** |
| **SWE-agent** *(GPT-4o, LocAgent Table 4)* | **274** | Multi-turn LLM | 57.30% | 64.96% | 68.98% | — | — |
| **OpenHands** *(GPT-4o, LocAgent Table 4)* | **274** | Multi-turn LLM | 60.95% | 71.90% | 73.72% | — | — |
| **LocAgent** *(Qwen2.5-32B ft)* | **274** | Multi-turn LLM | 75.91% | 90.51% | 92.70% | — | — |
| **LocAgent** *(Claude-3.5)* | **274** | Multi-turn LLM | **77.74%** | **91.97%** | **94.16%** | — | — |
