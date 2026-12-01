# Cleave — SIGIR 2027 Context Handoff (`grok-bot`)

> **Purpose:** Complete context transfer of the entire manuscript restructuring, statistical verification, negative-result consolidation, and layout/literature polish for **Cleave** (target: **ACM SIGIR 2027 Full Paper**, 9-page content limit excluding references; abstract lock Jan 14, full paper Jan 21).

---

## 1. Current Paper Spine (Locked)

- **Title:** *\textsc{Cleave}: The Cost--Quality Frontier of Zero-GPU Repository Localization and How Little GPU Work Is Enough*
- **Core Method:** **Uniform Lazy Top-$K$ Reranking** — a two-stage cold-checkout retrieve-then-rerank cascade where **Cleave** (a 15.5K-LOC compiled Rust zero-GPU AST+BM25F localizer) produces the top-$K$ candidate files on CPU, and a dense code encoder (`CodeRankEmbed` or `SweRankEmbed-Small`) lazily encodes **only those top-$K$ files** on GPU rather than the whole repository.
- **Core Empirical Claims (Strictly Bounded):**
  1. **Cold-start cost & $Q^*$ break-even:** Full-file FP16 GPU indexing takes `29.8 s` mean on Python and `13.0 s` on Multi-SWE (up to `91.9 s` on `sympy`), vs. Cleave's `1.29 s` / `0.36 s` (`18.45x–34.11x` geometric-mean CPU-vs.-full speedup). Once indexed, warm dense queries (`15.7–22.2 ms`) beat warm CPU MCP queries (`25.9–448.1 ms`), giving a break-even horizon of **$Q^* = 204$** (`sympy`) to **$Q^* = 621$** (`tokio`) queries on an unchanged commit.
  2. **Uniform Lazy Top-$K$ non-inferiority:** Leading with pre-fixed $K=30$ and reporting $\delta^* = \max(0, -\text{CI}_{\text{lo}})$ across $K \in \{0, 3, 5, 10, 20, 30, \text{Full}\}$:
     - **CodeRankEmbed ($N=857$):** Non-inferior to full indexing at margin **$\delta = 0.02$ MRR** from $K=10$ upward (`6.0%` chunk-weighted / `10.9%` issue-weighted chunks; $\delta^* = 0.0135$ at $K=10$, `0.0012` at $K=20$, `0.0024` at pre-fixed $K=30$).
     - **SweRankEmbed-Small ($N=450$):** **Not** non-inferior at $\delta = 0.02$ for any $K$; passes at a looser **$\delta = 0.025$** from $K=20$ (`10.7%` ch-wt / `20.2%` iss-wt, $\delta^* = 0.0243$; pre-fixed $K=30$: `15.0%` / `25.8%`, $\delta^* = 0.0229$).
     - Corpus-wide `Lazy-K30` cuts cold wall-clock **`2.71x–3.45x`** over full indexing while remaining **`~7x` (Lite) and `~13x` (Multi-SWE) slower than CPU-only** (assuming a resident GPU encoder; per-checkout model load/warmup in ephemeral containers compresses lazy-vs.-full speedups).
  3. **Candidate-generator ablation (`bm25_ast` vs. `bm25_src`, Holm Family C, $m=6$):** AST-fielded candidates significantly lift `Lazy-K10` MRR (`+0.0295`, $H=0.0036$ on CodeRank; `+0.0307`, $H=0.0188$ on SweRank). Cross-$K$ budget control: AST at $K=10$ (`6.0%` ch-wt) beats plain BM25 at $K=20$ (`9.4%` ch-wt).
  4. **Regime analysis & two pre-specified negative controls:**
     - Controlling for query length, `log(1 + n_code_repo)` is negatively **associated** with the dense-over-lexical MRR gap ($b = -0.0973$, 22-repo wild cluster bootstrap $p \le 10^{-4}$; Model B repo FE $b = -0.0813$, $p = 0.0007$; holds separately on Python-only $n=707$ and polyglot-only $n=150$).
     - **Pre-specified router control (Family D, $m=24$):** Across four frozen routers (2-Tier Gate, Static, Sequential Adaptive, Combined) on held-out Verified OOD (`407`) and Multi-SWE (`150`), **no router provides evidence of benefit over uniform `Lazy-K` at matched chunks** ($p_{\text{holm}} = 1.00$; CIs span $\pm 0.03$–$0.04$, excluding gains above $\sim 0.03$ MRR).
     - **Dependency packaging control (`smart_context`):** Lifts slice-level file recall over focus-only (`48.4% -> 55.1%`), **but** spending the same file/char budget on next-ranked `+AST BM25F` files yields `71.8%` / `75.5%` (Top-5 gets `80.5%`). Therefore `smart_context` is strictly a compact symbol-dependency packager, not a file-recall mechanism.

---

## 2. Major Decisions Made During This Thread (Do NOT Undo)

1. **Retired "Selective Routing" from title & contributions:** Pre-specified held-out router evaluation returned `FAIL` ($p_{\text{holm}} = 1.00$ across all 24 comparisons). The 2-Tier Gate and budget routers stay strictly as a descriptive / negative-control section (§6).
2. **Retired the "Slicing Decoupling Principle" label:** `smart_context` lost the matched-budget file-recall control (`55.1%` vs. `71.8%` / `75.5%`), so it was demoted to a 2-sentence control subsection (§5.4) describing it purely as a dependency packager.
3. **Deferred End-to-End Agent Experiment to Paper #2:** Phase 1 diagnostic of earlier agent logs uncovered a critical logging artifact where timed-out runs logged `0` tokens (creating a spurious `-14.9%` token claim; on the 19 paired completed issues, uncached input was `-0.6%`, total input `-7.6%` with CI spanning zero, and 100% concordance on resolve rate). All Phase 1–2 diagnostic scripts and locked pre-registration docs are parked cleanly in `docs/e2e/` for Paper #2. **Do NOT include partial agent results in the SIGIR 2027 offline paper.**
4. **Replaced "no measurable MRR loss" with formal Non-Inferiority ($\delta = 0.02$ / $0.025$ + $\delta^*$):** Including zero in a 95% CI is not non-inferiority. We now declare post-hoc margin $\delta = 0.02$ (anchored to the $0.03$ candidate-generator effect and $0.05$ Lite encoder gap), lead with pre-fixed $K=30$, and report $\delta^*$ directly in Table 3's rightmost column.
5. **Fixed factual & consistency bugs caught during audit:**
   - **Trigram channel (`§3` & Table 1):** Earlier draft mistakenly copied `full` (`39.3% / 73.3% / 0.5295`) into Table 1's `no_trigram` Multi-SWE cell and claimed trigrams "help polyglot". Verified from `docs/logs/multiswe_results.jsonl`: `no_trigram` is **`40.0% / 72.0% / 0.5326`** and `bm25_ast` (no trigram) is **`43.3% / 73.3% / 0.5479`**. Both Table 1 and §3 are now fixed.
   - **LocAgent 274 subset (`§4`):** Now leads with primary `bm25_ast` (`53.28% / 77.37%`), notes `no_trigram` (`54.74% / 78.10%`), and reports zero-LLM `SweRankEmbed-Small` (`58.03% / 88.32%`).
   - **Consistent Multi-SWE significance & SPLADE labeling (`§4`):** Multi-SWE `CodeRank` vs. `+AST` Acc@1 (`+10.0` pts, `16/31` discordant, raw $p=0.0400$, Family B $p_{\text{holm}}=0.168$, non-significant after Holm) uses the exact same reporting convention as pooled Acc@1 (`p=0.0600`). SPLADE's `p=0.0113` (Acc@5) and `p=0.0241` (MRR) are explicitly labeled as **raw** paired p-values, and SPLADE is noted as **text-trained (non-code)**.
   - **Table 1 de-hyphenated:** Removed single-split `SPLADE`/`Qwen3-0.6B` rows (all exact numbers kept in §4 prose) and removed the 4 duplicated Lazy rows (kept exclusively in Table 3); computed exact `Oracle Acc@5` and `Oracle (max(+AST, SR))` from `docs/logs/`; replaced `---` with `in-mem`, `n/a†`, and `0.0000 (ref.)`.
   - **Removed speculative TensorRT clause (§4)** and fixed Conclusion chunk-weighted range (`5.7%–11.0%` -> **`6.0%–11.0%`** so it covers only the passing operating points).
   - **Fixed `CoIR` venue** in `references.bib` (`ACL 2025`), `SWERank` (`ICLR 2026`), `CodexGraph` (`NAACL 2025`), `LocAgent` (`ACL 2025`), `CORE-Bench` (`EMNLP 2026`), and expanded §7 Related Work into a 4-theme SIGIR literature review (42 verified citations including `BugLocator`, `BLUiR`, `AutoCodeRover`, `Agentless`, `GraphCodeBERT`, `UniXcoder`, `Wang et al. SIGIR '11`, `Lin et al. 2021`, `GAR CIKM '22`, `Cronen-Townsend et al. SIGIR '02`, `Carmel & Yom-Tov 2010`, `Shtok et al. TOIS '12`, `Arabzadeh et al. CIKM '21`, `Scells et al. SIGIR '22`).
6. **Layout & Float Structure (`paper/main.tex`):**
   - Removed `\author{Anonymous Authors}` / `\affiliation{...}` (using `\documentclass[sigconf,anonymous,review]{acmart}`).
   - Introduction (§1) is **pure paragraphs** (no enumerate/subparagraphs).
   - §5 uses numbered `\subsection` headings (`5.1`–`5.4`).
   - **9 floats arranged 1-per-page top rhythm (zero stacked `table*` collisions):**
     - Page 3: `Table 1` (`table*[t]`, `tab:main_retrieval`)
     - Page 4: `Figure 1` (`figure*[t]`, `fig:frontier`) + `Table 2` (`table[b]`, `tab:size_bins`)
     - Page 5: `Table 3` (`table*[t]`, `tab:lazy_frontier` with integrated `$\delta^*$` column)
     - Page 6: `Figure 2` (`figure*[t]`, `fig:wallclock`) + `Table 4` (`table[b]`, `tab:lazy_timings`)
     - Page 7: `Table 5` (`table*[t]`, `tab:cand_ablation`) + `Table 6` (`table[b]`, single-column `tab:ols`)
     - Page 8: `Table 7` (`table*[t]`, `tab:routers`)
     - Body ends ~Page 8.5–8.9 (strictly under SIGIR's 9-page content limit); `\clearpage` starts References cleanly on the next page (excluded from SIGIR's 9-page limit).

---

## 3. Hard Guardrails & Forbidden Patterns

Never introduce any of the following into `paper/main.tex` or `references.bib`:
- **Never claim:** "Selective Routing" as headline method, "Slicing Decoupling Principle", "no measurable MRR loss" (use formal non-inferiority $\delta = 0.02 / 0.025$), "pre-registered" (use "pre-specified"), "governs the gap" (use "is associated with"), "character-trigram helps polyglot", "TensorRT 1.2x–1.5x speedup", or unverified E2E agent token savings.
- **Never use `K^*` for break-even query volume:** Break-even query volume is **`Q^*`** (avoiding collision with lazy candidate budget `K`).
- **Never commit or leak identity in manuscript/artifact files:** Zero personal usernames, `/home/<user>/...` paths, internal orchestration tool names, or old project codenames (`tm-flow`, `taskmaster`). Repo-local git author/committer is `Anonymous <anonymous@example.com>`.
- **CRITICAL REPO ANONYMITY WARNING:** Earlier commits in this git repo's history predate anonymization and contain author metadata/old log filenames. **NEVER publish this git repository directly to SIGIR reviewers.** Always distribute either:
  - the Overleaf manuscript zip (built from `paper/`), or
  - a fresh stripped artifact zip built without `.git/` and without `grok-bot/`.

---

## 4. Current Status & Immediate Next Steps

- **Latest commit on `master`:** `4176742` (16 commits ahead of `origin/master`; **do NOT push** unless the user explicitly asks).
- **Refreshed Overleaf package:** `/tmp/cleave_sigir2027_overleaf.zip` (`69 KB`: `main.tex`, `references.bib`, `figures/fig1_cold_frontier.pdf`, `figures/fig2_cold_wallclock.pdf`).
- **Next checks after Overleaf compile:**
  1. Confirm body + Conclusion + Disclosure land cleanly on **Page 9** (strictly $\le 9$ content pages) and References start on **Page 10** (or if targeting 8 body pages + Page 9 References, trim ~0.4 page cleanly).
  2. Check if Overleaf's `acmart` warns about missing `\author{}` (if so, add a minimal empty `\author{}` or restore `acmart`'s anonymous stub).
  3. Visually verify zero column-gutter overflows and zero stacked tables on all pages.
  4. Run `pdfinfo` on the final Overleaf PDF to verify zero author/creator personal metadata before submitting.
