# Pre-Registration: Controlled End-to-End Agent Evaluation of Lazy Top-$K$ Dense Reranking on Cold Checkouts

- **Status:** FROZEN before Phase 3 pilot and Phase 4 main execution (zero API spend on evaluation issues).
- **Generator script:** `docs/scripts/phase2_prereg_power_sample.py` (relative paths only; deterministic seed `42`).
- **Frozen issue list:** `docs/e2e/sampled_issues.json` (`9` pilot + `45` main = `54` strictly disjoint SWE-bench Verified OOD issues; zero overlap with SWE-bench Lite and zero overlap with Phase 1).
- **Phase 1 diagnostic basis:** `docs/e2e/phase1_findings.md`.

## 1. Pre-Registered Directional Hypothesis

Replacing standard agentic exploration (`A0`: grep/read only) with **(a)** lexical+AST candidates reranked by a lazily-indexed dense encoder (`A2`: `Lazy-K20` top-5 ranked files pre-injected after a byte-identical shared prefix marker), and optionally **(b)** a compact, cache-aligned symbol-dependency slice (`A3`: `A2` + slim dependency context), reduces **uncached input tokens** and **cold-to-patch wall-clock latency** without a meaningful drop in resolve rate, and the cold-indexing latency savings of lazy indexing (`A2`) over full-repository dense indexing (`A4`) persist end to end on cold checkouts.

## 2. Experimental Arms & Strict Prefix-Identity Protocol

### Shared Invariants Across All Arms
- **Coding-agent CLI & model:** Single fixed CLI binary and pinned model ID (`grok-4.7`) with fixed `--reasoning-effort medium`, `--no-memory`, `--no-plan`, `--no-subagents`, `--disable-web-search`, `--permission-mode bypassPermissions`, **`--max-turns 40`** (raised from `25` because Phase 1 baseline runs reached `23`–`25` turns; the fraction of runs hitting the 40-turn cap and the `600 s` safety cap is reported per arm), and `600 s` wall-clock safety cap (eliminating Phase 1's `300 s` truncation and token-zeroing bugs).
- **Temperature / seed policy:** The coding-agent CLI exposes no explicit `--temperature` or `--seed` parameter; therefore, every `(issue, arm)` cell runs **`S = 3` independent fresh sessions** (`-s <uuid>`) to quantify and average over LLM nondeterminism.
- **Tool set:** Identical built-in file read/search/edit/shell tools across ALL arms (`A0`–`A4`). **Zero MCP servers are attached to any arm**, eliminating Phase 1's schema-size confounding (`0 B` vs. `442 B` vs. `3,431 B`) and MCP argument errors (`15` errors in Phase 1).
- **Byte-identical prefix & delimiter:** Every arm receives the exact same `--system-prompt-file` and the exact same user prompt up to and including the fixed delimiter line `--- RETRIEVAL CONTEXT ---`. Only the block *strictly after* `--- RETRIEVAL CONTEXT ---` varies by arm. The runner logs `sha256(system_prompt)` and `sha256(user_prompt_prefix_through_marker)` on every single run and aborts immediately if any cross-arm hash differs.
- **Cross-arm order counterbalancing (KV-cache fairness):** Arms for each `(issue_idx, seed_idx)` execute in a **deterministic balanced cyclic Latin-square order** (`shift = (issue_idx + seed_idx) % 5`), so every arm `A0`–`A4` appears in positions `1` through `5` equally often (`20.0%` each across `45 x 3 = 135` trials), and Turn-1 `cachedReadTokens` is logged separately from Turn-2+ `cachedReadTokens`.
- **Dense encoder (frozen):** `nomic-ai/CodeRankEmbed` (`137M` parameters, `PyTorch FP16 bs=16`, `1,600`-char chunks). Chosen over SWE-finetuned encoders to prevent any repository-specific fine-tuning leakage on SWE-bench Verified OOD and to match the offline 857-issue evaluation.
- **Frozen retrieval parameters:** Stage-1 lexical+AST weights frozen from the offline paper `(0.58, 0.42, 3.5, 25)` (`bm25_ast`); lazy reranking pool frozen at **`K = 20`**; pre-injected shortlist length frozen at **top-5 ranked file paths** (offline Verified OOD `Lazy-K20` Acc@5 = `90.7%`; `Lazy-K30` = `89.7%`; ~100 tokens). Secondary arm `K = 10` is **omitted** from live agent runs to preserve statistical power (`N = 45, S = 3`) across the five core arms (`A0`–`A4`).

### Frozen Verbatim Prompt Templates (Locked Before Phase 3)
```text
[SYSTEM PROMPT FILE — identical SHA-256 across A0..A4]
You are a software engineering agent fixing a bug in a local git repository.
Make the minimal source-code edit required to resolve the issue.
Do not modify existing test files unless explicitly requested by the issue.
Verify your fix concisely if feasible and stop as soon as the edit is complete.

[USER PROMPT PREFIX — identical SHA-256 across A0..A4]
Fix the following issue in this repository:

<raw issue problem_statement>

--- RETRIEVAL CONTEXT ---

[POST-MARKER BLOCK — varies ONLY by arm; arm-blind headers]
A0: (None provided. Use standard search and file-read tools to locate relevant files.)
A1: Candidate files ranked by relevance (top 5):\n1. <path_1>\n...\n5. <path_5>
A2: Candidate files ranked by relevance (top 5):\n1. <path_1>\n...\n5. <path_5>
A3: Candidate files ranked by relevance (top 5):\n1. <path_1>\n...\n5. <path_5>\n\nCompact dependency context (<=4,000 chars):\n<cleave smart output>
A4: Candidate files ranked by relevance (top 5):\n1. <path_1>\n...\n5. <path_5>
```

### Arm Definitions

| Arm | Pre-Marker Prefix | Post-Marker Block (`--- RETRIEVAL CONTEXT ---`) | Cold Indexing Included in Wall-Clock |
| --- | --- | --- | --- |
| **A0** | Byte-identical | `(None provided...)` | `0.0 s` |
| **A1** | Byte-identical | Top-5 ranked file paths from CPU AST+BM25F (`cleave locate --ablation bm25_ast --limit 20`) | `cleave build` + `locate` |
| **A2** | Byte-identical | Top-5 ranked file paths from `Lazy-K20` (`CodeRankEmbed` encoding only A1's top-20 candidate files) | `cleave build` + `locate` + `GPU encode(K=20)` + `query` |
| **A3** | Byte-identical | Identical A2 top-5 file paths **plus** compact symbol-dependency slice (`cleave smart <dir> <query> --budget 4000 --depth 1 --ablation bm25_ast`; capped `<= 4,000` chars / `~1,000` tokens; zero verbose JSON schema) | `cleave build` + `locate` + `GPU encode(K=20)` + `query` + `smart` |
| **A4** | Byte-identical | Top-5 ranked file paths from **Full-Index** `CodeRankEmbed` (encoding 100% of production repo chunks) | `GPU encode(100% chunks)` + `query` |

### Explicit A4 Context-Divergence Audit & Execution Rule
On SWE-bench Verified OOD (`N = 407`), Full-Index (`A4`) and `Lazy-K20` (`A2`) produce a different rank for the gold file alone on **`76/407` (`18.7%`)** of issues (gold absent from the `K=20` pool on `18/407` = `4.4%`; across the `45` sampled main issues, gold rank differs on `10/45` = `22.2%`, and full top-5 list order diverges even more frequently). **Because A4's delivered context differs from A2's context, A4 is NOT treated as cost-only by assumption:**
- For every issue where `sha256(full_prompt_A4) != sha256(full_prompt_A2)`, **A4 is executed live across all `S = 3` seeds** just like `A0`–`A3`.
- Only on issues where `sha256(full_prompt_A4) == sha256(full_prompt_A2)` (bit-for-bit identical prompt and tools) may A4 reuse A2's agent rollouts while attributing A4's measured cold full-index latency. Cost and runtime budgets below conservatively assume **100% live execution of A4**.

## 3. Endpoints, Separated Latency Measurement, and Token Accounting

### Confirmatory Primary Endpoints (Holm-Controlled, `m = 10`)
1. **Uncached Input Tokens:** `inputTokens - cachedReadTokens` from persisted session usage (`usage <session_id>`, where provider `totalTokens == inputTokens + outputTokens` verifies `cachedReadTokens` is nested inside `inputTokens`).
2. **Cold-to-Patch Wall-Clock Latency (seconds, separated measurement):** Measured in two uncontaminated passes and summed:
   - **Isolated serial retrieval pass (`T_cold_retrieval`):** Run serially on an idle GPU ($T_0 \le 72^\circ\text{C}$) with zero concurrent agent processes, timing `cleave build`, `locate`, GPU chunk encoding (`K=20` or `100%`), query scoring, and `cleave smart` (A3) cleanly per `(issue, arm)`.
   - **Agent execution pass (`T_agent_wall`):** Timed separately during the agent rollout until final edit/exit.
   - **Reported quantities:** Report `T_cold_retrieval`, `T_agent_wall`, and their sum `T_total = T_cold_retrieval + T_agent_wall` separately for every arm.

### Descriptive Primary & Secondary Endpoints
3. **Resolve Rate (Descriptive — see Section 5 Power Analysis):** Verified via official SWE-bench Docker containers (`swebench/sweb.eval.x86_64.*`) with Phase 1 Bug #3 fixed (stripping any agent edits to files touched by `test_patch` before applying `test_patch` + `agent_patch`). Issue-level score is the mean resolve rate across `S = 3` seeds (`{0, 1/3, 2/3, 1}`).
4. **A2 vs. A4 Cold-Latency Decomposition (Descriptive, NOT Confirmatory):** Because `A4` encodes 100% of repository chunks (~`40 s` mean vs. ~`7 s` for `A2`), a latency gap is guaranteed by construction whenever prompts match. Therefore `A2 vs. A4` is reported strictly as a **descriptive latency decomposition** (`T_cold_retrieval` delta + `T_agent_wall` delta when prompts differ) and is **excluded** from the confirmatory Holm family.
5. **Cache-Read Tokens** (`cachedReadTokens`), **Cache-Write Tokens** (`cacheCreationTokens`), **Output Tokens** (`outputTokens`, logging `reasoningTokens` separately), **Turn Count** (`turnCount` / `modelCalls`), **Turn-Cap / Timeout Censoring Rates** (fraction hitting `--max-turns 40` or `600 s`), and **Tool-Call Counts** (`read`, `grep`, `edit`, `bash`).
6. **Derived Cost (USD):** Provider-reported `costUsdTicks / 1e10` (`1 USD = 10^10` ticks) plus standardized public-rate USD cost computed from the raw token tuple.

### Timeout & Partial-Usage Rule
Every run invokes the CLI with an explicit session UUID (`-s <uuid>`). Even if a run reaches `--max-turns 40` or the `600 s` safety cap, persisted session token counts are always read from `usage <session_id>` and recorded verbatim (zero silent `0`-token rows).

## 4. Statistical Design, Inference Unit, and Pre-Registered Decision Rule

- **Inference unit:** The **issue** (`N_main = 45` independent issues; `N_pilot = 9` pilot issues are strictly excluded from confirmatory inference). For every metric, the `S = 3` seeds within each `(issue, arm)` cell are averaged to yield one issue-level observation $Y_{i,a}$.
- **Balanced headline + stratum-weighted secondary estimates:** Headline results are unweighted means across the balanced 9-cell sample (`5` issues/cell). Because the Verified OOD pool is imbalanced (`46%` `django/django`, `~12%` low-anchor), we also report **stratum-weighted (pool-frequency weighted)** secondary estimates for every endpoint.
- **Paired CIs & p-values:** Two-sided **10,000-resample paired bootstrap** over issues (`seed = 42`) for 95% confidence intervals, and 10,000-permutation **paired sign-flip permutation test** over issues (`seed = 42`) for $p$-values.
- **Single confirmatory Holm-Bonferroni family (`m = 10`):** Five focal contrasts (**`A1 vs. A0`**, **`A2 vs. A0`**, **`A3 vs. A0`**, **`A2 vs. A1`**, **`A3 vs. A2`**) $\times$ two confirmatory endpoints (**Uncached Input Tokens** and **Cold-to-Patch Wall-Clock Latency `T_total`**) = **`m = 10` tests** in one single Holm-Bonferroni family (FWER $\alpha = 0.05$). All other contrasts (including `A4` latency decomposition, resolve rate, cache reads, output tokens, and turns) are descriptive.

### Pre-Registered Practical Thresholds & Verdict Rule
1. **Uncached Input Tokens (Confirmatory):** Practically meaningful reduction defined as **$\ge 20.0\%$ relative reduction** vs. `A0` with Holm-adjusted $p_{\text{holm}} < 0.05$.
2. **Cold-to-Patch Latency `T_total` (Confirmatory):** Practically meaningful reduction defined as **$\ge 15.0\%$ relative reduction** vs. `A0` with $p_{\text{holm}} < 0.05$.
3. **Pre-Registered Interpretation of `A2 vs. A1` (Dense Reranking vs. CPU Lexical+AST):** Because offline `Lazy-K20` beats CPU-only by `~+0.05` MRR, `N = 45` is unlikely to detect a small dense-over-lexical difference inside an agentic loop. **If `A2 vs. A1` is flat / non-significant**, we pre-register the exact conclusion: *"Pre-injected retrieval candidates deliver agent-level savings, while dense reranking vs. CPU lexical+AST is indistinguishable at `N = 45`"*—and explicitly discuss when a GPU is or is not justified in agentic loops.
4. **Resolve Rate (Descriptive Safety Guardrail — NOT Equivalence or Non-Inferiority):**
   - Because formal non-inferiority within $\le 5\text{ pp}$ is underpowered at feasible $N$ (Section 5), resolve rate is explicitly **descriptive**. We will **never** claim statistical equivalence or non-inferiority from a non-significant $p$-value.
   - **Descriptive safety guardrail:** A positive verdict requires that `A2` (or `A3`) shows **point estimate $\Delta\text{Resolve} \ge -5.0\text{ pp}$ AND lower 95% paired bootstrap CI bound $\ge -10.0\text{ pp}$** vs. `A0`. If met, we state strictly that there is **"no evidence of a resolve-rate loss larger than ~10 percentage points"** (never equivalence). If either bound is breached, the arm is reported plainly as degrading resolve rate regardless of token savings.
5. **Limitations Pre-Committed to Report:** SWE-bench Verified issues pre-date modern LLM training cutoffs and may appear in model pretraining data, which can compress retrieval differences vs. truly unseen repositories; this limitation will be stated explicitly alongside any positive or null result.

## 5. Power Analysis & Up-Front Sample-Size Call

Variance estimates come directly from Phase 1 (`docs/e2e/phase1_findings.md`): observed paired resolve discordance `p_disc = 0.077` (`2/26` on all runs), plus realistic/conservative sensitivity values `0.15` and `0.20`; completed paired CVs (`n = 19`) are **`CV1 = 0.472`** (uncached input), **`CV1 = 0.551`** (total input), and **`CV1 = 0.438`** (wall-clock seconds). Averaging `S = 3` seeds with conservative within-issue seed correlation `rho = 0.25` scales issue-level SD by $\sqrt{(1 + 2\rho)/3} = 0.707$.

### 5.1 Why Formal Resolve-Rate Non-Inferiority Is Infeasible (and Explicitly Re-Labeled Descriptive)

| Non-Inferiority Margin $\delta_{\text{NI}}$ | Required `N` (`p_disc=0.08`, Unadj / Holm `m=10`) | Required `N` (`p_disc=0.15`, Unadj / Holm `m=10`) | Required `N` (`p_disc=0.20`, Unadj / Holm `m=10`) | Agent Runs at `S=3, 5 arms` (`p_disc=0.15`, Holm) |
| ---: | ---: | ---: | ---: | ---: |
| **3.0 pp** | 349 / 592 | 655 / 1110 | 873 / 1480 | 16,650 runs |
| **5.0 pp** | 126 / 214 | 236 / 400 | 314 / 533 | 6,000 runs |
| **7.5 pp** | 56 / 95 | 105 / 178 | 140 / 237 | 2,670 runs |
| **10.0 pp** | 32 / 54 | 59 / 100 | 79 / 134 | 1,500 runs |

**Up-front decision:** Proving a tight `5.0 pp` non-inferiority margin on resolve rate requires **`N = 214` to `533` issues (`3,210`–`7,995` agent runs)** under Holm correction—exceeding both our API budget and the first-week-of-January SIGIR cutoff. Rather than underpowering a bogus non-inferiority claim or dropping `S = 3` seeds, we **keep `S = 3` seeds at `N_main = 45`**, make **Uncached Input Tokens** and **Cold-to-Patch Wall-Clock Latency** the confirmatory Holm-controlled endpoints, and **explicitly re-label Resolve Rate as descriptive** (with 95% paired bootstrap CIs and the safety guardrail in Section 4).

### 5.2 Minimum Detectable Differences (80% Power, `S = 3`, Initial Assumed `rho = 0.25`)

| Endpoint (Single-Seed Dispersion) | `N=36` (Unadj / Holm `m=10`) | **`N=45` Planned** (Unadj / Holm `m=10`) | `N=60` (Unadj / Holm `m=10`) |
| --- | ---: | ---: | ---: |
| Uncached Input (`CV1=0.472`) | 15.6% / 20.3% | **13.9% / 18.2%** | 12.1% / 15.7% |
| Total Input (`CV1=0.551`) | 18.2% / 23.7% | **16.3% / 21.2%** | 14.1% / 18.4% |
| Cold-to-Patch Wall-Clock (`CV1=0.438`) | 14.4% / 18.8% | **12.9% / 16.8%** | 11.2% / 14.6% |
| Resolve Rate — Descriptive (`p_disc=0.08`) | 9.3% / 12.2% | **8.4% / 10.9%** | 7.2% / 9.4% |
| Resolve Rate — Descriptive (`p_disc=0.15`) | 12.8% / 16.7% | **11.4% / 14.9%** | 9.9% / 12.9% |
| Resolve Rate — Descriptive (`p_disc=0.20`) | 14.8% / 19.2% | **13.2% / 17.2%** | 11.4% / 14.9% |

At **`N_main = 45, S = 3`**, under the confirmatory single-family Holm threshold (`m = 10`), 80%-power MDD is **`18.2%` for uncached input** and **`16.8%` for wall-clock latency** (under assumed `rho = 0.25`; if `rho = 0.50`, `S = 3` variance reduction shrinks from `0.707x` to `0.816x`, raising MDDs by `1.15x`). Meanwhile, the smallest detectable resolve-rate difference at `N = 45, S = 3` is **`8.4–11.4 pp` (unadjusted)** or **`10.9–14.9 pp` (Holm `m = 10`)**, confirming why resolve rate must stay descriptive. Both `CV_1` and within-issue seed correlation `rho` will be estimated directly from Phase 3 (`N_pilot = 9, S = 3`) to update this power table before Phase 4 approval.

## 6. Stratified Issue Sampling & Cold-Checkout / Blob-SHA Cache Protocol

### 6.1 Frozen Stratified Sample (`docs/e2e/sampled_issues.json`)
- **Pool:** All `407` SWE-bench Verified OOD issues (`12` repositories, `0` overlap with SWE-bench Lite, `0` overlap with Phase 1).
- **Stratification grid:** `3` query-identifier density bins (`n_code_repo` in `<=2`, `3–5`, `>=6`) $\times$ `3` repository-size bins (`<1,500`, `1,500–3,500`, `>3,500` chunks) = `9` balanced cells.
- **Disjoint split (seed `42`, repo-balanced within each cell):** **`N_pilot = 9`** (`1`/cell across `5` repos) + **`N_main = 45`** (`5`/cell across `12` repos). Across the `45` main issues, mean repo size is **`2,947` chunks** (median `1,826`) vs. **`512` chunks** at `Lazy-K20` (median `457`), implying ~`40.4 s` mean cold full-index GPU time vs. ~`7.0 s` `Lazy-K20` time at `73 ch/s`.

| `n_code_repo` Bin | `small (<1500 ch)` (Pool / Pilot / Main) | `med (1500-3500 ch)` (Pool / Pilot / Main) | `large (>3500 ch)` (Pool / Pilot / Main) |
| --- | ---: | ---: | ---: |
| `low (<=2)` | 15 / 1 / 5 | 11 / 1 / 5 | 23 / 1 / 5 |
| `med (3-5)` | 11 / 1 / 5 | 47 / 1 / 5 | 54 / 1 / 5 |
| `high (>=6)` | 21 / 1 / 5 | 88 / 1 / 5 | 137 / 1 / 5 |

- **Main sample repository spread (`N = 45`):** `django/django` (8), `pydata/xarray` (6), `sphinx-doc/sphinx` (6), `pylint-dev/pylint` (5), `pytest-dev/pytest` (4), `astropy/astropy` (3), `matplotlib/matplotlib` (3), `scikit-learn/scikit-learn` (3), `sympy/sympy` (3), `mwaskom/seaborn` (2), `pallets/flask` (1), `psf/requests` (1).

### 6.2 Cold-Checkout Protocol & Shared Blob-SHA Cache Variant
- **Primary protocol (Cold Checkout):** For every `(issue, arm)` measurement, extract a fresh single-commit worktree via `git archive <base_commit>` into an empty temporary directory with empty `.cleave/` and empty GPU embedding cache, and enforce GPU thermal baseline $T_0 \le 72^\circ\text{C}$ before timing `A2` and `A4` back-to-back. No git history, future commits, reflogs, or remote branches exist in the workspace.
- **Explicit Git Blob Cache Policy:** In the primary cold protocol, **no** cross-commit git blob or embedding cache is shared (each checkout is cold, modeling ephemeral CI/cloud worktrees or first-time checkouts).
- **Shared Blob-SHA Embedding Cache Variant (`A2-BlobCache` vs. `A4-BlobCache`):** To directly test whether the ephemeral-checkout latency argument survives persistent multi-worktree hosts sharing a content-addressed embedding store keyed by `(rel_path, git_blob_sha)`, we run an auxiliary deterministic timing sweep over all `45` main issues ordered chronologically per repository with a persistent shared `(rel_path, git_blob_sha)` embedding cache (empty at the first commit of each repo, warm on subsequent commits of the same repo). Because content-addressed blob caching produces **bit-for-bit identical embeddings and ranked top-5 file lists** to cold `A2` and `A4`, it requires zero extra LLM API calls and directly reports both **(a)** cold checkout latency and **(b)** warm shared-blob-cache amortized latency.

## 7. Cost Budget, Timeline, and Hard Abort Criteria

### 7.1 Estimated Budget & Schedule (SIGIR Abstract Deadline: Jan 14; Hard Cutoff: Jan 5)
| Phase | Scope | Max Live Agent Runs | Est. Cost (`$0.20–$0.35/run`) | Est. Wall Time (`2x`–`3x` parallel) | Target Completion |
| --- | --- | ---: | ---: | ---: | --- |
| **Phase 3 (Pilot)** | `9` issues $\times 3$ seeds $\times 5$ arms | `135` | `$27 – $47` | `~1.5 – 2.5 hrs` | Within 3 days of approval |
| **Phase 4 (Main)** | `45` issues $\times 3$ seeds $\times 5$ arms | `675` (fewer if `A4 == A2` prompt hash) | `$135 – $236` | `~8 – 12 hrs` | Before **Jan 5** hard cutoff |
| **Total** | `54` disjoint issues | `<= 810` | **`$162 – $283`** | `~10 – 15 hrs` | Hard stop **Jan 5** |

*Note on cost & quota:* Phase 1 logged `cost_usd = null`, so `$0.20–$0.35/run` is a rough pre-pilot estimate calibrated directly from Phase 3's persisted `costUsdTicks / 1e10` before Phase 4 begins. Runs on a logged-in CLI also draw against provider plan quotas.

### 7.2 Hard Stop & Abort Criteria
Execution stops immediately and escalates for approval if ANY of the following triggers:
1. **Prefix-hash mismatch:** `sha256(system_prompt)` or `sha256(prompt_prefix_through_marker)` differs across any two arms on any run.
2. **Ambiguous token accounting in Phase 3:** `streaming-json` turn sums disagree with `usage <session_id>`, or timed-out / max-turn runs fail to persist exact token counts, or Turn-2+ `cachedReadTokens` fail to confirm KV prefix caching on the shared prefix.
3. **Phase 3 harness & variance check (no noisy CV auto-abort):** Because `N_pilot = 9` estimates CV noisily (and Phase 1's single-seed completed CV was `0.472`), Phase 3 does **not** use a brittle CV abort threshold. Instead, Phase 3 halts unconditionally after the 9 pilot issues to report empirical within-issue seed correlation `rho`, empirical dispersion, turn-cap/timeout rates, and updated Phase 4 power for human approval.
4. **Cost, censoring, or quota overrun:** If Phase 3 mean cost exceeds `$0.50/run` (projecting Phase 4 `> $340`), or `> 10%` of pilot runs hit the `600 s` wall-clock cap or `--max-turns 40` cap, or provider quota throttling stalls throughput below `20 runs/hour`.
5. **Calendar cutoff (Jan 5):** If Phase 4 is not 100% completed, Docker-verified, and analyzed by the first week of January, **do NOT include partial agent results in the SIGIR submission**—the SIGIR paper stays the complete offline 857-issue study and the agent evaluation becomes a standalone follow-up paper.

