#!/usr/bin/env python3
"""
Phase 2 Pre-Registration, Power Analysis, and Stratified Issue Sampling (Zero API Spend)

Reads only repository-relative logs under docs/logs/ and data/ to:
  1. Compute paired power curves (resolve rate, uncached tokens, total tokens, wall-clock)
     from Phase 1 observed variance/discordance.
  2. Quantify A4 (full-index dense) vs. A2 (Lazy-K20) context divergence.
  3. Deterministically draw a stratified, repo-balanced, Phase-1-disjoint sample from
     SWE-bench Verified OOD (N=407, zero overlap with Lite or Phase 1):
       - N_pilot = 9  (1 per cell across 3 n_code_repo x 3 repo_chunks bins)
       - N_main  = 45 (5 per cell across 3 n_code_repo x 3 repo_chunks bins)
  4. Write docs/e2e/sampled_issues.json and docs/e2e/prereg.md.

Uses relative repository paths only.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "docs" / "logs"
DATA = ROOT / "data"
OUT_SAMPLE = ROOT / "docs" / "e2e" / "sampled_issues.json"
OUT_PREREG = ROOT / "docs" / "e2e" / "prereg.md"

SAMPLE_SEED = 42
N_PILOT_PER_CELL = 1   # 9 cells -> 9 pilot issues
N_MAIN_PER_CELL = 5    # 9 cells -> 45 main issues
SEEDS_PER_ARM = 3      # S = 3 independent sessions per (issue, arm)


def load_map(path: Path) -> dict[str, dict]:
    return {r["instance_id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def norm_ppf(p: float) -> float:
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ncr_bin(ncr: int) -> str:
    if ncr <= 2:
        return "low (<=2)"
    if ncr <= 5:
        return "med (3-5)"
    return "high (>=6)"


def size_bin(chunks: int) -> str:
    if chunks < 1500:
        return "small (<1500)"
    if chunks <= 3500:
        return "med (1500-3500)"
    return "large (>3500)"


def repo_balanced_draw(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Deterministically draw k items from a stratum while maximizing repository diversity."""
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for it in sorted(items, key=lambda x: x["instance_id"]):
        by_repo[it["repo"]].append(it)
    for rlist in by_repo.values():
        rng.shuffle(rlist)
    repo_order = sorted(by_repo.keys())
    rng.shuffle(repo_order)

    chosen: list[dict] = []
    while len(chosen) < k:
        progressed = False
        for r in repo_order:
            if by_repo[r] and len(chosen) < k:
                chosen.append(by_repo[r].pop(0))
                progressed = True
        if not progressed:
            break
    assert len(chosen) == k, f"Requested {k}, got {len(chosen)}"
    return chosen


def main() -> None:
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ord_map = load_map(LOGS / "top30_ordered_chunks_857.jsonl")
    cr_lazy = load_map(LOGS / "lazy_top30_coderank.jsonl")
    cr_full_ood = load_map(LOGS / "coderank_fullfile_ood_results.jsonl")
    p1_rows = [json.loads(l) for l in (LOGS / "e2e_agent_stratified.jsonl").read_text().splitlines() if l.strip()]
    p1_ids = {r["task_id"] for r in p1_rows}

    # Phase 1 empirical variance inputs (completed paired n=19 baseline vs slim)
    p1_by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in p1_rows:
        p1_by_arm[r["arm"]][r["task_id"]] = r
    tasks26 = sorted(p1_by_arm["baseline"])
    comp19 = [
        (p1_by_arm["baseline"][t], p1_by_arm["tm_flow_slim"][t])
        for t in tasks26
        if p1_by_arm["baseline"][t]["input_tokens"] > 0 and p1_by_arm["tm_flow_slim"][t]["input_tokens"] > 0
    ]
    base_unc = np.array([a["input_tokens"] for a, _ in comp19], float)
    slim_unc = np.array([b["input_tokens"] for _, b in comp19], float)
    cv1_unc = float((slim_unc - base_unc).std(ddof=1) / base_unc.mean())

    base_tot = np.array([a["input_tokens"] + a["cache_read_tokens"] for a, _ in comp19], float)
    slim_tot = np.array([b["input_tokens"] + b["cache_read_tokens"] for _, b in comp19], float)
    cv1_tot = float((slim_tot - base_tot).std(ddof=1) / base_tot.mean())

    base_sec = np.array([a["seconds"] for a, _ in comp19], float)
    slim_sec = np.array([b["seconds"] for _, b in comp19], float)
    cv1_sec = float((slim_sec - base_sec).std(ddof=1) / base_sec.mean())

    disc_p1 = sum(1 for t in tasks26 if p1_by_arm["baseline"][t]["resolved"] != p1_by_arm["tm_flow_slim"][t]["resolved"]) / len(tasks26)

    # Build Verified OOD pool (zero overlap with Lite and Phase 1)
    ood_pool: list[dict] = []
    a4_gold_diff_ood = 0
    a4_out_k20_ood = 0
    for iid in sorted(cr_lazy):
        lr = cr_lazy[iid]
        if lr["split"] != "verified_ood":
            continue
        assert iid not in p1_ids, f"Unexpected Phase 1 overlap: {iid}"
        ncr = int(anc[iid]["n_code_repo"])
        tot_ch = int(lr["total_chunks"])
        orow = ord_map[iid]
        gt = set(orow["gt_files"])
        scores = lr["top30_scores"]
        sub20 = [(r, c) for r, c in orow["top30"] if r in scores][:20]
        k20_ch = sum(c for _, c in sub20)
        ranked20 = sorted([r for r, _ in sub20], key=lambda r: (-scores[r], r))
        rk_l = next((idx for idx, r in enumerate(ranked20[:10], 1) if r in gt), None)
        rk_f = cr_full_ood[iid]["dense"]["rank"]
        if rk_f is not None and rk_f > 10:
            rk_f = None
        gold_diff = (rk_l != rk_f)
        if gold_diff:
            a4_gold_diff_ood += 1
        if not any(r in gt for r, _ in sub20):
            a4_out_k20_ood += 1
        ood_pool.append({
            "instance_id": iid,
            "repo": lr["repo"],
            "split": "verified_ood",
            "n_code_repo": ncr,
            "ncr_bin": ncr_bin(ncr),
            "total_chunks": tot_ch,
            "size_bin": size_bin(tot_ch),
            "k20_chunks": k20_ch,
            "k20_frac_pct": round(100.0 * k20_ch / max(1, tot_ch), 2),
            "a4_gold_rank_differs_from_a2": gold_diff,
            "gold_in_k20": any(r in gt for r, _ in sub20),
        })

    assert len(ood_pool) == 407, len(ood_pool)

    # Stratified repo-balanced draw across all 9 cells
    ncr_order = ["low (<=2)", "med (3-5)", "high (>=6)"]
    size_order = ["small (<1500)", "med (1500-3500)", "large (>3500)"]
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in ood_pool:
        by_cell[(item["ncr_bin"], item["size_bin"])].append(item)

    rng = random.Random(SAMPLE_SEED)
    pilot_issues: list[dict] = []
    main_issues: list[dict] = []
    for nb in ncr_order:
        for sb in size_order:
            cell_items = by_cell[(nb, sb)]
            draw = repo_balanced_draw(cell_items, N_PILOT_PER_CELL + N_MAIN_PER_CELL, rng)
            for idx, it in enumerate(draw):
                rec = dict(it)
                rec["role"] = "pilot" if idx < N_PILOT_PER_CELL else "main"
                if idx < N_PILOT_PER_CELL:
                    pilot_issues.append(rec)
                else:
                    main_issues.append(rec)

    pilot_issues.sort(key=lambda x: x["instance_id"])
    main_issues.sort(key=lambda x: x["instance_id"])

    sample_payload = {
        "sampling_seed": SAMPLE_SEED,
        "source_pool": "SWE-bench Verified OOD (N=407; zero overlap with SWE-bench Lite and zero overlap with Phase 1 n=26)",
        "stratification": {"n_code_repo_bins": ncr_order, "repo_chunk_bins": size_order},
        "counts": {"pilot": len(pilot_issues), "main": len(main_issues), "total": len(pilot_issues) + len(main_issues)},
        "pilot": pilot_issues,
        "main": main_issues,
    }
    OUT_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SAMPLE.write_text(json.dumps(sample_payload, indent=2) + "\n")

    # Summary stats of the frozen 45-issue main sample
    main_tot_ch = np.array([x["total_chunks"] for x in main_issues], float)
    main_k20_ch = np.array([x["k20_chunks"] for x in main_issues], float)
    main_repos = Counter(x["repo"] for x in main_issues)
    pilot_repos = Counter(x["repo"] for x in pilot_issues)
    main_gold_diff = sum(1 for x in main_issues if x["a4_gold_rank_differs_from_a2"])

    # Power calculations (S=3, rho=0.25)
    z_80 = norm_ppf(0.80)
    z_u = norm_ppf(0.975)          # alpha=0.05 two-sided / 0.025 one-sided
    z_h10 = norm_ppf(1.0 - 0.0025) # Holm m=10 worst-case (0.05/10 = 0.005 two-sided; 0.0025 one-sided)
    z_h20 = norm_ppf(1.0 - 0.00125)# Holm m=20 worst-case (0.05/20 = 0.0025 two-sided)
    scale_s3 = math.sqrt((1.0 + (SEEDS_PER_ARM - 1) * 0.25) / SEEDS_PER_ARM)

    def mdd(sd1: float, n: int, z_a: float) -> float:
        return (z_a + z_80) * (sd1 * scale_s3) / math.sqrt(n) * 100.0

    def req_n_ni(p_disc: float, margin_pp: float, z_a: float) -> int:
        sd3 = math.sqrt(p_disc) * scale_s3
        return math.ceil(((z_a + z_80) * sd3 / (margin_pp / 100.0)) ** 2)

    # Render prereg.md
    md: list[str] = []
    md.append("# Pre-Registration: Controlled End-to-End Agent Evaluation of Lazy Top-$K$ Dense Reranking on Cold Checkouts")
    md.append("")
    md.append("- **Status:** FROZEN before Phase 3 pilot and Phase 4 main execution (zero API spend on evaluation issues).")
    md.append("- **Generator script:** `docs/scripts/phase2_prereg_power_sample.py` (relative paths only; deterministic seed `42`).")
    md.append("- **Frozen issue list:** `docs/e2e/sampled_issues.json` (`9` pilot + `45` main = `54` strictly disjoint SWE-bench Verified OOD issues; zero overlap with SWE-bench Lite and zero overlap with Phase 1).")
    md.append("- **Phase 1 diagnostic basis:** `docs/e2e/phase1_findings.md`.")
    md.append("")

    md.append("## 1. Pre-Registered Directional Hypothesis")
    md.append("")
    md.append("Replacing standard agentic exploration (`A0`: grep/read only) with **(a)** lexical+AST candidates reranked by a lazily-indexed dense encoder (`A2`: `Lazy-K20` top-5 ranked files pre-injected after a byte-identical shared prefix marker), and optionally **(b)** a compact, cache-aligned symbol-dependency slice (`A3`: `A2` + slim dependency context), reduces **uncached input tokens** and **cold-to-patch wall-clock latency** without a meaningful drop in resolve rate, and the cold-indexing latency savings of lazy indexing (`A2`) over full-repository dense indexing (`A4`) persist end to end on cold checkouts.")
    md.append("")

    md.append("## 2. Experimental Arms & Strict Prefix-Identity Protocol")
    md.append("")
    md.append("### Shared Invariants Across All Arms")
    md.append("- **Coding-agent CLI & model:** Single fixed CLI binary and pinned model ID (`grok-4.7`) with fixed `--reasoning-effort medium`, `--no-memory`, `--no-plan`, `--no-subagents`, `--disable-web-search`, `--permission-mode bypassPermissions`, **`--max-turns 40`** (raised from `25` because Phase 1 baseline runs reached `23`–`25` turns; the fraction of runs hitting the 40-turn cap and the `600 s` safety cap is reported per arm), and `600 s` wall-clock safety cap (eliminating Phase 1's `300 s` truncation and token-zeroing bugs).")
    md.append("- **Temperature / seed policy:** The coding-agent CLI exposes no explicit `--temperature` or `--seed` parameter; therefore, every `(issue, arm)` cell runs **`S = 3` independent fresh sessions** (`-s <uuid>`) to quantify and average over LLM nondeterminism.")
    md.append("- **Tool set:** Identical built-in file read/search/edit/shell tools across ALL arms (`A0`–`A4`). **Zero MCP servers are attached to any arm**, eliminating Phase 1's schema-size confounding (`0 B` vs. `442 B` vs. `3,431 B`) and MCP argument errors (`15` errors in Phase 1).")
    md.append("- **Byte-identical prefix & delimiter:** Every arm receives the exact same `--system-prompt-file` and the exact same user prompt up to and including the fixed delimiter line `--- RETRIEVAL CONTEXT ---`. Only the block *strictly after* `--- RETRIEVAL CONTEXT ---` varies by arm. The runner logs `sha256(system_prompt)` and `sha256(user_prompt_prefix_through_marker)` on every single run and aborts immediately if any cross-arm hash differs.")
    md.append("- **Cross-arm order counterbalancing (KV-cache fairness):** Arms for each `(issue_idx, seed_idx)` execute in a **deterministic balanced cyclic Latin-square order** (`shift = (issue_idx + seed_idx) % 5`), so every arm `A0`–`A4` appears in positions `1` through `5` equally often (`20.0%` each across `45 x 3 = 135` trials), and Turn-1 `cachedReadTokens` is logged separately from Turn-2+ `cachedReadTokens`.")
    md.append("- **Dense encoder (frozen):** `nomic-ai/CodeRankEmbed` (`137M` parameters, `PyTorch FP16 bs=16`, `1,600`-char chunks). Chosen over SWE-finetuned encoders to prevent any repository-specific fine-tuning leakage on SWE-bench Verified OOD and to match the offline 857-issue evaluation.")
    md.append("- **Frozen retrieval parameters:** Stage-1 lexical+AST weights frozen from the offline paper `(0.58, 0.42, 3.5, 25)` (`bm25_ast`); lazy reranking pool frozen at **`K = 20`**; pre-injected shortlist length frozen at **top-5 ranked file paths** (offline Verified OOD `Lazy-K20` Acc@5 = `90.7%`; `Lazy-K30` = `89.7%`; ~100 tokens). Secondary arm `K = 10` is **omitted** from live agent runs to preserve statistical power (`N = 45, S = 3`) across the five core arms (`A0`–`A4`).")
    md.append("")
    md.append("### Frozen Verbatim Prompt Templates (Locked Before Phase 3)")
    md.append("```text")
    md.append("[SYSTEM PROMPT FILE — identical SHA-256 across A0..A4]")
    md.append("You are a software engineering agent fixing a bug in a local git repository.")
    md.append("Make the minimal source-code edit required to resolve the issue.")
    md.append("Do not modify existing test files unless explicitly requested by the issue.")
    md.append("Verify your fix concisely if feasible and stop as soon as the edit is complete.")
    md.append("")
    md.append("[USER PROMPT PREFIX — identical SHA-256 across A0..A4]")
    md.append("Fix the following issue in this repository:")
    md.append("")
    md.append("<raw issue problem_statement>")
    md.append("")
    md.append("--- RETRIEVAL CONTEXT ---")
    md.append("")
    md.append("[POST-MARKER BLOCK — varies ONLY by arm; arm-blind headers]")
    md.append("A0: (None provided. Use standard search and file-read tools to locate relevant files.)")
    md.append("A1: Candidate files ranked by relevance (top 5):\\n1. <path_1>\\n...\\n5. <path_5>")
    md.append("A2: Candidate files ranked by relevance (top 5):\\n1. <path_1>\\n...\\n5. <path_5>")
    md.append("A3: Candidate files ranked by relevance (top 5):\\n1. <path_1>\\n...\\n5. <path_5>\\n\\nCompact dependency context (<=4,000 chars):\\n<cleave smart output>")
    md.append("A4: Candidate files ranked by relevance (top 5):\\n1. <path_1>\\n...\\n5. <path_5>")
    md.append("```")
    md.append("")
    md.append("### Arm Definitions")
    md.append("")
    md.append("| Arm | Pre-Marker Prefix | Post-Marker Block (`--- RETRIEVAL CONTEXT ---`) | Cold Indexing Included in Wall-Clock |")
    md.append("| --- | --- | --- | --- |")
    md.append("| **A0** | Byte-identical | `(None provided...)` | `0.0 s` |")
    md.append("| **A1** | Byte-identical | Top-5 ranked file paths from CPU AST+BM25F (`cleave locate --ablation bm25_ast --limit 20`) | `cleave build` + `locate` |")
    md.append("| **A2** | Byte-identical | Top-5 ranked file paths from `Lazy-K20` (`CodeRankEmbed` encoding only A1's top-20 candidate files) | `cleave build` + `locate` + `GPU encode(K=20)` + `query` |")
    md.append("| **A3** | Byte-identical | Identical A2 top-5 file paths **plus** compact symbol-dependency slice (`cleave smart <dir> <query> --budget 4000 --depth 1 --ablation bm25_ast`; capped `<= 4,000` chars / `~1,000` tokens; zero verbose JSON schema) | `cleave build` + `locate` + `GPU encode(K=20)` + `query` + `smart` |")
    md.append("| **A4** | Byte-identical | Top-5 ranked file paths from **Full-Index** `CodeRankEmbed` (encoding 100% of production repo chunks) | `GPU encode(100% chunks)` + `query` |")
    md.append("")
    md.append("### Explicit A4 Context-Divergence Audit & Execution Rule")
    md.append(f"On SWE-bench Verified OOD (`N = 407`), Full-Index (`A4`) and `Lazy-K20` (`A2`) produce a different rank for the gold file alone on **`{a4_gold_diff_ood}/407` (`{100*a4_gold_diff_ood/407:.1f}%`)** of issues (gold absent from the `K=20` pool on `{a4_out_k20_ood}/407` = `{100*a4_out_k20_ood/407:.1f}%`; across the `45` sampled main issues, gold rank differs on `{main_gold_diff}/45` = `{100*main_gold_diff/45:.1f}%`, and full top-5 list order diverges even more frequently). **Because A4's delivered context differs from A2's context, A4 is NOT treated as cost-only by assumption:**")
    md.append("- For every issue where `sha256(full_prompt_A4) != sha256(full_prompt_A2)`, **A4 is executed live across all `S = 3` seeds** just like `A0`–`A3`.")
    md.append("- Only on issues where `sha256(full_prompt_A4) == sha256(full_prompt_A2)` (bit-for-bit identical prompt and tools) may A4 reuse A2's agent rollouts while attributing A4's measured cold full-index latency. Cost and runtime budgets below conservatively assume **100% live execution of A4**.")
    md.append("")

    md.append("## 3. Endpoints, Separated Latency Measurement, and Token Accounting")
    md.append("")
    md.append("### Confirmatory Primary Endpoints (Holm-Controlled, `m = 10`)")
    md.append("1. **Uncached Input Tokens:** `inputTokens - cachedReadTokens` from persisted session usage (`usage <session_id>`, where provider `totalTokens == inputTokens + outputTokens` verifies `cachedReadTokens` is nested inside `inputTokens`).")
    md.append("2. **Cold-to-Patch Wall-Clock Latency (seconds, separated measurement):** Measured in two uncontaminated passes and summed:")
    md.append("   - **Isolated serial retrieval pass (`T_cold_retrieval`):** Run serially on an idle GPU ($T_0 \\le 72^\\circ\\text{C}$) with zero concurrent agent processes, timing `cleave build`, `locate`, GPU chunk encoding (`K=20` or `100%`), query scoring, and `cleave smart` (A3) cleanly per `(issue, arm)`.")
    md.append("   - **Agent execution pass (`T_agent_wall`):** Timed separately during the agent rollout until final edit/exit.")
    md.append("   - **Reported quantities:** Report `T_cold_retrieval`, `T_agent_wall`, and their sum `T_total = T_cold_retrieval + T_agent_wall` separately for every arm.")
    md.append("")
    md.append("### Descriptive Primary & Secondary Endpoints")
    md.append("3. **Resolve Rate (Descriptive — see Section 5 Power Analysis):** Verified via official SWE-bench Docker containers (`swebench/sweb.eval.x86_64.*`) with Phase 1 Bug #3 fixed (stripping any agent edits to files touched by `test_patch` before applying `test_patch` + `agent_patch`). Issue-level score is the mean resolve rate across `S = 3` seeds (`{0, 1/3, 2/3, 1}`).")
    md.append("4. **A2 vs. A4 Cold-Latency Decomposition (Descriptive, NOT Confirmatory):** Because `A4` encodes 100% of repository chunks (~`40 s` mean vs. ~`7 s` for `A2`), a latency gap is guaranteed by construction whenever prompts match. Therefore `A2 vs. A4` is reported strictly as a **descriptive latency decomposition** (`T_cold_retrieval` delta + `T_agent_wall` delta when prompts differ) and is **excluded** from the confirmatory Holm family.")
    md.append("5. **Cache-Read Tokens** (`cachedReadTokens`), **Cache-Write Tokens** (`cacheCreationTokens`), **Output Tokens** (`outputTokens`, logging `reasoningTokens` separately), **Turn Count** (`turnCount` / `modelCalls`), **Turn-Cap / Timeout Censoring Rates** (fraction hitting `--max-turns 40` or `600 s`), and **Tool-Call Counts** (`read`, `grep`, `edit`, `bash`).")
    md.append("6. **Derived Cost (USD):** Provider-reported `costUsdTicks / 1e10` (`1 USD = 10^10` ticks) plus standardized public-rate USD cost computed from the raw token tuple.")
    md.append("")
    md.append("### Timeout & Partial-Usage Rule")
    md.append("Every run invokes the CLI with an explicit session UUID (`-s <uuid>`). Even if a run reaches `--max-turns 40` or the `600 s` safety cap, persisted session token counts are always read from `usage <session_id>` and recorded verbatim (zero silent `0`-token rows).")
    md.append("")

    md.append("## 4. Statistical Design, Inference Unit, and Pre-Registered Decision Rule")
    md.append("")
    md.append("- **Inference unit:** The **issue** (`N_main = 45` independent issues; `N_pilot = 9` pilot issues are strictly excluded from confirmatory inference). For every metric, the `S = 3` seeds within each `(issue, arm)` cell are averaged to yield one issue-level observation $Y_{i,a}$.")
    md.append("- **Balanced headline + stratum-weighted secondary estimates:** Headline results are unweighted means across the balanced 9-cell sample (`5` issues/cell). Because the Verified OOD pool is imbalanced (`46%` `django/django`, `~12%` low-anchor), we also report **stratum-weighted (pool-frequency weighted)** secondary estimates for every endpoint.")
    md.append("- **Paired CIs & p-values:** Two-sided **10,000-resample paired bootstrap** over issues (`seed = 42`) for 95% confidence intervals, and 10,000-permutation **paired sign-flip permutation test** over issues (`seed = 42`) for $p$-values.")
    md.append("- **Single confirmatory Holm-Bonferroni family (`m = 10`):** Five focal contrasts (**`A1 vs. A0`**, **`A2 vs. A0`**, **`A3 vs. A0`**, **`A2 vs. A1`**, **`A3 vs. A2`**) $\\times$ two confirmatory endpoints (**Uncached Input Tokens** and **Cold-to-Patch Wall-Clock Latency `T_total`**) = **`m = 10` tests** in one single Holm-Bonferroni family (FWER $\\alpha = 0.05$). All other contrasts (including `A4` latency decomposition, resolve rate, cache reads, output tokens, and turns) are descriptive.")
    md.append("")
    md.append("### Pre-Registered Practical Thresholds & Verdict Rule")
    md.append("1. **Uncached Input Tokens (Confirmatory):** Practically meaningful reduction defined as **$\\ge 20.0\\%$ relative reduction** vs. `A0` with Holm-adjusted $p_{\\text{holm}} < 0.05$.")
    md.append("2. **Cold-to-Patch Latency `T_total` (Confirmatory):** Practically meaningful reduction defined as **$\\ge 15.0\\%$ relative reduction** vs. `A0` with $p_{\\text{holm}} < 0.05$.")
    md.append("3. **Pre-Registered Interpretation of `A2 vs. A1` (Dense Reranking vs. CPU Lexical+AST):** Because offline `Lazy-K20` beats CPU-only by `~+0.05` MRR, `N = 45` is unlikely to detect a small dense-over-lexical difference inside an agentic loop. **If `A2 vs. A1` is flat / non-significant**, we pre-register the exact conclusion: *\"Pre-injected retrieval candidates deliver agent-level savings, while dense reranking vs. CPU lexical+AST is indistinguishable at `N = 45`\"*—and explicitly discuss when a GPU is or is not justified in agentic loops.")
    md.append("4. **Resolve Rate (Descriptive Safety Guardrail — NOT Equivalence or Non-Inferiority):**")
    md.append("   - Because formal non-inferiority within $\\le 5\\text{ pp}$ is underpowered at feasible $N$ (Section 5), resolve rate is explicitly **descriptive**. We will **never** claim statistical equivalence or non-inferiority from a non-significant $p$-value.")
    md.append("   - **Descriptive safety guardrail:** A positive verdict requires that `A2` (or `A3`) shows **point estimate $\\Delta\\text{Resolve} \\ge -5.0\\text{ pp}$ AND lower 95% paired bootstrap CI bound $\\ge -10.0\\text{ pp}$** vs. `A0`. If met, we state strictly that there is **\"no evidence of a resolve-rate loss larger than ~10 percentage points\"** (never equivalence). If either bound is breached, the arm is reported plainly as degrading resolve rate regardless of token savings.")
    md.append("5. **Limitations Pre-Committed to Report:** SWE-bench Verified issues pre-date modern LLM training cutoffs and may appear in model pretraining data, which can compress retrieval differences vs. truly unseen repositories; this limitation will be stated explicitly alongside any positive or null result.")
    md.append("")

    md.append("## 5. Power Analysis & Up-Front Sample-Size Call")
    md.append("")
    md.append(f"Variance estimates come directly from Phase 1 (`docs/e2e/phase1_findings.md`): observed paired resolve discordance `p_disc = {disc_p1:.3f}` (`2/26` on all runs), plus realistic/conservative sensitivity values `0.15` and `0.20`; completed paired CVs (`n = 19`) are **`CV1 = {cv1_unc:.3f}`** (uncached input), **`CV1 = {cv1_tot:.3f}`** (total input), and **`CV1 = {cv1_sec:.3f}`** (wall-clock seconds). Averaging `S = 3` seeds with conservative within-issue seed correlation `rho = 0.25` scales issue-level SD by $\\sqrt{{(1 + 2\\rho)/3}} = {scale_s3:.3f}$.")
    md.append("")
    md.append("### 5.1 Why Formal Resolve-Rate Non-Inferiority Is Infeasible (and Explicitly Re-Labeled Descriptive)")
    md.append("")
    md.append("| Non-Inferiority Margin $\\delta_{\\text{NI}}$ | Required `N` (`p_disc=0.08`, Unadj / Holm `m=10`) | Required `N` (`p_disc=0.15`, Unadj / Holm `m=10`) | Required `N` (`p_disc=0.20`, Unadj / Holm `m=10`) | Agent Runs at `S=3, 5 arms` (`p_disc=0.15`, Holm) |")
    md.append("| ---: | ---: | ---: | ---: | ---: |")
    for m_pp in [3.0, 5.0, 7.5, 10.0]:
        n08_u, n08_h = req_n_ni(0.08, m_pp, z_u), req_n_ni(0.08, m_pp, z_h10)
        n15_u, n15_h = req_n_ni(0.15, m_pp, z_u), req_n_ni(0.15, m_pp, z_h10)
        n20_u, n20_h = req_n_ni(0.20, m_pp, z_u), req_n_ni(0.20, m_pp, z_h10)
        md.append(f"| **{m_pp:.1f} pp** | {n08_u} / {n08_h} | {n15_u} / {n15_h} | {n20_u} / {n20_h} | {n15_h * 15:,} runs |")
    md.append("")
    md.append("**Up-front decision:** Proving a tight `5.0 pp` non-inferiority margin on resolve rate requires **`N = 214` to `533` issues (`3,210`–`7,995` agent runs)** under Holm correction—exceeding both our API budget and the first-week-of-January SIGIR cutoff. Rather than underpowering a bogus non-inferiority claim or dropping `S = 3` seeds, we **keep `S = 3` seeds at `N_main = 45`**, make **Uncached Input Tokens** and **Cold-to-Patch Wall-Clock Latency** the confirmatory Holm-controlled endpoints, and **explicitly re-label Resolve Rate as descriptive** (with 95% paired bootstrap CIs and the safety guardrail in Section 4).")
    md.append("")
    md.append("### 5.2 Minimum Detectable Differences (80% Power, `S = 3`, Initial Assumed `rho = 0.25`)")
    md.append("")
    md.append("| Endpoint (Single-Seed Dispersion) | `N=36` (Unadj / Holm `m=10`) | **`N=45` Planned** (Unadj / Holm `m=10`) | `N=60` (Unadj / Holm `m=10`) |")
    md.append("| --- | ---: | ---: | ---: |")
    for lbl, sd1 in [
        ("Uncached Input (`CV1=0.472`)", cv1_unc),
        ("Total Input (`CV1=0.551`)", cv1_tot),
        ("Cold-to-Patch Wall-Clock (`CV1=0.438`)", cv1_sec),
        ("Resolve Rate — Descriptive (`p_disc=0.08`)", math.sqrt(0.08)),
        ("Resolve Rate — Descriptive (`p_disc=0.15`)", math.sqrt(0.15)),
        ("Resolve Rate — Descriptive (`p_disc=0.20`)", math.sqrt(0.20)),
    ]:
        md.append(
            f"| {lbl} | {mdd(sd1, 36, z_u):.1f}% / {mdd(sd1, 36, z_h10):.1f}% | "
            f"**{mdd(sd1, 45, z_u):.1f}% / {mdd(sd1, 45, z_h10):.1f}%** | "
            f"{mdd(sd1, 60, z_u):.1f}% / {mdd(sd1, 60, z_h10):.1f}% |"
        )
    md.append("")
    md.append("At **`N_main = 45, S = 3`**, under the confirmatory single-family Holm threshold (`m = 10`), 80%-power MDD is **`18.2%` for uncached input** and **`16.8%` for wall-clock latency** (under assumed `rho = 0.25`; if `rho = 0.50`, `S = 3` variance reduction shrinks from `0.707x` to `0.816x`, raising MDDs by `1.15x`). Meanwhile, the smallest detectable resolve-rate difference at `N = 45, S = 3` is **`8.4–11.4 pp` (unadjusted)** or **`10.9–14.9 pp` (Holm `m = 10`)**, confirming why resolve rate must stay descriptive. Both `CV_1` and within-issue seed correlation `rho` will be estimated directly from Phase 3 (`N_pilot = 9, S = 3`) to update this power table before Phase 4 approval.")
    md.append("")

    md.append("## 6. Stratified Issue Sampling & Cold-Checkout / Blob-SHA Cache Protocol")
    md.append("")
    md.append("### 6.1 Frozen Stratified Sample (`docs/e2e/sampled_issues.json`)")
    md.append(f"- **Pool:** All `407` SWE-bench Verified OOD issues (`12` repositories, `0` overlap with SWE-bench Lite, `0` overlap with Phase 1).")
    md.append(f"- **Stratification grid:** `3` query-identifier density bins (`n_code_repo` in `<=2`, `3–5`, `>=6`) $\\times$ `3` repository-size bins (`<1,500`, `1,500–3,500`, `>3,500` chunks) = `9` balanced cells.")
    md.append(f"- **Disjoint split (seed `42`, repo-balanced within each cell):** **`N_pilot = 9`** (`1`/cell across `{len(pilot_repos)}` repos) + **`N_main = 45`** (`5`/cell across `{len(main_repos)}` repos). Across the `45` main issues, mean repo size is **`{main_tot_ch.mean():,.0f}` chunks** (median `{np.median(main_tot_ch):,.0f}`) vs. **`{main_k20_ch.mean():,.0f}` chunks** at `Lazy-K20` (median `{np.median(main_k20_ch):,.0f}`), implying ~`{main_tot_ch.mean()/73:.1f} s` mean cold full-index GPU time vs. ~`{main_k20_ch.mean()/73:.1f} s` `Lazy-K20` time at `73 ch/s`.")
    md.append("")
    md.append("| `n_code_repo` Bin | `small (<1500 ch)` (Pool / Pilot / Main) | `med (1500-3500 ch)` (Pool / Pilot / Main) | `large (>3500 ch)` (Pool / Pilot / Main) |")
    md.append("| --- | ---: | ---: | ---: |")
    for nb in ncr_order:
        cells = []
        for sb in size_order:
            p_cnt = len(by_cell[(nb, sb)])
            cells.append(f"{p_cnt} / {N_PILOT_PER_CELL} / {N_MAIN_PER_CELL}")
        md.append(f"| `{nb}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    md.append("")
    md.append(f"- **Main sample repository spread (`N = 45`):** " + ", ".join(f"`{r}` ({c})" for r, c in main_repos.most_common()) + ".")
    md.append("")
    md.append("### 6.2 Cold-Checkout Protocol & Shared Blob-SHA Cache Variant")
    md.append("- **Primary protocol (Cold Checkout):** For every `(issue, arm)` measurement, extract a fresh single-commit worktree via `git archive <base_commit>` into an empty temporary directory with empty `.cleave/` and empty GPU embedding cache, and enforce GPU thermal baseline $T_0 \\le 72^\\circ\\text{C}$ before timing `A2` and `A4` back-to-back. No git history, future commits, reflogs, or remote branches exist in the workspace.")
    md.append("- **Explicit Git Blob Cache Policy:** In the primary cold protocol, **no** cross-commit git blob or embedding cache is shared (each checkout is cold, modeling ephemeral CI/cloud worktrees or first-time checkouts).")
    md.append("- **Shared Blob-SHA Embedding Cache Variant (`A2-BlobCache` vs. `A4-BlobCache`):** To directly test whether the ephemeral-checkout latency argument survives persistent multi-worktree hosts sharing a content-addressed embedding store keyed by `(rel_path, git_blob_sha)`, we run an auxiliary deterministic timing sweep over all `45` main issues ordered chronologically per repository with a persistent shared `(rel_path, git_blob_sha)` embedding cache (empty at the first commit of each repo, warm on subsequent commits of the same repo). Because content-addressed blob caching produces **bit-for-bit identical embeddings and ranked top-5 file lists** to cold `A2` and `A4`, it requires zero extra LLM API calls and directly reports both **(a)** cold checkout latency and **(b)** warm shared-blob-cache amortized latency.")
    md.append("")

    md.append("## 7. Cost Budget, Timeline, and Hard Abort Criteria")
    md.append("")
    md.append("### 7.1 Estimated Budget & Schedule (SIGIR Abstract Deadline: Jan 14; Hard Cutoff: Jan 5)")
    md.append("| Phase | Scope | Max Live Agent Runs | Est. Cost (`$0.20–$0.35/run`) | Est. Wall Time (`2x`–`3x` parallel) | Target Completion |")
    md.append("| --- | --- | ---: | ---: | ---: | --- |")
    md.append("| **Phase 3 (Pilot)** | `9` issues $\\times 3$ seeds $\\times 5$ arms | `135` | `$27 – $47` | `~1.5 – 2.5 hrs` | Within 3 days of approval |")
    md.append("| **Phase 4 (Main)** | `45` issues $\\times 3$ seeds $\\times 5$ arms | `675` (fewer if `A4 == A2` prompt hash) | `$135 – $236` | `~8 – 12 hrs` | Before **Jan 5** hard cutoff |")
    md.append("| **Total** | `54` disjoint issues | `<= 810` | **`$162 – $283`** | `~10 – 15 hrs` | Hard stop **Jan 5** |")
    md.append("")
    md.append("*Note on cost & quota:* Phase 1 logged `cost_usd = null`, so `$0.20–$0.35/run` is a rough pre-pilot estimate calibrated directly from Phase 3's persisted `costUsdTicks / 1e10` before Phase 4 begins. Runs on a logged-in CLI also draw against provider plan quotas.")
    md.append("")
    md.append("### 7.2 Hard Stop & Abort Criteria")
    md.append("Execution stops immediately and escalates for approval if ANY of the following triggers:")
    md.append("1. **Prefix-hash mismatch:** `sha256(system_prompt)` or `sha256(prompt_prefix_through_marker)` differs across any two arms on any run.")
    md.append("2. **Ambiguous token accounting in Phase 3:** `streaming-json` turn sums disagree with `usage <session_id>`, or timed-out / max-turn runs fail to persist exact token counts, or Turn-2+ `cachedReadTokens` fail to confirm KV prefix caching on the shared prefix.")
    md.append("3. **Phase 3 harness & variance check (no noisy CV auto-abort):** Because `N_pilot = 9` estimates CV noisily (and Phase 1's single-seed completed CV was `0.472`), Phase 3 does **not** use a brittle CV abort threshold. Instead, Phase 3 halts unconditionally after the 9 pilot issues to report empirical within-issue seed correlation `rho`, empirical dispersion, turn-cap/timeout rates, and updated Phase 4 power for human approval.")
    md.append("4. **Cost, censoring, or quota overrun:** If Phase 3 mean cost exceeds `$0.50/run` (projecting Phase 4 `> $340`), or `> 10%` of pilot runs hit the `600 s` wall-clock cap or `--max-turns 40` cap, or provider quota throttling stalls throughput below `20 runs/hour`.")
    md.append("5. **Calendar cutoff (Jan 5):** If Phase 4 is not 100% completed, Docker-verified, and analyzed by the first week of January, **do NOT include partial agent results in the SIGIR submission**—the SIGIR paper stays the complete offline 857-issue study and the agent evaluation becomes a standalone follow-up paper.")
    md.append("")

    OUT_PREREG.write_text("\n".join(md) + "\n")
    print(f"Wrote {OUT_SAMPLE} ({len(pilot_issues)} pilot + {len(main_issues)} main = {len(pilot_issues)+len(main_issues)} issues)")
    print(f"Wrote {OUT_PREREG} ({len(md)} lines)")
    print(f"Main repos ({len(main_repos)}): {main_repos.most_common()}")
    print(f"Pilot repos ({len(pilot_repos)}): {pilot_repos.most_common()}")


if __name__ == "__main__":
    main()
