#!/usr/bin/env python3
"""
Phase 1 Diagnostic (Log-Only, Zero API Spend)
Analyzes the 78-row stratified end-to-end agent probe (26 issues x 3 arms)
in docs/logs/e2e_agent_stratified.jsonl and writes docs/e2e/phase1_findings.md.

Uses relative repository paths only.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "docs" / "logs" / "e2e_agent_stratified.jsonl"
OUT_MD = ROOT / "docs" / "e2e" / "phase1_findings.md"

ARM_LABELS = {
    "baseline": "Baseline",
    "tm_flow_slim": "Graph-Slim",
    "tm_flow_verbose": "Graph-Verbose",
}


def paired_boot_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float, float, float]:
    """Return (mean_a, mean_b, pct_change, mean_diff, ci_lo, ci_hi) on B - A."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diffs = arr_b - arr_a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    sum_a = float(arr_a.sum())
    pct = 100.0 * (float(arr_b.sum()) - sum_a) / sum_a if sum_a else 0.0
    return (
        float(arr_a.mean()),
        float(arr_b.mean()),
        pct,
        float(diffs.mean()),
        float(np.percentile(boot_means, 2.5)),
        float(np.percentile(boot_means, 97.5)),
    )


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[float, int, int]:
    """Exact two-sided McNemar test; returns (p_val, b_wins, a_wins)."""
    w = sum(1 for x, y in zip(a, b) if (not x) and y)
    l = sum(1 for x, y in zip(a, b) if x and (not y))
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return p, w, l


def is_timeout(row: dict) -> bool:
    err = str(row.get("error") or "").lower()
    return ("timed out" in err) or (row.get("input_tokens", 0) == 0)


def main() -> None:
    rows = [json.loads(line) for line in LOG_PATH.read_text().splitlines() if line.strip()]
    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_arm[r["arm"]][r["task_id"]] = r

    tasks = sorted(by_arm["baseline"].keys())
    assert len(rows) == 78 and len(tasks) == 26, (len(rows), len(tasks))

    # Core paired resolve stats
    b_all = [by_arm["baseline"][t] for t in tasks]
    s_all = [by_arm["tm_flow_slim"][t] for t in tasks]
    v_all = [by_arm["tm_flow_verbose"][t] for t in tasks]

    p_bs, w_bs, l_bs = mcnemar_exact([x["resolved"] for x in b_all], [x["resolved"] for x in s_all])
    p_bv, w_bv, l_bv = mcnemar_exact([x["resolved"] for x in b_all], [x["resolved"] for x in v_all])
    p_vs, w_vs, l_vs = mcnemar_exact([x["resolved"] for x in v_all], [x["resolved"] for x in s_all])

    _, _, _, d_res_bs, lo_res_bs, hi_res_bs = paired_boot_ci(
        [100.0 if x["resolved"] else 0.0 for x in b_all],
        [100.0 if x["resolved"] else 0.0 for x in s_all],
    )
    # Newcombe-style exact Clopper-Pearson / Jeffreys note is complemented by exact paired bootstrap above

    # Paired completed subsets (neither arm timed out)
    comp_bs = [(by_arm["baseline"][t], by_arm["tm_flow_slim"][t]) for t in tasks if (not is_timeout(by_arm["baseline"][t])) and (not is_timeout(by_arm["tm_flow_slim"][t]))]
    comp_bv = [(by_arm["baseline"][t], by_arm["tm_flow_verbose"][t]) for t in tasks if (not is_timeout(by_arm["baseline"][t])) and (not is_timeout(by_arm["tm_flow_verbose"][t]))]
    comp_vs = [(by_arm["tm_flow_verbose"][t], by_arm["tm_flow_slim"][t]) for t in tasks if (not is_timeout(by_arm["tm_flow_verbose"][t])) and (not is_timeout(by_arm["tm_flow_slim"][t]))]

    # Decomposition on paired completed baseline vs slim (n=19)
    ca, cb = zip(*comp_bs)
    dtot = np.array([(b["input_tokens"] + b["cache_read_tokens"]) - (a["input_tokens"] + a["cache_read_tokens"]) for a, b in comp_bs], float)
    dunc = np.array([b["input_tokens"] - a["input_tokens"] for a, b in comp_bs], float)
    turn_eff_tot = np.array([
        (b["turns"] - a["turns"]) * 0.5 * ((a["input_tokens"] + a["cache_read_tokens"]) / a["turns"] + (b["input_tokens"] + b["cache_read_tokens"]) / b["turns"])
        for a, b in comp_bs
    ])
    ctx_eff_tot = np.array([
        0.5 * (a["turns"] + b["turns"]) * ((b["input_tokens"] + b["cache_read_tokens"]) / b["turns"] - (a["input_tokens"] + a["cache_read_tokens"]) / a["turns"])
        for a, b in comp_bs
    ])
    turn_eff_unc = np.array([
        (b["turns"] - a["turns"]) * 0.5 * (a["input_tokens"] / a["turns"] + b["input_tokens"] / b["turns"])
        for a, b in comp_bs
    ])
    ctx_eff_unc = np.array([
        0.5 * (a["turns"] + b["turns"]) * (b["input_tokens"] / b["turns"] - a["input_tokens"] / a["turns"])
        for a, b in comp_bs
    ])

    no_fe = [(a, b) for a, b in comp_bs if b["flow_errors"] == 0]
    has_fe = [(a, b) for a, b in comp_bs if b["flow_errors"] > 0]

    # Build markdown report
    lines: list[str] = []
    lines.append("# Phase 1 Diagnostic Findings: Stratified Agent Probe (`n = 26`, 78 Rows)")
    lines.append("")
    lines.append("Log-only diagnostic of `docs/logs/e2e_agent_stratified.jsonl` (zero API spend; regenerated by `docs/scripts/phase1_e2e_diagnostic.py`).")
    lines.append("Arms in the existing log are **Baseline** (`baseline`, native grep/read only, `0 B` MCP schema), **Graph-Slim** (`graph_slim`, `442 B` compact MCP schema), and **Graph-Verbose** (`graph_verbose`, `3,431 B` full MCP schema), all run with the same coding-agent model (`grok-4.7`) across 26 issues (`10` large Python, `8` small/medium Python, `8` polyglot Rust).")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"1. **Resolve-rate gap and statistical non-identifiability:** Baseline resolved **21/26 (80.8%)**, while both Graph-Slim and Graph-Verbose resolved **19/26 (73.1%)** (`+0/-2` vs. Baseline for both; exact two-sided McNemar $p = {p_bs:.4f}$; paired bootstrap $\\Delta = {d_res_bs:+.1f}\\text{{ pp}}$, 95% CI $[{lo_res_bs:+.1f}, {hi_res_bs:+.1f}]\\text{{ pp}}$). **Plainly: at $n = 26$, a 2-task gap cannot distinguish \"same\" ($0\\text{{ pp}}$) from \"meaningfully worse\" ($-19\\text{{ pp}}$).**")
    lines.append("2. **Why Graph-Slim lost 2 tasks vs. Baseline:** **100% of discordant losses (2/2) were 300 s hard-timeout truncations (`empty patch`), not mis-localization or bad edits.**")
    lines.append("   - `BurntSushi__ripgrep-2209`: Baseline finished in `278.3 s` (PASS); Graph-Slim timed out at `300.0 s` after 34 tool calls (`10` graph calls, `0` errors) before writing a patch (Graph-Verbose also timed out at `300.0 s`).")
    lines.append("   - `django__django-10914`: Baseline *also* hit the `300.0 s` timeout, but had already written its edit before SIGKILL so container tests passed; Graph-Slim hit `300.0 s` with an empty patch (`2` graph calls, `0` errors), whereas Graph-Verbose solved it cleanly in `141.0 s`.")
    lines.append("   - Across all **19 issues where neither Baseline nor Graph-Slim timed out**, resolve concordance was **100.0%** (`16/19` both pass, `3/19` both fail, `+0/-0` discordant).")
    lines.append("3. **Why the naive `-14.9%` uncached-token drop was largely a timeout-logging bug, and where real token savings actually came from:**")
    lines.append("   - Whenever a run hit the `300 s` timeout (`4` Baseline, `6` Graph-Slim, `4` Graph-Verbose; `14/78 = 17.9%` of runs), the harness discarded streaming usage and logged **`0` tokens and `turns = null`**—even on 4 timed-out runs that had already edited code and passed tests (`ripgrep-1367` Baseline, `django-10914` Baseline, `ripgrep-1642` Slim, `django-11019` Slim).")
    lines.append("   - Averaging over all 26 rows including zeros made uncached input appear to drop `-14.9%` (`68,933 -> 58,664`). On the **paired completed subset (`n = 19`)**, uncached input was nearly flat (**`-0.6%`**, `75,426 -> 74,973`, 95% CI `[-15.7k, +16.1k]`), while cache-read input fell **`-9.1%`** (`363.2k -> 330.2k`) and total input fell **`-7.6%`** (`438.6k -> 405.2k`, 95% CI `[-147.5k, +64.3k]`).")
    lines.append("   - **Exploratory attribution split (`n = 19`, hypothesis-generating only):** An exploratory Shapley/Oaxaca decomposition of $\\text{Total Input} = \\text{Turns} \\times (\\text{Total Input}/\\text{Turn})$ shows shorter per-turn context accounts for `-45,864` tokens (`137.4%` of the net `-33,383` delta) while extra turns offset `+12,481` tokens (`-37.4%`) (for uncached input: `-7,888` per-turn offset by `+7,435` turn-count inflation).")
    lines.append("   - **Post-hoc mechanistic split by tool errors (NOT a causal effect estimate):** The stripped `442 B` slim schema caused **`15` MCP tool-argument errors across `11/19` completed issues** (`0` in Graph-Verbose). Conditioning post-hoc on a post-treatment outcome (`flow_errors = 0`, `n = 8` vs. `flow_errors > 0`, `n = 11`) illustrates the mechanism—not an unbiased treatment effect: on the `n = 8` error-free runs, `Read+Grep` fell `-23.2%`, turns fell `-9.4%`, total input fell `-31.5%`, and wall-clock fell `-20.2%`, whereas on the `n = 11` error runs turns rose `+17.4%`, tool calls rose `+21.3%`, total input rose `+18.4%`, and wall-clock rose `+17.5%`. Because error status occurs after arm assignment, this subgroup figure must **not** be cited as an effect estimate.")
    lines.append("   - Conversely, restoring the `3,431 B` verbose schema eliminated tool errors (`0/26`) and cut `Read+Grep` calls `-20.3%` (`n = 20`), but inflated turns (`+16.3%`, `12.6 -> 14.7`) and total input (`+12.5%`, `440.9k -> 496.1k`) due to larger schema + `22.8 KB` reply bloat. This directly motivates **static post-marker pre-injection (zero extra MCP tools)** in Phase 2.")
    lines.append("")

    # Section 2: Per-arm summary & turn counts
    lines.append("## Per-Arm Summary & Turn Counts")
    lines.append("")
    lines.append("| Arm | Resolved (All 26) | Timeouts (`in=0`) | Completed `n` | Turns (Mean / Med / Range) | Read+Grep (All 26) | Graph Calls / Errors (All 26) | Uncached In (Completed) | Cache Read (Completed) | Total In (Completed) | Output (Completed) | Wall Secs (All 26 / Comp.) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm_key in ["baseline", "tm_flow_slim", "tm_flow_verbose"]:
        rs = [by_arm[arm_key][t] for t in tasks]
        comp = [x for x in rs if not is_timeout(x)]
        turns = [x["turns"] for x in comp]
        res_n = sum(x["resolved"] for x in rs)
        to_n = sum(is_timeout(x) for x in rs)
        rg = np.mean([x["read_calls"] + x["grep_calls"] for x in rs])
        fc = np.mean([x["flow_calls"] for x in rs])
        fe = np.mean([x["flow_errors"] for x in rs])
        u_in = np.mean([x["input_tokens"] for x in comp])
        cr = np.mean([x["cache_read_tokens"] for x in comp])
        tot = u_in + cr
        out_t = np.mean([x["output_tokens"] for x in comp])
        w_all = np.mean([x["seconds"] for x in rs])
        w_cmp = np.mean([x["seconds"] for x in comp])
        lines.append(
            f"| {ARM_LABELS[arm_key]} | {res_n}/26 ({100*res_n/26:.1f}%) | {to_n} | {len(comp)} | "
            f"{np.mean(turns):.2f} / {np.median(turns):.1f} / {min(turns)}–{max(turns)} | "
            f"{rg:.2f} | {fc:.2f} / {fe:.2f} | {u_in:,.0f} | {cr:,.0f} | {tot:,.0f} | {out_t:,.0f} | {w_all:.1f}s / {w_cmp:.1f}s |"
        )
    lines.append("")

    # Section 3: Paired comparisons on completed subsets
    lines.append("## Paired Comparisons (Completed Subsets, 10,000-Resample Paired Bootstrap CIs)")
    lines.append("")
    lines.append("| Comparison (`n`) | Metric | Arm A Mean | Arm B Mean | % Change | Mean $\\Delta$ (B - A) | 95% Paired Bootstrap CI |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for label, pairs in [
        (f"Baseline vs. Graph-Slim (`n={len(comp_bs)}`)", comp_bs),
        (f"Baseline vs. Graph-Verbose (`n={len(comp_bv)}`)", comp_bv),
        (f"Graph-Verbose vs. Graph-Slim (`n={len(comp_vs)}`)", comp_vs),
    ]:
        pa, pb = zip(*pairs)
        for mlbl, fn, fmt_s in [
            ("Turns", lambda x: float(x["turns"]), ".2f"),
            ("Read+Grep calls", lambda x: float(x["read_calls"] + x["grep_calls"]), ".2f"),
            ("Total tool calls", lambda x: float(x["tool_calls"]), ".2f"),
            ("Uncached input", lambda x: float(x["input_tokens"]), ",.0f"),
            ("Cache-read input", lambda x: float(x["cache_read_tokens"]), ",.0f"),
            ("Total input", lambda x: float(x["input_tokens"] + x["cache_read_tokens"]), ",.0f"),
            ("Total input / turn", lambda x: float(x["input_tokens"] + x["cache_read_tokens"]) / x["turns"], ",.0f"),
            ("Output tokens", lambda x: float(x["output_tokens"]), ",.0f"),
            ("Wall seconds", lambda x: float(x["seconds"]), ".1f"),
        ]:
            ma, mb, pct, d, lo, hi = paired_boot_ci([fn(x) for x in pa], [fn(x) for x in pb])
            lines.append(
                f"| {label} | {mlbl} | {format(ma, fmt_s)} | {format(mb, fmt_s)} | {pct:+.1f}% | {format(d, '+' + fmt_s)} | [{format(lo, '+' + fmt_s)}, {format(hi, '+' + fmt_s)}] |"
            )
    lines.append("")

    # Section 4: Exploratory token attribution breakdown
    lines.append("## Exploratory Token Attribution (`Baseline` vs. `Graph-Slim`, Paired Completed `n = 19`)")
    lines.append("")
    lines.append("*Caution:* Both the Shapley/Oaxaca decomposition and the `flow_errors` subgroup split below are **exploratory**; the subgroup split conditions on a post-treatment outcome (`flow_errors`) and explains a mechanism rather than estimating a causal arm effect.")
    lines.append("")
    lines.append(f"- **Exploratory Shapley/Oaxaca decomposition of Total Input ($\\Delta = {dtot.mean():+,.0f}$ tokens):**")
    lines.append(f"  - Per-turn context size component ($\\Delta(\\text{{Total In}}/\\text{{Turn}})$): **`{ctx_eff_tot.mean():+,.0f}` tokens** (`{100*ctx_eff_tot.mean()/dtot.mean():.1f}%` of net delta).")
    lines.append(f"  - Turn-count component ($\\Delta\\text{{Turns}}$): **`{turn_eff_tot.mean():+,.0f}` tokens** (`{100*turn_eff_tot.mean()/dtot.mean():.1f}%` of net delta — turn inflation eroded savings).")
    lines.append(f"- **Shapley/Oaxaca decomposition of Uncached Input ($\\Delta = {dunc.mean():+,.0f}$ tokens):**")
    lines.append(f"  - Per-turn uncached component: **`{ctx_eff_unc.mean():+,.0f}` tokens** saved.")
    lines.append(f"  - Turn-count component: **`{turn_eff_unc.mean():+,.0f}` tokens** added back.")
    lines.append("")
    lines.append("| Subgroup (`n`) | Turns (Base -> Slim) | Read+Grep (Base -> Slim) | Total Input (Base -> Slim, 95% CI) | Cache Read (Base -> Slim) | Wall Secs (Base -> Slim) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for slbl, sub in [(f"Error-free (`flow_errors = 0`, `n={len(no_fe)}`)", no_fe), (f"Schema error (`flow_errors > 0`, `n={len(has_fe)}`)", has_fe)]:
        sa, sb = zip(*sub)
        t_a, t_b, t_p, _, _, _ = paired_boot_ci([x["turns"] for x in sa], [x["turns"] for x in sb])
        rg_a, rg_b, rg_p, _, _, _ = paired_boot_ci([x["read_calls"] + x["grep_calls"] for x in sa], [x["read_calls"] + x["grep_calls"] for x in sb])
        ti_a, ti_b, ti_p, _, ti_lo, ti_hi = paired_boot_ci([x["input_tokens"] + x["cache_read_tokens"] for x in sa], [x["input_tokens"] + x["cache_read_tokens"] for x in sb])
        cr_a, cr_b, cr_p, _, _, _ = paired_boot_ci([x["cache_read_tokens"] for x in sa], [x["cache_read_tokens"] for x in sb])
        w_a, w_b, w_p, _, _, _ = paired_boot_ci([x["seconds"] for x in sa], [x["seconds"] for x in sb])
        lines.append(
            f"| {slbl} | {t_a:.1f} -> {t_b:.1f} ({t_p:+.1f}%) | {rg_a:.1f} -> {rg_b:.1f} ({rg_p:+.1f}%) | "
            f"{ti_a:,.0f} -> {ti_b:,.0f} ({ti_p:+.1f}%, [{ti_lo:+,.0f}, {ti_hi:+,.0f}]) | "
            f"{cr_a:,.0f} -> {cr_b:,.0f} ({cr_p:+.1f}%) | {w_a:.1f}s -> {w_b:.1f}s ({w_p:+.1f}%) |"
        )
    lines.append("")

    # Section 5: Per-issue paired outcomes table (all 26 issues)
    lines.append("## Per-Issue Paired Outcomes (`n = 26`)")
    lines.append("")
    lines.append("Status format: `PASS`/`FAIL`, followed by `(TO)` if hit 300 s timeout (`in=0`), turns `T`, total input `TI` (uncached+cached), `R+G` (`read+grep`), and `F/E` (`flow_calls/flow_errors`).")
    lines.append("")
    lines.append("| Issue | Stratum | Baseline | Graph-Slim | Graph-Verbose | Note |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for t in tasks:
        b, s, v = by_arm["baseline"][t], by_arm["tm_flow_slim"][t], by_arm["tm_flow_verbose"][t]
        def cell(x: dict, show_f: bool = False) -> str:
            st = "PASS" if x["resolved"] else "FAIL"
            to = " (TO)" if is_timeout(x) else ""
            tr = f"T={x['turns']}" if x["turns"] is not None else "T=NA"
            ti = f"{(x['input_tokens'] + x['cache_read_tokens'])/1e3:.0f}k" if not is_timeout(x) else "0*"
            rg = x["read_calls"] + x["grep_calls"]
            extra = f" F={x['flow_calls']}/{x['flow_errors']}" if show_f else ""
            return f"{st}{to} {x['seconds']:.0f}s {tr} TI={ti} RG={rg}{extra}"
        note = ""
        if t == "BurntSushi__ripgrep-2209":
            note = "**Slim & Verbose 300s timeout (empty patch)**"
        elif t == "django__django-10914":
            note = "**Baseline 300s TO (edited before kill); Slim 300s TO (empty)**"
        elif t == "django__django-11019":
            note = "Slim 300s TO (edited before kill); Verbose 300s TO (empty)"
        elif t == "django__django-11039":
            note = "**Verifier bug: test.patch/agent.patch collision on all 3 arms**"
        elif t in ("BurntSushi__ripgrep-1980", "psf__requests-3362"):
            note = "All 3 arms 300s timeout"
        elif t in ("psf__requests-2148", "psf__requests-2317"):
            note = "All 3 arms localized but failed test"
        elif is_timeout(b) or is_timeout(s) or is_timeout(v):
            note = "Timed out after edit (passed)"
        lines.append(f"| `{t}` | {b['stratum']} | {cell(b)} | {cell(s, True)} | {cell(v, True)} | {note} |")
    lines.append("")

    # Section 6: Harness bugs to fix before scaling
    lines.append("## Harness Bugs to Fix Before Scaling (Phase 2/3)")
    lines.append("")
    lines.append("1. **Timeout token-zeroing (CRITICAL):** When the subprocess timed out at `300 s`, the runner returned `Err` and zeroed `input_tokens`, `cache_read_tokens`, `output_tokens`, and `turns` (`14/78` rows). **Fix:** Run with a deterministic session UUID (`-s <uuid>`), parse streaming JSON per turn, and always read persisted session totals (`usage <session_id>`) in a `finally` block even on timeout or `--max-turns` stop.")
    lines.append("2. **Broken prefix identity & tool-schema confounding (CRITICAL):** The old runner attached an MCP server only on non-baseline arms (`0 B` vs. `442 B` vs. `3,431 B`) and prepended arm-specific instructions *before* `Task:\\n{prompt}`. **Fix:** Remove the MCP server entirely across all arms (`A0`–`A3`), pass an identical `--system-prompt-file`, identical `--tools`, and identical task prompt up to a fixed delimiter (`--- RETRIEVAL CONTEXT ---`), and log the SHA-256 hash of the pre-marker prefix on every run.")
    lines.append("3. **Verifier test-patch collision (`django__django-11039`, CRITICAL):** Applying `test.patch` followed by raw `agent.patch` failed whenever an agent also edited a test file (`3/3` arms failed on `django-11039` despite editing the gold source file). **Fix:** Filter `agent.patch` to exclude files touched by `test.patch` (or reset test files to `base_commit` before applying `test.patch`, matching standard SWE-bench evaluation).")
    lines.append("4. **Slim MCP schema argument errors (`15` errors in `11/19` completed runs):** Stripping parameter descriptions caused repeated tool-call retries that erased per-turn token savings. **Fix:** Eliminated structurally by delivering retrieved file lists / compact dependency context statically after the shared prefix marker instead of via an extra MCP tool.")
    lines.append("5. **Missing cost accounting (`cost_usd = null` on 78/78 rows):** **Fix:** Record raw provider `costUsdTicks` (converted via `ticks / 1e10`) plus derived USD cost from frozen per-token rates alongside raw `inputTokens`, `cachedReadTokens`, `cacheCreationTokens`, `outputTokens`, and `reasoningTokens`.")
    lines.append("6. **300 s timeout truncation without a turn cap (`17.9%` censored runs):** **Fix:** Enforce a fixed `--max-turns` cap (identical across arms) plus a `600 s` wall-clock safety timeout so runs complete cleanly rather than failing mid-edit on SIGKILL.")
    lines.append("7. **Hardcoded absolute paths & non-anonymous identifiers:** **Fix:** All Phase 2–4 scripts resolve paths strictly relative to repository root and use generic/anonymous git author and harness identifiers.")
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")
    print(f"Key check: Baseline 21/26 vs Slim 19/26 (+{w_bs}/-{l_bs}, p={p_bs:.4f}, d={d_res_bs:+.1f} pp [{lo_res_bs:+.1f}, {hi_res_bs:+.1f}])")
    print(f"Completed paired n={len(comp_bs)}: error-free n={len(no_fe)}, error>0 n={len(has_fe)}")


if __name__ == "__main__":
    main()
