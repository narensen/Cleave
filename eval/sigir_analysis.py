#!/usr/bin/env python3
"""
Standalone reproducibility script for:
  "Cleave: Ranking-Slicing Decoupling for Zero-GPU Agentic Code Retrieval"

Loads all pre-saved benchmark logs from `data/` and reproduces:
  1. 857-issue retrieval evaluation (SWE-bench Lite n=300, Verified OOD n=407, Multi-SWE n=150)
     plus uncapped CodeRankEmbed Full-File (<=512 KB, 29.98 s GPU vs 3.38 s CPU) parity check.
  2. Identifier-Present (n=748, 87.3%) vs. Identifier-Absent (n=109, 12.7%) bucket split.
  3. Continuous-metric significance (MRR & First-Hit DCG@10) via two-sided Paired Permutation
     (B=20,000), Wilcoxon Signed-Rank, Exact McNemar, and Holm-Bonferroni correction.
  4. 78-run (N=26 x 3 arms) E2E Docker evaluation (baseline, cleave_slim, cleave_verbose),
     Effective Billed Input Equivalents (Eff@0.10x, Eff@0.25x), & 10,000-resample 95% CIs.
"""
import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))


def mcnemar_exact(a: list[int], b: list[int]) -> tuple[float, int, int]:
    w = sum(1 for x, y in zip(a, b) if not x and y)
    l = sum(1 for x, y in zip(a, b) if x and not y)
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return p, w, l


def paired_perm_p(va: list[float], vb: list[float], n_perm: int = 20000, seed: int = 42) -> float:
    diffs = [b - a for a, b in zip(va, vb) if abs(b - a) > 1e-12]
    if not diffs:
        return 1.0
    obs = abs(sum(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1.0) / (n_perm + 1.0)


def wilcoxon_p(va: list[float], vb: list[float]) -> float:
    diffs = [b - a for a, b in zip(va, vb) if abs(b - a) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    pairs = sorted((abs(d), 1 if d > 0 else -1) for d in diffs)
    ranks = [0.0] * n
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_adj += t * (t * t - 1)
        i = j
    w_plus = sum(r for r, (_, sgn) in zip(ranks, pairs) if sgn > 0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
    if var <= 0:
        return 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def boot_ci(va: list[float], vb: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    rng = random.Random(seed)
    n = len(va)
    diffs = [b - a for a, b in zip(va, vb)]
    obs = sum(diffs) / n
    sa = sum(va)
    pct = 100.0 * (sum(vb) - sa) / sa if sa else 0.0
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return pct, obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def dcg10_first(arm_dict: dict) -> float:
    r = arm_dict.get("rank")
    if r is None or r > 10:
        return 0.0
    return 1.0 / math.log2(r + 1.0)


def load_jsonl_map(filename: str) -> dict[str, dict]:
    p = DATA_DIR / filename
    return {
        r["instance_id"]: r
        for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())
    }


def main():
    ap = argparse.ArgumentParser(description="Reproduce Cleave SIGIR benchmark statistics from data/")
    ap.parse_args()

    sw_rows = load_jsonl_map("swebench_300_results.jsonl")
    sw_cr = load_jsonl_map("coderank_swebench_results.jsonl")
    sw_full = load_jsonl_map("coderank_fullfile_swebench_results.jsonl")
    sw_qw = load_jsonl_map("qwen3_swebench_results.jsonl")
    sw_jn = load_jsonl_map("dense_swebench_results.jsonl")

    vo_rows = {}
    for fn in ("swebench_verified_ood_django.jsonl", "swebench_verified_ood_other.jsonl"):
        vo_rows.update(load_jsonl_map(fn))
    for fn in ("swebench_verified_ood_loo_django.jsonl", "swebench_verified_ood_loo_other.jsonl"):
        for iid, r in load_jsonl_map(fn).items():
            vo_rows[iid]["arms"].update(r["arms"])

    ms_rows = load_jsonl_map("multiswe_results.jsonl")
    ms_cr = load_jsonl_map("coderank_multiswe_results.jsonl")
    ms_qw = load_jsonl_map("qwen3_multiswe_results.jsonl")
    ms_jn = load_jsonl_map("dense_multiswe_results.jsonl")

    id_split = load_jsonl_map("id_split_857.jsonl")

    all_items = []
    for iid in sorted(sw_rows):
        meta = id_split[iid]
        all_items.append({
            "split": "swe_lite", "iid": iid, "repo": meta["repo"], "lang": "python",
            "id_present": bool(meta["id_present"]), "row": sw_rows[iid],
            "cr": sw_cr[iid], "cr_full": sw_full[iid], "qw": sw_qw[iid], "jn": sw_jn[iid],
        })
    for iid in sorted(vo_rows):
        meta = id_split[iid]
        all_items.append({
            "split": "verified_ood", "iid": iid, "repo": meta["repo"], "lang": "python",
            "id_present": bool(meta["id_present"]), "row": vo_rows[iid],
        })
    for iid in sorted(ms_rows):
        meta = id_split[iid]
        all_items.append({
            "split": "multiswe", "iid": iid, "repo": meta["repo"], "lang": ms_rows[iid]["lang"],
            "id_present": bool(meta["id_present"]), "row": ms_rows[iid],
            "cr": ms_cr[iid], "qw": ms_qw[iid], "jn": ms_jn[iid],
        })

    n_all = len(all_items)
    n_pres = sum(1 for x in all_items if x["id_present"])
    n_abs = n_all - n_pres
    print(f"Loaded {n_all} issues (ID-Present: {n_pres} [{100*n_pres/n_all:.1f}%], ID-Absent: {n_abs} [{100*n_abs/n_all:.1f}%])")

    # 1. Identifier-Present vs Identifier-Absent Breakdown
    print("\n" + "=" * 80)
    print("1. IDENTIFIER-PRESENT vs. IDENTIFIER-ABSENT BUCKETS (N=857)")
    print("=" * 80)

    def summarize_bucket(items: list[dict], label: str, has_dense: bool, has_cr_full: bool = False):
        if not items:
            return
        n = len(items)
        def stat(arr):
            return f"Acc@1={100*sum(a['f1'] for a in arr)/n:5.1f}% Acc@5={100*sum(a['f5'] for a in arr)/n:5.1f}% MRR={sum(a['mrr'] for a in arr)/n:.3f}"
        print(f"  {label:38s} (n={n:3d}):")
        print(f"    BM25 (src-only)        : {stat([x['row']['arms']['bm25_src'] for x in items])}")
        print(f"    Cleave (+AST BM25F)    : {stat([x['row']['arms']['bm25_ast'] for x in items])}")
        print(f"    Cleave (Full\\3-gram)   : {stat([x['row']['arms']['no_trigram'] for x in items])}")
        print(f"    Cleave Full            : {stat([x['row']['arms']['full'] for x in items])}")
        if has_dense:
            print(f"    CodeRank (6.4K cap)    : {stat([x['cr']['dense'] for x in items])}")
            print(f"    BM25 + CodeRank RRF    : {stat([x['cr']['bm25_plus_dense'] for x in items])}")
            print(f"    Qwen3-0.6B (6.4K cap)  : {stat([x['qw']['dense'] for x in items])}")
            print(f"    jina-code (6.4K cap)   : {stat([x['jn']['dense'] for x in items])}")
        if has_cr_full:
            print(f"    CodeRank Full-File     : {stat([x['cr_full']['dense'] for x in items])}")
            print(f"    BM25+CodeRank Full RRF : {stat([x['cr_full']['bm25_plus_dense'] for x in items])}")

    for split_lbl, filt, hd, hfull in [
        ("SWE-bench Lite (n=300, Python)", lambda x: x["split"] == "swe_lite", True, True),
        ("SWE-bench Verified OOD (n=407, Python)", lambda x: x["split"] == "verified_ood", False, False),
        ("Multi-SWE-bench (n=150, TS/Rust/Go)", lambda x: x["split"] == "multiswe", True, False),
        ("ALL 857 Issues (4 Languages)", lambda x: True, False, False),
    ]:
        sub = [x for x in all_items if filt(x)]
        print(f"\n[{split_lbl}]")
        for flag, blbl in [(True, "Identifier-Present"), (False, "Identifier-Absent (Prose-Only)")]:
            summarize_bucket([x for x in sub if x["id_present"] == flag], blbl, hd, hfull)

    # 2. Continuous-Metric Significance + Holm-Bonferroni
    print("\n" + "=" * 80)
    print("2. CONTINUOUS SIGNIFICANCE (MRR & First-Hit DCG@10) + HOLM-BONFERRONI")
    print("=" * 80)

    def run_sig_family(items: list[dict], ref_fn, comp_specs: list[tuple[str, callable]], family_name: str):
        print(f"\n[{family_name}, n={len(items)}]")
        ref_objs = [ref_fn(x) for x in items]
        ref_f1 = [o["f1"] for o in ref_objs]
        ref_f5 = [o["f5"] for o in ref_objs]
        ref_mrr = [o["mrr"] for o in ref_objs]
        ref_dcg = [dcg10_first(o) for o in ref_objs]

        raw_rows = []
        for cname, cfn in comp_specs:
            cobjs = [cfn(x) for x in items]
            cf1 = [o["f1"] for o in cobjs]
            cf5 = [o["f5"] for o in cobjs]
            cmrr = [o["mrr"] for o in cobjs]
            cdcg = [dcg10_first(o) for o in cobjs]
            pf1, _, _ = mcnemar_exact(ref_f1, cf1)
            pf5, _, _ = mcnemar_exact(ref_f5, cf5)
            pm_p = paired_perm_p(ref_mrr, cmrr)
            pm_w = wilcoxon_p(ref_mrr, cmrr)
            pn_p = paired_perm_p(ref_dcg, cdcg)
            raw_rows.append((
                cname,
                100 * sum(cf1) / len(items), 100 * sum(cf5) / len(items),
                sum(cmrr) / len(items), sum(cdcg) / len(items),
                pf1, pf5, pm_p, pm_w, pn_p,
            ))

        hf1 = holm_bonferroni([r[5] for r in raw_rows])
        hf5 = holm_bonferroni([r[6] for r in raw_rows])
        hmrr = holm_bonferroni([r[7] for r in raw_rows])
        hdcg = holm_bonferroni([r[9] for r in raw_rows])

        print(f"  Ref mean MRR={sum(ref_mrr)/len(items):.4f}, DCG@10_first={sum(ref_dcg)/len(items):.4f}, Acc@1={100*sum(ref_f1)/len(items):.1f}%, Acc@5={100*sum(ref_f5)/len(items):.1f}%")
        for i, (cname, a1, a5, mrr, dcg, pf1, pf5, pm_p, pm_w, pn_p) in enumerate(raw_rows):
            print(
                f"  {cname:24s} | Acc@1={a1:5.1f}%(p={pf1:.4f},H={hf1[i]:.4f}) "
                f"| Acc@5={a5:5.1f}%(p={pf5:.4f},H={hf5[i]:.4f}) "
                f"| MRR={mrr:.4f}(perm={pm_p:.4f},H={hmrr[i]:.4f},wil={pm_w:.4f}) "
                f"| DCG@10_first={dcg:.4f}(perm={pn_p:.4f},H={hdcg[i]:.4f})"
            )

    sw_items = [x for x in all_items if x["split"] == "swe_lite"]
    vo_items = [x for x in all_items if x["split"] == "verified_ood"]
    ms_items = [x for x in all_items if x["split"] == "multiswe"]

    ab_specs = [(k, (lambda key: (lambda x: x["row"]["arms"][key]))(k)) for k in ("bm25_internal", "bm25_ast", "bm25_ast_anchors", "no_anchors", "no_trigram", "no_graph", "full")]
    run_sig_family(sw_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "SWE-L Ablations vs BM25(src)")
    run_sig_family(vo_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "Verified OOD Ablations vs BM25(src)")
    run_sig_family(ms_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "Multi-SWE Ablations vs BM25(src)")

    neural_sw_specs = [
        ("CodeRank (6.4K cap)", lambda x: x["cr"]["dense"]),
        ("BM25+CodeRank (6.4K)", lambda x: x["cr"]["bm25_plus_dense"]),
        ("Qwen3-0.6B (6.4K)", lambda x: x["qw"]["dense"]),
        ("BM25+Qwen3 (6.4K)", lambda x: x["qw"]["bm25_plus_dense"]),
        ("BM25+jina (6.4K)", lambda x: x["jn"]["bm25_plus_dense"]),
        ("CodeRank Full-File", lambda x: x["cr_full"]["dense"]),
        ("BM25+CodeRank Full RRF", lambda x: x["cr_full"]["bm25_plus_dense"]),
    ]
    run_sig_family(sw_items, lambda x: x["row"]["arms"]["full"], neural_sw_specs, "SWE-L: Cleave Full vs 7 Neural Baselines")

    # 3. CodeRankEmbed Full-File cold GPU index latency
    cold_vals = [r["cold_repo_idx_ms"] for r in sw_full.values() if r.get("cold_repo_idx_ms") is not None]
    print(f"\n  CodeRank Full-File (<=512KB) Cold GPU Index: avg={sum(cold_vals)/len(cold_vals):.1f} ms across {len(cold_vals)} repos (max={max(cold_vals):.1f} ms)")

    # 4. 78-Run (N=26) E2E Analysis & Effective Billed Costs
    print("\n" + "=" * 80)
    print("3. 78-RUN E2E STRATIFIED & MCP SCHEMA EVALUATION (N=26 x 3 ARMS)")
    print("=" * 80)
    e2e_recs = [json.loads(l) for l in (DATA_DIR / "e2e_grok_stratified.jsonl").read_text().splitlines() if l.strip()]
    by_arm = defaultdict(dict)
    for r in e2e_recs:
        by_arm[r["arm"]][r["task_id"]] = r

    eff10 = lambda r: float(r["input_tokens"] + 0.10 * r["cache_read_tokens"])
    eff25 = lambda r: float(r["input_tokens"] + 0.25 * r["cache_read_tokens"])
    tot_raw = lambda r: float(r["input_tokens"] + r["cache_read_tokens"])

    common = sorted(set(by_arm["baseline"]) & set(by_arm["cleave_slim"]) & set(by_arm["cleave_verbose"]))
    for a, b, label in [
        ("cleave_verbose", "cleave_slim", "Verbose Schema -> Slim Schema"),
        ("baseline", "cleave_slim", "Vanilla CLI -> Cleave Slim"),
        ("baseline", "cleave_verbose", "Vanilla CLI -> Cleave Verbose"),
    ]:
        ra = [by_arm[a][k] for k in common]
        rb = [by_arm[b][k] for k in common]
        p_res, w_res, l_res = mcnemar_exact([int(x["resolved"]) for x in ra], [int(x["resolved"]) for x in rb])
        tok_pairs = [(x, y) for x, y in zip(ra, rb) if x["input_tokens"] > 0 and y["input_tokens"] > 0]
        ta, tb = zip(*tok_pairs)
        print(f"\n[{label} | n_all={len(common)}, n_tok={len(tok_pairs)}]")
        print(f"  Resolved : {sum(x['resolved'] for x in ra)}/{len(common)} -> {sum(x['resolved'] for x in rb)}/{len(common)} (+{w_res}/-{l_res}, McNemar p={p_res:.4f})")
        for mlbl, fn in [
            ("Total Raw In", tot_raw),
            ("Cached In", lambda r: float(r["cache_read_tokens"])),
            ("Uncached In", lambda r: float(r["input_tokens"])),
            ("Eff Billed@0.10x", eff10),
            ("Eff Billed@0.25x", eff25),
            ("Output Tokens", lambda r: float(r["output_tokens"])),
            ("Wall Secs", lambda r: float(r["seconds"])),
        ]:
            va, vb = [fn(x) for x in ta], [fn(x) for x in tb]
            pct, diff, lo, hi = boot_ci(va, vb)
            print(f"  {mlbl:17s}: {sum(va)/len(ta):9.1f} -> {sum(vb)/len(tb):9.1f} ({pct:+6.1f}%, d={diff:+8.1f}, 95%CI [{lo:+.1f}, {hi:+.1f}])")


if __name__ == "__main__":
    main()
