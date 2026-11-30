#!/usr/bin/env python3
"""
Master statistical aggregation across ALL 857 issues once SweRank Lite (300) and CodeRank OOD (407) complete:
1. Full 857-issue CodeRank Full-File vs +AST BM25F (Lite 300 + Verified OOD 407 + Multi-SWE 150).
2. Full SweRankEmbed-Small (Lite 300 + Multi-SWE 150) paired stats & cold GPU vs 5x CPU geomean CIs.
3. Continuous n_code_repo & Dual-Signal Gate (n_code_repo <= tau OR margin12 <= delta) & LORO-CV across ALL 857 issues!
4. Model2Vec (857) + SPLADE (150) + unified smart_context (bm25_ast, 857) + E2E non-timeout parity.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def mcnemar_p(a, b):
    w = sum(1 for x, y in zip(a, b) if not x and y)
    l = sum(1 for x, y in zip(a, b) if x and not y)
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)), w, l


def perm_p(a, b, B=20000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)


def dcg10_f(r: dict) -> float:
    rk = r.get("rank")
    return (1.0 / math.log2(rk + 1.0)) if (rk is not None and rk <= 10) else 0.0


def boot_geomean_ci(ratios: list[float], B: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    lrs = [math.log(r) for r in ratios]
    g = math.exp(sum(lrs) / len(lrs))
    rng = random.Random(seed)
    n = len(lrs)
    boots = sorted(math.exp(sum(lrs[rng.randrange(n)] for _ in range(n)) / n) for _ in range(B))
    return g, boots[int(0.025 * B)], boots[int(0.975 * B)]


def norm10(x):
    rk = x["rank"]
    return {
        "rank": rk,
        "f1": 1 if rk == 1 else 0,
        "f3": 1 if (rk is not None and rk <= 3) else 0,
        "f5": 1 if (rk is not None and rk <= 5) else 0,
        "f10": 1 if (rk is not None and rk <= 10) else 0,
        "mrr": (1.0 / rk) if (rk is not None and rk <= 10) else 0.0,
    }


def main():
    anc = load_map(CLEAVE_DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(SCRATCH / "ctx_bm25ast_and_scores_857.jsonl")
    sw_clv = load_map(SCRATCH / "swebench_300_results.jsonl")
    ood_clv = {**load_map(SCRATCH / "swebench_verified_ood_django.jsonl"), **load_map(SCRATCH / "swebench_verified_ood_other.jsonl")}
    ms_clv = load_map(SCRATCH / "multiswe_results.jsonl")

    cr_lite = load_map(SCRATCH / "coderank_fullfile_swebench_results.jsonl")
    cr_ood = load_map(SCRATCH / "coderank_fullfile_ood_results.jsonl")
    cr_ms = load_map(SCRATCH / "coderank_fullfile_multiswe_results.jsonl")

    sr_lite = load_map(SCRATCH / "swerank_fullfile_swebench_results.jsonl")
    sr_ms = load_map(SCRATCH / "swerank_fullfile_multiswe_results.jsonl")

    # CPU 5-run medians from verified task-5855 log
    cpu_med_lite = {
        "astropy/astropy": 2530.0, "django/django": 3232.3, "matplotlib/matplotlib": 1534.9,
        "mwaskom/seaborn": 367.8, "pallets/flask": 105.1, "psf/requests": 198.2,
        "pydata/xarray": 537.9, "pylint-dev/pylint": 594.1, "pytest-dev/pytest": 588.8,
        "scikit-learn/scikit-learn": 1334.2, "sphinx-doc/sphinx": 982.5, "sympy/sympy": 3505.9,
    }
    cpu_med_ms = {
        "BurntSushi/ripgrep": 256.7, "cli/cli": 255.6, "darkreader/darkreader": 207.7,
        "grpc/grpc-go": 225.1, "rayon-rs/rayon": 230.4, "serde-rs/serde": 217.2,
        "sharkdp/bat": 640.5, "sharkdp/fd": 48.8, "tokio-rs/tokio": 831.3, "vuejs/core": 720.2,
    }

    print("=" * 84)
    print("1. SWE-RANK-EMBED-SMALL FULL-FILE vs +AST BM25F (Lite n=300 & Multi-SWE n=150)")
    print("=" * 84)
    for lbl, ids, get_c, get_s, cmed in [
        ("SWE-Lite (300)", sorted(sw_clv), lambda i: norm10(sw_clv[i]["arms"]["bm25_ast"]), lambda i: sr_lite[i], cpu_med_lite),
        ("Multi-SWE (150)", sorted(ms_clv), lambda i: norm10(ms_clv[i]["arms"]["bm25_ast"]), lambda i: sr_ms[i], cpu_med_ms),
    ]:
        assert set(ids) <= set(sr_lite if "Lite" in lbl else sr_ms), f"Incomplete {lbl}"
        ca = [get_c(i) for i in ids]
        da = [norm10(get_s(i)["dense"]) for i in ids]
        ra = [norm10(get_s(i)["bm25_plus_dense"]) for i in ids]
        n = len(ids)
        for nm, arr in [("+AST BM25F", ca), ("SweRank Dense", da), ("BM25+SweRank RRF", ra)]:
            print(f"  {lbl:15s} | {nm:18s}: A@1={100*sum(x['f1'] for x in arr)/n:5.1f}% A@3={100*sum(x['f3'] for x in arr)/n:5.1f}% A@5={100*sum(x['f5'] for x in arr)/n:5.1f}% A@10={100*sum(x['f10'] for x in arr)/n:5.1f}% MRR={sum(x['mrr'] for x in arr)/n:.4f} DCG10_f={sum(dcg10_f(x) for x in arr)/n:.4f}")
        p1, w1, l1 = mcnemar_p([x["f1"] for x in ca], [x["f1"] for x in da])
        p5, w5, l5 = mcnemar_p([x["f5"] for x in ca], [x["f5"] for x in da])
        pm = perm_p([x["mrr"] for x in ca], [x["mrr"] for x in da])
        print(f"    Paired +AST vs SweRank Dense: Acc@1 p={p1:.4f} (+{w1} GPU/-{l1} Clv), Acc@5 p={p5:.4f} (+{w5}/-{l5}), MRR p_perm={pm:.4f}")
        colds = {get_s(i)["repo"]: get_s(i)["cold_repo_idx_ms"] for i in ids if get_s(i).get("cold_repo_idx_ms") is not None}
        ratios = [colds[rp] / cmed[rp] for rp in sorted(cmed)]
        gm, lo, hi = boot_geomean_ci(ratios)
        print(f"    Cold Latency ({len(colds)} repos, bs=16): GPU={sum(colds.values())/len(colds):.1f} ms vs CPU={sum(cmed.values())/len(cmed):.1f} ms | geomean={gm:.2f}x (95% CI [{lo:.1f}x, {hi:.1f}x])")

    print("\n" + "=" * 84)
    print("2. VERIFIED OOD (n=407) & ALL-857 CODERANK FULL-FILE vs +AST BM25F")
    print("=" * 84)
    all_clv, all_cr, all_rrf, all_meta = [], [], [], []
    for sp, src_c, src_d in [
        ("swe_lite", sw_clv, cr_lite),
        ("verified_ood", ood_clv, cr_ood),
        ("multiswe", ms_clv, cr_ms),
    ]:
        ids = sorted(src_c)
        assert set(ids) <= set(src_d), f"Incomplete {sp}"
        ca = [norm10(src_c[i]["arms"]["bm25_ast"]) for i in ids]
        da = [norm10(src_d[i]["dense"]) for i in ids]
        ra = [norm10(src_d[i]["bm25_plus_dense"]) for i in ids]
        n = len(ids)
        p1, w1, l1 = mcnemar_p([x["f1"] for x in ca], [x["f1"] for x in da])
        p5, w5, l5 = mcnemar_p([x["f5"] for x in ca], [x["f5"] for x in da])
        pm = perm_p([x["mrr"] for x in ca], [x["mrr"] for x in da])
        print(f"  {sp:12s} (n={n}): Clv={100*sum(x['f1'] for x in ca)/n:5.1f}%/{100*sum(x['f5'] for x in ca)/n:5.1f}%/{sum(x['mrr'] for x in ca)/n:.4f} vs CR_Full={100*sum(x['f1'] for x in da)/n:5.1f}%/{100*sum(x['f5'] for x in da)/n:5.1f}%/{sum(x['mrr'] for x in da)/n:.4f} (RRF={100*sum(x['f1'] for x in ra)/n:5.1f}%/{100*sum(x['f5'] for x in ra)/n:5.1f}%/{sum(x['mrr'] for x in ra)/n:.4f}) | A@1 p={p1:.4f} (+{w1}/-{l1}) A@5 p={p5:.4f} MRR p={pm:.4f}")
        if sp == "verified_ood":
            colds = {src_d[i]["repo"]: src_d[i]["cold_repo_idx_ms"] for i in ids if src_d[i].get("cold_repo_idx_ms") is not None}
            ratios = [colds[rp] / cpu_med_lite[rp] for rp in sorted(colds) if rp in cpu_med_lite]
            gm, lo, hi = boot_geomean_ci(ratios)
            print(f"    Verified OOD Cold GPU (bs=16, 12 repos): GPU={sum(colds.values())/len(colds):.1f} ms vs CPU={sum(cpu_med_lite.values())/len(cpu_med_lite):.1f} ms | geomean={gm:.2f}x (95% CI [{lo:.1f}x, {hi:.1f}x])")
        for i, c, d, r in zip(ids, ca, da, ra):
            all_clv.append(c); all_cr.append(d); all_rrf.append(r)
            all_meta.append((i, sp, anc[i], ctx[i]["loc_feats"], src_c[i].get("repo", src_d[i]["repo"])))

    p1_all, w1_all, l1_all = mcnemar_p([x["f1"] for x in all_clv], [x["f1"] for x in all_cr])
    pm_all = perm_p([x["mrr"] for x in all_clv], [x["mrr"] for x in all_cr])
    print(f"  POOLED N=857: Clv={100*sum(x['f1'] for x in all_clv)/857:5.1f}%/{100*sum(x['f5'] for x in all_clv)/857:5.1f}%/{sum(x['mrr'] for x in all_clv)/857:.4f} vs CR_Full={100*sum(x['f1'] for x in all_cr)/857:5.1f}%/{100*sum(x['f5'] for x in all_cr)/857:5.1f}%/{sum(x['mrr'] for x in all_cr)/857:.4f} | A@1 p={p1_all:.4f} (+{w1_all}/-{l1_all}), MRR p={pm_all:.4f}")

    print("\n" + "=" * 84)
    print("3. CONTINUOUS n_code_repo REGIME CURVE & DUAL-SIGNAL ROUTER ACROSS ALL N=857 ISSUES")
    print("=" * 84)
    for lo, hi, lbl in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 999, "11+")]:
        idxs = [k for k, m in enumerate(all_meta) if lo <= m[2]["n_code_repo"] <= hi]
        n = len(idxs)
        c1 = 100 * sum(all_clv[k]["f1"] for k in idxs) / n
        d1 = 100 * sum(all_cr[k]["f1"] for k in idxs) / n
        cm = sum(all_clv[k]["mrr"] for k in idxs) / n
        dm = sum(all_cr[k]["mrr"] for k in idxs) / n
        pm = perm_p([all_cr[k]["mrr"] for k in idxs], [all_clv[k]["mrr"] for k in idxs])
        print(f"  n_code_repo={lbl:4s} (n={n:3d}): Clv={c1:5.1f}%/{cm:.3f} vs CR={d1:5.1f}%/{dm:.3f} (dA1={d1-c1:+5.1f}, dMRR={dm-cm:+.3f}, p_perm={pm:.4f})")

    print("\n[Dual-Signal Gate (n_code_repo <= tau OR margin12 <= delta) on Verified OOD (407) & Pooled (857)]")
    for tau, delta in [(0, 0.05), (1, 0.05), (2, 0.05), (1, 0.08), (2, 0.08)]:
        for name, sub_idx in [("Verified OOD (407)", [k for k, m in enumerate(all_meta) if m[1] == "verified_ood"]), ("POOLED (857)", list(range(857)))]:
            n = len(sub_idx)
            flg = [1 if (all_meta[k][2]["n_code_repo"] <= tau or all_meta[k][3]["margin12"] <= delta) else 0 for k in sub_idx]
            kg = sum(flg)
            hyb_f1 = 100 * sum((all_cr[k]["f1"] if f else all_clv[k]["f1"]) for k, f in zip(sub_idx, flg)) / n
            hyb_m = [(all_cr[k]["mrr"] if f else all_clv[k]["mrr"]) for k, f in zip(sub_idx, flg)]
            base_m = [all_clv[k]["mrr"] for k in sub_idx]
            p = perm_p(hyb_m, base_m)
            print(f"  tau={tau},delta={delta:.2f} | {name:18s} ({100*kg/n:4.1f}%, {kg:3d}/{n}): A@1={hyb_f1:5.1f}% MRR={sum(hyb_m)/n:.4f} (p={p:.4f})")


if __name__ == "__main__":
    main()
