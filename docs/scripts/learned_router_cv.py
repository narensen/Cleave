#!/usr/bin/env python3
"""
Leave-One-Repo-Out Cross-Validated (LORO-CV) Multi-Feature Router vs Zero-Parameter `n_code_repo <= tau`
and Margin-Only baselines, tracing the full Acc@1 / MRR vs Expected Cold Cost Pareto frontier.
"""
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_DATA = Path("/home/naren/projects/cleave/data")


def load_map(p: Path) -> dict[str, dict]:
    return {r["instance_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def perm_p(a: list[float], b: list[float], n_perm: int = 20000, seed: int = 42) -> float:
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    ge = sum(1 for _ in range(n_perm) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return (ge + 1) / (n_perm + 1)


def main():
    anc = load_map(CLEAVE_DATA / "non_oracle_anchors_857.jsonl")
    ctx_sc = load_map(SCRATCH / "ctx_bm25ast_and_scores_857.jsonl")
    sw_clv = load_map(SCRATCH / "swebench_300_results.jsonl")
    sw_cr = load_map(SCRATCH / "coderank_fullfile_swebench_results.jsonl")
    ms_clv = load_map(SCRATCH / "multiswe_results.jsonl")
    ms_cr = load_map(SCRATCH / "coderank_fullfile_multiswe_results.jsonl")
    ms_sr = load_map(SCRATCH / "swerank_fullfile_multiswe_results.jsonl")

    # Build unified records across n=450 (Lite 300 + Multi-SWE 150)
    rows = []
    for iid, a in sorted(anc.items()):
        sp = a["split"]
        if sp not in ("swe_lite", "multiswe"):
            continue
        clv = sw_clv[iid]["arms"]["bm25_ast"] if sp == "swe_lite" else ms_clv[iid]["arms"]["bm25_ast"]
        cr = sw_cr[iid] if sp == "swe_lite" else ms_cr[iid]
        lf = ctx_sc[iid]["loc_feats"]
        lang = a["lang"]
        repo = (sw_clv[iid]["repo"] if sp == "swe_lite" else ms_clv[iid]["repo"])
        rows.append({
            "iid": iid,
            "split": sp,
            "repo": repo,
            "lang": lang,
            "n_code_repo": a["n_code_repo"],
            "n_df5": a["n_df5"],
            "n_all": a["n_all"],
            "s1": lf["s1"],
            "margin12": lf["margin12"],
            "ratio21": lf["ratio21"],
            "s1_hits": lf["s1_hits"],
            "sum_hits10": lf["sum_hits10"],
            "entropy10": lf["entropy10"],
            "clv": clv,
            "den": cr["dense"],
            "rrf": cr["bm25_plus_dense"],
            "swerank": ms_sr[iid]["dense"] if sp == "multiswe" else None,
            "y_benefit": 1 if (cr["dense"]["mrr"] > clv["mrr"] + 1e-9 or cr["bm25_plus_dense"]["mrr"] > clv["mrr"] + 1e-9) else 0,
            "y_den_win": 1 if cr["dense"]["mrr"] > clv["mrr"] + 1e-9 else 0,
        })

    def feat_vec(r: dict) -> list[float]:
        return [
            math.log1p(r["n_code_repo"]),
            math.log1p(r["n_df5"]),
            r["s1"],
            r["margin12"],
            r["ratio21"],
            math.log1p(r["s1_hits"]),
            math.log1p(r["sum_hits10"]),
            r["entropy10"],
            1.0 if r["lang"] == "python" else 0.0,
            1.0 if r["lang"] == "ts" else 0.0,
            1.0 if r["lang"] == "rust" else 0.0,
        ]

    # Leave-One-Repo-Out CV probability of neural benefit (P(route to GPU))
    repos = sorted({r["repo"] for r in rows})
    for held in repos:
        tr = [r for r in rows if r["repo"] != held]
        te = [r for r in rows if r["repo"] == held]
        X_tr = np.array([feat_vec(r) for r in tr])
        y_tr = np.array([r["y_den_win"] for r in tr])
        X_te = np.array([feat_vec(r) for r in te])
        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=0.25, max_iter=1000).fit(scaler.transform(X_tr), y_tr)
        probs = clf.predict_proba(scaler.transform(X_te))[:, 1]
        for r, p in zip(te, probs):
            r["p_loro"] = float(p)

    # Also fit split-specific LORO on Multi-SWE alone (10 repos) and Lite alone (12 repos)
    for sp in ("swe_lite", "multiswe"):
        sub = [r for r in rows if r["split"] == sp]
        for held in sorted({r["repo"] for r in sub}):
            tr = [r for r in sub if r["repo"] != held]
            te = [r for r in sub if r["repo"] == held]
            X_tr = np.array([feat_vec(r) for r in tr])
            y_tr = np.array([r["y_den_win"] for r in tr])
            X_te = np.array([feat_vec(r) for r in te])
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=0.25, max_iter=1000).fit(scaler.transform(X_tr), y_tr)
            for r, p in zip(te, clf.predict_proba(scaler.transform(X_te))[:, 1]):
                r["p_loro_within"] = float(p)

    # Print feature correlations with (Dense - Cleave MRR)
    deltas = [r["den"]["mrr"] - r["clv"]["mrr"] for r in rows]
    print("=== Feature Correlations with (Dense - Cleave MRR) on n=450 & Multi-SWE (150) ===")
    for name, idx in [("log(1+n_code_repo)", 0), ("log(1+n_df5)", 1), ("s1", 2), ("margin12", 3), ("log(1+s1_hits)", 5), ("log(1+sum_hits10)", 6), ("entropy10", 7)]:
        xs = np.array([feat_vec(r)[idx] for r in rows])
        c_all = float(np.corrcoef(xs, deltas)[0, 1])
        xs_m = np.array([feat_vec(r)[idx] for r in rows if r["split"] == "multiswe"])
        d_m = np.array([r["den"]["mrr"] - r["clv"]["mrr"] for r in rows if r["split"] == "multiswe"])
        c_m = float(np.corrcoef(xs_m, d_m)[0, 1])
        print(f"  {name:20s}: r_all={c_all:+.4f} | r_multiswe={c_m:+.4f}")

    # Evaluate Pareto frontier at matched GPU routing fractions across policies:
    # 1) Zero-param threshold n_code_repo <= tau
    # 2) Score-margin-only baseline (route lowest margin12)
    # 3) LORO-CV multi-feature logistic router (top-k P(route))
    print("\n=== Matched-Budget Router Comparison (Fallback = Dense CodeRank Full-File) ===")
    for sp, t_cpu, t_gpu, targets in [
        ("swe_lite", 1292.6, 29977.7, [0.05, 0.18, 0.30]),
        ("multiswe", 363.4, 18915.2, [0.1333, 0.2667, 0.38, 0.50]),
    ]:
        sub = [r for r in rows if r["split"] == sp]
        n = len(sub)
        cpu_a1 = 100 * sum(r["clv"]["f1"] for r in sub) / n
        cpu_mrr = sum(r["clv"]["mrr"] for r in sub) / n
        gpu_a1 = 100 * sum(r["den"]["f1"] for r in sub) / n
        gpu_mrr = sum(r["den"]["mrr"] for r in sub) / n
        print(f"\n[{sp} (n={n}) | Always CPU: {cpu_a1:.1f}% / {cpu_mrr:.4f} ({t_cpu:.0f}ms) | Always GPU: {gpu_a1:.1f}% / {gpu_mrr:.4f} ({t_gpu:.0f}ms)]")

        # Print exact n_code_repo <= tau points
        for tau in (0, 1, 2, 3, 5):
            routed = [1 if r["n_code_repo"] <= tau else 0 for r in sub]
            k_gpu = sum(routed)
            frac = k_gpu / n
            a1 = 100 * sum((r["den"]["f1"] if flg else r["clv"]["f1"]) for r, flg in zip(sub, routed)) / n
            mrr = sum((r["den"]["mrr"] if flg else r["clv"]["mrr"]) for r, flg in zip(sub, routed)) / n
            et = t_cpu + frac * t_gpu
            p_m = perm_p([(r["den"]["mrr"] if flg else r["clv"]["mrr"]) for r, flg in zip(sub, routed)], [r["clv"]["mrr"] for r in sub])
            print(f"  Anchor tau<={tau} ({100*frac:4.1f}%, {k_gpu:3d}): A@1={a1:5.1f}% MRR={mrr:.4f} (p={p_m:.4f}) E[T]={et:7.0f}ms")

        # Compare Margin-only vs LORO-CV Pooled vs LORO-CV Within at exact target k's
        for tgt in targets:
            k_gpu = round(tgt * n)
            frac = k_gpu / n
            et = t_cpu + frac * t_gpu
            for pname, key_fn, rev in [
                ("Margin12-lowest", lambda r: (r["margin12"], r["s1"]), False),
                ("LORO-CV (pooled)", lambda r: r["p_loro"], True),
                ("LORO-CV (within)", lambda r: r["p_loro_within"], True),
            ]:
                chosen = {r["iid"] for r in sorted(sub, key=key_fn, reverse=rev)[:k_gpu]}
                hyb_mrr = [(r["den"]["mrr"] if r["iid"] in chosen else r["clv"]["mrr"]) for r in sub]
                hyb_a1 = 100 * sum((r["den"]["f1"] if r["iid"] in chosen else r["clv"]["f1"]) for r in sub) / n
                mrr = sum(hyb_mrr) / n
                p_m = perm_p(hyb_mrr, [r["clv"]["mrr"] for r in sub])
                print(f"  {pname:18s} @ {100*frac:4.1f}% ({k_gpu:3d}): A@1={hyb_a1:5.1f}% MRR={mrr:.4f} (p={p_m:.4f}) E[T]={et:7.0f}ms")


if __name__ == "__main__":
    main()
