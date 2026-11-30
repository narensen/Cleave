#!/usr/bin/env python3
"""
Log-only closure checks:
1. Threshold sensitivity sweep: tau in {0..5} x delta in {0.00, 0.02, 0.05, 0.08, 0.10, 0.15}
2. Incremental warm-commit vs cold-commit amortization & break-even K*
3. Model A (univariate log1p(n_code_repo)) vs Model B (controls + Repo FE) OLS with exact p-values
"""
import json, math, random
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

LOGS = Path("/home/naren/projects/cleave/docs/logs")
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}
load_list = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def perm_p(a, b, B=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)

def mrr_of(rk):
    return (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def f1_of(rk):
    return 1 if rk == 1 else 0

def ols_with_p(X, y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, p = X.shape
    df = max(1, n - p)
    s2 = float((resid @ resid) / df)
    se = np.sqrt(np.diag(s2 * XtX_inv))
    tstat = beta / np.maximum(se, 1e-12)
    pval = 2.0 * student_t.sf(np.abs(tstat), df=df)
    return beta, se, tstat, pval, df

def main():
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(LOGS / "ctx_bm25ast_and_scores_857.jsonl")
    sw = load_map(LOGS / "swebench_300_results.jsonl")
    ood = {**load_map(LOGS / "swebench_verified_ood_django.jsonl"), **load_map(LOGS / "swebench_verified_ood_other.jsonl")}
    ms = load_map(LOGS / "multiswe_results.jsonl")
    cr_sw = load_map(LOGS / "coderank_fullfile_swebench_results.jsonl")
    cr_ood = load_map(LOGS / "coderank_fullfile_ood_results.jsonl")
    cr_ms = load_map(LOGS / "coderank_fullfile_multiswe_results.jsonl")

    q_lens = {}
    for fn in ["swebench_lite.json", "swebench_verified_ood.json"]:
        for r in json.loads((SCRATCH / fn).read_text()):
            q_lens[r["instance_id"]] = len(r["problem_statement"])
    for ds_path in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        for line in ds_path.read_text().splitlines():
            if line.strip():
                it = json.loads(line)
                iid = f"{it['org']}__{it['repo']}-{it['number']}"
                txt = "\n\n".join(f"{x.get('title','')}\n{x.get('body','')}".strip() for x in (it.get("resolved_issues") or []) if (x.get("title") or x.get("body")))
                q_lens[iid] = len(txt)

    items = []
    for sp, cmap, dmap in [("lite", sw, cr_sw), ("ood", ood, cr_ood), ("multiswe", ms, cr_ms)]:
        for iid in sorted(cmap):
            c_row = cmap[iid]["arms"]["bm25_ast"]
            d_row = dmap[iid]["dense"]
            items.append({
                "iid": iid, "split": sp, "repo": cmap[iid]["repo"],
                "ncr": anc[iid]["n_code_repo"], "margin12": ctx[iid]["loc_feats"]["margin12"],
                "q_len": q_lens[iid], "repo_tok": cmap[iid]["repo_src_tok"],
                "mc": mrr_of(c_row["rank"]), "md": mrr_of(d_row["rank"]),
                "fc": f1_of(c_row["rank"]), "fd": f1_of(d_row["rank"]),
            })

    print("=== 1. THRESHOLD SENSITIVITY SWEEP (CodeRank Pooled N=857 + Split MRR) ===")
    taus = [0, 1, 2, 3, 4, 5]
    deltas = [0.00, 0.02, 0.05, 0.08, 0.10, 0.15]
    for tau in taus:
        row_str = []
        for delta in deltas:
            flg = [1 if (x["ncr"] <= tau or x["margin12"] <= delta) else 0 for x in items]
            gpu_pct = 100.0 * sum(flg) / len(items)
            a1 = 100.0 * sum(x["fd"] if f else x["fc"] for x, f in zip(items, flg)) / len(items)
            mrr = sum(x["md"] if f else x["mc"] for x, f in zip(items, flg)) / len(items)
            tag = "*" if (tau == 2 and delta == 0.05) else " "
            row_str.append(f"d={delta:.2f}:{gpu_pct:4.1f}%/{a1:4.1f}%/{mrr:.4f}{tag}")
        print(f"tau={tau}: " + " | ".join(row_str))

    print("\n--- Selected neighborhood around (tau=2, delta=0.05) by split ---")
    for tau, delta in [(1, 0.02), (1, 0.05), (2, 0.02), (2, 0.05), (2, 0.08), (3, 0.05), (3, 0.08)]:
        parts = []
        for sp in ["lite", "ood", "multiswe"]:
            sub = [x for x in items if x["split"] == sp]
            flg = [1 if (x["ncr"] <= tau or x["margin12"] <= delta) else 0 for x in sub]
            rm = [x["md"] if f else x["mc"] for x, f in zip(sub, flg)]
            cm = [x["mc"] for x in sub]
            ra1 = 100.0 * sum(x["fd"] if f else x["fc"] for x, f in zip(sub, flg)) / len(sub)
            p = perm_p(rm, cm, B=5000)
            parts.append(f"{sp}:{100*sum(flg)/len(sub):4.1f}%/{ra1:4.1f}%/{sum(rm)/len(sub):.4f}(p={p:.4f})")
        print(f"({tau},{delta:.2f}): " + " | ".join(parts))

    print("\n=== 2. INCREMENTAL / WARM COMMITS & BREAK-EVEN AMORTIZATION ===")
    for name, fname in [
        ("CodeRank Lite (300)", "coderank_fullfile_swebench_results.jsonl"),
        ("CodeRank OOD (407)", "coderank_fullfile_ood_results.jsonl"),
        ("CodeRank Multi-SWE (150)", "coderank_fullfile_multiswe_results.jsonl"),
        ("SweRank Lite (300)", "swerank_fullfile_swebench_results.jsonl"),
        ("SweRank Multi-SWE (150)", "swerank_fullfile_multiswe_results.jsonl"),
    ]:
        rows = load_list(LOGS / fname)
        cold = [r["cold_repo_idx_ms"] for r in rows if r.get("cold_repo_idx_ms") is not None]
        warm = [r for r in rows if r.get("cold_repo_idx_ms") is None]
        qms = [r["query_ms"] for r in rows if r.get("query_ms") is not None]
        print(f"  {name}: cold_repos={len(cold)} (mean={np.mean(cold):.1f}ms), warm_commits={len(warm)}, query_ms mean={np.mean(qms):.2f}ms med={np.median(qms):.2f}ms")

    # Break-even analysis (ephemeral vs persistent)
    # Using unthrottled bs=16 Python (29,774.4 ms vs 1,292.6 ms CPU) and Multi-SWE (12,989.0 ms vs 363.4 ms CPU)
    # Warm MCP query latency: Cleave search/locate p50 ~34-66ms (Py sympy 384-448ms) vs GPU dense query_ms ~15-31ms
    print("  Ephemeral checkout (K=1): Cleave 1,292.6ms vs CodeRank 29,774.4ms (Python) | 363.4ms vs 12,989.0ms (Multi-SWE)")

    print("\n=== 3. MODEL A (UNIVARIATE) vs MODEL B (CONTROLS + REPO FE) OLS ===")
    for name, sub, add_ms_flag in [
        ("Python (Lite+OOD, n=707)", [x for x in items if x["split"] != "multiswe"], False),
        ("Multi-SWE (Go/Rust/TS, n=150)", [x for x in items if x["split"] == "multiswe"], False),
        ("Pooled All (N=857)", items, True),
    ]:
        y = np.array([x["md"] - x["mc"] for x in sub], dtype=float)
        ncr_l = np.log1p([x["ncr"] for x in sub])
        q_l = np.log1p([x["q_len"] for x in sub])
        r_l = np.log1p([x["repo_tok"] for x in sub])
        is_ms = np.array([1.0 if x["split"] == "multiswe" else 0.0 for x in sub])
        ones = np.ones(len(sub))

        # Model A: intercept + log1p(ncr)
        XA = np.column_stack([ones, ncr_l])
        bA, seA, tA, pA, dfA = ols_with_p(XA, y)
        # Model B1: controls without FE
        cols = [ones, ncr_l, q_l, r_l] + ([is_ms] if add_ms_flag else [])
        XB1 = np.column_stack(cols)
        bB1, seB1, tB1, pB1, dfB1 = ols_with_p(XB1, y)
        # Model B2: controls + Repo FE
        repos = sorted(set(x["repo"] for x in sub))
        fe = np.zeros((len(sub), len(repos)))
        rmap = {r: j for j, r in enumerate(repos)}
        for i, x in enumerate(sub):
            fe[i, rmap[x["repo"]]] = 1.0
        XB2 = np.column_stack([ncr_l, q_l, r_l, fe])
        bB2, seB2, tB2, pB2, dfB2 = ols_with_p(XB2, y)

        print(f"[{name}]")
        print(f"  Model A (univariate) : log1p(ncr) b={bA[1]:+.4f} (se={seA[1]:.4f}, t={tA[1]:+.2f}, p={pA[1]:.4f}, df={dfA})")
        print(f"  Model B1 (controls)  : log1p(ncr) b={bB1[1]:+.4f} (se={seB1[1]:.4f}, t={tB1[1]:+.2f}, p={pB1[1]:.4f}, df={dfB1}) | log1p(q) b={bB1[2]:+.4f} (p={pB1[2]:.4f}) | log1p(repo) b={bB1[3]:+.4f} (p={pB1[3]:.4f})")
        print(f"  Model B2 (+Repo FE)  : log1p(ncr) b={bB2[0]:+.4f} (se={seB2[0]:.4f}, t={tB2[0]:+.2f}, p={pB2[0]:.4f}, df={dfB2})")

if __name__ == "__main__":
    main()
