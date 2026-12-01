#!/usr/bin/env python3
"""
Step 2: Bundled Statistical Cleanups:
1. Split Pooled OLS (Model A: Benchmark Control without FE; Model B: Within-Repo FE without is_multiswe)
   with BOTH HC3 and 22-repo clustered SEs, t-stats, and exact p-values.
2. Exact Pooled Oracle(k/n) cells for CodeRank (N=857, k=292) & SweRank (N=450, k=172).
3. 2D Threshold Sensitivity Grid: tau in {0..5} x delta in {0.00, 0.02, 0.05, 0.08, 0.10, 0.15}
   across Lite, OOD, and Multi-SWE (MRR & GPU %).
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

LOGS = Path("/home/naren/projects/cleave/docs/logs")
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}

def mrr_of(rk): return (1.0 / rk) if (rk is not None and rk <= 10) else 0.0
def f1_of(rk): return 1 if rk == 1 else 0

def ols_hc3_and_cluster(X, y, clusters):
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    # Hat diagonal h_i = x_i^T (X^T X)^-1 x_i
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.minimum(h, 0.9999)
    # HC3 meat: sum_i (e_i / (1 - h_i))^2 x_i x_i^T
    w_hc3 = (e / (1.0 - h)) ** 2
    meat_hc3 = (X.T * w_hc3) @ X
    V_hc3 = XtX_inv @ meat_hc3 @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(np.diag(V_hc3), 1e-16))
    t_hc3 = beta / se_hc3
    df_hc3 = max(1, n - p)
    p_hc3 = 2.0 * student_t.sf(np.abs(t_hc3), df=df_hc3)

    # Cluster-robust (Liang-Zeger / CR1 finite-sample adjustment)
    uniq_c = sorted(set(clusters))
    G = len(uniq_c)
    meat_cl = np.zeros((p, p))
    for c in uniq_c:
        idx = [i for i, cl in enumerate(clusters) if cl == c]
        Xc = X[idx]
        ec = e[idx]
        s = Xc.T @ ec
        meat_cl += np.outer(s, s)
    dof_adj = (G / max(1, G - 1)) * ((n - 1) / max(1, n - p))
    V_cl = dof_adj * (XtX_inv @ meat_cl @ XtX_inv)
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 1e-16))
    t_cl = beta / se_cl
    df_cl = max(1, G - 1)
    p_cl = 2.0 * student_t.sf(np.abs(t_cl), df=df_cl)
    return beta, (se_hc3, t_hc3, p_hc3, df_hc3), (se_cl, t_cl, p_cl, df_cl, G)

def main():
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(LOGS / "ctx_bm25ast_and_scores_857.jsonl")
    sw = load_map(LOGS / "swebench_300_results.jsonl")
    ood = {**load_map(LOGS / "swebench_verified_ood_django.jsonl"), **load_map(LOGS / "swebench_verified_ood_other.jsonl")}
    ms = load_map(LOGS / "multiswe_results.jsonl")
    cr_sw = load_map(LOGS / "coderank_fullfile_swebench_results.jsonl")
    cr_ood = load_map(LOGS / "coderank_fullfile_ood_results.jsonl")
    cr_ms = load_map(LOGS / "coderank_fullfile_multiswe_results.jsonl")
    sr_sw = load_map(LOGS / "swerank_fullfile_swebench_results.jsonl")
    sr_ms = load_map(LOGS / "swerank_fullfile_multiswe_results.jsonl")

    q_lens = {}
    for fn in ["swebench_lite.json", "swebench_verified_ood.json"]:
        for r in json.loads((SCRATCH / fn).read_text()):
            q_lens[r["instance_id"]] = len(r["problem_statement"])
    for ds_path in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name: continue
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

    print("=== 1. SPLIT POOLED OLS (HC3 + 22-REPO CLUSTERED SEs, N=857) ===")
    y = np.array([x["md"] - x["mc"] for x in items])
    ncr_l = np.log1p([x["ncr"] for x in items])
    q_l = np.log1p([x["q_len"] for x in items])
    r_l = np.log1p([x["repo_tok"] for x in items])
    is_ms = np.array([1.0 if x["split"] == "multiswe" else 0.0 for x in items])
    clusters = [x["repo"] for x in items]
    ones = np.ones(len(items))

    # Model A: Benchmark Control, no FE
    XA = np.column_stack([ones, ncr_l, q_l, r_l, is_ms])
    namesA = ["intercept", "log1p(ncr)", "log1p(q_len)", "log1p(repo_tok)", "is_multiswe"]
    bA, hc3A, clA = ols_hc3_and_cluster(XA, y, clusters)
    print(f"[Model A: Benchmark Control, no FE (N={len(items)}, G={clA[4]} repos)]")
    for j, nm in enumerate(namesA):
        print(f"  {nm:16s}: b={bA[j]:+.4f} | HC3 t={hc3A[1][j]:+.2f} (p={hc3A[2][j]:.4f}) | Cluster({clA[4]}) t={clA[1][j]:+.2f} (p={clA[2][j]:.4f})")

    # Model B: Within-Repo FE, no is_multiswe
    repos = sorted(set(clusters))
    fe = np.zeros((len(items), len(repos)))
    rmap = {r: j for j, r in enumerate(repos)}
    for i, c in enumerate(clusters): fe[i, rmap[c]] = 1.0
    XB = np.column_stack([ncr_l, q_l, r_l, fe])
    namesB = ["log1p(ncr)", "log1p(q_len)", "log1p(repo_tok)"]
    bB, hc3B, clB = ols_hc3_and_cluster(XB, y, clusters)
    print(f"[Model B: Within-Repo FE, no is_multiswe (N={len(items)}, G={clB[4]} repos)]")
    for j, nm in enumerate(namesB):
        print(f"  {nm:16s}: b={bB[j]:+.4f} | HC3 t={hc3B[1][j]:+.2f} (p={hc3B[2][j]:.4f}) | Cluster({clB[4]}) t={clB[1][j]:+.2f} (p={clB[2][j]:.4f})")

    print("\n=== 2. POOLED ORACLE(k/n) CELLS ===")
    for label, sub in [
        ("CodeRank Pooled (N=857, k=292)", items),
        ("SweRank Pooled (N=450, k=172)", [
            {
                "ncr": anc[i]["n_code_repo"], "margin12": ctx[i]["loc_feats"]["margin12"],
                "mc": mrr_of(cmap[i]["arms"]["bm25_ast"]["rank"]),
                "md": mrr_of(dmap[i]["dense"]["rank"]),
                "fc": f1_of(cmap[i]["arms"]["bm25_ast"]["rank"]),
                "fd": f1_of(dmap[i]["dense"]["rank"]),
            }
            for cmap, dmap in [(sw, sr_sw), (ms, sr_ms)] for i in sorted(cmap)
        ]),
    ]:
        n = len(sub)
        k = sum(1 for x in sub if x["ncr"] <= 2 or x["margin12"] <= 0.05)
        gains = sorted(range(n), key=lambda i: (-(sub[i]["md"] - sub[i]["mc"]), -(sub[i]["fd"] - sub[i]["fc"])))
        ora = set(gains[:k])
        oa1 = 100.0 * sum(sub[i]["fd"] if i in ora else sub[i]["fc"] for i in range(n)) / n
        omrr = sum(sub[i]["md"] if i in ora else sub[i]["mc"] for i in range(n)) / n
        print(f"  {label} (actual k={k}): Oracle Acc@1={oa1:.1f}%, Oracle MRR={omrr:.4f}")

    print("\n=== 3. 2D THRESHOLD SENSITIVITY GRID (tau x delta -> MRR / GPU%) ===")
    taus = [0, 1, 2, 3, 4, 5]
    deltas = [0.00, 0.02, 0.05, 0.08, 0.10, 0.15]
    for sp, sp_name in [("lite", "SWE-Lite (n=300)"), ("ood", "Verified OOD (n=407)"), ("multiswe", "Multi-SWE (n=150)")]:
        sub = [x for x in items if x["split"] == sp]
        print(f"[{sp_name}]")
        for tau in taus:
            cells = []
            for d in deltas:
                flg = [1 if (x["ncr"] <= tau or x["margin12"] <= d) else 0 for x in sub]
                gp = 100.0 * sum(flg) / len(sub)
                mrr = sum(x["md"] if f else x["mc"] for x, f in zip(sub, flg)) / len(sub)
                cells.append(f"d={d:.2f}:{mrr:.4f}({gp:4.1f}%)")
            print(f"  tau={tau}: " + " | ".join(cells))

if __name__ == "__main__":
    main()
