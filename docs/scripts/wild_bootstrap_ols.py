#!/usr/bin/env python3
"""
22-repo Wild Cluster Bootstrap (Rademacher weights, B=9999, seed=42)
for Model A (Benchmark Control) and Model B (Within-Repo FE) OLS.
"""
import json
from pathlib import Path
import numpy as np

LOGS = Path("/home/naren/projects/cleave/docs/logs")
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}
mrr_of = lambda rk: (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def wild_cluster_boot(X, y, clusters, target_col, B=9999, seed=42):
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    uniq_c = sorted(set(clusters))
    G = len(uniq_c)
    c_idx = [np.array([i for i, cl in enumerate(clusters) if cl == c]) for c in uniq_c]

    def cl_t(X_mat, res_vec, b_val):
        meat = np.zeros((p, p))
        for idx in c_idx:
            s = X_mat[idx].T @ res_vec[idx]
            meat += np.outer(s, s)
        dof = (G / (G - 1)) * ((n - 1) / (n - p))
        V = dof * (XtX_inv @ meat @ XtX_inv)
        se = np.sqrt(max(V[target_col, target_col], 1e-16))
        return b_val / se

    t_obs = cl_t(X, e, beta[target_col])

    # Impose H0: target_col == 0
    X_r = np.delete(X, target_col, axis=1)
    beta_r = np.linalg.pinv(X_r.T @ X_r) @ (X_r.T @ y)
    yhat_r = X_r @ beta_r
    e_r = y - yhat_r

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=G)
        y_star = yhat_r.copy()
        for g, idx in enumerate(c_idx):
            y_star[idx] += w[g] * e_r[idx]
        b_star = XtX_inv @ (X.T @ y_star)
        e_star = y_star - X @ b_star
        t_star = cl_t(X, e_star, b_star[target_col])
        if abs(t_star) >= abs(t_obs) - 1e-12:
            ge += 1
    return beta[target_col], t_obs, (ge + 1) / (B + 1)

def main():
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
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
            items.append({
                "repo": cmap[iid]["repo"], "split": sp,
                "ncr": anc[iid]["n_code_repo"], "q_len": q_lens[iid],
                "repo_tok": cmap[iid]["repo_src_tok"],
                "mc": mrr_of(cmap[iid]["arms"]["bm25_ast"]["rank"]),
                "md": mrr_of(dmap[iid]["dense"]["rank"]),
            })

    y = np.array([x["md"] - x["mc"] for x in items])
    ncr_l = np.log1p([x["ncr"] for x in items])
    q_l = np.log1p([x["q_len"] for x in items])
    r_l = np.log1p([x["repo_tok"] for x in items])
    is_ms = np.array([1.0 if x["split"] == "multiswe" else 0.0 for x in items])
    clusters = [x["repo"] for x in items]
    ones = np.ones(len(items))

    XA = np.column_stack([ones, ncr_l, q_l, r_l, is_ms])
    bA, tA, pA = wild_cluster_boot(XA, y, clusters, 1, B=9999)
    print(f"Model A (Benchmark Control): log1p(ncr) b={bA:+.4f}, cluster_t={tA:+.2f}, wild_boot_p={pA:.4f}")

    repos = sorted(set(clusters))
    fe = np.zeros((len(items), len(repos)))
    rmap = {r: j for j, r in enumerate(repos)}
    for i, c in enumerate(clusters): fe[i, rmap[c]] = 1.0
    XB = np.column_stack([ncr_l, q_l, r_l, fe])
    bB, tB, pB = wild_cluster_boot(XB, y, clusters, 0, B=9999)
    print(f"Model B (Within-Repo FE)   : log1p(ncr) b={bB:+.4f}, cluster_t={tB:+.2f}, wild_boot_p={pB:.4f}")

if __name__ == "__main__":
    main()
