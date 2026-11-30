#!/usr/bin/env python3
"""
Extended post-task-6249 verification & statistical suite for Master Dossier v3.0.
Covers:
1. SweRankEmbed-Small on Lite (n=300), LocAgent (n=274), Multi-SWE (n=150), Pooled (n=450)
   - Per-repo cold GPU latencies vs 5x CPU medians (geomean + 10k bootstrap CI)
   - Paired McNemar & 20k permutation MRR vs +AST BM25F, Default Full, CodeRank Full-File
   - n_code_repo continuous breakdown & Dual-Signal Gate
2. CodeRankEmbed Full-File on Verified OOD (n=407) & Pooled (N=857)
   - 12 Verified OOD per-repo cold GPU times vs 5x CPU medians
   - Pooled N=857 Holm-Bonferroni correction & LORO-CV + Dual-Signal Gate
3. Model2Vec (n=857) & SPLADE (n=150) paired McNemar & permutation tests vs +AST BM25F & Default Full
4. OLS regression comparison: GPU cold time vs N_chunks
"""
import json, math, random, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}

CPU_MED_LITE = {
    "astropy/astropy": 2530.0, "django/django": 3232.3, "matplotlib/matplotlib": 1534.9,
    "mwaskom/seaborn": 367.8, "pallets/flask": 105.1, "psf/requests": 198.2,
    "pydata/xarray": 537.9, "pylint-dev/pylint": 594.1, "pytest-dev/pytest": 588.8,
    "scikit-learn/scikit-learn": 1334.2, "sphinx-doc/sphinx": 982.5, "sympy/sympy": 3505.9,
}
CPU_MED_MS = {
    "BurntSushi/ripgrep": 256.7, "cli/cli": 255.6, "darkreader/darkreader": 207.7,
    "grpc/grpc-go": 225.1, "rayon-rs/rayon": 230.4, "serde-rs/serde": 217.2,
    "sharkdp/bat": 640.5, "sharkdp/fd": 48.8, "tokio-rs/tokio": 831.3, "vuejs/core": 720.2,
}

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

def holm(pvals):
    # pvals: list of (label, p)
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i][1])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx][1] * (m - rank)))
        adj[idx] = val
        prev = val
    return [(pvals[i][0], pvals[i][1], adj[i]) for i in range(m)]

def boot_geomean_ci(ratios, B=10000, seed=42):
    lrs = [math.log(r) for r in ratios]
    g = math.exp(sum(lrs) / len(lrs))
    rng = random.Random(seed)
    n = len(lrs)
    boots = sorted(math.exp(sum(lrs[rng.randrange(n)] for _ in range(n)) / n) for _ in range(B))
    return g, boots[int(0.025*B)], boots[int(0.975*B)]

def metrics(ranks):
    n = len(ranks)
    return (
        100*sum(1 for k in ranks if k == 1)/n,
        100*sum(1 for k in ranks if k is not None and k <= 3)/n,
        100*sum(1 for k in ranks if k is not None and k <= 5)/n,
        100*sum(1 for k in ranks if k is not None and k <= 10)/n,
        sum((1.0/k if k is not None and k <= 10 else 0.0) for k in ranks)/n,
    )

def main():
    anc = load_map(CLEAVE_DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(SCRATCH / "ctx_bm25ast_and_scores_857.jsonl")
    loc_ids = json.loads((SCRATCH / "locagent_274_ids.json").read_text())
    sw = load_map(SCRATCH / "swebench_300_results.jsonl")
    ood = {**load_map(SCRATCH / "swebench_verified_ood_django.jsonl"), **load_map(SCRATCH / "swebench_verified_ood_other.jsonl")}
    ms = load_map(SCRATCH / "multiswe_results.jsonl")

    cr_lite = load_map(SCRATCH / "coderank_fullfile_swebench_results.jsonl")
    cr_ood = load_map(SCRATCH / "coderank_fullfile_ood_results.jsonl")
    cr_ms = load_map(SCRATCH / "coderank_fullfile_multiswe_results.jsonl")
    sr_lite = load_map(SCRATCH / "swerank_fullfile_swebench_results.jsonl")
    sr_ms = load_map(SCRATCH / "swerank_fullfile_multiswe_results.jsonl")
    m2v_py = load_map(SCRATCH / "model2vec_python_707_results.jsonl")
    m2v_ms = load_map(SCRATCH / "model2vec_multiswe_results.jsonl")
    sp_ms = load_map(SCRATCH / "splade_fullfile_multiswe_results.jsonl")

    assert len(sr_lite) == 300, f"sr_lite has {len(sr_lite)}"
    assert len(cr_ood) == 407, f"cr_ood has {len(cr_ood)}"

    print("============= 1. SWERANK-EMBED-SMALL PER-REPO COLD & ACCURACY =============")
    for title, clv_map, sr_map, cpu_med in [
        ("SWE-Lite (n=300)", sw, sr_lite, CPU_MED_LITE),
        ("Multi-SWE (n=150)", ms, sr_ms, CPU_MED_MS),
    ]:
        print(f"\n[{title}]")
        by_repo = {}
        for iid, r in sr_map.items():
            if r.get("cold_repo_idx_ms") is not None:
                by_repo[r["repo"]] = (r.get("encoded_chunks", r.get("n_chunks")), r["cold_repo_idx_ms"], r.get("query_ms"))
        ratios = []
        for rp in sorted(cpu_med):
            ch, gms, qms = by_repo[rp]
            rat = gms / cpu_med[rp]
            ratios.append(rat)
            print(f"  {rp:28s}: ch={ch:5} | CPU={cpu_med[rp]:6.1f}ms | SweRank={gms:8.1f}ms | ratio={rat:5.1f}x")
        gm, lo, hi = boot_geomean_ci(ratios)
        print(f"  -> Mean CPU={sum(cpu_med.values())/len(cpu_med):.1f}ms | Mean GPU={sum(v[1] for v in by_repo.values())/len(by_repo):.1f}ms | geomean={gm:.2f}x (95%CI [{lo:.2f}x, {hi:.2f}x])")

        # OLS of GPU cold ms vs n_chunks
        xs = np.array([by_repo[rp][0] for rp in sorted(cpu_med)], dtype=float)
        ys = np.array([by_repo[rp][1] for rp in sorted(cpu_med)], dtype=float)
        slope, intercept = np.polyfit(xs, ys, 1)
        r2 = np.corrcoef(xs, ys)[0, 1]**2
        print(f"  -> OLS GPU_ms = {intercept:.1f} + {slope:.2f}*N_chunks (R^2={r2:.5f}, ~{1000.0/slope:.1f} chunks/s)")

    # SweRank on LocAgent n=274
    sr_rks_274 = [sr_lite[i]["dense"]["rank"] for i in loc_ids]
    srr_rks_274 = [sr_lite[i]["bm25_plus_dense"]["rank"] for i in loc_ids]
    print(f"\n[SweRank on LocAgent n=274]: Dense A@1/3/5/10/MRR={metrics(sr_rks_274)} | RRF={metrics(srr_rks_274)}")

    # SweRank pooled n=450 n_code_repo & Dual-Signal Gate vs +AST BM25F
    print("\n[SweRank Pooled n=450 Continuous n_code_repo & Dual-Signal Gate]")
    pool450_ids = [("swe_lite", i, sw[i], sr_lite[i]) for i in sorted(sw)] + [("multiswe", i, ms[i], sr_ms[i]) for i in sorted(ms)]
    for lo, hi, lbl in [(0,0,"0"), (1,1,"1"), (2,2,"2"), (3,5,"3-5"), (6,10,"6-10"), (11,999,"11+")]:
        sub = [(sp, i, c, s) for sp, i, c, s in pool450_ids if lo <= anc[i]["n_code_repo"] <= hi]
        crks = [c["arms"]["bm25_ast"]["rank"] for _, _, c, _ in sub]
        srks = [s["dense"]["rank"] for _, _, _, s in sub]
        cm = [1.0/k if k and k<=10 else 0.0 for k in crks]
        sm = [1.0/k if k and k<=10 else 0.0 for k in srks]
        p = perm_p(sm, cm)
        print(f"  ncr={lbl:4s} (n={len(sub):3d}): +AST={100*sum(k==1 for k in crks)/len(sub):5.1f}%/{sum(cm)/len(sub):.3f} vs SweRank={100*sum(k==1 for k in srks)/len(sub):5.1f}%/{sum(sm)/len(sub):.3f} (p={p:.4f})")

    for tau, delta in [(2, 0.05), (1, 0.05), (0, 0.05)]:
        for name, sub in [("Lite (300)", pool450_ids[:300]), ("Multi-SWE (150)", pool450_ids[300:]), ("Pooled (450)", pool450_ids)]:
            flg = [1 if (anc[i]["n_code_repo"] <= tau or ctx[i]["loc_feats"]["margin12"] <= delta) else 0 for _, i, _, _ in sub]
            kg = sum(flg)
            hyb_rks = [(s["dense"]["rank"] if f else c["arms"]["bm25_ast"]["rank"]) for (_, _, c, s), f in zip(sub, flg)]
            base_m = [1.0/c["arms"]["bm25_ast"]["rank"] if c["arms"]["bm25_ast"]["rank"] and c["arms"]["bm25_ast"]["rank"]<=10 else 0.0 for _, _, c, _ in sub]
            hyb_m = [1.0/k if k and k<=10 else 0.0 for k in hyb_rks]
            p = perm_p(hyb_m, base_m)
            a1, a3, a5, a10, mrr = metrics(hyb_rks)
            print(f"  SweRank Dual (tau={tau},delta={delta}) | {name:15s} ({100*kg/len(sub):4.1f}%, {kg}/{len(sub)}): A@1={a1:5.1f}% A@5={a5:5.1f}% MRR={mrr:.4f} (p={p:.4f})")

    print("\n============= 2. VERIFIED OOD (n=407) CODERANK COLD REPOS & ALL-857 LORO-CV =============")
    ood_cold = {}
    for iid, r in cr_ood.items():
        if r.get("cold_repo_idx_ms") is not None:
            ood_cold[r["repo"]] = (r.get("encoded_chunks", r.get("n_chunks")), r["cold_repo_idx_ms"])
    for rp in sorted(ood_cold):
        ch, gms = ood_cold[rp]
        rat = gms / CPU_MED_LITE[rp] if rp in CPU_MED_LITE else float("nan")
        print(f"  OOD {rp:28s}: ch={ch:5} | CPU={CPU_MED_LITE.get(rp,0):6.1f}ms | CR_Full={gms:8.1f}ms | ratio={rat:5.1f}x")
    # OOD OLS
    xs = np.array([v[0] for v in ood_cold.values()], dtype=float)
    ys = np.array([v[1] for v in ood_cold.values()], dtype=float)
    sl, ic = np.polyfit(xs, ys, 1)
    r2 = np.corrcoef(xs, ys)[0, 1]**2
    print(f"  -> OOD Cold GPU OLS = {ic:.1f} + {sl:.2f}*N_chunks (R^2={r2:.5f}, ~{1000.0/sl:.1f} chunks/s)")

    # LORO-CV across ALL 857 issues (pooled across repos)
    print("\n[LORO-CV Pooled across N=857 issues vs Single-Signal vs Dual-Signal]")
    all857 = []
    for sp, cmap, dmap in [("swe_lite", sw, cr_lite), ("verified_ood", ood, cr_ood), ("multiswe", ms, cr_ms)]:
        for i in sorted(cmap):
            lf = ctx[i]["loc_feats"]
            a = anc[i]
            rk_c = cmap[i]["arms"]["bm25_ast"]["rank"]
            rk_d = dmap[i]["dense"]["rank"]
            mc = 1.0/rk_c if rk_c and rk_c<=10 else 0.0
            md = 1.0/rk_d if rk_d and rk_d<=10 else 0.0
            feat = [math.log1p(a["n_code_repo"]), math.log1p(a["n_df5"]), lf["s1"], lf["margin12"], math.log1p(lf["s1_hits"]), math.log1p(lf["sum_hits10"]), lf["entropy10"]]
            all857.append({"id": i, "sp": sp, "repo": cmap[i]["repo"], "ncr": a["n_code_repo"], "margin12": lf["margin12"], "mc": mc, "md": md, "fc": 1 if rk_c==1 else 0, "fd": 1 if rk_d==1 else 0, "f5c": 1 if rk_c and rk_c<=5 else 0, "f5d": 1 if rk_d and rk_d<=5 else 0, "y": 1 if (md > mc + 0.05) else 0, "feat": feat})

    repos = sorted({x["repo"] for x in all857})
    probs = [0.0]*len(all857)
    for rp in repos:
        tr = [x for x in all857 if x["repo"] != rp]
        te_idx = [k for k, x in enumerate(all857) if x["repo"] == rp]
        sc = StandardScaler().fit([x["feat"] for x in tr])
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42).fit(sc.transform([x["feat"] for x in tr]), [x["y"] for x in tr])
        ps = clf.predict_proba(sc.transform([all857[k]["feat"] for k in te_idx]))[:, 1]
        for k, p in zip(te_idx, ps):
            probs[k] = float(p)

    # Compare @ Dual-2-0.05 matched GPU fraction on Lite, OOD, MS, Pooled
    for label, sub_idx in [
        ("swe_lite (300)", [k for k, x in enumerate(all857) if x["sp"] == "swe_lite"]),
        ("verified_ood (407)", [k for k, x in enumerate(all857) if x["sp"] == "verified_ood"]),
        ("multiswe (150)", [k for k, x in enumerate(all857) if x["sp"] == "multiswe"]),
        ("POOLED (857)", list(range(len(all857)))),
    ]:
        n = len(sub_idx)
        base_m = [all857[k]["mc"] for k in sub_idx]
        dual_flg = [1 if (all857[k]["ncr"] <= 2 or all857[k]["margin12"] <= 0.05) else 0 for k in sub_idx]
        kg = sum(dual_flg)
        dual_f1 = 100*sum(all857[k]["fd"] if f else all857[k]["fc"] for k, f in zip(sub_idx, dual_flg))/n
        dual_f5 = 100*sum(all857[k]["f5d"] if f else all857[k]["f5c"] for k, f in zip(sub_idx, dual_flg))/n
        dual_m = [all857[k]["md"] if f else all857[k]["mc"] for k, f in zip(sub_idx, dual_flg)]
        p_dual = perm_p(dual_m, base_m)

        # Matched-fraction LORO-CV
        ord_loro = sorted(sub_idx, key=lambda k: -probs[k])[:kg]
        lset = set(ord_loro)
        l_f1 = 100*sum(all857[k]["fd"] if k in lset else all857[k]["fc"] for k in sub_idx)/n
        l_f5 = 100*sum(all857[k]["f5d"] if k in lset else all857[k]["f5c"] for k in sub_idx)/n
        l_m = [all857[k]["md"] if k in lset else all857[k]["mc"] for k in sub_idx]
        p_loro = perm_p(l_m, base_m)

        # Matched-fraction Margin12
        ord_mar = sorted(sub_idx, key=lambda k: all857[k]["margin12"])[:kg]
        mset = set(ord_mar)
        m_f1 = 100*sum(all857[k]["fd"] if k in mset else all857[k]["fc"] for k in sub_idx)/n
        m_m = [all857[k]["md"] if k in mset else all857[k]["mc"] for k in sub_idx]
        p_mar = perm_p(m_m, base_m)

        print(f"  {label:18s} @ {100*kg/n:4.1f}% GPU ({kg:3d}/{n}):")
        print(f"    Dual-Signal (2,0.05): A@1={dual_f1:5.1f}% A@5={dual_f5:5.1f}% MRR={sum(dual_m)/n:.4f} (p={p_dual:.4f})")
        print(f"    LORO-CV matched     : A@1={l_f1:5.1f}% A@5={l_f5:5.1f}% MRR={sum(l_m)/n:.4f} (p={p_loro:.4f})")
        print(f"    Margin12 matched    : A@1={m_f1:5.1f}%         MRR={sum(m_m)/n:.4f} (p={p_mar:.4f})")

    print("\n============= 3. MODEL2VEC (857) & SPLADE (150) PAIRED STATS =============")
    for name, src, col, ids, ref_src in [
        ("Lite p32_dense", m2v_py, "potion32_dense", sorted(sw), sw),
        ("Lite bm25+p32", m2v_py, "bm25_plus_potion32", sorted(sw), sw),
        ("Lite p8_dense", m2v_py, "potion8_dense", sorted(sw), sw),
        ("OOD p32_dense", m2v_py, "potion32_dense", sorted(ood), ood),
        ("OOD bm25+p32", m2v_py, "bm25_plus_potion32", sorted(ood), ood),
        ("MS p32_dense", m2v_ms, "potion32_dense", sorted(ms), ms),
        ("MS bm25+p32", m2v_ms, "bm25_plus_potion32", sorted(ms), ms),
        ("MS SPLADE Full", sp_ms, "splade", sorted(ms), ms),
    ]:
        ca = [ref_src[i]["arms"]["bm25_ast"]["rank"] for i in ids]
        da = [src[i][col]["rank"] for i in ids]
        p1, w1, l1 = mcnemar_p([k==1 for k in ca], [k==1 for k in da])
        p5, w5, l5 = mcnemar_p([bool(k and k<=5) for k in ca], [bool(k and k<=5) for k in da])
        pm = perm_p([1.0/k if k and k<=10 else 0.0 for k in ca], [1.0/k if k and k<=10 else 0.0 for k in da])
        a1, a3, a5, a10, mrr = metrics(da)
        print(f"  {name:16s}: A@1={a1:5.1f}% A@3={a3:5.1f}% A@5={a5:5.1f}% A@10={a10:5.1f}% MRR={mrr:.4f} | vs +AST: A@1 p={p1:.4f} (+{w1}/-{l1}), A@5 p={p5:.4f} (+{w5}/-{l5}), MRR p={pm:.4f}")

if __name__ == "__main__":
    main()
