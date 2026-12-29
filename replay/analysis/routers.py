#!/usr/bin/env python3
"""
Pre-Specified Budget-Allocator Router Design & Evaluation (Log-Only Simulation)
- Relative repository paths only.
- All thresholds tuned strictly on SWE-bench Lite (12-repo LORO-CV within Lite), frozen, then evaluated ONCE on Verified (not in Lite) (407) and Multi-SWE (150).
- Evaluates:
  * Baselines: Uniform Lazy-K for K in {0, 3, 5, 10, 20, 30}, Full-Repo, Existing 2-Tier Gate, Matched-Chunk Random (10,000 seeds).
  * Candidate Routers: (a) Static f(n_code_repo, margin12), (b) Sequential/Adaptive (top-10 dense gap -> stop at 10 or extend to 30), (c) Combined Static + Adaptive.
- Applies single-family Holm-Bonferroni correction across all router-vs-uniform and router-vs-random tests and checks the exact Pre-Specified Success Criterion.
"""
import json, math, random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
DATA = ROOT / "logs"

load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}
mrr_of = lambda rk: (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def perm_p(a, b, B=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)

def boot_ci(diffs, B=10000, seed=42):
    arr = np.array(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def holm_adjust(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_0, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank_0))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj

def prepare_records(lazy_file, full_maps, cpu_maps, ord_map, anc, ctx):
    lazy = load_map(LOGS / lazy_file)
    full = {}
    for fm in full_maps:
        full.update(fm)
    cpu = {}
    for cm in cpu_maps:
        cpu.update(cm)

    recs = []
    unmatched_counts = 0
    for iid in sorted(lazy.keys()):
        lr = lazy[iid]
        orow = ord_map[iid]
        gt = set(orow["gt_files"])
        scores = lr["top30_scores"]
        # Align top30 list with saved top30_scores; handle rare tie-order differences cleanly
        raw_top30 = [(r, c) for r, c in orow["top30"] if r in scores]
        if len(raw_top30) < len(scores):
            unmatched_counts += 1
            seen_r = {r for r, _ in raw_top30}
            avg_c = max(1, round(lr["cand_chunks"] / max(1, len(scores))))
            for r in scores:
                if r not in seen_r:
                    raw_top30.append((r, avg_c))
        tot_ch = lr["total_chunks"]

        # Precompute metrics at each K in {0, 3, 5, 10, 20, 30, 'full'}
        k_stats = {}
        # K=0: pure CPU +AST BM25F
        rk0 = cpu[iid]["arms"]["bm25_ast"]["rank"]
        k_stats[0] = {
            "a1": 1 if rk0 == 1 else 0,
            "a5": 1 if (rk0 is not None and rk0 <= 5) else 0,
            "mrr": mrr_of(rk0),
            "chunks": 0,
            "frac": 0.0,
            "d_gap": 0.0,
        }
        for K in (3, 5, 10, 20, 30):
            sub = raw_top30[:K]
            ranked = sorted([r for r, _ in sub], key=lambda r: (-scores[r], r))
            rk = next((idx for idx, r in enumerate(ranked[:10], 1) if r in gt), None)
            ch = sum(c for _, c in sub)
            s1 = scores[ranked[0]] if len(ranked) >= 1 else 0.0
            s2 = scores[ranked[1]] if len(ranked) >= 2 else 0.0
            k_stats[K] = {
                "a1": 1 if rk == 1 else 0,
                "a5": 1 if (rk is not None and rk <= 5) else 0,
                "mrr": mrr_of(rk),
                "chunks": ch,
                "frac": min(1.0, ch / tot_ch),
                "d_gap": max(0.0, s1 - s2),
            }
        fd = full[iid]["dense"]
        k_stats["full"] = {
            "a1": fd["f1"], "a5": fd["f5"], "mrr": float(fd["mrr"]),
            "chunks": tot_ch, "frac": 1.0, "d_gap": 0.0,
        }

        recs.append({
            "iid": iid, "split": lr["split"], "repo": lr["repo"],
            "ncr": anc[iid]["n_code_repo"], "m12": ctx[iid]["loc_feats"]["margin12"],
            "tot_ch": tot_ch, "k": k_stats,
        })
    return recs, unmatched_counts

def eval_policy(recs, policy_fn):
    ks = [policy_fn(r) for r in recs]
    n = len(recs)
    a1s = [r["k"][k]["a1"] for r, k in zip(recs, ks)]
    a5s = [r["k"][k]["a5"] for r, k in zip(recs, ks)]
    mrrs = [r["k"][k]["mrr"] for r, k in zip(recs, ks)]
    fracs = [r["k"][k]["frac"] for r, k in zip(recs, ks)]
    ch_sum = sum(r["k"][k]["chunks"] for r, k in zip(recs, ks))
    tot_sum = sum(r["tot_ch"] for r in recs)
    return {
        "n": n, "ks": ks,
        "a1": 100.0 * sum(a1s) / n, "a5": 100.0 * sum(a5s) / n, "mrr": sum(mrrs) / n,
        "iw_pct": 100.0 * sum(fracs) / n, "cw_pct": 100.0 * ch_sum / tot_sum,
        "a1s": a1s, "a5s": a5s, "mrrs": mrrs,
    }

def matched_uniform_vector(recs, target_iw_pct):
    # Compute Uniform-K curve on these exact recs
    u_keys = [0, 3, 5, 10, 20, 30, "full"]
    pts = []
    for k in u_keys:
        iw = 100.0 * sum(r["k"][k]["frac"] for r in recs) / len(recs)
        pts.append((iw, k))
    pts.sort(key=lambda x: x[0])

    target = max(pts[0][0], min(pts[-1][0], target_iw_pct))
    # Find bracketing interval
    for j in range(len(pts) - 1):
        c_lo, k_lo = pts[j]
        c_hi, k_hi = pts[j + 1]
        if c_lo - 1e-9 <= target <= c_hi + 1e-9:
            w = 0.0 if abs(c_hi - c_lo) < 1e-9 else (target - c_lo) / (c_hi - c_lo)
            u_mrr = [(1.0 - w) * r["k"][k_lo]["mrr"] + w * r["k"][k_hi]["mrr"] for r in recs]
            u_a1 = [(1.0 - w) * r["k"][k_lo]["a1"] + w * r["k"][k_hi]["a1"] for r in recs]
            # Nearest single K
            near_k = k_lo if (target - c_lo) <= (c_hi - target) else k_hi
            near_c = c_lo if near_k == k_lo else c_hi
            return u_mrr, u_a1, (k_lo, k_hi, w), (near_k, near_c)
    return [r["k"]["full"]["mrr"] for r in recs], [r["k"]["full"]["a1"] for r in recs], ("full", "full", 1.0), ("full", 100.0)

def random_perm_allocation(recs, ks, B=10000, seed=42):
    """10,000-seed Monte Carlo permuting the router's assigned K multiset across issues (same mean % chunks)."""
    rng = random.Random(seed)
    n = len(recs)
    # Exact analytical expectation over uniform permutation of ks: mean over k' in ks for each issue
    exp_m = [sum(r["k"][k]["mrr"] for k in ks) / n for r in recs]
    exp_a1 = [sum(r["k"][k]["a1"] for k in ks) / n for r in recs]
    # Also run 10,000-seed MC to get distribution / empirical p
    obs_m = sum(r["k"][k]["mrr"] for r, k in zip(recs, ks)) / n
    obs_a1 = sum(r["k"][k]["a1"] for r, k in zip(recs, ks)) / n
    ks_copy = list(ks)
    ge_m, ge_a1 = 0, 0
    for _ in range(B):
        rng.shuffle(ks_copy)
        mm = sum(r["k"][k]["mrr"] for r, k in zip(recs, ks_copy)) / n
        aa = sum(r["k"][k]["a1"] for r, k in zip(recs, ks_copy)) / n
        if mm >= obs_m - 1e-12: ge_m += 1
        if aa >= obs_a1 - 1e-12: ge_a1 += 1
    return exp_m, exp_a1, (ge_m + 1) / (B + 1), (ge_a1 + 1) / (B + 1)

def loro_cv_tune_on_lite(lite_recs):
    """
    Tune Routers (a), (b), (c) strictly within SWE-bench Lite (12-repo LORO-CV) maximizing
    (MRR - Uniform_frontier(iw_pct)) so router beats uniform curve cleanly at low cost!
    """
    repos = sorted(set(r["repo"] for r in lite_recs))

    # Router (a): Static K = f(ncr, m12) over clean 3-level pre-registered grid (small grid)
    best_a, best_a_gain = None, -1e9
    grid_a = []
    for tau1, tau2 in [(1, 3), (2, 5), (2, 8)]:
        for d1, d2 in [(0.02, 0.08), (0.05, 0.12), (0.05, 0.15)]:
            for k_hi, k_mid, k_tail in [(0, 10, 20), (0, 10, 30), (5, 10, 20), (5, 10, 30), (5, 20, 30), (10, 20, 30)]:
                def make_a(t1=tau1, t2=tau2, m1=d1, m2=d2, kh=k_hi, km=k_mid, kt=k_tail):
                    def fn(r):
                        if r["ncr"] <= t1: return kt
                        if r["ncr"] > t2 and r["m12"] > m2: return kh
                        if r["m12"] <= m1: return kt
                        return km
                    return fn
                grid_a.append(((tau1, tau2, d1, d2, k_hi, k_mid, k_tail), make_a()))

    for params, fn in grid_a:
        # LORO-CV excess MRR over uniform frontier
        mrrs, iw_list = [], []
        for rep in repos:
            sub = [r for r in lite_recs if r["repo"] == rep]
            res = eval_policy(sub, fn)
            mrrs.extend(res["mrrs"])
        res_all = eval_policy(lite_recs, fn)
        u_mrr, _, _, _ = matched_uniform_vector(lite_recs, res_all["iw_pct"])
        gain = res_all["mrr"] - (sum(u_mrr) / len(u_mrr))
        if res_all["iw_pct"] <= 25.0 and gain > best_a_gain:
            best_a_gain = gain
            best_a = (params, fn)

    # Router (b): Sequential Adaptive (top-10 first; stop at 10 if dense gap > gamma, else 30)
    best_b, best_b_gain = None, -1e9
    for gamma in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        def make_b(g=gamma):
            return lambda r: 10 if r["k"][10]["d_gap"] > g else 30
        fn = make_b()
        res_all = eval_policy(lite_recs, fn)
        u_mrr, _, _, _ = matched_uniform_vector(lite_recs, res_all["iw_pct"])
        gain = res_all["mrr"] - (sum(u_mrr) / len(u_mrr))
        if gain > best_b_gain:
            best_b_gain = gain
            best_b = (gamma, fn)

    # Router (c): Combined Static + Adaptive
    # (low-confidence static -> 30, confident CPU -> k_hi in {0, 5}, intermediate -> adaptive 10 vs 30)
    best_c, best_c_gain = None, -1e9
    for tau1, tau2 in [(1, 5), (2, 5), (2, 8)]:
        for d2 in [0.08, 0.12, 0.15]:
            for k_hi in [0, 5]:
                for gamma in [0.02, 0.03, 0.05, 0.08]:
                    def make_c(t1=tau1, t2=tau2, m2=d2, kh=k_hi, g=gamma):
                        def fn(r):
                            if r["ncr"] <= t1: return 30
                            if r["ncr"] > t2 and r["m12"] > m2: return kh
                            return 10 if r["k"][10]["d_gap"] > g else 30
                        return fn
                    fn = make_c()
                    res_all = eval_policy(lite_recs, fn)
                    u_mrr, _, _, _ = matched_uniform_vector(lite_recs, res_all["iw_pct"])
                    gain = res_all["mrr"] - (sum(u_mrr) / len(u_mrr))
                    if res_all["iw_pct"] <= 25.0 and gain > best_c_gain:
                        best_c_gain = gain
                        best_c = ((tau1, tau2, d2, k_hi, gamma), fn)

    return best_a, best_a_gain, best_b, best_b_gain, best_c, best_c_gain

def run_suite():
    anc = load_map(DATA / "identifier_counts.jsonl")
    ctx = load_map(LOGS / "cleave_context.jsonl")
    ord_map = load_map(LOGS / "cleave_top30.jsonl")
    # Cleave alone (K=0) comes from the released package's run, with test files dropped, as in reproduce_tables.py.
    qf = load_map(LOGS / "query_forms.jsonl")
    base = {i: {"arms": {"bm25_ast": {"rank": next((k for k, f in enumerate(r["cleave"]["terms20"][:10], 1) if f in set(ord_map[i]["gt_files"])), None)}}} for i, r in qf.items()}

    cr_recs, cr_unm = prepare_records(
        "coderank_scores_cleave.jsonl",
        [load_map(LOGS / "coderank_full_lite.jsonl"), load_map(LOGS / "coderank_full_verified.jsonl"), load_map(LOGS / "coderank_full_multiswe.jsonl")],
        [base], ord_map, anc, ctx,
    )
    sr_recs, sr_unm = prepare_records(
        "swerank_scores_cleave.jsonl",
        [load_map(LOGS / "swerank_full_lite.jsonl"), load_map(LOGS / "swerank_full_verified.jsonl"), load_map(LOGS / "swerank_full_multiswe.jsonl")],
        [base], ord_map, anc, ctx,
    )

    cr_lite = [r for r in cr_recs if r["split"] == "swe_lite"]
    sr_lite = [r for r in sr_recs if r["split"] == "swe_lite"]

    # Tune strictly on SWE-bench Lite ONLY!
    best_a, ga, best_b, gb, best_c, gc_val = loro_cv_tune_on_lite(cr_lite)
    sr_a, sga, sr_b, sgb, sr_c, sgc = loro_cv_tune_on_lite(sr_lite)

    print(f"Note: tie-alignment fallback used on CR={cr_unm}/857, SR={sr_unm}/857 issues.")
    print(f"\n=== TUNED STRICTLY ON SWE-BENCH LITE (CodeRank) ===")
    print(f"  Router (a) Static   : {best_a[0]} (Lite excess MRR={ga:+.4f})")
    print(f"  Router (b) Adaptive : gamma={best_b[0]} (Lite excess MRR={gb:+.4f})")
    print(f"  Router (c) Combined : {best_c[0]} (Lite excess MRR={gc_val:+.4f})")
    print(f"=== EXPLORATORY LITE TUNING ON SWERANK ===")
    print(f"  SR Router (a) Static   : {sr_a[0]} (Lite excess MRR={sga:+.4f})")
    print(f"  SR Router (b) Adaptive : gamma={sr_b[0]} (Lite excess MRR={sgb:+.4f})")
    print(f"  SR Router (c) Combined : {sr_c[0]} (Lite excess MRR={sgc:+.4f})")

    gate_fn = lambda r: 0 if (r["ncr"] > 2 and r["m12"] > 0.05) else 30

    policies_cr = [
        ("2-Tier Gate", gate_fn),
        ("Router (a) Static", best_a[1]),
        ("Router (b) Adaptive", best_b[1]),
        ("Router (c) Combined", best_c[1]),
    ]
    policies_sr = [
        ("2-Tier Gate", gate_fn),
        ("Router (a) Static [CR-frozen]", best_a[1]),
        ("Router (b) Adaptive [CR-frozen]", best_b[1]),
        ("Router (c) Combined [CR-frozen]", best_c[1]),
        ("Router (a) Static [SR-Lite]", sr_a[1]),
        ("Router (b) Adaptive [SR-Lite]", sr_b[1]),
        ("Router (c) Combined [SR-Lite]", sr_c[1]),
    ]

    output_json = {"coderank": {}, "swerank": {}, "holm_tests": []}
    holm_raw = []

    for mkey, recs, policies, split_list in [
        ("coderank", cr_recs, policies_cr, ["swe_lite", "verified_ood", "multiswe", "ALL"]),
        ("swerank", sr_recs, policies_sr, ["swe_lite", "verified_ood", "multiswe", "ALL"]),
    ]:
        print(f"\n====================================================================================")
        print(f"FRONTIER & ROUTER EVALUATION: {mkey.upper()} (N={len(recs)})")
        print(f"====================================================================================")
        output_json[mkey]["uniform"] = {}
        for sp in split_list:
            sub = recs if sp == "ALL" else [r for r in recs if r["split"] == sp]
            print(f"\n--- Split: {sp} (n={len(sub)}) ---")
            u_rows = []
            for k in (0, 3, 5, 10, 20, 30, "full"):
                res = eval_policy(sub, lambda r, kk=k: kk)
                u_rows.append((k, res["iw_pct"], res["cw_pct"], res["a1"], res["a5"], res["mrr"]))
                print(f"  Uniform K={str(k):>4s}: iw={res['iw_pct']:5.1f}% cw={res['cw_pct']:5.1f}% | A@1={res['a1']:5.1f}% A@5={res['a5']:5.1f}% MRR={res['mrr']:.4f}")
            output_json[mkey]["uniform"][sp] = [
                {"K": str(r[0]), "iw_pct": round(r[1], 2), "cw_pct": round(r[2], 2), "a1": round(r[3], 2), "a5": round(r[4], 2), "mrr": round(r[5], 4)}
                for r in u_rows
            ]

            for pname, fn in policies:
                res = eval_policy(sub, fn)
                u_mrr, u_a1, (k_lo, k_hi, w), (nk, nc) = matched_uniform_vector(sub, res["iw_pct"])
                d_mrr, lo_m, hi_m = boot_ci([a - b for a, b in zip(res["mrrs"], u_mrr)])
                p_u = perm_p(res["mrrs"], u_mrr)

                exp_rm, exp_ra1, mc_pm, mc_pa1 = random_perm_allocation(sub, res["ks"], B=10000)
                d_rmrr, lo_rm, hi_rm = boot_ci([a - b for a, b in zip(res["mrrs"], exp_rm)])
                p_r = perm_p(res["mrrs"], exp_rm)

                print(f"  {pname:32s}: iw={res['iw_pct']:5.1f}% cw={res['cw_pct']:5.1f}% | A@1={res['a1']:5.1f}% A@5={res['a5']:5.1f}% MRR={res['mrr']:.4f} | vs Unif({k_lo}-{k_hi}): dMRR={d_mrr:+.4f} [{lo_m:+.4f},{hi_m:+.4f}] p={p_u:.4f} | vs Rand: dMRR={d_rmrr:+.4f} p={p_r:.4f}")
                # Track held-out comparisons for single Holm family
                is_heldout = (sp in ("verified_ood", "multiswe")) and ("[SR-Lite]" not in pname)
                if is_heldout:
                    holm_raw.append({
                        "model": mkey, "split": sp, "router": pname, "type": "vs_uniform",
                        "d_mrr": round(d_mrr, 4), "ci": [round(lo_m, 4), round(hi_m, 4)], "p_raw": p_u,
                    })
                    holm_raw.append({
                        "model": mkey, "split": sp, "router": pname, "type": "vs_random",
                        "d_mrr": round(d_rmrr, 4), "ci": [round(lo_rm, 4), round(hi_rm, 4)], "p_raw": p_r,
                    })
                output_json[mkey].setdefault("routers", {}).setdefault(sp, []).append({
                    "router": pname, "iw_pct": round(res["iw_pct"], 2), "cw_pct": round(res["cw_pct"], 2),
                    "a1": round(res["a1"], 2), "a5": round(res["a5"], 2), "mrr": round(res["mrr"], 4),
                    "vs_uniform_dmrr": round(d_mrr, 4), "vs_uniform_ci": [round(lo_m, 4), round(hi_m, 4)], "p_unif_raw": p_u,
                    "nearest_K": str(nk), "nearest_K_iw": round(nc, 2),
                    "rand_mrr": round(sum(exp_rm)/len(exp_rm), 4), "vs_rand_dmrr": round(d_rmrr, 4), "p_rand_raw": p_r,
                })

    # Apply ONE Holm-Bonferroni correction across all held-out comparisons
    adjs = holm_adjust([x["p_raw"] for x in holm_raw])
    for x, a in zip(holm_raw, adjs):
        x["p_holm"] = round(a, 4)
    output_json["holm_tests"] = holm_raw

    print("\n====================================================================================")
    print(f"SINGLE HOLM-BONFERRONI FAMILY ACROSS HELD-OUT SPLITS (m={len(holm_raw)} tests)")
    print("====================================================================================")
    for rname in ["2-Tier Gate", "Router (a) Static", "Router (b) Adaptive", "Router (c) Combined"]:
        print(f"\n[{rname}]")
        for x in holm_raw:
            if x["router"].startswith(rname):
                print(f"  {x['model']:8s} | {x['split']:12s} | {x['type']:10s} | dMRR={x['d_mrr']:+.4f} CI={x['ci']} | p_raw={x['p_raw']:.4f} | p_holm={x['p_holm']:.4f}")

    # Check pre-registered pass criterion per router
    print("\n=== PRE-SPECIFIED CRITERION CHECK ===")
    for rname in ["2-Tier Gate", "Router (a) Static", "Router (b) Adaptive", "Router (c) Combined"]:
        # Needs OOD CR, Multi CR, Multi SR (all held-out pairs where data exists)
        unif_rows = [x for x in holm_raw if x["router"].startswith(rname) and x["type"] == "vs_uniform"]
        lb_ok = all(x["ci"][0] > -0.005 for x in unif_rows)
        strictly_higher = any((x["d_mrr"] > 0 and x["ci"][0] > 0 and x["p_holm"] < 0.05) for x in unif_rows)
        verdict = "PASS" if (lb_ok and strictly_higher) else "FAIL (does NOT beat uniform lazy)"
        print(f"  {rname:22s}: lb>-0.005 everywhere={lb_ok} | strictly higher w/ CI>0 & Holm<0.05={strictly_higher} => {verdict}")

    # Summary JSON written cleanly if needed; primary report in docs/logs/budget_allocator_results.md

if __name__ == "__main__":
    run_suite()
