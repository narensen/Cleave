#!/usr/bin/env python3
"""
60-second verification script on saved logs before locking paper/main.tex:
1. Issue-weighted vs chunk-weighted % chunks for Lazy Top-30.
2. Tail (n_code_repo <= 2) retention for CodeRank (n=160) & SweRank (n=111).
3. 95% paired bootstrap CIs (10,000 resamples, seed=42) on delta_MRR = MRR_Lazy - MRR_Full.
4. Matched-chunk random routing controls for 2-Tier Lazy and 3-Tier Cascade.
5. Exact break-even K* with cleave locate p50 vs search p50.
"""
import json, random
from pathlib import Path
import numpy as np

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
LOGS = Path("/home/naren/projects/cleave/docs/logs")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}

def mrr_of(rk): return (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def perm_p(a, b, B=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0: return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)

def boot_ci(diffs, B=10000, seed=42):
    arr = np.array(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(B, n))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def main():
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(LOGS / "ctx_bm25ast_and_scores_857.jsonl")
    sw = load_map(LOGS / "swebench_300_results.jsonl")
    ood = {**load_map(LOGS / "swebench_verified_ood_django.jsonl"), **load_map(LOGS / "swebench_verified_ood_other.jsonl")}
    ms = load_map(LOGS / "multiswe_results.jsonl")
    cpu = {**sw, **ood, **ms}

    sr_full = {**load_map(LOGS / "swerank_fullfile_swebench_results.jsonl"), **load_map(LOGS / "swerank_fullfile_multiswe_results.jsonl")}
    cr_full = {**load_map(LOGS / "coderank_fullfile_swebench_results.jsonl"), **load_map(LOGS / "coderank_fullfile_ood_results.jsonl"), **load_map(LOGS / "coderank_fullfile_multiswe_results.jsonl")}
    sr_lazy = load_map(LOGS / "lazy_top30_swerank.jsonl")
    cr_lazy = load_map(LOGS / "lazy_top30_coderank.jsonl")

    print("=== 1. ISSUE-WEIGHTED vs CHUNK-WEIGHTED % CHUNKS & 95% PAIRED BOOTSTRAP CIs (Delta MRR = Lazy - Full) ===")
    for mname, lazy, full, splits in [
        ("SweRankEmbed-Small", sr_lazy, sr_full, ["swe_lite", "multiswe", "ALL"]),
        ("CodeRankEmbed", cr_lazy, cr_full, ["swe_lite", "verified_ood", "multiswe", "ALL"]),
    ]:
        print(f"\n[{mname}]")
        for sp in splits:
            ids = [i for i, r in lazy.items() if (sp == "ALL" or r["split"] == sp)]
            iw = 100.0 * sum(lazy[i]["cand_chunks"] / lazy[i]["total_chunks"] for i in ids) / len(ids)
            cw = 100.0 * sum(lazy[i]["cand_chunks"] for i in ids) / sum(lazy[i]["total_chunks"] for i in ids)
            diffs = [lazy[i]["rerank"]["mrr"] - full[i]["dense"]["mrr"] for i in ids]
            mean_d, lo, hi = boot_ci(diffs)
            print(f"  {sp:12s} (n={len(ids):3d}): issue_wt={iw:4.1f}% | chunk_wt={cw:4.1f}% | dMRR={mean_d:+.4f} 95%CI [{lo:+.4f}, {hi:+.4f}]")

        # Tail n_code_repo <= 2
        tail = [i for i in lazy if anc[i]["n_code_repo"] <= 2]
        hi_anc = [i for i in lazy if anc[i]["n_code_repo"] > 2]
        for lbl, sub in [("Tail (ncr<=2)", tail), ("High (ncr>2)", hi_anc)]:
            iw = 100.0 * sum(lazy[i]["cand_chunks"] / lazy[i]["total_chunks"] for i in sub) / len(sub)
            f_m = sum(full[i]["dense"]["mrr"] for i in sub) / len(sub)
            l_m = sum(lazy[i]["rerank"]["mrr"] for i in sub) / len(sub)
            mean_d, lo, hi = boot_ci([lazy[i]["rerank"]["mrr"] - full[i]["dense"]["mrr"] for i in sub])
            print(f"  {lbl:14s} (n={len(sub):3d}, iw={iw:4.1f}%): Full={f_m:.4f} Lazy={l_m:.4f} ({100*l_m/f_m:5.1f}%) | dMRR={mean_d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    print("\n=== 2. MATCHED-CHUNK RANDOM ROUTING CONTROLS FOR 2-TIER LAZY & 3-TIER CASCADE ===")
    # Compare cascade against random routing that routes the exact same fraction of chunks (or issues) to Full-Repo vs CPU,
    # AND random routing over Lazy30 vs CPU at matched GPU query fraction!
    for mname, lazy, full in [("CodeRankEmbed (N=857)", cr_lazy, cr_full), ("SweRankEmbed-Small (N=450)", sr_lazy, sr_full)]:
        ids = sorted(lazy.keys())
        n = len(ids)
        mc = [mrr_of(cpu[i]["arms"]["bm25_ast"]["rank"]) for i in ids]
        fc = [1 if cpu[i]["arms"]["bm25_ast"]["rank"] == 1 else 0 for i in ids]
        ml = [lazy[i]["rerank"]["mrr"] for i in ids]
        fl = [lazy[i]["rerank"]["f1"] for i in ids]
        mf = [full[i]["dense"]["mrr"] for i in ids]
        ff = [full[i]["dense"]["f1"] for i in ids]

        t2_m, t2_a1, t2_ch = [], [], []
        t3_m, t3_a1, t3_ch = [], [], []
        k_gate = 0
        for idx_i, i in enumerate(ids):
            ncr = anc[i]["n_code_repo"]
            m12 = ctx[i]["loc_feats"]["margin12"]
            lp = lazy[i]["cand_chunks"] / lazy[i]["total_chunks"]
            if ncr > 2 and m12 > 0.05:
                t2_m.append(mc[idx_i]); t2_a1.append(fc[idx_i]); t2_ch.append(0.0)
                t3_m.append(mc[idx_i]); t3_a1.append(fc[idx_i]); t3_ch.append(0.0)
            elif ncr > 2:
                k_gate += 1
                t2_m.append(ml[idx_i]); t2_a1.append(fl[idx_i]); t2_ch.append(lp)
                t3_m.append(ml[idx_i]); t3_a1.append(fl[idx_i]); t3_ch.append(lp)
            else:
                k_gate += 1
                t2_m.append(ml[idx_i]); t2_a1.append(fl[idx_i]); t2_ch.append(lp)
                t3_m.append(mf[idx_i]); t3_a1.append(ff[idx_i]); t3_ch.append(1.0)

        p2_ch = sum(t2_ch) / n
        p3_ch = sum(t3_ch) / n
        # Matched-chunk random control (full-repo dense with probability p_ch, CPU with probability 1-p_ch)
        rand2_m = [(1.0 - p2_ch) * mc[j] + p2_ch * mf[j] for j in range(n)]
        rand2_a1 = [(1.0 - p2_ch) * fc[j] + p2_ch * ff[j] for j in range(n)]
        rand3_m = [(1.0 - p3_ch) * mc[j] + p3_ch * mf[j] for j in range(n)]
        rand3_a1 = [(1.0 - p3_ch) * fc[j] + p3_ch * ff[j] for j in range(n)]

        print(f"\n[{mname}]")
        print(f"  2-Tier Lazy ({100*p2_ch:4.1f}% ch): A@1={100*sum(t2_a1)/n:4.1f}% MRR={sum(t2_m)/n:.4f} | MatchChunkRand: A@1={100*sum(rand2_a1)/n:4.1f}% MRR={sum(rand2_m)/n:.4f} | p_perm A@1={perm_p(t2_a1, rand2_a1):.4f} MRR={perm_p(t2_m, rand2_m):.4f}")
        print(f"  3-Tier      ({100*p3_ch:4.1f}% ch): A@1={100*sum(t3_a1)/n:4.1f}% MRR={sum(t3_m)/n:.4f} | MatchChunkRand: A@1={100*sum(rand3_a1)/n:4.1f}% MRR={sum(rand3_m)/n:.4f} | p_perm A@1={perm_p(t3_a1, rand3_a1):.4f} MRR={perm_p(t3_m, rand3_m):.4f}")

    print("\n=== 3. BREAK-EVEN K* USING cleave locate p50 ===")
    # K* = (T_cold_dense - T_cold_cpu) / (t_warm_cpu - t_warm_dense)
    # sympy: T_cold_dense=91855.9, T_cold_cpu=3505.9, locate_p50=448.1, search_p50=364.7, dense_q=15.7 (OOD mean) / 20.0
    for repo, t_d, t_c, loc_p50, src_p50, q_d in [
        ("sympy/sympy", 91855.9, 3505.9, 448.1, 364.7, 15.7),
        ("tokio-rs/tokio", 34310.5, 831.3, 73.3, 58.9, 19.4),
    ]:
        k_loc = (t_d - t_c) / (loc_p50 - q_d)
        k_src = (t_d - t_c) / (src_p50 - q_d)
        print(f"  {repo:16s}: K*(locate p50={loc_p50}ms, q_d={q_d}ms) = {k_loc:.0f} | K*(search p50={src_p50}ms) = {k_src:.0f}")

if __name__ == "__main__":
    main()
