#!/usr/bin/env python3
"""
Instant checks (Items 2, 3, 4) from saved logs:
- Item 2: Gate-Randomization Control (both full gate randomization at Lazy30, and within-high-anchor margin12 randomization)
- Item 3: Repo-Size Bins (<500, 500-1500, 1500-3500, >3500 chunks) for K=10/20/30 recall & % chunks
- Item 4: Paired 2-Tier vs 3-Tier MRR test + 95% paired bootstrap CI
"""
import json, random
from collections import defaultdict
from pathlib import Path
import numpy as np

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
LOGS = Path("/home/naren/projects/cleave/docs/logs")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}
mrr_of = lambda rk: (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def perm_p(a, b, B=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0: return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)

def boot_ci(diffs, B=10000, seed=42):
    arr = np.array(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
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
    cone = load_map(LOGS / "cpu_cone_and_slice_857.jsonl")

    print("=== ITEM 2 & 4: GATE-RANDOMIZATION & 2-TIER vs 3-TIER PAIRED TEST + CI ===")
    for mname, lazy, full in [("CodeRankEmbed (N=857)", cr_lazy, cr_full), ("SweRankEmbed-Small (N=450)", sr_lazy, sr_full)]:
        ids = sorted(lazy.keys())
        n = len(ids)
        mc = [mrr_of(cpu[i]["arms"]["bm25_ast"]["rank"]) for i in ids]
        fc = [1 if cpu[i]["arms"]["bm25_ast"]["rank"] == 1 else 0 for i in ids]
        ml = [lazy[i]["rerank"]["mrr"] for i in ids]
        fl = [lazy[i]["rerank"]["f1"] for i in ids]
        mf = [full[i]["dense"]["mrr"] for i in ids]
        ff = [full[i]["dense"]["f1"] for i in ids]

        t2_m, t2_a1, t3_m, t3_a1 = [], [], [], []
        hi_idx, hi_routed = [], 0
        k_gate = 0
        for idx_i, i in enumerate(ids):
            ncr = anc[i]["n_code_repo"]
            m12 = ctx[i]["loc_feats"]["margin12"]
            if ncr > 2 and m12 > 0.05:
                t2_m.append(mc[idx_i]); t2_a1.append(fc[idx_i])
                t3_m.append(mc[idx_i]); t3_a1.append(fc[idx_i])
                hi_idx.append(idx_i)
            elif ncr > 2:
                k_gate += 1; hi_routed += 1
                t2_m.append(ml[idx_i]); t2_a1.append(fl[idx_i])
                t3_m.append(ml[idx_i]); t3_a1.append(fl[idx_i])
                hi_idx.append(idx_i)
            else:
                k_gate += 1
                t2_m.append(ml[idx_i]); t2_a1.append(fl[idx_i])
                t3_m.append(mf[idx_i]); t3_a1.append(ff[idx_i])

        # Gate-randomization 1: randomize which k_gate/n issues get Lazy30 vs CPU
        p_q = k_gate / n
        gr_all_m = [(1.0 - p_q) * mc[j] + p_q * ml[j] for j in range(n)]
        gr_all_a1 = [(1.0 - p_q) * fc[j] + p_q * fl[j] for j in range(n)]
        # Gate-randomization 2: fix ncr<=2 to Lazy30, randomize margin12 among ncr>2 (hi_routed / len(hi_idx))
        p_hi = hi_routed / len(hi_idx)
        hi_set = set(hi_idx)
        gr_hi_m = [((1.0 - p_hi) * mc[j] + p_hi * ml[j]) if j in hi_set else ml[j] for j in range(n)]
        gr_hi_a1 = [((1.0 - p_hi) * fc[j] + p_hi * fl[j]) if j in hi_set else fl[j] for j in range(n)]

        d_23, lo_23, hi_23 = boot_ci([a - b for a, b in zip(t2_m, t3_m)])
        p_23 = perm_p(t2_m, t3_m)

        print(f"\n[{mname}] (k_gate={k_gate}/{n}, hi_routed={hi_routed}/{len(hi_idx)})")
        print(f"  2-Tier Lazy     : A@1={100*sum(t2_a1)/n:5.1f}% MRR={sum(t2_m)/n:.4f}")
        print(f"  GateRand(All)   : A@1={100*sum(gr_all_a1)/n:5.1f}% MRR={sum(gr_all_m)/n:.4f} | p_perm A@1={perm_p(t2_a1, gr_all_a1):.4f} MRR={perm_p(t2_m, gr_all_m):.4f}")
        print(f"  GateRand(Margin): A@1={100*sum(gr_hi_a1)/n:5.1f}% MRR={sum(gr_hi_m)/n:.4f} | p_perm A@1={perm_p(t2_a1, gr_hi_a1):.4f} MRR={perm_p(t2_m, gr_hi_m):.4f}")
        print(f"  2-Tier vs 3-Tier: dMRR={d_23:+.4f} 95%CI [{lo_23:+.4f}, {hi_23:+.4f}], p_perm={p_23:.4f}")

    print("\n=== ITEM 3: REPO-SIZE BINS FOR RECALL AND % CHUNKS (N=857) ===")
    def rbin(ch):
        if ch < 500: return "<500"
        if ch < 1500: return "500-1500"
        if ch <= 3500: return "1500-3500"
        return ">3500"

    by_rb = defaultdict(list)
    for i, r in cone.items():
        by_rb[rbin(r["total_chunks"])].append(r)

    for b in ["<500", "500-1500", "1500-3500", ">3500"]:
        sub = by_rb[b]
        n = len(sub)
        r10 = 100 * sum(x["cone"]["10"]["topk_hit"] for x in sub) / n
        c10 = 100 * sum(x["cone"]["10"]["topk_pct"] for x in sub) / n
        r20 = 100 * sum(x["cone"]["20"]["topk_hit"] for x in sub) / n
        c20 = 100 * sum(x["cone"]["20"]["topk_pct"] for x in sub) / n
        r30 = 100 * sum(x["cone"]["30"]["topk_hit"] for x in sub) / n
        c30 = 100 * sum(x["cone"]["30"]["topk_pct"] for x in sub) / n
        print(f"  chunks={b:9s} (n={n:3d}): K=10 {r10:5.1f}% ({c10:4.1f}%) | K=20 {r20:5.1f}% ({c20:4.1f}%) | K=30 {r30:5.1f}% ({c30:4.1f}%)")

if __name__ == "__main__":
    main()
