#!/usr/bin/env python3
"""
Analyze Lazy Top-30 Dense Reranking (CodeRankEmbed 857 + SweRankEmbed-Small 450):
1. Split & Pooled comparison vs Full-Repo (Acc@1, Acc@5, MRR, % chunks, MRR/Acc@5 retention).
2. Retention by n_code_repo bin (0, 1, 2, 3-5, 6-10, 11+, <=2, >2).
3. 3-Tier Regime-Adaptive Cascade & 2-Tier Lazy Cascade vs Always-CPU, Random, Dual-Signal(Full), Always-GPU.
4. Cold-repo wall-clock comparison (CPU build + locate + Lazy Top-30 GPU vs Full-Repo GPU).
"""
import json, random
from collections import defaultdict
from pathlib import Path
import numpy as np

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
LOGS = Path("/home/naren/projects/cleave/docs/logs")
DATA = Path("/home/naren/projects/cleave/data")
load_map = lambda p: {r["instance_id"]: r for r in [json.loads(l) for l in p.read_text().splitlines() if l.strip()]}

def perm_p(a, b, B=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    obs = abs(sum(d))
    if obs == 0: return 1.0
    rng = random.Random(seed)
    return (sum(1 for _ in range(B) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12) + 1) / (B + 1)

def mrr_of(rk): return (1.0 / rk) if (rk is not None and rk <= 10) else 0.0

def bin_of(ncr):
    if ncr == 0: return "0"
    if ncr == 1: return "1"
    if ncr == 2: return "2"
    if ncr <= 5: return "3-5"
    if ncr <= 10: return "6-10"
    return "11+"

def analyze_model(name, lazy_path, full_maps, cpu_maps, anc, ctx, splits):
    lazy = load_map(lazy_path)
    full = {}
    for fm in full_maps: full.update(fm)
    cpu = {}
    for cm in cpu_maps: cpu.update(cm)

    print(f"\n====================================================================================")
    print(f"MODEL: {name} (N={len(lazy)})")
    print(f"====================================================================================")
    for sp in splits + ["ALL"]:
        ids = [i for i, r in lazy.items() if (sp == "ALL" or r["split"] == sp)]
        n = len(ids)
        ch_pct = 100.0 * sum(lazy[i]["cand_chunks"] / lazy[i]["total_chunks"] for i in ids) / n
        f_a1 = 100 * sum(full[i]["dense"]["f1"] for i in ids) / n
        f_a5 = 100 * sum(full[i]["dense"]["f5"] for i in ids) / n
        f_mrr = sum(full[i]["dense"]["mrr"] for i in ids) / n

        l_a1 = 100 * sum(lazy[i]["rerank"]["f1"] for i in ids) / n
        l_a5 = 100 * sum(lazy[i]["rerank"]["f5"] for i in ids) / n
        l_mrr = sum(lazy[i]["rerank"]["mrr"] for i in ids) / n

        p_mrr = perm_p([lazy[i]["rerank"]["mrr"] for i in ids], [full[i]["dense"]["mrr"] for i in ids])
        print(f"  [{sp:12s} n={n:3d} | chunks={ch_pct:4.1f}%] Full={f_a1:5.1f}%/{f_a5:5.1f}%/{f_mrr:.4f} | Lazy30={l_a1:5.1f}%/{l_a5:5.1f}%/{l_mrr:.4f} | Ret: A@5={100*l_a5/f_a5:5.1f}% MRR={100*l_mrr/f_mrr:5.1f}% (p={p_mrr:.4f})")

    print(f"\n--- {name}: Retention by n_code_repo Bin ---")
    by_b = defaultdict(list)
    for i in lazy:
        ncr = anc[i]["n_code_repo"]
        by_b[bin_of(ncr)].append(i)
        by_b["<=2" if ncr <= 2 else ">2"].append(i)
    for b in ["0", "1", "2", "3-5", "6-10", "11+", "<=2", ">2"]:
        ids = by_b[b]
        n = len(ids)
        ch_pct = 100.0 * sum(lazy[i]["cand_chunks"] / lazy[i]["total_chunks"] for i in ids) / n
        f_a1 = 100 * sum(full[i]["dense"]["f1"] for i in ids) / n
        f_a5 = 100 * sum(full[i]["dense"]["f5"] for i in ids) / n
        f_mrr = sum(full[i]["dense"]["mrr"] for i in ids) / n
        l_a1 = 100 * sum(lazy[i]["rerank"]["f1"] for i in ids) / n
        l_a5 = 100 * sum(lazy[i]["rerank"]["f5"] for i in ids) / n
        l_mrr = sum(lazy[i]["rerank"]["mrr"] for i in ids) / n
        print(f"  ncr={b:4s} (n={n:3d}, ch={ch_pct:4.1f}%): Full={f_a1:5.1f}/{f_a5:5.1f}/{f_mrr:.4f} | Lazy30={l_a1:5.1f}/{l_a5:5.1f}/{l_mrr:.4f} | Ret: A@5={100*l_a5/f_a5:5.1f}% MRR={100*l_mrr/f_mrr:5.1f}%")

    print(f"\n--- {name}: 3-Tier & 2-Tier Regime-Adaptive Cascade (tau=2, delta=0.05) ---")
    for sp in splits + ["ALL"]:
        ids = [i for i, r in lazy.items() if (sp == "ALL" or r["split"] == sp)]
        n = len(ids)
        c_m = [mrr_of(cpu[i]["arms"]["bm25_ast"]["rank"]) for i in ids]
        c_a1 = [1 if cpu[i]["arms"]["bm25_ast"]["rank"] == 1 else 0 for i in ids]
        c_a5 = [1 if (cpu[i]["arms"]["bm25_ast"]["rank"] is not None and cpu[i]["arms"]["bm25_ast"]["rank"] <= 5) else 0 for i in ids]

        # Dual-Signal Full (Tier 0: 0%, Tier 1+2: 100%)
        ds_full_m, ds_full_a1, ds_full_a5, ds_full_ch = [], [], [], []
        # 3-Tier (Tier 0: CPU 0%, Tier 1: Lazy30 ~22%, Tier 2: Full 100%)
        t3_m, t3_a1, t3_a5, t3_ch = [], [], [], []
        # 2-Tier Lazy (Tier 0: CPU 0%, Tier 1+2: Lazy30 ~24%)
        t2_m, t2_a1, t2_a5, t2_ch = [], [], [], []

        for idx_i, i in enumerate(ids):
            ncr = anc[i]["n_code_repo"]
            m12 = ctx[i]["loc_feats"]["margin12"]
            l_pct = lazy[i]["cand_chunks"] / lazy[i]["total_chunks"]
            if ncr > 2 and m12 > 0.05:
                # Tier 0
                for arr_m, arr_a1, arr_a5, arr_ch in [(ds_full_m, ds_full_a1, ds_full_a5, ds_full_ch), (t3_m, t3_a1, t3_a5, t3_ch), (t2_m, t2_a1, t2_a5, t2_ch)]:
                    arr_m.append(c_m[idx_i]); arr_a1.append(c_a1[idx_i]); arr_a5.append(c_a5[idx_i]); arr_ch.append(0.0)
            elif ncr > 2:
                # Tier 1
                ds_full_m.append(full[i]["dense"]["mrr"]); ds_full_a1.append(full[i]["dense"]["f1"]); ds_full_a5.append(full[i]["dense"]["f5"]); ds_full_ch.append(1.0)
                t3_m.append(lazy[i]["rerank"]["mrr"]); t3_a1.append(lazy[i]["rerank"]["f1"]); t3_a5.append(lazy[i]["rerank"]["f5"]); t3_ch.append(l_pct)
                t2_m.append(lazy[i]["rerank"]["mrr"]); t2_a1.append(lazy[i]["rerank"]["f1"]); t2_a5.append(lazy[i]["rerank"]["f5"]); t2_ch.append(l_pct)
            else:
                # Tier 2
                ds_full_m.append(full[i]["dense"]["mrr"]); ds_full_a1.append(full[i]["dense"]["f1"]); ds_full_a5.append(full[i]["dense"]["f5"]); ds_full_ch.append(1.0)
                t3_m.append(full[i]["dense"]["mrr"]); t3_a1.append(full[i]["dense"]["f1"]); t3_a5.append(full[i]["dense"]["f5"]); t3_ch.append(1.0)
                t2_m.append(lazy[i]["rerank"]["mrr"]); t2_a1.append(lazy[i]["rerank"]["f1"]); t2_a5.append(lazy[i]["rerank"]["f5"]); t2_ch.append(l_pct)

        p_t3 = perm_p(t3_m, c_m)
        p_t2 = perm_p(t2_m, c_m)
        print(f"  [{sp:12s}]")
        print(f"    Dual-Full : A@1={100*sum(ds_full_a1)/n:5.1f}% A@5={100*sum(ds_full_a5)/n:5.1f}% MRR={sum(ds_full_m)/n:.4f} | Chunks={100*sum(ds_full_ch)/n:4.1f}%")
        print(f"    3-Tier    : A@1={100*sum(t3_a1)/n:5.1f}% A@5={100*sum(t3_a5)/n:5.1f}% MRR={sum(t3_m)/n:.4f} | Chunks={100*sum(t3_ch)/n:4.1f}% (vs CPU p={p_t3:.4f})")
        print(f"    2-TierLazy: A@1={100*sum(t2_a1)/n:5.1f}% A@5={100*sum(t2_a5)/n:5.1f}% MRR={sum(t2_m)/n:.4f} | Chunks={100*sum(t2_ch)/n:4.1f}% (vs CPU p={p_t2:.4f})")

    # Cold-repo wall-clock stats (is_cold_repo=True)
    cold_rows = [r for r in lazy.values() if r.get("is_cold_repo")]
    print(f"\n--- {name}: Cold First-Commit Timings (n_repos={len(cold_rows)}) ---")
    print(f"  Mean cpu_build={np.mean([r['cpu_build_ms'] for r in cold_rows]):.1f}ms | locate={np.mean([r['locate_ms'] for r in cold_rows]):.1f}ms | gpu_enc={np.mean([r['gpu_enc_ms'] for r in cold_rows]):.1f}ms | query={np.mean([r['query_ms'] for r in cold_rows]):.1f}ms")
    for sp in splits:
        sr = [r for r in cold_rows if r["split"] == sp]
        if sr:
            tot = [r["cpu_build_ms"] + r["locate_ms"] + r["gpu_enc_ms"] + r["query_ms"] for r in sr]
            print(f"  [{sp:12s} n={len(sr)}]: total_lazy_cold mean={np.mean(tot):.1f}ms (gpu_enc={np.mean([r['gpu_enc_ms'] for r in sr]):.1f}ms)")

def main():
    anc = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ctx = load_map(LOGS / "ctx_bm25ast_and_scores_857.jsonl")
    sw = load_map(LOGS / "swebench_300_results.jsonl")
    ood = {**load_map(LOGS / "swebench_verified_ood_django.jsonl"), **load_map(LOGS / "swebench_verified_ood_other.jsonl")}
    ms = load_map(LOGS / "multiswe_results.jsonl")

    sr_sw = load_map(LOGS / "swerank_fullfile_swebench_results.jsonl")
    sr_ms = load_map(LOGS / "swerank_fullfile_multiswe_results.jsonl")
    cr_sw = load_map(LOGS / "coderank_fullfile_swebench_results.jsonl")
    cr_ood = load_map(LOGS / "coderank_fullfile_ood_results.jsonl")
    cr_ms = load_map(LOGS / "coderank_fullfile_multiswe_results.jsonl")

    analyze_model("SweRankEmbed-Small", SCRATCH / "lazy_top30_swerank.jsonl", [sr_sw, sr_ms], [sw, ms], anc, ctx, ["swe_lite", "multiswe"])
    analyze_model("CodeRankEmbed", SCRATCH / "lazy_top30_coderank.jsonl", [cr_sw, cr_ood, cr_ms], [sw, ood, ms], anc, ctx, ["swe_lite", "verified_ood", "multiswe"])

if __name__ == "__main__":
    main()
