#!/usr/bin/env python3
"""
Canonical reconciliation of all offline tables, Holm families, Oracle cells,
any-gold vs. all-gold recall, and candidate-generator ablations directly from
raw JSONL logs under docs/logs/ and data/.

Uses relative repository paths only.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "docs" / "logs"
DATA = ROOT / "data"
OUT_JSON = LOGS / "reconciled_final_tables.json"


def load_map(path: Path) -> dict[str, dict]:
    return {r["instance_id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def mrr_of(rk: int | None) -> float:
    return (1.0 / rk) if (rk is not None and rk <= 10) else 0.0


def boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def perm_p(a: list[float], b: list[float], n_perm: int = 10000, seed: int = 42) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perms = np.abs((signs * d[None, :]).mean(axis=1))
    return float((int(np.sum(perms >= obs - 1e-12)) + 1) / (n_perm + 1))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running = 0.0
    for rank0, (orig_i, p) in enumerate(indexed):
        running = max(running, min(1.0, p * (m - rank0)))
        adj[orig_i] = running
    return adj


def main() -> None:
    ord_map = load_map(LOGS / "top30_ordered_chunks_857.jsonl")
    anc_map = load_map(DATA / "non_oracle_anchors_857.jsonl")
    ctx_map = load_map(LOGS / "ctx_bm25ast_and_scores_857.jsonl")

    cpu_lite = load_map(LOGS / "swebench_300_results.jsonl")
    cpu_ood = {
        **load_map(LOGS / "swebench_verified_ood_django.jsonl"),
        **load_map(LOGS / "swebench_verified_ood_other.jsonl"),
    }
    cpu_ms = load_map(LOGS / "multiswe_results.jsonl")
    cpu_all = {**cpu_lite, **cpu_ood, **cpu_ms}

    cr_full = {
        **load_map(LOGS / "coderank_fullfile_swebench_results.jsonl"),
        **load_map(LOGS / "coderank_fullfile_ood_results.jsonl"),
        **load_map(LOGS / "coderank_fullfile_multiswe_results.jsonl"),
    }
    sr_full = {
        **load_map(LOGS / "swerank_fullfile_swebench_results.jsonl"),
        **load_map(LOGS / "swerank_fullfile_multiswe_results.jsonl"),
    }
    cr_lazy = load_map(LOGS / "lazy_top30_coderank.jsonl")
    sr_lazy = load_map(LOGS / "lazy_top30_swerank.jsonl")

    bm25src_cands = load_map(LOGS / "bm25src_top30_cands_857.jsonl")
    bm25src_cr = load_map(LOGS / "lazy_bm25src_coderank.jsonl")
    bm25src_sr = load_map(LOGS / "lazy_bm25src_swerank.jsonl")

    # 1. Check canonical CodeRank K=30 MRR directly from lazy_top30_coderank.jsonl vs ordered top30
    direct_k30_mrrs = []
    ordered_k30_mrrs = []
    diff_ids = []
    for iid in sorted(cr_lazy):
        lr = cr_lazy[iid]
        gt = set(ord_map[iid]["gt_files"])
        # Direct from lazy_top30_coderank.jsonl's own rerank field & top30_scores
        direct_mrr = float(lr["rerank"]["mrr"])
        direct_k30_mrrs.append(direct_mrr)
        # Re-ranked from top30_ordered_chunks_857 filtered by top30_scores
        scores = lr["top30_scores"]
        sub = [r for r, _ in ord_map[iid]["top30"] if r in scores][:30]
        ranked = sorted(sub, key=lambda r: (-scores[r], r))
        rk = next((idx for idx, r in enumerate(ranked[:10], 1) if r in gt), None)
        ord_mrr = mrr_of(rk)
        ordered_k30_mrrs.append(ord_mrr)
        if abs(direct_mrr - ord_mrr) > 1e-9:
            diff_ids.append((iid, direct_mrr, ord_mrr, len(scores), len(sub)))

    print("=== 1. CANONICAL CODERANK K=30 MRR CHECK ===")
    print(f"  Direct lazy_top30_coderank.jsonl rerank.mrr mean : {np.mean(direct_k30_mrrs):.6f}")
    print(f"  Re-ranked from top30_ordered_chunks_857.jsonl    : {np.mean(ordered_k30_mrrs):.6f}")
    print(f"  Issues differing ({len(diff_ids)}): {diff_ids[:5]}")

    # 2. Candidate Recall Completeness: any-gold vs all-gold recall & <30 candidates count
    print("\n=== 2. CANDIDATE RECALL COMPLETENESS (N=857) ===")
    lt30_ord = sum(1 for r in ord_map.values() if len(r["top30"]) < 30)
    lt30_lazy = sum(1 for r in cr_lazy.values() if len(r["top30_scores"]) < 30)
    multi_gt = sum(1 for r in ord_map.values() if len(set(r["gt_files"])) > 1)
    print(f"  Issues with <30 candidates: ord_map={lt30_ord}/857, lazy_top30_scores={lt30_lazy}/857")
    print(f"  Issues with >1 gold file: {multi_gt}/857")
    recall_summary = {}
    for K in (10, 20, 30):
        any_g, all_g = [], []
        for iid in sorted(cr_lazy):
            gt = set(ord_map[iid]["gt_files"])
            scores = cr_lazy[iid]["top30_scores"]
            sub = [r for r, _ in ord_map[iid]["top30"] if r in scores]
            if len(sub) < len(scores):
                seen = set(sub)
                for r in scores:
                    if r not in seen:
                        sub.append(r)
            cset = set(sub[:K])
            any_g.append(1 if any(g in cset for g in gt) else 0)
            all_g.append(1 if all(g in cset for g in gt) else 0)
        recall_summary[f"K{K}"] = {
            "any_gold_pct": round(100.0 * float(np.mean(any_g)), 2),
            "all_gold_pct": round(100.0 * float(np.mean(all_g)), 2),
        }
        print(f"  K={K:2d}: any-gold={100*np.mean(any_g):.2f}%, all-gold={100*np.mean(all_g):.2f}%")

    # 3. Full Table 2 (tab:lazy_frontier) + Multi-SWE breakdown + 2-Tier Lazy descriptive point
    print("\n=== 3. CANONICAL TABLE 2 (tab:lazy_frontier) ===")
    frontier_out = {}
    for mname, lazy_map, full_map in [
        ("CodeRank", cr_lazy, cr_full),
        ("SweRank", sr_lazy, sr_full),
    ]:
        ids = sorted(lazy_map.keys())
        recs = []
        for iid in ids:
            lr = lazy_map[iid]
            orow = ord_map[iid]
            gt = set(orow["gt_files"])
            scores = lr["top30_scores"]
            raw_top30 = [(r, c) for r, c in orow["top30"] if r in scores]
            if len(raw_top30) < len(scores):
                seen = {r for r, _ in raw_top30}
                avg_c = max(1, round(lr["cand_chunks"] / max(1, len(scores))))
                for r in scores:
                    if r not in seen:
                        raw_top30.append((r, avg_c))
            tot_ch = lr["total_chunks"]
            ks = {}
            rk0 = cpu_all[iid]["arms"]["bm25_ast"]["rank"]
            ks[0] = (int(rk0 == 1), int(rk0 is not None and rk0 <= 5), mrr_of(rk0), 0, 0.0)
            for K in (3, 5, 10, 20, 30):
                sub = raw_top30[:K]
                ranked = sorted([r for r, _ in sub], key=lambda r: (-scores[r], r))
                rk = next((idx for idx, r in enumerate(ranked[:10], 1) if r in gt), None)
                ch = sum(c for _, c in sub)
                ks[K] = (int(rk == 1), int(rk is not None and rk <= 5), mrr_of(rk), ch, min(1.0, ch / tot_ch))
            fd = full_map[iid]["dense"]
            ks["full"] = (int(fd["f1"]), int(fd["f5"]), float(fd["mrr"]), tot_ch, 1.0)
            ncr = anc_map[iid]["n_code_repo"]
            m12 = ctx_map[iid]["loc_feats"]["margin12"]
            gate_k = 30 if (ncr <= 2 or m12 <= 0.05) else 0
            ks["gate2tier"] = ks[gate_k]
            recs.append({"iid": iid, "split": lr["split"], "tot_ch": tot_ch, "ks": ks})

        print(f"\nModel={mname} (N={len(recs)}):")
        model_rows = {}
        full_m = [r["ks"]["full"][2] for r in recs]
        for K in [0, 3, 5, 10, 20, 30, "full", "gate2tier"]:
            m = [r["ks"][K][2] for r in recs]
            a1 = 100.0 * float(np.mean([r["ks"][K][0] for r in recs]))
            a5 = 100.0 * float(np.mean([r["ks"][K][1] for r in recs]))
            iw = 100.0 * float(np.mean([r["ks"][K][4] for r in recs]))
            cw = 100.0 * sum(r["ks"][K][3] for r in recs) / sum(r["tot_ch"] for r in recs)
            mrr_mean = float(np.mean(m))
            if K == "full":
                d, lo, hi = 0.0, 0.0, 0.0
            else:
                d, lo, hi = boot_ci([x - y for x, y in zip(m, full_m)])
            # Absolute MRR CI (for figure error bars)
            _, abs_lo, abs_hi = boot_ci(m)
            model_rows[str(K)] = {
                "iss_wt_pct": round(iw, 2),
                "ch_wt_pct": round(cw, 2),
                "a1": round(a1, 2),
                "a5": round(a5, 2),
                "mrr": round(mrr_mean, 4),
                "mrr_ci": [round(abs_lo, 4), round(abs_hi, 4)],
                "delta_vs_full": round(d, 4),
                "delta_ci": [round(lo, 4), round(hi, 4)],
            }
            print(f"  {str(K):9s}: iss={iw:5.1f}% ch={cw:5.1f}% A1={a1:5.1f} A5={a5:5.1f} MRR={mrr_mean:.4f} dMRR={d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

        # Multi-SWE specific breakdown
        ms_recs = [r for r in recs if r["split"] == "multiswe"]
        ms_full = float(np.mean([r["ks"]["full"][2] for r in ms_recs]))
        print(f"  Multi-SWE (n={len(ms_recs)}, full MRR={ms_full:.4f}):")
        for K in (10, 20, 30):
            mk = float(np.mean([r["ks"][K][2] for r in ms_recs]))
            iw = 100.0 * float(np.mean([r["ks"][K][4] for r in ms_recs]))
            cw = 100.0 * sum(r["ks"][K][3] for r in ms_recs) / sum(r["tot_ch"] for r in ms_recs)
            print(f"    K={K}: iss={iw:4.1f}% ch={cw:4.1f}% MRR={mk:.4f} ({100*mk/ms_full:.1f}% retention)")
        frontier_out[mname] = model_rows

    # 4. Candidate-Generator Ablation (bm25_src vs bm25_ast): SINGLE 6-test Holm family
    print("\n=== 4. CANDIDATE-GENERATOR ABLATION (6-TEST HOLM FAMILY) ===")
    abl_rows = []
    for mname, lazy_map, src_scores in [
        ("CodeRank", cr_lazy, bm25src_cr),
        ("SweRank", sr_lazy, bm25src_sr),
    ]:
        ids = sorted(lazy_map.keys())
        for K in (10, 20, 30):
            s_rec, s_a1, s_a5, s_mrr, s_iss, s_ch_n, s_ch_d = [], [], [], [], [], 0, 0
            a_rec, a_a1, a_a5, a_mrr, a_iss, a_ch_n, a_ch_d = [], [], [], [], [], 0, 0
            for iid in ids:
                gt = set(ord_map[iid]["gt_files"])
                lr = lazy_map[iid]
                scores = lr["top30_scores"]
                raw_top30 = [(r, c) for r, c in ord_map[iid]["top30"] if r in scores]
                if len(raw_top30) < len(scores):
                    seen = {r for r, _ in raw_top30}
                    avg_c = max(1, round(lr["cand_chunks"] / max(1, len(scores))))
                    for r in scores:
                        if r not in seen:
                            raw_top30.append((r, avg_c))
                sub_a = raw_top30[:K]
                rk_a_list = sorted([r for r, _ in sub_a], key=lambda r: (-scores[r], r))
                rk_a = next((idx for idx, r in enumerate(rk_a_list[:10], 1) if r in gt), None)
                ch_a = sum(c for _, c in sub_a)
                a_rec.append(1 if any(r in gt for r, _ in sub_a) else 0)
                a_a1.append(1 if rk_a == 1 else 0)
                a_a5.append(1 if (rk_a is not None and rk_a <= 5) else 0)
                a_mrr.append(mrr_of(rk_a))
                a_iss.append(min(1.0, ch_a / lr["total_chunks"]))
                a_ch_n += ch_a
                a_ch_d += lr["total_chunks"]

                sc_t = bm25src_cands[iid]["top30"][:K]
                sc_sc = src_scores[iid]["top30_scores"]
                rk_s_list = sorted([p for p, _, _ in sc_t if p in sc_sc], key=lambda p: (-sc_sc[p], p))
                rk_s = next((idx for idx, p in enumerate(rk_s_list[:10], 1) if p in gt), None)
                ch_s = sum(c for _, _, c in sc_t)
                s_rec.append(1 if any(p in gt for p, _, _ in sc_t) else 0)
                s_a1.append(1 if rk_s == 1 else 0)
                s_a5.append(1 if (rk_s is not None and rk_s <= 5) else 0)
                s_mrr.append(mrr_of(rk_s))
                s_iss.append(min(1.0, ch_s / bm25src_cands[iid]["total_chunks"]))
                s_ch_n += ch_s
                s_ch_d += bm25src_cands[iid]["total_chunks"]

            d, lo, hi = boot_ci([x - y for x, y in zip(a_mrr, s_mrr)])
            pv = perm_p(a_mrr, s_mrr)
            _, s_lo, s_hi = boot_ci(s_mrr)
            abl_rows.append({
                "model": mname,
                "n": len(ids),
                "K": K,
                "src_rec": round(100.0 * float(np.mean(s_rec)), 1),
                "src_iss_pct": round(100.0 * float(np.mean(s_iss)), 1),
                "src_ch_pct": round(100.0 * s_ch_n / s_ch_d, 1),
                "src_mrr": round(float(np.mean(s_mrr)), 4),
                "src_mrr_ci": [round(s_lo, 4), round(s_hi, 4)],
                "ast_rec": round(100.0 * float(np.mean(a_rec)), 1),
                "ast_iss_pct": round(100.0 * float(np.mean(a_iss)), 1),
                "ast_ch_pct": round(100.0 * a_ch_n / a_ch_d, 1),
                "ast_mrr": round(float(np.mean(a_mrr)), 4),
                "d_mrr": round(d, 4),
                "ci": [round(lo, 4), round(hi, 4)],
                "p_raw": round(pv, 4),
            })

    holm6 = holm_adjust([r["p_raw"] for r in abl_rows])
    for r, ph in zip(abl_rows, holm6):
        r["p_holm"] = round(ph, 4)
        print(
            f"  {r['model']:8s} K={r['K']:2d} (N={r['n']}): "
            f"SRC(rec={r['src_rec']:4.1f}%, iss={r['src_iss_pct']:4.1f}%, ch={r['src_ch_pct']:4.1f}%, MRR={r['src_mrr']:.4f}) vs "
            f"AST(rec={r['ast_rec']:4.1f}%, iss={r['ast_iss_pct']:4.1f}%, ch={r['ast_ch_pct']:4.1f}%, MRR={r['ast_mrr']:.4f}) | "
            f"dMRR={r['d_mrr']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] p={r['p_raw']:.4f} p_holm={r['p_holm']:.4f}"
        )

    # 5. Oracle cells verification (max(CPU, Full-Dense) per issue)
    print("\n=== 5. ORACLE CELLS VERIFICATION (max(CPU +AST, Full Dense)) ===")
    oracle_out = {}
    for label, ids, full_map in [
        ("CodeRank Lite (300)", [i for i, r in cr_lazy.items() if r["split"] == "swe_lite"], cr_full),
        ("CodeRank OOD (407)", [i for i, r in cr_lazy.items() if r["split"] == "verified_ood"], cr_full),
        ("CodeRank Multi-SWE (150)", [i for i, r in cr_lazy.items() if r["split"] == "multiswe"], cr_full),
        ("CodeRank Pooled (857)", sorted(cr_lazy.keys()), cr_full),
        ("SweRank Pooled (450)", sorted(sr_lazy.keys()), sr_full),
    ]:
        a1s, mrrs = [], []
        for iid in ids:
            rk_c = cpu_all[iid]["arms"]["bm25_ast"]["rank"]
            fd = full_map[iid]["dense"]
            a1s.append(max(int(rk_c == 1), int(fd["f1"])))
            mrrs.append(max(mrr_of(rk_c), float(fd["mrr"])))
        oracle_out[label] = {"a1": round(100.0 * float(np.mean(a1s)), 1), "mrr": round(float(np.mean(mrrs)), 4)}
        print(f"  {label:26s}: Oracle Acc@1={100*np.mean(a1s):.1f}%, Oracle MRR={np.mean(mrrs):.4f}")

    # Save canonical JSON dump
    payload = {
        "canonical_coderank_k30_mrr": round(float(np.mean(ordered_k30_mrrs)), 4),
        "direct_lazy_k30_mrr": round(float(np.mean(direct_k30_mrrs)), 4),
        "diff_count_k30": len(diff_ids),
        "lt30_candidates_ord": lt30_ord,
        "lt30_candidates_lazy": lt30_lazy,
        "multi_gt_issues": multi_gt,
        "candidate_recall": recall_summary,
        "lazy_frontier": frontier_out,
        "bm25_src_ablation_holm6": abl_rows,
        "oracle_cells": oracle_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved canonical dump -> {OUT_JSON}")


if __name__ == "__main__":
    main()
