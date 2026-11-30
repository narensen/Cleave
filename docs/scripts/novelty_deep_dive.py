#!/usr/bin/env python3
"""Deep novelty analyses over existing cached logs (zero new GPU/E2E runs)."""
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_DATA = Path("/home/naren/projects/cleave/data")


def load_map(path: Path) -> dict[str, dict]:
    return {
        r["instance_id"]: r
        for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())
    }


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(arr):
        idx = sorted(range(len(arr)), key=lambda i: arr[i])
        r = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[idx[j + 1]] == arr[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def spearman_perm_p(xs: list[float], ys: list[float], b: int = 10000, seed: int = 42) -> tuple[float, float]:
    obs = spearman(xs, ys)
    rng = random.Random(seed)
    ys_c = list(ys)
    ge = 0
    for _ in range(b):
        rng.shuffle(ys_c)
        if abs(spearman(xs, ys_c)) >= abs(obs) - 1e-12:
            ge += 1
    return obs, (ge + 1) / (b + 1)


def perm_paired_p(a: list[float], b: list[float], n_perm: int = 20000, seed: int = 42) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def main():
    anc_path = SCRATCH / "non_oracle_anchors_857.jsonl"
    if not anc_path.exists():
        anc_path = CLEAVE_DATA / "non_oracle_anchors_857.jsonl"
    anc = load_map(anc_path)
    id_split = load_map(CLEAVE_DATA / "id_split_857.jsonl")

    sw_clv = load_map(SCRATCH / "swebench_300_results.jsonl")
    sw_cr_full = load_map(SCRATCH / "coderank_fullfile_swebench_results.jsonl")
    sw_cr4 = load_map(CLEAVE_DATA / "coderank_swebench_results.jsonl")
    sw_qw4 = load_map(SCRATCH / "qwen3_swebench_results.jsonl")
    sw_jn4 = load_map(SCRATCH / "dense_swebench_results.jsonl")

    ms_clv = load_map(SCRATCH / "multiswe_results.jsonl")
    ms_cr_full = load_map(SCRATCH / "coderank_fullfile_multiswe_results.jsonl")
    ms_cr4 = load_map(CLEAVE_DATA / "coderank_multiswe_results.jsonl")
    ms_qw4 = load_map(SCRATCH / "qwen3_multiswe_results.jsonl")
    ms_jn4 = load_map(SCRATCH / "dense_multiswe_results.jsonl")

    ood_dj = load_map(SCRATCH / "swebench_verified_ood_django.jsonl")
    ood_ot = load_map(SCRATCH / "swebench_verified_ood_other.jsonl")
    ood_clv = {**ood_dj, **ood_ot}
    ood_loo = {
        **load_map(SCRATCH / "swebench_verified_ood_loo_django.jsonl"),
        **load_map(SCRATCH / "swebench_verified_ood_loo_other.jsonl"),
    }

    print("=" * 80)
    print("1. CONTINUOUS n_code_repo REGIME ANALYSIS (n=450 with Dense Full-File)")
    print("=" * 80)
    paired = []
    for iid, r in sorted(anc.items()):
        sp = r["split"]
        if sp not in ("swe_lite", "multiswe"):
            continue
        clv = sw_clv[iid]["arms"]["bm25_ast"] if sp == "swe_lite" else ms_clv[iid]["arms"]["bm25_ast"]
        crf = sw_cr_full[iid] if sp == "swe_lite" else ms_cr_full[iid]
        cr4 = sw_cr4[iid] if sp == "swe_lite" else ms_cr4[iid]
        paired.append({
            "iid": iid,
            "split": sp,
            "lang": r["lang"],
            "n_code_repo": r["n_code_repo"],
            "n_df5": r["n_df5"],
            "id_present": r["id_present"],
            "clv": clv,
            "den": crf["dense"],
            "rrf": crf["bm25_plus_dense"],
            "den4": cr4["dense"],
            "delta_mrr_den": crf["dense"]["mrr"] - clv["mrr"],
            "delta_mrr_rrf": crf["bm25_plus_dense"]["mrr"] - clv["mrr"],
            "delta_a1_den": crf["dense"]["f1"] - clv["f1"],
            "delta_a5_den": crf["dense"]["f5"] - clv["f5"],
        })

    rho_d, p_d = spearman_perm_p([x["n_code_repo"] for x in paired], [x["delta_mrr_den"] for x in paired])
    rho_r, p_r = spearman_perm_p([x["n_code_repo"] for x in paired], [x["delta_mrr_rrf"] for x in paired])
    print(f"Pooled (n=450) Spearman(n_code_repo, DenseFull-Cleave MRR): rho={rho_d:.4f}, p={p_d:.4f}")
    print(f"Pooled (n=450) Spearman(n_code_repo, RRF_Full-Cleave  MRR): rho={rho_r:.4f}, p={p_r:.4f}")
    for sp in ("swe_lite", "multiswe"):
        sub = [x for x in paired if x["split"] == sp]
        rd, pd = spearman_perm_p([x["n_code_repo"] for x in sub], [x["delta_mrr_den"] for x in sub])
        rr, pr = spearman_perm_p([x["n_code_repo"] for x in sub], [x["delta_mrr_rrf"] for x in sub])
        print(f"  {sp:8s} (n={len(sub)}) Spearman Dense-Cleave: rho={rd:.4f} (p={pd:.4f}) | RRF-Cleave: rho={rr:.4f} (p={pr:.4f})")

    print("\n[Per-language breakdown of n_code_repo in Multi-SWE (n=150) & ID-Present rate]")
    for lg in ("python", "rust", "go", "ts"):
        sub = [x for x in paired if x["lang"] == lg]
        for lo, hi, lbl in [(0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 999, "6+")]:
            b = [x for x in sub if lo <= x["n_code_repo"] <= hi]
            if not b:
                continue
            idp = sum(x["id_present"] for x in b) / len(b)
            c1 = sum(x["clv"]["f1"] for x in b) / len(b)
            d1 = sum(x["den"]["f1"] for x in b) / len(b)
            cm = sum(x["clv"]["mrr"] for x in b) / len(b)
            dm = sum(x["den"]["mrr"] for x in b) / len(b)
            print(f"  {lg:6s} n_code_repo={lbl:3s} (n={len(b):3d}, ID-Pres={100*idp:5.1f}%): Clv={100*c1:5.1f}% Den={100*d1:5.1f}% (dA1={100*(d1-c1):+5.1f} | dMRR={dm-cm:+.3f})")

    # Regime summary: n_code_repo <= 2 vs >= 3, and <= 5 vs >= 6
    print("\n[Regime threshold p-values on Pooled (n=450) and Multi-SWE (n=150)]")
    for name, grp in [
        ("Pooled n_code_repo==0", [x for x in paired if x["n_code_repo"] == 0]),
        ("Pooled n_code_repo<=2", [x for x in paired if x["n_code_repo"] <= 2]),
        ("Pooled n_code_repo>=3", [x for x in paired if x["n_code_repo"] >= 3]),
        ("Pooled n_code_repo<=5", [x for x in paired if x["n_code_repo"] <= 5]),
        ("Pooled n_code_repo>=6", [x for x in paired if x["n_code_repo"] >= 6]),
        ("MultiSWE n_code_repo<=5", [x for x in paired if x["split"] == "multiswe" and x["n_code_repo"] <= 5]),
        ("MultiSWE n_code_repo>=6", [x for x in paired if x["split"] == "multiswe" and x["n_code_repo"] >= 6]),
    ]:
        pm = perm_paired_p([x["den"]["mrr"] for x in grp], [x["clv"]["mrr"] for x in grp])
        c1 = 100 * sum(x["clv"]["f1"] for x in grp) / len(grp)
        d1 = 100 * sum(x["den"]["f1"] for x in grp) / len(grp)
        cm = sum(x["clv"]["mrr"] for x in grp) / len(grp)
        dm = sum(x["den"]["mrr"] for x in grp) / len(grp)
        print(f"  {name:24s} (n={len(grp):3d}): Clv={c1:5.1f}%/{cm:.3f} vs Den={d1:5.1f}%/{dm:.3f} | dA1={d1-c1:+5.1f} dMRR={dm-cm:+.3f} (p_perm={pm:.4f})")

    print("\n" + "=" * 80)
    print("2. PROSE TAIL (ID-Absent n=81 with Dense Scores + n=109 Full Breakdown)")
    print("=" * 80)
    sw_raw = {x["instance_id"]: x for x in json.loads((SCRATCH / "swebench_lite.json").read_text())}
    ms_raw = {}
    for p in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in p.name:
            continue
        for l in p.read_text().splitlines():
            if l.strip():
                it = json.loads(l)
                ms_raw[f"{it['org']}__{it['repo']}-{it['number']}"] = it

    id_abs = [x for x in paired if not x["id_present"]]
    outcomes_a5 = Counter()
    outcomes_a1 = Counter()
    for x in id_abs:
        c5, d5 = x["clv"]["f5"], x["den"]["f5"]
        c1, d1 = x["clv"]["f1"], x["den"]["f1"]
        outcomes_a5[("C1" if c5 else "C0") + ("_D1" if d5 else "_D0")] += 1
        outcomes_a1[("C1" if c1 else "C0") + ("_D1" if d1 else "_D0")] += 1
    print(f"ID-Absent with Dense (n={len(id_abs)}): Acc@1 outcomes={dict(outcomes_a1)} | Acc@5 outcomes={dict(outcomes_a5)}")

    # Compare 6.4K vs Full on ID-Absent dense wins
    d1_wins = [x for x in id_abs if x["den"]["f1"] and not x["clv"]["f1"]]
    d5_wins = [x for x in id_abs if x["den"]["f5"] and not x["clv"]["f5"]]
    both_miss_5 = [x for x in id_abs if not x["den"]["f5"] and not x["clv"]["f5"]]
    print(f"Dense Acc@1 sole wins on ID-Absent: {len(d1_wins)} | Dense Acc@5 sole wins: {len(d5_wins)} | Both miss Top-5: {len(both_miss_5)}")

    def issue_summary(sp: str, iid: str) -> tuple[str, str]:
        raw = sw_raw[iid] if sp == "swe_lite" else ms_raw[iid]
        if "problem_statement" in raw:
            txt = raw["problem_statement"]
            patch = raw.get("patch", "")
        else:
            txt = (raw.get("title", "") + " | " + raw.get("body", "")).strip()
            patch = raw.get("fix_patch", "")
        import re
        gfiles = [m.group(1) for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)]
        clean_txt = " ".join(txt.splitlines())[:110]
        return clean_txt, ",".join(gfiles[:2])

    # Dump n_code_repo == 0 across 450 AND ID-Absent Dense sole wins + Both-miss sample
    ncr0_450 = [x for x in paired if x["n_code_repo"] == 0]
    print(f"\nAll n_code_repo == 0 issues with Dense (n={len(ncr0_450)}):")
    for x in ncr0_450:
        title, gf = issue_summary(x["split"], x["iid"])
        print(f"  {x['iid']:28s} ({x['lang']:6s}, id_pres={int(x['id_present'])}) | Clv={x['clv']['rank']}/{x['clv']['mrr']:.2f} Den={x['den']['rank']}/{x['den']['mrr']:.2f} | gold={gf} | {title}")

    print(f"\nAll ID-Absent Dense Acc@5 sole wins (n={len(d5_wins)}):")
    for x in d5_wins:
        title, gf = issue_summary(x["split"], x["iid"])
        print(f"  {x['iid']:28s} ({x['lang']:6s}, ncr={x['n_code_repo']:2d}) | Clv={x['clv']['rank']} Den={x['den']['rank']} | gold={gf} | {title}")

    print(f"\nAll ID-Absent Cleave Acc@5 sole wins (n={len([x for x in id_abs if x['clv']['f5'] and not x['den']['f5']])}):")
    for x in [x for x in id_abs if x["clv"]["f5"] and not x["den"]["f5"]]:
        title, gf = issue_summary(x["split"], x["iid"])
        print(f"  {x['iid']:28s} ({x['lang']:6s}, ncr={x['n_code_repo']:2d}) | Clv={x['clv']['rank']} Den={x['den']['rank']} | gold={gf} | {title}")

    print(f"\nID-Absent Both-miss Top-5 (n={len(both_miss_5)}):")
    for x in both_miss_5:
        title, gf = issue_summary(x["split"], x["iid"])
        print(f"  {x['iid']:28s} ({x['lang']:6s}, ncr={x['n_code_repo']:2d}) | gold={gf} | {title}")

    print("\n" + "=" * 80)
    print("3. TWO-STAGE GRAPH PARADOX: Locate (Full \\ Graph vs Full) vs smart_context (1-hop Rescue)")
    print("=" * 80)
    for name, ids, get_ng, get_fu, get_ctx in [
        ("Lite (300)", sorted(sw_clv), lambda i: sw_clv[i]["arms"]["no_graph"], lambda i: sw_clv[i]["arms"]["full"], lambda i: (sw_clv[i]["focus_file_hit"], sw_clv[i]["slice_file_hit"])),
        ("OOD (407)", sorted(ood_clv), lambda i: ood_loo[i]["arms"]["no_graph"], lambda i: ood_clv[i]["arms"]["full"], lambda i: (ood_clv[i]["focus_file_hit"], ood_clv[i]["slice_file_hit"])),
        ("Multi-SWE (150)", sorted(ms_clv), lambda i: ms_clv[i]["arms"]["no_graph"], lambda i: ms_clv[i]["arms"]["full"], lambda i: (ms_clv[i]["focus_file_hit"], ms_clv[i]["slice_file_hit"])),
    ]:
        ng_a1 = [get_ng(i)["f1"] for i in ids]
        fu_a1 = [get_fu(i)["f1"] for i in ids]
        ng_a5 = [get_ng(i)["f5"] for i in ids]
        fu_a5 = [get_fu(i)["f5"] for i in ids]
        w1 = sum(1 for a, b in zip(ng_a1, fu_a1) if b > a)
        l1 = sum(1 for a, b in zip(ng_a1, fu_a1) if a > b)
        w5 = sum(1 for a, b in zip(ng_a5, fu_a5) if b > a)
        l5 = sum(1 for a, b in zip(ng_a5, fu_a5) if a > b)
        ng_m = sum(get_ng(i)["mrr"] for i in ids) / len(ids)
        fu_m = sum(get_fu(i)["mrr"] for i in ids) / len(ids)
        foc = sum(get_ctx(i)[0] for i in ids)
        slc = sum(get_ctx(i)[1] for i in ids)
        res = sum(1 for i in ids if get_ctx(i)[1] > get_ctx(i)[0])
        drp = sum(1 for i in ids if get_ctx(i)[1] < get_ctx(i)[0])
        print(f"  {name:16s}: Locate Graph A@1=({100*sum(ng_a1)/len(ids):.1f}%->{100*sum(fu_a1)/len(ids):.1f}%, +{w1}/-{l1}), A@5=({100*sum(ng_a5)/len(ids):.1f}%->{100*sum(fu_a5)/len(ids):.1f}%, +{w5}/-{l5}), MRR=({ng_m:.4f}->{fu_m:.4f}) | SmartCtx focus={foc}/{len(ids)} ({100*foc/len(ids):.1f}%) -> slice={slc}/{len(ids)} ({100*slc/len(ids):.1f}%) | rescued=+{res}, dropped=-{drp}")

    print("\n" + "=" * 80)
    print("4. EXPECTED INDEXING COST MODEL UNDER NON-ORACLE ROUTER")
    print("=" * 80)
    # Lite: T_CPU = 1292.6 ms (5x median), T_GPU = 29977.7 ms (12 cold builds, Full-File)
    # Multi-SWE: T_CPU = 363.4 ms (5x median), T_GPU = 18915.2 ms (10 cold builds, Full-File)
    for ds_name, t_cpu, t_gpu, tau_rates in [
        ("SWE-bench Lite (12 repos)", 1292.6, 29977.7, [(0, 1/300), (1, 15/300), (2, 54/300)]),
        ("Multi-SWE (10 repos)", 363.4, 18915.2, [(0, 20/150), (1, 40/150), (2, 57/150)]),
    ]:
        print(f"  {ds_name}: Always-CPU={t_cpu:.1f} ms | Always-GPU={t_gpu:.1f} ms")
        for tau, p_r in tau_rates:
            e_t = t_cpu + p_r * t_gpu
            sp_vs_gpu = t_gpu / e_t
            print(f"    tau={tau} (route={100*p_r:4.1f}%): E[T_router]={e_t:7.1f} ms ({sp_vs_gpu:5.2f}x faster than Always-GPU, {100*(1 - e_t/t_gpu):4.1f}% cold-time saved)")
    print("  OLS extrapolation across chunk counts (GPU T_cold = a + b*N_chunks vs CPU ~1.29s / ~0.36s):")
    for lbl, a, b, t_cpu in [("Lite fit", 401.95, 13.5970, 1292.6), ("MultiSWE fit", -850.27, 20.0238, 363.4)]:
        preds = ", ".join(f"{nc}ch->{a+b*nc:.0f}ms ({(a+b*nc)/t_cpu:.1f}x)" for nc in (500, 1000, 2500, 5000))
        print(f"    {lbl:12s}: {preds}")


if __name__ == "__main__":
    main()
