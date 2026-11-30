#!/usr/bin/env python3
"""Complete Multi-SWE CodeRankEmbed Full-File + Lite +AST BM25F comparison, router, ID split & Holm stats."""
import json
import sys
from pathlib import Path

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_DATA = Path("/home/naren/projects/cleave/data")
sys.path.insert(0, "/home/naren/projects/cleave/eval")
import sigir_analysis as sa


def load_map(path: Path) -> dict[str, dict]:
    return {
        r["instance_id"]: r
        for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())
    }


def metrics(arr: list[dict]) -> tuple[float, float, float, float, float, float]:
    n = len(arr)
    return (
        100 * sum(x["f1"] for x in arr) / n,
        100 * sum(x["f3"] for x in arr) / n,
        100 * sum(x["f5"] for x in arr) / n,
        100 * sum(x["f10"] for x in arr) / n,
        sum(x["mrr"] for x in arr) / n,
        sum(sa.dcg10_first(x) for x in arr) / n,
    )


def main():
    ms_clv = load_map(CLEAVE_DATA / "multiswe_results.jsonl")
    ms_cr4 = load_map(CLEAVE_DATA / "coderank_multiswe_results.jsonl")
    ms_qw4 = load_map(CLEAVE_DATA / "qwen3_multiswe_results.jsonl")
    ms_jn4 = load_map(CLEAVE_DATA / "dense_multiswe_results.jsonl")
    ms_crf = load_map(SCRATCH / "coderank_fullfile_multiswe_results.jsonl")
    id_split = load_map(CLEAVE_DATA / "id_split_857.jsonl")
    anchors = load_map(CLEAVE_DATA / "non_oracle_anchors_857.jsonl")

    ms_ids = sorted(ms_clv)
    assert set(ms_crf) == set(ms_ids), f"Incomplete Multi-SWE Full-File: {len(ms_crf)}/{len(ms_ids)}"

    # 1. Overall & per-language breakdown
    print("=" * 88)
    print("1. MULTI-SWE-BENCH: OVERALL & PER-LANGUAGE (+AST BM25F vs CodeRank Full-File)")
    print("=" * 88)
    arms = [
        ("BM25 (src-only)", lambda i: ms_clv[i]["arms"]["bm25_src"]),
        ("Cleave (+AST BM25F)", lambda i: ms_clv[i]["arms"]["bm25_ast"]),
        ("Cleave Full", lambda i: ms_clv[i]["arms"]["full"]),
        ("CodeRank (6.4K cap)", lambda i: ms_cr4[i]["dense"]),
        ("BM25+CodeRank (6.4K)", lambda i: ms_cr4[i]["bm25_plus_dense"]),
        ("CodeRank Full-File", lambda i: ms_crf[i]["dense"]),
        ("BM25+CodeRank Full RRF", lambda i: ms_crf[i]["bm25_plus_dense"]),
    ]
    for grp_lbl, sub_ids in [
        ("OVERALL (n=150)", ms_ids),
        ("GO (n=41)", [i for i in ms_ids if ms_clv[i]["lang"] == "go"]),
        ("RUST (n=67)", [i for i in ms_ids if ms_clv[i]["lang"] == "rust"]),
        ("TS (n=42)", [i for i in ms_ids if ms_clv[i]["lang"] == "ts"]),
    ]:
        print(f"\n[{grp_lbl}]")
        for lbl, fn in arms:
            a1, a3, a5, a10, mrr, dcg = metrics([fn(i) for i in sub_ids])
            print(f"  {lbl:24s}: A@1={a1:5.1f}% A@3={a3:5.1f}% A@5={a5:5.1f}% A@10={a10:5.1f}% MRR={mrr:.4f} DCG10_f={dcg:.4f}")

    # Systems telemetry
    colds = [(r["repo"], r["lang"], r["n_chunks"], r["cold_repo_idx_ms"]) for r in ms_crf.values() if r.get("cold_repo_idx_ms") is not None]
    print("\n[Multi-SWE CodeRank Full-File Cold GPU Latency & Chunks]")
    for rp, lg, ch, ms in sorted(colds, key=lambda x: x[3], reverse=True):
        clv_ms = [r["index_ms"] for r in ms_clv.values() if r["repo"] == rp]
        clv_avg = sum(clv_ms) / len(clv_ms)
        print(f"  {rp:24s} ({lg:4s}): GPU={ms:7.1f} ms ({ch:4d} chunks) | CPU Cleave avg={clv_avg:6.1f} ms")
    print(f"  Mean cold GPU idx = {sum(x[3] for x in colds)/len(colds):.1f} ms vs CPU Cleave cold idx = {sum(r['index_ms'] for r in ms_clv.values())/150:.1f} ms")
    print(f"  Total encoded_chunks={sum(r.get('encoded_chunks', 0) for r in ms_crf.values())}, sum repo n_chunks={sum(r['n_chunks'] for r in ms_crf.values())}, mean query_ms={sum(r['query_ms'] for r in ms_crf.values())/150:.2f} ms")

    # 2. Zero-Oracle Router under Universal +AST BM25F with m=3 Holm step-down across tau in {0,1,2}
    print("\n" + "=" * 88)
    print("2. ZERO-ORACLE ROUTER UNDER +AST BM25F (m=3 HOLM ACROSS tau IN {0,1,2} PER FALLBACK & METRIC)")
    print("=" * 88)
    sw_clv = load_map(CLEAVE_DATA / "swebench_300_results.jsonl")
    sw_crf = load_map(CLEAVE_DATA / "coderank_fullfile_swebench_results.jsonl")
    sw_ids = sorted(sw_clv)

    def run_router_family(ds_lbl: str, ids: list[str], cpu_fn, fallbacks: list[tuple[str, callable]]):
        n = len(ids)
        cpu = [cpu_fn(i) for i in ids]
        cf1 = [x["f1"] for x in cpu]
        cf5 = [x["f5"] for x in cpu]
        cmrr = [x["mrr"] for x in cpu]
        cdcg = [sa.dcg10_first(x) for x in cpu]
        a1, a3, a5, a10, mrr, dcg = metrics(cpu)
        print(f"\n[{ds_lbl} (n={n}) | Always CPU (+AST BM25F): A@1={a1:.1f}% A@3={a3:.1f}% A@5={a5:.1f}% A@10={a10:.1f}% MRR={mrr:.4f} DCG10_f={dcg:.4f}]")
        for fb_lbl, fb_fn in fallbacks:
            gpu = [fb_fn(i) for i in ids]
            ga1, ga3, ga5, ga10, gmrr, gdcg = metrics(gpu)
            print(f"  -- Fallback: {fb_lbl} (Always GPU: A@1={ga1:.1f}% A@5={ga5:.1f}% MRR={gmrr:.4f} DCG10_f={gdcg:.4f})")
            rows = []
            for tau in (0, 1, 2):
                routed = sum(1 for i in ids if anchors[i]["n_code_repo"] <= tau)
                hyb = [fb_fn(i) if anchors[i]["n_code_repo"] <= tau else cpu_fn(i) for i in ids]
                p1, w1, l1 = sa.mcnemar_exact(cf1, [x["f1"] for x in hyb])
                p5, w5, l5 = sa.mcnemar_exact(cf5, [x["f5"] for x in hyb])
                pm = sa.paired_perm_p(cmrr, [x["mrr"] for x in hyb])
                pw = sa.wilcoxon_p(cmrr, [x["mrr"] for x in hyb])
                pd = sa.paired_perm_p(cdcg, [sa.dcg10_first(x) for x in hyb])
                ha1, ha3, ha5, ha10, hmrr, hdcg = metrics(hyb)
                rows.append((tau, routed, ha1, ha3, ha5, ha10, hmrr, hdcg, p1, w1, l1, p5, w5, l5, pm, pw, pd))
            h1 = sa.holm_bonferroni([r[8] for r in rows])
            h5 = sa.holm_bonferroni([r[11] for r in rows])
            hm = sa.holm_bonferroni([r[14] for r in rows])
            hd = sa.holm_bonferroni([r[16] for r in rows])
            for idx, (tau, routed, ha1, ha3, ha5, ha10, hmrr, hdcg, p1, w1, l1, p5, w5, l5, pm, pw, pd) in enumerate(rows):
                print(
                    f"    tau={tau} (GPU={100*routed/n:5.1f}% [{routed:2d}/{n}]): "
                    f"A@1={ha1:5.1f}%(p={p1:.4f},H3={h1[idx]:.4f},+{w1}/-{l1}) "
                    f"A@3={ha3:5.1f}% A@5={ha5:5.1f}%(p={p5:.4f},H3={h5[idx]:.4f},+{w5}/-{l5}) A@10={ha10:5.1f}% "
                    f"MRR={hmrr:.4f}(perm={pm:.4f},H3={hm[idx]:.4f},wil={pw:.4f}) "
                    f"DCG10_f={hdcg:.4f}(perm={pd:.4f},H3={hd[idx]:.4f})"
                )

    run_router_family(
        "SWE-bench Lite",
        sw_ids,
        lambda i: sw_clv[i]["arms"]["bm25_ast"],
        [("BM25 + CodeRank Full-File RRF", lambda i: sw_crf[i]["bm25_plus_dense"]), ("Dense CodeRank Full-File", lambda i: sw_crf[i]["dense"])],
    )
    run_router_family(
        "Multi-SWE",
        ms_ids,
        lambda i: ms_clv[i]["arms"]["bm25_ast"],
        [("BM25 + CodeRank Full-File RRF", lambda i: ms_crf[i]["bm25_plus_dense"]), ("Dense CodeRank Full-File", lambda i: ms_crf[i]["dense"])],
    )

    # 3. ID-Present vs ID-Absent Breakdown on Multi-SWE
    print("\n" + "=" * 88)
    print("3. MULTI-SWE ID-PRESENT (n=107) vs ID-ABSENT (n=43) BREAKDOWN")
    print("=" * 88)
    for flag, lbl in [(True, "ID-Present (n=107)"), (False, "ID-Absent (n=43)")]:
        sub = [i for i in ms_ids if bool(id_split[i]["id_present"]) == flag]
        print(f"\n[{lbl}]")
        for albl, fn in arms:
            a1, a3, a5, a10, mrr, dcg = metrics([fn(i) for i in sub])
            print(f"  {albl:24s}: A@1={a1:5.1f}% A@5={a5:5.1f}% A@10={a10:5.1f}% MRR={mrr:.4f} DCG10_f={dcg:.4f}")

    # 4. Paired Significance Tests + Holm-Bonferroni
    print("\n" + "=" * 88)
    print("4. PAIRED SIGNIFICANCE TESTS (+AST BM25F vs GPU Baselines)")
    print("=" * 88)

    def run_paired_block(title: str, sub_ids: list[str], ref_fn, comp_list: list[tuple[str, callable]]):
        ref = [ref_fn(i) for i in sub_ids]
        rf1, rf5 = [x["f1"] for x in ref], [x["f5"] for x in ref]
        rmrr, rdcg = [x["mrr"] for x in ref], [sa.dcg10_first(x) for x in ref]
        raw = []
        for cname, cfn in comp_list:
            c = [cfn(i) for i in sub_ids]
            pf1, wf1, lf1 = sa.mcnemar_exact(rf1, [x["f1"] for x in c])
            pf5, wf5, lf5 = sa.mcnemar_exact(rf5, [x["f5"] for x in c])
            pm = sa.paired_perm_p(rmrr, [x["mrr"] for x in c])
            pw = sa.wilcoxon_p(rmrr, [x["mrr"] for x in c])
            pd = sa.paired_perm_p(rdcg, [sa.dcg10_first(x) for x in c])
            raw.append((cname, c, pf1, pf5, pm, pw, pd, wf1, lf1, wf5, lf5))
        hf1 = sa.holm_bonferroni([r[2] for r in raw])
        hf5 = sa.holm_bonferroni([r[3] for r in raw])
        hm = sa.holm_bonferroni([r[4] for r in raw])
        hd = sa.holm_bonferroni([r[6] for r in raw])
        ra1, _, ra5, _, rm, rd = metrics(ref)
        print(f"\n[{title} | n={len(sub_ids)} | Ref +AST BM25F: A@1={ra1:.1f}% A@5={ra5:.1f}% MRR={rm:.4f} DCG10_f={rd:.4f}]")
        for idx, (cname, c, pf1, pf5, pm, pw, pd, wf1, lf1, wf5, lf5) in enumerate(raw):
            ca1, _, ca5, _, cm, cd = metrics(c)
            print(
                f"  {cname:24s} | A@1={ca1:5.1f}%(p={pf1:.4f},H={hf1[idx]:.4f},+{wf1}/-{lf1}) "
                f"| A@5={ca5:5.1f}%(p={pf5:.4f},H={hf5[idx]:.4f},+{wf5}/-{lf5}) "
                f"| MRR={cm:.4f}(perm={pm:.4f},H={hm[idx]:.4f},wil={pw:.4f}) "
                f"| DCG10_f={cd:.4f}(perm={pd:.4f},H={hd[idx]:.4f})"
            )

    ms_comps = [
        ("CodeRank (6.4K cap)", lambda i: ms_cr4[i]["dense"]),
        ("BM25+CodeRank (6.4K)", lambda i: ms_cr4[i]["bm25_plus_dense"]),
        ("Qwen3-0.6B (6.4K)", lambda i: ms_qw4[i]["dense"]),
        ("BM25+Qwen3 (6.4K)", lambda i: ms_qw4[i]["bm25_plus_dense"]),
        ("BM25+jina (6.4K)", lambda i: ms_jn4[i]["bm25_plus_dense"]),
        ("CodeRank Full-File", lambda i: ms_crf[i]["dense"]),
        ("BM25+CodeRank Full RRF", lambda i: ms_crf[i]["bm25_plus_dense"]),
    ]
    run_paired_block("Multi-SWE Overall", ms_ids, lambda i: ms_clv[i]["arms"]["bm25_ast"], ms_comps)
    for lg in ("go", "rust", "ts"):
        run_paired_block(
            f"Multi-SWE {lg.upper()}",
            [i for i in ms_ids if ms_clv[i]["lang"] == lg],
            lambda i: ms_clv[i]["arms"]["bm25_ast"],
            [("CodeRank Full-File", lambda i: ms_crf[i]["dense"]), ("BM25+CodeRank Full RRF", lambda i: ms_crf[i]["bm25_plus_dense"])],
        )

    # SWE-L +AST BM25F check
    sw_clv = load_map(CLEAVE_DATA / "swebench_300_results.jsonl")
    sw_cr4 = load_map(CLEAVE_DATA / "coderank_swebench_results.jsonl")
    sw_qw4 = load_map(CLEAVE_DATA / "qwen3_swebench_results.jsonl")
    sw_jn4 = load_map(CLEAVE_DATA / "dense_swebench_results.jsonl")
    sw_crf = load_map(CLEAVE_DATA / "coderank_fullfile_swebench_results.jsonl")
    sw_ids = sorted(sw_clv)
    sw_comps = [
        ("CodeRank (6.4K cap)", lambda i: sw_cr4[i]["dense"]),
        ("BM25+CodeRank (6.4K)", lambda i: sw_cr4[i]["bm25_plus_dense"]),
        ("Qwen3-0.6B (6.4K)", lambda i: sw_qw4[i]["dense"]),
        ("BM25+Qwen3 (6.4K)", lambda i: sw_qw4[i]["bm25_plus_dense"]),
        ("BM25+jina (6.4K)", lambda i: sw_jn4[i]["bm25_plus_dense"]),
        ("CodeRank Full-File", lambda i: sw_crf[i]["dense"]),
        ("BM25+CodeRank Full RRF", lambda i: sw_crf[i]["bm25_plus_dense"]),
    ]
    run_paired_block("SWE-Lite +AST BM25F vs 7 GPU Baselines", sw_ids, lambda i: sw_clv[i]["arms"]["bm25_ast"], sw_comps)

    # 5. Chunk-scaling OLS fit across cold first-issue repo runs
    print("\n" + "=" * 88)
    print("5. CHUNK-SCALING OLS FIT: T_cold = a + b * N_chunks (Lite n=12 cold & Multi-SWE n=10 cold)")
    print("=" * 88)

    def ols_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float, float, float]:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        syy = sum((y - my) ** 2 for y in ys)
        b = sxy / sxx
        a = my - b * mx
        r2 = (sxy ** 2) / (sxx * syy)
        return a, b, r2, mx, my

    for lbl, ds_map in [("SWE-bench Lite (12 cold repos / 300 issues)", sw_crf), ("Multi-SWE (10 cold repos / 150 issues)", ms_crf)]:
        pts = [(r["repo"], r["n_chunks"], r["cold_repo_idx_ms"]) for r in ds_map.values() if r.get("cold_repo_idx_ms") is not None]
        a, b, r2, mx, my = ols_fit([p[1] for p in pts], [p[2] for p in pts])
        all_chunks = [r["n_chunks"] for r in ds_map.values()]
        mean_all_ch = sum(all_chunks) / len(all_chunks)
        pred_all_ms = sum(a + b * c for c in all_chunks) / len(all_chunks)
        print(
            f"  {lbl}: a = {a:7.2f} ms, b = {b:.4f} ms/chunk, R^2 = {r2:.5f} "
            f"| cold mean = {my:.2f} ms @ {mx:.1f} chunks | full-{len(all_chunks)} mean chunks = {mean_all_ch:.1f} (OLS pred = {pred_all_ms:.1f} ms)"
        )


if __name__ == "__main__":
    main()
