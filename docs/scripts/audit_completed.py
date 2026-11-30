#!/usr/bin/env python3
"""
Exact CPU-only audit of ALL completed artifacts in scratch/:
1. Schema sizes (Slim vs Verbose CleaveTools + cleave mcp 7-tool schema)
2. Ablation matrices + Default smart_context (Lite 300, LocAgent 274, Verified OOD 407, Multi-SWE 150, Pooled 857)
3. LocAgent n=274 exact matched comparison across neural & CPU baselines
4. Weight sensitivity (SWE-Lite LOO, Verified OOD LOO)
5. Multi-SWE language breakdown + Model2Vec + SPLADE + CodeRank 6.4K vs Full-File
6. E2E Grok-4.7 N=26 (78 clean runs) full audit: resolution, non-timeout, timeouts, schema overhead, paired latency/tokens/cost/tool-calls, stratified breakdown
"""
import json, math, random, statistics
from collections import defaultdict
from pathlib import Path

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
load_jsonl = lambda name: [json.loads(l) for l in (SCRATCH / name).read_text().splitlines() if l.strip()]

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

def boot_delta_pct_ci(base_vals, arm_vals, B=10000, seed=42):
    rng = random.Random(seed)
    n = len(base_vals)
    b_m = sum(base_vals) / n
    a_m = sum(arm_vals) / n
    deltas, pcts = [], []
    for _ in range(B):
        idxs = [rng.randrange(n) for _ in range(n)]
        bs = sum(base_vals[i] for i in idxs)
        ar = sum(arm_vals[i] for i in idxs)
        deltas.append((ar - bs) / n)
        pcts.append(100.0 * (ar - bs) / bs)
    deltas.sort()
    pcts.sort()
    return (a_m - b_m, deltas[int(0.025*B)], deltas[int(0.975*B)],
            100.0 * (a_m - b_m) / b_m, pcts[int(0.025*B)], pcts[int(0.975*B)])

def summarise_arms(records, arms):
    n = len(records)
    out = {}
    for a in arms:
        rks = [r["arms"][a]["rank"] for r in records if a in r["arms"]]
        if len(rks) != n:
            continue
        f1 = sum(1 for k in rks if k == 1) / n
        f3 = sum(1 for k in rks if k is not None and k <= 3) / n
        f5 = sum(1 for k in rks if k is not None and k <= 5) / n
        f10 = sum(1 for k in rks if k is not None and k <= 10) / n
        mrr = sum((1.0/k if k is not None and k <= 10 else 0.0) for k in rks) / n
        lats = sorted(r["arms"][a]["ms"] for r in records if r["arms"][a].get("ms") is not None)
        med_ms = statistics.median(lats) if lats else None
        out[a] = (n, f1, f3, f5, f10, mrr, med_ms)
    return out

def main():
    # Inspect Verified OOD keys
    for fn in ["swebench_verified_ood_django.jsonl", "swebench_verified_ood_other.jsonl", "swebench_verified_ood_loo_django.jsonl", "swebench_verified_ood_loo_other.jsonl"]:
        r = json.loads((SCRATCH / fn).read_text().splitlines()[0])
        print("KEYS", fn, sorted(r["arms"].keys()))

    lite = load_jsonl("swebench_300_results.jsonl")
    ood = load_jsonl("swebench_verified_ood_django.jsonl") + load_jsonl("swebench_verified_ood_other.jsonl")
    ood_loo = load_jsonl("swebench_verified_ood_loo_django.jsonl") + load_jsonl("swebench_verified_ood_loo_other.jsonl")
    ms = load_jsonl("multiswe_results.jsonl")
    loc_ids = json.loads((SCRATCH / "locagent_274_ids.json").read_text())

    # Merge ood + ood_loo if needed (or see what ood_loo has)
    ood_loo_map = {r["instance_id"]: r for r in ood_loo}

    arms_lite_ms = ["bm25_src", "bm25_internal", "bm25_ast", "bm25_ast_anchors", "no_anchors", "no_trigram", "no_graph", "full"]
    arms_ood = ["bm25_src", "bm25_internal", "bm25_ast", "bm25_ast_anchors", "full"]

    print("\n================ 1. ABLATION MATRICES & SMART_CONTEXT DEFAULT ================")
    for title, recs, arms in [
        ("SWE-Lite (n=300)", lite, arms_lite_ms),
        ("LocAgent Subset (n=274)", [r for r in lite if r["instance_id"] in set(loc_ids)], arms_lite_ms),
        ("Verified OOD (n=407)", ood, arms_ood),
        ("Verified OOD LOO extra (n=407)", ood_loo, sorted(ood_loo[0]["arms"].keys())),
        ("Multi-SWE (n=150)", ms, arms_lite_ms),
    ]:
        print(f"\n[{title}]")
        for a, (n, a1, a3, a5, a10, mrr, med_ms) in summarise_arms(recs, arms).items():
            ms_str = f"{med_ms:.1f}ms" if med_ms is not None else "   n/a"
            print(f"  {a:18s}: A@1={100*a1:5.2f}% A@3={100*a3:5.2f}% A@5={100*a5:5.2f}% A@10={100*a10:5.2f}% MRR={mrr:.4f} med={ms_str}")

    # Default smart_context theorem across N=857
    print("\n[Default smart_context Theorem (Focus -> 1-Hop Slice) vs Unified bm25_ast (ctx_bm25ast_and_scores_857)]")
    for lbl, recs in [("SWE-Lite (300)", lite), ("Verified OOD (407)", ood), ("Multi-SWE (150)", ms), ("POOLED (857)", lite + ood + ms)]:
        n = len(recs)
        foc = [1 if r["focus_file_hit"] else 0 for r in recs]
        slc = [1 if r["slice_file_hit"] else 0 for r in recs]
        hunk = sum(1 for r in recs if r.get("focus_hunk_hit"))
        p, w, l = mcnemar_p(foc, slc)
        dt = sum(r["delivered_tok"] for r in recs)/n
        nt = sum(r["naive_tok"] for r in recs)/n
        sv = sum(r["saved_pct"] for r in recs)/n
        print(f"  {lbl:18s}: focus={sum(foc)}/{n} ({100*sum(foc)/n:.1f}%) -> slice={sum(slc)}/{n} ({100*sum(slc)/n:.1f}%) | +{w}/-{l} p={p:.2e} | hunk={hunk}/{n} ({100*hunk/n:.1f}%) | avg_tok={dt:.1f} naive={nt:.1f} saved={sv:.2f}%")

    # Multi-SWE per language
    print("\n[Multi-SWE by Language (n=150)]")
    for lg in sorted({r["lang"] for r in ms}):
        sub = [r for r in ms if r["lang"] == lg]
        print(f"  -- lang={lg} (n={len(sub)}) --")
        for a, (n, a1, a3, a5, a10, mrr, _) in summarise_arms(sub, ["bm25_src", "bm25_ast", "no_trigram", "full"]).items():
            print(f"    {a:12s}: A@1={100*a1:5.1f}% A@5={100*a5:5.1f}% MRR={mrr:.4f}")

    # Multi-SWE SweRank per language
    sr_ms = {r["instance_id"]: r for r in load_jsonl("swerank_fullfile_multiswe_results.jsonl")}
    print("\n[SweRank Multi-SWE by Language]")
    for lg in ["go", "rust", "ts"]:
        sub = [r for r in ms if r["lang"] == lg]
        rks = [sr_ms[r["instance_id"]]["dense"]["rank"] for r in sub]
        rrf = [sr_ms[r["instance_id"]]["bm25_plus_dense"]["rank"] for r in sub]
        n = len(sub)
        for nm, ks in [("SweRank Dense", rks), ("BM25+SweRank", rrf)]:
            print(f"  {lg:5s} ({n:2d}) {nm:13s}: A@1={100*sum(k==1 for k in ks)/n:5.1f}% A@5={100*sum(k is not None and k<=5 for k in ks)/n:5.1f}% MRR={sum((1/k if k and k<=10 else 0) for k in ks)/n:.4f}")

    # Multi-SWE SPLADE per language
    sp_ms = {r["instance_id"]: r for r in load_jsonl("splade_fullfile_multiswe_results.jsonl")}
    print("SPLADE sample keys:", sorted(next(iter(sp_ms.values())).keys()))
    for lg in ["go", "rust", "ts"]:
        sub = [r for r in ms if r["lang"] == lg]
        n = len(sub)
        rks = [sp_ms[r["instance_id"]]["dense"]["rank"] for r in sub] if "dense" in next(iter(sp_ms.values())) else [sp_ms[r["instance_id"]]["splade"]["rank"] for r in sub]
        print(f"  SPLADE {lg:5s} ({n:2d}): A@1={100*sum(k==1 for k in rks)/n:5.1f}% A@5={100*sum(k is not None and k<=5 for k in rks)/n:5.1f}% MRR={sum((1/k if k and k<=10 else 0) for k in rks)/n:.4f}")

    # LocAgent n=274 dense models
    print("\n[LocAgent n=274 Exact-Denominator Neural vs CPU]")
    cr_64 = {r["instance_id"]: r for r in load_jsonl("coderank_swebench_results.jsonl")}
    cr_ff = {r["instance_id"]: r for r in load_jsonl("coderank_fullfile_swebench_results.jsonl")}
    qw_64 = {r["instance_id"]: r for r in load_jsonl("qwen3_swebench_results.jsonl")}
    jn_64 = {r["instance_id"]: r for r in load_jsonl("dense_swebench_results.jsonl")}
    m2v = {r["instance_id"]: r for r in load_jsonl("model2vec_python_707_results.jsonl")}
    for lbl, src, keys in [
        ("CodeRank_6.4K", cr_64, ["dense", "bm25_plus_dense"]),
        ("CodeRank_FullFile", cr_ff, ["dense", "bm25_plus_dense"]),
        ("Qwen3_6.4K", qw_64, ["dense", "bm25_plus_dense"]),
        ("jina_6.4K", jn_64, ["dense", "bm25_plus_dense"]),
        ("Model2Vec_Python", m2v, ["potion32_dense", "bm25_plus_potion32", "potion8_dense"]),
    ]:
        for k in keys:
            rks = [src[i][k]["rank"] for i in loc_ids]
            f1 = 100*sum(1 for x in rks if x == 1)/274
            f3 = 100*sum(1 for x in rks if x is not None and x <= 3)/274
            f5 = 100*sum(1 for x in rks if x is not None and x <= 5)/274
            f10 = 100*sum(1 for x in rks if x is not None and x <= 10)/274
            mrr = sum((1.0/x if x is not None and x <= 10 else 0.0) for x in rks)/274
            print(f"  {lbl:18s} {k:18s}: A@1={f1:5.2f}% A@3={f3:5.2f}% A@5={f5:5.2f}% A@10={f10:5.2f}% MRR={mrr:.4f}")

    print("\n================ 2. E2E GROK-4.7 N=26 (78 RUNS) FULL AUDIT ================")
    e2e = load_jsonl("e2e_grok_stratified.jsonl")
    by_id = defaultdict(dict)
    for r in e2e:
        by_id[r["task_id"]][r["arm"]] = r
    ids = sorted(by_id)
    assert len(ids) == 26 and len(e2e) == 78
    for arm in ["baseline", "tm_flow_slim", "tm_flow_verbose"]:
        rows = [by_id[i][arm] for i in ids]
        n = len(rows)
        res_n = sum(1 for r in rows if r["resolved"])
        loc_n = sum(1 for r in rows if r["localized"])
        to_n = sum(1 for r in rows if r["input_tokens"] == 0)
        non_to = [r for r in rows if r["input_tokens"] > 0]
        non_to_res = sum(1 for r in non_to if r["resolved"])
        sch = sorted({r["schema_bytes"] for r in rows})
        fb = [r["flow_build_ms"] for r in rows]
        fby = [r["flow_bytes"] for r in rows]
        print(f"  {arm:15s}: res={res_n}/{n} ({100*res_n/n:4.1f}%) | loc={loc_n}/{n} ({100*loc_n/n:4.1f}%) | timeout(in=0)={to_n} | non_to_res={non_to_res}/{len(non_to)} ({100*non_to_res/len(non_to):4.1f}%) | schema_bytes={sch} | avg_flow_build={sum(fb)/n:.0f}ms | avg_flow_bytes={sum(fby)/n:.0f}")

    print("\n[E2E Paired Comparisons on Common Non-Timeout (in_tokens > 0) & Both-Resolved]")
    for a, b in [("baseline", "tm_flow_slim"), ("baseline", "tm_flow_verbose"), ("tm_flow_verbose", "tm_flow_slim")]:
        common = [i for i in ids if by_id[i][a]["input_tokens"] > 0 and by_id[i][b]["input_tokens"] > 0]
        both_res = [i for i in common if by_id[i][a]["resolved"] and by_id[i][b]["resolved"]]
        for tag, sub in [(f"{a}->{b} non-to (n={len(common)})", common), (f"{a}->{b} both-res (n={len(both_res)})", both_res)]:
            wa = [by_id[i][a]["seconds"] for i in sub]
            wb = [by_id[i][b]["seconds"] for i in sub]
            ia = [by_id[i][a]["input_tokens"] for i in sub]
            ib = [by_id[i][b]["input_tokens"] for i in sub]
            ca = [by_id[i][a]["cache_read_tokens"] for i in sub]
            cb = [by_id[i][b]["cache_read_tokens"] for i in sub]
            ra = [x + y for x, y in zip(ia, ca)]
            rb = [x + y for x, y in zip(ib, cb)]
            oa = [by_id[i][a]["output_tokens"] for i in sub]
            ob = [by_id[i][b]["output_tokens"] for i in sub]
            e1a = [x + 0.10*y for x, y in zip(ia, ca)]
            e1b = [x + 0.10*y for x, y in zip(ib, cb)]
            ga = [by_id[i][a]["grep_calls"] for i in sub]
            gb = [by_id[i][b]["grep_calls"] for i in sub]
            fa = [by_id[i][a]["flow_calls"] for i in sub]
            fb = [by_id[i][b]["flow_calls"] for i in sub]
            ta = [by_id[i][a]["tool_calls"] for i in sub]
            tb = [by_id[i][b]["tool_calls"] for i in sub]
            dw, wlo, whi, pwt, wplo, wphi = boot_delta_pct_ci(wa, wb)
            dr, rlo, rhi, pr, rplo, rphi = boot_delta_pct_ci(ra, rb)
            di, ilo, ihi, pi, iplo, iphi = boot_delta_pct_ci(ia, ib)
            de, elo, ehi, pe, eplo, ephi = boot_delta_pct_ci(e1a, e1b)
            print(f"  {tag}:")
            print(f"    wall  : {sum(wa)/len(sub):6.1f}s -> {sum(wb)/len(sub):6.1f}s ({pwt:+5.1f}%, d={dw:+.1f}s 95%CI [{wlo:+.1f}, {whi:+.1f}], pct [{wplo:+.1f}%, {wphi:+.1f}%])")
            print(f"    in_tok: {sum(ia)/len(sub):7.0f} -> {sum(ib)/len(sub):7.0f} ({pi:+5.1f}%, d={di:+.0f} 95%CI [{ilo:+.0f}, {ihi:+.0f}], pct [{iplo:+.1f}%, {iphi:+.1f}%])")
            print(f"    raw_in: {sum(ra)/len(sub):7.0f} -> {sum(rb)/len(sub):7.0f} ({pr:+5.1f}%, d={dr:+.0f} 95%CI [{rlo:+.0f}, {rhi:+.0f}], pct [{rplo:+.1f}%, {rphi:+.1f}%])")
            print(f"    eff10 : {sum(e1a)/len(sub):7.0f} -> {sum(e1b)/len(sub):7.0f} ({pe:+5.1f}%, d={de:+.0f} 95%CI [{elo:+.0f}, {ehi:+.0f}], pct [{eplo:+.1f}%, {ephi:+.1f}%])")
            print(f"    out   : {sum(oa)/len(sub):7.0f} -> {sum(ob)/len(sub):7.0f} | tools={sum(ta)/len(sub):.1f}->{sum(tb)/len(sub):.1f} | grep={sum(ga)/len(sub):.1f}->{sum(gb)/len(sub):.1f} | cleave={sum(fa)/len(sub):.1f}->{sum(fb)/len(sub):.1f}")

    # By stratum Baseline -> Slim on common non-timeout
    print("\n[E2E Baseline vs Slim by Stratum (common non-timeout n=19)]")
    common_bs = [i for i in ids if by_id[i]["baseline"]["input_tokens"] > 0 and by_id[i]["tm_flow_slim"]["input_tokens"] > 0]
    for st in sorted({by_id[i]["baseline"]["stratum"] for i in common_bs}):
        sub = [i for i in common_bs if by_id[i]["baseline"]["stratum"] == st]
        wb = [by_id[i]["baseline"]["seconds"] for i in sub]
        ws = [by_id[i]["tm_flow_slim"]["seconds"] for i in sub]
        ib = [by_id[i]["baseline"]["input_tokens"] for i in sub]
        is_ = [by_id[i]["tm_flow_slim"]["input_tokens"] for i in sub]
        rb = [by_id[i]["baseline"]["input_tokens"] + by_id[i]["baseline"]["cache_read_tokens"] for i in sub]
        rs = [by_id[i]["tm_flow_slim"]["input_tokens"] + by_id[i]["tm_flow_slim"]["cache_read_tokens"] for i in sub]
        gb = [by_id[i]["baseline"]["grep_calls"] for i in sub]
        gs = [by_id[i]["tm_flow_slim"]["grep_calls"] for i in sub]
        fs = [by_id[i]["tm_flow_slim"]["flow_calls"] for i in sub]
        print(f"  {st:18s} (n={len(sub)}): wall {sum(wb)/len(sub):5.1f}s->{sum(ws)/len(sub):5.1f}s ({100*(sum(ws)-sum(wb))/sum(wb):+.1f}%) | in_tok {sum(ib)/len(sub):.0f}->{sum(is_)/len(sub):.0f} ({100*(sum(is_)-sum(ib))/sum(ib):+.1f}%) | raw_in {sum(rb)/len(sub):.0f}->{sum(rs)/len(sub):.0f} ({100*(sum(rs)-sum(rb))/sum(rb):+.1f}%) | grep {sum(gb)/len(sub):.1f}->{sum(gs)/len(sub):.1f} | cleave={sum(fs)/len(sub):.1f}")

    # Print all 26 issues summary table cleanly
    print("\n[E2E Discordances / Timeouts / Schema Effects]")
    for i in ids:
        r0, r1, r2 = by_id[i]["baseline"], by_id[i]["tm_flow_slim"], by_id[i]["tm_flow_verbose"]
        print(f"  {i:28s} [{r0['stratum'][:5]}]: base=({str(r0['resolved']):5s},{r0['seconds']:5.1f}s,in={r0['input_tokens']:6d},c={r0['cache_read_tokens']:7d},g={r0['grep_calls']:2d}) | slim=({str(r1['resolved']):5s},{r1['seconds']:5.1f}s,in={r1['input_tokens']:6d},c={r1['cache_read_tokens']:7d},f={r1['flow_calls']:2d},g={r1['grep_calls']:2d}) | verb=({str(r2['resolved']):5s},{r2['seconds']:5.1f}s,in={r2['input_tokens']:6d},c={r2['cache_read_tokens']:7d},f={r2['flow_calls']:2d},g={r2['grep_calls']:2d})")

if __name__ == "__main__":
    main()
