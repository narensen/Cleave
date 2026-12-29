#!/usr/bin/env python3
"""Recompute every result table from the per-issue logs. CPU only, needs numpy.

    python3 analysis/reproduce_tables.py [--root .] [--out results.json]
"""
import argparse, json, sys
from collections import defaultdict
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "collect"))
from query_forms import EXTS, is_test

B, SEED = 10_000, 42
SPLITS = ("swe_lite", "verified_ood", "multiswe")


def load(*paths):
    out = {}
    for p in paths:
        with open(p) as f:
            out.update((r["instance_id"], r) for r in map(json.loads, filter(str.strip, f)))
    return out


def rr(ranked, gold):
    return next((1.0 / k for k, f in enumerate(ranked[:10], 1) if f in gold), 0.0)


def boot(d):
    """95% CI of the mean, resampling issues."""
    d = np.asarray(d, float)
    m = d[np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def boot_repo(d, repos):
    """95% CI of the mean, resampling whole repositories."""
    d, repos = np.asarray(d, float), np.asarray(repos)
    u = sorted(set(repos))
    s = np.array([d[repos == r].sum() for r in u]); n = np.array([(repos == r).sum() for r in u])
    i = np.random.default_rng(SEED).integers(0, len(u), (B, len(u)))
    return list(map(float, np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])))


def perm(d):
    d = np.asarray(d, float); obs = abs(d.mean())
    s = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(B, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12) + 1) / (B + 1))


def mcnemar(a, b):
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
    return w, l, p


def holm(ps):
    order = sorted(range(len(ps)), key=ps.__getitem__); out = [0.0] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - k))); out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="results.json")
    a = ap.parse_args(); L = Path(a.root) / "logs"; R = {}
    cand = load(L / "cleave_top30.jsonl"); split = {i: r["split"] for i, r in cand.items()}
    gold = {i: set(r["gt_files"]) for i, r in cand.items()}
    Q = load(L / "query_forms.jsonl"); S = load(L / "semble.jsonl"); abl = load(L / "cleave_ablations.jsonl")
    repo = {i: r["repo"] for i, r in S.items()}
    # One run of the released package behind every Cleave and BM25 score. Test files are dropped for every tool.
    def res(ranked, g):
        k = next((k for k, f in enumerate(ranked[:10], 1) if f in g), None)
        return {"rank": k, "mrr": 1 / k if k else 0.0, "f1": int(k == 1), "f5": int(bool(k) and k <= 5)}
    cpu = {i: {"arms": {"bm25_src": res(Q[i]["bm25"]["terms20"], gold[i]), "bm25_ast": res(Q[i]["cleave"]["terms20"], gold[i]),
                        "bm25_internal": res(abl[i]["arms"]["bm25_only"], gold[i]), "no_trigram": res(abl[i]["arms"]["no_trigram"], gold[i])}} for i in cand}
    full = {"CodeRankEmbed": load(L / "coderank_full_lite.jsonl", L / "coderank_full_verified.jsonl", L / "coderank_full_multiswe.jsonl"),
            "SweRankEmbed-Small": load(L / "swerank_full_lite.jsonl", L / "swerank_full_verified.jsonl", L / "swerank_full_multiswe.jsonl")}
    lazy = {"CodeRankEmbed": load(L / "coderank_scores_cleave.jsonl"), "SweRankEmbed-Small": load(L / "swerank_scores_cleave.jsonl")}
    src = load(L / "bm25_top30.jsonl")
    srcs = {"CodeRankEmbed": load(L / "coderank_scores_bm25.jsonl"), "SweRankEmbed-Small": load(L / "swerank_scores_bm25.jsonl")}
    ids = {s: sorted(i for i in cand if split[i] == s) for s in SPLITS}; ids["all"] = sorted(cand)
    R["corpus"] = {"issues": len(cand), "repos": len(set(repo.values())), "multi_file": sum(len(g) > 1 for g in gold.values()),
                   "per_split": {s: len(ids[s]) for s in SPLITS}}

    # --- effectiveness -------------------------------------------------------------------------
    def summ(rows):
        return [round(100 * float(np.mean([r["f1"] for r in rows])), 1), round(100 * float(np.mean([r["f5"] for r in rows])), 1), round(float(np.mean([r["mrr"] if (r["rank"] or 99) <= 10 else 0.0 for r in rows])), 4)]
    eff = defaultdict(dict)
    for s, I in ids.items():
        for arm in ("bm25_src", "bm25_internal", "bm25_ast"):
            eff[arm][s] = summ([cpu[i]["arms"][arm] for i in I])
        eff["no_trigram"][s] = summ([cpu[i]["arms"]["no_trigram"] for i in I])
        for m, F in full.items():
            if all(i in F for i in I):
                eff[m][s] = summ([F[i]["dense"] for i in I]); eff[m + "+bm25"][s] = summ([F[i]["bm25_plus_dense"] for i in I])
    others = {"Model2Vec": ("model2vec_python.jsonl", "model2vec_multiswe.jsonl"), "SPLADE": ("splade_full_multiswe.jsonl",),
              "CodeRankEmbed-6.4K": ("coderank_6k_lite.jsonl", "coderank_6k_multiswe.jsonl"), "Qwen3-0.6B-6.4K": ("qwen3_6k_lite.jsonl", "qwen3_6k_multiswe.jsonl"),
              "Jina-v2-code-6.4K": ("jina_6k_lite.jsonl", "jina_6k_multiswe.jsonl")}
    for n, fs in others.items():
        M = load(*(L / f for f in fs))
        for s, I in ids.items():
            if not all(i in M for i in I): continue
            for k in ("dense", "splade", "potion32_dense", "bm25_plus_dense"):
                if k in M[I[0]]: eff[n + ("+bm25" if k == "bm25_plus_dense" else "")][s] = summ([M[i][k] for i in I])
    R["effectiveness"] = eff

    def pair(I, f, g):
        x, y = [f(i) for i in I], [g(i) for i in I]; d = [p["mrr"] - q["mrr"] for p, q in zip(x, y)]
        w, l, p = mcnemar([p["f1"] for p in x], [q["f1"] for q in y])
        return {"a1_win": w, "a1_loss": l, "a1_p": p, "dmrr": boot(d), "dmrr_repo_ci": boot_repo(d, [repo[i] for i in I]), "mrr_p": perm(d)}
    A = lambda arm: (lambda i: cpu[i]["arms"][arm])
    R["paired"] = {}
    for s, I in ids.items():
        R["paired"][f"ast-src/{s}"] = pair(I, A("bm25_ast"), A("bm25_src")); R["paired"][f"ast-internal/{s}"] = pair(I, A("bm25_ast"), A("bm25_internal"))
        for m, F in full.items():
            if all(i in F for i in I): R["paired"][f"{m}-ast/{s}"] = pair(I, lambda i: F[i]["dense"], A("bm25_ast"))

    # --- replay: top-K frontier, fusion, candidate generator ------------------------------------
    def cands(m, i):
        s = lazy[m][i]["top30_scores"]; c = [(f, n) for f, n in cand[i]["top30"] if f in s]; seen = {f for f, _ in c}
        avg = max(1, round(lazy[m][i]["cand_chunks"] / max(1, len(s))))   # 3 issues: tie order differed between runs
        return c + [(f, avg) for f in s if f not in seen], s
    order = lambda c, s: sorted(c, key=lambda f: (-s[f], f))
    def rrf(c, s):
        d = {f: k for k, f in enumerate(order(c, s), 1)}; l = {f: k for k, f in enumerate(c, 1)}
        return sorted(c, key=lambda f: (-(1 / (60 + d[f]) + 1 / (60 + l[f])), f))
    R["frontier"], R["recall"], R["by_split"] = {}, {}, {}
    for m in lazy:
        I = sorted(lazy[m])
        rp = [repo[i] for i in I]; fu = np.array([full[m][i]["dense"]["mrr"] for i in I]); rows = {}
        for K in (0, 3, 5, 10, 20, 30):
            v, h, ch, g1, g5, hit = [], [], [], [], [], []
            for i in I:
                if K == 0:
                    x = cpu[i]["arms"]["bm25_ast"]; v.append(x["mrr"]); h.append(x["mrr"]); ch.append(0); g1.append(x["f1"]); g5.append(x["f5"]); hit.append(0); continue
                c, s = cands(m, i); f = [x for x, _ in c[:K]]; o = order(f, s); hit.append(bool(set(f) & gold[i]))
                v.append(rr(o, gold[i])); h.append(rr(rrf(f, s), gold[i])); ch.append(sum(n for _, n in c[:K]))
                g1.append(bool(o) and o[0] in gold[i]); g5.append(any(x in gold[i] for x in o[:5]))
            tot = np.array([lazy[m][i]["total_chunks"] for i in I]); tf = np.array([full[m][i]["n_chunks"] for i in I]); ch = np.array(ch)
            rows[K] = {"iss_pct": round(100 * float(np.minimum(1, ch / tot).mean()), 1), "chunk_pct": round(100 * float(ch.sum() / tot.sum()), 1),
                       "iss_pct_full_denominator": round(100 * float(np.minimum(1, ch / tf).mean()), 1), "chunk_pct_full_denominator": round(100 * float(ch.sum() / tf.sum()), 1),
                       "success": round(100 * float(np.mean(hit)), 1), "a1": round(100 * float(np.mean(g1)), 1), "a5": round(100 * float(np.mean(g5)), 1), "mrr": round(float(np.mean(v)), 4),
                       "delta": boot(np.array(v) - fu), "delta_repo_ci": boot_repo(np.array(v) - fu, rp),
                       "rrf_mrr": round(float(np.mean(h)), 4), "rrf_delta": boot(np.array(h) - fu), "rrf_delta_repo_ci": boot_repo(np.array(h) - fu, rp)}
            for s in SPLITS:
                J = [k for k, i in enumerate(I) if split[i] == s]
                if J: R["by_split"][f"{m}/K{K}/{s}"] = {"mrr": round(float(np.mean([v[k] for k in J])), 4), "full": round(float(fu[J].mean()), 4), "delta": boot([v[k] - fu[k] for k in J])}
        per = {K: [rr(order([x for x, _ in cands(m, i)[0][:K]], cands(m, i)[1]), gold[i]) if K else cpu[i]["arms"]["bm25_ast"]["mrr"] for i in I] for K in (0, 5, 10, 20, 30)}
        R.setdefault("oracle", {})[m] = {"best_of_cleave_and_full": round(float(np.maximum(per[0], fu).mean()), 4), "best_k_per_issue": round(float(np.max(list(per.values()), axis=0).mean()), 4)}
        rows["full"] = {"mrr": round(float(fu.mean()), 4), "a1": round(100 * float(np.mean([full[m][i]["dense"]["f1"] for i in I])), 1), "a5": round(100 * float(np.mean([full[m][i]["dense"]["f5"] for i in I])), 1)}
        R["frontier"][m] = rows
    # The two encoders against each other: with a full index, and in what they lose when only the top K files are encoded.
    loss = lambda m, i, K: rr(order([x for x, _ in cands(m, i)[0][:K]], cands(m, i)[1]), gold[i]) - full[m][i]["dense"]["mrr"]
    I = ids["all"]; rp = [repo[i] for i in I]; R["swerank_minus_coderank"] = {}
    for k, d in {"full": [full["SweRankEmbed-Small"][i]["dense"]["mrr"] - full["CodeRankEmbed"][i]["dense"]["mrr"] for i in I],
                 **{f"loss at K={K}": [loss("SweRankEmbed-Small", i, K) - loss("CodeRankEmbed", i, K) for i in I] for K in (5, 10, 20, 30)}}.items():
        R["swerank_minus_coderank"][k] = {"delta": boot(d), "delta_repo_ci": boot_repo(d, rp)}
    for K in (10, 20, 30):
        f = {i: {x for x, _ in cands("CodeRankEmbed", i)[0][:K]} for i in cand}
        R["recall"][K] = {"any": round(100 * float(np.mean([bool(f[i] & gold[i]) for i in cand])), 1), "all": round(100 * float(np.mean([gold[i] <= f[i] for i in cand])), 1)}
    gen = []
    for m in lazy:
        I = sorted(lazy[m])
        for K in (10, 20, 30):
            x, y, ra, rs, ca, cs = [], [], [], [], [], []
            for i in I:
                c, s = cands(m, i); f = [q for q, _ in c[:K]]; x.append(rr(order(f, s), gold[i])); ra.append(bool(set(f) & gold[i])); ca.append(sum(n for _, n in c[:K]))
                t = src[i]["top30"][:K]; s2 = srcs[m][i]["top30_scores"]; f2 = [q[0] for q in t]; y.append(rr(order([q for q in f2 if q in s2], s2), gold[i])); rs.append(bool(set(f2) & gold[i])); cs.append(sum(q[2] for q in t))
            d = np.array(x) - np.array(y); T = sum(lazy[m][i]["total_chunks"] for i in I); T2 = sum(src[i]["total_chunks"] for i in I)
            gen.append({"model": m, "K": K, "recall_bm25": round(100 * float(np.mean(rs)), 1), "recall_cleave": round(100 * float(np.mean(ra)), 1), "chunk_bm25": round(100 * sum(cs) / T2, 1), "chunk_cleave": round(100 * sum(ca) / T, 1),
                        "mrr_bm25": round(float(np.mean(y)), 4), "mrr_cleave": round(float(np.mean(x)), 4), "delta": boot(d), "delta_repo_ci": boot_repo(d, [repo[i] for i in I]), "p": round(perm(d), 4)})
    for r, h in zip(gen, holm([r["p"] for r in gen])): r["p_holm"] = round(h, 4)
    R["candidate_generator"] = gen

    # --- cost ----------------------------------------------------------------------------------
    clean = json.load(open(L / "cold_index_bs16.json")); cost = {}
    fc = lambda M: {r["repo"]: r["cold_repo_idx_ms"] for r in reversed(list(M.values())) if r.get("cold_repo_idx_ms")}
    fullt = {("CodeRankEmbed", "swe_lite"): fc(load(L / "coderank_full_lite.jsonl")), ("CodeRankEmbed", "multiswe"): {k: v["total_ms"] for k, v in clean["coderank_multiswe"].items()},
             ("SweRankEmbed-Small", "swe_lite"): {k: v["total_ms"] for k, v in clean["swerank_lite"].items()}, ("SweRankEmbed-Small", "multiswe"): fc(load(L / "swerank_full_multiswe.jsonl"))}
    for (m, s), F in fullt.items():
        c = {r["repo"]: r for r in lazy[m].values() if r["is_cold_repo"] and r["split"] == s}; q = sorted(c)
        build = np.array([c[r]["cpu_build_ms"] for r in q]); loc = np.array([c[r]["locate_ms"] for r in q]); lz = build + loc + np.array([c[r]["gpu_enc_ms"] + c[r]["query_ms"] for r in q]); fl = np.array([F[r] for r in q])
        g = lambda x: float(np.exp(np.log(x).mean()))
        cost[f"{m}/{s}"] = {"repos": len(q), "cpu_build_s": round(build.mean() / 1e3, 2), "cpu_total_s": round((build + loc).mean() / 1e3, 2), "lazy30_s": round(lz.mean() / 1e3, 2), "full_s": round(fl.mean() / 1e3, 2),
                            "full_over_lazy": round(fl.mean() / lz.mean(), 2), "full_over_lazy_range": [round(float((fl / lz).min()), 2), round(float((fl / lz).max()), 2)], "geomean_full_over_cpu_total": round(g(fl / (build + loc)), 1),
                            "geomean_full_over_build": round(g(fl / build), 1), "lazy_over_cpu_total": round(float(lz.mean() / (build + loc).mean()), 1), "slower_than_full": [r for r, x, y in zip(q, lz, fl) if x > y], "full_max": [q[int(fl.argmax())], round(float(fl.max()) / 1e3, 1)]}
    R["cost"] = cost

    warm = json.load(open(L / "warm_server_ms.json")); fl = fc(load(L / "coderank_full_lite.jsonl"))["sympy/sympy"]; tk = clean["coderank_multiswe"]["tokio-rs/tokio"]["total_ms"]
    qms = {n: round(float(np.mean([r["query_ms"] for r in load(L / n).values()])), 1) for n in ("coderank_full_lite.jsonl", "coderank_full_verified.jsonl", "coderank_full_multiswe.jsonl", "swerank_full_lite.jsonl", "swerank_full_verified.jsonl", "swerank_full_multiswe.jsonl")}
    cb = {r["repo"]: r["cpu_build_ms"] for r in lazy["CodeRankEmbed"].values() if r["is_cold_repo"]}
    R["warm"] = {"dense_query_ms": qms, "break_even_queries": {"sympy/sympy": round((fl - cb["sympy/sympy"]) / (warm["sympy/sympy"]["locate"] - qms["coderank_full_lite.jsonl"])), "tokio-rs/tokio": round((tk - cb["tokio-rs/tokio"]) / (warm["tokio-rs/tokio"]["locate"] - qms["coderank_full_multiswe.jsonl"]))}}
    cx = load(L / "context_control.jsonl").values()
    R["context_recall_pct"] = {k: round(100 * float(np.mean([r[k] for r in cx])), 1) for k in ("focus_hit", "graph_hit", "bm25_count_hit", "bm25_char_hit")}
    idc = load(L / "identifier_counts.jsonl"); R["by_identifiers"] = {}
    for n, lo, hi in (("0-2", 0, 2), ("3-5", 3, 5), ("6+", 6, 10 ** 9)):
        J = [i for i in cand if lo <= idc[i]["n_code_repo"] <= hi]
        R["by_identifiers"][n] = {"issues": len(J), "coderank_minus_cleave": boot([full["CodeRankEmbed"][i]["dense"]["mrr"] - cpu[i]["arms"]["bm25_ast"]["mrr"] for i in J])}

    sub = json.load(open(L / "locagent_subset_ids.json")); hot = json.load(open(L / "cold_index_hot_laptop.json"))
    R["locagent_subset_a1"] = {"issues": len(sub), "cleave": round(100 * float(np.mean([cpu[i]["arms"]["bm25_ast"]["f1"] for i in sub])), 1), **{m: round(100 * float(np.mean([F[i]["dense"]["f1"] for i in sub])), 1) for m, F in full.items()}}
    R["hot_laptop_sympy_s"] = round(hot["sympy/sympy"]["total_ms"] / 1e3, 1)

    # --- query form, and semble under the same forms ----------------------------------------------
    # semble: a file ranks by its best chunk among the top 100 (10 and 300 as a check); other languages and test files are dropped, then 30 kept.
    # Cleave's list was cut to 30 before the test filter, so this order can only help semble.
    FORMS = ("terms20", "terms20_first1500", "terms_first1500", "raw_first1500", "terms_all")
    keep = lambda i, k, form: [f for f in S[i]["semble"][form][k] if f.endswith(EXTS[S[i]["lang"]]) and not is_test(f)][:30]
    get = {"cleave": lambda i, f: Q[i]["cleave"][f], "bm25": lambda i, f: Q[i]["bm25"][f], **{f"semble@{k}": (lambda i, f, k=str(k): keep(i, k, f)) for k in (100, 10, 300)}}
    R["query_form"] = {}
    for s, I in {**ids, "python": sorted(ids["swe_lite"] + ids["verified_ood"])}.items():
        rp = [repo[i] for i in I]; V = {}; out = {"n": len(I)}
        for sys_, g in get.items():
            for form in FORMS:
                x = [g(i, form) for i in I]; v = V[sys_, form] = np.array([rr(l, gold[i]) for l, i in zip(x, I)])
                e = {"mrr": round(float(v.mean()), 4), "a1": round(100 * float(np.mean([bool(l) and l[0] in gold[i] for l, i in zip(x, I)])), 1), "a5": round(100 * float(np.mean([bool(set(l[:5]) & gold[i]) for l, i in zip(x, I)])), 1)}
                e.update({f"recall{K}": round(100 * float(np.mean([bool(set(l[:K]) & gold[i]) for l, i in zip(x, I)])), 1) for K in (10, 20, 30)}); out[f"{sys_}/{form}"] = e
        cr = np.array([full["CodeRankEmbed"][i]["dense"]["mrr"] for i in I]); cmp_ = lambda d: {"delta": boot(d), "delta_repo_ci": boot_repo(d, rp), "p": perm(d)}
        for form in FORMS:
            out[f"coderank-cleave/{form}"] = cmp_(cr - V["cleave", form]); out[f"coderank-semble/{form}"] = cmp_(cr - V["semble@100", form]); out[f"cleave-terms20/{form}"] = cmp_(V["cleave", form] - V["cleave", "terms20"])
            for o in ("bm25", "semble@100"): out[f"cleave-{o}/{form}"] = cmp_(V["cleave", form] - V[o, form])
            out[f"semble-bm25/{form}"] = cmp_(V["semble@100", form] - V["bm25", form])
        R["query_form"][s] = out
    same = lambda i: [x for x, _ in cand[i]["top30"]]; I = ids["all"]
    R["rerun_check"] = {"cleave_same_set": sum(set(Q[i]["cleave"]["terms20"]) == set(same(i)) for i in I), "cleave_same_list": sum(Q[i]["cleave"]["terms20"] == same(i) for i in I),
                        "bm25_same_list": sum(Q[i]["bm25"]["terms20"] == [x[0] for x in src[i]["top30"]] for i in I), "mrr_logged": round(float(np.mean([rr(same(i), gold[i]) for i in I])), 4), "mrr_rerun": R["query_form"]["all"]["cleave/terms20"]["mrr"]}
    # Four other settings of the fusion constants, on the benchmark that they were not tuned on.
    R["fusion_weights_multiswe"] = {k: float(np.mean([rr(abl[i]["weights"][k], gold[i]) for i in ids["multiswe"]])) for k in abl[ids["multiswe"][0]]["weights"]}

    # --- by language, on Multi-SWE-bench -----------------------------------------------------------
    R["by_language"] = {}
    for g in ("go", "rust", "ts"):
        I = [i for i in ids["multiswe"] if S[i]["lang"] == g]
        sys_ = {"BM25": lambda i: cpu[i]["arms"]["bm25_src"], "Cleave, no symbols": lambda i: cpu[i]["arms"]["bm25_internal"], "Cleave": lambda i: cpu[i]["arms"]["bm25_ast"],
                "Semble": lambda i: res(keep(i, "100", "terms20"), gold[i]), "CodeRankEmbed": lambda i: full["CodeRankEmbed"][i]["dense"], "SweRankEmbed-Small": lambda i: full["SweRankEmbed-Small"][i]["dense"]}
        v = {n: np.array([f(i)["mrr"] if (f(i)["rank"] or 99) <= 10 else 0.0 for i in I]) for n, f in sys_.items()}; rp = [repo[i] for i in I]
        R["by_language"][g] = {"issues": len(I), "repos": len(set(rp)), "mrr": {n: float(x.mean()) for n, x in v.items()}, "a1": {n: 100 * float(np.mean([f(i)["f1"] for i in I])) for n, f in sys_.items()},
                               "cleave_success30": 100 * float(np.mean([bool(set(Q[i]["cleave"]["terms20"]) & gold[i]) for i in I])),
                               "top30_minus_full": {m: {"delta": boot([loss(m, i, 30) for i in I]), "delta_repo_ci": boot_repo([loss(m, i, 30) for i in I], rp)} for m in lazy},
                               **{f"Cleave-{n}": {"delta": boot(v["Cleave"] - v[n]), "delta_repo_ci": boot_repo(v["Cleave"] - v[n], rp)} for n in ("BM25", "Cleave, no symbols", "Semble", "CodeRankEmbed")}}

    # Web addresses in the query: how many selected terms occur only there, and Vue's issues with the addresses removed.
    W = load(L / "query_links.jsonl"); I = [i for i in ids["all"] if "no_links" in W[i]]; heavy = [i for i in ids["all"] if 2 * W[i]["terms_only_in_links"] >= W[i]["terms"]]
    R["query_links"] = {"vue_issues": len(I), "half_or_more_terms_from_links": {"vue": len(set(heavy) & set(I)), "other": len(set(heavy) - set(I)), "other_issues": len(ids["all"]) - len(I)}}
    for s in ("cleave", "bm25"):
        b, c = (np.array([rr(x[i], gold[i]) for i in I]) for x in ({i: Q[i][s]["terms20"] for i in I}, {i: W[i]["no_links"][s]["terms20"] for i in I}))
        R["query_links"][s] = {"mrr": float(b.mean()), "mrr_no_links": float(c.mean()), "delta": boot(c - b),
                               **{k: 100 * float(np.mean([bool(set(x[i]) & gold[i]) for i in I])) for k, x in (("success30", {i: Q[i][s]["terms20"] for i in I}), ("success30_no_links", {i: W[i]["no_links"][s]["terms20"] for i in I}))}}

    T = json.load(open(L / "cold_times_cleave_semble.json"))["rows"]
    R["cleave_semble_cold_s"] = {"repos": len(T), **{k: round(float(np.mean([r["median"][k] for r in T])), 2) for k in T[0]["median"]}, "semble_builds_faster": sum(r["median"]["semble_build_s"] < r["median"]["cleave_build_s"] for r in T),
                                 "cleave_command_faster": sum(r["median"]["cleave_command_s"] < r["median"]["semble_command_s"] for r in T)}
    json.dump(R, open(a.out, "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
