#!/usr/bin/env python3
"""
SIGIR/FSE Statistical Rigor & Failure-Mode Analysis over all 857 issues:
1. Identifier-Present vs. Identifier-Absent bucket split across 4 languages (n=857).
2. Continuous-metric significance (MRR & first-hit NDCG@10):
   - Two-sided Paired Permutation / Randomization test (B=20,000)
   - Two-sided Wilcoxon Signed-Rank test (tie-corrected normal approx)
   - Holm-Bonferroni multiple-testing correction across arms
3. Surgical Qualitative Case Study miner across SWE-L, Verified OOD, Multi-SWE, & E2E.
"""
import ast
import json
import math
import random
import re
import subprocess
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"

LANG_EXTS = {
    "python": (".py",),
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}

GENERIC_NAMES = {
    "main", "init", "__init__", "setup", "test", "tests", "args", "kwargs",
    "self", "cls", "this", "props", "state", "value", "values", "data",
    "item", "items", "name", "names", "type", "types", "list", "dict",
    "error", "errors", "options", "config", "default", "index", "result",
    "results", "output", "input", "render", "update", "create", "delete",
    "parse", "format", "check", "valid", "match", "clone", "copy", "from",
    "into", "with", "none", "true", "false", "null", "undefined", "string",
    "number", "boolean", "core", "utils", "util", "helper", "helpers",
    "common", "base", "model", "models", "view", "views", "node", "nodes",
    "file", "files", "path", "line", "lines", "info", "warn", "debug",
    "read", "write", "open", "close", "load", "save", "find", "search",
    "filter", "sort", "clean", "clear", "reset", "start", "stop", "next",
}


def resolve_sw_repo(repo: str) -> Path:
    for sep in ("_", "__"):
        cand = SW_REPOS / repo.replace("/", sep)
        if cand.exists():
            return cand
    raise FileNotFoundError(repo)


def extract_gt_files(patch: str, exts: tuple[str, ...]) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(exts)]


def git_show_file(repo_dir: Path, commit: str, path: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo_dir), "show", f"{commit}:{path}"],
        capture_output=True, text=True, errors="replace",
    )
    return r.stdout if r.returncode == 0 else ""


def extract_ast_symbols(code: str, lang: str) -> set[str]:
    syms: set[str] = set()
    if not code:
        return syms
    if lang == "python":
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms.add(node.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            syms.add(t.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    syms.add(node.target.id)
        except SyntaxError:
            for m in re.finditer(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", code, re.M):
                syms.add(m.group(1))
    elif lang == "rust":
        pat = r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|type|const|static|mod|macro_rules!)\s+([A-Za-z_][A-Za-z0-9_]*)"
        syms.update(m.group(1) for m in re.finditer(pat, code))
    elif lang == "go":
        pat = r"\bfunc\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)|\btype\s+([A-Za-z_][A-Za-z0-9_]*)\b"
        for m in re.finditer(pat, code):
            syms.add(m.group(1) or m.group(2))
    elif lang == "ts":
        pat = r"(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)|^\s*(?:public|private|protected|async|static|\s)*([A-Za-z_][A-Za-z0-9_]{2,})\s*\("
        for m in re.finditer(pat, code, re.M):
            g = m.group(1) or m.group(2)
            if g and g not in {"if", "for", "while", "switch", "catch", "return"}:
                syms.add(g)
    return {s for s in syms if len(s) >= 4 and s.lower() not in GENERIC_NAMES}


def classify_issue(issue_text: str, gt_files: list[str], repo_dir: Path, commit: str, lang: str) -> tuple[bool, list[str]]:
    """Return (is_identifier_present, matched_tokens)."""
    targets: set[str] = set()
    for f in gt_files:
        base = f.rsplit("/", 1)[-1]
        targets.add(base)  # e.g., models.py
        stem = base.rsplit(".", 1)[0]
        if len(stem) >= 4 and stem.lower() not in GENERIC_NAMES:
            targets.add(stem)
        code = git_show_file(repo_dir, commit, f)
        targets.update(extract_ast_symbols(code, lang))

    # Whole-token case-insensitive matching against issue text tokens + path occurrences
    issue_low = issue_text.lower()
    issue_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", issue_low))
    matched = []
    for t in sorted(targets):
        tl = t.lower()
        if "." in tl:
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(tl) + r"(?![A-Za-z0-9_])", issue_low):
                matched.append(t)
        elif tl in issue_words:
            matched.append(t)
    return (len(matched) > 0), matched[:8]


# --- Statistical tests ---
def mcnemar_exact(a: list[int], b: list[int]) -> tuple[float, int, int]:
    w = sum(1 for x, y in zip(a, b) if not x and y)
    l = sum(1 for x, y in zip(a, b) if x and not y)
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return p, w, l


def paired_perm_p(va: list[float], vb: list[float], n_perm: int = 20000, seed: int = 42) -> float:
    """Two-sided paired sign-flip randomization test on non-zero differences."""
    diffs = [b - a for a, b in zip(va, vb) if abs(b - a) > 1e-12]
    if not diffs:
        return 1.0
    obs = abs(sum(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1.0) / (n_perm + 1.0)


def wilcoxon_p(va: list[float], vb: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank test with tie & zero-handling."""
    diffs = [b - a for a, b in zip(va, vb) if abs(b - a) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    pairs = sorted((abs(d), 1 if d > 0 else -1) for d in diffs)
    ranks = [0.0] * n
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_adj += t * (t * t - 1)
        i = j
    w_plus = sum(r for r, (_, sgn) in zip(ranks, pairs) if sgn > 0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
    if var <= 0:
        return 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def ndcg_first(arm_dict: dict) -> float:
    r = arm_dict.get("rank")
    if r is None or r > 10:
        return 0.0
    return 1.0 / math.log2(r + 1.0)


def load_all():
    # Load datasets
    sw_lite = {x["instance_id"]: x for x in json.loads((SCRATCH / "swebench_lite.json").read_text())}
    vo_data = {x["instance_id"]: x for x in json.loads((SCRATCH / "swebench_verified_ood.json").read_text())}
    ms_meta = {}
    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        for l in ds_path.read_text().splitlines():
            if not l.strip():
                continue
            item = json.loads(l)
            iid = f"{item['org']}__{item['repo']}-{item['number']}"
            issues = item.get("resolved_issues") or []
            issue_text = "\n\n".join(f"{it.get('title','')}\n{it.get('body','')}".strip() for it in issues if it.get("title") or it.get("body")).strip()
            ms_meta[iid] = {
                "repo": f"{item['org']}/{item['repo']}",
                "lang": lang,
                "base_commit": (item.get("base") or {}).get("sha", ""),
                "patch": item.get("fix_patch") or "",
                "problem_statement": issue_text,
            }

    # Load eval JSONLs
    sw_rows = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "swebench_300_results.jsonl").read_text().splitlines()) if r}
    sw_cr = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "coderank_swebench_results.jsonl").read_text().splitlines()) if r}
    sw_qw = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "qwen3_swebench_results.jsonl").read_text().splitlines()) if r}
    sw_jn = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "dense_swebench_results.jsonl").read_text().splitlines()) if r}

    vo_rows = {}
    for fn in ("swebench_verified_ood_django.jsonl", "swebench_verified_ood_other.jsonl"):
        for r in map(json.loads, (SCRATCH / fn).read_text().splitlines()):
            vo_rows[r["instance_id"]] = r
    for fn in ("swebench_verified_ood_loo_django.jsonl", "swebench_verified_ood_loo_other.jsonl"):
        for r in map(json.loads, (SCRATCH / fn).read_text().splitlines()):
            vo_rows[r["instance_id"]]["arms"].update(r["arms"])

    ms_rows = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "multiswe_results.jsonl").read_text().splitlines()) if r}
    ms_cr = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "coderank_multiswe_results.jsonl").read_text().splitlines()) if r}
    ms_qw = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "qwen3_multiswe_results.jsonl").read_text().splitlines()) if r}
    ms_jn = {r["instance_id"]: r for r in map(json.loads, (SCRATCH / "dense_multiswe_results.jsonl").read_text().splitlines()) if r}

    return sw_lite, vo_data, ms_meta, sw_rows, sw_cr, sw_qw, sw_jn, vo_rows, ms_rows, ms_cr, ms_qw, ms_jn


def main():
    sw_lite, vo_data, ms_meta, sw_rows, sw_cr, sw_qw, sw_jn, vo_rows, ms_rows, ms_cr, ms_qw, ms_jn = load_all()

    # Build unified records across 857 issues
    all_items = []
    for iid, row in sorted(sw_rows.items()):
        meta = sw_lite[iid]
        gt = extract_gt_files(meta["patch"], LANG_EXTS["python"])
        present, matched = classify_issue(meta["problem_statement"], gt, resolve_sw_repo(meta["repo"]), meta["base_commit"], "python")
        all_items.append({
            "split": "swe_lite", "iid": iid, "repo": meta["repo"], "lang": "python",
            "id_present": present, "matched": matched, "text": meta["problem_statement"],
            "gt_files": gt, "patch": meta["patch"], "row": row,
            "cr": sw_cr[iid], "qw": sw_qw[iid], "jn": sw_jn[iid],
        })

    for iid, row in sorted(vo_rows.items()):
        meta = vo_data[iid]
        gt = extract_gt_files(meta["patch"], LANG_EXTS["python"])
        present, matched = classify_issue(meta["problem_statement"], gt, resolve_sw_repo(meta["repo"]), meta["base_commit"], "python")
        all_items.append({
            "split": "verified_ood", "iid": iid, "repo": meta["repo"], "lang": "python",
            "id_present": present, "matched": matched, "text": meta["problem_statement"],
            "gt_files": gt, "patch": meta["patch"], "row": row,
            "cr": None, "qw": None, "jn": None,
        })

    for iid, row in sorted(ms_rows.items()):
        meta = ms_meta[iid]
        lang = row["lang"]
        gt = extract_gt_files(meta["patch"], LANG_EXTS[lang])
        repo_dir = MS_REPOS / meta["repo"].replace("/", "__")
        present, matched = classify_issue(meta["problem_statement"], gt, repo_dir, meta["base_commit"], lang)
        all_items.append({
            "split": "multiswe", "iid": iid, "repo": meta["repo"], "lang": lang,
            "id_present": present, "matched": matched, "text": meta["problem_statement"],
            "gt_files": gt, "patch": meta["patch"], "row": row,
            "cr": ms_cr[iid], "qw": ms_qw[iid], "jn": ms_jn[iid],
        })

    print(f"Total unified issues classified: {len(all_items)}")

    # === TASK 1: Identifier-Present vs Identifier-Absent across 857 issues ===
    print("\n" + "="*80)
    print("TASK 1: IDENTIFIER-PRESENT vs. IDENTIFIER-ABSENT BUCKET SPLIT (N=857)")
    print("="*80)

    def summarize_bucket(items: list[dict], label: str, has_dense: bool):
        if not items:
            return
        n = len(items)
        bm = [x["row"]["arms"]["bm25_src"] for x in items]
        ast_a = [x["row"]["arms"]["bm25_ast"] for x in items]
        ntg = [x["row"]["arms"]["no_trigram"] for x in items]
        full = [x["row"]["arms"]["full"] for x in items]
        def stat(arr):
            return f"Acc@1={100*sum(a['f1'] for a in arr)/n:5.1f}% Acc@5={100*sum(a['f5'] for a in arr)/n:5.1f}% MRR={sum(a['mrr'] for a in arr)/n:.3f}"
        print(f"  {label:40s} (n={n:3d}):")
        print(f"    BM25 (src-only)        : {stat(bm)}")
        print(f"    tm-flow (+AST BM25F)   : {stat(ast_a)}")
        print(f"    tm-flow (Full\\3-gram)  : {stat(ntg)}")
        print(f"    tm-flow Full           : {stat(full)}")
        if has_dense:
            cr_d = [x["cr"]["dense"] for x in items]
            cr_h = [x["cr"]["bm25_plus_dense"] for x in items]
            qw_d = [x["qw"]["dense"] for x in items]
            jn_d = [x["jn"]["dense"] for x in items]
            print(f"    Dense CodeRankEmbed    : {stat(cr_d)}")
            print(f"    BM25 + CodeRank RRF    : {stat(cr_h)}")
            print(f"    Dense Qwen3-0.6B       : {stat(qw_d)}")
            print(f"    Dense jina-code        : {stat(jn_d)}")

    for split_lbl, filt, hd in [
        ("SWE-bench Lite (n=300, Python)", lambda x: x["split"] == "swe_lite", True),
        ("SWE-bench Verified OOD (n=407, Python)", lambda x: x["split"] == "verified_ood", False),
        ("Multi-SWE-bench (n=150, TS/Rust/Go)", lambda x: x["split"] == "multiswe", True),
        ("ALL Python (n=707, Lite+OOD)", lambda x: x["lang"] == "python", False),
        ("ALL 857 Issues (4 Languages)", lambda x: True, False),
    ]:
        sub = [x for x in all_items if filt(x)]
        print(f"\n[{split_lbl}]")
        for flag, blbl in [(True, "Identifier-Present"), (False, "Identifier-Absent (Prose-Only)")]:
            b = [x for x in sub if x["id_present"] == flag]
            summarize_bucket(b, blbl, hd)

    print("\n[Multi-SWE-bench Breakdown by Language × Bucket]")
    for lang in ("rust", "go", "ts"):
        for flag, blbl in [(True, f"{lang.upper()} Identifier-Present"), (False, f"{lang.upper()} Identifier-Absent")]:
            b = [x for x in all_items if x["split"] == "multiswe" and x["lang"] == lang and x["id_present"] == flag]
            summarize_bucket(b, blbl, True)

    # === TASK 2: Continuous-Metric Significance + Holm-Bonferroni ===
    print("\n" + "="*80)
    print("TASK 2: CONTINUOUS METRIC TESTS (MRR & First-Hit DCG@10) + HOLM-BONFERRONI")
    print("="*80)

    def run_sig_family(items: list[dict], ref_fn, comp_specs: list[tuple[str, callable]], family_name: str):
        print(f"\n[{family_name}, n={len(items)}]")
        ref_objs = [ref_fn(x) for x in items]
        ref_f1 = [o["f1"] for o in ref_objs]
        ref_f5 = [o["f5"] for o in ref_objs]
        ref_mrr = [o["mrr"] for o in ref_objs]
        ref_ndcg = [ndcg_first(o) for o in ref_objs]

        raw_rows = []
        for cname, cfn in comp_specs:
            cobjs = [cfn(x) for x in items]
            cf1 = [o["f1"] for o in cobjs]
            cf5 = [o["f5"] for o in cobjs]
            cmrr = [o["mrr"] for o in cobjs]
            cndcg = [ndcg_first(o) for o in cobjs]
            p_f1, _, _ = mcnemar_exact(ref_f1, cf1)
            p_f5, _, _ = mcnemar_exact(ref_f5, cf5)
            p_mrr_perm = paired_perm_p(ref_mrr, cmrr)
            p_mrr_wil = wilcoxon_p(ref_mrr, cmrr)
            p_ndcg_perm = paired_perm_p(ref_ndcg, cndcg)
            raw_rows.append((
                cname,
                100*sum(cf1)/len(items), 100*sum(cf5)/len(items),
                sum(cmrr)/len(items), sum(cndcg)/len(items),
                p_f1, p_f5, p_mrr_perm, p_mrr_wil, p_ndcg_perm,
            ))

        h_f1 = holm_bonferroni([r[5] for r in raw_rows])
        h_f5 = holm_bonferroni([r[6] for r in raw_rows])
        h_mrr = holm_bonferroni([r[7] for r in raw_rows])
        h_ndcg = holm_bonferroni([r[9] for r in raw_rows])

        print(f"  Ref mean MRR={sum(ref_mrr)/len(items):.4f}, DCG@10_first={sum(ref_ndcg)/len(items):.4f}, Acc@1={100*sum(ref_f1)/len(items):.1f}%, Acc@5={100*sum(ref_f5)/len(items):.1f}%")
        for i, r in enumerate(raw_rows):
            cname, a1, a5, mrr, ndcg, pf1, pf5, pm_p, pm_w, pn_p = r
            print(
                f"  {cname:24s} | Acc@1={a1:5.1f}%(p={pf1:.4f},H={h_f1[i]:.4f}) "
                f"| Acc@5={a5:5.1f}%(p={pf5:.4f},H={h_f5[i]:.4f}) "
                f"| MRR={mrr:.4f}(perm={pm_p:.4f},H={h_mrr[i]:.4f},wil={pm_w:.4f}) "
                f"| DCG@10_first={ndcg:.4f}(perm={pn_p:.4f},H={h_ndcg[i]:.4f})"
            )

    sw_items = [x for x in all_items if x["split"] == "swe_lite"]
    vo_items = [x for x in all_items if x["split"] == "verified_ood"]
    ms_items = [x for x in all_items if x["split"] == "multiswe"]

    ab_specs = [
        ("bm25_internal", lambda x: x["row"]["arms"]["bm25_internal"]),
        ("bm25_ast", lambda x: x["row"]["arms"]["bm25_ast"]),
        ("bm25_ast_anchors", lambda x: x["row"]["arms"]["bm25_ast_anchors"]),
        ("no_anchors", lambda x: x["row"]["arms"]["no_anchors"]),
        ("no_trigram", lambda x: x["row"]["arms"]["no_trigram"]),
        ("no_graph", lambda x: x["row"]["arms"]["no_graph"]),
        ("full", lambda x: x["row"]["arms"]["full"]),
    ]
    run_sig_family(sw_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "SWE-L Ablations vs BM25(src)")
    run_sig_family(vo_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "Verified OOD Ablations vs BM25(src)")
    run_sig_family(ms_items, lambda x: x["row"]["arms"]["bm25_src"], ab_specs, "Multi-SWE Ablations vs BM25(src)")

    dense_specs_sw = [
        ("Dense CodeRankEmbed", lambda x: x["cr"]["dense"]),
        ("BM25 + CodeRank RRF", lambda x: x["cr"]["bm25_plus_dense"]),
        ("Dense Qwen3-0.6B", lambda x: x["qw"]["dense"]),
        ("BM25 + Qwen3 RRF", lambda x: x["qw"]["bm25_plus_dense"]),
        ("BM25 + jina-code RRF", lambda x: x["jn"]["bm25_plus_dense"]),
    ]
    run_sig_family(sw_items, lambda x: x["row"]["arms"]["full"], dense_specs_sw, "SWE-L: tm-flow Full vs Neural Baselines")
    run_sig_family(ms_items, lambda x: x["row"]["arms"]["bm25_ast"], dense_specs_sw, "Multi-SWE: tm-flow (+AST BM25F) vs Neural Baselines")

    # === TASK 4: Mine exact qualitative case studies ===
    print("\n" + "="*80)
    print("TASK 4: SURGICAL QUALITATIVE CASE STUDY CANDIDATES")
    print("="*80)

    print("\n[Case 1: SymPy AST-BM25F Ranking Wins]")
    sym_wins = [
        x for x in sw_items
        if x["repo"] == "sympy/sympy"
        and x["row"]["arms"]["bm25_src"]["f5"] == 0
        and x["row"]["arms"]["bm25_internal"]["rank"] is None
        and x["row"]["arms"]["bm25_ast"]["rank"] == 1
    ]
    print(f"  Exact SymPy BM25(src)->out-of-top5 & bm25_only->None -> bm25_ast@1 count: {len(sym_wins)}")
    for x in sym_wins[:4]:
        print(f"  - {x['iid']} | gt={x['gt_files']} | bm25_src={x['row']['arms']['bm25_src']['rank']} | ast={x['row']['arms']['bm25_ast']['rank']} | full={x['row']['arms']['full']['rank']}")
        print(f"    issue[:220]={x['text'][:220].replace(chr(10),' ')}")

    print("\n[Case 2: Django 1-Hop smart_context Graph Rescues]")
    dj_rescues = [
        x for x in sw_items
        if x["repo"] == "django/django"
        and not x["row"].get("focus_file_hit")
        and x["row"].get("slice_file_hit")
        and x["row"]["arms"]["full"]["rank"] is not None
    ]
    print(f"  Django focus=False -> 1-hop slice=True count: {len(dj_rescues)}")
    for x in dj_rescues[:4]:
        r = x["row"]
        print(f"  - {x['iid']} | gt={x['gt_files']} | locate_rank={r['arms']['full']['rank']} | deliv_tok={r['delivered_tok']} vs naive={r['naive_tok']}")
        print(f"    issue[:220]={x['text'][:220].replace(chr(10),' ')}")

    print("\n[Case 4: vuejs/core Identifier-Absent Prose-Only Failures where Dense Wins]")
    vue_cases = [
        x for x in ms_items
        if x["repo"] == "vuejs/core"
        and not x["id_present"]
        and x["row"]["arms"]["bm25_ast"]["rank"] is None
        and (x["cr"]["dense"]["f1"] == 1 or x["jn"]["dense"]["f1"] == 1)
    ]
    print(f"  vuejs/core ID-absent + tm-flow None + dense@1 count: {len(vue_cases)}")
    for x in vue_cases[:4]:
        print(f"  - {x['iid']} | gt={x['gt_files']} | cr_dense={x['cr']['dense']['rank']} | jina={x['jn']['dense']['rank']} | ast={x['row']['arms']['bm25_ast']['rank']}")
        print(f"    issue[:220]={x['text'][:220].replace(chr(10),' ')}")


if __name__ == "__main__":
    main()
