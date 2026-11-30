#!/usr/bin/env python3
"""Full 300/300 SWE-bench Lite localization + leave-one-out ablation + smart_context gold recall + McNemar tests."""
import ast
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

TM_FLOW = "/home/naren/.t3/projects/taskmaster/target/release/tm-flow"
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA_PATH = SCRATCH / "swebench_lite.json"
REPOS_DIR = Path.home() / ".cache/swebench_repos"
OUT_JSONL = SCRATCH / "swebench_300_results.jsonl"

ABLATIONS = [
    ("bm25_internal", "bm25_only"),
    ("bm25_ast", "bm25_ast"),
    ("bm25_ast_anchors", "bm25_ast_anchors"),
    ("no_anchors", "no_anchors"),
    ("no_trigram", "no_trigram"),
    ("no_graph", "no_graph"),
    ("full", "all"),
]

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}


def extract_gt_hunks(patch: str) -> dict[str, list[tuple[int, int]]]:
    """Return {gold_file: [(start_line_1idx, end_line_1idx), ...]} in pre-patch file."""
    out: dict[str, list[tuple[int, int]]] = {}
    cur_file = None
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            cur_file = None
        elif line.startswith("--- a/"):
            p = line[6:].strip()
            cur_file = None if p == "/dev/null" else p
        elif line.startswith("+++ b/") and cur_file is None:
            p = line[6:].strip()
            if p != "/dev/null":
                cur_file = p
        elif line.startswith("@@ ") and cur_file:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+", line)
            if m:
                start = int(m.group(1))
                cnt = int(m.group(2)) if m.group(2) is not None else 1
                end = start + max(cnt - 1, 0)
                out.setdefault(cur_file, []).append((start, end))
    return out


def extract_gt_files(patch: str) -> list[str]:
    return list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)
        if m.group(1).strip() != "/dev/null"
    ))


def extract_gt_symbols(repo_dir: Path, hunks: dict[str, list[tuple[int, int]]]) -> list[tuple[str, str]]:
    """Find (file_path, symbol_name) overlapping modified pre-patch line ranges."""
    syms: list[tuple[str, str]] = []
    seen = set()
    for rel, ranges in hunks.items():
        p = repo_dir / rel
        if not p.exists() or not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s = getattr(node, "lineno", 0)
                e = getattr(node, "end_lineno", s)
                for hs, he in ranges:
                    if not (e < hs or s > he):
                        key = (rel, node.name)
                        if key not in seen:
                            seen.add(key)
                            syms.append(key)
                        break
    return syms


def build_query(problem_statement: str) -> str:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", problem_statement)
    code_like, other, seen = [], [], set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else problem_statement[:180]


def is_non_prod_rel(low_rel: str) -> bool:
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/"))
        or low_rel.rsplit("/", 1)[-1].startswith("test_")
    )


def bm25_locate(repo_dir: Path, query: str, limit: int = 10) -> tuple[list[str], list[str], int]:
    """Run exact whole-token BM25 over all .py files; also return total src token estimate."""
    q_terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    if not q_terms:
        return [], [], 0
    docs = []
    df = Counter()
    total_src_chars = 0
    for p in repo_dir.rglob("*.py"):
        rel = p.relative_to(repo_dir).as_posix()
        low_rel = rel.lower()
        if ".flow/" in low_rel or ".git/" in low_rel:
            continue
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if not is_non_prod_rel(low_rel):
            total_src_chars += len(txt)
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", rel + " " + txt)]
        if not toks:
            continue
        tf = Counter(toks)
        docs.append((rel, low_rel, tf, len(toks)))
        for qt in q_terms:
            if qt in tf:
                df[qt] += 1
    if not docs:
        return [], [], total_src_chars // 4
    n_docs = len(docs)
    avgdl = sum(d[3] for d in docs) / n_docs
    k1, b = 1.2, 0.75
    scored_all, scored_src = [], []
    for rel, low_rel, tf, dl in docs:
        s = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f:
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        if s > 0:
            scored_all.append((s, rel))
            if not is_non_prod_rel(low_rel):
                scored_src.append((s, rel))
    scored_all.sort(key=lambda x: (-x[0], x[1]))
    scored_src.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, r in scored_all[:limit]], [r for _, r in scored_src[:limit]], total_src_chars // 4


def eval_ranks(ranked: list[str], gt_files: list[str]) -> dict:
    rank = next((i for i, p in enumerate(ranked, 1) if p in gt_files), None)
    return {
        "rank": rank,
        "f1": 1 if rank == 1 else 0,
        "f3": 1 if (rank is not None and rank <= 3) else 0,
        "f5": 1 if (rank is not None and rank <= 5) else 0,
        "f10": 1 if (rank is not None and rank <= 10) else 0,
        "mrr": (1.0 / rank) if rank is not None else 0.0,
    }


def mcnemar_exact_p(a_hits: list[int], b_hits: list[int]) -> float:
    """Two-sided exact binomial McNemar p-value comparing binary outcomes a vs b."""
    b = sum(1 for x, y in zip(a_hits, b_hits) if x == 1 and y == 0)  # a wins
    c = sum(1 for x, y in zip(a_hits, b_hits) if x == 0 and y == 1)  # b wins
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p with p=0.5
    p_tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def find_repo_dir(repo: str) -> Path | None:
    for sep in ("__", "_"):
        cand = REPOS_DIR / repo.replace("/", sep)
        if cand.exists():
            return cand
    return None


def main():
    rows = json.loads(DATA_PATH.read_text())
    done_ids = set()
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["instance_id"])

    by_repo: dict[str, list[dict]] = {}
    for r in rows:
        by_repo.setdefault(r["repo"], []).append(r)

    for repo, issues in by_repo.items():
        repo_dir = find_repo_dir(repo)
        if not repo_dir:
            print(f"SKIP missing repo: {repo}")
            continue

        todo = [r for r in issues if r["instance_id"] not in done_ids]
        if not todo:
            continue
        print(f"\n=== {repo} ({len(todo)}/{len(issues)} remaining) ===")

        for r in todo:
            iid = r["instance_id"]
            gt_files = extract_gt_files(r["patch"])
            if not gt_files:
                continue

            subprocess.run(["git", "-C", str(repo_dir), "checkout", "-f", "--quiet", r["base_commit"]], check=True)
            flow_dir = repo_dir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)

            hunks = extract_gt_hunks(r["patch"])
            gt_syms = extract_gt_symbols(repo_dir, hunks)
            q = build_query(r["problem_statement"])

            t_b = time.perf_counter()
            bm25_all, bm25_src, repo_src_tok = bm25_locate(repo_dir, q, 10)
            bm25_ms = (time.perf_counter() - t_b) * 1000.0

            t0 = time.perf_counter()
            bld = subprocess.run([TM_FLOW, "build", str(repo_dir)], capture_output=True, text=True)
            idx_ms = (time.perf_counter() - t0) * 1000.0
            if bld.returncode != 0:
                print(f"BUILD ERR {iid}: {bld.stderr[:120]}")
                continue

            arms = {
                "bm25_all": eval_ranks(bm25_all, gt_files),
                "bm25_src": eval_ranks(bm25_src, gt_files),
            }
            full_q_ms = 0.0
            for arm_key, ablation_flag in ABLATIONS:
                t1 = time.perf_counter()
                sr = subprocess.run(
                    [TM_FLOW, "locate", str(repo_dir), q, "--limit", "10", "--ablation", ablation_flag, "--json"],
                    capture_output=True,
                    text=True,
                )
                elapsed_ms = (time.perf_counter() - t1) * 1000.0
                if arm_key == "full":
                    full_q_ms = elapsed_ms
                data = json.loads(sr.stdout) if sr.returncode == 0 and sr.stdout.strip() else []
                paths = [item["path"] for item in data if item.get("path")]
                arms[arm_key] = eval_ranks(paths, gt_files)

            sc = subprocess.run([TM_FLOW, "smart", str(repo_dir), q, "--budget", "4800", "--json"], capture_output=True, text=True)
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            stats = sc_data.get("stats", {})

            # Compute in-slice gold file recall & gold symbol/hunk recall inside smart_context output
            focus_items = sc_data.get("focus", [])
            rel_items = sc_data.get("relations", [])
            slice_files = {item["node"]["path"] for item in focus_items if item.get("node", {}).get("path")}
            slice_files.update(item.get("node", {}).get("path", "") for item in rel_items if item.get("node", {}).get("path"))
            slice_file_hit = 1 if any(gf in slice_files for gf in gt_files) else 0

            focus_file_hit = 1 if any(item.get("node", {}).get("path") in gt_files for item in focus_items) else 0
            focus_hunk_hit = 0
            for item in focus_items:
                npath = item.get("node", {}).get("path")
                span = item.get("span") or item.get("node", {}).get("span")
                if npath in hunks and span and len(span) == 2:
                    s_line, e_line = span[0], span[1]
                    if any(not (e_line < hs or s_line > he) for hs, he in hunks[npath]):
                        focus_hunk_hit = 1
                        break
            slice_sym_names = {
                (item["node"]["path"], item["node"]["name"])
                for item in focus_items
                if item.get("node", {}).get("path") and item.get("node", {}).get("name")
            }
            slice_sym_hit = 1 if any(gs in slice_sym_names for gs in gt_syms) else 0

            rec = {
                "instance_id": iid,
                "repo": repo,
                "has_existing_py_sym": len(gt_syms) > 0,
                "gt_file_count": len(gt_files),
                "gt_sym_count": len(gt_syms),
                "bm25_ms": round(bm25_ms, 1),
                "index_ms": round(idx_ms, 1),
                "query_ms": round(full_q_ms, 1),
                "delivered_tok": stats.get("delivered_tokens_est", 0),
                "naive_tok": stats.get("naive_tokens_est", 0),
                "repo_src_tok": repo_src_tok,
                "saved_pct": round(stats.get("saved_pct", 0.0), 1),
                "focus_file_hit": focus_file_hit,
                "slice_file_hit": slice_file_hit,
                "focus_hunk_hit": focus_hunk_hit,
                "slice_sym_hit": slice_sym_hit,
                "arms": arms,
            }
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"{iid:32s} | bm25src={str(arms['bm25_src']['rank']):4s} | full={str(arms['full']['rank']):4s} | "
                f"in_slice(f={focus_file_hit}/{slice_file_hit},s={slice_sym_hit}) | q={full_q_ms:4.0f}ms"
            )

        if (repo_dir / ".flow").exists():
            subprocess.run(["rm", "-rf", str(repo_dir / ".flow")], check=True)

    summarize()


def summarize():
    if not OUT_JSONL.exists():
        return
    recs = [json.loads(l) for l in OUT_JSONL.read_text().splitlines() if l.strip()]
    n = len(recs)
    if not n:
        return
    print(f"\n================ SWE-BENCH LITE SUMMARY (n={n}) ================")
    arm_order = [
        ("BM25 (all-files)", "bm25_all"),
        ("BM25 (src-only)", "bm25_src"),
        ("tm-flow BM25-only", "bm25_internal"),
        ("+ AST BM25F", "bm25_ast"),
        ("+ High-signal Anchors", "bm25_ast_anchors"),
        ("Full \\ Anchors", "no_anchors"),
        ("Full \\ 3-gram", "no_trigram"),
        ("Full \\ Graph", "no_graph"),
        ("tm-flow Full", "full"),
    ]
    base_f1 = [r["arms"]["bm25_src"]["f1"] for r in recs]
    base_f5 = [r["arms"]["bm25_src"]["f5"] for r in recs]
    base_f10 = [r["arms"]["bm25_src"]["f10"] for r in recs]

    for label, key in arm_order:
        a1 = 100.0 * sum(r["arms"][key]["f1"] for r in recs) / n
        a3 = 100.0 * sum(r["arms"][key]["f3"] for r in recs) / n
        a5 = 100.0 * sum(r["arms"][key]["f5"] for r in recs) / n
        a10 = 100.0 * sum(r["arms"][key]["f10"] for r in recs) / n
        mrr = sum(r["arms"][key]["mrr"] for r in recs) / n
        p1 = mcnemar_exact_p([r["arms"][key]["f1"] for r in recs], base_f1)
        p5 = mcnemar_exact_p([r["arms"][key]["f5"] for r in recs], base_f5)
        p10 = mcnemar_exact_p([r["arms"][key]["f10"] for r in recs], base_f10)
        print(
            f"{label:22s}: Acc@1={a1:5.1f}% (p={p1:.4f}) | Acc@3={a3:5.1f}% | "
            f"Acc@5={a5:5.1f}% (p={p5:.4f}) | Acc@10={a10:5.1f}% (p={p10:.4f}) | MRR={mrr:.3f}"
        )

    existing = [r for r in recs if r["has_existing_py_sym"]]
    if existing:
        m = len(existing)
        print(f"\n--- Modified Existing Python Symbol Subset (n={m}) ---")
        for label, key in [("BM25 (src-only)", "bm25_src"), ("tm-flow Full", "full")]:
            a1 = 100.0 * sum(r["arms"][key]["f1"] for r in existing) / m
            a3 = 100.0 * sum(r["arms"][key]["f3"] for r in existing) / m
            a5 = 100.0 * sum(r["arms"][key]["f5"] for r in existing) / m
            a10 = 100.0 * sum(r["arms"][key]["f10"] for r in existing) / m
            mrr = sum(r["arms"][key]["mrr"] for r in existing) / m
            print(f"{label:22s}: Acc@1={a1:5.1f}% | Acc@3={a3:5.1f}% | Acc@5={a5:5.1f}% | Acc@10={a10:5.1f}% | MRR={mrr:.3f}")

    tot_deliv = sum(r["delivered_tok"] for r in recs)
    tot_naive = sum(r["naive_tok"] for r in recs)
    tot_repo = sum(r["repo_src_tok"] for r in recs)
    macro_saved = sum(r["saved_pct"] for r in recs) / n
    micro_naive_saved = 100.0 * (1.0 - tot_deliv / max(tot_naive, 1))
    micro_repo_saved = 100.0 * (1.0 - tot_deliv / max(tot_repo, 1))
    print(
        f"\n--- smart_context Recall & Token Savings (n={n}) ---\n"
        f"Avg delivered tokens : {tot_deliv/n:.1f} | Avg referenced naive tokens: {tot_naive/n:.1f} | Avg repo src tokens: {tot_repo/n:.1f}\n"
        f"Savings              : Macro(vs ref)={macro_saved:.2f}% | Micro(vs ref)={micro_naive_saved:.2f}% | Micro(vs full repo src)={micro_repo_saved:.2f}%\n"
        f"Gold Recall in-slice : Focus file={100*sum(r['focus_file_hit'] for r in recs)/n:.1f}% | Focus+1hop file={100*sum(r['slice_file_hit'] for r in recs)/n:.1f}% | Focus hunk={100*sum(r['focus_hunk_hit'] for r in recs)/n:.1f}% | Focus sym (existing={len(existing)})={100*sum(r['slice_sym_hit'] for r in existing)/max(len(existing),1):.1f}%"
    )
    print("\nBy Repo:")
    repos = sorted({r["repo"] for r in recs})
    for repo in repos:
        sub = [r for r in recs if r["repo"] == repo]
        k = len(sub)
        print(
            f"  {repo:28s} (n={k:3d}): BM25src A@1={100*sum(r['arms']['bm25_src']['f1'] for r in sub)/k:5.1f}% A@5={100*sum(r['arms']['bm25_src']['f5'] for r in sub)/k:5.1f}% | "
            f"tm-flow A@1={100*sum(r['arms']['full']['f1'] for r in sub)/k:5.1f}% A@5={100*sum(r['arms']['full']['f5'] for r in sub)/k:5.1f}% A@10={100*sum(r['arms']['full']['f10'] for r in sub)/k:5.1f}%"
        )


if __name__ == "__main__":
    main()
