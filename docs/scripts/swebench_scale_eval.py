#!/usr/bin/env python3
"""Scaled SWE-bench Lite localization benchmark (115 issues across 7 repos): tm-flow vs raw BM25 baseline."""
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
OUT_JSONL = SCRATCH / "swebench_115_results.jsonl"

QUOTAS = {
    "pallets/flask": 3,
    "psf/requests": 6,
    "pylint-dev/pylint": 6,
    "pytest-dev/pytest": 17,
    "scikit-learn/scikit-learn": 23,
    "django/django": 35,
    "sympy/sympy": 25,
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}

def extract_gt_files(patch: str) -> list[str]:
    return list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)
        if m.group(1).strip() != "/dev/null"
    ))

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

def bm25_locate(repo_dir: Path, query: str, limit: int = 10) -> tuple[list[str], list[str]]:
    q_terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    if not q_terms:
        return [], []
    docs = []
    df = Counter()
    for p in repo_dir.rglob("*.py"):
        rel = p.relative_to(repo_dir).as_posix()
        low_rel = rel.lower()
        if ".flow/" in low_rel or ".git/" in low_rel:
            continue
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", rel + " " + txt)]
        if not toks:
            continue
        tf = Counter(toks)
        docs.append((rel, low_rel, tf, len(toks)))
        for qt in q_terms:
            if qt in tf:
                df[qt] += 1
    if not docs:
        return [], []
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
    return [r for _, r in scored_all[:limit]], [r for _, r in scored_src[:limit]]

def eval_ranks(ranked: list[str], gt_files: list[str]) -> tuple[int | None, float, float, float, float, float]:
    rank = next((i for i, p in enumerate(ranked, 1) if p in gt_files), None)
    return (
        rank,
        1.0 if rank == 1 else 0.0,
        1.0 if (rank is not None and rank <= 3) else 0.0,
        1.0 if (rank is not None and rank <= 5) else 0.0,
        1.0 if (rank is not None and rank <= 10) else 0.0,
        (1.0 / rank) if rank is not None else 0.0,
    )

def main():
    rows = json.loads(DATA_PATH.read_text())
    by_repo = {}
    for r in rows:
        repo = r["repo"]
        if repo in QUOTAS:
            by_repo.setdefault(repo, []).append(r)

    if OUT_JSONL.exists():
        OUT_JSONL.unlink()

    all_recs = []
    for repo, cap in QUOTAS.items():
        repo_dir = REPOS_DIR / repo.replace("/", "__")
        if not repo_dir.exists():
            repo_dir = REPOS_DIR / repo.replace("/", "_")
        if not repo_dir.exists():
            print(f"SKIP missing {repo_dir}")
            continue

        issues = by_repo.get(repo, [])[:cap]
        print(f"\n--- {repo} ({len(issues)} issues) ---")
        for r in issues:
            iid = r["instance_id"]
            gt_files = extract_gt_files(r["patch"])
            if not gt_files:
                continue

            subprocess.run(["git", "-C", str(repo_dir), "checkout", "-f", "--quiet", r["base_commit"]], check=True)
            flow_dir = repo_dir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)

            q = build_query(r["problem_statement"])

            # 1. BM25 baselines (all-files & src-filtered)
            t_b = time.perf_counter()
            bm25_all, bm25_src = bm25_locate(repo_dir, q, 10)
            bm25_ms = (time.perf_counter() - t_b) * 1000.0
            b_rank, b1, b3, b5, b10, bmrr = eval_ranks(bm25_all, gt_files)
            s_rank, s1, s3, s5, s10, smrr = eval_ranks(bm25_src, gt_files)

            # 2. tm-flow locate + smart_context
            t0 = time.perf_counter()
            bld = subprocess.run([TM_FLOW, "build", str(repo_dir)], capture_output=True, text=True)
            idx_ms = (time.perf_counter() - t0) * 1000.0
            if bld.returncode != 0:
                print(f"BUILD ERR {iid}: {bld.stderr[:120]}")
                continue

            t1 = time.perf_counter()
            sr = subprocess.run([TM_FLOW, "locate", str(repo_dir), q, "--limit", "10", "--json"], capture_output=True, text=True)
            q_ms = (time.perf_counter() - t1) * 1000.0
            data = json.loads(sr.stdout) if sr.returncode == 0 and sr.stdout.strip() else []
            tf_files = [item["path"] for item in data if item.get("path")]
            t_rank, t1_, t3, t5, t10, tmrr = eval_ranks(tf_files, gt_files)

            sc = subprocess.run([TM_FLOW, "smart", str(repo_dir), q, "--budget", "4800", "--json"], capture_output=True, text=True)
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            stats = sc_data.get("stats", {})

            rec = {
                "instance_id": iid,
                "repo": repo,
                "bm25_rank": b_rank, "bm25_f1": b1, "bm25_f3": b3, "bm25_f5": b5, "bm25_f10": b10, "bm25_mrr": bmrr, "bm25_ms": round(bm25_ms, 1),
                "bm25src_rank": s_rank, "bm25src_f1": s1, "bm25src_f3": s3, "bm25src_f5": s5, "bm25src_f10": s10, "bm25src_mrr": smrr,
                "tmflow_rank": t_rank, "tmflow_f1": t1_, "tmflow_f3": t3, "tmflow_f5": t5, "tmflow_f10": t10, "tmflow_mrr": tmrr,
                "index_ms": round(idx_ms, 1), "query_ms": round(q_ms, 1),
                "delivered_tok": stats.get("delivered_tokens_est", 0),
                "naive_tok": stats.get("naive_tokens_est", 0),
                "saved_pct": round(stats.get("saved_pct", 0.0), 1),
            }
            all_recs.append(rec)
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{iid:30s} | bm25_src={str(s_rank):4s} | tmflow={str(t_rank):4s} | idx={idx_ms:5.0f}ms q={q_ms:4.0f}ms | tok={rec['delivered_tok']:4d} ({rec['saved_pct']:5.1f}%)")

        if (repo_dir / ".flow").exists():
            subprocess.run(["rm", "-rf", str(repo_dir / ".flow")], check=True)

    n = len(all_recs)
    if n:
        print(f"\n=== 7-Repo Scaled SWE-bench Lite Summary ({n} issues) ===")
        for label, pfx in [("BM25 (all)", "bm25"), ("BM25 (src-only)", "bm25src"), ("tm-flow locate", "tmflow")]:
            print(
                f"{label:15s}: Acc@1={100*sum(r[pfx+'_f1'] for r in all_recs)/n:5.1f}% | "
                f"Acc@3={100*sum(r[pfx+'_f3'] for r in all_recs)/n:5.1f}% | "
                f"Acc@5={100*sum(r[pfx+'_f5'] for r in all_recs)/n:5.1f}% | "
                f"Acc@10={100*sum(r[pfx+'_f10'] for r in all_recs)/n:5.1f}% | "
                f"MRR={sum(r[pfx+'_mrr'] for r in all_recs)/n:.3f}"
            )
        print(f"tm-flow perf   : Avg Index={sum(r['index_ms'] for r in all_recs)/n:.1f}ms | Avg Query={sum(r['query_ms'] for r in all_recs)/n:.1f}ms (vs BM25 {sum(r['bm25_ms'] for r in all_recs)/n:.1f}ms)")
        print(f"Context saving : Avg Tokens={sum(r['delivered_tok'] for r in all_recs)/n:.0f} (vs {sum(r['naive_tok'] for r in all_recs)/n:.0f} naive, {sum(r['saved_pct'] for r in all_recs)/n:.1f}% saved)")
        print("\nBy Repo:")
        for repo in QUOTAS:
            sub = [r for r in all_recs if r["repo"] == repo]
            if not sub:
                continue
            m = len(sub)
            print(
                f"  {repo:28s} (n={m:2d}): BM25src A@1={100*sum(r['bm25src_f1'] for r in sub)/m:5.1f}% A@5={100*sum(r['bm25src_f5'] for r in sub)/m:5.1f}% | "
                f"tm-flow A@1={100*sum(r['tmflow_f1'] for r in sub)/m:5.1f}% A@5={100*sum(r['tmflow_f5'] for r in sub)/m:5.1f}% A@10={100*sum(r['tmflow_f10'] for r in sub)/m:5.1f}%"
            )

if __name__ == "__main__":
    main()
