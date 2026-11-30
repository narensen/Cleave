#!/usr/bin/env python3
"""Evaluate tm-flow localization (File@1, File@5, MRR, token savings, latency) on real SWE-bench Lite issues."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

TM_FLOW = "/home/naren/.t3/projects/taskmaster/target/release/tm-flow"
DATA_PATH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch/swebench_lite.json")
REPOS_DIR = Path.home() / ".cache/swebench_repos"
TARGET_REPOS = {"pallets/flask", "psf/requests", "pytest-dev/pytest", "pylint-dev/pylint"}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}

def extract_gt_files(patch: str) -> list[str]:
    files = []
    for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M):
        p = m.group(1).strip()
        if p != "/dev/null" and p not in files:
            files.append(p)
    return files

def build_query(problem_statement: str) -> str:
    # Prioritize code identifiers (snake_case, CamelCase, file stems) across the whole issue
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", problem_statement)
    code_like = []
    other = []
    seen = set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:18]
    return " ".join(kept) if kept else problem_statement[:160]

def main():
    rows = json.loads(DATA_PATH.read_text())
    subset = [r for r in rows if r["repo"] in TARGET_REPOS]
    print(f"Evaluating {len(subset)} real SWE-bench Lite issues across {sorted(TARGET_REPOS)}")

    results = []
    # Group by repo so we reuse the same clone cleanly
    by_repo = {}
    for r in subset:
        by_repo.setdefault(r["repo"], []).append(r)

    for repo, issues in sorted(by_repo.items()):
        repo_dir = REPOS_DIR / repo.replace("/", "__")
        if not repo_dir.exists():
            repo_dir = REPOS_DIR / repo.replace("/", "_")
        if not repo_dir.exists():
            print(f"SKIP missing {repo_dir}")
            continue

        for r in issues:
            iid = r["instance_id"]
            base = r["base_commit"]
            gt_files = extract_gt_files(r["patch"])
            if not gt_files:
                continue

            subprocess.run(["git", "-C", str(repo_dir), "checkout", "-f", "--quiet", base], check=True)
            flow_dir = repo_dir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)

            t0 = time.perf_counter()
            b = subprocess.run([TM_FLOW, "build", str(repo_dir)], capture_output=True, text=True)
            index_ms = (time.perf_counter() - t0) * 1000.0
            if b.returncode != 0:
                print(f"BUILD ERR {iid}: {b.stderr}")
                continue

            q = build_query(r["problem_statement"])
            t1 = time.perf_counter()
            sr = subprocess.run(
                [TM_FLOW, "locate", str(repo_dir), q, "--limit", "10", "--json"],
                capture_output=True, text=True
            )
            query_ms = (time.perf_counter() - t1) * 1000.0
            if sr.returncode != 0 or not sr.stdout.strip():
                print(f"LOCATE ERR {iid}: {sr.stderr}")
                continue
            data = json.loads(sr.stdout)
            ranked_files = [item["path"] for item in data if item.get("path")]

            sc = subprocess.run(
                [TM_FLOW, "smart", str(repo_dir), q, "--budget", "4800", "--json"],
                capture_output=True, text=True
            )
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            stats = sc_data.get("stats", {})

            rank = None
            for idx, p in enumerate(ranked_files, 1):
                if p in gt_files:
                    rank = idx
                    break

            f1 = 1.0 if rank == 1 else 0.0
            f5 = 1.0 if (rank is not None and rank <= 5) else 0.0
            f10 = 1.0 if (rank is not None and rank <= 10) else 0.0
            mrr = (1.0 / rank) if rank is not None else 0.0

            rec = {
                "instance_id": iid,
                "repo": repo,
                "gt_files": gt_files,
                "top5_files": ranked_files[:5],
                "rank": rank,
                "file_at_1": f1,
                "file_at_5": f5,
                "file_at_10": f10,
                "mrr": mrr,
                "index_ms": round(index_ms, 1),
                "query_ms": round(query_ms, 1),
                "delivered_tok": stats.get("delivered_tokens_est", 0),
                "naive_tok": stats.get("naive_tokens_est", 0),
                "saved_pct": round(stats.get("saved_pct", 0.0), 1),
            }
            results.append(rec)
            print(f"{iid:32s} | rank={str(rank):4s} | idx={index_ms:6.0f}ms q={query_ms:4.0f}ms | tok={rec['delivered_tok']:4d}/{rec['naive_tok']:6d} ({rec['saved_pct']:5.1f}%)")

        # Clean .flow
        if (repo_dir / ".flow").exists():
            subprocess.run(["rm", "-rf", str(repo_dir / ".flow")], check=True)

    n = len(results)
    if n:
        print("\n=== SWE-bench Lite Retrieval Summary (tm-flow) ===")
        print(f"Instances:   {n}")
        print(f"File@1:      {100*sum(r['file_at_1'] for r in results)/n:.1f}%")
        print(f"File@5:      {100*sum(r['file_at_5'] for r in results)/n:.1f}%")
        print(f"File@10:     {100*sum(r['file_at_10'] for r in results)/n:.1f}%")
        print(f"MRR:         {sum(r['mrr'] for r in results)/n:.3f}")
        print(f"Avg Index:   {sum(r['index_ms'] for r in results)/n:.1f} ms")
        print(f"Avg Query:   {sum(r['query_ms'] for r in results)/n:.1f} ms")
        print(f"Avg Tokens:  {sum(r['delivered_tok'] for r in results)/n:.0f} (vs {sum(r['naive_tok'] for r in results)/n:.0f} naive, {sum(r['saved_pct'] for r in results)/n:.1f}% saved)")

    out = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch/swebench_loc_results.json")
    out.write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
