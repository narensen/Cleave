#!/usr/bin/env python3
"""Backfill the 3 missing leave-one-out ablations (no_anchors, no_trigram, no_graph) on Verified OOD (n=407)."""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

TM_FLOW = "/home/naren/.t3/projects/taskmaster/target/release/tm-flow"
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA_PATH = SCRATCH / "swebench_verified_ood.json"
REPOS_DIR = Path.home() / ".cache/swebench_repos"

LOO_ARMS = [
    ("no_anchors", "no_anchors"),
    ("no_trigram", "no_trigram"),
    ("no_graph", "no_graph"),
]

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


def build_query(ps: str) -> str:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", ps)
    code_like, other, seen = [], [], set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else ps[:180]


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
    b = sum(1 for x, y in zip(a_hits, b_hits) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_hits, b_hits) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n))


def find_repo_dir(repo: str) -> Path | None:
    for sep in ("__", "_"):
        cand = REPOS_DIR / repo.replace("/", sep)
        if cand.exists():
            return cand
    return None


def main():
    shard = sys.argv[1] if len(sys.argv) > 1 else "all"
    if shard == "summarize":
        summarize()
        return

    out_jsonl = SCRATCH / f"swebench_verified_ood_loo_{shard}.jsonl"
    done = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text().splitlines():
            if l.strip():
                done.add(json.loads(l)["instance_id"])

    rows = json.loads(DATA_PATH.read_text())
    by_repo = {}
    for r in rows:
        repo = r["repo"]
        if shard == "django" and repo != "django/django":
            continue
        if shard == "other" and repo == "django/django":
            continue
        by_repo.setdefault(repo, []).append(r)

    for repo, issues in sorted(by_repo.items()):
        rdir = find_repo_dir(repo)
        if not rdir:
            continue
        todo = [r for r in issues if r["instance_id"] not in done]
        if not todo:
            continue
        print(f"=== [LOO {shard}] {repo} ({len(todo)} remaining) ===")
        for r in todo:
            iid = r["instance_id"]
            gt_files = extract_gt_files(r["patch"])
            if not gt_files:
                continue
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", r["base_commit"]], check=True)
            flow_dir = rdir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)
            subprocess.run([TM_FLOW, "build", str(rdir)], check=True, capture_output=True)
            q = build_query(r["problem_statement"])
            arms = {}
            for arm_key, ab_flag in LOO_ARMS:
                sr = subprocess.run(
                    [TM_FLOW, "locate", str(rdir), q, "--limit", "10", "--ablation", ab_flag, "--json"],
                    check=True, capture_output=True, text=True,
                )
                paths = [x["path"] for x in json.loads(sr.stdout)]
                arms[arm_key] = eval_ranks(paths, gt_files)
            with out_jsonl.open("a") as f:
                f.write(json.dumps({"instance_id": iid, "repo": repo, "arms": arms}) + "\n")
        if (rdir / ".flow").exists():
            subprocess.run(["rm", "-rf", str(rdir / ".flow")], check=True)


def summarize():
    base = {}
    for p in sorted(SCRATCH.glob("swebench_verified_ood_django.jsonl")) + sorted(SCRATCH.glob("swebench_verified_ood_other.jsonl")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                base[r["instance_id"]] = r
    loo = {}
    for p in sorted(SCRATCH.glob("swebench_verified_ood_loo_*.jsonl")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                loo[r["instance_id"]] = r["arms"]
    ids = sorted(set(base) & set(loo))
    n = len(ids)
    print(f"=== SYMMETRIC VERIFIED OOD LOO SUMMARY (n={n}) ===")
    b1 = [base[i]["arms"]["bm25_src"]["f1"] for i in ids]
    b5 = [base[i]["arms"]["bm25_src"]["f5"] for i in ids]
    b10 = [base[i]["arms"]["bm25_src"]["f10"] for i in ids]
    rows = [
        ("BM25 (src-only)", lambda i: base[i]["arms"]["bm25_src"]),
        ("tm-flow BM25-only", lambda i: base[i]["arms"]["bm25_internal"]),
        ("+ AST BM25F", lambda i: base[i]["arms"]["bm25_ast"]),
        ("+ High-signal Anchors", lambda i: base[i]["arms"]["bm25_ast_anchors"]),
        ("Full \\ Anchors", lambda i: loo[i]["no_anchors"]),
        ("Full \\ 3-gram", lambda i: loo[i]["no_trigram"]),
        ("Full \\ Graph", lambda i: loo[i]["no_graph"]),
        ("tm-flow Full", lambda i: base[i]["arms"]["full"]),
    ]
    for label, fn in rows:
        a1 = 100 * sum(fn(i)["f1"] for i in ids) / n
        a3 = 100 * sum(fn(i)["f3"] for i in ids) / n
        a5 = 100 * sum(fn(i)["f5"] for i in ids) / n
        a10 = 100 * sum(fn(i)["f10"] for i in ids) / n
        mrr = sum(fn(i)["mrr"] for i in ids) / n
        p1 = mcnemar_exact_p([fn(i)["f1"] for i in ids], b1)
        p5 = mcnemar_exact_p([fn(i)["f5"] for i in ids], b5)
        p10 = mcnemar_exact_p([fn(i)["f10"] for i in ids], b10)
        print(f"{label:22s}: Acc@1={a1:5.1f}% (p={p1:.4f}) | Acc@3={a3:5.1f}% | Acc@5={a5:5.1f}% (p={p5:.4f}) | Acc@10={a10:5.1f}% (p={p10:.4f}) | MRR={mrr:.3f}")


if __name__ == "__main__":
    main()
