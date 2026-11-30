#!/usr/bin/env python3
"""Weight sensitivity check on Multi-SWE-bench (n=150) & SWE-bench sample."""
import json
import re
import subprocess
import sys
from pathlib import Path

TM_FLOW = "/home/naren/.t3/projects/taskmaster/target/release/tm-flow"
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")

WEIGHT_GRID = [
    ("0.58,0.42,3.5,25 (default)", "0.58,0.42,3.5,25"),
    ("0.50,0.50,3.5,25 (equal)", "0.50,0.50,3.5,25"),
    ("0.65,0.35,3.5,25 (bm25+)", "0.65,0.35,3.5,25"),
    ("0.40,0.60,3.5,25 (ast+)", "0.40,0.60,3.5,25"),
    ("0.00,0.00,1.0,60 (pure RRF)", "0.0,0.0,1.0,60"),
]

LANG_EXTS = {
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}


def build_query(text: str) -> str:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)
    code_like, other, seen = [], [], set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else text[:180]


def eval_ranks(ranked: list[str], gt_files: list[str]) -> tuple[int, int, int, float]:
    rank = next((i for i, p in enumerate(ranked, 1) if p in gt_files), None)
    return (
        1 if rank == 1 else 0,
        1 if (rank is not None and rank <= 5) else 0,
        1 if (rank is not None and rank <= 10) else 0,
        (1.0 / rank) if rank is not None else 0.0,
    )


def main():
    ab_mode = sys.argv[1] if len(sys.argv) > 1 else "bm25_ast"
    repos_dir = Path.home() / ".cache/multiswe_repos"
    instances = []
    for ds_path in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        for line in ds_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            gt = list(dict.fromkeys(
                m.group(1).strip()
                for m in re.finditer(r"^\+\+\+ b/(.+)$", item.get("fix_patch") or "", re.M)
                if m.group(1).strip() != "/dev/null" and m.group(1).strip().endswith(exts)
            ))
            issues = item.get("resolved_issues") or []
            issue_text = "\n\n".join(
                f"{it.get('title', '')}\n{it.get('body', '')}".strip()
                for it in issues
                if (it.get("title") or it.get("body"))
            ).strip()
            sha = (item.get("base") or {}).get("sha")
            if gt and issue_text and sha:
                instances.append((f"{item['org']}__{item['repo']}-{item['number']}", repos_dir / f"{item['org']}__{item['repo']}", sha, issue_text, gt))

    stats = {name: [0, 0, 0, 0.0] for name, _ in WEIGHT_GRID}
    n = 0
    by_repo = {}
    for iid, rdir, sha, text, gt in instances:
        by_repo.setdefault(rdir, []).append((iid, sha, text, gt))

    for rdir, items in by_repo.items():
        if not rdir.exists():
            continue
        for iid, sha, text, gt in items:
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", sha], check=True)
            flow_dir = rdir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)
            subprocess.run([TM_FLOW, "build", str(rdir)], check=True, capture_output=True)
            q = build_query(text)
            n += 1
            for name, wspec in WEIGHT_GRID:
                sr = subprocess.run(
                    [TM_FLOW, "locate", str(rdir), q, "--limit", "10", "--ablation", ab_mode, "--weights", wspec, "--json"],
                    check=True, capture_output=True, text=True,
                )
                paths = [x["path"] for x in json.loads(sr.stdout)]
                f1, f5, f10, mrr = eval_ranks(paths, gt)
                stats[name][0] += f1
                stats[name][1] += f5
                stats[name][2] += f10
                stats[name][3] += mrr
        if (rdir / ".flow").exists():
            subprocess.run(["rm", "-rf", str(rdir / ".flow")], check=True)

    print(f"\n=== Weight Sensitivity on Multi-SWE-bench (ablation={ab_mode}, n={n}) ===")
    for name, _ in WEIGHT_GRID:
        s1, s5, s10, smrr = stats[name]
        print(f"  {name:28s}: Acc@1={100*s1/n:5.1f}% | Acc@5={100*s5/n:5.1f}% | Acc@10={100*s10/n:5.1f}% | MRR={smrr/n:.3f}")


if __name__ == "__main__":
    main()
