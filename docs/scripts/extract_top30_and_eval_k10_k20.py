#!/usr/bin/env python3
"""
CPU-only extraction of ordered Top-30 +AST BM25F files + per-file chunk counts,
followed by instant evaluation of Lazy-K10, Lazy-K20, Lazy-K30, and Matched-Chunk Random
using saved raw scores in lazy_top30_coderank.jsonl and lazy_top30_swerank.jsonl!
"""
import json, random, re, shutil, subprocess
from pathlib import Path
import numpy as np

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_BIN = "/home/naren/projects/cleave/target/release/cleave"
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"
TOP30_CACHE = SCRATCH / "top30_ordered_chunks_857.jsonl"

LANG_EXTS = {
    "python": (".py",),
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}
IGNORE_DIRS = {
    ".git", ".cleave", ".flow", "node_modules", "target", "dist", "build",
    "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", "vendor",
}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}

def build_query(ps: str) -> str:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", ps)
    code_like, other, seen = [], [], set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen: continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else ps[:180]

def extract_gt_files(patch: str, exts: tuple[str, ...]) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(exts)]

def resolve_repo(base: Path, repo: str) -> Path:
    for sep in ("__", "_"):
        c = base / repo.replace("/", sep)
        if c.exists(): return c
    raise FileNotFoundError(repo)

def is_test_rel(rel: str) -> bool:
    low = rel.lower()
    parts = low.split("/")
    return any(p in ("test", "tests", "__tests__", "spec", "specs") for p in parts) or Path(low).name.startswith("test_") or low.endswith("_test.go") or ".test." in low or ".spec." in low

def main():
    tasks = []
    for sp, fname in [("swe_lite", "swebench_lite.json"), ("verified_ood", "swebench_verified_ood.json")]:
        for r in json.loads((SCRATCH / fname).read_text()):
            gt = extract_gt_files(r["patch"], LANG_EXTS["python"])
            if gt:
                tasks.append({
                    "instance_id": r["instance_id"], "split": sp, "lang": "python",
                    "repo": r["repo"], "repo_dir": resolve_repo(SW_REPOS, r["repo"]),
                    "commit": r["base_commit"], "gt_files": gt,
                    "query": build_query(r["problem_statement"]),
                })
    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name: continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        for line in ds_path.read_text().splitlines():
            if not line.strip(): continue
            item = json.loads(line)
            gt = extract_gt_files(item.get("fix_patch") or "", exts)
            if not gt: continue
            issues = item.get("resolved_issues") or []
            txt = "\n\n".join(f"{it.get('title','')}\n{it.get('body','')}".strip() for it in issues if (it.get("title") or it.get("body"))).strip()
            sha = (item.get("base") or {}).get("sha")
            if not txt or not sha: continue
            repo = f"{item['org']}/{item['repo']}"
            tasks.append({
                "instance_id": f"{item['org']}__{item['repo']}-{item['number']}",
                "split": "multiswe", "lang": lang, "repo": repo,
                "repo_dir": resolve_repo(MS_REPOS, repo), "commit": sha,
                "gt_files": gt, "query": build_query(txt),
            })

    done = set()
    if TOP30_CACHE.exists():
        for l in TOP30_CACHE.read_text().splitlines():
            if l.strip(): done.add(json.loads(l)["instance_id"])

    by_repo = {}
    for t in tasks: by_repo.setdefault(str(t["repo_dir"]), []).append(t)

    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        todo = [t for t in rtasks if t["instance_id"] not in done]
        if not todo: continue
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)
        print(f"=== {rdir.name}: {len(todo)}/{len(rtasks)} ===", flush=True)
        chunk_cache = {}
        for t in todo:
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", t["commit"]], check=True)
            subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            loc = subprocess.run(
                [CLEAVE_BIN, "locate", str(rdir), t["query"], "--limit", "30", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True,
            )
            loc_data = json.loads(loc.stdout) if loc.returncode == 0 and loc.stdout.strip() else []
            exts = LANG_EXTS[t["lang"]]
            ls_out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", t["commit"]], capture_output=True, text=True).stdout
            sha_map = {}
            for ent in ls_out.split("\0"):
                if not ent or "\t" not in ent: continue
                meta, rel = ent.split("\t", 1)
                if not rel.endswith(exts) or is_test_rel(rel): continue
                if any(part in IGNORE_DIRS for part in rel.split("/")): continue
                sha_map[rel] = meta.split()[2]

            top30 = []
            for x in loc_data:
                rel = x.get("path")
                if rel and rel in sha_map:
                    key = (rel, sha_map[rel])
                    if key not in chunk_cache:
                        try:
                            txt = (rdir / rel).read_text(errors="replace")
                            chunk_cache[key] = sum(1 for i in range(0, len(txt), 1600) if txt[i:i+1600].strip()) or 1
                        except OSError:
                            chunk_cache[key] = 1
                    top30.append([rel, chunk_cache[key]])
            rec = {"instance_id": t["instance_id"], "split": t["split"], "gt_files": t["gt_files"], "top30": top30}
            with TOP30_CACHE.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)

    # Evaluate Lazy-K10, Lazy-K20, Lazy-K30
    ord_map = {r["instance_id"]: r for r in [json.loads(l) for l in TOP30_CACHE.read_text().splitlines() if l.strip()]}
    for mname, lpath in [("SweRankEmbed-Small", SCRATCH / "lazy_top30_swerank.jsonl"), ("CodeRankEmbed", SCRATCH / "lazy_top30_coderank.jsonl")]:
        lmap = {r["instance_id"]: r for r in [json.loads(l) for l in lpath.read_text().splitlines() if l.strip()]}
        print(f"\n=== LAZY K-SWEEP: {mname} (N={len(lmap)}) ===")
        for K in (10, 20, 30):
            a1s, a5s, mrrs, ch_iw = [], [], [], []
            for iid, lr in lmap.items():
                gt = set(ord_map[iid]["gt_files"])
                cands = ord_map[iid]["top30"][:K]
                scores = lr["top30_scores"]
                ranked = sorted([r for r, _ in cands if r in scores], key=lambda r: (-scores[r], r))
                rk = next((idx for idx, r in enumerate(ranked[:10], 1) if r in gt), None)
                a1s.append(1 if rk == 1 else 0)
                a5s.append(1 if (rk is not None and rk <= 5) else 0)
                mrrs.append((1.0 / rk) if rk is not None else 0.0)
                ch_iw.append(sum(c for _, c in cands) / lr["total_chunks"])
            n = len(lmap)
            print(f"  Lazy-K{K:2d} ({100*sum(ch_iw)/n:4.1f}% ch): A@1={100*sum(a1s)/n:5.1f}% | A@5={100*sum(a5s)/n:5.1f}% | MRR={sum(mrrs)/n:.4f}")

if __name__ == "__main__":
    main()
