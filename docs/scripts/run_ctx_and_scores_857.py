#!/usr/bin/env python3
"""
Run unified `--ablation bm25_ast` `smart_context` AND extract `+AST BM25F` locate confidence scores
across all 857 issues (300 Lite + 407 Verified OOD + 150 Multi-SWE), without modifying frozen repo.
"""
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_BIN = "/tmp/cleave_ctx_ast_src/target/release/cleave"
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"
OUT_JSONL = SCRATCH / "ctx_bm25ast_and_scores_857.jsonl"

LANG_EXTS = {
    "python": (".py",),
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
        if c.exists():
            return c
    raise FileNotFoundError(repo)


def score_features(locate_json: list[dict]) -> dict:
    scores = [float(x.get("score", 0.0)) for x in locate_json]
    hits = [int(x.get("hit_count", 0)) for x in locate_json]
    s1 = scores[0] if scores else 0.0
    s2 = scores[1] if len(scores) > 1 else 0.0
    s10 = scores[-1] if scores else 0.0
    pos = [max(s, 0.0) for s in scores]
    tot = sum(pos)
    ent = 0.0
    if tot > 0:
        for s in pos:
            p = s / tot
            if p > 0:
                ent -= p * math.log(p)
    return {
        "n_res": len(scores),
        "s1": round(s1, 4),
        "s2": round(s2, 4),
        "margin12": round(s1 - s2, 4),
        "margin110": round(s1 - s10, 4),
        "ratio21": round(s2 / s1, 4) if s1 > 0 else 1.0,
        "s1_hits": hits[0] if hits else 0,
        "sum_hits10": sum(hits),
        "max_hits10": max(hits) if hits else 0,
        "entropy10": round(ent, 4),
    }


def main():
    tasks = []
    for sp, fname in [("swe_lite", "swebench_lite.json"), ("verified_ood", "swebench_verified_ood.json")]:
        for r in json.loads((SCRATCH / fname).read_text()):
            gt = extract_gt_files(r["patch"], LANG_EXTS["python"])
            if gt:
                tasks.append({
                    "instance_id": r["instance_id"],
                    "split": sp,
                    "lang": "python",
                    "repo": r["repo"],
                    "repo_dir": resolve_repo(SW_REPOS, r["repo"]),
                    "commit": r["base_commit"],
                    "gt_files": gt,
                    "query": build_query(r["problem_statement"]),
                })

    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        for line in ds_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            gt = extract_gt_files(item.get("fix_patch") or "", exts)
            if not gt:
                continue
            issues = item.get("resolved_issues") or []
            txt = "\n\n".join(
                f"{it.get('title', '')}\n{it.get('body', '')}".strip()
                for it in issues if (it.get("title") or it.get("body"))
            ).strip()
            sha = (item.get("base") or {}).get("sha")
            if not txt or not sha:
                continue
            repo = f"{item['org']}/{item['repo']}"
            tasks.append({
                "instance_id": f"{item['org']}__{item['repo']}-{item['number']}",
                "split": "multiswe",
                "lang": lang,
                "repo": repo,
                "repo_dir": resolve_repo(MS_REPOS, repo),
                "commit": sha,
                "gt_files": gt,
                "query": build_query(txt),
            })

    done = set()
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text().splitlines():
            if l.strip():
                done.add(json.loads(l)["instance_id"])

    by_repo = {}
    for t in tasks:
        by_repo.setdefault(str(t["repo_dir"]), []).append(t)

    env = dict(os.environ)
    env["CLEAVE_FOCUS_ABLATION"] = "bm25_ast"

    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        todo = [t for t in rtasks if t["instance_id"] not in done]
        if not todo:
            continue
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists():
                shutil.rmtree(c)
        print(f"=== {rdir.name}: {len(todo)}/{len(rtasks)} issues ===", flush=True)
        for t in todo:
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", t["commit"]], check=True)
            subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            loc = subprocess.run(
                [CLEAVE_BIN, "locate", str(rdir), t["query"], "--limit", "10", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True, env=env,
            )
            loc_data = json.loads(loc.stdout) if loc.returncode == 0 and loc.stdout.strip() else []
            sc = subprocess.run(
                [CLEAVE_BIN, "smart", str(rdir), t["query"], "--budget", "4800", "--json"],
                capture_output=True, text=True, env=env,
            )
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            focus_items = sc_data.get("focus", [])
            rel_items = sc_data.get("relations", [])
            slice_files = {it["node"]["path"] for it in focus_items if it.get("node", {}).get("path")}
            slice_files.update(it.get("node", {}).get("path", "") for it in rel_items if it.get("node", {}).get("path"))
            focus_hit = 1 if any(it.get("node", {}).get("path") in t["gt_files"] for it in focus_items) else 0
            slice_hit = 1 if any(gf in slice_files for gf in t["gt_files"]) else 0
            stats = sc_data.get("stats", {})
            rec = {
                "instance_id": t["instance_id"],
                "split": t["split"],
                "lang": t["lang"],
                "repo": t["repo"],
                "focus_hit_bm25ast": focus_hit,
                "slice_hit_bm25ast": slice_hit,
                "delivered_tok": stats.get("delivered_tokens_est", 0),
                "naive_tok": stats.get("naive_tokens_est", 0),
                "saved_pct": round(stats.get("saved_pct", 0.0), 1),
                "loc_feats": score_features(loc_data),
            }
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists():
                shutil.rmtree(c)

    # Print summary
    recs = [json.loads(l) for l in OUT_JSONL.read_text().splitlines() if l.strip()]
    for sp in ("swe_lite", "verified_ood", "multiswe"):
        sub = [r for r in recs if r["split"] == sp]
        n = len(sub)
        fh = sum(r["focus_hit_bm25ast"] for r in sub)
        sh = sum(r["slice_hit_bm25ast"] for r in sub)
        res = sum(1 for r in sub if r["slice_hit_bm25ast"] > r["focus_hit_bm25ast"])
        drp = sum(1 for r in sub if r["slice_hit_bm25ast"] < r["focus_hit_bm25ast"])
        tok = sum(r["delivered_tok"] for r in sub) / n
        sav = sum(r["saved_pct"] for r in sub) / n
        print(f"FINAL {sp:12s} (n={n}): focus={100*fh/n:5.1f}% -> slice={100*sh/n:5.1f}% (+{res}/-{drp}) | avg_tok={tok:6.1f} | saved={sav:5.2f}%")


if __name__ == "__main__":
    main()
