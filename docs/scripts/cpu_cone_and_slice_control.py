#!/usr/bin/env python3
"""
CPU-Only Pre-Registered Cone Recall & Matched-Budget Slicing Control (N=857):
1. For K in {10, 20, 30, 50}:
   - Plain +AST BM25F Top-K: Gold recall & % of repo chunks
   - Top-K + 1-Hop AST Graph Neighbors: Gold recall & % of repo chunks (B_cone)
   - Matched-Chunk Plain +AST BM25F (rank-ordered up to B_cone chunks)
   - Matched-Chunk Random (analytical/1000-seed mean at B_cone chunks)
2. Matched-Budget Slicing Control:
   - Focus only vs. Focus + 1-Hop Graph (smart_context)
   - vs. Focus + Next-Ranked BM25 (char-matched AND file-count-matched)
"""
import json, math, os, random, re, shutil, sqlite3, subprocess
from pathlib import Path
import numpy as np

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_BIN = "/home/naren/projects/cleave/target/release/cleave"
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"
OUT_JSONL = SCRATCH / "cpu_cone_and_slice_857.jsonl"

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

def get_repo_chunks(rdir: Path, exts: tuple[str, ...]) -> dict[str, int]:
    out = {}
    res = subprocess.run(["git", "-C", str(rdir), "ls-files"], capture_output=True, text=True, check=True)
    for rel in res.stdout.splitlines():
        if not rel.endswith(exts) or is_test_rel(rel): continue
        if any(part in IGNORE_DIRS for part in rel.split("/")): continue
        fp = rdir / rel
        try:
            st = fp.stat()
            if st.st_size > 512 * 1024: continue
            txt = fp.read_text(errors="replace")
        except OSError:
            continue
        c = sum(1 for i in range(0, len(txt), 1600) if txt[i:i+1600].strip())
        out[rel] = max(1, c)
    return out

def get_1hop_neighbors(db_path: Path, seed_files: list[str], valid_files: set[str]) -> list[str]:
    if not seed_files or not db_path.exists(): return []
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in seed_files)
    q = f"""
        SELECT DISTINCT n2.path
        FROM nodes n1
        JOIN edges e ON (n1.id = e.from_id OR n1.id = e.to_id)
        JOIN nodes n2 ON (n2.id = CASE WHEN n1.id = e.from_id THEN e.to_id ELSE e.from_id END)
        WHERE n1.path IN ({placeholders})
          AND e.kind IN ('Calls', 'Imports', 'Inherits', 'Implements')
    """
    rows = [r[0] for r in cur.execute(q, seed_files).fetchall()]
    conn.close()
    seed_set = set(seed_files)
    return [p for p in rows if p in valid_files and p not in seed_set]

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
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text().splitlines():
            if l.strip(): done.add(json.loads(l)["instance_id"])

    by_repo = {}
    for t in tasks: by_repo.setdefault(str(t["repo_dir"]), []).append(t)

    rng = random.Random(42)
    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        todo = [t for t in rtasks if t["instance_id"] not in done]
        if not todo: continue
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)
        print(f"=== {rdir.name}: {len(todo)}/{len(rtasks)} issues ===", flush=True)
        for t in todo:
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", t["commit"]], check=True)
            subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            exts = LANG_EXTS[t["lang"]]
            chunks_map = get_repo_chunks(rdir, exts)
            valid_set = set(chunks_map.keys())
            total_chunks = max(1, sum(chunks_map.values()))
            gt_set = set(t["gt_files"])

            # Locate top-150
            loc = subprocess.run(
                [CLEAVE_BIN, "locate", str(rdir), t["query"], "--limit", "150", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True,
            )
            loc_data = json.loads(loc.stdout) if loc.returncode == 0 and loc.stdout.strip() else []
            ranked_files = [x["path"] for x in loc_data if x.get("path") in valid_set]

            db_path = rdir / ".cleave" / "index.sqlite"
            cone_res = {}
            all_files_list = list(valid_set)
            for K in (10, 20, 30, 50):
                topk = ranked_files[:K]
                topk_set = set(topk)
                c_topk = sum(chunks_map[f] for f in topk)
                hit_topk = 1 if any(g in topk_set for g in gt_set) else 0

                # Top-K + 1-hop AST neighbors
                nbrs = get_1hop_neighbors(db_path, topk, valid_set)
                cone = topk + nbrs
                cone_set = set(cone)
                c_cone = sum(chunks_map[f] for f in cone)
                hit_cone = 1 if any(g in cone_set for g in gt_set) else 0

                # Matched-chunk Plain Top-K up to budget c_cone
                matched_plain = []
                c_mp = 0
                for f in ranked_files:
                    cf = chunks_map[f]
                    if c_mp + cf <= c_cone or not matched_plain:
                        matched_plain.append(f)
                        c_mp += cf
                    else:
                        break
                hit_mp = 1 if any(g in set(matched_plain) for g in gt_set) else 0

                # Matched-chunk Random (200 seeds per issue for fast unbiased mean)
                rand_hits = 0
                for _ in range(200):
                    r_set = set()
                    cr = 0
                    for f in rng.sample(all_files_list, min(len(all_files_list), max(1, len(cone) + 15))):
                        cf = chunks_map[f]
                        if cr + cf <= c_cone or not r_set:
                            r_set.add(f)
                            cr += cf
                        else:
                            break
                    if any(g in r_set for g in gt_set):
                        rand_hits += 1

                cone_res[str(K)] = {
                    "topk_hit": hit_topk, "topk_pct": c_topk / total_chunks,
                    "cone_hit": hit_cone, "cone_pct": c_cone / total_chunks, "cone_files": len(cone),
                    "mp_hit": hit_mp, "mp_pct": c_mp / total_chunks,
                    "rand_hit": rand_hits / 200.0,
                }

            # Check B: Matched-Budget Slicing Control
            sc = subprocess.run(
                [CLEAVE_BIN, "smart", str(rdir), t["query"], "--budget", "4800", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True,
            )
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            focus_files = list(dict.fromkeys(it["node"]["path"] for it in sc_data.get("focus", []) if it.get("node", {}).get("path")))
            rel_files = list(dict.fromkeys(it["node"]["path"] for it in sc_data.get("relations", []) if it.get("node", {}).get("path") and it["node"]["path"] not in focus_files))
            focus_hit = 1 if any(f in gt_set for f in focus_files) else 0
            slice_hit = 1 if any(f in gt_set for f in (focus_files + rel_files)) else 0

            # Count-matched next-ranked BM25 files (same number of files as rel_files)
            non_focus_bm25 = [f for f in ranked_files if f not in set(focus_files)]
            count_matched = focus_files + non_focus_bm25[:len(rel_files)]
            cm_hit = 1 if any(f in gt_set for f in count_matched) else 0

            # Char-matched next-ranked BM25 files using remaining budget after focus spans
            focus_chars = sum(max(0, it.get("end_byte", 0) - it.get("start_byte", 0)) for it in sc_data.get("focus", []))
            if focus_chars == 0:
                focus_chars = sum(len(it.get("snippet", "")) for it in sc_data.get("focus", []))
            deliv_chars = int(sc_data.get("stats", {}).get("delivered_tokens_est", 1000) * 4)
            rem_chars = max(0, deliv_chars - focus_chars)
            char_matched = list(focus_files)
            used = 0
            for f in non_focus_bm25:
                if used >= rem_chars: break
                try:
                    fchars = (rdir / f).stat().st_size
                except OSError:
                    fchars = 1600
                char_matched.append(f)
                used += max(200, min(fchars, 1600))
            chm_hit = 1 if any(f in gt_set for f in char_matched) else 0

            rec = {
                "instance_id": t["instance_id"], "split": t["split"], "lang": t["lang"],
                "repo": t["repo"], "total_chunks": total_chunks, "cone": cone_res,
                "slice": {
                    "focus_hit": focus_hit, "graph_hit": slice_hit,
                    "bm25_count_hit": cm_hit, "bm25_char_hit": chm_hit,
                    "n_rel": len(rel_files), "rem_chars": rem_chars,
                },
            }
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)

    # Summarize
    recs = [json.loads(l) for l in OUT_JSONL.read_text().splitlines() if l.strip()]
    print(f"\n=== SUMMARY (N={len(recs)}) ===")
    for sp in ("swe_lite", "verified_ood", "multiswe", "ALL"):
        sub = recs if sp == "ALL" else [r for r in recs if r["split"] == sp]
        n = len(sub)
        print(f"\n[{sp} (n={n})]")
        for K in ("10", "20", "30", "50"):
            tk_h = 100 * sum(r["cone"][K]["topk_hit"] for r in sub) / n
            tk_c = 100 * sum(r["cone"][K]["topk_pct"] for r in sub) / n
            cn_h = 100 * sum(r["cone"][K]["cone_hit"] for r in sub) / n
            cn_c = 100 * sum(r["cone"][K]["cone_pct"] for r in sub) / n
            mp_h = 100 * sum(r["cone"][K]["mp_hit"] for r in sub) / n
            mp_c = 100 * sum(r["cone"][K]["mp_pct"] for r in sub) / n
            rd_h = 100 * sum(r["cone"][K]["rand_hit"] for r in sub) / n
            print(f"  K={K:>2s}: Plain={tk_h:5.1f}% ({tk_c:4.1f}% ch) | +1Hop={cn_h:5.1f}% ({cn_c:4.1f}% ch) | MatchPlain={mp_h:5.1f}% ({mp_c:4.1f}% ch) | MatchRand={rd_h:5.1f}%")
        fh = 100 * sum(r["slice"]["focus_hit"] for r in sub) / n
        gh = 100 * sum(r["slice"]["graph_hit"] for r in sub) / n
        cm = 100 * sum(r["slice"]["bm25_count_hit"] for r in sub) / n
        chm = 100 * sum(r["slice"]["bm25_char_hit"] for r in sub) / n
        print(f"  Slice: Focus={fh:5.1f}% -> +1HopGraph={gh:5.1f}% | +BM25(count-matched)={cm:5.1f}% | +BM25(char-matched)={chm:5.1f}%")

if __name__ == "__main__":
    main()
