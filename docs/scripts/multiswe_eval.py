#!/usr/bin/env python3
"""Real Multi-SWE-bench evaluation across TypeScript, Rust, and Go repositories."""
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

TM_FLOW = "/home/naren/.t3/projects/taskmaster/target/release/tm-flow"
SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
MULTI_DIR = SCRATCH / "multi_swe"
REPOS_DIR = Path.home() / ".cache/multiswe_repos"
OUT_JSONL = SCRATCH / "multiswe_results.jsonl"

LANG_EXTS = {
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}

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


def extract_gt_files(patch: str, exts: tuple[str, ...]) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(exts)]


def extract_gt_hunks(patch: str) -> dict[str, list[tuple[int, int]]]:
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


def build_query(issue_text: str) -> str:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue_text)
    code_like, other, seen = [], [], set()
    for t in tokens:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        is_code = ("_" in t) or any(c.isupper() for c in t[1:])
        (code_like if is_code else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else issue_text[:180]


def is_non_prod_rel(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
    )


def bm25_locate(repo_dir: Path, query: str, exts: tuple[str, ...], limit: int = 10) -> tuple[list[str], list[str], int]:
    q_terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    if not q_terms:
        return [], [], 0
    docs = []
    df = Counter()
    total_src_chars = 0
    for p in repo_dir.rglob("*"):
        if not p.is_file() or not p.name.endswith(exts):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        low_rel = rel.lower()
        if ".flow/" in low_rel or ".git/" in low_rel or "node_modules/" in low_rel or "/target/" in low_rel:
            continue
        try:
            if p.stat().st_size > 512 * 1024:
                continue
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
    b = sum(1 for x, y in zip(a_hits, b_hits) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_hits, b_hits) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def main():
    done_ids = set()
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["instance_id"])

    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue  # skipped huge monorepo clone
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        items = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
        if not items:
            continue
        org, repo = items[0]["org"], items[0]["repo"]
        repo_dir = REPOS_DIR / f"{org}__{repo}"
        if not repo_dir.exists():
            print(f"SKIP missing {repo_dir}")
            continue

        print(f"\n=== [{lang.upper()}] {org}/{repo} ({len(items)} raw) ===")
        for item in items:
            iid = f"{org}__{repo}-{item['number']}"
            if iid in done_ids:
                continue
            gt_files = extract_gt_files(item.get("fix_patch") or "", exts)
            if not gt_files:
                continue
            issues = item.get("resolved_issues") or []
            issue_text = "\n\n".join(
                f"{it.get('title', '')}\n{it.get('body', '')}".strip()
                for it in issues
                if (it.get("title") or it.get("body"))
            ).strip()
            if not issue_text:
                continue
            base_sha = (item.get("base") or {}).get("sha")
            if not base_sha:
                continue

            try:
                subprocess.run(["git", "-C", str(repo_dir), "checkout", "-f", "--quiet", base_sha], check=True)
            except Exception as e:
                print(f"CHECKOUT ERR {iid}: {e}")
                continue

            flow_dir = repo_dir / ".flow"
            if flow_dir.exists():
                subprocess.run(["rm", "-rf", str(flow_dir)], check=True)

            q = build_query(issue_text)
            hunks = extract_gt_hunks(item.get("fix_patch") or "")

            t_b = time.perf_counter()
            bm25_all, bm25_src, repo_src_tok = bm25_locate(repo_dir, q, exts, 10)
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
            for arm_key, ab_flag in ABLATIONS:
                t1 = time.perf_counter()
                sr = subprocess.run(
                    [TM_FLOW, "locate", str(repo_dir), q, "--limit", "10", "--ablation", ab_flag, "--json"],
                    capture_output=True,
                    text=True,
                )
                elapsed_ms = (time.perf_counter() - t1) * 1000.0
                if arm_key == "full":
                    full_q_ms = elapsed_ms
                data = json.loads(sr.stdout) if sr.returncode == 0 and sr.stdout.strip() else []
                paths = [entry["path"] for entry in data if entry.get("path")]
                arms[arm_key] = eval_ranks(paths, gt_files)

            sc = subprocess.run([TM_FLOW, "smart", str(repo_dir), q, "--budget", "4800", "--json"], capture_output=True, text=True)
            sc_data = json.loads(sc.stdout) if sc.returncode == 0 and sc.stdout.strip() else {}
            stats = sc_data.get("stats", {})

            focus_items = sc_data.get("focus", [])
            rel_items = sc_data.get("relations", [])
            slice_files = {entry["node"]["path"] for entry in focus_items if entry.get("node", {}).get("path")}
            slice_files.update(entry.get("node", {}).get("path", "") for entry in rel_items if entry.get("node", {}).get("path"))
            slice_file_hit = 1 if any(gf in slice_files for gf in gt_files) else 0
            focus_file_hit = 1 if any(entry.get("node", {}).get("path") in gt_files for entry in focus_items) else 0
            focus_hunk_hit = 0
            for entry in focus_items:
                npath = entry.get("node", {}).get("path")
                span = entry.get("span") or entry.get("node", {}).get("span")
                if npath in hunks and span and len(span) == 2:
                    s_line, e_line = span[0], span[1]
                    if any(not (e_line < hs or s_line > he) for hs, he in hunks[npath]):
                        focus_hunk_hit = 1
                        break

            rec = {
                "instance_id": iid,
                "lang": lang,
                "repo": f"{org}/{repo}",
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
                "arms": arms,
            }
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"{iid:30s} [{lang:4s}] | bm25src={str(arms['bm25_src']['rank']):4s} | full={str(arms['full']['rank']):4s} | "
                f"in_slice(f={focus_file_hit}/{slice_file_hit},h={focus_hunk_hit}) | q={full_q_ms:4.0f}ms"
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
    print(f"\n================ MULTI-SWE-BENCH POLYGLOT SUMMARY (n={n}) ================")
    for label, key in [
        ("BM25 (all-files)", "bm25_all"),
        ("BM25 (src-only)", "bm25_src"),
        ("tm-flow BM25-only", "bm25_internal"),
        ("+ AST BM25F", "bm25_ast"),
        ("+ High-signal Anchors", "bm25_ast_anchors"),
        ("Full \\ Anchors", "no_anchors"),
        ("Full \\ 3-gram", "no_trigram"),
        ("Full \\ Graph", "no_graph"),
        ("tm-flow Full", "full"),
    ]:
        a1 = 100.0 * sum(r["arms"][key]["f1"] for r in recs) / n
        a3 = 100.0 * sum(r["arms"][key]["f3"] for r in recs) / n
        a5 = 100.0 * sum(r["arms"][key]["f5"] for r in recs) / n
        a10 = 100.0 * sum(r["arms"][key]["f10"] for r in recs) / n
        mrr = sum(r["arms"][key]["mrr"] for r in recs) / n
        p1 = mcnemar_exact_p([r["arms"][key]["f1"] for r in recs], [r["arms"]["bm25_src"]["f1"] for r in recs])
        p5 = mcnemar_exact_p([r["arms"][key]["f5"] for r in recs], [r["arms"]["bm25_src"]["f5"] for r in recs])
        print(f"{label:22s}: Acc@1={a1:5.1f}% (p={p1:.4f}) | Acc@3={a3:5.1f}% | Acc@5={a5:5.1f}% (p={p5:.4f}) | Acc@10={a10:5.1f}% | MRR={mrr:.3f}")

    tot_deliv = sum(r["delivered_tok"] for r in recs)
    tot_naive = sum(r["naive_tok"] for r in recs)
    tot_repo = sum(r["repo_src_tok"] for r in recs)
    print(
        f"Tokens & Recall (n={n}): deliv={tot_deliv/n:.1f}, ref_naive={tot_naive/n:.1f}, repo_src={tot_repo/n:.1f} | "
        f"Micro savings ref={100*(1-tot_deliv/max(tot_naive,1)):.2f}%, repo={100*(1-tot_deliv/max(tot_repo,1)):.2f}% | "
        f"Focus file={100*sum(r['focus_file_hit'] for r in recs)/n:.1f}%, Slice={100*sum(r['slice_file_hit'] for r in recs)/n:.1f}%, Hunk={100*sum(r['focus_hunk_hit'] for r in recs)/n:.1f}%"
    )
    print("\nBy Language:")
    for lang in ("ts", "rust", "go"):
        sub = [r for r in recs if r["lang"] == lang]
        if not sub:
            continue
        k = len(sub)
        print(
            f"  {lang:5s} (n={k:3d}): BM25src A@1={100*sum(r['arms']['bm25_src']['f1'] for r in sub)/k:5.1f}% A@5={100*sum(r['arms']['bm25_src']['f5'] for r in sub)/k:5.1f}% MRR={sum(r['arms']['bm25_src']['mrr'] for r in sub)/k:.3f} | "
            f"tm-flow A@1={100*sum(r['arms']['full']['f1'] for r in sub)/k:5.1f}% A@5={100*sum(r['arms']['full']['f5'] for r in sub)/k:5.1f}% A@10={100*sum(r['arms']['full']['f10'] for r in sub)/k:5.1f}% MRR={sum(r['arms']['full']['mrr'] for r in sub)/k:.3f}"
        )


if __name__ == "__main__":
    main()
