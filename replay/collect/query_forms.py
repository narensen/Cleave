#!/usr/bin/env python3
"""Rank files with Cleave and BM25 under five forms of the same issue text (CPU only).

    python3 collect/query_forms.py TASKS.json REPOS_DIR OUT.jsonl [owner__repo [shard n_shards]]

TASKS.json is a list of {"iid", "repo", "sha", "text", "lang", "gt", "date"}: instance ID, owner/name, base commit,
issue text, language, gold files, commit time. REPOS_DIR holds full clones named owner__repo. Needs `cleave` on PATH.
"""
import json, math, re, subprocess, sys, time
from collections import Counter
from pathlib import Path

EXTS = {"python": (".py",), "go": (".go",), "rust": (".rs",), "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts")}
IGNORE = {".git", ".cleave", ".flow", "node_modules", "target", "dist", "build", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", "vendor"}
STOP = set("""the and for that this with from have when what which will would could should into been were are not but does doesn did can use
using used also more some only there their they then than here like just make need want issue problem error code file line following example
expected actual version""".split())


def terms(text):
    """Distinct non-stopword terms: (code-like first, order of appearance)."""
    code, other, order, seen = [], [], [], set()
    for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
        low = t.lower()
        if low in STOP or low in seen: continue
        seen.add(low); order.append(t)
        (code if "_" in t or any(c.isupper() for c in t[1:]) else other).append(t)
    return code + other, order


def forms(text):
    t20 = lambda s: " ".join(terms(s)[0][:20]) or text[:180]
    return {"terms20": t20(text), "terms20_first1500": t20(text[:1500]), "terms_first1500": " ".join(terms(text[:1500])[1]) or text[:180],
            "raw_first1500": text[:1500].replace("\0", " "), "terms_all": " ".join(terms(text)[1]) or text[:180]}


def non_prod(p):
    n = p.rsplit("/", 1)[-1]
    return (p.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/")) or n.startswith("test_")
            or any(s in p for s in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
            or n.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js")))


def is_test(p):
    p = p.lower(); parts = p.split("/")
    return any(x in ("test", "tests", "__tests__", "spec", "specs") for x in parts) or parts[-1].startswith("test_") or p.endswith("_test.go") or ".test." in p or ".spec." in p


CACHE = {}


def bm25(root, files, queries):
    docs = []
    for rel, sha in files:
        if (rel, sha) not in CACHE:
            f = root / rel
            try:
                toks = None if f.is_symlink() or f.stat().st_size > 512 * 1024 else [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", rel + " " + f.read_text(errors="ignore"))]
            except OSError:
                toks = None
            CACHE[rel, sha] = (dict(Counter(toks)), len(toks)) if toks else None
        if CACHE[rel, sha]: docs.append((rel, *CACHE[rel, sha]))
    n = len(docs); avg = sum(d[2] for d in docs) / max(n, 1); out = {}
    for name, q in queries.items():
        score = Counter()
        for t in dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", q) if len(t) >= 2):
            hit = [(r, tf[t], dl) for r, tf, dl in docs if t in tf]
            idf = math.log((n - len(hit) + 0.5) / (len(hit) + 0.5) + 1)
            for r, f, dl in hit: score[r] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / avg))
        out[name] = [r for r, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:30]]
    return out


def main(tasks, repos, out, only=None, shard=0, n_shards=1):
    todo = sorted((t for t in json.load(open(tasks)) if only in (None, t["repo"].replace("/", "__"))), key=lambda t: (t["repo"], t["date"]))
    todo = todo[len(todo) * shard // n_shards: len(todo) * (shard + 1) // n_shards]
    git = lambda d, *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True).stdout
    for t in todo:
        root = Path(repos) / t["repo"].replace("/", "__"); git(root, "checkout", "-f", "-q", "--detach", t["sha"])
        t0 = time.time(); subprocess.run(["cleave", "build", str(root)], check=True, capture_output=True); build = time.time() - t0
        qs = forms(t["text"]); ext = EXTS[t["lang"]]; cl, ms = {}, {}
        keep = lambda p: p.endswith(ext) and not is_test(p) and not any(x in IGNORE for x in p.split("/"))
        for name, q in qs.items():
            t0 = time.time(); r = subprocess.run(["cleave", "locate", str(root), q, "--limit", "30", "--ablation", "bm25_ast", "--json"], check=True, capture_output=True, text=True)
            ms[name] = round(1000 * (time.time() - t0)); cl[name] = [x["path"] for x in json.loads(r.stdout or "[]") if keep(x["path"])]
        ls = [(e.split("\t", 1)[1], e.split()[2]) for e in git(root, "ls-tree", "-r", "-z", "HEAD").split("\0") if "\t" in e]
        rec = {"instance_id": t["iid"], "gt_files": t["gt"], "cleave": cl, "bm25": bm25(root, [f for f in ls if f[0].endswith(ext) and not non_prod(f[0].lower())], qs), "build_s": round(build, 3), "locate_ms": ms}
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:4], *map(int, a[4:]))
