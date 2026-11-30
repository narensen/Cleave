#!/usr/bin/env python3
"""
Evaluate Model2Vec (minishlab/potion-retrieval-32M & potion-base-8M, `semble` CPU stack) across all 707 Python
issues (300 SWE-bench Lite + 407 Verified OOD) with 5-run CPU median cold repo latency + +AST BM25F RRF.
"""
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from model2vec import StaticModel

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_BIN = "/tmp/cleave_ctx_ast_src/target/release/cleave"
SW_REPOS = Path.home() / ".cache/swebench_repos"
OUT_JSONL = SCRATCH / "model2vec_python_707_results.jsonl"

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}


def is_non_prod_rel(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
    )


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


def extract_gt_files(patch: str) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(".py")]


def resolve_repo(repo: str) -> Path:
    for sep in ("__", "_"):
        c = SW_REPOS / repo.replace("/", sep)
        if c.exists():
            return c
    raise FileNotFoundError(repo)


def eval_ranks(ranked: list[str], gt: list[str]) -> dict:
    r = next((i for i, p in enumerate(ranked, 1) if p in gt), None)
    return {
        "rank": r,
        "f1": 1 if r == 1 else 0,
        "f3": 1 if (r is not None and r <= 3) else 0,
        "f5": 1 if (r is not None and r <= 5) else 0,
        "f10": 1 if (r is not None and r <= 10) else 0,
        "mrr": (1.0 / r) if r is not None else 0.0,
    }


def rrf_fuse(r1: list[str], r2: list[str], k: int = 60) -> list[str]:
    scores = Counter()
    for idx, p in enumerate(r1[:50], 1):
        scores[p] += 1.0 / (k + idx)
    for idx, p in enumerate(r2[:50], 1):
        scores[p] += 1.0 / (k + idx)
    return [p for p, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:10]]


def read_commit_py_files(rdir: Path, sha: str) -> list[tuple[str, str, str]]:
    """Read production .py files at git sha without touching working tree checkouts!"""
    out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", sha], capture_output=True, text=True).stdout
    blobs = []
    for ent in out.split("\0"):
        if not ent or "\t" not in ent:
            continue
        meta, rel = ent.split("\t", 1)
        if not rel.endswith(".py"):
            continue
        low = rel.lower()
        if ".flow/" in low or ".cleave/" in low or is_non_prod_rel(low):
            continue
        blobs.append((rel, meta.split()[2]))
    inp = "".join(f"{bsha}\n" for _, bsha in blobs).encode()
    buf = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True).stdout
    pos = 0
    files = []
    for rel, bsha in blobs:
        nl = buf.find(b"\n", pos)
        hdr = buf[pos:nl].decode()
        pos = nl + 1
        sz = int(hdr.rsplit(" ", 1)[-1])
        raw_bytes = buf[pos:pos + sz]
        pos += sz + 1
        if sz > 512 * 1024:
            continue
        txt = raw_bytes.decode("utf-8", errors="ignore")
        files.append((rel, bsha, txt))
    return files


def bm25_src_from_files(files: list[tuple[str, str, str]], query: str) -> list[str]:
    q_terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    if not q_terms:
        return []
    docs, df = [], Counter()
    for rel, _, txt in files:
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", rel + " " + txt)]
        if not toks:
            continue
        tf = Counter(toks)
        docs.append((rel, tf, len(toks)))
        for qt in q_terms:
            if qt in tf:
                df[qt] += 1
    if not docs:
        return []
    n_docs = len(docs)
    avgdl = sum(d[2] for d in docs) / n_docs
    k1, b = 1.2, 0.75
    scored = []
    for rel, tf, dl in docs:
        s = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f:
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        if s > 0:
            scored.append((s, rel))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, r in scored[:50]]


def chunk_texts(rel: str, txt: str) -> list[str]:
    chunks = []
    for i in range(0, len(txt), 1600):
        seg = txt[i:i + 1600].strip()
        if seg:
            chunks.append(f"File: {rel}\n{seg}")
    return chunks or [f"File: {rel}"]


def main():
    m32 = StaticModel.from_pretrained("minishlab/potion-retrieval-32M")
    m8 = StaticModel.from_pretrained("minishlab/potion-base-8M")
    _ = m32.encode(["def foo(): pass"] * 8)
    _ = m8.encode(["def foo(): pass"] * 8)

    items = []
    for sp, fname in [("swe_lite", "swebench_lite.json"), ("verified_ood", "swebench_verified_ood.json")]:
        for r in json.loads((SCRATCH / fname).read_text()):
            gt = extract_gt_files(r["patch"])
            if gt:
                items.append({
                    "instance_id": r["instance_id"],
                    "split": sp,
                    "repo": r["repo"],
                    "rdir": resolve_repo(r["repo"]),
                    "sha": r["base_commit"],
                    "gt_files": gt,
                    "query": build_query(r["problem_statement"]),
                    "issue_text": r["problem_statement"],
                })

    by_repo = {}
    for it in items:
        by_repo.setdefault(it["repo"], []).append(it)

    blob_cache32: dict[tuple[str, str], np.ndarray] = {}
    blob_cache8: dict[tuple[str, str], np.ndarray] = {}
    cold_5x_32 = []
    cold_5x_8 = []
    results = []

    for repo, ritems in sorted(by_repo.items()):
        rdir = ritems[0]["rdir"]
        print(f"=== {repo} ({len(ritems)} issues) ===", flush=True)
        for idx, it in enumerate(ritems):
            files = read_commit_py_files(rdir, it["sha"])
            bm25_ranked = bm25_src_from_files(files, it["query"])

            if idx == 0 and any(x["split"] == "swe_lite" for x in ritems):
                # Measure 5-run cold timing on first Lite repo commit
                first_lite = next(x for x in ritems if x["split"] == "swe_lite")
                lfiles = files if it["instance_id"] == first_lite["instance_id"] else read_commit_py_files(rdir, first_lite["sha"])
                all_ch = [c for rel, _, txt in lfiles for c in chunk_texts(rel, txt)]
                t32s, t8s = [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    _ = m32.encode(all_ch)
                    t32s.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    _ = m8.encode(all_ch)
                    t8s.append((time.perf_counter() - t0) * 1000.0)
                med32 = statistics.median(t32s)
                med8 = statistics.median(t8s)
                cold_5x_32.append((repo, len(all_ch), med32))
                cold_5x_8.append((repo, len(all_ch), med8))
                print(f"  COLD 5x med ({len(all_ch)} ch): p32={med32:.1f}ms | p8={med8:.1f}ms", flush=True)

            def score_model(mod, bcache, qtxt: str) -> list[str]:
                missing = []
                for rel, sha, txt in files:
                    k = (rel, sha)
                    if k not in bcache:
                        missing.append((k, chunk_texts(rel, txt)))
                if missing:
                    flat = [c for _, chs in missing for c in chs]
                    embs = mod.encode(flat)
                    norms = np.linalg.norm(embs, axis=1, keepdims=True)
                    embs = embs / np.clip(norms, 1e-9, None)
                    pos = 0
                    for k, chs in missing:
                        bcache[k] = embs[pos:pos + len(chs)]
                        pos += len(chs)
                q_emb = mod.encode([qtxt])[0]
                q_emb = q_emb / max(float(np.linalg.norm(q_emb)), 1e-9)
                scored = []
                for rel, sha, _ in files:
                    mat = bcache[(rel, sha)]
                    scored.append((float(np.max(mat @ q_emb)), rel))
                scored.sort(key=lambda x: (-x[0], x[1]))
                return [r for _, r in scored[:50]]

            r32 = score_model(m32, blob_cache32, it["issue_text"][:2000])
            r8 = score_model(m8, blob_cache8, it["issue_text"][:2000])
            gt = it["gt_files"]
            results.append({
                "instance_id": it["instance_id"],
                "split": it["split"],
                "repo": repo,
                "potion32_dense": eval_ranks(r32[:10], gt),
                "bm25_plus_potion32": eval_ranks(rrf_fuse(bm25_ranked, r32), gt),
                "potion8_dense": eval_ranks(r8[:10], gt),
                "bm25_plus_potion8": eval_ranks(rrf_fuse(bm25_ranked, r8), gt),
                "bm25_src": eval_ranks(bm25_ranked[:10], gt),
            })

    OUT_JSONL.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    print(f"\nCold 5x median mean Lite (12 repos): potion-32M={sum(x[2] for x in cold_5x_32)/len(cold_5x_32):.1f} ms | potion-8M={sum(x[2] for x in cold_5x_8)/len(cold_5x_8):.1f} ms")
    for sp in ("swe_lite", "verified_ood"):
        sub = [r for r in results if r["split"] == sp]
        n = len(sub)
        print(f"\n[{sp} n={n}]")
        for k in ["bm25_src", "potion32_dense", "bm25_plus_potion32", "potion8_dense", "bm25_plus_potion8"]:
            arr = [r[k] for r in sub]
            print(f"  {k:20s}: A@1={100*sum(x['f1'] for x in arr)/n:5.1f}% A@5={100*sum(x['f5'] for x in arr)/n:5.1f}% A@10={100*sum(x['f10'] for x in arr)/n:5.1f}% MRR={sum(x['mrr'] for x in arr)/n:.4f}")


if __name__ == "__main__":
    main()
