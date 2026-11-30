#!/usr/bin/env python3
"""
Evaluate CPU static embeddings (`Model2Vec`: minishlab/potion-retrieval-32M & potion-base-8M,
matching the `semble` architecture) on Multi-SWE-bench (n=150):
  - Standalone Model2Vec Full-File (<=512KB)
  - BM25 (src-only) + Model2Vec RRF (`semble`-equivalent)
  - +AST BM25F + Model2Vec RRF (0-VRAM CPU lexical+AST+static-semantic hybrid)
  - 5-run CPU median cold indexing latency across all 10 Multi-SWE repos.
"""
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
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"
OUT_JSONL = SCRATCH / "model2vec_multiswe_results.jsonl"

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


def is_non_prod_rel(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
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


def extract_gt_files(patch: str, exts: tuple[str, ...]) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(exts)]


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


def rrf_fuse(r1: list[str], r2: list[str], k: int = 60, limit: int = 10) -> list[str]:
    scores = Counter()
    for idx, p in enumerate(r1[:50], 1):
        scores[p] += 1.0 / (k + idx)
    for idx, p in enumerate(r2[:50], 1):
        scores[p] += 1.0 / (k + idx)
    return [p for p, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]]


def read_repo_files(rdir: Path, exts: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Read checked-out production files -> [(rel, sha1_or_len, text)]."""
    import hashlib
    files = []
    for p in rdir.rglob("*"):
        if not p.is_file() or not p.name.endswith(exts):
            continue
        rel = p.relative_to(rdir).as_posix()
        low = rel.lower()
        if ".flow/" in low or ".cleave/" in low or ".git/" in low or "node_modules/" in low or "/target/" in low or is_non_prod_rel(low):
            continue
        try:
            st = p.stat()
            if st.st_size > 512 * 1024:
                continue
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        sha = hashlib.sha1(txt.encode("utf-8", "ignore")).hexdigest()
        files.append((rel, sha, txt))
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

    # Warmup
    _ = m32.encode(["def foo(): pass"] * 8)
    _ = m8.encode(["def foo(): pass"] * 8)

    items_by_repo = []
    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        repo_items = []
        for l in ds_path.read_text().splitlines():
            if not l.strip():
                continue
            it = json.loads(l)
            gt = extract_gt_files(it.get("fix_patch") or "", exts)
            issues = it.get("resolved_issues") or []
            txt = "\n\n".join(f"{x.get('title','')}\n{x.get('body','')}" for x in issues if x.get("title") or x.get("body")).strip()
            sha = (it.get("base") or {}).get("sha")
            if gt and txt and sha:
                repo_items.append({
                    "instance_id": f"{it['org']}__{it['repo']}-{it['number']}",
                    "repo": f"{it['org']}/{it['repo']}",
                    "lang": lang,
                    "exts": exts,
                    "sha": sha,
                    "gt_files": gt,
                    "query": build_query(txt),
                    "issue_text": txt,
                })
        if repo_items:
            items_by_repo.append((MS_REPOS / f"{repo_items[0]['repo'].replace('/', '__')}", repo_items))

    blob_cache32: dict[tuple[str, str], np.ndarray] = {}
    blob_cache8: dict[tuple[str, str], np.ndarray] = {}
    cold_5x_32 = []
    cold_5x_8 = []
    results = []

    for rdir, ritems in items_by_repo:
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists():
                shutil.rmtree(c)
        print(f"=== {rdir.name} ({len(ritems)} issues) ===", flush=True)
        for idx, it in enumerate(ritems):
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", it["sha"]], check=True)
            subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            # +AST BM25F top-50 from cleave
            loc = subprocess.run(
                [CLEAVE_BIN, "locate", str(rdir), it["query"], "--limit", "50", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True,
            )
            clv_ranked = [x["path"] for x in json.loads(loc.stdout)] if loc.returncode == 0 and loc.stdout.strip() else []

            files = read_repo_files(rdir, it["exts"])
            bm25_ranked = bm25_src_from_files(files, it["query"])

            if idx == 0:
                # 5-run cold timing for Model2Vec (no cache)
                all_chunks = [c for rel, _, txt in files for c in chunk_texts(rel, txt)]
                t32s, t8s = [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    _ = m32.encode(all_chunks, normalize_embeddings=True) if hasattr(m32, "encode") else None
                    t32s.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    _ = m8.encode(all_chunks, normalize_embeddings=True)
                    t8s.append((time.perf_counter() - t0) * 1000.0)
                med32 = statistics.median(t32s)
                med8 = statistics.median(t8s)
                cold_5x_32.append((it["repo"], len(all_chunks), med32))
                cold_5x_8.append((it["repo"], len(all_chunks), med8))
                print(f"  COLD 5x med ({len(all_chunks)} ch): potion-32M={med32:.1f}ms | potion-8M={med8:.1f}ms", flush=True)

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
                    s = float(np.max(mat @ q_emb))
                    scored.append((s, rel))
                scored.sort(key=lambda x: (-x[0], x[1]))
                return [r for _, r in scored[:50]]

            t0 = time.perf_counter()
            r32 = score_model(m32, blob_cache32, it["issue_text"][:2000])
            q32_ms = (time.perf_counter() - t0) * 1000.0
            r8 = score_model(m8, blob_cache8, it["issue_text"][:2000])

            gt = it["gt_files"]
            rec = {
                "instance_id": it["instance_id"],
                "repo": it["repo"],
                "lang": it["lang"],
                "potion32_dense": eval_ranks(r32, gt),
                "bm25_plus_potion32": eval_ranks(rrf_fuse(bm25_ranked, r32), gt),
                "ast_plus_potion32": eval_ranks(rrf_fuse(clv_ranked, r32), gt),
                "potion8_dense": eval_ranks(r8, gt),
                "bm25_plus_potion8": eval_ranks(rrf_fuse(bm25_ranked, r8), gt),
                "ast_plus_potion8": eval_ranks(rrf_fuse(clv_ranked, r8), gt),
                "cleave_ast": eval_ranks(clv_ranked, gt),
                "bm25_src": eval_ranks(bm25_ranked, gt),
                "q32_ms": round(q32_ms, 2),
            }
            results.append(rec)

        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists():
                shutil.rmtree(c)

    OUT_JSONL.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    print(f"\nCold 5x median mean: potion-32M={sum(x[2] for x in cold_5x_32)/len(cold_5x_32):.1f} ms | potion-8M={sum(x[2] for x in cold_5x_8)/len(cold_5x_8):.1f} ms")
    for k in ["bm25_src", "cleave_ast", "potion32_dense", "bm25_plus_potion32", "ast_plus_potion32", "potion8_dense", "bm25_plus_potion8", "ast_plus_potion8"]:
        arr = [r[k] for r in results]
        n = len(arr)
        print(f"  {k:20s}: A@1={100*sum(x['f1'] for x in arr)/n:5.1f}% A@3={100*sum(x['f3'] for x in arr)/n:5.1f}% A@5={100*sum(x['f5'] for x in arr)/n:5.1f}% A@10={100*sum(x['f10'] for x in arr)/n:5.1f}% MRR={sum(x['mrr'] for x in arr)/n:.4f}")
    for lg in ("go", "rust", "ts"):
        sub = [r for r in results if r["lang"] == lg]
        n = len(sub)
        print(f"  [{lg} n={n}] ast={100*sum(r['cleave_ast']['f1'] for r in sub)/n:.1f}% | p32={100*sum(r['potion32_dense']['f1'] for r in sub)/n:.1f}% | bm25+p32={100*sum(r['bm25_plus_potion32']['f1'] for r in sub)/n:.1f}% | ast+p32={100*sum(r['ast_plus_potion32']['f1'] for r in sub)/n:.1f}%")


if __name__ == "__main__":
    main()
