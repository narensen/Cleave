#!/usr/bin/env python3
"""Modern 2025/2026 neural code retriever baseline: CodeRankEmbed (137M) & Qwen3-Embedding-0.6B + BM25 RRF."""
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}

LANG_EXTS = {
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
    "python": (".py",),
}


def is_non_prod_rel(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
    )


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


def bm25_src_ranked(repo_dir: Path, query: str, exts: tuple[str, ...]) -> list[str]:
    q_terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    if not q_terms:
        return []
    docs, df = [], Counter()
    for p in repo_dir.rglob("*"):
        if not p.is_file() or not p.name.endswith(exts):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        low_rel = rel.lower()
        if ".flow/" in low_rel or ".git/" in low_rel or "node_modules/" in low_rel or "/target/" in low_rel:
            continue
        if is_non_prod_rel(low_rel):
            continue
        try:
            if p.stat().st_size > 512 * 1024:
                continue
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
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


def chunk_file_texts(rel: str, txt: str) -> list[str]:
    chunks = []
    step = 1600
    for i in range(0, min(len(txt), 6400), step):
        seg = txt[i:i + step].strip()
        if seg:
            chunks.append(f"File: {rel}\n{seg}")
    return chunks or [f"File: {rel}"]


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


def load_instances(bench_name: str):
    if bench_name == "multiswe":
        repos_dir = Path.home() / ".cache/multiswe_repos"
        out = []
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
                    out.append({
                        "instance_id": f"{item['org']}__{item['repo']}-{item['number']}",
                        "repo": f"{item['org']}/{item['repo']}",
                        "repo_dir": repos_dir / f"{item['org']}__{item['repo']}",
                        "base_commit": sha,
                        "issue_text": issue_text,
                        "gt_files": gt,
                        "exts": exts,
                        "lang": lang,
                    })
        return out
    else:
        repos_dir = Path.home() / ".cache/swebench_repos"
        rows = json.loads((SCRATCH / "swebench_lite.json").read_text())
        out = []
        for r in rows:
            gt = list(dict.fromkeys(
                m.group(1).strip()
                for m in re.finditer(r"^\+\+\+ b/(.+)$", r["patch"], re.M)
                if m.group(1).strip() != "/dev/null"
            ))
            rdir = repos_dir / r["repo"].replace("/", "__")
            if not rdir.exists():
                rdir = repos_dir / r["repo"].replace("/", "_")
            if gt:
                out.append({
                    "instance_id": r["instance_id"],
                    "repo": r["repo"],
                    "repo_dir": rdir,
                    "base_commit": r["base_commit"],
                    "issue_text": r["problem_statement"],
                    "gt_files": gt,
                    "exts": LANG_EXTS["python"],
                    "lang": "python",
                })
        return out


def main():
    model_key = sys.argv[1] if len(sys.argv) > 1 else "coderank"
    bench_name = sys.argv[2] if len(sys.argv) > 2 else "multiswe"

    if model_key == "coderank":
        model_id = "nomic-ai/CodeRankEmbed"
        batch_sz = 16
        max_len = 512
        model = SentenceTransformer(
            model_id,
            trust_remote_code=True,
            device="cuda",
        ).half()
        for sub in model.modules():
            if sub.__class__.__name__ == "NomicBertModel" and not hasattr(sub, "get_extended_attention_mask"):
                def _ext(attention_mask, input_shape, device=None, dtype=None, _sub=sub):
                    dt = _sub.emb_ln.weight.dtype
                    ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
                    ext = ext.to(dtype=dt)
                    return (1.0 - ext) * torch.finfo(dt).min
                sub.get_extended_attention_mask = _ext
        model.max_seq_length = max_len
    elif model_key == "qwen3":
        model_id = "Qwen/Qwen3-Embedding-0.6B"
        batch_sz = 8
        max_len = 512
        model = SentenceTransformer(
            model_id,
            device="cuda",
            model_kwargs={"dtype": torch.float16},
        ).half()
        model.max_seq_length = max_len
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    print(f"Loaded {model_id} on {model.device} (dtype={next(model.parameters()).dtype})")
    out_jsonl = SCRATCH / f"{model_key}_{bench_name}_results.jsonl"
    instances = load_instances(bench_name)

    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["instance_id"])

    blob_cache: dict[tuple[str, str], np.ndarray] = {}
    cold_repo_times = {}

    for inst in instances:
        iid = inst["instance_id"]
        if iid in done:
            continue
        rdir = inst["repo_dir"]
        if not rdir.exists():
            continue
        subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", inst["base_commit"]], check=True)

        t_idx0 = time.perf_counter()
        to_embed_texts, to_embed_meta, file_keys = [], [], []
        for p in rdir.rglob("*"):
            if not p.is_file() or not p.name.endswith(inst["exts"]):
                continue
            rel = p.relative_to(rdir).as_posix()
            low = rel.lower()
            if ".flow/" in low or ".git/" in low or "node_modules/" in low or "/target/" in low or is_non_prod_rel(low):
                continue
            try:
                if p.stat().st_size > 512 * 1024:
                    continue
                txt = p.read_text(errors="ignore")
            except Exception:
                continue
            h = hashlib.sha1(txt.encode("utf-8", errors="ignore")).hexdigest()
            key = (rel, h)
            file_keys.append((rel, key))
            if key not in blob_cache:
                chunks = chunk_file_texts(rel, txt)
                to_embed_meta.append((key, len(chunks)))
                to_embed_texts.extend(chunks)

        is_cold = inst["repo"] not in cold_repo_times
        if to_embed_texts:
            with torch.inference_mode():
                embs = model.encode(
                    to_embed_texts,
                    batch_size=batch_sz,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ).astype(np.float32)
            pos = 0
            for key, cnt in to_embed_meta:
                blob_cache[key] = embs[pos:pos + cnt]
                pos += cnt
        torch.cuda.synchronize()
        idx_ms = (time.perf_counter() - t_idx0) * 1000.0
        if is_cold:
            cold_repo_times[inst["repo"]] = round(idx_ms, 1)

        t_q0 = time.perf_counter()
        q_nl = inst["issue_text"][:1500]
        with torch.inference_mode():
            if model_key == "coderank":
                qv = model.encode(
                    [f"Represent this query for searching relevant code: {q_nl}"],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )[0].astype(np.float32)
            else:
                qv = model.encode(
                    [q_nl],
                    prompt_name="query",
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )[0].astype(np.float32)

        dense_scores = []
        for rel, key in file_keys:
            mat = blob_cache.get(key)
            if mat is None or len(mat) == 0:
                continue
            dense_scores.append((float(np.max(mat @ qv)), rel))
        dense_scores.sort(key=lambda x: (-x[0], x[1]))
        torch.cuda.synchronize()
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        dense_ranked = [r for _, r in dense_scores[:50]]

        bm25_ranked = bm25_src_ranked(rdir, build_query(inst["issue_text"]), inst["exts"])
        rrf_scores = {}
        for r_idx, rel in enumerate(bm25_ranked, 1):
            rrf_scores[rel] = rrf_scores.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
        for r_idx, rel in enumerate(dense_ranked, 1):
            rrf_scores[rel] = rrf_scores.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
        hybrid_ranked = [rel for rel, _ in sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))]

        rec = {
            "instance_id": iid,
            "repo": inst["repo"],
            "lang": inst["lang"],
            "cold_repo_idx_ms": idx_ms if is_cold else None,
            "query_ms": round(q_ms, 2),
            "dense": eval_ranks(dense_ranked[:10], inst["gt_files"]),
            "bm25_src": eval_ranks(bm25_ranked[:10], inst["gt_files"]),
            "bm25_plus_dense": eval_ranks(hybrid_ranked[:10], inst["gt_files"]),
        }
        with out_jsonl.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[{model_key}/{bench_name}] {iid:30s} | bm25={str(rec['bm25_src']['rank']):4s} | "
            f"dense={str(rec['dense']['rank']):4s} | rrf={str(rec['bm25_plus_dense']['rank']):4s} | idx={idx_ms:5.0f}ms q={q_ms:4.1f}ms"
        )

    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    recs = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
    n = len(recs)
    print(f"\n=== {model_id} ({bench_name}, n={n}, peak_vram={vram_mb:.1f}MB, peak_rss={rss_mb:.1f}MB) ===")
    for label, k in [("BM25 (src-only)", "bm25_src"), (f"Dense ({model_key})", "dense"), (f"BM25 + {model_key} RRF", "bm25_plus_dense")]:
        a1 = 100 * sum(r[k]["f1"] for r in recs) / n
        a3 = 100 * sum(r[k]["f3"] for r in recs) / n
        a5 = 100 * sum(r[k]["f5"] for r in recs) / n
        a10 = 100 * sum(r[k]["f10"] for r in recs) / n
        mrr = sum(r[k]["mrr"] for r in recs) / n
        print(f"  {label:24s}: Acc@1={a1:5.1f}% | Acc@3={a3:5.1f}% | Acc@5={a5:5.1f}% | Acc@10={a10:5.1f}% | MRR={mrr:.3f}")
    cold_vals = [r["cold_repo_idx_ms"] for r in recs if r["cold_repo_idx_ms"] is not None]
    if cold_vals:
        print(f"  Cold GPU idx avg={sum(cold_vals)/len(cold_vals):.1f}ms | Query avg={sum(r['query_ms'] for r in recs)/n:.1f}ms")


if __name__ == "__main__":
    main()
