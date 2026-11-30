#!/usr/bin/env python3
"""Uncapped full-file (<= 512 KB) nomic-ai/CodeRankEmbed baseline on SWE-bench Verified OOD (n=407), completing ALL 857 dense issues."""
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
REPOS_DIR = Path.home() / ".cache/swebench_repos"
OUT_JSONL = SCRATCH / "coderank_fullfile_ood_results.jsonl"

import sys
sys.path.insert(0, str(SCRATCH))
from swerank_lite_eval import read_commit_files, bm25_src_from_files, build_query, chunk_file_texts_full, eval_ranks, resolve_repo


def main():
    model_id = "nomic-ai/CodeRankEmbed"
    batch_sz = 16
    model = SentenceTransformer(model_id, trust_remote_code=True, device="cuda").half()
    for sub in model.modules():
        if sub.__class__.__name__ == "NomicBertModel" and not hasattr(sub, "get_extended_attention_mask"):
            def _ext(attention_mask, input_shape, device=None, dtype=None, _sub=sub):
                dt = _sub.emb_ln.weight.dtype
                ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
                ext = ext.to(dtype=dt)
                return (1.0 - ext) * torch.finfo(dt).min
            sub.get_extended_attention_mask = _ext
    model.max_seq_length = 512
    _ = model.encode(["def warm(): pass"] * 16, batch_size=batch_sz, show_progress_bar=False)
    torch.cuda.synchronize()
    print(f"Loaded {model_id} on {model.device} (bs={batch_sz}, Verified OOD n=407)", flush=True)

    rows = json.loads((SCRATCH / "swebench_verified_ood.json").read_text())
    instances = []
    for r in rows:
        gt = list(dict.fromkeys(m.group(1).strip() for m in re.finditer(r"^\+\+\+ b/(.+)$", r["patch"], re.M) if m.group(1).strip() != "/dev/null"))
        if gt:
            instances.append({
                "instance_id": r["instance_id"],
                "repo": r["repo"],
                "rdir": resolve_repo(r["repo"]),
                "sha": r["base_commit"],
                "issue_text": r["problem_statement"],
                "gt_files": gt,
            })
    instances.sort(key=lambda x: (x["repo"], x["instance_id"]))

    done = set()
    cold_repo_times = {}
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add(r["instance_id"])
                if r.get("cold_repo_idx_ms") is not None:
                    cold_repo_times[r["repo"]] = r["cold_repo_idx_ms"]

    blob_cache: dict[tuple[str, str], np.ndarray] = {}
    tok_cache: dict[tuple[str, str], tuple] = {}
    prev_repo = None

    for idx, inst in enumerate(instances, 1):
        iid = inst["instance_id"]
        if iid in done:
            continue
        if prev_repo and prev_repo != inst["repo"]:
            blob_cache.clear()
            tok_cache.clear()
        prev_repo = inst["repo"]
        t_idx0 = time.perf_counter()
        files = read_commit_files(inst["rdir"], inst["sha"])
        to_embed_texts, to_embed_meta, file_keys = [], [], []
        n_chunks_repo = 0
        for rel, bsha, txt in files:
            key = (rel, bsha)
            file_keys.append((rel, key))
            if key not in blob_cache:
                chs = chunk_file_texts_full(rel, txt)
                to_embed_meta.append((key, len(chs)))
                to_embed_texts.extend(chs)
                n_chunks_repo += len(chs)
            else:
                n_chunks_repo += len(blob_cache[key])

        is_cold = inst["repo"] not in cold_repo_times
        encoded_now = len(to_embed_texts)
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
        with torch.inference_mode():
            qv = model.encode(
                [f"Represent this query for searching relevant code: {inst['issue_text'][:1500]}"],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0].astype(np.float32)

        dense_scores = []
        for rel, key in file_keys:
            mat = blob_cache.get(key)
            if mat is not None and len(mat):
                dense_scores.append((float(np.max(mat @ qv)), rel))
        dense_scores.sort(key=lambda x: (-x[0], x[1]))
        torch.cuda.synchronize()
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        dense_ranked = [r for _, r in dense_scores[:50]]

        bm25_ranked = bm25_src_from_files(files, build_query(inst["issue_text"]), tok_cache)
        rrf = {}
        for r_idx, rel in enumerate(bm25_ranked, 1):
            rrf[rel] = rrf.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
        for r_idx, rel in enumerate(dense_ranked, 1):
            rrf[rel] = rrf.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
        hybrid_ranked = [r for r, _ in sorted(rrf.items(), key=lambda x: (-x[1], x[0]))]

        rec = {
            "instance_id": iid,
            "repo": inst["repo"],
            "cold_repo_idx_ms": idx_ms if is_cold else None,
            "query_ms": round(q_ms, 2),
            "n_chunks": n_chunks_repo,
            "encoded_chunks": encoded_now,
            "dense": eval_ranks(dense_ranked[:10], inst["gt_files"]),
            "bm25_src": eval_ranks(bm25_ranked[:10], inst["gt_files"]),
            "bm25_plus_dense": eval_ranks(hybrid_ranked[:10], inst["gt_files"]),
        }
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if is_cold or idx % 25 == 0 or idx == len(instances):
            print(f"[{idx:03d}/407] {iid:30s} | ch={n_chunks_repo:5d}(+{encoded_now:4d}) | den={str(rec['dense']['rank']):4s} rrf={str(rec['bm25_plus_dense']['rank']):4s} | idx={idx_ms:7.0f}ms", flush=True)

    recs = [json.loads(l) for l in OUT_JSONL.read_text().splitlines() if l.strip()]
    n = len(recs)
    print(f"\n=== CodeRankEmbed Full-File (Verified OOD, n={n}) ===")
    for lbl, k in [("BM25 (src-only)", "bm25_src"), ("Dense CodeRank Full-File", "dense"), ("BM25 + CodeRank Full RRF", "bm25_plus_dense")]:
        print(f"  {lbl:30s}: A@1={100*sum(r[k]['f1'] for r in recs)/n:5.1f}% A@3={100*sum(r[k]['f3'] for r in recs)/n:5.1f}% A@5={100*sum(r[k]['f5'] for r in recs)/n:5.1f}% A@10={100*sum(r[k]['f10'] for r in recs)/n:5.1f}% MRR={sum(r[k]['mrr'] for r in recs)/n:.4f}")


if __name__ == "__main__":
    main()
