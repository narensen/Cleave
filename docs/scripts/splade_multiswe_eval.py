#!/usr/bin/env python3
"""Learned Sparse Retrieval baseline (SPLADE: naver/splade-cocondenser-ensembledistil) Full-File <= 512KB on Multi-SWE-bench (n=150)."""
import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
OUT_JSONL = SCRATCH / "splade_fullfile_multiswe_results.jsonl"

LANG_EXTS = {
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}


def is_non_prod_rel(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
    )


def chunk_file_texts_full(rel: str, txt: str) -> list[str]:
    chunks = []
    for i in range(0, len(txt), 1600):
        seg = txt[i:i + 1600].strip()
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


def load_multiswe():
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
                for it in issues if (it.get("title") or it.get("body"))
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


def encode_splade_sparse(mod, tok, texts: list[str], batch_sz: int = 32) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return compact (nonzero_indices[int32], nonzero_weights[float16]) per text (length-sorted batches)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    out = [None] * len(texts)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(order), batch_sz):
            bidx = order[i:i + batch_sz]
            btxt = [texts[j] for j in bidx]
            enc = tok(btxt, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda", non_blocking=True)
            logits = mod(**enc).logits
            vec = torch.max(torch.log1p(torch.relu(logits)) * enc["attention_mask"].unsqueeze(-1), dim=1).values
            vec_np = vec.cpu().numpy().astype(np.float32)
            for row_i, orig_idx in enumerate(bidx):
                v = vec_np[row_i]
                nz = np.flatnonzero(v > 0.01).astype(np.int32)
                vals = v[nz].astype(np.float16)
                out[orig_idx] = (nz, vals)
    return out


def main():
    model_id = "naver/splade-cocondenser-ensembledistil"
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForMaskedLM.from_pretrained(model_id).cuda().half().eval()
    _ = encode_splade_sparse(mod, tok, ["def warm(): pass"] * 16, batch_sz=16)
    torch.cuda.synchronize()
    print("Loaded SPLADE on cuda:0", flush=True)

    instances = load_multiswe()
    blob_cache: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    cold_repo_times = {}

    for idx, inst in enumerate(instances, 1):
        rdir = inst["repo_dir"]
        subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", inst["base_commit"]], check=True)
        t_idx0 = time.perf_counter()
        to_embed_texts, to_embed_meta, file_keys = [], [], []
        n_chunks = 0
        for p in rdir.rglob("*"):
            if not p.is_file() or not p.name.endswith(inst["exts"]):
                continue
            rel = p.relative_to(rdir).as_posix()
            low = rel.lower()
            if ".flow/" in low or ".cleave/" in low or ".git/" in low or "node_modules/" in low or "/target/" in low or is_non_prod_rel(low):
                continue
            try:
                if p.stat().st_size > 512 * 1024:
                    continue
                txt = p.read_text(errors="ignore")
            except Exception:
                continue
            h = hashlib.sha1(txt.encode("utf-8", "ignore")).hexdigest()
            key = (rel, h)
            file_keys.append((rel, key))
            if key not in blob_cache:
                chs = chunk_file_texts_full(rel, txt)
                to_embed_meta.append((key, len(chs)))
                to_embed_texts.extend(chs)
                n_chunks += len(chs)
            else:
                n_chunks += len(blob_cache[key])

        is_cold = inst["repo"] not in cold_repo_times
        encoded_now = len(to_embed_texts)
        if to_embed_texts:
            sp_vecs = encode_splade_sparse(mod, tok, to_embed_texts, batch_sz=32)
            pos = 0
            for key, cnt in to_embed_meta:
                blob_cache[key] = sp_vecs[pos:pos + cnt]
                pos += cnt
        torch.cuda.synchronize()
        idx_ms = (time.perf_counter() - t_idx0) * 1000.0
        if is_cold:
            cold_repo_times[inst["repo"]] = round(idx_ms, 1)

        t_q0 = time.perf_counter()
        q_nz, q_vals = encode_splade_sparse(mod, tok, [inst["issue_text"][:1500]], batch_sz=1)[0]
        q_dict = {int(i): float(v) for i, v in zip(q_nz, q_vals)}
        scored = []
        for rel, key in file_keys:
            best = 0.0
            for c_nz, c_vals in blob_cache[key]:
                s = 0.0
                for ci, cv in zip(c_nz.tolist(), c_vals.tolist()):
                    if ci in q_dict:
                        s += cv * q_dict[ci]
                if s > best:
                    best = s
            if best > 0:
                scored.append((best, rel))
        scored.sort(key=lambda x: (-x[0], x[1]))
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        ranked = [r for _, r in scored[:10]]
        rec = {
            "instance_id": inst["instance_id"],
            "repo": inst["repo"],
            "lang": inst["lang"],
            "cold_repo_idx_ms": idx_ms if is_cold else None,
            "query_ms": round(q_ms, 2),
            "n_chunks": n_chunks,
            "encoded_chunks": encoded_now,
            "splade": eval_ranks(ranked, inst["gt_files"]),
        }
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if is_cold or idx % 25 == 0 or idx == len(instances):
            print(f"[{idx:03d}/{len(instances)}] {inst['instance_id']:28s} | splade={str(rec['splade']['rank']):4s} | idx={idx_ms:6.0f}ms q={q_ms:5.1f}ms", flush=True)

    recs = [json.loads(l) for l in OUT_JSONL.read_text().splitlines() if l.strip()]
    n = len(recs)
    a1 = 100 * sum(r["splade"]["f1"] for r in recs) / n
    a3 = 100 * sum(r["splade"]["f3"] for r in recs) / n
    a5 = 100 * sum(r["splade"]["f5"] for r in recs) / n
    a10 = 100 * sum(r["splade"]["f10"] for r in recs) / n
    mrr = sum(r["splade"]["mrr"] for r in recs) / n
    colds = [r["cold_repo_idx_ms"] for r in recs if r["cold_repo_idx_ms"] is not None]
    print(f"\n=== SPLADE Full-File (multiswe, n={n}): Acc@1={a1:.1f}% Acc@3={a3:.1f}% Acc@5={a5:.1f}% Acc@10={a10:.1f}% MRR={mrr:.4f} | Cold mean={sum(colds)/len(colds):.1f} ms ===")


if __name__ == "__main__":
    main()
