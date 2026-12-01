#!/usr/bin/env python3
"""
Pre-registered Lazy Top-30 Dense Reranking Evaluation (K=30, gate=(tau=2, delta=0.05)):
- Runs nomic-ai/CodeRankEmbed across all 857 issues (Lite 300 + OOD 407 + Multi-SWE 150)
- Runs Salesforce/SweRankEmbed-Small across 450 issues (Lite 300 + Multi-SWE 150)
- Caches chunk embeddings in memory by (rel, git_blob_sha) across commits in the same repo
- Measures cold Top-30 GPU encode time on the first commit of each repo (empty cache) + CPU build/locate time
- Saves ALL raw Top-30 per-file dense scores + exact cand_chunks & total_chunks per issue!
"""
import gc, json, os, re, shutil, subprocess, time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
CLEAVE_BIN = "/home/naren/projects/cleave/target/release/cleave"
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"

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

def chunk_file_texts_full(rel: str, txt: str) -> list[str]:
    chunks = []
    for i in range(0, len(txt), 1600):
        seg = txt[i:i + 1600].strip()
        if seg:
            chunks.append(f"File: {rel}\n{seg}")
    return chunks or [f"File: {rel}"]

def eval_ranks(ranked: list[str], gt_files: list[str]) -> dict:
    gt = set(gt_files)
    rank = next((idx for idx, rel in enumerate(ranked, 1) if rel in gt), None)
    return {
        "rank": rank,
        "f1": 1 if rank == 1 else 0,
        "f3": 1 if (rank is not None and rank <= 3) else 0,
        "f5": 1 if (rank is not None and rank <= 5) else 0,
        "f10": 1 if (rank is not None and rank <= 10) else 0,
        "mrr": (1.0 / rank) if (rank is not None and rank <= 10) else 0.0,
    }

def load_nomic_fp16(model_id: str):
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
    _ = model.encode(["def warm(): pass"] * 16, batch_size=16, show_progress_bar=False)
    torch.cuda.synchronize()
    return model

def load_all_tasks():
    tasks = []
    for sp, fname in [("swe_lite", "swebench_lite.json"), ("verified_ood", "swebench_verified_ood.json")]:
        for r in json.loads((SCRATCH / fname).read_text()):
            gt = extract_gt_files(r["patch"], LANG_EXTS["python"])
            if gt:
                tasks.append({
                    "instance_id": r["instance_id"], "split": sp, "lang": "python",
                    "repo": r["repo"], "repo_dir": resolve_repo(SW_REPOS, r["repo"]),
                    "commit": r["base_commit"], "gt_files": gt,
                    "issue_text": r["problem_statement"], "query": build_query(r["problem_statement"]),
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
                "gt_files": gt, "issue_text": txt, "query": build_query(txt),
            })
    return tasks

def run_model(model_name: str, model_id: str, tasks: list[dict], out_jsonl: Path):
    done = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text().splitlines():
            if l.strip(): done.add(json.loads(l)["instance_id"])
    todo_all = [t for t in tasks if t["instance_id"] not in done]
    print(f"\n=== {model_name}: {len(todo_all)}/{len(tasks)} todo -> {out_jsonl.name} ===", flush=True)
    if not todo_all:
        return

    model = load_nomic_fp16(model_id)
    by_repo = {}
    for t in todo_all: by_repo.setdefault(str(t["repo_dir"]), []).append(t)

    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)
        blob_cache = {}
        chunk_count_cache = {}
        is_first = True
        print(f"  [{model_name}] {rdir.name}: {len(rtasks)} issues", flush=True)

        for t in rtasks:
            subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", t["commit"]], check=True)
            t_b0 = time.perf_counter()
            subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            cpu_build_ms = (time.perf_counter() - t_b0) * 1000.0

            t_l0 = time.perf_counter()
            loc = subprocess.run(
                [CLEAVE_BIN, "locate", str(rdir), t["query"], "--limit", "30", "--ablation", "bm25_ast", "--json"],
                capture_output=True, text=True,
            )
            locate_ms = (time.perf_counter() - t_l0) * 1000.0
            loc_data = json.loads(loc.stdout) if loc.returncode == 0 and loc.stdout.strip() else []

            # Read git ls-tree for blob SHAs + total_chunks
            exts = LANG_EXTS[t["lang"]]
            ls_out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", t["commit"]], capture_output=True, text=True).stdout
            sha_map = {}
            total_chunks = 0
            for ent in ls_out.split("\0"):
                if not ent or "\t" not in ent: continue
                meta, rel = ent.split("\t", 1)
                if not rel.endswith(exts) or is_test_rel(rel): continue
                if any(part in IGNORE_DIRS for part in rel.split("/")): continue
                sha = meta.split()[2]
                sha_map[rel] = sha
                if (rel, sha) not in chunk_count_cache:
                    fp = rdir / rel
                    try:
                        if fp.stat().st_size > 512 * 1024:
                            chunk_count_cache[(rel, sha)] = 0
                            continue
                        txt = fp.read_text(errors="replace")
                        chunk_count_cache[(rel, sha)] = sum(1 for i in range(0, len(txt), 1600) if txt[i:i + 1600].strip()) or 1
                    except OSError:
                        chunk_count_cache[(rel, sha)] = 0
                total_chunks += chunk_count_cache[(rel, sha)]

            top30 = [x["path"] for x in loc_data if sha_map.get(x.get("path"))]
            cand_chunks = sum(chunk_count_cache[(rel, sha_map[rel])] for rel in top30)

            # Encode missing blobs among top30
            to_embed_texts, to_embed_meta = [], []
            for rel in top30:
                key = (rel, sha_map[rel])
                if key not in blob_cache:
                    try:
                        txt = (rdir / rel).read_text(errors="replace")
                        chunks = chunk_file_texts_full(rel, txt)
                        to_embed_meta.append((key, len(chunks)))
                        to_embed_texts.extend(chunks)
                    except OSError:
                        blob_cache[key] = np.empty((0, 768), dtype=np.float32)

            torch.cuda.synchronize()
            t_g0 = time.perf_counter()
            if to_embed_texts:
                with torch.inference_mode():
                    embs = model.encode(
                        to_embed_texts, batch_size=16, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True,
                    ).astype(np.float32)
                pos = 0
                for key, cnt in to_embed_meta:
                    blob_cache[key] = embs[pos:pos + cnt]
                    pos += cnt
            torch.cuda.synchronize()
            gpu_enc_ms = (time.perf_counter() - t_g0) * 1000.0

            t_q0 = time.perf_counter()
            with torch.inference_mode():
                qv = model.encode(
                    [f"Represent this query for searching relevant code: {t['issue_text'][:1500]}"],
                    normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True,
                )[0].astype(np.float32)
            scored = []
            for rel in top30:
                mat = blob_cache.get((rel, sha_map[rel]))
                if mat is not None and len(mat):
                    scored.append((float(np.max(mat @ qv)), rel))
            scored.sort(key=lambda x: (-x[0], x[1]))
            torch.cuda.synchronize()
            query_ms = (time.perf_counter() - t_q0) * 1000.0

            dense_ranked = [r for _, r in scored]
            raw_scores = {r: round(s, 6) for s, r in scored}

            # Also RRF between +AST BM25F top-30 and dense top-30
            rrf = {}
            for r_idx, rel in enumerate(top30, 1): rrf[rel] = rrf.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
            for r_idx, rel in enumerate(dense_ranked, 1): rrf[rel] = rrf.get(rel, 0.0) + 1.0 / (60.0 + r_idx)
            rrf_ranked = [r for r, _ in sorted(rrf.items(), key=lambda x: (-x[1], x[0]))]

            rec = {
                "instance_id": t["instance_id"], "split": t["split"], "lang": t["lang"], "repo": t["repo"],
                "is_cold_repo": is_first,
                "cpu_build_ms": round(cpu_build_ms, 2), "locate_ms": round(locate_ms, 2),
                "gpu_enc_ms": round(gpu_enc_ms, 2), "query_ms": round(query_ms, 2),
                "cand_chunks": cand_chunks, "total_chunks": total_chunks,
                "encoded_now": len(to_embed_texts),
                "rerank": eval_ranks(dense_ranked[:10], t["gt_files"]),
                "rerank_rrf": eval_ranks(rrf_ranked[:10], t["gt_files"]),
                "top30_scores": raw_scores,
            }
            is_first = False
            with out_jsonl.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)

    del model
    gc.collect()
    torch.cuda.empty_cache()

def main():
    all_tasks = load_all_tasks()
    sw_ms_tasks = [t for t in all_tasks if t["split"] in ("swe_lite", "multiswe")]
    run_model("SweRankEmbed-Small", "Salesforce/SweRankEmbed-Small", sw_ms_tasks, SCRATCH / "lazy_top30_swerank.jsonl")
    run_model("CodeRankEmbed", "nomic-ai/CodeRankEmbed", all_tasks, SCRATCH / "lazy_top30_coderank.jsonl")

if __name__ == "__main__":
    main()
