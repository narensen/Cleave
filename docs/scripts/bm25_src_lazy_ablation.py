#!/usr/bin/env python3
"""
Priority 3: bm25_src Top-30 (and K=10/20/30) Lazy Dense Reranking Ablation.
Tests whether AST+BM25F (bm25_ast) actually matters as the candidate generator inside
the Lazy Top-K pipeline vs naive source BM25 (bm25_src), for CodeRankEmbed (N=857)
and SweRankEmbed-Small (N=450), caching chunk embeddings by (rel, git_blob_sha).
"""
import gc, json, math, re, subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "docs" / "logs"
DATA = ROOT / "data"
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = DATA / "multi_swe"

LANG_EXTS = {"python": (".py",), "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"), "rust": (".rs",), "go": (".go",)}
IGNORE_DIRS = {".git", ".cleave", ".flow", "node_modules", "target", "dist", "build", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", "vendor"}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}

def build_query(ps):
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

def extract_gt_files(patch, exts):
    files = list(dict.fromkeys(m.group(1).strip() for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M) if m.group(1).strip() != "/dev/null"))
    return [f for f in files if f.endswith(exts)]

def resolve_repo(base, repo):
    for sep in ("__", "_"):
        c = base / repo.replace("/", sep)
        if c.exists(): return c
    raise FileNotFoundError(repo)

def is_non_prod_rel(low_rel):
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_") or low_rel.endswith("_test.go") or ".test." in low_rel or ".spec." in low_rel
    )

def chunk_file_texts_full(rel, txt):
    chunks = [f"File: {rel}\n{txt[i:i+1600].strip()}" for i in range(0, len(txt), 1600) if txt[i:i+1600].strip()]
    return chunks or [f"File: {rel}"]

def load_nomic_fp16(model_id):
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
        for r in json.loads((DATA / fname).read_text()):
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

def precompute_bm25src_top30(tasks, out_path):
    done = {}
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["instance_id"]] = r
    todo = [t for t in tasks if t["instance_id"] not in done]
    if not todo:
        return done
    by_repo = {}
    for t in todo: by_repo.setdefault(str(t["repo_dir"]), []).append(t)
    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        tok_cache = {}
        print(f"[bm25_src Top30 CPU] {rdir.name}: {len(rtasks)}", flush=True)
        for t in rtasks:
            exts = LANG_EXTS[t["lang"]]
            ls_out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", t["commit"]], capture_output=True, text=True).stdout
            docs, df, total_ch = [], Counter(), 0
            q_terms = list(dict.fromkeys(x.lower() for x in re.findall(r"[A-Za-z0-9_]+", t["query"]) if len(x) >= 2))
            sha_map = {}
            blob_reqs = []
            for ent in ls_out.split("\0"):
                if not ent or "\t" not in ent: continue
                meta, rel = ent.split("\t", 1)
                if not rel.endswith(exts) or is_non_prod_rel(rel.lower()): continue
                if any(p in IGNORE_DIRS for p in rel.split("/")): continue
                sha = meta.split()[2]
                sha_map[rel] = sha
                key = (rel, sha)
                if key not in tok_cache:
                    blob_reqs.append((rel, sha))
            if blob_reqs:
                # Batch read via git cat-file --batch
                inp = "".join(f"{sha}\n" for _, sha in blob_reqs).encode()
                p = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True)
                raw = p.stdout
                pos = 0
                for rel, sha in blob_reqs:
                    nl = raw.find(b"\n", pos)
                    hdr = raw[pos:nl].decode()
                    sz = int(hdr.split()[2])
                    body = raw[nl+1:nl+1+sz]
                    pos = nl + 1 + sz + 1
                    if sz > 512 * 1024:
                        tok_cache[(rel, sha)] = (None, 0, 0)
                        continue
                    txt = body.decode("utf-8", errors="ignore")
                    toks = [x.lower() for x in re.findall(r"[A-Za-z0-9_]+", rel + " " + txt)]
                    ch = sum(1 for i in range(0, len(txt), 1600) if txt[i:i+1600].strip()) or 1
                    tok_cache[(rel, sha)] = (Counter(toks), len(toks), ch) if toks else (None, 0, ch)

            for rel, sha in sha_map.items():
                tf, dl, ch = tok_cache[(rel, sha)]
                total_ch += ch
                if tf is not None:
                    docs.append((rel, sha, tf, dl, ch))
                    for qt in q_terms:
                        if qt in tf: df[qt] += 1
            n_docs = max(1, len(docs))
            avgdl = sum(d[3] for d in docs) / n_docs if docs else 1.0
            k1, b = 1.2, 0.75
            scored = []
            for rel, sha, tf, dl, ch in docs:
                s = 0.0
                for qt in q_terms:
                    f = tf.get(qt, 0)
                    if f:
                        idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                        s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                if s > 0: scored.append((s, rel, sha, ch))
            scored.sort(key=lambda x: (-x[0], x[1]))
            top30 = [[r, sh, ch] for _, r, sh, ch in scored[:30]]
            rec = {"instance_id": t["instance_id"], "split": t["split"], "total_chunks": max(1, total_ch), "top30": top30}
            done[t["instance_id"]] = rec
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
    return done

def eval_lazy_bm25src(mname, mid, tasks, bm25_cands, out_jsonl):
    done = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text().splitlines():
            if l.strip(): done.add(json.loads(l)["instance_id"])
    todo = [t for t in tasks if t["instance_id"] not in done]
    print(f"\n=== {mname} bm25_src Top-30: {len(todo)}/{len(tasks)} todo ===", flush=True)
    if not todo: return
    model = load_nomic_fp16(mid)
    by_repo = {}
    for t in todo: by_repo.setdefault(str(t["repo_dir"]), []).append(t)
    for rdir_str, rtasks in sorted(by_repo.items()):
        rdir = Path(rdir_str)
        blob_cache = {}
        print(f"  [{mname}] {rdir.name}: {len(rtasks)}", flush=True)
        for t in rtasks:
            top30 = bm25_cands[t["instance_id"]]["top30"]
            to_embed_texts, to_embed_meta = [], []
            missing_shas = [(r, sh) for r, sh, _ in top30 if (r, sh) not in blob_cache]
            if missing_shas:
                inp = "".join(f"{sh}\n" for _, sh in missing_shas).encode()
                p = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True)
                raw = p.stdout
                pos = 0
                for rel, sh in missing_shas:
                    nl = raw.find(b"\n", pos)
                    sz = int(raw[pos:nl].decode().split()[2])
                    body = raw[nl+1:nl+1+sz]
                    pos = nl + 1 + sz + 1
                    txt = body.decode("utf-8", errors="ignore")
                    chs = chunk_file_texts_full(rel, txt)
                    to_embed_meta.append(((rel, sh), len(chs)))
                    to_embed_texts.extend(chs)
            if to_embed_texts:
                with torch.inference_mode():
                    embs = model.encode(to_embed_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
                pos = 0
                for key, cnt in to_embed_meta:
                    blob_cache[key] = embs[pos:pos+cnt]
                    pos += cnt
            with torch.inference_mode():
                qv = model.encode([f"Represent this query for searching relevant code: {t['issue_text'][:1500]}"], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)[0].astype(np.float32)
            scores = {}
            for rel, sh, _ in top30:
                mat = blob_cache.get((rel, sh))
                if mat is not None and len(mat):
                    scores[rel] = round(float(np.max(mat @ qv)), 6)
            rec = {"instance_id": t["instance_id"], "split": t["split"], "top30_scores": scores}
            with out_jsonl.open("a") as f:
                f.write(json.dumps(rec) + "\n")
    del model; gc.collect(); torch.cuda.empty_cache()

def main():
    all_tasks = load_all_tasks()
    cands = precompute_bm25src_top30(all_tasks, LOGS / "bm25src_top30_cands_857.jsonl")
    sw_ms = [t for t in all_tasks if t["split"] in ("swe_lite", "multiswe")]
    eval_lazy_bm25src("SweRankEmbed-Small", "Salesforce/SweRankEmbed-Small", sw_ms, cands, LOGS / "lazy_bm25src_swerank.jsonl")
    eval_lazy_bm25src("CodeRankEmbed", "nomic-ai/CodeRankEmbed", all_tasks, cands, LOGS / "lazy_bm25src_coderank.jsonl")

    # Summary comparison: bm25_src Top-K vs bm25_ast Top-K
    gt_map = {t["instance_id"]: set(t["gt_files"]) for t in all_tasks}
    ast_ord = {r["instance_id"]: r for r in [json.loads(l) for l in (LOGS / "top30_ordered_chunks_857.jsonl").read_text().splitlines() if l.strip()]}
    for mname, src_p, ast_p in [
        ("SweRankEmbed-Small", LOGS / "lazy_bm25src_swerank.jsonl", LOGS / "lazy_top30_swerank.jsonl"),
        ("CodeRankEmbed", LOGS / "lazy_bm25src_coderank.jsonl", LOGS / "lazy_top30_coderank.jsonl"),
    ]:
        s_map = {r["instance_id"]: r for r in [json.loads(l) for l in src_p.read_text().splitlines() if l.strip()]}
        a_map = {r["instance_id"]: r for r in [json.loads(l) for l in ast_p.read_text().splitlines() if l.strip()]}
        print(f"\n=== ABLATION SUMMARY: {mname} (N={len(a_map)}) ===")
        for sp in (["swe_lite", "multiswe", "ALL"] if len(a_map) == 450 else ["swe_lite", "verified_ood", "multiswe", "ALL"]):
            ids = [i for i in a_map if sp == "ALL" or a_map[i]["split"] == sp]
            n = len(ids)
            for K in (10, 20, 30):
                # bm25_src
                src_rec, src_a1, src_a5, src_mrr, src_ch = [], [], [], [], []
                ast_rec, ast_a1, ast_a5, ast_mrr, ast_ch = [], [], [], [], []
                for i in ids:
                    gt = gt_map[i]
                    sc_t = cands[i]["top30"][:K]
                    sc_sc = s_map[i]["top30_scores"]
                    src_rec.append(1 if any(r in gt for r, _, _ in sc_t) else 0)
                    src_rk_l = sorted([r for r, _, _ in sc_t if r in sc_sc], key=lambda r: (-sc_sc[r], r))
                    rk_s = next((idx for idx, r in enumerate(src_rk_l[:10], 1) if r in gt), None)
                    src_a1.append(1 if rk_s == 1 else 0)
                    src_a5.append(1 if (rk_s is not None and rk_s <= 5) else 0)
                    src_mrr.append((1.0 / rk_s) if rk_s is not None else 0.0)
                    src_ch.append(sum(c for _, _, c in sc_t) / cands[i]["total_chunks"])

                    ac_t = [x for x in ast_ord[i]["top30"] if x[0] in a_map[i]["top30_scores"]][:K]
                    ac_sc = a_map[i]["top30_scores"]
                    ast_rec.append(1 if any(r in gt for r, _ in ac_t) else 0)
                    ast_rk_l = sorted([r for r, _ in ac_t], key=lambda r: (-ac_sc[r], r))
                    rk_a = next((idx for idx, r in enumerate(ast_rk_l[:10], 1) if r in gt), None)
                    ast_a1.append(1 if rk_a == 1 else 0)
                    ast_a5.append(1 if (rk_a is not None and rk_a <= 5) else 0)
                    ast_mrr.append((1.0 / rk_a) if rk_a is not None else 0.0)
                    ast_ch.append(sum(c for _, c in ac_t) / a_map[i]["total_chunks"])
                print(f"  [{sp:12s} K={K:2d}] bm25_src: rec={100*sum(src_rec)/n:5.1f}% ch={100*sum(src_ch)/n:4.1f}% A1/A5/MRR={100*sum(src_a1)/n:4.1f}/{100*sum(src_a5)/n:4.1f}/{sum(src_mrr)/n:.4f} | bm25_ast: rec={100*sum(ast_rec)/n:5.1f}% ch={100*sum(ast_ch)/n:4.1f}% A1/A5/MRR={100*sum(ast_a1)/n:4.1f}/{100*sum(ast_a5)/n:4.1f}/{sum(ast_mrr)/n:.4f}")

if __name__ == "__main__":
    main()
