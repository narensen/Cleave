#!/usr/bin/env python3
"""
Back-to-back end-to-end timing of Full-Index vs Lazy-K30, Lazy-K20, Lazy-K10
on 4 representative repositories (django, xarray, tokio, vuejs) using SweRankEmbed-Small
AND CodeRankEmbed at identical FP16 bs=16 and clean thermal baseline.
"""
import gc, json, re, shutil, subprocess, time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CLEAVE_BIN = str(ROOT / "target" / "release" / "cleave")
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"

LANG_EXTS = {"python": (".py",), "rust": (".rs",), "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts")}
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

def is_test_rel(rel):
    low = rel.lower()
    return any(p in ("test", "tests", "__tests__", "spec", "specs") for p in low.split("/")) or Path(low).name.startswith("test_") or ".test." in low or ".spec." in low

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

def gpu_temp():
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0]) if out else -1

def pick_one_issue():
    sw = json.loads((DATA / "swebench_lite.json").read_text())
    picked = {}
    for r in sw:
        if r["repo"] in ("pydata/xarray", "django/django") and r["repo"] not in picked:
            picked[r["repo"]] = {
                "repo": r["repo"], "lang": "python", "rdir": SW_REPOS / ("pydata__xarray" if "xarray" in r["repo"] else "django_django"),
                "sha": r["base_commit"], "issue_text": r["problem_statement"], "query": build_query(r["problem_statement"]),
                "iid": r["instance_id"],
            }
    for fn, repo, lang, rdir in [
        ("rust__tokio-rs__tokio_dataset.jsonl", "tokio-rs/tokio", "rust", MS_REPOS / "tokio-rs__tokio"),
        ("ts__vuejs__core_dataset.jsonl", "vuejs/core", "ts", MS_REPOS / "vuejs__core"),
    ]:
        for line in (DATA / "multi_swe" / fn).read_text().splitlines():
            if not line.strip(): continue
            it = json.loads(line)
            issues = it.get("resolved_issues") or []
            txt = "\n\n".join(f"{x.get('title','')}\n{x.get('body','')}".strip() for x in issues if (x.get("title") or x.get("body"))).strip()
            sha = (it.get("base") or {}).get("sha")
            if txt and sha:
                picked[repo] = {
                    "repo": repo, "lang": lang, "rdir": rdir, "sha": sha,
                    "issue_text": txt, "query": build_query(txt), "iid": f"{it['org']}__{it['repo']}-{it['number']}",
                }
                break
    return [picked["pydata/xarray"], picked["vuejs/core"], picked["tokio-rs/tokio"], picked["django/django"]]

def main():
    targets = pick_one_issue()
    # Measure CPU cold build + locate cleanly once per target
    for t in targets:
        rdir = t["rdir"]
        subprocess.run(["git", "-C", str(rdir), "checkout", "-f", "--quiet", t["sha"]], check=True)
        for c in (rdir / ".cleave", rdir / ".flow"):
            if c.exists(): shutil.rmtree(c)
        t0 = time.perf_counter()
        subprocess.run([CLEAVE_BIN, "build", str(rdir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        t["cpu_build_ms"] = (time.perf_counter() - t0) * 1000.0
        tl0 = time.perf_counter()
        loc = subprocess.run([CLEAVE_BIN, "locate", str(rdir), t["query"], "--limit", "30", "--ablation", "bm25_ast", "--json"], capture_output=True, text=True)
        t["locate_ms"] = (time.perf_counter() - tl0) * 1000.0
        loc_data = json.loads(loc.stdout)
        exts = LANG_EXTS[t["lang"]]
        ls_out = subprocess.run(["git", "-C", str(rdir), "ls-files"], capture_output=True, text=True).stdout
        all_files = {}
        for rel in ls_out.splitlines():
            if not rel.endswith(exts) or is_test_rel(rel): continue
            if any(p in IGNORE_DIRS for p in rel.split("/")): continue
            fp = rdir / rel
            try:
                if fp.stat().st_size > 512 * 1024: continue
                all_files[rel] = chunk_file_texts_full(rel, fp.read_text(errors="replace"))
            except OSError:
                continue
        t["all_files"] = all_files
        t["top30"] = [x["path"] for x in loc_data if x["path"] in all_files][:30]
        shutil.rmtree(rdir / ".cleave", ignore_errors=True)

    for mname, mid in [("CodeRankEmbed", "nomic-ai/CodeRankEmbed"), ("SweRankEmbed-Small", "Salesforce/SweRankEmbed-Small")]:
        print(f"\n=== BACK-TO-BACK TIMINGS: {mname} (FP16 bs=16, init GPU temp={gpu_temp()}C) ===", flush=True)
        model = load_nomic_fp16(mid)
        for t in targets:
            # Wait briefly if hot so each repo starts at comparable thermal state
            while gpu_temp() >= 72:
                time.sleep(2)
            temp0 = gpu_temp()
            all_chunks = [ch for chs in t["all_files"].values() for ch in chs]
            q_str = [f"Represent this query for searching relevant code: {t['issue_text'][:1500]}"]

            def time_encode_and_query(chunks_list):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    _ = model.encode(chunks_list, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                    _ = model.encode(q_str, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) * 1000.0

            t_full = time_encode_and_query(all_chunks)
            c30 = [ch for r in t["top30"][:30] for ch in t["all_files"][r]]
            t_30 = time_encode_and_query(c30) + t["cpu_build_ms"] + t["locate_ms"]
            c20 = [ch for r in t["top30"][:20] for ch in t["all_files"][r]]
            t_20 = time_encode_and_query(c20) + t["cpu_build_ms"] + t["locate_ms"]
            c10 = [ch for r in t["top30"][:10] for ch in t["all_files"][r]]
            t_10 = time_encode_and_query(c10) + t["cpu_build_ms"] + t["locate_ms"]
            cpu_tot = t["cpu_build_ms"] + t["locate_ms"]

            print(f"  {t['repo']:16s} (T0={temp0}C, ch={len(all_chunks):4d} | c30={len(c30):3d}, c20={len(c20):3d}, c10={len(c10):3d}):")
            print(f"    CPU-only={cpu_tot:6.1f}ms | Full={t_full:7.1f}ms | Lazy-30={t_30:6.1f}ms ({t_full/t_30:4.2f}x) | Lazy-20={t_20:6.1f}ms ({t_full/t_20:4.2f}x) | Lazy-10={t_10:6.1f}ms ({t_full/t_10:4.2f}x)")
        del model
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
