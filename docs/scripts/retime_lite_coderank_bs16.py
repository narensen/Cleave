#!/usr/bin/env python3
"""Clean bs=16 cold-indexing re-time for nomic-ai/CodeRankEmbed across the 12 SWE-bench Lite repos."""
import json, math, random, time
from pathlib import Path
import numpy as np
import torch

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
import sys
sys.path.insert(0, str(SCRATCH))
from swerank_lite_eval import read_commit_files, chunk_file_texts_full, resolve_repo
from retime_cold_bs16 import load_nomic_fp16

CPU_LITE = {
    "astropy/astropy": 2530.0, "django/django": 3232.3, "matplotlib/matplotlib": 1534.9,
    "mwaskom/seaborn": 367.8, "pallets/flask": 105.1, "psf/requests": 198.2,
    "pydata/xarray": 537.9, "pylint-dev/pylint": 594.1, "pytest-dev/pytest": 588.8,
    "scikit-learn/scikit-learn": 1334.2, "sphinx-doc/sphinx": 982.5, "sympy/sympy": 3505.9,
}

def boot_geomean_ci(ratios, B=10000, seed=42):
    lrs = [math.log(r) for r in ratios]
    g = math.exp(sum(lrs)/len(lrs))
    rng = random.Random(seed)
    n = len(lrs)
    boots = sorted(math.exp(sum(lrs[rng.randrange(n)] for _ in range(n))/n) for _ in range(B))
    return g, boots[int(0.025*B)], boots[int(0.975*B)]

def main():
    lite_rows = json.loads((SCRATCH / "swebench_lite.json").read_text())
    first_lite = {}
    for r in lite_rows:
        if r["repo"] not in first_lite:
            first_lite[r["repo"]] = (r["instance_id"], resolve_repo(r["repo"]), r["base_commit"])

    print("=== CLEAN CodeRankEmbed bs=16 COLD REPO TIMES (12 SWE-Lite Repos) ===", flush=True)
    m_cr = load_nomic_fp16("nomic-ai/CodeRankEmbed")
    out, ratios, xs, ys = {}, [], [], []
    for rp in sorted(first_lite):
        iid, rdir, sha = first_lite[rp]
        t0 = time.perf_counter()
        files = read_commit_files(rdir, sha)
        chunks = [c for rel, _, txt in files for c in chunk_file_texts_full(rel, txt)]
        t1 = time.perf_counter()
        with torch.inference_mode():
            _ = m_cr.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        git_ms = (t1 - t0) * 1000.0
        enc_ms = (t2 - t1) * 1000.0
        tot_ms = (t2 - t0) * 1000.0
        rat = tot_ms / CPU_LITE[rp]
        ratios.append(rat); xs.append(len(chunks)); ys.append(tot_ms)
        out[rp] = {"chunks": len(chunks), "git_ms": round(git_ms, 1), "enc_ms": round(enc_ms, 1), "total_ms": round(tot_ms, 1)}
        print(f"  {rp:28s}: ch={len(chunks):5d} | git={git_ms:5.1f}ms | gpu_enc={enc_ms:8.1f}ms | total={tot_ms:8.1f}ms | ratio={rat:5.2f}x ({tot_ms/len(chunks):.2f} ms/ch)", flush=True)

    gm, lo, hi = boot_geomean_ci(ratios)
    sl, ic = np.polyfit(np.array(xs, float), np.array(ys, float), 1)
    r2 = np.corrcoef(xs, ys)[0, 1]**2
    print(f"\n  Mean CPU={sum(CPU_LITE.values())/12:.1f}ms | Mean GPU={sum(ys)/12:.1f}ms | geomean={gm:.2f}x (95%CI [{lo:.2f}x, {hi:.2f}x]) | min={min(ratios):.2f}x max={max(ratios):.2f}x")
    print(f"  OLS GPU_ms = {ic:.1f} + {sl:.2f}*N_chunks (R^2={r2:.5f}, ~{1000.0/sl:.1f} chunks/s)")
    (SCRATCH / "clean_lite_coderank_bs16.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
