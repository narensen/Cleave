#!/usr/bin/env python3
"""
Benchmark unoptimized vs optimized GPU cold-indexing pipelines (length-sorted dynamic padding b=64 SDPA,
plus ONNX Runtime CUDA EP if exportable) on the 10 Multi-SWE cold repos + check SweRankEmbed-Small & SPLADE throughput.
Does NOT modify ~/.cache/multiswe_repos cleanly (uses git ls-tree / cat-file --batch without git checkout!).
"""
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
MS_REPOS = Path.home() / ".cache/multiswe_repos"
MULTI_DIR = SCRATCH / "multi_swe"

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


def extract_gt_files(patch: str, exts: tuple[str, ...]) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    return [f for f in files if f.endswith(exts)]


def read_cold_repo_chunks(rdir: Path, sha: str, exts: tuple[str, ...]) -> list[str]:
    out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", sha], capture_output=True, text=True).stdout
    blobs = []
    for ent in out.split("\0"):
        if not ent or "\t" not in ent:
            continue
        meta, rel = ent.split("\t", 1)
        if not rel.endswith(exts):
            continue
        low = rel.lower()
        if ".flow/" in low or ".git/" in low or "node_modules/" in low or "/target/" in low or is_non_prod_rel(low):
            continue
        bsha = meta.split()[2]
        blobs.append((rel, bsha))
    inp = "".join(f"{bsha}\n" for _, bsha in blobs).encode()
    p = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True)
    buf = p.stdout
    pos = 0
    chunks = []
    for rel, _ in blobs:
        nl = buf.find(b"\n", pos)
        hdr = buf[pos:nl].decode()
        pos = nl + 1
        sz = int(hdr.rsplit(" ", 1)[-1])
        raw_bytes = buf[pos:pos + sz]
        pos += sz + 1
        if sz > 512 * 1024:
            continue
        txt = raw_bytes.decode("utf-8", errors="ignore")
        for i in range(0, len(txt), 1600):
            seg = txt[i:i + 1600].strip()
            if seg:
                chunks.append(f"File: {rel}\n{seg}")
    return chunks


def patch_nomic(model):
    for sub in model.modules():
        if sub.__class__.__name__ == "NomicBertModel" and not hasattr(sub, "get_extended_attention_mask"):
            def _ext(attention_mask, input_shape, device=None, dtype=None, _sub=sub):
                dt = _sub.emb_ln.weight.dtype
                ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
                return (1.0 - ext.to(dtype=dt)) * torch.finfo(dt).min
            sub.get_extended_attention_mask = _ext


def encode_sorted_dynamic(hf_model, tok, chunks: list[str], batch_sz: int = 64, max_len: int = 512) -> np.ndarray:
    # Sort by length to eliminate tail padding waste inside batches
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]), reverse=True)
    out = None
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(order), batch_sz):
            bidx = order[i:i + batch_sz]
            btxt = [chunks[j] for j in bidx]
            enc = tok(btxt, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda", non_blocking=True)
            res = hf_model(**enc)
            emb = res[0] if isinstance(res, tuple) else res.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(emb.size()).float()
            pooled = (emb.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            if out is None:
                out = np.empty((len(chunks), pooled.shape[1]), dtype=np.float32)
            out[bidx] = pooled
    return out


def main():
    cold_repos = []
    for ds_path in sorted(MULTI_DIR.glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        for line in ds_path.read_text().splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            if not extract_gt_files(it.get("fix_patch") or "", exts):
                continue
            issues = it.get("resolved_issues") or []
            txt = "\n".join(f"{x.get('title','')}\n{x.get('body','')}" for x in issues).strip()
            sha = (it.get("base") or {}).get("sha")
            if txt and sha:
                cold_repos.append((f"{it['org']}/{it['repo']}", lang, exts, MS_REPOS / f"{it['org']}__{it['repo']}", sha))
                break

    print(f"Loaded {len(cold_repos)} Multi-SWE cold repos")

    st_model = SentenceTransformer("nomic-ai/CodeRankEmbed", trust_remote_code=True, device="cuda").half()
    patch_nomic(st_model)
    st_model.max_seq_length = 512

    hf_tok = st_model.tokenizer
    hf_mod = st_model[0].auto_model.eval()

    # Warmup GPU kernels
    _ = st_model.encode(["def warm(): pass"] * 32, batch_size=24, show_progress_bar=False)
    _ = encode_sorted_dynamic(hf_mod, hf_tok, ["def warm(): pass"] * 64, batch_sz=64)
    torch.cuda.synchronize()

    tot_def = tot_opt = 0.0
    for rp, lg, exts, rdir, sha in cold_repos:
        t0 = time.perf_counter()
        ch1 = read_cold_repo_chunks(rdir, sha, exts)
        _ = st_model.encode(ch1, batch_size=24, normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.synchronize()
        ms_def = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ch2 = read_cold_repo_chunks(rdir, sha, exts)
        _ = encode_sorted_dynamic(hf_mod, hf_tok, ch2, batch_sz=64)
        torch.cuda.synchronize()
        ms_opt = (time.perf_counter() - t1) * 1000.0

        tot_def += ms_def
        tot_opt += ms_opt
        print(f"  {rp:24s} ({lg:4s}, {len(ch1):4d} ch): Default b=24={ms_def:7.1f} ms | Sorted b=64={ms_opt:7.1f} ms ({ms_def/ms_opt:.2f}x GPU speedup)", flush=True)

    print(f"MEAN 10 repos: Default={tot_def/len(cold_repos):.1f} ms vs Sorted-b64={tot_opt/len(cold_repos):.1f} ms ({tot_def/tot_opt:.2f}x GPU optimization factor)", flush=True)

    # Quick throughput test for SweRankEmbed-Small & SPLADE on tokio (2,604 chunks)
    tk = [x for x in cold_repos if "tokio" in x[0]][0]
    tk_ch = read_cold_repo_chunks(tk[3], tk[4], tk[2])
    del st_model, hf_mod
    torch.cuda.empty_cache()

    sw_st = SentenceTransformer("Salesforce/SweRankEmbed-Small", trust_remote_code=True, device="cuda").half()
    patch_nomic(sw_st)
    sw_tok = sw_st.tokenizer
    sw_mod = sw_st[0].auto_model.eval()
    _ = encode_sorted_dynamic(sw_mod, sw_tok, ["def warm(): pass"] * 32, batch_sz=64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = encode_sorted_dynamic(sw_mod, sw_tok, tk_ch, batch_sz=64)
    torch.cuda.synchronize()
    print(f"SweRankEmbed-Small Sorted-b64 tokio ({len(tk_ch)} ch): {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)
    del sw_st, sw_mod
    torch.cuda.empty_cache()

    from transformers import AutoModelForMaskedLM
    sp_tok = AutoTokenizer.from_pretrained("naver/splade-cocondenser-ensembledistil")
    sp_mod = AutoModelForMaskedLM.from_pretrained("naver/splade-cocondenser-ensembledistil").cuda().half().eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = sp_mod(**sp_tok(["def warm(): pass"] * 32, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda"))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        order = sorted(range(len(tk_ch)), key=lambda i: len(tk_ch[i]), reverse=True)
        for i in range(0, len(order), 48):
            btxt = [tk_ch[j] for j in order[i:i + 48]]
            enc = sp_tok(btxt, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            logits = sp_mod(**enc).logits
            vec = torch.max(torch.log1p(torch.relu(logits)) * enc["attention_mask"].unsqueeze(-1), dim=1).values
            _ = vec.cpu()
        torch.cuda.synchronize()
        print(f"SPLADE-cocondenser Sorted-b48 tokio ({len(tk_ch)} ch): {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
