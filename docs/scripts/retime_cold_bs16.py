#!/usr/bin/env python3
"""
Clean bs=16 cold-indexing benchmark (no swap/contention) for:
1. Salesforce/SweRankEmbed-Small on the 12 SWE-bench Lite repos
2. nomic-ai/CodeRankEmbed on the 10 Multi-SWE-bench repos
Reports both total cold_idx_ms (git read + tokenize/encode) and pure gpu_encode_ms.
"""
import gc, json, re, subprocess, time
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
SW_REPOS = Path.home() / ".cache/swebench_repos"
MS_REPOS = Path.home() / ".cache/multiswe_repos"
LANG_EXTS = {"ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"), "rust": (".rs",), "go": (".go",)}

import sys
sys.path.insert(0, str(SCRATCH))
from swerank_lite_eval import read_commit_files, chunk_file_texts_full, resolve_repo

def is_non_prod_ms(low_rel: str) -> bool:
    name = low_rel.rsplit("/", 1)[-1]
    return (
        low_rel.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
        or any(seg in low_rel for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
    )

def read_ms_chunks(rdir: Path, sha: str, exts: tuple[str, ...]) -> list[str]:
    out = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", "-z", sha], capture_output=True, text=True).stdout
    blobs = []
    for ent in out.split("\0"):
        if not ent or "\t" not in ent:
            continue
        meta, rel = ent.split("\t", 1)
        if not rel.endswith(exts):
            continue
        low = rel.lower()
        if ".flow/" in low or ".cleave/" in low or ".git/" in low or "node_modules/" in low or "/target/" in low or is_non_prod_ms(low):
            continue
        blobs.append((rel, meta.split()[2]))
    inp = "".join(f"{bsha}\n" for _, bsha in blobs).encode()
    buf = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True).stdout
    pos, chunks = 0, []
    for rel, _ in blobs:
        nl = buf.find(b"\n", pos)
        hdr = buf[pos:nl].decode()
        pos = nl + 1
        sz = int(hdr.rsplit(" ", 1)[-1])
        raw = buf[pos:pos + sz]
        pos += sz + 1
        if sz > 512 * 1024:
            continue
        txt = raw.decode("utf-8", errors="ignore")
        chunks.extend(chunk_file_texts_full(rel, txt))
    return chunks

def load_nomic_fp16(model_id: str):
    m = SentenceTransformer(model_id, trust_remote_code=True, device="cuda").half()
    for sub in m.modules():
        if sub.__class__.__name__ == "NomicBertModel" and not hasattr(sub, "get_extended_attention_mask"):
            def _ext(attention_mask, input_shape, device=None, dtype=None, _sub=sub):
                dt = _sub.emb_ln.weight.dtype
                ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
                return (1.0 - ext.to(dtype=dt)) * torch.finfo(dt).min
            sub.get_extended_attention_mask = _ext
    m.max_seq_length = 512
    _ = m.encode(["def warm(): pass"] * 16, batch_size=16, show_progress_bar=False)
    torch.cuda.synchronize()
    return m

def main():
    # 1. SweRankEmbed-Small on 12 Lite cold repos (first commit per repo)
    lite_rows = json.loads((SCRATCH / "swebench_lite.json").read_text())
    first_lite = {}
    for r in lite_rows:
        if r["repo"] not in first_lite:
            first_lite[r["repo"]] = (r["instance_id"], resolve_repo(r["repo"]), r["base_commit"])

    print("=== 1. CLEAN SweRankEmbed-Small bs=16 COLD REPO TIMES (12 Lite Repos) ===", flush=True)
    m_sr = load_nomic_fp16("Salesforce/SweRankEmbed-Small")
    sr_out = {}
    for rp in sorted(first_lite):
        iid, rdir, sha = first_lite[rp]
        t0 = time.perf_counter()
        files = read_commit_files(rdir, sha)
        chunks = [c for rel, _, txt in files for c in chunk_file_texts_full(rel, txt)]
        t1 = time.perf_counter()
        with torch.inference_mode():
            _ = m_sr.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        git_ms = (t1 - t0) * 1000.0
        enc_ms = (t2 - t1) * 1000.0
        tot_ms = (t2 - t0) * 1000.0
        sr_out[rp] = {"chunks": len(chunks), "git_ms": round(git_ms, 1), "enc_ms": round(enc_ms, 1), "total_ms": round(tot_ms, 1)}
        print(f"  {rp:28s}: ch={len(chunks):5d} | git={git_ms:6.1f}ms | gpu_enc={enc_ms:8.1f}ms | total={tot_ms:8.1f}ms ({tot_ms/len(chunks):.2f} ms/ch)", flush=True)

    del m_sr
    gc.collect()
    torch.cuda.empty_cache()

    # 2. CodeRankEmbed bs=16 on 10 Multi-SWE cold repos (first commit per repo)
    first_ms = {}
    for ds_path in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        exts = LANG_EXTS[lang]
        for line in ds_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rp = f"{item['org']}/{item['repo']}"
            sha = (item.get("base") or {}).get("sha")
            if rp not in first_ms and sha:
                first_ms[rp] = (MS_REPOS / f"{item['org']}__{item['repo']}", sha, exts)

    print("\n=== 2. CLEAN CodeRankEmbed bs=16 COLD REPO TIMES (10 Multi-SWE Repos) ===", flush=True)
    m_cr = load_nomic_fp16("nomic-ai/CodeRankEmbed")
    cr_out = {}
    for rp in sorted(first_ms):
        rdir, sha, exts = first_ms[rp]
        t0 = time.perf_counter()
        chunks = read_ms_chunks(rdir, sha, exts)
        t1 = time.perf_counter()
        with torch.inference_mode():
            _ = m_cr.encode(chunks, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        git_ms = (t1 - t0) * 1000.0
        enc_ms = (t2 - t1) * 1000.0
        tot_ms = (t2 - t0) * 1000.0
        cr_out[rp] = {"chunks": len(chunks), "git_ms": round(git_ms, 1), "enc_ms": round(enc_ms, 1), "total_ms": round(tot_ms, 1)}
        print(f"  {rp:28s}: ch={len(chunks):5d} | git={git_ms:6.1f}ms | gpu_enc={enc_ms:8.1f}ms | total={tot_ms:8.1f}ms ({tot_ms/len(chunks):.2f} ms/ch)", flush=True)

    (SCRATCH / "clean_cold_bs16_retimes.json").write_text(json.dumps({"swerank_lite": sr_out, "coderank_multiswe": cr_out}, indent=2))
    print("\nSaved clean_cold_bs16_retimes.json", flush=True)

if __name__ == "__main__":
    main()
