#!/usr/bin/env python3
"""Run SweRankEmbed-Small on the 407 SWE-bench Verified issues.

Settings match the earlier runs on Lite and Multi-SWE-bench: half precision, batch size 16, windows of 1,600 characters
prefixed with "File: <path>", 512 tokens at most, first 1,500 characters of the issue as the query, best window per file.

    python3 collect/swerank_verified.py --logs logs --check 6    # first: compare with the Lite logs
    python3 collect/swerank_verified.py --logs logs              # then: the 407 issues

It can be stopped at any time (Ctrl+C) and started again with the same command: finished issues are skipped.
Repositories are only read, never checked out. Nothing in the logs folder is changed. Results go to --out:

    swerank_full_verified.jsonl            full index, same fields as swerank_full_lite.jsonl
    swerank_scores_cleave_verified.jsonl   Cleave's candidates, same fields as swerank_scores_cleave.jsonl
    swerank_scores_bm25_verified.jsonl     BM25's candidates, same fields as swerank_scores_bm25.jsonl

The last two have been added to the ends of swerank_scores_cleave.jsonl and swerank_scores_bm25.jsonl in the logs.

Two fields differ on purpose. The candidates come from the logs and share the full index's vectors, so the build, search and
encoding times of the two-stage pipeline are null here and is_cold_repo is false. The cold-start table does not use Verified.
"""
import argparse, json, math, re, subprocess, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

MODEL = "Salesforce/SweRankEmbed-Small"
PREFIX = "Represent this query for searching relevant code: "
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "when", "what",
    "which", "will", "would", "could", "should", "into", "been", "were", "are",
    "not", "but", "does", "doesn", "did", "can", "use", "using", "used", "also",
    "more", "some", "only", "there", "their", "they", "then", "than", "here",
    "like", "just", "make", "need", "want", "issue", "problem", "error", "code",
    "file", "line", "following", "example", "expected", "actual", "version",
}


# ---- the same helpers as collect/swerank_full_lite.py ------------------------------------------------------------
def is_non_prod_rel(low):
    return (low.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/"))
            or any(s in low for s in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/packages/", "/vendor/", "/third_party/"))
            or low.rsplit("/", 1)[-1].startswith("test_"))


def build_query(text):
    code_like, other, seen = [], [], set()
    for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
        tl = t.lower()
        if tl in STOPWORDS or tl in seen: continue
        seen.add(tl)
        (code_like if ("_" in t) or any(c.isupper() for c in t[1:]) else other).append(t)
    kept = (code_like + other)[:20]
    return " ".join(kept) if kept else text[:180]


def windows(rel, txt):
    segs = (txt[i:i + 1600].strip() for i in range(0, len(txt), 1600))
    return [f"File: {rel}\n{s}" for s in segs if s] or [f"File: {rel}"]


def bm25(files, query, cache):
    terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2))
    docs, df = [], Counter()
    for rel, sha, txt in files:
        if (rel, sha) not in cache:
            toks = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", rel + " " + txt)]
            cache[rel, sha] = (Counter(toks), len(toks))
        tf, dl = cache[rel, sha]
        if not dl: continue
        docs.append((rel, tf, dl)); df.update(q for q in terms if q in tf)
    if not terms or not docs: return []
    n, avg, scored = len(docs), sum(d[2] for d in docs) / len(docs), []
    for rel, tf, dl in docs:
        s = 0.0
        for q in terms:
            f = tf.get(q, 0)
            if f: s += math.log((n - df[q] + 0.5) / (df[q] + 0.5) + 1.0) * (f * 2.2) / (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / avg))
        if s > 0: scored.append((s, rel))
    return [r for _, r in sorted(scored, key=lambda x: (-x[0], x[1]))[:50]]


def result(ranked, gold):
    k = next((i for i, p in enumerate(ranked[:10], 1) if p in gold), None)
    return {"rank": k, **{f"f{n}": int(k is not None and k <= n) for n in (1, 3, 5, 10)}, "mrr": 1.0 / k if k else 0.0}


def rrf(a, b):
    s = {}
    for lst in (a, b):
        for i, r in enumerate(lst, 1): s[r] = s.get(r, 0.0) + 1.0 / (60.0 + i)
    return [r for r, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))]


# ---- data --------------------------------------------------------------------------------------------------------
def rows(path):
    """Read a log. A half-written last line, left by a stop, is dropped from the file."""
    out, good = [], []
    if not path.exists(): return out
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        try: out.append(json.loads(line)); good.append(line)
        except json.JSONDecodeError: print(f"Dropping a half-written line in {path.name}")
    return out


def repair(path):
    if path.exists():
        text = "".join(json.dumps(r) + "\n" for r in rows(path))
        if text != path.read_text(): tmp = path.with_suffix(".tmp"); tmp.write_text(text); tmp.replace(path)


def load_issues(logs, split):
    local = logs / ("swebench_verified_ood.json" if split == "verified_ood" else "swebench_lite.json")
    if local.exists(): data = json.loads(local.read_text())
    else:
        from datasets import load_dataset
        data = load_dataset("SWE-bench/SWE-bench_" + ("Verified" if split == "verified_ood" else "Lite"), split="test")
    return {r["instance_id"]: r for r in data}


def git(repo, *args, **kw):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, **kw).stdout


def find_repo(base, name, sha):
    hit = next((base / name.replace("/", s) for s in ("__", "_") if (base / name.replace("/", s)).exists()), None)
    if hit is None:
        hit = base / name.replace("/", "__"); base.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {name} ...", flush=True)
        subprocess.run(["git", "clone", "-q", "--no-checkout", f"https://github.com/{name}.git", str(hit)], check=True)
    if subprocess.run(["git", "-C", str(hit), "cat-file", "-e", sha + "^{commit}"], capture_output=True).returncode:
        git(hit, "fetch", "-q", "origin", sha)
    return hit


def read_blobs(repo, blobs):
    buf = git(repo, "cat-file", "--batch", input="".join(s + "\n" for _, s in blobs).encode()); pos, out = 0, {}
    for rel, sha in blobs:
        nl = buf.index(b"\n", pos); size = int(buf[pos:nl].rsplit(b" ", 1)[-1]); out[rel, sha] = buf[nl + 1:nl + 1 + size]; pos = nl + size + 2
    return out


# ---- model -------------------------------------------------------------------------------------------------------
class Encoder:
    def __init__(self, device, builtin):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch, self.cuda = torch, device == "cuda"
        if self.cuda and not torch.cuda.is_available(): sys.exit("PyTorch cannot see the GPU. Check nvidia-smi and the PyTorch install.")
        if builtin:   # same weights, first-token pooling, model code from the transformers package
            from sentence_transformers import models
            enc = models.Transformer(MODEL, max_seq_length=512, model_args={"add_pooling_layer": False})
            m = SentenceTransformer(modules=[enc, models.Pooling(768, pooling_mode="cls")], device=device)
        else: m = SentenceTransformer(MODEL, trust_remote_code=True, device=device)
        m = m.half() if self.cuda else m.float()
        for sub in m.modules():   # needed by newer transformers versions, as in the earlier runs
            if sub.__class__.__name__ == "NomicBertModel" and hasattr(sub, "emb_ln") and not hasattr(sub, "get_extended_attention_mask"):
                def ext(mask, shape, device=None, dtype=None, _s=sub):
                    dt = _s.emb_ln.weight.dtype; e = (mask[:, None, :, :] if mask.dim() == 3 else mask[:, None, None, :]).to(dtype=dt)
                    return (1.0 - e) * torch.finfo(dt).min
                sub.get_extended_attention_mask = ext
        m.max_seq_length = 512; self.m = m
        self(["def warm(): pass"] * 16)
        print(f"{MODEL} on {m.device}, {next(m.parameters()).dtype}, batch size 16", flush=True)

    def __call__(self, texts):
        with self.torch.inference_mode():
            v = self.m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        if self.cuda: self.torch.cuda.synchronize()
        return v


class Cache:
    """Vectors of the files seen in one repository, by path and blob."""
    def __init__(self, enc): self.enc, self.v = enc, {}

    def add(self, items):
        todo = {k: windows(k[0], t) for k, t in items.items() if k not in self.v}
        texts = [w for ws in todo.values() for w in ws]
        if texts:
            e = self.enc(texts); p = 0
            for k, ws in todo.items(): self.v[k] = e[p:p + len(ws)]; p += len(ws)
        return len(texts)


def run_issue(issue, repo, cache, toks, cleave, bm25_row, total_chunks):
    """Full index first, timed like the earlier runs, then the two candidate lists."""
    gold, sha = set(cleave["gt_files"]), issue["base_commit"]
    t0 = time.perf_counter()
    tree = {}
    for e in git(repo, "ls-tree", "-r", "-z", sha).decode("utf-8", "replace").split("\0"):
        if "\t" in e:
            meta, rel = e.split("\t", 1)
            if rel.endswith(".py"): tree[rel] = meta.split()[2]
    keep = [(r, s) for r, s in tree.items() if not is_non_prod_rel(r.lower()) and ".flow/" not in r.lower() and ".cleave/" not in r.lower()]
    raw = read_blobs(repo, keep)
    files = [(r, s, raw[r, s].decode("utf-8", errors="ignore")) for r, s in keep if len(raw[r, s]) <= 512 * 1024]
    encoded = cache.add({(r, s): t for r, s, t in files})
    idx_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    q = cache.enc([PREFIX + issue["problem_statement"][:1500]])[0]
    top = lambda key: float(np.max(cache.v[key] @ q))
    dense = [r for _, r in sorted(((top((r, s)), r) for r, s, _ in files), key=lambda x: (-x[0], x[1]))[:50]]
    q_ms = (time.perf_counter() - t0) * 1000
    lex = bm25(files, build_query(issue["problem_statement"]), toks)
    full = {"instance_id": issue["instance_id"], "repo": issue["repo"], "cold_repo_idx_ms": idx_ms, "query_ms": round(q_ms, 2),
            "n_chunks": sum(len(cache.v[r, s]) for r, s, _ in files), "encoded_chunks": encoded,
            "dense": result(dense, gold), "bm25_src": result(lex, gold), "bm25_plus_dense": result(rrf(lex, dense), gold)}

    # BM25's candidates: text decoded as in the full index
    b = [(r, s) for r, s, _ in bm25_row["top30"]]; extra = [k for k in b if k not in cache.v]
    if extra: cache.add({k: v.decode("utf-8", errors="ignore") for k, v in read_blobs(repo, extra).items()})
    by_bm25 = {"instance_id": issue["instance_id"], "split": cleave["split"], "top30_scores": {r: round(top((r, s)), 6) for r, s in b}}

    # Cleave's candidates: the earlier run read these from the working tree, so bad bytes and line ends are handled its way
    c = [(r, tree[r]) for r, _ in cleave["top30"] if r in tree]; got = read_blobs(repo, c) if c else {}; keys, new = {}, {}
    for r, s in c:
        body = got[r, s]; same = body.decode("utf-8", errors="ignore"); tree_text = body.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        keys[r] = (r, s) if same == tree_text else (r, s, "worktree"); new[keys[r]] = tree_text
    n_new = cache.add(new); scores = {r: round(top(k), 6) for r, k in keys.items()}
    order = sorted(scores, key=lambda r: (-top(keys[r]), r)); mine = [r for r, _ in c]
    by_cleave = {"instance_id": issue["instance_id"], "split": cleave["split"], "lang": "python", "repo": issue["repo"], "is_cold_repo": False,
                 "cpu_build_ms": None, "locate_ms": None, "gpu_enc_ms": None, "query_ms": round(q_ms, 2),
                 "cand_chunks": sum(len(cache.v[k]) for k in keys.values()), "total_chunks": total_chunks, "encoded_now": n_new,
                 "rerank": result(order, gold), "rerank_rrf": result(rrf(mine, order), gold), "top30_scores": {r: scores[r] for r in order}}
    return full, by_cleave, by_bm25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, type=Path, help="the replay/logs folder of the Cleave repository")
    ap.add_argument("--repos", type=Path, default=Path.home() / ".cache/swebench_repos", help="clones, as <owner>__<name>; missing ones are cloned")
    ap.add_argument("--out", type=Path, default=Path("swerank-verified-logs"))
    ap.add_argument("--check", type=int, default=0, metavar="N", help="rerun N Lite issues and compare them with the logs, then stop")
    ap.add_argument("--only", default="", help="only this repository, such as psf/requests")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many issues")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--builtin-model-code", action="store_true", help="use the model code inside transformers 5 instead of the code from Hugging Face")
    a = ap.parse_args(); L = a.logs
    by_id = lambda name: {r["instance_id"]: r for r in rows(L / name)}
    cleave, lexical, coderank = by_id("cleave_top30.jsonl"), by_id("bm25_top30.jsonl"), by_id("coderank_scores_cleave.jsonl")
    split = "swe_lite" if a.check else "verified_ood"
    ids = [i for i, r in cleave.items() if r["split"] == split]
    if not ids: sys.exit(f"No {split} issues in {L / 'cleave_top30.jsonl'}. Is --logs the replay/logs folder?")
    issues = load_issues(L, split); missing = [i for i in ids if i not in issues]
    if missing: sys.exit(f"{len(missing)} issues are not in the benchmark file, such as {missing[0]}.")
    todo = sorted((issues[i] for i in ids if a.only in ("", issues[i]["repo"])), key=lambda r: (r["repo"], r["instance_id"]))
    if a.check:
        small = {}
        for r in todo: small.setdefault(r["repo"], []).append(r)
        size = {n: coderank[v[0]["instance_id"]]["total_chunks"] for n, v in small.items()}
        todo = [r for n in sorted(small, key=size.get) for r in small[n][:2]][:a.check]   # smallest repositories first
    enc = Encoder(a.device, a.builtin_model_code)

    if a.check:
        full_log, score_log, bm_log = by_id("swerank_full_lite.jsonl"), by_id("swerank_scores_cleave.jsonl"), by_id("swerank_scores_bm25.jsonl")
        worst, ranks, prev, cache, toks = 0.0, 0, None, None, None
        for r in todo:
            if r["repo"] != prev: cache, toks, prev = Cache(enc), {}, r["repo"]
            i = r["instance_id"]; f, c, b = run_issue(r, find_repo(a.repos, r["repo"], r["base_commit"]), cache, toks, cleave[i], lexical[i], coderank[i]["total_chunks"])
            gap = max([abs(v - old[k]) for new, old in ((c["top30_scores"], score_log[i]["top30_scores"]), (b["top30_scores"], bm_log[i]["top30_scores"])) for k, v in new.items() if k in old] or [9.0])
            ok = all(f[k]["rank"] == full_log[i][k]["rank"] for k in ("dense", "bm25_src", "bm25_plus_dense")) and f["n_chunks"] == full_log[i]["n_chunks"]
            worst, ranks = max(worst, gap), ranks + ok
            print(f"{i:28s} largest score difference {gap:.4f}, ranks and chunk count {'match' if ok else 'DIFFER'}", flush=True)
        good = worst < 0.02 and ranks == len(todo)
        print(f"\n{'OK: this setup reproduces the logs.' if good else 'STOP: this setup does not reproduce the logs, so do not start the full run yet.'} Largest score difference {worst:.4f}, ranks match on {ranks} of {len(todo)}.")
        sys.exit(0 if good else 1)

    a.out.mkdir(parents=True, exist_ok=True)
    out = [a.out / n for n in ("swerank_full_verified.jsonl", "swerank_scores_cleave_verified.jsonl", "swerank_scores_bm25_verified.jsonl")]
    for p in out: repair(p)
    done = [{r["instance_id"] for r in rows(p)} for p in out]; cold = {r["repo"] for r in rows(out[0])}
    left = [r for r in todo if not all(r["instance_id"] in d for d in done)]; left = left[:a.limit] if a.limit else left
    print(f"{len(todo) - len(left)} of {len(todo)} issues done or skipped, {len(left)} to run. Results: {a.out.resolve()}", flush=True)
    prev, cache, toks, t0 = None, None, None, time.time()
    for n, r in enumerate(left, 1):
        if r["repo"] != prev: cache, toks, prev = Cache(enc), {}, r["repo"]
        i = r["instance_id"]; recs = run_issue(r, find_repo(a.repos, r["repo"], r["base_commit"]), cache, toks, cleave[i], lexical[i], coderank[i]["total_chunks"])
        if r["repo"] in cold: recs[0]["cold_repo_idx_ms"] = None
        cold.add(r["repo"])
        for p, d, rec in zip(out, done, recs):
            if i in d: continue
            with p.open("a") as f: f.write(json.dumps(rec) + "\n")
        print(f"[{n}/{len(left)}] {i:32s} new chunks {recs[0]['encoded_chunks']:5d}, first right file at {recs[0]['dense']['rank']}, {(time.time() - t0) / 60:.0f} min", flush=True)
    total = [rows(p) for p in out]
    print("\nIssues in the three files:", ", ".join(str(len(x)) for x in total))
    if len(total[0]) == len(ids): print(f"All done. Full index MRR {np.mean([r['dense']['mrr'] for r in total[0]]):.4f}, Cleave's top 30 reranked {np.mean([r['rerank']['mrr'] for r in total[1]]):.4f}.")


if __name__ == "__main__":
    main()
