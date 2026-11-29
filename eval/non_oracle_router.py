#!/usr/bin/env python3
"""
Zero-oracle query-time router across all 857 issues (Python, TS, Rust, Go).

Matches issue text tokens strictly against repository-wide AST symbols and production
file stems (zero knowledge of ground-truth patch/files), evaluates Precision/Recall/F1
for detecting the 109 (12.7%) Identifier-Absent prose-only tail, and simulates hybrid
routing (CPU Cleave by default, dense neural fallback only on low-anchor queries).
"""
import argparse
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
CACHE_JSONL = DATA_DIR / "non_oracle_anchors_857.jsonl"

GENERIC_NAMES = {
    "main", "init", "__init__", "setup", "test", "tests", "args", "kwargs",
    "self", "cls", "this", "props", "state", "value", "values", "data",
    "item", "items", "name", "names", "type", "types", "list", "dict",
    "error", "errors", "options", "config", "default", "index", "result",
    "results", "output", "input", "render", "update", "create", "delete",
    "parse", "format", "check", "valid", "match", "clone", "copy", "from",
    "into", "with", "none", "true", "false", "null", "undefined", "string",
    "number", "boolean", "core", "utils", "util", "helper", "helpers",
    "common", "base", "model", "models", "view", "views", "node", "nodes",
    "file", "files", "path", "line", "lines", "info", "warn", "debug",
    "read", "write", "open", "close", "load", "save", "find", "search",
    "filter", "sort", "clean", "clear", "reset", "start", "stop", "next",
}

LANG_EXTS = {
    "python": (".py",),
    "ts": (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts"),
    "rust": (".rs",),
    "go": (".go",),
}

PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)|^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=", re.M)
RS_DEF_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|type|const|static|mod|macro_rules!)\s+([A-Za-z_][A-Za-z0-9_]*)")
GO_DEF_RE = re.compile(r"\bfunc\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)|\btype\s+([A-Za-z_][A-Za-z0-9_]*)\b")
TS_DEF_RE = re.compile(r"(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)|^\s*(?:public|private|protected|async|static|\s)*([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", re.M)


def fast_extract_symbols(code: str, lang: str) -> set[str]:
    out = set()
    if lang == "python":
        for m in PY_DEF_RE.finditer(code):
            s = m.group(1) or m.group(2)
            if s and len(s) >= 4 and s.lower() not in GENERIC_NAMES:
                out.add(s.lower())
    elif lang == "rust":
        for m in RS_DEF_RE.finditer(code):
            s = m.group(1)
            if len(s) >= 4 and s.lower() not in GENERIC_NAMES:
                out.add(s.lower())
    elif lang == "go":
        for m in GO_DEF_RE.finditer(code):
            s = m.group(1) or m.group(2)
            if s and len(s) >= 4 and s.lower() not in GENERIC_NAMES:
                out.add(s.lower())
    elif lang == "ts":
        for m in TS_DEF_RE.finditer(code):
            s = m.group(1) or m.group(2)
            if s and s not in {"if", "for", "while", "switch", "catch", "return"} and len(s) >= 4 and s.lower() not in GENERIC_NAMES:
                out.add(s.lower())
    return out


def is_non_prod(rel: str) -> bool:
    low = rel.lower()
    name = low.rsplit("/", 1)[-1]
    return (
        low.startswith(("tests/", "test/", "testing/", "doc/", "docs/", "examples/", "scripts/", "bench/"))
        or any(seg in low for seg in ("/tests/", "/test/", "/testing/", "/doc/", "/docs/", "/examples/", "/vendor/", "/third_party/", "/node_modules/"))
        or name.startswith("test_")
        or name.endswith(("_test.go", "_test.rs", ".spec.ts", ".test.ts", ".spec.js", ".test.js"))
    )


def compute_anchor_table(raw_dir: Path, repo_cache: Path) -> list[dict]:
    t0 = time.perf_counter()
    sw_lite = {x["instance_id"]: x for x in json.loads((raw_dir / "swebench_lite.json").read_text())}
    vo_data = {x["instance_id"]: x for x in json.loads((raw_dir / "swebench_verified_ood.json").read_text())}
    ms_meta = {}
    for ds_path in sorted((raw_dir / "multi_swe").glob("*.jsonl")):
        if "mui__material-ui" in ds_path.name:
            continue
        lang = ds_path.name.split("__")[0]
        for l in ds_path.read_text().splitlines():
            if not l.strip():
                continue
            item = json.loads(l)
            iid = f"{item['org']}__{item['repo']}-{item['number']}"
            issues = item.get("resolved_issues") or []
            issue_text = "\n\n".join(f"{it.get('title','')}\n{it.get('body','')}".strip() for it in issues if it.get("title") or it.get("body")).strip()
            ms_meta[iid] = {
                "repo": f"{item['org']}/{item['repo']}",
                "lang": lang,
                "base_commit": (item.get("base") or {}).get("sha", ""),
                "problem_statement": issue_text,
            }

    def resolve_repo(split: str, repo: str) -> Path:
        if split == "multiswe":
            return repo_cache / "multiswe_repos" / repo.replace("/", "__")
        for sep in ("_", "__"):
            c = repo_cache / "swebench_repos" / repo.replace("/", sep)
            if c.exists():
                return c
        raise FileNotFoundError(repo)

    id_split = {r["instance_id"]: r for r in map(json.loads, (DATA_DIR / "id_split_857.jsonl").read_text().splitlines()) if r}
    blob_cache: dict[tuple[str, str], set[str]] = {}
    commit_cache: dict[tuple[str, str], tuple[set[str], Counter]] = {}

    def get_commit_vocab(rdir: Path, commit: str, lang: str) -> tuple[set[str], Counter]:
        ck = (str(rdir), commit)
        if ck in commit_cache:
            return commit_cache[ck]
        exts = LANG_EXTS[lang]
        ls = subprocess.run(["git", "-C", str(rdir), "ls-tree", "-r", commit], capture_output=True, text=True, check=True)
        to_fetch, file_blobs, fnames = [], [], set()
        for line in ls.stdout.splitlines():
            tab = line.find("\t")
            if tab < 0:
                continue
            meta_s, path = line[:tab], line[tab + 1:]
            if not path.endswith(exts) or is_non_prod(path):
                continue
            sha = meta_s.split()[-1]
            base = path.rsplit("/", 1)[-1]
            fnames.add(base.lower())
            stem = base.rsplit(".", 1)[0]
            if len(stem) >= 4 and stem.lower() not in GENERIC_NAMES:
                fnames.add(stem.lower())
            file_blobs.append(sha)
            if (lang, sha) not in blob_cache:
                to_fetch.append(sha)

        if to_fetch:
            inp = "".join(f"{s}\n" for s in set(to_fetch)).encode()
            proc = subprocess.run(["git", "-C", str(rdir), "cat-file", "--batch"], input=inp, capture_output=True)
            buf, pos, n = proc.stdout, 0, len(proc.stdout)
            while pos < n:
                nl = buf.find(b"\n", pos)
                if nl < 0:
                    break
                hdr = buf[pos:nl].decode("ascii", errors="replace").split()
                pos = nl + 1
                if len(hdr) < 3 or hdr[1] != "blob":
                    continue
                bsha, sz = hdr[0], int(hdr[2])
                body = buf[pos:pos + sz].decode("utf-8", errors="replace")
                pos += sz + 1
                blob_cache[(lang, bsha)] = fast_extract_symbols(body, lang)

        df_syms: Counter = Counter()
        for sha in file_blobs:
            for sym in blob_cache.get((lang, sha), ()):
                df_syms[sym] += 1
        commit_cache[ck] = (fnames, df_syms)
        return fnames, df_syms

    rows = []
    for iid, meta in sorted(id_split.items()):
        split, repo, lang = meta["split"], meta["repo"], meta["lang"]
        raw = sw_lite[iid] if split == "swe_lite" else (vo_data[iid] if split == "verified_ood" else ms_meta[iid])
        rdir = resolve_repo(split, repo)
        fnames, df_syms = get_commit_vocab(rdir, raw["base_commit"], lang)
        txt = raw["problem_statement"]
        low = txt.lower()
        words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", low))
        orig_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", txt)
        code_shaped = {w.lower() for w in orig_words if ("_" in w or any(c.isupper() for c in w[1:])) and len(w) >= 4}
        backticked = {t.lower() for b in re.findall(r"`([^`]{3,60})`", txt) for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", b)}

        fn_hits = {f for f in fnames if (f in words) or ("." in f and re.search(r"(?<![A-Za-z0-9_])" + re.escape(f) + r"(?![A-Za-z0-9_])", low))}
        sym_all = words & set(df_syms.keys())
        sym_df5 = {s for s in sym_all if df_syms[s] <= 5}
        sym_df10 = {s for s in sym_all if df_syms[s] <= 10}
        code_repo_hits = ((code_shaped | backticked) & set(df_syms.keys())) | fn_hits

        rows.append({
            "instance_id": iid,
            "split": split,
            "lang": lang,
            "id_present": bool(meta["id_present"]),
            "n_code_repo": len(code_repo_hits),
            "n_df5": len(sym_df5 | fn_hits),
            "n_df10": len(sym_df10 | fn_hits),
            "n_all": len(sym_all | fn_hits),
        })
    print(f"Computed zero-oracle repo anchor table for {len(rows)} issues in {time.perf_counter()-t0:.1f}s")
    return rows


def load_jsonl_map(fn: str) -> dict[str, dict]:
    return {
        r["instance_id"]: r
        for r in (json.loads(l) for l in (DATA_DIR / fn).read_text().splitlines() if l.strip())
    }


def main():
    ap = argparse.ArgumentParser(description="Non-oracle query router evaluation across 857 issues")
    ap.add_argument("--recompute", action="store_true", help="Recompute repo anchor counts from raw datasets + git cache")
    ap.add_argument("--raw-dir", default="", help="Path containing raw swebench_lite.json / verified_ood / multi_swe")
    ap.add_argument("--repo-cache", default=os.environ.get("REPO_CACHE_DIR", str(Path.home() / ".cache")))
    args = ap.parse_args()

    if args.recompute or not CACHE_JSONL.exists():
        raw_dir = Path(args.raw_dir) if args.raw_dir else DATA_DIR
        rows = compute_anchor_table(raw_dir, Path(args.repo_cache))
        CACHE_JSONL.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    else:
        rows = [json.loads(l) for l in CACHE_JSONL.read_text().splitlines() if l.strip()]

    n_all = len(rows)
    n_abs = sum(1 for r in rows if not r["id_present"])
    print(f"Loaded {n_all} zero-oracle anchor rows (ID-Absent tail = {n_abs}/{n_all} = {100*n_abs/n_all:.1f}%)\n")

    # 1. Precision / Recall / F1 across thresholds for predicting ID-Absent
    print("=== 1. Detection of Identifier-Absent Prose-Only Tail (No Gold File Leakage) ===")
    for feat in ("n_code_repo", "n_df5", "n_df10", "n_all"):
        print(f"\n[Feature: `{feat} <= tau`]")
        for tau in (0, 1, 2, 3):
            tp = sum(1 for r in rows if (not r["id_present"]) and r[feat] <= tau)
            fp = sum(1 for r in rows if r["id_present"] and r[feat] <= tau)
            fn = sum(1 for r in rows if (not r["id_present"]) and r[feat] > tau)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            routed = tp + fp
            print(f"  tau={tau}: routed={routed:3d}/{n_all} ({100*routed/n_all:4.1f}%) | Precision={100*prec:5.1f}% | Recall={100*rec:5.1f}% | F1={100*f1:5.1f}%")

    # 2. Simulated Hybrid Routing on SWE-bench Lite (n=300) and Multi-SWE-bench (n=150)
    sw_clv = load_jsonl_map("swebench_300_results.jsonl")
    sw_cr4 = load_jsonl_map("coderank_swebench_results.jsonl")
    sw_cr_full = load_jsonl_map("coderank_fullfile_swebench_results.jsonl")
    sw_qw4 = load_jsonl_map("qwen3_swebench_results.jsonl")
    sw_jn4 = load_jsonl_map("dense_swebench_results.jsonl")

    ms_clv = load_jsonl_map("multiswe_results.jsonl")
    ms_cr4 = load_jsonl_map("coderank_multiswe_results.jsonl")
    ms_jn4 = load_jsonl_map("dense_multiswe_results.jsonl")

    def sim_eval(items: list[dict], cpu_fn, dense_fn, fallback_label: str, feat: str, taus: tuple[int, ...]):
        n = len(items)
        base_cpu = [cpu_fn(r) for r in items]
        base_gpu = [dense_fn(r) for r in items]
        fmt = lambda arr: f"Acc@1={100*sum(x['f1'] for x in arr)/n:5.1f}% | Acc@5={100*sum(x['f5'] for x in arr)/n:5.1f}% | MRR={sum(x['mrr'] for x in arr)/n:.4f}"
        print(f"  Always CPU Cleave          : {fmt(base_cpu)} (GPU routed =   0.0%)")
        print(f"  Always {fallback_label:20s}: {fmt(base_gpu)} (GPU routed = 100.0%)")
        for tau in taus:
            routed_n = sum(1 for r in items if r[feat] <= tau)
            hyb = [dense_fn(r) if r[feat] <= tau else cpu_fn(r) for r in items]
            print(f"  Router ({feat}<={tau})        : {fmt(hyb)} (GPU routed = {100*routed_n/n:5.1f}% [{routed_n:2d}/{n}])")

    sw_rows = [r for r in rows if r["split"] == "swe_lite"]
    ms_rows = [r for r in rows if r["split"] == "multiswe"]

    print("\n=== 2. Simulated Zero-Oracle Hybrid Routing: SWE-bench Lite (n=300) ===")
    print("\n[Fallback: CodeRankEmbed Full-File (<=512KB), feat=n_code_repo]")
    sim_eval(sw_rows, lambda r: sw_clv[r["instance_id"]]["arms"]["full"], lambda r: sw_cr_full[r["instance_id"]]["dense"], "CodeRank Full-File", "n_code_repo", (0, 1, 2))
    print("\n[Fallback: BM25 + CodeRank Full-File RRF, feat=n_code_repo]")
    sim_eval(sw_rows, lambda r: sw_clv[r["instance_id"]]["arms"]["no_trigram"], lambda r: sw_cr_full[r["instance_id"]]["bm25_plus_dense"], "BM25+CodeRank Full", "n_code_repo", (0, 1, 2))
    print("\n[Fallback: Qwen3-0.6B (6.4K), feat=n_code_repo]")
    sim_eval(sw_rows, lambda r: sw_clv[r["instance_id"]]["arms"]["no_trigram"], lambda r: sw_qw4[r["instance_id"]]["dense"], "Qwen3-0.6B (6.4K)", "n_code_repo", (0, 1, 2))
    print("\n[Fallback: jina-code (6.4K), feat=n_code_repo]")
    sim_eval(sw_rows, lambda r: sw_clv[r["instance_id"]]["arms"]["no_trigram"], lambda r: sw_jn4[r["instance_id"]]["dense"], "jina-code (6.4K)", "n_code_repo", (0, 1, 2))

    print("\n=== 3. Simulated Zero-Oracle Hybrid Routing: Multi-SWE-bench (n=150) ===")
    print("\n[Fallback: BM25 + CodeRank RRF, feat=n_code_repo]")
    sim_eval(ms_rows, lambda r: ms_clv[r["instance_id"]]["arms"]["bm25_ast"], lambda r: ms_cr4[r["instance_id"]]["bm25_plus_dense"], "BM25+CodeRank RRF", "n_code_repo", (0, 1, 2))
    print("\n[Fallback: Dense CodeRankEmbed, feat=n_code_repo]")
    sim_eval(ms_rows, lambda r: ms_clv[r["instance_id"]]["arms"]["bm25_ast"], lambda r: ms_cr4[r["instance_id"]]["dense"], "Dense CodeRankEmbed", "n_code_repo", (0, 1, 2))
    print("\n[Fallback: BM25 + jina-code RRF, feat=n_code_repo]")
    sim_eval(ms_rows, lambda r: ms_clv[r["instance_id"]]["arms"]["bm25_ast"], lambda r: ms_jn4[r["instance_id"]]["bm25_plus_dense"], "BM25+jina RRF", "n_code_repo", (0, 1, 2))


if __name__ == "__main__":
    main()
