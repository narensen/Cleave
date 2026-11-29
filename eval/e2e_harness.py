#!/usr/bin/env python3
"""Sanitized, repo-size & language stratified E2E SWE-bench + Multi-SWE-bench evaluation harness.

Implements all 4 peer-review design locks:
  1. Stratified by Repo Size & Language (Large Python, Small/Med Python, Polyglot Rust/Go).
  2. Language-aware ablation defaults (--ablation auto => no_trigram on Python, bm25_ast on non-Python).
  3. Controlled MCP Schema Arm (Slim vs. Verbose) on a paired subset.
  4. Sanitized single-commit workspace (zero future commits/reflogs/branches) + Docker test verification
     + 10,000-resample paired bootstrap CIs & exact two-sided McNemar p-values.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

SCRATCH = Path(__file__).resolve().parent.parent / "data"
CTX_BIN = Path("os.environ.get("CONTEXT_BENCH_BIN", "context_bench")")
CLEAVE_BIN_BIN = Path("os.environ.get("CLEAVE_BIN", str(Path(__file__).resolve().parent.parent / "target/release/cleave"))")
SWE_LITE = SCRATCH / "swebench_lite.json"
SWE_CACHE = Path(os.environ.get("REPO_CACHE_DIR", str(Path.home() / ".cache"))) / "swebench_repos"
MSWE_CACHE = Path(os.environ.get("REPO_CACHE_DIR", str(Path.home() / ".cache"))) / "multiswe_repos"
SUITE_PATH = SCRATCH / "e2e_stratified_60.json"

SRC_EXTS = (".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx")

# Target stratified counts (total = 60 across 3 strata)
STRATA_QUOTAS = [
    # Large Python (N=20, 1,500-3,000+ files)
    ("large_python", "swe", "django/django", 12),
    ("large_python", "swe", "sympy/sympy", 8),
    # Small / Medium Python (N=20, 50-1,000 files)
    ("small_med_python", "swe", "pallets/flask", 3),
    ("small_med_python", "swe", "psf/requests", 3),
    ("small_med_python", "swe", "pytest-dev/pytest", 6),
    ("small_med_python", "swe", "matplotlib/matplotlib", 4),
    ("small_med_python", "swe", "scikit-learn/scikit-learn", 4),
    # Polyglot Rust / Go (N=20, non-empty f2p_tests + test_patch)
    ("polyglot", "rust", "BurntSushi/ripgrep", 5),
    ("polyglot", "rust", "sharkdp/fd", 5),
    ("polyglot", "rust", "sharkdp/bat", 4),
    ("polyglot", "go", "cli/cli", 6),
]

# Pre-existing local SWE-bench images that should NOT be pruned by cleanup
KEEP_LOCAL_IMAGES = {
    "swebench/sweb.eval.x86_64.pallets_1776_flask-4045:latest",
    "swebench/sweb.eval.x86_64.pallets_1776_flask-4992:latest",
    "swebench/sweb.eval.x86_64.pallets_1776_flask-5063:latest",
    "swebench/sweb.eval.x86_64.psf_1776_requests-2148:latest",
    "swebench/sweb.eval.x86_64.psf_1776_requests-2317:latest",
    "swebench/sweb.eval.x86_64.psf_1776_requests-3362:latest",
    "swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-8365:latest",
    "swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-11143:latest",
}


def extract_files(patch: str, exts: tuple[str, ...] | None = None) -> list[str]:
    files = list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch or "", re.M)
        if m.group(1).strip() != "/dev/null"
    ))
    if exts:
        files = [f for f in files if f.endswith(exts)]
    return files


def swe_docker_tag(instance_id: str) -> str:
    # django__django-11099 -> django_1776_django-11099
    org, rest = instance_id.split("__", 1)
    return f"{org}_1776_{rest}"


def build_stratified_suite(force: bool = False) -> list[dict]:
    if SUITE_PATH.exists() and not force:
        return json.loads(SUITE_PATH.read_text())

    swe_rows = json.loads(SWE_LITE.read_text())
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in swe_rows:
        by_repo[r["repo"]].append(r)
    for rlist in by_repo.values():
        rlist.sort(key=lambda x: x["instance_id"])

    mswe_by_repo: dict[str, list[dict]] = defaultdict(list)
    for ds_path in sorted((SCRATCH / "multi_swe").glob("*.jsonl")):
        lang = ds_path.name.split("__")[0]
        for line in ds_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            f2p = list((item.get("f2p_tests") or {}).keys())
            tpatch = item.get("test_patch") or ""
            fpatch = item.get("fix_patch") or ""
            issues = item.get("resolved_issues") or []
            issue_text = "\n\n".join(
                f"{it.get('title', '')}\n{it.get('body', '')}".strip()
                for it in issues
                if (it.get("title") or it.get("body"))
            ).strip()
            sha = (item.get("base") or {}).get("sha")
            if f2p and tpatch.strip() and fpatch.strip() and issue_text and sha:
                repo_full = f"{item['org']}/{item['repo']}"
                mswe_by_repo[repo_full].append({
                    "instance_id": f"{item['org']}__{item['repo']}-{item['number']}",
                    "repo": repo_full,
                    "lang": lang,
                    "base_commit": sha,
                    "patch": fpatch,
                    "test_patch": tpatch,
                    "f2p_tests": f2p,
                    "problem_statement": issue_text,
                })
    for rlist in mswe_by_repo.values():
        rlist.sort(key=lambda x: x["instance_id"])

    suite = []
    for stratum, kind, repo, quota in STRATA_QUOTAS:
        if kind == "swe":
            pool = by_repo[repo]
            # Prefer already-cached instances first for fast local verification
            def _sort_key(x):
                img = f"swebench/sweb.eval.x86_64.{swe_docker_tag(x['instance_id'])}:latest"
                return (0 if img in KEEP_LOCAL_IMAGES else 1, x["instance_id"])
            pool = sorted(pool, key=_sort_key)[:quota]
            for r in pool:
                suite.append({
                    "instance_id": r["instance_id"],
                    "stratum": stratum,
                    "bench": "swebench_lite",
                    "repo": repo,
                    "lang": "python",
                    "repo_cache": str(SWE_CACHE / repo.replace("/", "_"))
                    if (SWE_CACHE / repo.replace("/", "_")).exists()
                    else str(SWE_CACHE / repo.replace("/", "__")),
                    "base_commit": r["base_commit"],
                    "docker_image": f"swebench/sweb.eval.x86_64.{swe_docker_tag(r['instance_id'])}:latest",
                    "test_patch": r["test_patch"],
                    "f2p_tests": json.loads(r["FAIL_TO_PASS"]),
                    "gt_files": extract_files(r["patch"], (".py",)),
                    "problem_statement": r["problem_statement"],
                    "schema_subset": False,
                })
        else:
            pool = mswe_by_repo[repo][:quota]
            exts = (".rs",) if kind == "rust" else (".go",)
            for r in pool:
                suite.append({
                    "instance_id": r["instance_id"],
                    "stratum": stratum,
                    "bench": "multi_swe",
                    "repo": repo,
                    "lang": kind,
                    "repo_cache": str(MSWE_CACHE / repo.replace("/", "__")),
                    "base_commit": r["base_commit"],
                    "docker_image": "rust:1.93.1-bookworm" if kind == "rust" else "golang:1.26-bookworm",
                    "test_patch": r["test_patch"],
                    "f2p_tests": r["f2p_tests"],
                    "gt_files": extract_files(r["patch"], exts),
                    "problem_statement": r["problem_statement"],
                    "schema_subset": False,
                })

    # Tag balanced N=26 paired MCP schema subset (10 large_py + 8 small_med_py + 8 polyglot)
    schema_quotas = {"large_python": 10, "small_med_python": 8, "polyglot": 8}
    seen_schema = Counter()
    for item in suite:
        st = item["stratum"]
        if seen_schema[st] < schema_quotas[st]:
            item["schema_subset"] = True
            seen_schema[st] += 1

    SUITE_PATH.write_text(json.dumps(suite, indent=2))
    print(f"Saved stratified suite ({len(suite)} issues) -> {SUITE_PATH}")
    return suite


def create_sanitized_workspace(repo_cache: Path, base_commit: str, dst_dir: Path, build_flow: bool) -> dict:
    """Extract clean tree at base_commit with single orphan commit (no future history/reflogs)."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Ensure commit object is available cleanly without checking out into repo_cache dirty
    p_arch = subprocess.Popen(
        ["git", "-C", str(repo_cache), "archive", base_commit],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-x", "-C", str(dst_dir)], stdin=p_arch.stdout, check=True)
    p_arch.wait()
    if p_arch.returncode != 0:
        raise RuntimeError(f"git archive failed for {repo_cache}@{base_commit}")

    src_files = 0
    src_bytes = 0
    for p in dst_dir.rglob("*"):
        if p.is_file() and p.name.endswith(SRC_EXTS):
            rel = p.relative_to(dst_dir).as_posix().lower()
            if ".cleave/" in rel or "node_modules/" in rel or "/target/" in rel:
                continue
            src_files += 1
            src_bytes += p.stat().st_size

    subprocess.run(["git", "-C", str(dst_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(dst_dir), "config", "user.email", "eval@tm.local"], check=True)
    subprocess.run(["git", "-C", str(dst_dir), "config", "user.name", "eval"], check=True)
    subprocess.run(["git", "-C", str(dst_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(dst_dir), "commit", "-q", "-m", "base"], check=True)

    flow_build_ms = 0.0
    if build_flow:
        t0 = time.perf_counter()
        subprocess.run([str(CLEAVE_BIN_BIN), "build", str(dst_dir)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        flow_build_ms = (time.perf_counter() - t0) * 1000.0
        # Ensure untracked .flow doesn't pollute git status
        gi = dst_dir / ".git/info/exclude"
        gi.write_text((gi.read_text() if gi.exists() else "") + "\n.flow/\n.bench-dict/\n.bench-comm/\n")

    return {"src_files": src_files, "src_kb": round(src_bytes / 1024.0, 1), "flow_build_ms": round(flow_build_ms, 1)}


def _django_test_target(spec: str) -> str:
    # 'test_foo (auth_tests.test_validators.UsernameTests)' -> 'auth_tests.test_validators.UsernameTests.test_foo'
    m = re.match(r"^(\S+)\s+\(([^)]+)\)$", spec.strip())
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    return spec.strip()


def ensure_image(image: str) -> bool:
    chk = subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if chk.returncode == 0:
        return True
    p = subprocess.run(["docker", "pull", "--quiet", image], capture_output=True, text=True)
    return p.returncode == 0


def verify_in_container(item: dict, agent_patch: str) -> tuple[bool, str]:
    if not agent_patch.strip():
        return False, "empty patch"

    patch_dir = Path(tempfile.mkdtemp(prefix="tm_verify_"))
    try:
        (patch_dir / "test.patch").write_text(item["test_patch"])
        (patch_dir / "agent.patch").write_text(agent_patch)

        if item["bench"] == "swebench_lite":
            image = item["docker_image"]
            if not ensure_image(image):
                return False, f"docker pull failed: {image}"
            repo = item["repo"]
            base_commit = item["base_commit"]
            f2p = item["f2p_tests"]
            if repo == "django/django":
                targets = " ".join(f'"{_django_test_target(t)}"' for t in f2p)
                test_cmd = f"/opt/miniconda3/envs/testbed/bin/python tests/runtests.py --settings=test_sqlite --parallel 1 {targets}"
            elif repo == "sympy/sympy":
                tfiles = " ".join(f'"{f}"' for f in extract_files(item["test_patch"], (".py",)))
                test_cmd = f"PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' /opt/miniconda3/envs/testbed/bin/python bin/test -C --verbose {tfiles}"
            else:
                tests_str = " ".join(f'"{t}"' for t in f2p)
                test_cmd = f"/opt/miniconda3/envs/testbed/bin/pytest -q {tests_str}"

            inner = (
                f"set -e; cd /testbed; "
                f"git reset -q --hard {base_commit}; git clean -fdq; "
                f"git apply /patches/test.patch; "
                f"git apply /patches/agent.patch; "
                f"{test_cmd}"
            )
            p = subprocess.run(
                ["docker", "run", "--rm", "-v", f"{patch_dir}:/patches:ro", image, "bash", "-c", inner],
                capture_output=True, text=True, timeout=240,
            )
            tail = " | ".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-3:])
            return p.returncode == 0, tail

        # Multi-SWE Rust / Go verified in sanitized container using clean archived base + patches
        ws_dir = patch_dir / "ws"
        create_sanitized_workspace((Path(os.environ.get("REPO_CACHE_DIR", str(Path.home() / ".cache"))) / item["repo_cache"]), item["base_commit"], ws_dir, build_flow=False)
        image = item["docker_image"]
        if not ensure_image(image):
            return False, f"docker pull failed: {image}"

        if item["lang"] == "rust":
            cargo_cache = Path("/tmp/tm_e2e_cargo_cache")
            cargo_cache.mkdir(parents=True, exist_ok=True)
            # Run each f2p test name filter (or combined --exact)
            f2p = item["f2p_tests"][:10]
            cmds = " && ".join(f'cargo test --offline -- "{t}"' for t in f2p)
            inner = (
                f"set -e; cd /ws; "
                f"git apply /patches/test.patch; "
                f"git apply /patches/agent.patch; "
                f"cargo fetch; ({cmds})"
            )
            p = subprocess.run(
                [
                    "docker", "run", "--rm",
                    "-v", f"{ws_dir}:/ws",
                    "-v", f"{patch_dir}:/patches:ro",
                    "-v", f"{cargo_cache}:/usr/local/cargo/registry",
                    image, "bash", "-c", inner,
                ],
                capture_output=True, text=True, timeout=300,
            )
            combined = p.stdout + "\n" + p.stderr
            passed_cnt = sum(int(m) for m in re.findall(r"(\d+)\s+passed;", p.stdout))
            ok = (p.returncode == 0) and (passed_cnt >= 1)
            tail = " | ".join(combined.strip().splitlines()[-3:])
            return ok, f"tests_passed={passed_cnt} | {tail}"

        elif item["lang"] == "go":
            go_cache = Path("/tmp/tm_e2e_go_cache")
            go_cache.mkdir(parents=True, exist_ok=True)
            tpat = "|".join(re.escape(t.split("/")[0]) for t in item["f2p_tests"][:15])
            pkg_dirs = list(dict.fromkeys(
                "./" + (os.path.dirname(f) or ".")
                for f in extract_files(item["test_patch"], (".go",))
            )) or ["./..."]
            pkgs = " ".join(f'"{d}"' for d in pkg_dirs)
            inner = (
                f"set -e; cd /ws; "
                f"git apply /patches/test.patch; "
                f"git apply /patches/agent.patch; "
                f"go test -v {pkgs} -run '^({tpat})$'"
            )
            p = subprocess.run(
                [
                    "docker", "run", "--rm",
                    "-v", f"{ws_dir}:/ws",
                    "-v", f"{patch_dir}:/patches:ro",
                    "-v", f"{go_cache}:/go/pkg/mod",
                    image, "bash", "-c", inner,
                ],
                capture_output=True, text=True, timeout=300,
            )
            combined = p.stdout + "\n" + p.stderr
            pass_hits = len(re.findall(r"^--- PASS:", p.stdout, re.M))
            ok = (p.returncode == 0) and (pass_hits >= 1)
            tail = " | ".join(combined.strip().splitlines()[-3:])
            return ok, f"go_pass={pass_hits} | {tail}"

        return False, f"unsupported lang: {item['lang']}"
    except subprocess.TimeoutExpired:
        return False, "verification timeout"
    finally:
        shutil.rmtree(patch_dir, ignore_errors=True)


def run_eval(args):
    suite = build_stratified_suite(force=args.rebuild_suite)
    if args.strata:
        wanted = set(args.strata.split(","))
        suite = [x for x in suite if x["stratum"] in wanted]
    if args.schema_subset_only:
        suite = [x for x in suite if x["schema_subset"]]
    if args.limit:
        suite = suite[:args.limit]

    out_path = Path(args.out)
    done_keys = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["task_id"], r["arm"], r["harness"], r["model"]))

    arms = args.arms.split(",")
    ws_root = Path("/tmp/tm_e2e_ws")
    ws_root.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(suite, 1):
        iid = item["instance_id"]
        arm_patches = {}
        for arm in arms:
            h, m = args.spec.split(":", 1) if ":" in args.spec else (args.spec, "default")
            if (iid, arm, h, m) in done_keys:
                continue

            if arm == "baseline":
                ctx_arm, schema, ablation, build_flow = "baseline", "slim", "auto", False
            elif arm == "cleave_slim":
                ctx_arm, schema, ablation, build_flow = "cleave", "slim", "auto", True
            elif arm == "cleave_verbose":
                ctx_arm, schema, ablation, build_flow = "cleave_verbose", "verbose", "auto", True
            else:
                raise ValueError(f"Unknown arm: {arm}")

            ws_dir = ws_root / f"{iid}_{arm}"
            prompt_file = ws_root / f"{iid}.prompt.txt"
            patch_out = SCRATCH / "e2e_patches" / f"{iid}.{arm}.patch"
            patch_out.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(
                "Fix the following issue in this repository. Do not modify test files unless asked; edit the minimal source files needed.\n\n"
                + item["problem_statement"]
            )

            try:
                ws_meta = create_sanitized_workspace(
                    (Path(os.environ.get("REPO_CACHE_DIR", str(Path.home() / ".cache"))) / item["repo_cache"]), item["base_commit"], ws_dir, build_flow=build_flow
                )
                cmd = [
                    str(CTX_BIN),
                    "--repo-dir", str(ws_dir),
                    "--task-id", iid,
                    "--language", item["lang"],
                    "--prompt-file", str(prompt_file),
                    "--arm", arm,
                    "--schema", schema,
                    "--ablation", ablation,
                    "--spec", args.spec,
                    "--timeout", str(args.timeout),
                    "--patch-out", str(patch_out),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
                if proc.returncode != 0 or not proc.stdout.strip():
                    print(f"[ERR] {iid} {arm}: {proc.stderr[-300:]}")
                    continue
                rec = json.loads(proc.stdout.strip().splitlines()[-1])
                agent_patch = patch_out.read_text() if patch_out.exists() else ""
                edited_files = extract_files(agent_patch)
                localized = any(f in item["gt_files"] for f in edited_files)
                rec.update({
                    "stratum": item["stratum"],
                    "repo": item["repo"],
                    "bench": item["bench"],
                    "src_files": ws_meta["src_files"],
                    "src_kb": ws_meta["src_kb"],
                    "flow_build_ms": ws_meta["flow_build_ms"],
                    "schema_subset": item["schema_subset"],
                    "gt_files": item["gt_files"],
                    "edited_files": edited_files,
                    "localized": localized,
                })
                arm_patches[arm] = (rec, agent_patch)
            finally:
                shutil.rmtree(ws_dir, ignore_errors=True)

        if not arm_patches:
            continue

        # Verify all completed arms for this instance before optionally pruning its Docker image
        for arm, (rec, agent_patch) in arm_patches.items():
            resolved, msg = verify_in_container(item, agent_patch)
            rec["resolved"] = resolved
            rec["docker_msg"] = msg
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[{idx:02d}/{len(suite)}] {iid:28s} ({item['stratum']:16s}, {ws_meta['src_files']:4d}f) "
                f"| {arm:15s} | res={str(resolved):5s} loc={str(rec['localized']):5s} "
                f"| {rec['seconds']:5.1f}s | in={rec['input_tokens']:6d} cache={rec['cache_read_tokens']:6d} "
                f"| t={rec['tool_calls']:2d}(g={rec['grep_calls']},f={rec['flow_calls']})"
            )

        if args.prune_images and item["bench"] == "swebench_lite":
            img = item["docker_image"]
            if img not in KEEP_LOCAL_IMAGES:
                subprocess.run(["docker", "rmi", img], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def mcnemar_exact(a: list[bool | int], b: list[bool | int]) -> tuple[float, int, int]:
    w = sum(1 for x, y in zip(a, b) if not x and y)  # B wins over A
    l = sum(1 for x, y in zip(a, b) if x and not y)
    n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return p, w, l


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    """Return (mean_pct_delta_B_vs_A, abs_diff_mean, ci_lo, ci_hi) on B - A."""
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    obs_diff = sum(diffs) / n
    sum_a = sum(vals_a)
    pct = 100.0 * (sum(vals_b) - sum_a) / sum_a if sum_a else 0.0
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return pct, obs_diff, lo, hi


def summarize_results(args):
    recs = [json.loads(l) for l in Path(args.out).read_text().splitlines() if l.strip()]
    by_arm = defaultdict(dict)
    for r in recs:
        by_arm[r["arm"]][r["task_id"]] = r

    for arm_a, arm_b, label in [
        ("baseline", "cleave_slim", "Vanilla CLI vs. cleave Slim"),
        ("cleave_verbose", "cleave_slim", "Verbose Schema vs. Slim Schema"),
    ]:
        common = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
        if not common:
            continue
        print(f"\n=== {label} (paired n={len(common)}) ===")
        ra = [by_arm[arm_a][k] for k in common]
        rb = [by_arm[arm_b][k] for k in common]

        res_a = [bool(x.get("resolved")) for x in ra]
        res_b = [bool(x.get("resolved")) for x in rb]
        p_res, w_res, l_res = mcnemar_exact(res_a, res_b)
        loc_a = [bool(x.get("localized")) for x in ra]
        loc_b = [bool(x.get("localized")) for x in rb]
        p_loc, w_loc, l_loc = mcnemar_exact(loc_a, loc_b)
        to_a = sum(1 for x in ra if x.get("input_tokens", 0) == 0)
        to_b = sum(1 for x in rb if x.get("input_tokens", 0) == 0)
        print(
            f"  Resolved : {sum(res_a)}/{len(common)} ({100*sum(res_a)/len(common):.1f}%) -> "
            f"{sum(res_b)}/{len(common)} ({100*sum(res_b)/len(common):.1f}%) | +{w_res}/-{l_res} p={p_res:.4f}"
        )
        print(
            f"  Localized: {sum(loc_a)}/{len(common)} ({100*sum(loc_a)/len(common):.1f}%) -> "
            f"{sum(loc_b)}/{len(common)} ({100*sum(loc_b)/len(common):.1f}%) | +{w_loc}/-{l_loc} p={p_loc:.4f}"
        )
        print(f"  Timeouts (in==0): {to_a}/{len(common)} -> {to_b}/{len(common)}")

        for metric_lbl, fn in [
            ("Wall Secs", lambda x: float(x["seconds"])),
            ("Tool Calls", lambda x: float(x["tool_calls"])),
            ("Grep Calls", lambda x: float(x["grep_calls"])),
            ("Flow Calls", lambda x: float(x["flow_calls"])),
        ]:
            va = [fn(x) for x in ra]
            vb = [fn(x) for x in rb]
            pct, diff, lo, hi = paired_bootstrap_ci(va, vb)
            print(f"  {metric_lbl:15s} (n={len(common):2d}): {sum(va)/len(common):9.1f} -> {sum(vb)/len(common):9.1f} ({pct:+6.1f}%, Δ={diff:+8.1f}, 95%CI [{lo:+.1f}, {hi:+.1f}])")

        tok_pairs = [(a, b) for a, b in zip(ra, rb) if a.get("input_tokens", 0) > 0 and b.get("input_tokens", 0) > 0]
        if tok_pairs:
            ta, tb = zip(*tok_pairs)
            for metric_lbl, fn in [
                ("Uncached Input", lambda x: float(x["input_tokens"])),
                ("Cached Input", lambda x: float(x["cache_read_tokens"])),
                ("Total Input", lambda x: float(x["input_tokens"] + x["cache_read_tokens"])),
                ("Output Tokens", lambda x: float(x["output_tokens"])),
            ]:
                va = [fn(x) for x in ta]
                vb = [fn(x) for x in tb]
                pct, diff, lo, hi = paired_bootstrap_ci(va, vb)
                print(f"  {metric_lbl:15s} (n={len(tok_pairs):2d}): {sum(va)/len(tok_pairs):9.1f} -> {sum(vb)/len(tok_pairs):9.1f} ({pct:+6.1f}%, Δ={diff:+8.1f}, 95%CI [{lo:+.1f}, {hi:+.1f}])")

        costs_a = [x.get("cost_usd") for x in ra]
        costs_b = [x.get("cost_usd") for x in rb]
        if all(c is not None for c in costs_a + costs_b):
            pct, diff, lo, hi = paired_bootstrap_ci(costs_a, costs_b)
            print(f"  {'Cost ($)':15s}: ${sum(costs_a)/len(common):8.4f} -> ${sum(costs_b)/len(common):8.4f} ({pct:+6.1f}%, Δ=${diff:+.4f}, 95%CI [{lo:+.4f}, {hi:+.4f}])")

        def _print_bin(lbl: str, indices: list[int]):
            if not indices:
                return
            sa = [ra[i] for i in indices]
            sb = [rb[i] for i in indices]
            ra_res = sum(1 for x in sa if x.get("resolved"))
            rb_res = sum(1 for x in sb if x.get("resolved"))
            va_s = [float(x["seconds"]) for x in sa]
            vb_s = [float(x["seconds"]) for x in sb]
            pct_s, _, _, _ = paired_bootstrap_ci(va_s, vb_s)
            tok_sub = [(a, b) for a, b in zip(sa, sb) if a.get("input_tokens", 0) > 0 and b.get("input_tokens", 0) > 0]
            if tok_sub:
                ta_s, tb_s = zip(*tok_sub)
                va_in = [float(x["input_tokens"] + x["cache_read_tokens"]) for x in ta_s]
                vb_in = [float(x["input_tokens"] + x["cache_read_tokens"]) for x in tb_s]
                pct_in, _, lo_in, hi_in = paired_bootstrap_ci(va_in, vb_in)
                tok_str = f"total_in(n={len(tok_sub):2d}) {sum(va_in)/len(tok_sub)/1e3:5.1f}k->{sum(vb_in)/len(tok_sub)/1e3:5.1f}k ({pct_in:+5.1f}%)"
            else:
                tok_str = "total_in(n=0)"
            avg_files = sum(x.get("src_files", 0) for x in sa) / len(indices)
            print(f"    {lbl:20s} (n={len(indices):2d}, avg={avg_files:6.0f}f): res {ra_res:2d}->{rb_res:2d}, time {sum(va_s)/len(indices):5.1f}s->{sum(vb_s)/len(indices):5.1f}s ({pct_s:+5.1f}%), {tok_str}")

        print("  By Stratum:")
        for st in ["small_med_python", "large_python", "polyglot"]:
            _print_bin(st, [i for i in range(len(common)) if ra[i].get("stratum") == st])
        print("  By Repo-Size Break-Even Bin:")
        _print_bin("<300 files", [i for i in range(len(common)) if ra[i].get("src_files", 0) < 300])
        _print_bin("300-1,000 files", [i for i in range(len(common)) if 300 <= ra[i].get("src_files", 0) <= 1000])
        _print_bin(">1,000 files", [i for i in range(len(common)) if ra[i].get("src_files", 0) > 1000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("--spec", default="grok:grok-4.7")
    p_run.add_argument("--arms", default="baseline,cleave_slim")
    p_run.add_argument("--strata", default="")
    p_run.add_argument("--schema-subset-only", action="store_true")
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--timeout", type=int, default=300)
    p_run.add_argument("--prune-images", action="store_true")
    p_run.add_argument("--rebuild-suite", action="store_true")
    p_run.add_argument("--out", default=str(SCRATCH / "e2e_stratified_results.jsonl"))

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--out", default=str(SCRATCH / "e2e_stratified_results.jsonl"))

    args = ap.parse_args()
    if args.cmd == "prepare":
        suite = build_stratified_suite(force=args.force)
        print("Counts by stratum:", Counter(x["stratum"] for x in suite))
        print("Schema subset by stratum:", Counter(x["stratum"] for x in suite if x["schema_subset"]))
    elif args.cmd == "run":
        run_eval(args)
    elif args.cmd == "summarize":
        summarize_results(args)


if __name__ == "__main__":
    main()
