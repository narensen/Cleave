#!/usr/bin/env python3
"""Run real SWE-bench Lite A/B (baseline vs tm_flow) with grok:grok-4.7 and verify in official SWE-bench Docker containers."""
import json
import re
import subprocess
from pathlib import Path

SCRATCH = Path("/home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch")
DATA_PATH = SCRATCH / "swebench_lite.json"
CACHE = Path.home() / ".cache/swebench_repos"
CTX_BIN = Path("/home/naren/.t3/projects/taskmaster/target/release/examples/context_bench")
OUT_JSONL = SCRATCH / "swebench_grok_8issues.jsonl"

TARGETS = [
    ("pallets__flask-4045", "pallets_1776_flask-4045"),
    ("pallets__flask-4992", "pallets_1776_flask-4992"),
    ("pallets__flask-5063", "pallets_1776_flask-5063"),
    ("psf__requests-2148", "psf_1776_requests-2148"),
    ("psf__requests-2317", "psf_1776_requests-2317"),
    ("psf__requests-3362", "psf_1776_requests-3362"),
    ("pytest-dev__pytest-8365", "pytest-dev_1776_pytest-8365"),
    ("pytest-dev__pytest-11143", "pytest-dev_1776_pytest-11143"),
]

def extract_files(patch: str) -> list[str]:
    return list(dict.fromkeys(
        m.group(1).strip()
        for m in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.M)
        if m.group(1).strip() != "/dev/null"
    ))

def verify_in_docker(docker_tag: str, base_commit: str, test_patch: str, agent_patch: str, fail_to_pass: list[str]) -> tuple[bool, str]:
    if not agent_patch.strip():
        return False, "empty patch"
    image = f"swebench/sweb.eval.x86_64.{docker_tag}:latest"
    patch_file = SCRATCH / "tmp_agent.patch"
    test_file = SCRATCH / "tmp_test.patch"
    patch_file.write_text(agent_patch)
    test_file.write_text(test_patch)

    tests_str = " ".join(f'"{t}"' for t in fail_to_pass)
    inner = (
        f"set -e; cd /testbed; "
        f"git reset -q --hard {base_commit}; git clean -fdq; "
        f"git apply /patches/tmp_test.patch; "
        f"git apply /patches/tmp_agent.patch; "
        f"/opt/miniconda3/envs/testbed/bin/pytest -q {tests_str}"
    )
    p = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{SCRATCH}:/patches:ro", image, "bash", "-c", inner],
        capture_output=True, text=True, timeout=180
    )
    tail = (p.stdout + "\n" + p.stderr).strip().splitlines()[-3:]
    return p.returncode == 0, " | ".join(tail)

def main():
    rows = {r["instance_id"]: r for r in json.loads(DATA_PATH.read_text())}
    if OUT_JSONL.exists():
        OUT_JSONL.unlink()

    all_records = []
    for iid, dtag in TARGETS:
        r = rows[iid]
        repo_dir = CACHE / r["repo"].replace("/", "_")
        gt_files = extract_files(r["patch"])
        fail_to_pass = json.loads(r["FAIL_TO_PASS"])
        prompt_file = SCRATCH / f"{iid}.prompt.txt"
        prompt_file.write_text(
            f"Fix the following issue in this repository. Do not modify test files unless asked; edit the minimal source files needed.\n\n{r['problem_statement']}"
        )

        for arm in ["baseline", "tm_flow"]:
            subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo_dir), "clean", "-fdq"], check=True)
            subprocess.run(["git", "-C", str(repo_dir), "checkout", "-f", "--quiet", r["base_commit"]], check=True)

            patch_out = SCRATCH / f"{iid}.{arm}.patch"
            if patch_out.exists():
                patch_out.unlink()

            cmd = [
                str(CTX_BIN),
                "--repo-dir", str(repo_dir),
                "--task-id", iid,
                "--prompt-file", str(prompt_file),
                "--arm", arm,
                "--spec", "grok:grok-4.7",
                "--patch-out", str(patch_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if proc.returncode != 0:
                print(f"ERR {iid} {arm}: {proc.stderr[-300:]}")
                continue
            rec = json.loads(proc.stdout.strip().splitlines()[-1])
            agent_patch = patch_out.read_text() if patch_out.exists() else ""
            edited_files = extract_files(agent_patch)
            localized = any(f in gt_files for f in edited_files)

            resolved, test_msg = verify_in_docker(dtag, r["base_commit"], r["test_patch"], agent_patch, fail_to_pass)
            rec["resolved"] = resolved
            rec["localized"] = localized
            rec["gt_files"] = gt_files
            rec["edited_files"] = edited_files
            rec["docker_msg"] = test_msg
            all_records.append(rec)
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"{iid:25s} | {arm:8s} | resolved={str(resolved):5s} | loc={str(localized):5s} | "
                f"{rec['seconds']:5.1f}s | tools={rec['tool_calls']:2d} (r={rec['read_calls']} g={rec['grep_calls']} f={rec['flow_calls']}/{rec['flow_errors']}) | "
                f"in={rec['input_tokens']:6d} cache={rec['cache_read_tokens']:6d} out={rec['output_tokens']:5d}"
            )

        # Clean repo after both arms
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "clean", "-fdq"], check=True)

    print("\n=== SWE-bench Lite Grok-4.7 Summary ===")
    for arm in ["baseline", "tm_flow"]:
        grp = [x for x in all_records if x["arm"] == arm]
        if not grp:
            continue
        res_n = sum(1 for x in grp if x["resolved"])
        loc_n = sum(1 for x in grp if x["localized"])
        avg_s = sum(x["seconds"] for x in grp) / len(grp)
        tools = sum(x["tool_calls"] for x in grp)
        reads = sum(x["read_calls"] for x in grp)
        greps = sum(x["grep_calls"] for x in grp)
        flows = sum(x["flow_calls"] for x in grp)
        ferr = sum(x["flow_errors"] for x in grp)
        in_tok = sum(x["input_tokens"] for x in grp)
        cache_tok = sum(x["cache_read_tokens"] for x in grp)
        out_tok = sum(x["output_tokens"] for x in grp)
        print(
            f"{arm:8s}: resolved={res_n}/{len(grp)} ({100*res_n/len(grp):.1f}%) | "
            f"loc={loc_n}/{len(grp)} | avg_s={avg_s:.1f}s | tools={tools} (r={reads}, g={greps}, f={flows}, err={ferr}) | "
            f"in_tok={in_tok} cache_tok={cache_tok} out_tok={out_tok}"
        )

if __name__ == "__main__":
    main()
