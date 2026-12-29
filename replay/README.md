# Cleave replay logs

Per-issue retrieval logs for 857 GitHub issues (SWE-bench Lite, SWE-bench Verified, Multi-SWE-bench): ranked candidates,
raw encoder scores for every candidate, full-index results and timings. You can test cut-offs, fusion rules, routers and
query performance predictors on a laptop, without a GPU, a clone or an encoder.

## Quick start

```bash
pip install numpy
python3 analysis/reproduce_tables.py --out results.json     # every table, about 20 seconds
python3 analysis/routers.py                                 # the router comparison, about 1 minute
pip install matplotlib && python3 analysis/make_figure.py results.json fig_frontier.pdf
```

Score a new cut-off:

```python
import json
load = lambda p: {r["instance_id"]: r for r in map(json.loads, open(p))}
cands, scores = load("logs/cleave_top30.jsonl"), load("logs/coderank_scores_cleave.jsonl")

def mrr(k):
    total = 0
    for i, c in cands.items():
        s = scores[i]["top30_scores"]
        top = sorted([f for f, _ in c["top30"] if f in s][:k], key=lambda f: (-s[f], f))
        total += next((1 / r for r, f in enumerate(top[:10], 1) if f in c["gt_files"]), 0)
    return total / len(cands)

print(round(mrr(15), 4))
```

## What is here

| Folder | Contents |
| --- | --- |
| `logs/` | One JSON record per issue. Every field is described in [DATA_CARD.md](DATA_CARD.md). |
| `analysis/` | Scripts that read only `logs/` and run on a CPU. |
| `collect/` | Scripts that produced the logs. Most need a CUDA GPU, the benchmark files and repository clones. The query-form and semble scripts run on a CPU. |

## Collecting new logs

Issue text and patches are not redistributed here. The collection scripts expect these files in `logs/`:

- `swebench_lite.json` and `swebench_verified_ood.json`: lists of SWE-bench rows, from `SWE-bench/SWE-bench_Lite` and the
  407 rows of `SWE-bench/SWE-bench_Verified` whose `instance_id` is not in Lite.
- `multi_swe/<language>__<org>__<repo>_dataset.jsonl`: the files of `ByteDance-Seed/Multi-SWE-bench`.

Repositories are read from `~/.cache/swebench_repos/<owner>__<name>` and `~/.cache/multiswe_repos/<owner>__<name>`.
The `cleave` binary is expected at `target/release/cleave`, except by `collect/query_forms.py` and `collect/query_links.py`, which use the one on `PATH`.

## License

MIT, see [LICENSE](LICENSE). The benchmarks, repositories and models keep their own licenses. `SweRankEmbed-Small` is
CC BY-NC 4.0, so rerunning that model is limited to non-commercial use.
