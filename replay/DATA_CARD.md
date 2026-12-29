# Data card

**Unit.** One GitHub issue, keyed by `instance_id` exactly as in the source benchmark. Lines are JSON objects.

**Issues.** 300 from SWE-bench Lite (`swe_lite`), 407 from SWE-bench Verified that are not in Lite (`verified_ood`; the
same 12 Python repositories, so new issues but not new projects), and 150 from Multi-SWE-bench (`multiswe`; ten Go, Rust
and TypeScript repositories). Not included: issue text, patches, source code, personal data.

**Gold files.** `gt_files`: source files in the benchmark language changed by the reference patch.

**Environment.** Intel i7-12650H, RTX 4060 Laptop (8 GB), PyTorch, FP16, batch size 16 unless noted. Encoders read
windows of 1,600 characters prefixed with `File: <path>`, 512 tokens at most; a file's score is its best window. The dense
query is the first 1,500 characters of the issue with the prefix "Represent this query for searching relevant code: ".
The lexical query is up to 20 distinct terms with code-like terms first (`terms20`).

## Candidate and score logs (the replay logs)

| File | Fields |
| --- | --- |
| `cleave_top30.jsonl` | `top30`: `[path, chunks]` in Cleave's order; `gt_files`; `split`. 196 issues list fewer than 30 files, mostly because test files are dropped after the top-30 cut. |
| `bm25_top30.jsonl` | `top30`: `[path, git blob ID, chunks]` in BM25's order; `total_chunks` in the repository. |
| `coderank_scores_cleave.jsonl`, `swerank_scores_cleave.jsonl` | `top30_scores`: `{path: score}`; `cand_chunks`, `total_chunks`; `cpu_build_ms`, `locate_ms`, `gpu_enc_ms`, `query_ms`; `is_cold_repo`: first commit of a repository, with an empty embedding cache (use only these rows for cold timings); `encoded_now`: chunks encoded for this issue after cache hits. SweRankEmbed-Small's rows for SWE-bench Verified came later, from `collect/swerank_verified.py`: they score the logged candidates with the vectors of the full index, so `cpu_build_ms`, `locate_ms` and `gpu_enc_ms` are null and `is_cold_repo` is false. |
| `coderank_scores_bm25.jsonl`, `swerank_scores_bm25.jsonl` | `top30_scores` for the BM25 candidates. |
| `query_forms.jsonl` | All 857 issues. `cleave` and `bm25`: top files under five query forms (`terms20`, `terms20_first1500`, `terms_first1500`, `raw_first1500`, `terms_all`); `locate_ms`. CPU only, on a different machine (4 cores, shared), so do not compare its times with the other logs. |
| `query_links.jsonl` | All 857 issues. `terms`: selected query terms (at most 20); `terms_only_in_links`: how many of them occur only inside web addresses. For the 40 issues of `vuejs/core`, `no_links` holds the `cleave` and `bm25` lists of `query_forms.jsonl` again, with the addresses removed from the issue text first. Collected after the other results were known. No other log uses this query. |
| `cleave_ablations.jsonl` | All 857 issues, same package, query and file filter as `query_forms.jsonl`. `arms`: top files without symbol fields (`bm25_only`) and with the setting that the tool picks for Python (`no_trigram`). `weights`, Multi-SWE-bench only: top files under four other settings of the fusion constants. |
| `semble.jsonl` | All 857 issues. `semble`: files ranked by semble 0.9.2 under the same query forms, for `top_k` of 100 (the reported setting), 10 and 300 chunks. A file ranks by its best chunk; test files and other languages are dropped, then 30 files kept. `models`: names and revisions. `build_s` and `search_ms` were measured under load, so use the next file for times. |
| `cold_times_cleave_semble.json` | Seconds from a fresh checkout for Cleave and semble, first commit of each repository, five runs, idle 4-core cloud machine. `*_command_s`: from the shell. `semble_build_s`, `semble_search_s`: with its models already loaded. |

In the score logs, three issues for CodeRankEmbed and two for SweRankEmbed-Small hold a few candidates that differ from
`cleave_top30.jsonl`, because the lists come from separate runs. `reproduce_tables.py` shows how they are handled.

## Result logs

Each result object has `rank` of the first gold file, hits at 1, 3, 5 and 10 (`f1` to `f10`) and `mrr`. Ranks stop at 10,
except in `model2vec_multiswe.jsonl`, where `mrr` counts lower ranks too; cut at rank 10 before comparing.

| File | Fields |
| --- | --- |
| `coderank_full_{lite,verified,multiswe}.jsonl`, `swerank_full_{lite,verified,multiswe}.jsonl`, `splade_full_multiswe.jsonl` | Full index: `dense` or `splade`, `bm25_plus_dense` (reciprocal rank fusion, constant 60), `n_chunks`, `query_ms`, `cold_repo_idx_ms` (first commit of a repository only). CodeRankEmbed on Lite and Multi-SWE-bench ran at batch size 24. |
| `coderank_6k_*`, `qwen3_6k_*`, `jina_6k_*` | The same, reading only the first 6,400 characters of each file. |
| `model2vec_*` | Static embeddings (`potion32`: potion-retrieval-32M, `potion8`: potion-base-8M). |
| `cpu_lite`, `cpu_verified_{django,other}`, `cpu_verified_loo_{django,other}`, `cpu_multiswe` | `arms`: `bm25_all` (BM25 with test files), `bm25_src` (BM25 baseline), `bm25_internal` (Cleave without symbol fields), `bm25_ast` (Cleave as reported), `bm25_ast_anchors`, `no_anchors`, `no_trigram`, `no_graph`, `full` (channel ablations); `index_ms`, `query_ms`. From the first collection runs. The result tables take Cleave and BM25 from `query_forms.jsonl` and `cleave_ablations.jsonl` instead. |
| `cleave_context.jsonl`, `context_control.jsonl` | File recall of the packed context, and of plain ranked files with the same count or characters. `loc_feats` holds score features used by the routers. |
| `identifier_counts.jsonl` | `n_code_repo`: code-like identifiers of the issue found in the repository's symbol table. |
| `cold_index_bs16.json` | Full-index times per repository, batch size 16, cool laptop. |
| `cold_index_hot_laptop.json` | The same for CodeRankEmbed on the Python repositories after sustained load, to show thermal throttling. |
| `locagent_subset_ids.json` | The 274 Lite issues used by LocAgent. |
| `warm_server_ms.json` | Median latency of Cleave's server on a warm index, four repositories. |

## Known limits

- The full index leaves out documentation, example and vendored folders. The top-30 pipeline leaves out only tests and a
  fixed list of build folders, so its `total_chunks` is larger for some repositories (up to 10 times for `psf/requests`,
  which vendors its dependencies; about 1% for `django` and `sympy`). Against the full index's own counts, the top 10, 20
  and 30 files are 6.2%, 11.5% and 16.0% of chunks instead of 6.0%, 11.0% and 15.4%.
- Each time was measured once per repository, and full-index and top-30 times come from separate sessions.
- `swerank_full_verified.jsonl` was collected later than the other full-index logs, on the same laptop. It holds cold times for 12 repositories at other commits (mean 32.2 s against 25.8 s in `cold_index_bs16.json`), and the cost table does not use them.
- The `bm25_plus_dense` results use BM25 ranks from the first collection runs. Test files are dropped there too, but those fused ranks cannot be rebuilt from the logs.
- `cpu_multiswe.jsonl` ranks test files too, which puts Cleave's MRR on Multi-SWE-bench at 0.548. Without them it is 0.557. The other logs and all result tables drop test files.
- 40 of the 42 TypeScript issues come from one repository, `vuejs/core`.
