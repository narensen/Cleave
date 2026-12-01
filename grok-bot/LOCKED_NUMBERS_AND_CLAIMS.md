# Locked Numbers & Verified Claim Register

All numbers below are reconciled directly against `docs/logs/reconciled_final_tables.json` and the raw JSONL evaluation logs in `docs/logs/`. **Do not alter any number without re-running the verification scripts in `docs/scripts/`.**

---

## 1. Corpus & Dataset Splits (`N = 857`, 22 Repositories, 4 Languages)

- **SWE-bench Lite (`n = 300`, 12 Python repos):** `astropy` (6), `django` (114), `matplotlib` (23), `seaborn` (4), `flask` (3), `requests` (6), `xarray` (5), `pylint` (6), `pytest` (17), `scikit-learn` (23), `sphinx` (16), `sympy` (77). Includes all `274/274` instances of the LocAgent subset.
- **Held-Out SWE-bench Verified OOD (`n = 407`, zero issue overlap across the same 12 Python repos):** `astropy` (18), `django` (188), `matplotlib` (27), `seaborn` (2), `flask` (1), `requests` (7), `xarray` (21), `pylint` (9), `pytest` (17), `scikit-learn` (23), `sphinx` (41), `sympy` (53).
- **Multi-SWE-bench Polyglot (`n = 150`, 10 disjoint repos):** Go (`41`: `cli/cli` 25, `grpc/grpc-go` 16), Rust (`67`: `ripgrep` 14, `rayon` 2, `serde` 2, `bat` 10, `fd` 14, `tokio` 25), TypeScript (`42`: `darkreader` 2, `vuejs/core` 40).
- **Multi-file ground truth:** `142/857` issues modify $>1$ file.
- **Small-repo ceiling:** On `196/857` issues, `cleave locate` returns $<30$ non-test files, so `K=30` encodes all available candidates by construction.

---

## 2. Table 1 — Full-Index & Zero-GPU Baselines + Oracle Ceilings

| Method | Dev. | SWE-Lite (`300`) A@1 / A@5 / MRR | Verified OOD (`407`) A@1 / A@5 / MRR | Multi-SWE (`150`) A@1 / A@5 / MRR | Cold Cost (Py / Poly) or Pooled |
| --- | --- | --- | --- | --- | --- |
| `bm25_src` | CPU | 46.0% / 67.7% / 0.5552 | 42.8% / 77.2% / 0.5661 | 38.0% / 64.7% / 0.4989 | in-mem |
| `Model2Vec potion-32M` | CPU | 26.0% / 51.7% / 0.3688 | 28.5% / 53.6% / 0.3903 | 30.7% / 54.7% / 0.4041 | 11.7 / 4.8 ms |
| `bm25_ast` (`Cleave +AST`) | CPU | 53.3% / 77.0% / 0.6306 | 54.3% / **85.7%** / 0.6716 | **43.3% / 73.3% / 0.5479** | **1,293 / 363 ms** |
| `no_trigram` (Auto Python) | CPU | **54.3% / 77.7% / 0.6383** | **57.7%** / 85.0% / **0.6906** | 40.0% / 72.0% / 0.5326 | **1,293 / 363 ms** |
| `CodeRankEmbed` (Full-File) | GPU | 53.7% / 82.0% / 0.6598 | **58.2% / 87.5% / 0.7110** | 53.3% / 78.7% / 0.6420 | 29,774 / 12,989 ms |
| `SweRankEmbed-Small` (Full) | GPU | **58.7% / 87.7% / 0.7113** | n/a† | **56.0% / 79.3% / 0.6628** | 25,763 / 13,055 ms |
| `Oracle max(+AST, CR)` | Ref. | 67.0% / 87.7% / 0.7582 | 74.0% / 93.9% / 0.8260 | 64.0% / 86.7% / 0.7323 | Pool (`857`): 69.8% / 90.4% / 0.7859 |
| `Oracle max(+AST, SR)` | Ref. | 67.7% / 90.3% / 0.7761 | n/a† | 63.3% / 86.7% / 0.7316 | Pool (`450`): 66.2% / 89.1% / 0.7613 |

### Single-Split Baselines Reported in §4 Prose
- **`SPLADE` (Full-File, text-trained non-code GPU, Multi-SWE only):** `36.7%` Acc@1 / `62.7%` Acc@5 / `0.4790` MRR at `12,397 ms` (`32.04x` slower than Cleave, 95% CI `[19.21x, 47.33x]`). Cleave beats SPLADE: raw McNemar `p = 0.0113` (Acc@5), raw perm `p = 0.0241` (MRR).
- **`Qwen3-0.6B` (6.4K-char cap, GPU):** Lite `38.3% / 65.3% / 0.500` at `25,725 ms`; Multi-SWE `40.0% / 71.3% / 0.538`.
- **LocAgent 274-issue subset (unpaired):** Primary `bm25_ast` `53.28% / 77.37%`; `no_trigram` `54.74% / 78.10%`; zero-LLM `SweRankEmbed-Small` `58.03% / 88.32%`; GPT-4o `SWE-agent` `57.30% / 68.98%`; `OpenHands` `60.95% / 73.72%`.
- **Paired `+AST` vs `CodeRankEmbed` Acc@1:** Lite `p = 1.0000` (`40/41` discordant); Verified OOD `p = 0.2112` (`64/80`); Pooled `857` `52.0% vs 55.8%`, `p = 0.0600` (`120/152`); Multi-SWE `43.3% vs 53.3%` (`16/31` discordant, raw `p = 0.0400`, Family B Holm `p_holm = 0.168`). Pooled MRR: `0.6810 vs 0.6356` (`p = 0.0009`); Multi-SWE MRR: `0.6420 vs 0.5479` (raw `p = 0.0065`).

---

## 3. Cold-Index Speedups, Scaling, & Break-Even $Q^*$

- **Geometric-mean CPU-vs.-Full GPU cold-index speedups (`FP16 bs=16`):**
  - Python `CodeRankEmbed`: **`20.56x`** (`[14.9x, 26.3x]`, $R^2 = 0.99684$, `73.0 chunks/s`)
  - Lite `SweRankEmbed-Small`: **`18.45x`** (`[13.90x, 23.19x]`, $R^2 = 0.95499$, `83.4 chunks/s`)
  - Multi-SWE `CodeRankEmbed`: **`33.23x`** (`[19.52x, 50.26x]`, $R^2 = 0.99761$, `76.0 chunks/s`)
  - Multi-SWE `SweRankEmbed-Small`: **`34.11x`** (`[20.68x, 48.85x]`)
- **CPU scaling:** Python `tree-sitter` `4.42 MB/s` (~122.5 KLOC/s, $R^2=0.971$), Rust/TS `7.56 MB/s`, Go fallback `38.1 MB/s`. `git` object I/O: `5.9–78.3 ms` (`0.1%–0.6%` of GPU cold time).
- **Warm latency & break-even $Q^*$:** Warm dense `15.7–22.2 ms` vs. persistent stdio MCP `locate` $p_{50}$ (`vuejs/core` `34.1 ms`, `cli/cli` `66.3 ms`, `tokio` `73.3 ms`, `sympy` `448.1 ms`) -> **$Q^* = 204$** (`sympy`, `91.9 s` cold) and **$Q^* = 621$** (`tokio`, `34.3 s` cold).

---

## 4. Table 2 & Table 3 — Candidate Recall by Size Bin & Uniform Lazy Top-$K$ Frontier + $\delta^*$

### Table 2: Stage-1 `+AST BM25F` Recall by Repo-Size Bin (`N = 857`)
- `<500` (`n=40`): `K=10` `95.0/72.5% @ 54.1% ch`, `K=20` `100.0/85.0% @ 72.7%`, `K=30` `100.0/87.5% @ 78.2%`
- `500–1,500` (`n=140`): `K=10` `77.1/65.0% @ 19.6%`, `K=20` `85.7/75.7% @ 34.2%`, `K=30` `87.9/80.7% @ 44.5%`
- `1,500–3,500` (`n=281`): `K=10` `87.2/77.6% @ 7.9%`, `K=20` `92.9/84.0% @ 14.5%`, `K=30` `94.3/86.1% @ 20.1%`
- `>3,500` (`n=396`): `K=10` `89.9/85.4% @ 5.6%`, `K=20` `92.4/89.6% @ 10.3%`, `K=30` `94.7/92.7% @ 14.5%`
- **All Repos (`857`):** `K=10` `87.2/78.9% @ 10.9%`, `K=20` `91.8/85.3% @ 18.5%`, `K=30` `93.7/88.3% @ 24.2%`

### Table 3: Uniform Lazy Top-$K$ Frontier & Non-Inferiority $\delta^* = \max(0, -\text{CI}_{\text{lo}})$

| Model | Budget $K$ | Iss-Wt | Ch-Wt | Acc@1 | Acc@5 | MRR | $\Delta$MRR vs. Full [95% CI] | $\delta^*$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `CodeRank` (`857`) | $K=0$ (CPU) | 0.0% | 0.0% | 52.0% | 80.5% | 0.6356 | $-0.0454$ `[-0.0721, -0.0186]` | 0.0721 |
| | $K=3$ | 4.0% | 2.0% | 56.0% | 71.6% | 0.6340 | $-0.0470$ `[-0.0705, -0.0228]` | 0.0705 |
| | $K=5$ | 6.2% | 3.2% | 55.8% | 80.6% | 0.6659 | $-0.0151$ `[-0.0355, +0.0047]` | 0.0355 |
| | $K=10$ | 10.9% | 6.0% | 56.2% | 84.2% | 0.6829 | $+0.0020$ `[-0.0135, +0.0167]` | **0.0135** |
| | $K=20$ | 18.5% | 11.0% | 56.5% | 86.1% | 0.6903 | $+0.0093$ `[-0.0012, +0.0194]` | **0.0012** |
| | $K=30$ (Pre-Fixed) | 24.2% | 15.4% | 56.2% | 85.9% | 0.6882 | $+0.0072$ `[-0.0024, +0.0163]` | **0.0024** |
| | Full (100%) | 100.0% | 100.0% | 55.8% | 84.0% | 0.6810 | `0.0000 (ref.)` | 0.0000 |
| `SweRank` (`450`) | $K=0$ (CPU) | 0.0% | 0.0% | 50.0% | 75.8% | 0.6030 | $-0.0921$ `[-0.1251, -0.0587]` | 0.1251 |
| | $K=3$ | 4.6% | 1.9% | 56.7% | 68.2% | 0.6215 | $-0.0737$ `[-0.1055, -0.0419]` | 0.1055 |
| | $K=5$ | 7.0% | 3.0% | 56.7% | 76.0% | 0.6492 | $-0.0460$ `[-0.0739, -0.0199]` | 0.0739 |
| | $K=10$ | 12.2% | 5.7% | 57.3% | 80.2% | 0.6697 | $-0.0254$ `[-0.0477, -0.0038]` | 0.0477 |
| | $K=20$ | 20.2% | 10.7% | 58.2% | 83.1% | 0.6862 | $-0.0089$ `[-0.0243, +0.0058]` | 0.0243 |
| | $K=30$ (Pre-Fixed) | 25.8% | 15.0% | 57.8% | 83.3% | 0.6858 | $-0.0093$ `[-0.0229, +0.0036]` | 0.0229 |
| | Full (100%) | 100.0% | 100.0% | 57.8% | 84.9% | 0.6951 | `0.0000 (ref.)` | 0.0000 |

- **Low-anchor tail (`n_code_repo <= 2`):** CodeRank (`n=160`, full `0.6879`) retains `97.8%` (`0.6731`) at `K=10`, `100.0%` (`0.6876`) at `K=20`, `99.6%` (`0.6851`) at `K=30`; SweRank (`n=111`, full `0.6404`) retains `96.2%` (`0.6161`), `97.9%` (`0.6270`), `98.2%` (`0.6289`).
- **Multi-SWE (`n=150`):** `Lazy-K10` (`19.7%` iss / `9.9%` ch) retains `94.1%` (`0.6040`) / `93.6%` (`0.6206`); `Lazy-K20` (`30.6%` / `17.9%`) `97.9%` (`0.6285`) / `97.6%` (`0.6469`); `Lazy-K30` (`37.4%` / `24.4%`) `97.6%` (`0.6267`) / `96.7%` (`0.6407`).

---

## 5. Table 4 — Cold End-to-End Timings

- **Corpus-wide `K=30` (resident encoder):** `2.71x–3.45x` faster than full indexing (`25.8 -> 9.01 s` SweRank Lite; `29.8 -> 8.64 s` CodeRank Lite; `13.0 -> 4.79 s` Multi-SWE), remaining `~7x` (Lite) and `~13x` (Multi-SWE) slower than CPU-only (`1.29 s` / `0.36 s`).
- **4-Repo Back-to-Back Sample (`FP16 bs=16`, $T_0 \le 71^\circ\text{C}$, $n=1$ pass, resident encoder):**
  - `xarray` (`973 ch`): CPU `0.54s` | CR Full `9.16s`, L30 `6.53s (1.40x)`, L20 `5.62s (1.63x)`, L10 `4.07s (2.25x)` | SR Full `9.74s`, L30 `7.21s (1.35x)`, L20 `6.27s (1.55x)`, L10 `4.69s (2.08x)`
  - `vuejs` (`1,278 ch`): CPU `0.79s` | CR Full `11.78s`, L30 `3.66s (3.22x)`, L20 `2.36s (4.98x)`, L10 `1.68s (7.00x)` | SR Full `11.90s`, L30 `3.67s (3.24x)`, L20 `2.37s (5.03x)`, L10 `1.69s (7.04x)`
  - `tokio` (`2,655 ch`): CPU `0.89s` | CR Full `27.19s`, L30 `7.96s (3.42x)`, L20 `6.85s (3.97x)`, L10 `3.55s (7.67x)` | SR Full `27.47s`, L30 `8.02s (3.43x)`, L20 `7.01s (3.92x)`, L10 `3.61s (7.61x)`
  - `django` (`3,294 ch`): CPU `3.34s` | CR Full `32.22s`, L30 `6.94s (4.64x)`, L20 `6.43s (5.01x)`, L10 `4.34s (7.43x)` | SR Full `32.36s`, L30 `6.90s (4.69x)`, L20 `6.49s (4.99x)`, L10 `4.37s (7.40x)`

---

## 6. Table 5 — Candidate-Generator Ablation (Family C, $m=6$)

- **CodeRank (`N=857`):**
  - `K=10`: `bm25_src` `80.9%` rec (`11.0/5.0%` ch) `0.6534` vs `bm25_ast` `87.2%` (`10.9/6.0%`) `0.6829` -> **`+0.0295`** `[+0.0137, +0.0459]`, $p=0.0006$, **$H=0.0036$**
  - `K=20`: `87.6%` (`18.0/9.4%`) `0.6715` vs `91.8%` (`18.5/11.0%`) `0.6903` -> **`+0.0187`** `[+0.0069, +0.0311]`, $p=0.0017$, **$H=0.0085$**
  - `K=30`: `90.3%` (`23.6/13.5%`) `0.6758` vs `93.7%` (`24.2/15.4%`) `0.6882` -> **`+0.0124`** `[+0.0026, +0.0229]`, $p=0.0147$, **$H=0.0441$**
- **SweRank (`N=450`):**
  - `K=10`: `76.4%` (`12.3/4.9%`) `0.6390` vs `83.1%` (`12.2/5.7%`) `0.6697` -> **`+0.0307`** `[+0.0094, +0.0529]`, $p=0.0047$, **$H=0.0188$**
  - `K=20`: `84.2%` (`19.6/9.1%`) `0.6677` vs `88.4%` (`20.2/10.7%`) `0.6862` -> `+0.0185` `[+0.0013, +0.0374]`, $p=0.0417$, $H=0.0834$
  - `K=30`: `87.1%` (`24.8/13.1%`) `0.6758` vs `90.4%` (`25.8/15.0%`) `0.6858` -> `+0.0100` `[-0.0034, +0.0247]`, $p=H=0.1610$

---

## 7. Table 6 & Table 7 — Regime OLS & Pre-Specified Routers (Family D, $m=24$)

- **Pooled OLS (`N=857`, $G=22$ repos):**
  - Univariate `log(1+n_code_repo)`: $b = -0.0326$, HC3 $p = 0.0760$ (Python-only $b = -0.0085$, $p = 0.698$).
  - Model A (controls): `log(1+n_code_repo)` $b = -0.0973$ (HC3 $p=0.0002$, cluster $t=-5.23$, $p<10^{-4}$, wild boot $p \le 10^{-4}$); `log(1+q_len)` $+0.0849$ ($p=0.0001$); `log(1+repo_tok)` $+0.0288$ ($p=0.0275$); `is_multiswe` $+0.0496$ ($p=0.1252$).
  - Model B (Repo FE): `log(1+n_code_repo)` $b = -0.0813$ (HC3 $p=0.0118$, cluster $t=-2.91$, $p=0.0084$, wild boot $p=0.0007$).
  - **Controlled subgroup fits:**
    - Python-only (`n=707`, 12 repos): Model A $b = -0.0869$ (`wild p = 0.0030`); Model B FE $b = -0.0676$ (`wild p = 0.0100`).
    - Polyglot-only (`n=150`, 10 repos): Model A $b = -0.1369$ (`wild p = 0.0016`); Model B FE $b = -0.1463$ (`wild p = 0.0016`).
- **Pre-Specified Routers (Held-out Verified OOD `407` & Multi-SWE `150`, Family D $m=24$):**
  - Every router vs. matched `Uniform Lazy-K` yields **$p_{\text{holm}} = 1.00$** with every 95% CI spanning zero (intervals $\pm 0.03$–$0.04$ MRR, excluding gains above $\sim 0.03$ MRR).
  - Descriptively, 2-Tier Gate avoids GPU calls on `70.5%` of Verified OOD (`287/407`; `65.9%` pooled, `565/857`) and beats matched-chunk random allocation on Verified OOD ($p_{\text{holm}} = 0.0216$), but loses `-0.0221` MRR vs. matched Uniform on Multi-SWE `SweRank`.
