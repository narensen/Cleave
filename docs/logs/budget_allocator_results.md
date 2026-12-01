# Pre-Registered Budget-Allocator Router Evaluation (Log-Only Simulation)

## 1. Pre-Registered Criterion & Verdict

- **Pre-Registered Criterion:** A budget-allocator router earns its place only if, on **both** held-out splits (`Verified OOD` $n=407$ and `Multi-SWE` $n=150$) and **both** models (`CodeRankEmbed` on OOD+Multi-SWE; `SweRankEmbed-Small` on Multi-SWE), its MRR at matched mean issue-weighted chunk fraction is $\ge$ the interpolated `Uniform Lazy-K` frontier with paired 95% bootstrap CI lower bound $> -0.005$, AND it is strictly higher in at least one held-out split with CI excluding $0$ after single-family Holm--Bonferroni correction ($m = 24$ tests).
- **Verdict:** **FAIL — None of the candidate routers beat Uniform `Lazy-K` at matched chunk budgets.**
  - All four evaluated routers (`2-Tier Gate`, `(a) Static`, `(b) Adaptive`, `(c) Combined`) fail the pre-registered criterion (`p_holm = 1.0000` vs. Uniform across all held-out comparisons; paired CI lower bounds fall below `-0.005` on multiple held-out splits).
  - **Headline Implication:** Simple **Uniform `Lazy-K10` / `Lazy-K20`** (`10.9%–18.5%` issue-weighted / `6.0%–11.0%` chunk-weighted on `CodeRankEmbed`; `12.2%–20.2%` / `5.8%–10.7%` on `SweRankEmbed-Small`) already captures the full Pareto efficiency of lazy dense reranking without any budget-allocation router.

---

## 2. Frozen Thresholds & Tuning Provenance

All primary thresholds were tuned strictly within **SWE-bench Lite ($n=300$)** on `CodeRankEmbed` (without inspecting `Verified OOD` or `Multi-SWE`) and frozen:
- **Existing `2-Tier Gate`:** `K = 0` if `n_code_repo > 2 AND margin12 > 0.05`, else `K = 30`.
- **Router `(a)` Static (`f(n_code_repo, margin12)`):** `(tau1=1, tau2=3, d1=0.02, d2=0.08, K_hi=0, K_mid=10, K_tail=20)` — `K = 20` if `n_code_repo <= 1` or `margin12 <= 0.02`; `K = 0` if `n_code_repo > 3` and `margin12 > 0.08`; else `K = 10`.
- **Router `(b)` Adaptive (`top-10 -> top-30`):** Encode CPU Top-10 first; stop at `K = 10` if `s_(1) - s_(2) > 0.01`, else extend to `K = 30`.
- **Router `(c)` Combined (`Static + Adaptive`):** `(tau1=1, tau2=5, d2=0.15, K_hi=0, gamma=0.03)` — `K = 30` if `n_code_repo <= 1`; `K = 0` if `n_code_repo > 5` and `margin12 > 0.15`; otherwise adaptive `10 -> 30` with `gamma = 0.03`.
- **Exploratory (`SweRank-Lite`-tuned only, labeled separately):** Static `(2, 5, 0.02, 0.08, 10, 20, 30)`, Adaptive `gamma = 0.04`, Combined `(1, 5, 0.08, 5, 0.05)`.

---

## 3. Full Frontier & Router Comparison Tables

### 3.1 `CodeRankEmbed` ($N = 857$: Lite $300$, Verified OOD $407$, Multi-SWE $150$)

| Split ($n$) | Policy | `% Chunks` (iss / ch) | Acc@1 | Acc@5 | MRR | $\Delta$MRR vs. Uniform [95% CI] | $\Delta$MRR vs. Rand (`p_raw`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| **Lite ($300$)** | Uniform `K=0` / `K=3` / `K=5` | `0.0` / `2.9` / `4.6%` (iss) | 53.3 / 54.7 / 53.0 | 77.0 / 70.7 / 77.0 | .6306 / .6217 / .6359 | — | — |
| | Uniform `K=10` / `K=20` / `K=30` | `8.4` / `14.9` / `20.1%` (iss) | 54.0 / 54.0 / 54.0 | 82.7 / 84.3 / 84.7 | .6634 / .6683 / .6677 | (Full `100%`: 53.7 / 82.0 / .6598) | — |
| | `2-Tier Gate` | `6.9%` / `5.0%` | 56.7% | 79.3% | .6626 | `+0.0101 [-0.0190, +0.0403]` | `+0.0195` (`0.0451`) |
| | `Router (a) Static` | `5.3%` / `3.3%` | 57.0% | 81.0% | .6699 | `+0.0286 [+0.0023, +0.0554]` | `+0.0225` (`0.0337`) |
| | `Router (b) Adaptive` | `9.9%` / `6.3%` | 54.3% | 81.7% | .6669 | `+0.0024 [-0.0066, +0.0130]` | `+0.0029` (`0.6224`) |
| | `Router (c) Combined` | `9.5%` / `5.9%` | 57.3% | 81.7% | .6812 | `+0.0170 [-0.0063, +0.0405]` | `+0.0267` (`0.0054`) |
| **OOD ($407$)** | Uniform `K=0` / `K=3` / `K=5` | `0.0` / `3.3` / `5.2%` (iss) | 54.3 / 59.5 / 59.5 | 85.8 / 75.4 / 85.8 | .6716 / .6699 / .7101 | — | — |
| | Uniform `K=10` / `K=20` / `K=30` | `9.5` / `16.7` / `22.4%` (iss) | 60.0 / 60.0 / 59.5 | 89.7 / 90.7 / 89.7 | .7264 / .7292 / .7259 | (Full `100%`: 58.2 / 87.5 / .7110) | — |
| | `2-Tier Gate` | `7.5%` / `4.8%` | 60.2% | 88.5% | .7174 | `-0.0017 [-0.0307, +0.0270]` | `+0.0298` (`0.0009`) |
| | `Router (a) Static` | `5.7%` / `3.3%` | 60.2% | 88.2% | .7186 | `+0.0067 [-0.0193, +0.0323]` | `+0.0247` (`0.0102`) |
| | `Router (b) Adaptive` | `11.0%` / `7.2%` | 60.4% | 89.9% | .7289 | `+0.0019 [-0.0048, +0.0094]` | `+0.0025` (`0.5181`) |
| | `Router (c) Combined` | `10.4%` / `6.5%` | 60.9% | 89.2% | .7292 | `+0.0024 [-0.0174, +0.0217]` | `+0.0213` (`0.0170`) |
| **Multi ($150$)** | Uniform `K=0` / `K=3` / `K=5` | `0.0` / `8.0` / `11.8%` (iss) | 43.3 / 49.3 / 51.3 | 73.3 / 63.3 / 74.0 | .5479 / .5611 / .6059 | — | — |
| | Uniform `K=10` / `K=20` / `K=30` | `19.7` / `30.6` / `37.4%` (iss) | 50.7 / 52.0 / 52.0 | 72.7 / 77.3 / 78.0 | .6040 / .6285 / .6267 | (Full `100%`: 53.3 / 78.7 / .6420) | — |
| | `2-Tier Gate` | `22.1%` / `10.7%` | 50.7% | 75.3% | .6053 | `-0.0043 [-0.0444, +0.0343]` | `+0.0201` (`0.2085`) |
| | `Router (a) Static` | `19.9%` / `8.5%` | 49.3% | 74.7% | .5994 | `-0.0049 [-0.0412, +0.0321]` | `+0.0095` (`0.5160`) |
| | `Router (b) Adaptive` | `23.1%` / `12.2%` | 50.0% | 73.3% | .6032 | `-0.0085 [-0.0231, +0.0066]` | `-0.0045` (`0.6012`) |
| | `Router (c) Combined` | `27.2%` / `14.0%` | 52.0% | 77.3% | .6266 | `+0.0057 [-0.0216, +0.0321]` | `+0.0238` (`0.0816`) |
| **Pooled ($857$)** | Uniform `K=10` / `K=20` / `K=30` | `10.9` / `18.5` / `24.2%` (iss) | 56.2 / 56.5 / 56.2 | 84.2 / 86.1 / 85.9 | .6829 / .6903 / .6882 | (Full `100%`: 55.8 / 84.0 / .6810) | — |
| | `2-Tier Gate` / `(a)` / `(b)` / `(c)` | `9.9` / `8.1` / `12.8` / `13.0%` | 57.3 / 57.2 / 56.5 / 58.1 | 83.0 / 83.3 / 84.1 / 84.5 | .6786 / .6807 / .6852 / .6944 | `-.0007 / +.0080 / +.0005 / +.0095` | `p <= .0006` (Gate/a/c) |

### 3.2 `SweRankEmbed-Small` ($N = 450$: Lite $300$, Multi-SWE $150$)

| Split ($n$) | Policy | `% Chunks` (iss / ch) | Acc@1 | Acc@5 | MRR | $\Delta$MRR vs. Uniform [95% CI] | $\Delta$MRR vs. Rand (`p_raw`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| **Lite ($300$)** | Uniform `K=10` / `K=20` / `K=30` | `8.4` / `14.9` / `20.1%` (iss) | 59.0 / 59.3 / 59.3 | 83.3 / 86.0 / 86.3 | .6943 / .7059 / .7084 | (Full `100%`: 58.7 / 87.7 / .7113) | — |
| | `2-Tier Gate` | `6.9%` / `5.0%` | 56.7% | 79.0% | .6606 | `-0.0211 [-0.0468, +0.0054]` | `+0.0038` (`0.6877`) |
| | `Router (a)` / `(b)` / `(c)` `[CR-frozen]` | `5.3` / `9.7` / `9.6%` | 57.0 / 59.0 / 58.3 | 82.0 / 83.3 / 82.3 | .6721 / .6963 / .6859 | `+.0034 / -.0002 / -.0105` | `p >= 0.3620` |
| | `Router (a)` / `(b)` / `(c)` `[SR-Lite, expl.]` | `13.9` / `12.9` / `11.1%` | 60.0 / 59.0 / 58.7 | 84.7 / 85.7 / 83.0 | .7076 / .7061 / .6913 | `+.0036 / +.0038 / -.0077` | `p >= 0.2835` |
| **Multi ($150$)** | Uniform `K=10` / `K=20` / `K=30` | `19.7` / `30.6` / `37.4%` (iss) | 54.0 / 56.0 / 54.7 | 74.0 / 77.3 / 77.3 | .6206 / .6469 / .6407 | (Full `100%`: 56.0 / 79.3 / .6628) | — |
| | `2-Tier Gate` | `22.2%` / `10.7%` | 50.0% | 74.7% | .6045 | `-0.0221 [-0.0605, +0.0156]` | `+0.0127` (`0.4125`) |
| | `Router (a)` / `(b)` / `(c)` `[CR-frozen]` | `19.9` / `21.9` / `26.2%` | 50.7 / 53.3 / 54.0 | 75.3 / 74.0 / 77.3 | .6063 / .6215 / .6381 | `-.0146 / -.0045 / +.0017` | `p >= 0.0622` |
| | `Router (a)` / `(b)` / `(c)` `[SR-Lite, expl.]` | `30.7` / `28.8` / `28.1%` | 56.0 / 54.7 / 57.3 | 76.0 / 75.3 / 76.7 | .6472 / .6367 / .6572 | `+.0004 / -.0059 / +.0162` | `p = 0.0099` for `(c)` |
| **Pooled ($450$)** | Uniform `K=10` / `K=20` / `K=30` | `12.2` / `20.2` / `25.8%` (iss) | 57.3 / 58.2 / 57.8 | 80.2 / 83.1 / 83.3 | .6697 / .6862 / .6858 | (Full `100%`: 57.8 / 84.9 / .6951) | — |
| | `2-Tier` / `(a)` / `(b)` / `(c)` `[CR-frozen]` | `12.0` / `10.2` / `13.8` / `15.1%` | 54.4 / 54.9 / 57.1 / 56.9 | 77.6 / 79.8 / 80.2 / 80.7 | .6419 / .6502 / .6714 / .6699 | `-.0271 / -.0116 / -.0016 / -.0059` | `p >= 0.0745` |

---

## 4. Single-Family Holm--Bonferroni Results ($m = 24$ Held-Out Tests)

- **vs. Uniform `Lazy-K` (12 held-out tests across OOD CR, Multi CR, Multi SR):** Every single `p_holm = 1.0000` (minimum raw $p = 0.2642$; no router beats the interpolated uniform frontier with CI excluding 0).
- **vs. Matched-Chunk Random Allocation (`10,000` seeds, 12 held-out tests):** Only `2-Tier Gate` on `CodeRank Verified OOD` (`dMRR = +0.0298`, `p_raw = 0.0009`, `p_holm = 0.0216`) clears `p_holm < 0.05` against random permutation; all remaining held-out router-vs-random comparisons give `p_holm >= 0.2346`.

---

## 5. Caveats & Assumptions Logged

1. **Sequential/Adaptive Chunk Accounting:** Router `(b)` / `(c)` counts `chunks(top10)` if `top1 - top2` dense score gap on CPU Top-10 exceeds $\gamma$, and `chunks(top30)` otherwise (assuming Stage-1 encodings of Top-10 are reused when extending to Top-30; wall-clock overhead of two small GPU batches vs. one batch is not modeled in chunk counts).
2. **`len(top30) < 30` Repositories:** Across `196 / 857` issues in smaller repositories, `cleave locate --limit 30` returned `< 30` non-test production files; Uniform `K=30` naturally encodes all returned candidates (`100%` of `cleave` candidates).
3. **Lexical Tie-Alignment Fallback:** On `3 / 857` `CodeRank` and `2 / 450` `SweRank` issues (`django` locale files / `vuejs` / `cli`), identical BM25F tie ordering caused slight membership differences between `top30_ordered_chunks_857.jsonl` and `top30_scores`; missing entries were imputed with issue mean chunks per file and appended from `top30_scores`.
4. **`Uniform K=3` `Acc@5` Dip & Multiple Gold Files:** With `K=3`, candidate sets contain at most `3` files, capping `Acc@5 = Acc@3` (explaining why `K=3` Acc@5 sits below `K=0` CPU BM25F Acc@5 while `K=3` Acc@1 jumps ahead). Gold metrics use any-gold-file hit across issues with multiple ground-truth modified files.
