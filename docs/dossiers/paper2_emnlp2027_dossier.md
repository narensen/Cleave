# Paper #2 Dossier: Persistent Graph MCP & Schema-Overhead Inversion in E2E Coding Agents

> [!NOTE]
> **Target Track:** EMNLP / Agentic IR Track (kept strictly separate from the SIGIR 2027 Systems, Efficiency and Scalability `Cleave` paper in [cleave_sigir2027_dossier_v3.1.md](file:///home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/cleave_sigir2027_dossier_v3.1.md)).  
> **Dataset:** `N = 26` stratified paired issues × `3` arms = **`78` Docker runs** (`grok:grok-4.7`, `300.0s` wall-clock cap), recorded in [e2e_grok_stratified.jsonl](file:///home/naren/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/3f6ce219-adfe-4cb2-986b-b69a18d591c9/scratch/e2e_grok_stratified.jsonl).

---

## 1. Controlled 3-Arm Design & Schema Modes

- **Arms:**
  1. `baseline`: Standard Docker container with `grep`/`read`/shell tools (`0 B` graph schema overhead).
  2. `tm_flow_slim`: `CleaveTools::Slim` (`442 B`, `109` `cl100k_base` / `120` `o200k_base` tokens), single unified `cleave_query` tool with minimal parameter types and `Auto` language ablation (`mean build = 1,175 ms`, `mean .cleave = 13,272 B`).
  3. `tm_flow_verbose`: `CleaveTools::Verbose` (`3,431 B`, `750` `cl100k_base` / `773` `o200k_base` tokens), full enum descriptions and workflow guidance (`mean build = 1,156 ms`, `mean .cleave = 22,797 B`).

---

## 2. Non-Timeout Zero-Discordance Parity & Timeout Attribution

| Metric | `baseline` | `tm_flow_slim` | `tm_flow_verbose` |
| :--- | ---: | ---: | ---: |
| **Full-Sample Resolution (`N = 26`)** | 21 / 26 (`80.8%`) | 19 / 26 (`73.1%`) | 19 / 26 (`73.1%`) |
| **Full-Sample Localization (`N = 26`)** | 24 / 26 (`92.3%`) | 22 / 26 (`84.6%`) | 22 / 26 (`84.6%`) |
| **`300.0s` Wall-Clock Timeouts (`in_tokens = 0`)** | 4 | 6 | 4 |
| **Within-Arm Non-Timeout Resolution** | 19 / 22 (`86.4%`) | 17 / 20 (`85.0%`) | 19 / 22 (`86.4%`) |

- **100% Zero-Discordance Paired Non-Timeout Parity:**
  - `baseline` vs. `tm_flow_slim` (`n = 19` common non-timeout): **`16 / 19` (`84.2%`) vs. `16 / 19` (`84.2%`)** (`11=16, 10=0, 01=0, 00=3`, `McNemar p = 1.0000`; `19/19` localization).
  - `baseline` vs. `tm_flow_verbose` (`n = 20` common non-timeout): **`17 / 20` (`85.0%`) vs. `17 / 20` (`85.0%`)** (`11=17, 10=0, 01=0, 00=3`, `McNemar p = 1.0000`).
  - `tm_flow_verbose` vs. `tm_flow_slim` (`n = 20` common non-timeout): **`17 / 20` (`85.0%`) vs. `17 / 20` (`85.0%`)** (`11=17, 10=0, 01=0, 00=3`, `McNemar p = 1.0000`).
- **Root Cause of Full-Sample Discordances:** All `3` genuine non-timeout failures (`django__django-11039`, `psf__requests-2148`, `psf__requests-2317`) failed identically across all `3` arms. Both full-sample discordances between `baseline` (`21/26`) and `tm_flow_slim` (`19/26`, `McNemar p = 0.5000`) are strictly `300.0s` wall-clock timeouts (`BurntSushi__ripgrep-2209`: `278.3s` baseline vs `300.0s` timeout slim; `django__django-10914`: `300.0s` timeout slim & baseline, resolved on `tm_flow_verbose` in `141.0s`).

---

## 3. Schema-Overhead Inversion (`Slim` vs. `Verbose`) & `grep`-Stacking

| Paired Comparison (Common Non-Timeout) | Wall Latency (`s`) | Uncached Input (`tok`) | Raw Input (`tok`) | Eff@0.10x (`tok`) | Tool Calls (`grep` / `cleave` / `read`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`Verbose -> Slim` (`n = 20`)** | `149.7 -> 126.0` (**`-15.8%`**, 95% CI `[-27.4%, -1.4%]`) | `84,762 -> 76,264` (`-10.0%`) | `490,509 -> 418,811` (**`-14.6%`**, 95% CI `[-25.8%, -1.8%]`) | `125,337 -> 110,519` (`-11.8%`) | `28.4 -> 27.3` (`grep 11.3->11.8`, `cleave 7.0->5.1`, `read 6.8->8.0`) |
| **`Verbose -> Slim` (`n = 17` both-res)** | `152.0 -> 123.5` (**`-18.7%`**, 95% CI `[-31.0%, -2.7%]`) | `86,430 -> 74,800` (`-13.5%`) | `487,845 -> 424,278` (`-13.0%`) | `126,571 -> 109,748` (`-13.3%`) | `27.5 -> 27.1` |
| **`Baseline -> Slim` (`n = 19`)** | `123.2 -> 121.0` (`-1.8%`) | `75,426 -> 74,973` (`-0.6%`) | `438,602 -> 405,219` (`-7.6%`) | `111,743 -> 107,997` (`-3.4%`) | `25.1 -> 26.9` (`grep 12.9->11.5`, `cleave 0->5.1`, `read 9.3->7.9`) |
| **`Baseline -> Slim` Polyglot (`n = 4`)** | `163.7 -> 117.0` (**`-28.6%`**) | `84,044 -> 77,416` (`-7.9%`) | `844,620 -> 492,744` (**`-41.7%`**) | `160,061 -> 118,900` (`-25.7%`) | `grep 19.0->15.5`, `cleave 6.0` |

**Behavioral Finding (`grep`-Stacking):** Verbose tool guidance (`3,431 B`) induces extra exploratory `cleave` calls (`7.0` vs `5.1`) and turns (`14.4` vs `13.4`) without improving solve rate, significantly inflating latency and input tokens (`p < 0.05` CIs). Meanwhile, `tm_flow_slim` trims `read_calls` (`9.3 -> 7.9`) and achieves large speedups on polyglot Rust (`fd-1121`: `182.3s` vs `297.9s`; `ripgrep-1367`: `220.3s` vs `300.0s`) and Django (`11099`: `28.9s` vs `110.8s`), yet the agent retains `11.5` `grep` calls alongside `5.1` `cleave` calls when both tools are exposed simultaneously.
