# Repository Map & Reproduction Commands

## 1. Key Paths in This Repository

| Path | Description |
| --- | --- |
| `paper/main.tex` | Master SIGIR 2027 ACM `sigconf` manuscript (double-anonymous, 7 tables, 2 vector PDF figures, 42 citations). |
| `paper/references.bib` | Verified BibTeX bibliography (43 entries, 42 cited). |
| `paper/figures/fig1_cold_frontier.pdf` | Uniform Lazy-$K$ MRR frontier + `bm25_src` + 2-Tier Gate vector PDF (`7.0 x 2.55 in`). |
| `paper/figures/fig2_cold_wallclock.pdf` | 4-repo back-to-back FP16 `bs=16` cold end-to-end latency vector PDF (`7.0 x 2.38 in`). |
| `docs/scripts/make_sigir_figures.py` | Regenerates both ACM vector PDFs from `docs/logs/reconciled_final_tables.json`. |
| `docs/scripts/reconcile_final_tables.py` | Canonical log reconciliation script producing `docs/logs/reconciled_final_tables.json`. |
| `docs/scripts/wild_bootstrap_ols.py` | 22-repo Rademacher wild cluster bootstrap ($B=9999$, `seed=42`) for Model A & Model B OLS. |
| `docs/scripts/bm25_src_lazy_ablation.py` | 6-test Holm Family C ablation (`bm25_src` vs `bm25_ast` lazy reranking). |
| `docs/scripts/budget_allocator_eval.py` | 24-test Holm Family D pre-specified router evaluation vs. matched Uniform & random allocation. |
| `docs/scripts/retime_k10_k20_k30_backtoback.py` | 4-repo back-to-back cooled (`T0 <= 71C`) `FP16 bs=16` timing benchmark. |
| `docs/logs/reconciled_final_tables.json` | Single source of truth for paper frontier, ablation, router, and Oracle tables. |
| `docs/logs/*.jsonl` | Raw per-issue evaluation logs across all 857 issues (Lite `300`, Verified OOD `407`, Multi-SWE `150`). |
| `docs/dossiers/cleave_sigir2027_dossier_v3.2.md` | Full offline dossier (note: `paper/main.tex` supersedes earlier wording where refined in commits `5e93f8e..4176742`). |
| `docs/e2e/` | Parked Paper #2 Phase 1–2 E2E agent diagnostic & pre-registration (excluded from SIGIR 2027). |
| `src/` | 15.5K-LOC Rust source for `cleave` library, CLI, and stdio MCP server. |

---

## 2. Common Commands

### Rebuild Overleaf Upload Zip
```bash
cd paper
rm -f /tmp/cleave_sigir2027_overleaf.zip
zip -r /tmp/cleave_sigir2027_overleaf.zip \
  main.tex references.bib \
  figures/fig1_cold_frontier.pdf figures/fig2_cold_wallclock.pdf
```

### Regenerate ACM Vector Figures
```bash
python3 docs/scripts/make_sigir_figures.py
```

### Verify LaTeX Structure, Citations, Column Counts, and Double-Blind Anonymity
```bash
python3 - <<'PY'
import re, pathlib
paper_dir = pathlib.Path("paper")
tex = (paper_dir / "main.tex").read_text()
bib = (paper_dir / "references.bib").read_text()

stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
    k, n = m.group(1), m.group(2)
    if k == "begin": stack.append(n)
    else:
        assert stack and stack[-1] == n, f"Mismatched {n}"
        stack.pop()
assert not stack

bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cite_keys = {k.strip() for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", tex) for k in m.group(1).split(",")}
assert not (cite_keys - bib_keys), f"Missing bib keys: {cite_keys - bib_keys}"

labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
assert not (refs - labels), f"Missing labels: {refs - labels}"

for pat in [r"/home/", r"no measurable", r"pre-registered", r"helps polyglot", r"TensorRT"]:
    assert not re.findall(pat, tex, re.I), f"Forbidden pattern hit: {pat}"

print(f"ALL_CHECKS_PASSED ({len(cite_keys)} cited keys, {len(labels)} labels)")
PY
```

### Build Clean Anonymous SIGIR Supplementary Artifact Zip (Excludes `.git/`, `target/`, `grok-bot/`)
```bash
rm -f /tmp/cleave_sigir2027_anon_artifact.zip
zip -r /tmp/cleave_sigir2027_anon_artifact.zip \
  Cargo.toml Cargo.lock README.md src/ data/ paper/ docs/ \
  -x "docs/e2e/*" "*.pyc" "*__pycache__*"
```

### Git Policy for This Repo
- Repo-local identity is set to `Anonymous <anonymous@example.com>`.
- Make small local commits; **never push** unless explicitly instructed.
- Never share `.git/` history publicly for double-anonymous review (early commits predate anonymization).
