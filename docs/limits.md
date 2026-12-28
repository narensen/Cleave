# Limits

## Ranking

- **Cleave matches words.** A file that shares no terms with the query can't rank. Identifiers, option names and error names help most.
- **The query form matters.** Over 857 issues, picking up to 20 terms from the issue gave an MRR of 0.637. The raw first 1,500 characters gave 0.592.
- **Weights were tuned on SWE-bench Lite.** The other two issue sets were not used for tuning, though SWE-bench Verified shares its 12 Python projects with Lite.
- **Results are mostly Python.** 707 of the 857 issues are from Python projects. On the 150 Go, Rust and TypeScript issues, Cleave's lead over BM25 and over semble is within chance.
- **Test and example files are ranked down on purpose**, because fixes are rarely there.

## Parsing

- **Full parsers cover Python, TypeScript, JavaScript and Rust.** Other languages use a scan based on braces and indentation, so symbols and call edges are less complete there.
- **Files over 512 KB and vendored or build folders are skipped.**

## Context, impact and taint

- **Budgets are characters, not tokens.** Token counts are estimates (characters divided by 4).
- **`saved_pct` compares against sending every referenced file whole.** That makes savings look large, and it is not a comparison with another retrieval method.
- **Packed context is not a search method.** At the same number of characters, the next files in the ranking reached 75.5% file recall, against 55.1% for the packed context.
- **Impact follows resolved calls and imports.** Dynamic calls can be missed, and a name that several symbols share can link too much.
- **Taint tracing matches names.** Sources, sinks and sanitizers are fixed lists of words, followed along call edges. Treat its output as places to look, not as findings.

## Index

- **`.cleave/files/` is the source of truth.** The SQLite file beside it is a cache, and is rebuilt when it is missing, damaged or out of date.
- **The index is a snapshot.** After you edit files, run `cleave build` or `cleave update` again. `cleave verify <dir>` lists stale files and exits with 1 if there are any.
