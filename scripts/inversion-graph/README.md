# Import graph

Check for import cycles before and after the package changes in ADR-070. Run from the repository root with Git, a POSIX shell and awk.

```sh
out=$(mktemp -d)
sh scripts/inversion-graph/graph.sh . "$out"
cat "$out/scc-after.txt"
```

The script reads `HEAD`. Add `--worktree` before `.` to include edits to tracked files. Compare `scc.txt` with `scc-after.txt` to see which cycles remain after removing the inverted edges. The [reference](reference) is a historical snapshot at `84e547f`. Refresh it only for a deliberate baseline change.

## Floor

A failed or partial scan exits nonzero. Check the minimum counts in [graph.sh](graph.sh) before interpreting results. [map.awk](map.awk) maps package paths to their destinations. External tests compile separately, so their imports cannot form build cycles.

## Build contexts

| Constraint | Contexts |
| --- | --- |
| Empty or `all` | Native, Wasm |
| `integration` | Native |
| `js` or `wasm` | Wasm |
| OS, architecture or other tag, even negated | Native |

The awk scan supports the browser guards `js`, `wasm`, and `js && wasm`, and the native exclusions `!(js && wasm)`, `!js && !wasm`, and `!js && !(js && wasm)`. It rejects unfamiliar browser expressions such as `integration || (js && wasm)` to avoid silently dropping browser edges.

The [layout check](../../internal/layoutcheck/constraint.go) evaluates `&&` as intersection and `||` as union. Negation takes the complement unless the expression contains a platform or other plain tag, in which case it admits native. Malformed constraints and empty results fail the check.

## claims.tsv

Each row in [target-edges.tsv](target-edges.tsv) permits an edge. Each row in [inverted-edges.tsv](inverted-edges.tsv) forbids one. Cite the source line for each decision and keep the two sets disjoint.

In [claims.tsv](claims.tsv), record one tab-separated row per decision with the file kind (`target` or `inverted`), source, destination, context and step. Use `POST` for changes after S13. With `phase: final`, every decision needs exactly one claim. Run `go test ./internal/layoutcheck` to check coverage.
