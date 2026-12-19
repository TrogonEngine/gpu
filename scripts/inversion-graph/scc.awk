# scc.awk — Tarjan SCC over the target graph, once per real build context.
# Input : src<TAB>dst<TAB>context<TAB>classes   (classes = N / INT / EXT combinations)
# Output: per context, the edge count and every SCC with size > 1.
#
# Unconstrained files participate in both native and browser builds.
# An edge belongs to the graph when at least one non-test (N) or internal-test (INT)
# file creates it. EXT-only edges come from `package foo_test` files, which Go builds
# as separate packages: they can break layering but never form an import cycle.

function ctxmask(ctx,   rest) {
  sub("^//go:build[[:space:]]+", "", ctx)
  if (ctx == "" || ctx == "all") return 3
  if (ctx == "wasm" || ctx == "js" || ctx == "js && wasm") return 2
  # Strip the browser exclusions used in native files. Reject other
  # browser expressions instead of losing a possible edge in the wasm graph.
  rest = ctx
  gsub(/!js && !\(js && wasm\)|!\(js && wasm\)|!js && !wasm/, "native", rest)
  if (rest ~ /(^|[^[:alnum:]_])(js|wasm)([^[:alnum:]_]|$)/ ||
      ctx ~ /![[:space:]]*[(]*[[:space:]]*(integration|!)/) {
    print "unsupported build context: " ctx > "/dev/stderr"
    invalid = 1
    exit 1
  }
  return 1
}

function strongconnect(v,   w, key, p, n, i, out) {
  idx[v] = counter; low[v] = counter; counter++
  stack[++sp] = v; onstack[v] = 1

  for (key in adj) {
    split(key, p, SUBSEP)
    if (p[1] != v) continue
    w = p[2]
    if (!(w in idx)) { strongconnect(w); if (low[w] < low[v]) low[v] = low[w] }
    else if (onstack[w] && idx[w] < low[v]) low[v] = idx[w]
  }

  if (low[v] == idx[v]) {
    n = 0
    do { w = stack[sp--]; onstack[w] = 0; scc[++n] = w } while (w != v)
    if (n > 1) {
      out = ""
      for (i = 1; i <= n; i++) out = out (i > 1 ? " <-> " : "") scc[i]
      cycles++
      print "  CYCLE (" n " packages): " out
    }
  }
}

BEGIN { FS = "\t" }

# Bit helpers in POSIX awk: gawk's or()/and() do not exist in the BWK awk that
# macOS ships, and the gate runs on every CI leg.
function orb(a, b,   r, p) {
  r = 0; p = 1
  while (a > 0 || b > 0) { if (a % 2 || b % 2) r += p; a = int(a / 2); b = int(b / 2); p *= 2 }
  return r
}
function andb(a, b,   r, p) {
  r = 0; p = 1
  while (a > 0 && b > 0) { if (a % 2 && b % 2) r += p; a = int(a / 2); b = int(b / 2); p *= 2 }
  return r
}

{
  if ($1 == "" || $2 == "" || $1 == $2) next
  if ($4 !~ /(^|\+)N(\+|$)/ && $4 !~ /(^|\+)INT(\+|$)/) next   # EXT-only edge
  e[$1 SUBSEP $2] = e[$1 SUBSEP $2] " " ctxmask($3)
}

END {
  if (invalid) exit 1
  n = split("native wasm", BK, " ")
  for (bi = 1; bi <= n; bi++) {
    bit = 2 ^ (bi - 1)                                       # 1, 2
    delete adj; delete idx; delete low; delete stack; delete onstack; delete scc
    counter = 0; sp = 0; cycles = 0; edges = 0
    for (k in e) {
      split(k, p, SUBSEP)
      mask = 0
      m = split(e[k], mm, " ")
      for (i = 1; i <= m; i++) mask = orb(mask, mm[i])
      if (!andb(mask, bit)) continue
      adj[p[1] SUBSEP p[2]] = 1
      edges++
    }
    print "== context " BK[bi] " — " edges " edges =="
    if (edges == 0) { print "  (none)"; continue }
    for (k in adj) { split(k, p, SUBSEP); if (!(p[1] in idx)) strongconnect(p[1]) }
    if (cycles == 0) print "  acyclic (no SCC > 1)"
    total += cycles
  }
  print "== total cycles: " total " =="
}
