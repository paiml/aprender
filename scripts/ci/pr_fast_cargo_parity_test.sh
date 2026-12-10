#!/usr/bin/env bash
# Flag-parity case table for pr-fast (BUILD-PERF-002, paiml/infra#6745): every compile-side cargo call that scripts/ci/pr_fast_cargo.sh
# makes in SOME mode must name the SAME package set, or cargo's feature unification gives each call its own dependency
# build (measured in run 48496575166: the nextest call named 45 packages, the clippy/check/test calls 46, and the test
# profile was rebuilt 98 crates it had just built). Hermetic: a stub cargo records argv, nothing compiles.
#   bash scripts/ci/pr_fast_cargo_parity_test.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
t="$(mktemp -d "${TMPDIR:-/tmp}/pr-fast-parity.XXXXXX")"; trap 'rm -rf -- "${t:?}"' EXIT
pass=0 fail=0
ok() { pass=$((pass + 1)); }
no() { fail=$((fail + 1)); echo "FAIL $*"; }

# plan: SOME over four packages; aprender-compute is a dependency-only crate, as in the real workspace
P="$t/plan"; mkdir -p "$P" "$t/bin"
echo SOME > "$P/mode.txt"
cat > "$P/crates.txt" <<'EOF'
aprender-serve direct lib test
apr-cli direct bin lib
aprender-core dep lib
aprender-compute dep lib
EOF
echo "aprender-serve activation_parity" > "$P/tests.txt"

# stub cargo: records one line per call, exits 0
cat > "$t/bin/cargo" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CALLS"
EOF
chmod +x "$t/bin/cargo"
export CALLS="$t/calls.txt"; : > "$CALLS"
PATH="$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$P" > "$t/run.log" 2>&1 || { no "pr_fast_cargo.sh failed under the stub: $(tail -n 5 "$t/run.log")"; }

# package set of the calls that compile the shared dependency graph (clippy, check, nextest, test --no-run)
pset() { # line -> sorted -p names
  local w prev="" out=""
  for w in $1; do
    if [ "$prev" = -p ]; then out="$out $w"; fi
    prev="$w"
  done
  printf '%s\n' $out | LC_ALL=C sort -u | paste -sd' '
}
ref=""
while IFS= read -r line; do
  case "$line" in
    "clippy "*|"check "*|"nextest run "*|"test "*--no-run*)
      s="$(pset "$line")"
      if [ -z "$ref" ]; then ref="$s"; fi
      if [ "$s" = "$ref" ]; then ok; else no "package set differs: [$line] names [$s], first call named [$ref]"; fi
      ;;
  esac
done < "$CALLS"
[ -n "$ref" ] || no "no compile call recorded: $(cat "$CALLS")"

# the nextest call must not run aprender-compute's tests (its own call does), so the filter is in the same call
nx="$(grep '^nextest run ' "$CALLS" || true)"
if [ -n "$nx" ] && ! grep -q "not package(aprender-compute)" <<< "$nx"; then
  no "nextest call runs aprender-compute tests and the separate compute call runs them again"
else ok; fi
grep -qx 'test -p aprender-compute --lib --locked' "$CALLS" && ok || no "compute lib test call is missing"

echo "parity: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
