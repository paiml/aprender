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
# the memory the script watches while the check runs beside: a small planted figure, never this machine's own
export PR_FAST_MEMSTAT="$t/memstat"; printf 'anon 1\n' > "$PR_FAST_MEMSTAT"
ok() { pass=$((pass + 1)); }
no() { fail=$((fail + 1)); echo "FAIL $*"; }

# package set of a cargo line: the sorted -p names
pset() {
  local w prev="" out=""
  for w in $1; do
    if [ "$prev" = -p ]; then out="$out $w"; fi
    prev="$w"
  done
  printf '%s\n' $out | LC_ALL=C sort -u | paste -sd' '
}

# THE RULES, applied to one recorded argv file ($1). Prints each violation; returns non-zero if any rule is broken.
# A missing call is a violation, never a pass: an empty capture must not fall through to "ok".
check_calls() {
  local calls="$1" line s ref="" nx_n=0 tn_n=0 bad=0
  # `|| [ -n "$line" ]` keeps an unterminated last line; each nextest call is judged on its own line
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      "clippy "*|"check "*|"nextest run "*|"test "*--no-run*)
        s="$(pset "$line")"
        if [ -z "$ref" ]; then ref="$s"; fi
        if [ "$s" != "$ref" ]; then echo "package set differs: [$line] names [$s], first call named [$ref]"; bad=1; fi
        ;;
    esac
    case "$line" in
      "test "*"--tests --no-run"*) tn_n=$((tn_n + 1)) ;;
    esac
    case "$line" in
      "nextest run "*)
        nx_n=$((nx_n + 1))
        if grep -qE "not package\(aprender-compute\)|--exclude[= ]aprender-compute" <<< "$line"; then
          echo "nextest call must not exclude aprender-compute (BP-36): [$line]"; bad=1
        fi
        ;;
      "test -p aprender-compute --lib"*|"test -p aprender-compute --bins"*)
        echo "separate aprender-compute unit test call must not run (BP-36): [$line]"; bad=1
        ;;
    esac
  done < "$calls"
  if [ -z "$ref" ]; then echo "no compile call recorded"; bad=1; fi
  if [ "$nx_n" -eq 0 ]; then echo "nextest run call missing"; bad=1; fi
  if [ "$tn_n" -eq 0 ]; then echo "test --tests --no-run call missing"; bad=1; fi
  return "$bad"
}

# plan: SOME over four packages; aprender-compute is a dependency-only crate, as in the real workspace
P="$t/plan"; mkdir -p "$P" "$t/bin"
echo SOME > "$P/mode.txt"
cat > "$P/crates.txt" <<'EOF'
aprender-serve direct lib,test
apr-cli direct bin,lib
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

# case 1: the real recording obeys every rule
if out="$(check_calls "$CALLS")"; then ok; else no "real recording: $out"; fi

# case 2: the control fixture (nextest named, no compute filter, no separate compute call, same package set) passes
mkdir -p "$t/fx"
cat > "$t/fx/good.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
nextest run --profile ci -p a -p b -p compute --lib --bins --locked --no-tests=pass
check -p a -p b -p compute --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/good.txt")"; then ok; else no "control fixture should pass: $out"; fi

# case 3: nextest line dropped entirely must FAIL (the empty-capture defect passed this as ok)
cat > "$t/fx/no-nextest.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
check -p a -p b -p compute --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/no-nextest.txt")"; then no "dropped nextest line passed the parity check"; else ok; fi

# case 4: nextest with the compute filter must FAIL
cat > "$t/fx/with-filter.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
nextest run --profile ci -p a -p b -p compute --lib --bins -E not package(aprender-compute) --locked --no-tests=pass
check -p a -p b -p compute --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/with-filter.txt")"; then no "nextest with compute filter passed"; else ok; fi

# case 4b: separate compute lib test call must FAIL
cat > "$t/fx/sep-compute.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
nextest run --profile ci -p a -p b -p compute --lib --bins --locked --no-tests=pass
test -p aprender-compute --lib --locked
check -p a -p b -p compute --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/sep-compute.txt")"; then no "separate compute lib test call passed"; else ok; fi

# case 5: one call names a different package set must FAIL
cat > "$t/fx/skewed.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
nextest run --profile ci -p a -p b -p compute --lib --bins --locked --no-tests=pass
check -p a -p b --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/skewed.txt")"; then no "skewed package set passed"; else ok; fi

# case 6: two nextest calls, the second with the compute filter, must FAIL (a joined grep passed this)
cat > "$t/fx/two-nextest.txt" <<'EOF'
clippy -p a -p b -p compute --lib --bins --locked -- -D warnings
nextest run --profile ci -p a -p b -p compute --lib --bins --locked --no-tests=pass
nextest run --profile ci -p a -p b -p compute --lib --bins -E not package(aprender-compute) --locked --no-tests=pass
check -p a -p b -p compute --all-targets --locked
test -p a -p b -p compute --tests --no-run --locked
EOF
if out="$(check_calls "$t/fx/two-nextest.txt")"; then no "second nextest call with the filter passed"; else ok; fi

# case 7: the last line has no trailing newline and names a wrong package set; it must FAIL (a bare read dropped it)
printf '%s\n' 'clippy -p a -p b -p compute --lib --bins --locked' 'nextest run --profile ci -p a -p b -p compute --lib --bins --locked' > "$t/fx/no-eol.txt"
printf '%s' 'check -p a -p b --all-targets --locked' >> "$t/fx/no-eol.txt"
if out="$(check_calls "$t/fx/no-eol.txt")"; then no "unterminated wrong-set last line passed"; else ok; fi

# cases 8-11: pr_fast_cargo.sh must act on every row of a plan whose last line is unterminated, or whose lines end in CRLF.
# Each plan runs the real script under the stub; the call that row owes must be recorded.
run_plan() { # $1 name, $2 crates.txt, $3 tests.txt (printf %b escapes)
  local d="$t/plan-$1"
  mkdir -p "$d"; echo SOME > "$d/mode.txt"
  printf '%b' "$2" > "$d/crates.txt"; printf '%b' "$3" > "$d/tests.txt"
  : > "$t/calls-$1.txt"
  CALLS="$t/calls-$1.txt" PATH="$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$d" > "$t/run-$1.log" 2>&1
}
expect_call() { # $1 name, $2 exact recorded line
  if grep -qxF -- "$2" "$t/calls-$1.txt"; then ok; else no "$1: [$2] not run; recorded: $(cat "$t/calls-$1.txt")"; fi
}
CRATES_OK='aprender-serve direct lib,test\napr-cli direct bin,lib\naprender-core dep lib\naprender-compute dep lib\n'
TESTS_OK='aprender-serve activation_parity\n'
NEXTEST_COMPUTE='nextest run --profile ci -p aprender-serve -p apr-cli -p aprender-core -p aprender-compute --lib --bins --locked --no-tests=pass'
INTEG='test -p aprender-serve --test activation_parity --locked'

run_plan crates-eof 'aprender-serve direct lib,test\napr-cli direct bin,lib\naprender-core dep lib\naprender-compute dep lib' "$TESTS_OK" || no "crates-eof: pr_fast_cargo.sh failed"
expect_call crates-eof "$NEXTEST_COMPUTE"
expect_call crates-eof "$INTEG"

run_plan tests-eof "$CRATES_OK" 'aprender-serve activation_parity' || no "tests-eof: pr_fast_cargo.sh failed"
expect_call tests-eof "$INTEG"

run_plan crates-crlf 'aprender-serve direct lib,test\r\napr-cli direct bin,lib\r\naprender-core dep lib\r\naprender-compute dep lib\r\n' "$TESTS_OK" || no "crates-crlf: pr_fast_cargo.sh failed"
expect_call crates-crlf "$NEXTEST_COMPUTE"
expect_call crates-crlf "$INTEG"

run_plan tests-crlf "$CRATES_OK" 'aprender-serve activation_parity\r\n' || no "tests-crlf: pr_fast_cargo.sh failed"
expect_call tests-crlf "$INTEG"

# cases 12-15: a row ending in several CRs is still read whole; a row the script cannot read fails closed, naming file and line.
run_plan crates-crcr 'aprender-serve direct lib,test\r\r\napr-cli direct bin,lib\r\naprender-core dep lib\r\naprender-compute dep lib\r\r\n' "$TESTS_OK" || no "crates-crcr: pr_fast_cargo.sh failed"
expect_call crates-crcr "$NEXTEST_COMPUTE"
expect_call crates-crcr "$INTEG"

run_plan tests-crcr "$CRATES_OK" 'aprender-serve activation_parity\r\r\n' || no "tests-crcr: pr_fast_cargo.sh failed"
expect_call tests-crcr "$INTEG"

if run_plan role-typo 'aprender-serve Direct lib,test\napr-cli direct bin,lib\naprender-core dep lib\naprender-compute dep lib\n' "$TESTS_OK"; then
  no "role typo 'Direct' exited 0 (the integration test is dropped silently)"
elif grep -qF 'crates.txt line 1:' "$t/run-role-typo.log"; then ok
else no "role typo: exit was non-zero but the log does not name crates.txt line 1: $(cat "$t/run-role-typo.log")"; fi

if run_plan tests-unparsable "$CRATES_OK" 'aprender-serve\n'; then
  no "unparsable tests.txt row exited 0"
elif grep -qF 'tests.txt line 1:' "$t/run-tests-unparsable.log"; then ok
else no "unparsable tests.txt row: exit was non-zero but the log does not name tests.txt line 1: $(cat "$t/run-tests-unparsable.log")"; fi

# cases 16-23: every field of every row is whitelisted; a row outside the planner's shape fails closed, naming file and line.
reject() { # $1 name, $2 crates.txt, $3 tests.txt, $4 the file the message must name
  if run_plan "$1" "$2" "$3"; then no "$1: exited 0; a row the script cannot read must fail closed"
  elif grep -qF "$4 line" "$t/run-$1.log"; then ok
  else no "$1: exit non-zero but the log does not name $4 line: $(cat "$t/run-$1.log")"; fi
}
REST_OK='apr-cli direct bin,lib\naprender-core dep lib\naprender-compute dep lib\n'
reject crates-tests-typo "aprender-serve direct lib,tests\n$REST_OK" "$TESTS_OK" crates.txt
reject crates-cr-in-kinds "aprender-serve direct lib\r,test\n$REST_OK" "$TESTS_OK" crates.txt
reject crates-empty-token "aprender-serve direct lib,,test\n$REST_OK" "$TESTS_OK" crates.txt
reject crates-no-kinds "aprender-serve direct\n$REST_OK" "$TESTS_OK" crates.txt
# the old space-separated shape (`lib test`) is NOT accepted by design: the planner writes one comma-joined field
reject crates-space-kinds "aprender-serve direct lib test\n$REST_OK" "$TESTS_OK" crates.txt
reject tests-space "$CRATES_OK" 'aprender-serve activation parity\n' tests.txt
reject tests-bad-name "$CRATES_OK" 'aprender-serve act;ivation\n' tests.txt

# cases 24-29: every tests.txt row is consumed exactly once or rejected; a leading dash is never a name (cargo would read
# it as a flag: `--workspace` makes the call cover the whole workspace and bypass the exclusions).
reject tests-unconsumed "$CRATES_OK" 'aprender-serve activation_parity\naprender-core some_test\n' tests.txt
reject crates-dash-flag "--workspace direct lib\n$REST_OK" "$TESTS_OK" crates.txt
reject tests-dash-pkg "$CRATES_OK" '--workspace activation_parity\n' tests.txt
reject tests-dash-test "$CRATES_OK" 'aprender-serve --activation\n' tests.txt
reject crates-dup "aprender-serve direct lib,test\naprender-serve direct lib,test\n$REST_OK" "$TESTS_OK" crates.txt
reject tests-dup "$CRATES_OK" 'aprender-serve activation_parity\naprender-serve activation_parity\n' tests.txt

# cases 30-35: aprender-compute's row is honoured like every other: its lib and bin unit tests run inside nextest
# (never in a separate compute call), and its listed test targets run as well.
absent() { # $1 name, $2 exact line that must NOT be recorded
  if grep -qxF -- "$2" "$t/calls-$1.txt"; then no "$1: [$2] ran unexpectedly"; else ok; fi
}
COMP_TESTS='aprender-compute some_t\n'
run_plan compute-lib-bin-test 'aprender-compute direct lib,bin,test\naprender-core dep lib\n' "$COMP_TESTS" || no "compute-lib-bin-test: pr_fast_cargo.sh failed"
expect_call compute-lib-bin-test 'nextest run --profile ci -p aprender-compute -p aprender-core --lib --bins --locked --no-tests=pass'
absent compute-lib-bin-test 'test -p aprender-compute --lib --bins --locked'
expect_call compute-lib-bin-test 'test -p aprender-compute --test some_t --locked'
run_plan compute-bin-only 'aprender-compute direct bin,test\n' "$COMP_TESTS" || no "compute-bin-only: pr_fast_cargo.sh failed"
expect_call compute-bin-only 'nextest run --profile ci -p aprender-compute --bins --locked --no-tests=pass'
absent compute-bin-only 'nextest run --profile ci -p aprender-compute --lib --bins --locked --no-tests=pass'
absent compute-bin-only 'test -p aprender-compute --bins --locked'
expect_call compute-bin-only 'test -p aprender-compute --test some_t --locked'
run_plan compute-lib 'aprender-compute dep lib\naprender-core dep lib\n' '' || no "compute-lib: pr_fast_cargo.sh failed"
expect_call compute-lib 'nextest run --profile ci -p aprender-compute -p aprender-core --lib --locked --no-tests=pass'
absent compute-lib 'test -p aprender-compute --lib --locked'
run_plan compute-bin 'aprender-compute dep bin\n' '' || no "compute-bin: pr_fast_cargo.sh failed"
expect_call compute-bin 'nextest run --profile ci -p aprender-compute --bins --locked --no-tests=pass'
absent compute-bin 'test -p aprender-compute --bins --locked'

# cases 36-39 (#7073): a DIRECTLY changed apr-cli owes the root e2e tests, which start the built `apr`, in the same call ALL
# mode makes, after its own integration tests. The planner cannot list them: tests.txt drops targets with required-features.
E2E='test -p aprender --tests --locked'
run_plan apr-direct 'apr-cli direct bin,lib,test\naprender dep bin,lib,test\n' 'apr-cli cli_commands\n' || no "apr-direct: pr_fast_cargo.sh failed"
expect_call apr-direct 'test -p apr-cli --test cli_commands --locked'
expect_call apr-direct "$E2E"
run_plan apr-direct-no-tests 'apr-cli direct bin,lib\naprender dep bin,lib,test\n' '' || no "apr-direct-no-tests: pr_fast_cargo.sh failed"
expect_call apr-direct-no-tests "$E2E"
run_plan apr-dep 'aprender-serve direct lib,test\napr-cli dep bin,lib,test\naprender dep bin,lib,test\n' "$TESTS_OK" || no "apr-dep: pr_fast_cargo.sh failed"
absent apr-dep "$E2E"
# a failing e2e run fails the script
cat > "$t/bin-red" <<'STUB'
#!/usr/bin/env bash
[ "$*" != 'test -p aprender --tests --locked' ] || exit 101
STUB
mkdir -p "$t/redbin"; mv -- "$t/bin-red" "$t/redbin/cargo"; chmod +x "$t/redbin/cargo"
if PATH="$t/redbin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-apr-direct" > "$t/run-e2e-red.log" 2>&1; then
  no "a failing root e2e run exited 0"
else ok; fi

# cases 40-41: the tests pr-fast starts call jq (apr-cli's canaries), so the pr-fast image must carry it. Planted: a jq that
# does not run. The script refuses by name, before any cargo call.
mkdir -p "$t/nojq"; printf '#!/bin/sh\nexit 127\n' > "$t/nojq/jq"; chmod +x "$t/nojq/jq"
: > "$t/calls-nojq.txt"
if CALLS="$t/calls-nojq.txt" PATH="$t/nojq:$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$P" > "$t/run-nojq.log" 2>&1; then
  no "a container without jq exited 0"
elif grep -qF 'no jq in this container' "$t/run-nojq.log"; then ok
else no "a container without jq failed for another reason: $(cat "$t/run-nojq.log")"; fi
if [ -s "$t/calls-nojq.txt" ]; then no "a container without jq still ran cargo: $(cat "$t/calls-nojq.txt")"; else ok; fi

# cases 42-54 (#7073): pr-fast runs on a `cp -a` copy of the checkout. Every file of a copy looks changed to git until the
# index is refreshed, so the script refreshes the index of the copy once, and never the index of any other tree.
# Planted: a seat's own checkout, its copy, and a copy of a linked worktree, whose `.git` is a file that points back.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
planted_git() { git -C "$1" -c user.name=t -c user.email=t@example.invalid "${@:2}"; }
# stale: the file is the same and its stat data is not what the index holds (diff-files reads stat data only)
stale() { ! git -C "$1" diff-files --quiet; }
index_of() { cksum < "$(git -C "$1" rev-parse --absolute-git-dir)/index"; }
in_tree() { # $1 name, $2 the tree the script runs in, $3 the folder it is told is the copy
  : > "$t/calls-$1.txt"
  (cd "$2" && CALLS="$t/calls-$1.txt" PR_FAST_COPY_DIR="$3" PATH="$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$P") > "$t/run-$1.log" 2>&1
}
expect() { # $1 what, the rest: a command that must succeed
  local what="$1"; shift
  if "$@"; then ok; else no "$what"; fi
}
top="$(cd "$t" && pwd -P)"
git init -q --template= "$top/seat"
echo one > "$top/seat/a.txt"; touch -d '2020-01-01' "$top/seat/a.txt"
planted_git "$top/seat" add a.txt; planted_git "$top/seat" commit -q -m planted

cp -a "$top/seat" "$top/copy"
expect "planted: the copy must start stale" stale "$top/copy"
before="$(index_of "$top/seat")"
in_tree copy "$top/copy" "$top/copy" || no "copy: the script failed: $(tail -n 5 "$t/run-copy.log")"
if stale "$top/copy"; then no "copy: the index of the copy was not refreshed"; else ok; fi
expect "copy: the seat's index changed" [ "$(index_of "$top/seat")" = "$before" ]

# the seat's own checkout is not the copy
touch -d '2021-01-01' "$top/seat/a.txt"
before="$(index_of "$top/seat")"
in_tree own "$top/seat" "$top/copy" || no "own: the script failed: $(tail -n 5 "$t/run-own.log")"
expect "own: the index of the seat's checkout changed" [ "$(index_of "$top/seat")" = "$before" ]
expect "own: the log does not say the index was left" grep -qF 'git index not refreshed' "$t/run-own.log"

# a copy of a linked worktree: its `.git` file names a folder inside the seat's repository
planted_git "$top/seat" worktree add -q "$top/linked" -b other
cp -a "$top/linked" "$top/linked-copy"
before="$(index_of "$top/linked")"
in_tree linked "$top/linked-copy" "$top/linked-copy" || no "linked: the script failed: $(tail -n 5 "$t/run-linked.log")"
expect "linked: an index inside the seat's repository changed" [ "$(index_of "$top/linked")" = "$before" ]

# a GIT_INDEX_FILE from outside does not move the refresh to another index
cp -a "$top/seat" "$top/copy-env"
before="$(index_of "$top/seat")"
GIT_INDEX_FILE="$top/seat/.git/index" in_tree env "$top/copy-env" "$top/copy-env" || no "env: the script failed"
expect "env: the seat's index changed" [ "$(index_of "$top/seat")" = "$before" ]
if stale "$top/copy-env"; then no "env: the index of the copy was not refreshed"; else ok; fi

# git fails (a lock is left in the copy): the run goes on as before and says so
cp -a "$top/seat" "$top/copy-locked"; : > "$top/copy-locked/.git/index.lock"
in_tree locked "$top/copy-locked" "$top/copy-locked" || no "locked: a failed refresh stopped the run"
expect "locked: no warning in the log" grep -qF '::warning::pr-fast: git could not refresh' "$t/run-locked.log"
expect "locked: cargo did not run" [ -s "$t/calls-locked.txt" ]

# the folder the script takes for the copy is the folder the workflow copies to
expect "ci.yml no longer runs pr-fast in /tmp/workspace" grep -qF 'cd /tmp/workspace; exec bash scripts/ci/pr_fast_cargo.sh' "$here/../../.github/workflows/ci.yml"
expect "the script's copy folder is not /tmp/workspace" grep -qF 'PR_FAST_COPY_DIR:-/tmp/workspace' "$here/pr_fast_cargo.sh"

# cases 55-: the check of all targets runs beside clippy and the test build. It is still the same check and its failure
# still reds the job. It is read where it stood: in ALL before the first test, in SOME before the integration steps.
# The stub's check is slow (1 s), so "not waited for" shows.
mkdir -p "$t/sidebin"
cat > "$t/sidebin/cargo" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CALLS"
case "$1" in
  check)   # CHECK_HANGS: the check beside (it has --jobs) stays that many seconds, until something stops it
    if [ -n "${CHECK_HANGS:-}" ] && [[ " $* " == *" --jobs "* ]]; then echo check-said-early; echo "$$" > "$CALLS.pid"; sleep "$CHECK_HANGS"; fi
    sleep 1; echo "check-output target=${CARGO_TARGET_DIR:-unset}"; printf 'check-done\n' >> "$CALLS"; if [[ " $* " == *" --jobs "* ]]; then echo "${SAYS:-}"; else CHECK_RC="${ALONE_RC:-${CHECK_RC:-0}}"; fi; exit "${CHECK_RC:-0}" ;;
  clippy) echo "clippy target=${CARGO_TARGET_DIR:-unset}"
    if [ -n "${CHECK_HANGS:-}" ] && [ "${CLIPPY_RC:-0}" -ne 0 ]; then for _ in $(seq 300); do [ -s "$CALLS.pid" ] && break; sleep 0.1; done; fi
    exit "${CLIPPY_RC:-0}" ;;
esac
STUB
chmod +x "$t/sidebin/cargo"
GPU='--exclude aprender-gpu --exclude aprender-cuda-edge'
side() { # $1 name, $2 mode, $3 crates.txt, $4 check's exit code, $5 clippy's exit code; returns the script's exit code
  local d="$t/plan-$1"
  mkdir -p "$d"; echo "$2" > "$d/mode.txt"; printf '%b' "$3" > "$d/crates.txt"; : > "$d/tests.txt"; : > "$t/calls-$1.txt"
  CALLS="$t/calls-$1.txt" CHECK_RC="$4" CLIPPY_RC="$5" CARGO_TARGET_DIR="$t/tgt" PATH="$t/sidebin:$PATH" \
    bash "$here/pr_fast_cargo.sh" "$d" > "$t/run-$1.log" 2>&1
}
line_of() { grep -nE -- "$2" "$t/calls-$1.txt" | head -n 1 | cut -d: -f1 || true; } # no such line: empty, not an exit
CRATES_LIB='aprender-serve dep lib\naprender-core dep lib\n'
CRATES_TESTONLY='aprender-serve dep test\n'
for m in ALL SOME; do
  if side "green-$m" "$m" "$CRATES_LIB" 0 0; then ok; else no "green $m: $(cat "$t/run-green-$m.log")"; fi
  # the first step that must wait for the check, and what a failed check must therefore stop
  if [ "$m" = ALL ]; then next='^nextest run ' stops='^nextest run |^test -p aprender --tests'
  else next=' --tests --no-run' stops=' --tests --no-run|^test -p aprender --tests'; fi
  done_at="$(line_of "green-$m" '^check-done$')" run_at="$(line_of "green-$m" "$next")"
  if [ -n "$done_at" ] && [ -n "$run_at" ] && [ "$done_at" -lt "$run_at" ]; then ok
  else no "$m: the next step started before the check had ended: $(cat "$t/calls-green-$m.txt")"; fi
  if grep -qxF "check-output target=$t/tgt/pr-fast-check" "$t/run-green-$m.log" && grep -qxF "clippy target=$t/tgt" "$t/run-green-$m.log"; then ok
  else no "$m: the check needs its own target dir and its output in the log: $(cat "$t/run-green-$m.log")"; fi
  rc=0; side "red-$m" "$m" "$CRATES_LIB" 101 0 || rc=$?
  if [ "$rc" -eq 101 ]; then ok; else no "$m: a failed check must exit 101, got $rc: $(cat "$t/run-red-$m.log")"; fi
  if grep -qE -- "$stops" "$t/calls-red-$m.txt"; then no "$m: a step after a failed check ran: $(cat "$t/calls-red-$m.txt")"
  else ok; fi
  if grep -q '^check-output ' "$t/run-red-$m.log"; then ok; else no "$m: a failed check's output is missing from the log"; fi
  rc=0; side "clippy-red-$m" "$m" "$CRATES_LIB" 0 7 || rc=$?
  if [ "$rc" -eq 7 ]; then ok; else no "$m: a failed clippy must keep its exit code 7, got $rc"; fi
done
expect_call green-ALL "check --workspace $GPU --all-targets --locked --jobs 4"
expect_call green-ALL "test --workspace $GPU --lib --bins --locked --no-run"
expect_call green-SOME 'check -p aprender-serve -p aprender-core --all-targets --locked --jobs 4'
rc=0; side testonly-red SOME "$CRATES_TESTONLY" 101 0 || rc=$?
if [ "$rc" -eq 101 ]; then ok; else no "a plan with no lib or bin: a failed check must exit 101, got $rc: $(cat "$t/run-testonly-red.log")"; fi

# the brake: too much memory stops the check beside, and it runs again alone, before the tests; its verdict still counts.
# With no memory.stat to watch it runs only alone. "Alone" is the call without --jobs.
ALONE="check --workspace $GPU --all-targets --locked"
printf 'anon 30000000000\n' > "$t/memstat-full"
for want in 0 101; do
  rc=0; PR_FAST_MEMSTAT="$t/memstat-full" CHECK_HANGS=60 side "braked-$want" ALL "$CRATES_LIB" "$want" 0 || rc=$?
  if [ "$rc" -eq "$want" ] && grep -q '^brake: ' "$t/run-braked-$want.log"; then ok
  else no "braked, check exit $want: got $rc: $(cat "$t/run-braked-$want.log")"; fi
  expect_call "braked-$want" "$ALONE"
  done_at="$(line_of "braked-$want" '^check-done$')" run_at="$(line_of "braked-$want" '^nextest run ')"
  if [ "$want" -eq 0 ]; then
    if [ -n "$done_at" ] && [ -n "$run_at" ] && [ "$done_at" -lt "$run_at" ]; then ok
    else no "braked: the tests did not wait for the check run alone: $(cat "$t/calls-braked-0.txt")"; fi
  elif [ -z "$run_at" ]; then ok
  else no "braked and failed: the tests ran: $(cat "$t/calls-braked-$want.txt")"; fi
done
printf 'file 1\n' > "$t/memstat-no-anon"
for f in no-such-file memstat-no-anon; do
  if PR_FAST_MEMSTAT="$t/$f" side "$f" ALL "$CRATES_LIB" 0 0; then ok; else no "$f: $(cat "$t/run-$f.log")"; fi
  expect_call "$f" "$ALONE"
  absent "$f" "$ALONE --jobs 4"
done

# a setsid that is late: the brake's first kill hits no group, and it has to try again
real_setsid="$(command -v setsid)"
mkdir -p "$t/slowbin"
printf '#!/bin/sh\nsleep 3\nexec %s "$@"\n' "$real_setsid" > "$t/slowbin/setsid"
chmod +x "$t/slowbin/setsid"
rc=0; PATH="$t/slowbin:$PATH" PR_FAST_MEMSTAT="$t/memstat-full" CHECK_HANGS=60 side late-group ALL "$CRATES_LIB" 0 0 || rc=$?
if [ "$rc" -eq 0 ]; then ok; else no "late setsid: exit $rc: $(cat "$t/run-late-group.log")"; fi
expect_call late-group "$ALONE"

# a red step while the check runs beside: its exit code stays, what the check said is shown, and the check is stopped
gone() { # $1 a pid: true once that process has ended (a zombie has ended)
  local s
  for _ in $(seq 50); do
    s="$(awk '{ print $3 }' "/proc/$1/stat" 2>/dev/null || true)"
    case "$s" in ''|Z|X) return 0 ;; esac
    sleep 0.2
  done
  return 1
}
rc=0; CHECK_HANGS=60 side trapped ALL "$CRATES_LIB" 0 7 || rc=$?
if [ "$rc" -eq 7 ] && grep -qx check-said-early "$t/run-trapped.log"; then ok
else no "red clippy beside a running check: exit $rc: $(cat "$t/run-trapped.log")"; fi
if [ -s "$t/calls-trapped.txt.pid" ] && gone "$(cat "$t/calls-trapped.txt.pid")"; then ok; else no "the check beside outlived a red step"; fi

# the two groups together: the index of the copy (cases 42-54) is refreshed before the check beside starts. With a git
# that is slow to refresh, a check started first, or while the refresh runs, would see the stale index.
real_git="$(command -v git)"
mkdir -p "$t/ordbin"
printf '#!/bin/sh\ncase " $* " in *" update-index "*) sleep 2 ;; esac\nexec %s "$@"\n' "$real_git" > "$t/ordbin/git"
printf '#!/bin/sh\n[ "$1" != check ] || { git diff-files --quiet && echo fresh || echo stale; } >> "$SEEN"\n' > "$t/ordbin/cargo"
chmod +x "$t/ordbin/git" "$t/ordbin/cargo"
cp -a "$top/seat" "$top/copy-order"
expect "order: the copy must start stale" stale "$top/copy-order"
(cd "$top/copy-order" && SEEN="$t/seen-order" PR_FAST_COPY_DIR="$top/copy-order" PATH="$t/ordbin:$PATH" bash "$here/pr_fast_cargo.sh" "$P") > "$t/run-order.log" 2>&1 || no "order: the script failed: $(tail -n 5 "$t/run-order.log")"
expect "order: the check beside did not see a refreshed index: $(cat "$t/seen-order" 2>&1)" [ "$(cat "$t/seen-order")" = fresh ]

# job 160045497563: with no toolchain installed every cargo call installs it, and two at once break each other; so does this stub
mkdir -p "$t/tcbin"; cat > "$t/tcbin/cargo" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$TC/calls"; [ -e "$TC/done" ] && exit 0; mkdir "$TC/busy" 2>/dev/null || { echo overlap >> "$TC/calls"; exit 1; }
sleep 1; [ -z "${TC_FAILS:-}" ] || exit 1; : > "$TC/done"; rmdir "$TC/busy"
STUB
chmod +x "$t/tcbin/cargo"
fresh() { mkdir "$t/tc-$2"; TC="$t/tc-$2" BUILD_PERF_MARKS_FILE="$t/tc-$2/marks" PATH="$t/tcbin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-green-$1" > "$t/tc-$2/log" 2>&1; }
for m in ALL SOME; do
  if fresh "$m" "$m" && ! grep -qx overlap "$t/tc-$m/calls"; then ok; else no "toolchain $m: two installs at once: $(cat "$t/tc-$m/log")"; fi
  expect "toolchain $m: the first cargo call is not the install" [ "$(head -n 1 "$t/tc-$m/calls")" = --version ]
  expect "toolchain $m: no time marks of its own before the check" [ "$(awk '/rustup|check_start/ { printf "%s ", $2 }' "$t/tc-$m/marks")" = 'rustup_start rustup_end check_start ' ]
done
if ! TC_FAILS=1 fresh ALL fails && grep -qF '::error::rustup could not' "$t/tc-fails/log" && ! grep -qE '^(check|clippy) ' "$t/tc-fails/calls"; then ok; else no "toolchain: a failed install did not end the step"; fi
# a killed compiler leaves cargo at 101 (the three texts measured in the job's image): only the run alone counts; a plain error is red at once
for s in 'sccache: Compiler killed by signal 9' 'sccache: Compile terminated by signal 9' '(signal: 9, SIGKILL: kill)'; do
  if SAYS="$s" ALONE_RC=0 side oom ALL "$CRATES_LIB" 101 0 && grep -qxF -- "$ALONE" "$t/calls-oom.txt"; then ok; else no "killed compiler [$s]: no run alone: $(cat "$t/run-oom.log")"; fi; done
rc=0; SAYS='error[E0308]: mismatched types' ALONE_RC=0 side plain ALL "$CRATES_LIB" 101 0 || rc=$?; if [ "$rc" -eq 101 ] && ! grep -qxF -- "$ALONE" "$t/calls-plain.txt"; then ok; else no "an ordinary compile error must be red at once, got $rc"; fi
echo "parity: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
