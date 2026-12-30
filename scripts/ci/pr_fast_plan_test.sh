#!/usr/bin/env bash
# Case table for pr-fast (ORDER 222): scripts/ci/pr_fast_plan.sh (what a diff owes), scripts/ci/pr_fast_cargo.sh
# (what runs for it, and that no exit code is swallowed) and `bash -n` of the ci.yml run blocks of the jobs involved.
# Hermetic: a synthetic git repo and cargo metadata, a stub cargo. Needs bash, git, jq, yq.
#   bash scripts/ci/pr_fast_plan_test.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
t="$(mktemp -d "${TMPDIR:-/tmp}/pr-fast-test.XXXXXX")"; trap 'rm -rf -- "${t:?}"' EXIT
pass=0 fail=0
ok() { pass=$((pass + 1)); }
no() { fail=$((fail + 1)); echo "FAIL $*"; }

# --- synthetic workspace: root package aprender; leaf <- mid <- top; rootdep -> aprender; gpu has no dependent
R="$t/repo"; mkdir -p "$R"
pk() { # name dir kinds(space separated) deps...
  local n="$1" d="$2" k="$3"; shift 3
  jq -cn --arg n "$n" --arg m "$R/${d:+$d/}Cargo.toml" --arg k "$k" --arg deps "$*" \
    '{name:$n, manifest_path:$m, targets:($k|split(" ")|map({name:., kind:[.]})), dependencies:($deps|split(" ")|map(select(.!="")|{name:.}))}'
}
{
  pk aprender "" "lib bin test"
  for c in aprender-core aprender-compute aprender-contracts aprender-contracts-cli aprender-gpu aprender-cuda-edge apr-cli aprender-ci-tools aprender-orchestrate aprender-pv-grade aprender-qa-cli aprender-review-experiment aprender-serve aprender-test-lib; do
    pk "$c" "crates/$c" "lib test"
  done
  pk leaf crates/leaf "lib test"
  pk mid crates/mid "lib" leaf
  pk top crates/top "bin" mid
  pk rootdep crates/rootdep "lib" aprender
  jq -cn --arg m "$R/crates/leafg/Cargo.toml" '{name:"leafg", manifest_path:$m, dependencies:[], targets:[{name:"lib", kind:["lib"]}, {name:"plain", kind:["test"]}, {name:"gated", kind:["test"], "required-features":["bench-gates"]}]}'
} | jq -s '{packages:.}' > "$t/meta.json"
G() { git -C "$R" -c user.name=t -c user.email=t@t -c commit.gpgsign=false -c core.hooksPath=/dev/null "$@"; }
G init -q
mkdir -p "$R/crates/leaf/src" && echo a > "$R/crates/leaf/src/old.rs" && echo b > "$R/crates/leaf/src/moved.rs"
echo seed > "$R/seed"; G add -A; G commit -qm base; BASE="$(G rev-parse HEAD)"

plan() { # BASE HEAD -> $t/out
  rm -rf -- "${t:?}/out"
  ( cd "$R" && AFFECTED_META="$t/meta.json" AFFECTED_ROOT="$R" bash "$here/pr_fast_plan.sh" "$1" "$2" "$t/out" ) > "$t/plan.log" 2>&1
}
got() { # "MODE name:role ..." sorted
  local m; m="$(cat "$t/out/mode.txt")"
  echo "$m $(awk '{print $1 ":" $2}' "$t/out/crates.txt" | LC_ALL=C sort | paste -sd' ')" | sed 's/ *$//'
}
check_head() { # name want
  if plan "$BASE" HEAD && [ "$(got)" = "$2" ]; then ok; else no "$1: want [$2] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
  G reset -q --hard "$BASE"; G clean -qfdx
}
row() { # name want paths...
  local n="$1" want="$2" p; shift 2
  for p in "$@"; do mkdir -p "$R/$(dirname "$p")"; echo x >> "$R/$p"; done
  G add -A -f; G commit -qm c
  check_head "$n" "$want"
}
S="aprender-contracts:dep"
# must run
row "root bin" "SOME aprender:direct rootdep:dep" src/bin/apr.rs
row "root lib" "SOME aprender:direct rootdep:dep" src/lib.rs
row "root test" "SOME aprender:direct" tests/e2e_cli_t.rs
row "root test fixture is unmapped" ALL tests/fixtures/x.json
row "contracts yaml" "SOME aprender-contracts-cli:dep aprender-contracts:direct aprender-core:dep" contracts/x-v1.yaml
row "contracts binding" ALL contracts/binding.yaml
row "contracts build input" ALL contracts/kernel-fusion-v1.yaml
EV="apr-cli:dep aprender-ci-tools:dep aprender-contracts-cli:dep aprender-contracts:direct aprender-core:dep aprender-orchestrate:dep aprender-pv-grade:dep aprender-qa-cli:dep aprender-review-experiment:dep aprender-serve:dep aprender-test-lib:dep"
row "evidence json" "SOME $EV" evidence/crux/0.76.0/lambda-gpu.json
row "evidence build input" ALL evidence/verbs/refusals.json
row "evidence plus docs" "SOME $EV" docs/a.md evidence/crux/0.76.0/lambda-gpu.json
row "evidence plus crate" "SOME $EV leaf:direct mid:dep top:dep" evidence/crux/0.76.0/lambda-gpu.json crates/leaf/src/lib.rs
row "evidence plus unknown" ALL evidence/crux/0.76.0/lambda-gpu.json somewhere/else.bin
row "evidence plus root Cargo.toml" ALL evidence/crux/0.76.0/lambda-gpu.json Cargo.toml
row "evidence plus root Makefile" ALL evidence/crux/0.76.0/lambda-gpu.json Makefile
row "evidence plus root test fixture" ALL evidence/crux/0.76.0/lambda-gpu.json tests/fixtures/x.json
row "evidence plus root src" "SOME $EV aprender:direct rootdep:dep" evidence/crux/0.76.0/lambda-gpu.json src/lib.rs
# empty/stale/excluded-only EVIDENCE_READERS fail closed to ALL on evidence-only diffs
mkdir -p "$R/evidence/crux/0.76.0"; echo x > "$R/evidence/crux/0.76.0/lambda-gpu.json"
G add -A -f; G commit -qm ev
# default evidence diff emits aprender-contracts integration test target in tests.txt
if plan "$BASE" HEAD && grep -qx 'aprender-contracts test' "$t/out/tests.txt"; then ok
else no "default evidence diff tests.txt missing aprender-contracts test: $(cat "$t/out/tests.txt" 2>/dev/null)"; fi
# when aprender is in EVIDENCE_READERS, aprender is marked direct (preserving ALL-mode root --tests parity),
# emits aprender test in tests.txt, and does not spuriously promote aprender-contracts to direct
if AFFECTED_EVIDENCE_READERS="aprender apr-cli" plan "$BASE" HEAD \
  && [ "$(got)" = "SOME apr-cli:dep aprender-contracts:dep aprender:direct" ] \
  && grep -qx 'aprender test' "$t/out/tests.txt" \
  && ! grep -q '^aprender-contracts ' "$t/out/tests.txt"; then ok
else no "evidence with aprender reader: want [SOME apr-cli:dep aprender-contracts:dep aprender:direct + aprender test] got [$(got 2>/dev/null)] tests=[$(tr '\n' ';' <"$t/out/tests.txt" 2>/dev/null)]"; fi
# when EVIDENCE_READERS omits both aprender-contracts and aprender on an evidence-only diff, do not inject aprender-contracts as direct; fail closed to ALL
if AFFECTED_EVIDENCE_READERS="apr-cli" plan "$BASE" HEAD && [ "$(got)" = ALL ]; then ok
else no "evidence without aprender-contracts/aprender direct fails closed to ALL: got [$(got 2>/dev/null)]"; fi
# when EVIDENCE_READERS omits aprender-contracts beside a changed crate, aprender-contracts stays dep (not direct)
echo x >> "$R/crates/leaf/src/lib.rs"; G add -A -f; G commit -qm evleaf
if AFFECTED_EVIDENCE_READERS="apr-cli" plan "$BASE" HEAD \
  && [ "$(got)" = "SOME apr-cli:dep aprender-contracts:dep leaf:direct mid:dep top:dep" ]; then ok
else no "evidence without aprender-contracts beside leaf: want [SOME apr-cli:dep aprender-contracts:dep leaf:direct mid:dep top:dep] got [$(got 2>/dev/null)]"; fi
G reset -q --hard HEAD~1
for case_spec in \
  "empty EVIDENCE_READERS|" \
  "whitespace EVIDENCE_READERS|   " \
  "stale EVIDENCE_READERS|no-such-crate-8049" \
  "partially stale EVIDENCE_READERS|apr-cli no-such-crate-8049" \
  "excluded-only EVIDENCE_READERS|aprender-gpu"; do
  cname="${case_spec%%|*}"
  cval="${case_spec#*|}"
  if AFFECTED_EVIDENCE_READERS="$cval" plan "$BASE" HEAD && [ "$(got)" = ALL ]; then ok
  else no "$cname: want [ALL] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
done
# pr_fast_plan.sh line 104: jq failure during EVIDENCE_READERS metadata validation fails closed to ALL with "cannot validate"
mkdir -p "$t/fakejq"
real_jq="$(command -v jq)"
cat > "$t/fakejq/jq" <<EOF
#!/usr/bin/env bash
has_ev=0 has_file=0
for a in "\$@"; do
  [ "\$a" = "ev" ] && has_ev=1
  [ "\$a" = "$t/meta.json" ] && has_file=1
done
if [ "\$has_ev" = 1 ] && [ "\$has_file" = 1 ]; then
  echo "jq: simulated metadata validation failure" >&2
  exit 5
fi
exec "$real_jq" "\$@"
EOF
chmod +x "$t/fakejq/jq"
if PATH="$t/fakejq:$PATH" plan "$BASE" HEAD && [ "$(got)" = ALL ] && grep -q 'cannot validate EVIDENCE_READERS against cargo metadata' "$t/plan.log"; then ok
else no "cannot validate EVIDENCE_READERS: want [ALL + cannot validate] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
# pr_fast_plan.sh line 109: affected_set.sh omitting a buildable EVIDENCE_READERS crate fails closed to ALL with "reader ... missing"
mkdir -p "$t/stub/ci"
cp "$here/pr_fast_plan.sh" "$t/stub/ci/pr_fast_plan.sh"
cat > "$t/stub/affected_set.sh" <<'STUB'
#!/usr/bin/env bash
echo "aprender-contracts"
STUB
chmod +x "$t/stub/affected_set.sh"
rm -rf -- "${t:?}/out"
if ( cd "$R" && AFFECTED_META="$t/meta.json" AFFECTED_ROOT="$R" AFFECTED_EVIDENCE_READERS="apr-cli aprender-serve" bash "$t/stub/ci/pr_fast_plan.sh" "$BASE" HEAD "$t/out" ) > "$t/plan.log" 2>&1 \
  && [ "$(got)" = ALL ] && grep -q 'evidence reader apr-cli missing from affected_set output' "$t/plan.log"; then ok
else no "evidence reader missing from affected_set output: want [ALL + reader missing] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
# pr_fast_plan.sh: grep rc=2 and sort failure while parsing EVIDENCE_READERS must fail closed to ALL (never masked by || true)
cat > "$t/stub/affected_set.sh" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' aprender-contracts apr-cli aprender-serve
STUB
chmod +x "$t/stub/affected_set.sh"
mkdir -p "$t/fakeevgrep" "$t/fakeevsort"
real_grep="$(command -v grep)"
cat > "$t/fakeevgrep/grep" <<EOF
#!/usr/bin/env bash
for a in "\$@"; do
  if [ "\$a" = '^$' ]; then
    echo "grep: simulated error" >&2
    exit 2
  fi
done
exec "$real_grep" "\$@"
EOF
cat > "$t/fakeevsort/sort" <<'EOF'
#!/usr/bin/env bash
echo "sort: simulated error" >&2
exit 2
EOF
chmod +x "$t/fakeevgrep/grep" "$t/fakeevsort/sort"
rm -rf -- "${t:?}/out"
if ( cd "$R" && PATH="$t/fakeevgrep:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT="$R" AFFECTED_EVIDENCE_READERS="apr-cli aprender-serve" bash "$t/stub/ci/pr_fast_plan.sh" "$BASE" HEAD "$t/out" ) > "$t/plan.log" 2>&1 \
  && [ "$(got)" = ALL ] && grep -q 'grep failed parsing EVIDENCE_READERS' "$t/plan.log"; then ok
else no "grep rc=2 parsing EVIDENCE_READERS: want [ALL + grep failed] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
rm -rf -- "${t:?}/out"
if ( cd "$R" && PATH="$t/fakeevsort:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT="$R" AFFECTED_EVIDENCE_READERS="apr-cli aprender-serve" bash "$t/stub/ci/pr_fast_plan.sh" "$BASE" HEAD "$t/out" ) > "$t/plan.log" 2>&1 \
  && [ "$(got)" = ALL ] && grep -q 'sort failed deduplicating EVIDENCE_READERS' "$t/plan.log"; then ok
else no "sort failure deduplicating EVIDENCE_READERS: want [ALL + sort failed] got [$(got 2>/dev/null)] $(tail -n 3 "$t/plan.log")"; fi
G reset -q --hard "$BASE"; G clean -qfdx
row "transitive reverse deps" "SOME $S leaf:direct mid:dep top:dep" crates/leaf/src/lib.rs
row "crate integration test" "SOME $S mid:direct top:dep" crates/mid/tests/foo.rs
row "crate manifest" ALL crates/leaf/Cargo.toml
row "crate non-rs file" ALL crates/leaf/README.md
row "crate build.rs" ALL crates/leaf/build.rs
row "core crate" ALL crates/aprender-compute/src/lib.rs
row "only an excluded GPU crate" ALL crates/aprender-gpu/src/lib.rs
row "root Cargo.toml" ALL Cargo.toml
row "Cargo.lock" ALL Cargo.lock
row "toolchain" ALL rust-toolchain.toml
row "cargo config" ALL .cargo/config.toml
row "workflow" ALL .github/workflows/ci.yml
row "ci dir" ALL ci/sections.yml
row "scripts" ALL scripts/x.sh
row "unknown path" ALL somewhere/else.bin
row "unknown root file" ALL Makefile
row "unmapped crate dir" ALL crates/nomanifest/src/lib.rs
row "embedded doc" ALL docs/audits/prm-001/prereg.lock
row "docs plus a crate" "SOME $S leaf:direct mid:dep top:dep" docs/a.md crates/leaf/src/lib.rs
row "docs plus unknown" ALL docs/a.md somewhere/else.bin
# may be empty
row "docs only" NONE docs/a.md docs/sub/b.txt
row "root markdown and agent memory" NONE README.md .claude/x/y.md
# deletions and renames
G rm -q crates/leaf/src/old.rs; G commit -qm d; check_head "deleted source file" "SOME $S leaf:direct mid:dep top:dep"
mkdir -p "$R/docs"; G mv crates/leaf/src/moved.rs docs/moved.md; G commit -qm r; check_head "rename out of a crate" "SOME $S leaf:direct mid:dep top:dep"
G rm -q seed; G commit -qm s; check_head "deleted unknown file" ALL
G commit -qm e --allow-empty; check_head "empty diff" ALL
if plan 0000000000000000000000000000000000000000 HEAD; then no "bad base must exit non-zero"; else ok; fi

# --- pr_fast_cargo.sh with a stub cargo
mkdir -p "$t/bin"
cat > "$t/bin/cargo" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$CARGO_LOG"
echo "${CI-unset}" >> "$CARGO_LOG.ci"
echo "${RAYON_NUM_THREADS-unset}" >> "$CARGO_LOG.rayon"
case "$*" in *"${CARGO_FAIL:-@never@}"*) exit 7 ;; esac
case "$1" in tree) printf '%s\n' "${CARGO_TREE-}" ;; esac
STUB
chmod +x "$t/bin/cargo"
# the memory pr_fast_cargo.sh watches: planted, never this machine's own. With a figure the check runs beside (--jobs 4).
export PR_FAST_MEMSTAT="$t/memstat"; printf 'anon 1\n' > "$PR_FAST_MEMSTAT"
cargo_run() { # mode failpattern rows...
  rm -rf -- "${t:?}/p"; mkdir -p "$t/p"; echo "$1" > "$t/p/mode.txt"; local f="$2"; shift 2
  : > "$t/p/crates.txt"; [ "$#" -eq 0 ] || printf '%s\n' "$@" > "$t/p/crates.txt"
  : > "$t/cargo.log"; : > "$t/cargo.log.ci"; : > "$t/cargo.log.rayon"
  printf '%s\n' "${TESTS-leaf plain}" > "$t/p/tests.txt" # the plan's list: non-gated test targets per crate
  [ -z "${BENCHES+x}" ] || printf '%s\n' "$BENCHES" > "$t/p/benches.txt" # the plan's list: <crate> <bench> [<required-features>]
  [ -z "${CHANGED+x}" ] || printf '%s\n' "$CHANGED" > "$t/p/changed.txt"
  env -u CI -u RAYON_NUM_THREADS PATH="$t/bin:$PATH" CARGO_LOG="$t/cargo.log" CARGO_FAIL="$f" bash "$here/pr_fast_cargo.sh" "$t/p" > "$t/cargo.out" 2>&1
}
has() { if grep -qE -- "$2" "$t/cargo.log"; then ok; else no "$1: no cargo call matching [$2]"; fi; }
hasnot() { if grep -qE -- "$2" "$t/cargo.log"; then no "$1: cargo call matching [$2]"; else ok; fi; }
X='--exclude aprender-gpu --exclude aprender-cuda-edge'
if cargo_run ALL @never@; then ok; else no "ALL run"; fi
# `docker run` does not inherit the runner's CI; tests that need a host-installed binary read it
if grep -qx true "$t/cargo.log.ci" && ! grep -qvx true "$t/cargo.log.ci"; then ok; else no "cargo must see CI=true inside the container"; fi
# RAYON_NUM_THREADS defaults to 2 inside pr-fast to avoid 48-thread Rayon oversubscription on --cpus 8 runners
if grep -qx 2 "$t/cargo.log.rayon" && ! grep -qvx 2 "$t/cargo.log.rayon"; then ok; else no "cargo must see RAYON_NUM_THREADS=2 by default"; fi
# Explicit caller RAYON_NUM_THREADS override is honored
: > "$t/cargo.log.rayon"
if env -u CI RAYON_NUM_THREADS=4 PATH="$t/bin:$PATH" CARGO_LOG="$t/cargo.log" CARGO_FAIL=@never@ bash "$here/pr_fast_cargo.sh" "$t/p" > "$t/cargo.out" 2>&1 \
   && grep -qx 4 "$t/cargo.log.rayon" && ! grep -qvx 4 "$t/cargo.log.rayon"; then ok; else no "pr_fast_cargo.sh must honor caller RAYON_NUM_THREADS"; fi
has "ALL lint" "^clippy --workspace $X --lib --bins --locked -- -D warnings"
has "ALL tests" "^nextest run --profile ci --workspace $X --lib --bins --locked$"
hasnot "ALL has no separate compute call" "^test -p aprender-compute "
has "ALL root e2e" "^test -p aprender --tests --locked"
hasnot "ALL without changed.txt skips monorepo_invariants" "^test -p aprender-core --test monorepo_invariants "
has "ALL compile-only every target of the workspace" "^check --workspace $X --all-targets --locked --jobs 4$"
if CHANGED=$'Cargo.lock\nscripts/x.sh' cargo_run ALL @never@; then ok; else no "ALL run with non-workflow changed.txt"; fi
hasnot "ALL with non-workflow changes skips monorepo_invariants" "^test -p aprender-core --test monorepo_invariants "
if CHANGED=$'.github/workflows/ci.yml\nscripts/x.sh' cargo_run ALL @never@; then ok; else no "ALL run with workflow changed.txt"; fi
has "ALL with workflow change runs monorepo_invariants" "^test -p aprender-core --test monorepo_invariants --locked$"
if CHANGED='.github/workflows/ci.yml' cargo_run ALL "monorepo_invariants"; then no "ALL must fail when monorepo_invariants fails"; else ok; fi
if CHANGED='.github/workflows/ci.yml' cargo_run ALL "-p aprender --tests"; then no "ALL must fail when root e2e fails (workflow changed)"; else ok; fi
hasnot "ALL skips monorepo_invariants after root e2e fails" "^test -p aprender-core --test monorepo_invariants "
rows=("leaf direct lib,test" "top dep bin" "aprender-compute dep lib,test")
if cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run"; fi
has "SOME lint" "^clippy -p leaf -p top -p aprender-compute --lib --bins --locked -- -D warnings"
has "SOME lib+bin tests name the same packages as every compile call (compute included)" "^nextest run --profile ci -p leaf -p top -p aprender-compute --lib --bins --locked --no-tests=pass$"
hasnot "SOME nextest does not filter out compute" "not package\\(aprender-compute\\)"
hasnot "SOME has no separate compute call" "^test -p aprender-compute --lib"
has "SOME compiles all test targets" "^test -p leaf -p top -p aprender-compute --tests --no-run --locked"
has "SOME compile-only every target incl. examples and benches" "^check -p leaf -p top -p aprender-compute --all-targets --locked --jobs 4$"
has "SOME runs the non-gated test targets of changed crates" "^test -p leaf --test plain --locked$"
hasnot "SOME never uses a --test glob" "--test \*"
# with the plan's bench list, check covers only what no other phase compiles: examples and the named benches. The lib,
# bin and integration-test targets are still compiled, by clippy, nextest and `test --tests --no-run` over the same set
if BENCHES=$'leaf speed\ntop width\nmid speed' cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run with benches"; fi
has "SOME checks examples and the named benches" "^check -p leaf -p top -p aprender-compute --examples --bench speed --bench width --locked --jobs 4$"
hasnot "SOME with a bench list never checks --all-targets" "--all-targets"
hasnot "SOME asks cargo for features only when a bench needs one" "^tree "
has "SOME with a bench list still lints every lib and bin" "^clippy -p leaf -p top -p aprender-compute --lib --bins --locked"
has "SOME with a bench list still builds every lib and bin test" "^nextest run --profile ci -p leaf -p top -p aprender-compute --lib --bins --locked"
has "SOME with a bench list still compiles every test target" "^test -p leaf -p top -p aprender-compute --tests --no-run --locked$"
if BENCHES='' cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run with no bench"; fi
has "SOME with an empty bench list checks the examples" "^check -p leaf -p top -p aprender-compute --examples --locked --jobs 4$"
# clippy does not run for a test-only crate, so nothing else type-checks its other targets: keep --all-targets
# a bench with required-features: checked when cargo says they are on, left out when they are off, as --all-targets does
gated=$'leaf speed\ntop heavy a,b'
top_on='top v0.1.0 (/x/top)|a,b,default'; top_off='top v0.1.0 (/x/top)|a,default'
if BENCHES="$gated" CARGO_TREE="$top_on" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, bench features on"; fi
has "cargo is asked for the features of the planned set" "^tree -p leaf -p top -p aprender-compute --locked --depth 0 "
has "a gated bench with its features on is checked" "^check -p leaf -p top -p aprender-compute --examples --bench speed --bench heavy --locked --jobs 4$"
if BENCHES="$gated" CARGO_TREE="$top_off" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, bench features off"; fi
has "a gated bench with a feature off is left out" "^check -p leaf -p top -p aprender-compute --examples --bench speed --locked --jobs 4$"
all_targets="^check -p leaf -p top -p aprender-compute --all-targets --locked --jobs 4$"
if BENCHES="$gated" CARGO_TREE="" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, no feature answer"; fi
has "no feature answer checks --all-targets" "$all_targets"
if BENCHES="$gated" CARGO_TREE="$top_on" cargo_run SOME "tree " "${rows[@]}"; then ok; else no "SOME run, cargo tree fails"; fi
has "a failing cargo tree checks --all-targets" "$all_targets"
if BENCHES=$'top heavy dep/a' CARGO_TREE="$top_on" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, dep feature"; fi
has "a dep/feature requirement checks --all-targets" "$all_targets"
if BENCHES=$'leaf heavy\ntop heavy a,b' CARGO_TREE="$top_off" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, name clash"; fi
has "a bench name on in one crate and off in another checks --all-targets" "$all_targets"
if BENCHES="leaf speed a extra" cargo_run SOME @never@ "${rows[@]}"; then no "a bench row with an extra field must fail"; else ok; fi
if BENCHES='gonly speed' TESTS='' cargo_run SOME @never@ "gonly direct test"; then ok; else no "gonly run with benches"; fi
has "a plan with no lib and no bin keeps --all-targets" "^check -p gonly --all-targets --locked --jobs 4$"
if BENCHES='leaf --release' cargo_run SOME @never@ "${rows[@]}"; then no "a bench row that is a flag must fail"; else ok; fi
for f in "--examples" "--bench speed"; do
  if BENCHES='leaf speed' cargo_run SOME "$f" "${rows[@]}"; then no "SOME swallowed a failing [$f]"; else ok; fi
done
# the short list holds when the check runs alone too
if PR_FAST_MEMSTAT="$t/no-memstat" BENCHES=$'leaf speed' cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run with benches, alone"; fi
has "SOME checks examples and the named benches, alone" "^check -p leaf -p top -p aprender-compute --examples --bench speed --locked$"
# the toolchain is installed by one call before cargo is asked for features
if BENCHES="$gated" CARGO_TREE="$top_on" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run, call order"; fi
if [ "$(head -n 1 "$t/cargo.log")" = --version ]; then ok; else no "the first cargo call is not --version"; fi
# with no memory.stat to watch, the same check runs alone: the same line without --jobs
if PR_FAST_MEMSTAT="$t/no-memstat" cargo_run ALL @never@; then ok; else no "ALL run without memory.stat"; fi
has "ALL compile-only, alone" "^check --workspace $X --all-targets --locked$"
if PR_FAST_MEMSTAT="$t/no-memstat" cargo_run SOME @never@ "${rows[@]}"; then ok; else no "SOME run without memory.stat"; fi
has "SOME compile-only, alone" "^check -p leaf -p top -p aprender-compute --all-targets --locked$"
# the planner writes no tests.txt row for a bin-only crate (no test kind): an empty list, not a leaf row (that row would be unconsumed)
if TESTS='' cargo_run SOME @never@ "top direct bin"; then ok; else no "bin-only run"; fi
has "bin-only lint has no --lib" "^clippy -p top --bins --locked"
# a crate whose test targets all need features that are off: no test call, and a skip line
if TESTS='' cargo_run SOME @never@ "gonly direct test"; then ok; else no "gonly run"; fi
hasnot "gonly: no per-target test run" "^test -p gonly --test "
if grep -qxF "skip gonly: every test target needs features that are off" "$t/cargo.out"; then ok; else no "gonly: no skip line: $(tail -n 2 "$t/cargo.out")"; fi
# two plain targets of one crate: exactly ONE cargo test call holds both, in list order
if TESTS=$'leaf plain\nleaf second' cargo_run SOME @never@ "leaf direct test"; then ok; else no "two-target run"; fi
n="$(grep -c '^test -p leaf --test ' "$t/cargo.log" || true)"
if [ "$n" = 1 ]; then ok; else no "two targets: want 1 test call holding --test, got $n: $(grep '^test -p leaf' "$t/cargo.log" | tr '\n' ';')"; fi
has "two targets: one call with both, in order" "^test -p leaf --test plain --test second --locked$"
if cargo_run NONE @never@ && [ ! -s "$t/cargo.log" ]; then ok; else no "NONE must run no cargo"; fi
for f in clippy nextest "-p aprender --tests" "--all-targets"; do
  if cargo_run ALL "$f"; then no "ALL swallowed a failing [$f]"; else ok; fi
done
for f in clippy nextest --no-run "--test plain" "--all-targets"; do
  if cargo_run SOME "$f" "${rows[@]}"; then no "SOME swallowed a failing [$f]"; else ok; fi
done
if cargo_run BOGUS @never@; then no "unknown mode must fail"; else ok; fi
if cargo_run SOME @never@; then no "SOME with no crates must fail"; else ok; fi

# the plan writes the list the container script reads: non-gated targets only
mkdir -p "$R/crates/leafg/tests"; echo x > "$R/crates/leafg/tests/x.rs"; G add -A -f; G commit -qm leafg
if plan "$BASE" HEAD && grep -qx 'leafg plain' "$t/out/tests.txt"; then ok; else no "plan tests.txt holds the non-gated target: $(cat "$t/out/tests.txt" 2>/dev/null) $(tail -n 2 "$t/plan.log")"; fi
if plan "$BASE" HEAD && ! grep -q gated "$t/out/tests.txt"; then ok; else no "plan tests.txt must not hold the gated target: $(cat "$t/out/tests.txt" 2>/dev/null)"; fi
# benches.txt: every bench of every planned crate, dep crates included, with its required-features
if [ -f "$t/out/benches.txt" ] && [ ! -s "$t/out/benches.txt" ]; then ok; else no "a plan with no bench must write an empty benches.txt"; fi
cp "$t/meta.json" "$t/meta.keep"
bench_meta() { # jq list of {name, gated} added to leafg as bench targets
  jq --argjson b "$1" '.packages |= map(if .name == "leafg" then .targets += ($b | map({name, kind:["bench"]} + (if .gated then {"required-features":["bench-gates"]} else {} end))) else . end)' "$t/meta.keep" > "$t/meta.json"
}
bench_meta '[{"name":"speed"},{"name":"gated_b","gated":true},{"name":"area"}]'
if plan "$BASE" HEAD && [ "$(paste -sd: "$t/out/benches.txt")" = "leafg speed:leafg gated_b bench-gates:leafg area" ]; then ok; else no "plan benches.txt: $(cat "$t/out/benches.txt" 2>&1) $(tail -n 2 "$t/plan.log")"; fi
cp "$t/meta.keep" "$t/meta.json"
G reset -q --hard "$BASE"; G clean -qfdx

# --- ci.yml: every run block of the touched jobs parses, and no job reads a needs.X it does not need
Y="$repo/.github/workflows/ci.yml"
for j in pr-fast pr-light x86-main workspace-test ci-gate gate; do
  n="$(J="$j" yq '.jobs[strenv(J)].steps | length' "$Y")"
  [ "$n" -gt 0 ] || { no "job $j has no steps"; continue; }
  for ((i = 0; i < n; i++)); do
    J="$j" I="$i" yq -r '.jobs[strenv(J)].steps[env(I)].run // ""' "$Y" | sed 's/\${{[^}]*}}/X/g' > "$t/run.sh"
    if bash -n "$t/run.sh" 2> "$t/syn"; then ok; else no "bash -n $j step $i: $(head -n 2 "$t/syn")"; fi
  done
  needs="$(J="$j" yq -o=json '.jobs[strenv(J)].needs // []' "$Y" | jq -r 'if type=="array" then .[] else . end')"
  for r in $(J="$j" yq -o=json '.jobs[strenv(J)]' "$Y" | grep -oE 'needs\.[A-Za-z0-9_-]+' | sed 's/needs\.//' | sort -u); do
    if grep -qx -- "$r" <<< "$needs"; then ok; else no "job $j reads needs.$r without needing it"; fi
  done
done

# BUILD-PERF-002: the cargo calls of pr_fast_cargo.sh agree on their package set (scripts/ci/pr_fast_cargo_parity_test.sh).
if bash "$here/pr_fast_cargo_parity_test.sh"; then ok; else no "pr_fast_cargo_parity_test.sh"; fi

# BP-28 (#8491): pr-fast build container runs as seat uid:gid with writable /tmp/cargo, AND a later
# `if: always() && steps.build.outcome != 'skipped'` step repairs/verifies /sccache inside Docker race-safely.
check_pr_fast_sccache_owner() {
  local yf="$1" n i run if_expr id_val build_idx=-1 verify_idx=-1
  n="$(yq '.jobs["pr-fast"].steps | length' "$yf")"
  [ "${n:-0}" -gt 0 ] || { echo "pr-fast has no steps"; return 1; }
  for ((i = 0; i < n; i++)); do
    run="$(I="$i" yq -r '.jobs["pr-fast"].steps[env(I)].run // ""' "$yf")"
    if_expr="$(I="$i" yq -r '.jobs["pr-fast"].steps[env(I)].if // ""' "$yf")"
    id_val="$(I="$i" yq -r '.jobs["pr-fast"].steps[env(I)].id // ""' "$yf")"
    grep -q 'docker run' <<< "$run" && grep -q ':/sccache' <<< "$run" || continue
    if grep -q 'pr_fast_cargo\.sh' <<< "$run"; then
      [ "$id_val" = build ] || { echo "build step $i missing id: build"; return 1; }
      if ! grep -qE -- '--user[= ]"?\$\(id -u\):\$\(id -g\)"?' <<< "$run"; then
        echo "build step $i lacks --user \$(id -u):\$(id -g)"; return 1
      fi
      if ! grep -qF 'HOME=/tmp' <<< "$run" || ! grep -qF 'CARGO_HOME=/tmp/cargo' <<< "$run" \
        || ! grep -qE ':/tmp/cargo[^/].*:/tmp/cargo/registry' <<< "$run" || ! grep -qF '/tmp/workspace' <<< "$run"; then
        echo "build step $i missing writable /tmp/cargo before /tmp/cargo/registry or /tmp/workspace"; return 1
      fi
      build_idx="$i"
    elif grep -qE 'find[[:space:]]+/sccache' <<< "$run"; then
      case "$if_expr" in *always\(\)*steps.build.outcome*!=*skipped*) ;; *) echo "verify step $i missing if: always() && steps.build.outcome != 'skipped'"; return 1 ;; esac
      if grep -qE '1000:1000|2>/dev/null|\|\|[[:space:]]*(true|:)' <<< "$run"; then
        echo "verify step $i hardcodes uid or silences errors"; return 1
      fi
      if ! grep -qE 'find[[:space:]]+/sccache[[:space:]]+-ignore_readdir_race[[:space:]]+-user[[:space:]]+0[[:space:]]+-print0[[:space:]]*\|[[:space:]]*xargs[[:space:]]+-0[[:space:]]+-r[[:space:]]+chown' <<< "$run" \
        || ! grep -qE 'find[[:space:]]+/sccache[[:space:]]+-maxdepth[[:space:]]+2[[:space:]]+-ignore_readdir_race[[:space:]]+-ls' <<< "$run" \
        || ! grep -qE 'find[[:space:]]+/sccache[[:space:]]+-ignore_readdir_race[[:space:]]+-user[[:space:]]+0' <<< "$run"; then
        echo "verify step $i must repair/list/verify /sccache inside Docker with -ignore_readdir_race"; return 1
      fi
      verify_idx="$i"
    fi
  done
  [ "$build_idx" -ge 0 ] || { echo "pr-fast sccache build step missing"; return 1; }
  [ "$verify_idx" -gt "$build_idx" ] || { echo "pr-fast missing later if: always() in-container /sccache verify step"; return 1; }
}

if out="$(check_pr_fast_sccache_owner "$Y")"; then ok; else no "BP-28 live ci.yml: $out"; fi

# Mutants of ci.yml must turn check_pr_fast_sccache_owner RED.
sc_mut() {
  local name="$1" expr="$2"
  yq "$expr" "$Y" > "$t/mut.yml"
  if check_pr_fast_sccache_owner "$t/mut.yml" > /dev/null 2>&1; then no "BP-28 mutant [$name] stayed green"; else ok; fi
}
sc_mut "root build container (no --user)" '(.jobs["pr-fast"].steps[] | select((.run // "") | test("pr_fast_cargo\\.sh"))).run |= sub("--user \"\\$\\(id -u\\):\\$\\(id -g\\)\""; "")'
sc_mut "missing /tmp/cargo parent mount" '(.jobs["pr-fast"].steps[] | select((.run // "") | test("pr_fast_cargo\\.sh"))).run |= sub("-v \"\\$cargo_home:/tmp/cargo\" "; "")'
sc_mut "no verify step" 'del(.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28")))'
sc_mut "verify runs when build skipped" '(.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28"))).if = "always()"'
sc_mut "vacuous host-side find" '(.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28"))).run |= sub("find /sccache"; "find \"$SCCACHE_HOST_DIR\"")'
sc_mut "missing -ignore_readdir_race" '(.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28"))).run |= sub(" -ignore_readdir_race"; "")'
sc_mut "silenced chown error" '(.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28"))).run |= sub("chown -h \"\\$OWNER\""; "chown -h \"\\$OWNER\" || true")'

# Behavioral check of the extracted verify step (hermetic stub docker mapping /sccache -> host temp dir).
yq -r '.jobs["pr-fast"].steps[] | select((.name // "") | test("BP-28")) | .run' "$Y" > "$t/sc-verify.sh"
if [ -s "$t/sc-verify.sh" ]; then
  mkdir -p "$t/sc-bin-absent" "$t/sc-bin-ok" "$t/sc-bin-dirty" "$t/h-absent" "$t/h-ok/data/sccache/preprocessor"
  cat > "$t/sc-bin-absent/docker" <<'STUB'
#!/usr/bin/env bash
echo "docker must not run when sccache dir is absent" >&2
exit 99
STUB
  cat > "$t/sc-bin-ok/docker" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" > "$DOCKER_LOG"
for a in "$@"; do case "$a" in OWNER=*) export "${a?}" ;; *:/sccache) h="${a%:/sccache}" ;; esac; done
for last in "$@"; do :; done
exec bash -c "${last//\/sccache/$h}"
STUB
  cat > "$t/sc-bin-dirty/find" <<'STUB'
#!/usr/bin/env bash
echo "/fake/sccache/preprocessor"
STUB
  chmod +x "$t/sc-bin-absent/docker" "$t/sc-bin-ok/docker" "$t/sc-bin-dirty/find"
  if HOME="$t/h-absent" PATH="$t/sc-bin-absent:$PATH" bash "$t/sc-verify.sh" > "$t/sc-absent.log" 2>&1; then ok; else no "BP-28 absent dir: $(cat "$t/sc-absent.log")"; fi
  if DOCKER_LOG="$t/sc-docker.log" HOME="$t/h-ok" PATH="$t/sc-bin-ok:$PATH" bash "$t/sc-verify.sh" > "$t/sc-ok.log" 2>&1 \
    && grep -qF -- "OWNER=$(id -u):$(id -g) -v $t/h-ok/data/sccache:/sccache" "$t/sc-docker.log" \
    && grep -qF "0 root-owned entries in $t/h-ok/data/sccache" "$t/sc-ok.log"; then ok; else no "BP-28 ok verify: $(cat "$t/sc-ok.log")"; fi
  if HOME="$t/h-ok" PATH="$t/sc-bin-dirty:$t/sc-bin-ok:$PATH" DOCKER_LOG="$t/sc-docker2.log" bash "$t/sc-verify.sh" > "$t/sc-dirty.log" 2>&1; then
    no "BP-28 dirty find must fail"
  else
    ok
  fi
else
  no "BP-28 extracted verify step empty"
fi

# --- phase anonymous memory sampler (BUILD-PERF-002 phase-anon-peak)
mkdir -p "$t/plan-pmem" "$t/pmem-bin"
echo SOME > "$t/plan-pmem/mode.txt"
printf 'leaf direct lib\n' > "$t/plan-pmem/crates.txt"
: > "$t/plan-pmem/tests.txt"
cat > "$t/pmem-bin/cargo" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CALLS"
case "${1:-}" in
  check)
    if [ -z "${PMEM_NEXTEST_MARKER:-}" ]; then
      echo "FAIL: PMEM_NEXTEST_MARKER not set for fake cargo check" >&2
      exit 92
    fi
    waited=0
    while [ ! -f "$PMEM_NEXTEST_MARKER" ]; do
      if [ "$waited" -ge 100 ]; then
        echo "FAIL: fake cargo check timed out after 5s waiting for nextest marker $PMEM_NEXTEST_MARKER" >&2
        exit 91
      fi
      sleep 0.05
      waited=$((waited + 1))
    done
    ;;
  clippy) printf 'anon 5000000000\nfile 1000000000\n' > "$PR_FAST_MEMSTAT" ;;
  test)
    if [[ "$*" == *"--lib"* ]]; then
      printf 'anon 17179869184\n' > "$PR_FAST_MEMSTAT"
    else
      printf 'anon 4000000000\nfile 2000000000\n' > "$PR_FAST_MEMSTAT"
    fi
    ;;
  nextest)
    printf 'anon 9000000000\nfile 3000000000\n' > "$PR_FAST_MEMSTAT"
    if [ -n "${PMEM_NEXTEST_MARKER:-}" ]; then
      : > "$PMEM_NEXTEST_MARKER"
    fi
    ;;
esac
STUB
chmod +x "$t/pmem-bin/cargo"
printf 'anon 1000000\nfile 500000\n' > "$t/pmem-stat"
: > "$t/pmem-calls.txt"
rm -f "$t/pmem-nextest-good.marker"
if PR_FAST_SIDE_LIMIT=22000000000 PR_FAST_MEM_SAMPLE_SECS=0 PR_FAST_MEMSTAT="$t/pmem-stat" CALLS="$t/pmem-calls.txt" PMEM_NEXTEST_MARKER="$t/pmem-nextest-good.marker" PATH="$t/pmem-bin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" > "$t/pmem-good.log" 2>&1 \
  && grep -qF 'BUILD-PERF-002 phase-anon-peak begin' "$t/pmem-good.log" \
  && grep -qE '  clippy: anon_peak=5000000000 file_peak=1000000000 samples=[1-9][0-9]* beside_max=1' "$t/pmem-good.log" \
  && grep -qE '  test_build: anon_peak=17179869184 file_peak=1000000000 samples=[1-9][0-9]* beside_max=1' "$t/pmem-good.log" \
  && grep -qE '  nextest_run: anon_peak=17179869184 file_peak=3000000000 samples=[1-9][0-9]* beside_max=1' "$t/pmem-good.log" \
  && grep -qE '  integration_build: anon_peak=9000000000 file_peak=3000000000 samples=[1-9][0-9]* beside_max=0' "$t/pmem-good.log" \
  && grep -qE '  overall: anon_peak=17179869184 file_peak=3000000000 samples=[1-9]' "$t/pmem-good.log" \
  && awk '/^  overall: /{for(i=1;i<=NF;i++) if($i~/^samples=/){sub(/^samples=/,"",$i); exit !($i+0 >= 1 && $i+0 <= 20)}}' "$t/pmem-good.log" \
  && grep -qF 'BUILD-PERF-002 phase-anon-peak end' "$t/pmem-good.log" \
  && awk '/^test -p leaf --lib --locked --no-run$/{b=NR} /^nextest run /{r=NR} END{exit !(b>0 && r>b)}' "$t/pmem-calls.txt"; then
  ok
else
  no "phase-anon-peak dynamic >2GiB/beside/order/clamp: $(tail -n 25 "$t/pmem-good.log")"
fi
printf 'anon 2000000\nfile 100000\n' > "$t/pmem-abc"
rm -f "$t/pmem-nextest-abc.marker"
if PR_FAST_SIDE_LIMIT=22000000000 PR_FAST_MEM_SAMPLE_SECS=abc PR_FAST_MEMSTAT="$t/pmem-abc" CALLS="$t/pmem-calls-abc.txt" PMEM_NEXTEST_MARKER="$t/pmem-nextest-abc.marker" PATH="$t/pmem-bin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" > "$t/pmem-abc.log" 2>&1 \
  && grep -qE '  overall: anon_peak=17179869184 file_peak=3000000000 samples=[1-9]' "$t/pmem-abc.log" \
  && awk '/^  overall: /{for(i=1;i<=NF;i++) if($i~/^samples=/){sub(/^samples=/,"",$i); exit !($i+0 >= 1 && $i+0 <= 20)}}' "$t/pmem-abc.log"; then
  ok
else
  no "phase-anon-peak non-numeric PR_FAST_MEM_SAMPLE_SECS: $(tail -n 20 "$t/pmem-abc.log")"
fi
mkdir -p "$t/pmem-eof-bin"
real_sleep="$(type -P sleep)"
cat > "$t/pmem-eof-bin/sleep" <<STUB
#!/usr/bin/env bash
if [ "\${1:-}" = "30" ]; then printf '%s\n' "\$\$" > "$t/sleep30.pid"; fi
if [ "\${1:-}" = "1" ] && [ -n "\${BRK_SLEEP1_OVERRIDE:-}" ]; then
  printf '%s\n' "\$\$" > "$t/brk-sleep1.pid"
  exec "$real_sleep" "\$BRK_SLEEP1_OVERRIDE"
fi
exec "$real_sleep" "\$@"
STUB
chmod +x "$t/pmem-eof-bin/sleep"
rm -f "$t/sleep30.pid" "$t/pmem-nextest-eof.marker"
cat > "$t/run-eof.sh" <<STUB
#!/usr/bin/env bash
PR_FAST_SIDE_LIMIT=22000000000 PR_FAST_MEM_SAMPLE_SECS=30 PR_FAST_MEMSTAT="$t/pmem-abc" CALLS="$t/pmem-calls-eof.txt" PMEM_NEXTEST_MARKER="$t/pmem-nextest-eof.marker" PATH="$t/pmem-eof-bin:$t/pmem-bin:\$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" 2>&1 | cat
STUB
chmod +x "$t/run-eof.sh"
sleep30_pid=""
if timeout 5 bash "$t/run-eof.sh" > "$t/pmem-eof.log" \
  && grep -qF 'BUILD-PERF-002 phase-anon-peak end' "$t/pmem-eof.log" \
  && [ -s "$t/sleep30.pid" ] \
  && IFS= read -r sleep30_pid < "$t/sleep30.pid" \
  && ! kill -0 "$sleep30_pid" 2>/dev/null; then
  ok
else
  no "phase-anon-peak piped EOF / sleep30 reaping under timeout 5: pid=${sleep30_pid:-none} log=$(tail -n 20 "$t/pmem-eof.log")"
fi
printf 'anon notanumber\nfile 123\n' > "$t/pmem-bad"
if PR_FAST_MEMSTAT="$t/pmem-bad" CALLS="$t/pmem-calls2.txt" PATH="$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" > "$t/pmem-bad.log" 2>&1 \
  && grep -qF 'not_measured (anon unavailable in ' "$t/pmem-bad.log"; then
  ok
else
  no "phase-anon-peak malformed anon: $(tail -n 20 "$t/pmem-bad.log")"
fi
if PR_FAST_MEMSTAT="$t/no-such-memstat" CALLS="$t/pmem-calls3.txt" PATH="$t/bin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" > "$t/pmem-miss.log" 2>&1 \
  && grep -qF 'BUILD-PERF-002 phase-anon-peak begin' "$t/pmem-miss.log" \
  && grep -qF 'not_measured (anon unavailable in ' "$t/pmem-miss.log" \
  && grep -qF 'BUILD-PERF-002 phase-anon-peak end' "$t/pmem-miss.log"; then
  ok
else
  no "phase-anon-peak missing memstat: $(tail -n 20 "$t/pmem-miss.log")"
fi

# --- test_build / integration_build CARGO_BUILD_JOBS cap + 10 GB brake (#9931)
mkdir -p "$t/cap-bin" "$t/plan-all"
echo ALL > "$t/plan-all/mode.txt"; : > "$t/plan-all/crates.txt"
cat > "$t/cap-bin/cargo" <<'STUB'
#!/usr/bin/env bash
printf '%s|%s\n' "${CARGO_BUILD_JOBS-unset}" "$*" >> "$CAP_LOG"
STUB
chmod +x "$t/cap-bin/cargo"
cap_run() { # log plan env_args...
  local log="$1" pl="$2"; shift 2; : > "$log"
  env -u PR_FAST_TEST_BUILD_JOBS -u PR_FAST_SIDE_LIMIT "$@" PR_FAST_MEMSTAT="$t/no-such-memstat" CAP_LOG="$log" PATH="$t/cap-bin:$PATH" bash "$here/pr_fast_cargo.sh" "$pl" > "$log.out" 2>&1
}
if cap_run "$t/cap-all.log" "$t/plan-all" CARGO_BUILD_JOBS=8 \
  && grep -qxE "8\|clippy --workspace $X --lib --bins --locked -- -D warnings" "$t/cap-all.log" \
  && grep -qxE "4\|test --workspace $X --lib --bins --locked --no-run" "$t/cap-all.log" \
  && grep -qxE "8\|nextest run --profile ci --workspace $X --lib --bins --locked" "$t/cap-all.log"; then ok
else no "ALL test_build_jobs default=4: $(head -n 10 "$t/cap-all.log" 2>/dev/null)"; fi
if cap_run "$t/cap-def.log" "$t/plan-pmem" CARGO_BUILD_JOBS=8 \
  && grep -qxE '8\|clippy -p leaf --lib --locked -- -D warnings' "$t/cap-def.log" \
  && grep -qxE '4\|test -p leaf --lib --locked --no-run' "$t/cap-def.log" \
  && grep -qxE '8\|nextest run --profile ci -p leaf --lib --locked --no-tests=pass' "$t/cap-def.log" \
  && grep -qxE '4\|test -p leaf --tests --no-run --locked' "$t/cap-def.log"; then ok
else no "SOME test_build_jobs default=4: $(head -n 10 "$t/cap-def.log" 2>/dev/null)"; fi
if cap_run "$t/cap-unset.log" "$t/plan-pmem" -u CARGO_BUILD_JOBS && grep -qxE '4\|test -p leaf --lib --locked --no-run' "$t/cap-unset.log"; then ok
else no "test_build_jobs unset CARGO_BUILD_JOBS=4: $(head -n 10 "$t/cap-unset.log" 2>/dev/null)"; fi
if cap_run "$t/cap-c1.log" "$t/plan-pmem" CARGO_BUILD_JOBS=2 && grep -qxE '2\|test -p leaf --lib --locked --no-run' "$t/cap-c1.log"; then ok
else no "test_build_jobs default clamped <=2: $(head -n 10 "$t/cap-c1.log" 2>/dev/null)"; fi
if cap_run "$t/cap-c2.log" "$t/plan-pmem" CARGO_BUILD_JOBS=2 PR_FAST_TEST_BUILD_JOBS=6 && grep -qxE '2\|test -p leaf --tests --no-run --locked' "$t/cap-c2.log"; then ok
else no "test_build_jobs override clamped <=2: $(head -n 10 "$t/cap-c2.log" 2>/dev/null)"; fi
if cap_run "$t/cap-ovr.log" "$t/plan-pmem" CARGO_BUILD_JOBS=8 PR_FAST_TEST_BUILD_JOBS=3 && grep -qxE '3\|test -p leaf --lib --locked --no-run' "$t/cap-ovr.log"; then ok
else no "test_build_jobs explicit override=3: $(head -n 10 "$t/cap-ovr.log" 2>/dev/null)"; fi
for bad_j in abc 0 -1 04 99999999999999999999; do
  if cap_run "$t/cap-bad.log" "$t/plan-pmem" CARGO_BUILD_JOBS=8 PR_FAST_TEST_BUILD_JOBS="$bad_j" && grep -qxE '4\|test -p leaf --lib --locked --no-run' "$t/cap-bad.log"; then ok
  else no "test_build_jobs invalid ($bad_j) fallback=4: $(head -n 10 "$t/cap-bad.log" 2>/dev/null)"; fi
done
mkdir -p "$t/brk-bin"
cat > "$t/brk-bin/cargo" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$BRK_LOG"
case "${1:-}" in
  check)
    if [[ "$*" == *"--jobs 4"* ]]; then
      if [ -n "${BRK_WAIT_PID_FILE:-}" ]; then
        for _ in $(seq 1 40); do [ -s "$BRK_WAIT_PID_FILE" ] && break; sleep 0.05; done
      else
        sleep "${BRK_CHK_SLEEP:-5}"
      fi
      [ -z "${BRK_CHK_DONE_FILE:-}" ] || : > "$BRK_CHK_DONE_FILE"
    elif [ "${BRK_FAIL_ALONE:-0}" = 1 ]; then exit 9; fi
    ;;
  clippy)
    if [ -n "${BRK_WAIT_DONE_FILE:-}" ]; then
      for _ in $(seq 1 40); do [ -f "$BRK_WAIT_DONE_FILE" ] && break; sleep 0.05; done
      sleep 0.2
    fi
    printf 'anon %s\nfile 1000000\n' "${BRK_ANON:-11000000000}" > "$PR_FAST_MEMSTAT"
    sleep "${BRK_CLIP_SLEEP:-2}"
    ;;
  test)
    [ -z "${BRK_TEST_SLEEP:-}" ] || sleep "$BRK_TEST_SLEEP"
    ;;
esac
STUB
chmod +x "$t/brk-bin/cargo"
brk_run() { # out log env_args...
  local out="$1" log="$2"; shift 2; : > "$log"; printf 'anon 1000000\nfile 1000000\n' > "$t/brk-stat"
  env -u PR_FAST_TEST_BUILD_JOBS -u PR_FAST_SIDE_LIMIT "$@" PR_FAST_MEMSTAT="$t/brk-stat" BRK_LOG="$log" PATH="$t/brk-bin:$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" > "$out" 2>&1
}
if brk_run "$t/brk-def.out" "$t/brk-def.log" BRK_TEST_SLEEP=1.5 \
  && grep -qF 'brake: 11000000000 bytes of anonymous memory, the check beside is stopped' "$t/brk-def.out" \
  && grep -qE '  test_build: .*samples=[1-9][0-9]* beside_max=0' "$t/brk-def.out" \
  && grep -qxE 'check -p leaf --all-targets --locked --jobs 4' "$t/brk-def.log" \
  && grep -qxE 'check -p leaf --all-targets --locked' "$t/brk-def.log"; then ok
else no "unset PR_FAST_SIDE_LIMIT 10GB brake stop+rerun: $(tail -n 15 "$t/brk-def.out")"; fi
if brk_run "$t/brk-ovr.out" "$t/brk-ovr.log" PR_FAST_SIDE_LIMIT=12000000000 BRK_CHK_SLEEP=2 \
  && ! grep -qF 'brake:' "$t/brk-ovr.out" \
  && ! grep -qxE 'check -p leaf --all-targets --locked' "$t/brk-ovr.log"; then ok
else no "valid PR_FAST_SIDE_LIMIT=12GB must not fire at 11GB: $(tail -n 15 "$t/brk-ovr.out")"; fi
if ! brk_run "$t/brk-ovf.out" "$t/brk-ovf.log" PR_FAST_SIDE_LIMIT=99999999999999999999 BRK_FAIL_ALONE=1 \
  && grep -qF 'brake: 11000000000 bytes of anonymous memory, the check beside is stopped' "$t/brk-ovf.out" \
  && grep -qF 'cargo check failed (exit 9)' "$t/brk-ovf.out"; then ok
else no "overflow PR_FAST_SIDE_LIMIT fallback + check_alone exit 9: $(tail -n 15 "$t/brk-ovf.out")"; fi
rm -f "$t/brk-zmb.done"
if brk_run "$t/brk-zmb.out" "$t/brk-zmb.log" BRK_CHK_SLEEP=0 BRK_CHK_DONE_FILE="$t/brk-zmb.done" BRK_WAIT_DONE_FILE="$t/brk-zmb.done" BRK_CLIP_SLEEP=2 BRK_TEST_SLEEP=1.5 \
  && ! grep -qF 'brake:' "$t/brk-zmb.out" \
  && grep -qE '  test_build: .*samples=[1-9][0-9]* beside_max=0' "$t/brk-zmb.out"; then ok
else no "zombie side_pid must not false-fire brake: $(tail -n 15 "$t/brk-zmb.out")"; fi
rm -f "$t/brk-sleep1.pid"
cat > "$t/run-brk-reap.sh" <<STUB
#!/usr/bin/env bash
set -o pipefail
printf 'anon 1000000\nfile 1000000\n' > "$t/brk-reap-stat"
env -u PR_FAST_TEST_BUILD_JOBS -u PR_FAST_SIDE_LIMIT PR_FAST_MEM_SAMPLE_SECS=30 PR_FAST_MEMSTAT="$t/brk-reap-stat" BRK_SLEEP1_OVERRIDE=30 BRK_WAIT_PID_FILE="$t/brk-sleep1.pid" BRK_CLIP_SLEEP=0.1 BRK_ANON=1000000 BRK_LOG="$t/brk-reap.log" PATH="$t/pmem-eof-bin:$t/brk-bin:\$PATH" bash "$here/pr_fast_cargo.sh" "$t/plan-pmem" 2>&1 | head -n 200
STUB
chmod +x "$t/run-brk-reap.sh"
brk_sleep_pid=""
if timeout 5 bash "$t/run-brk-reap.sh" > "$t/brk-reap.out" \
  && [ -s "$t/brk-sleep1.pid" ] \
  && IFS= read -r brk_sleep_pid < "$t/brk-sleep1.pid" \
  && ! kill -0 "$brk_sleep_pid" 2>/dev/null; then ok
else no "brake TERM sleep1 reaping: pid=${brk_sleep_pid:-none} log=$(tail -n 15 "$t/brk-reap.out")"; fi

echo "pr_fast_plan_test: $pass ok, $fail failed"
[ "$fail" -eq 0 ]
