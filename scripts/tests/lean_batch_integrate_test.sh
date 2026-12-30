#!/usr/bin/env bash
# Non-vacuous self-test suite for scripts/ci/lean_batch_integrate.sh (validate, dry-run, apply, rollback, import sync).
set -euo pipefail

die() { printf 'lean_batch_integrate_test: error: %s\n' "$*" >&2; exit 1; }

_SELF_TEST_TMP=""
cleanup() {
  local stmp="${_SELF_TEST_TMP:-}"
  _SELF_TEST_TMP=""
  if [ -n "$stmp" ] && [ "$stmp" != "/" ]; then rm -rf -- "${stmp:?}"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

assert_fail() {
  local want="$1" err; shift
  if err="$("$@" 2>&1 >/dev/null)"; then die "self-test: expected failure ($want) but succeeded"; fi
  grep -qF -- "$want" <<< "$err" || die "self-test: expected stderr '$want', got: $err"
}

_SELF_REAL="$(readlink -f -- "$0")" || die "cannot resolve test script path: $0"
_SELF_DIR="${_SELF_REAL%/*}"
TARGET_BIN="${1:-${_SELF_DIR%/*}/ci/lean_batch_integrate.sh}"

_SELF_TEST_TMP="$(mktemp -d)"; [ -n "$_SELF_TEST_TMP" ] && [ "$_SELF_TEST_TMP" != "/" ] || die "mktemp failed"
wt="$_SELF_TEST_TMP/v1..v2/repo"; outside="$_SELF_TEST_TMP/outside"; mkdir -p "$wt" "$outside"
mkdir -p "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo" "$wt/crates/aprender-contracts-staging/lean/Challenge" "$wt/contracts" "$wt/src"
printf 'import ProvableContracts.Basic\nimport ProvableContracts.Theorems.Demo.Old\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean"
printf 'theorem old : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Old.lean"
printf '#!/bin/sh\necho hi\n' > "$wt/contracts/run.sh"; chmod 0755 "$wt/contracts/run.sh"
printf 'l1\nl2\nl3\n' > "$wt/contracts/merge.yaml"; printf 'fn main() {}\n' > "$wt/src/lib.rs"; seq 1 12 > "$wt/contracts/del.yaml"
git -C "$wt" init -q -b main && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m base
git -C "$wt" checkout -q -b good-b
printf 'theorem ok : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Good.lean"
git -C "$wt" rm -q crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Old.lean
chmod 0644 "$wt/contracts/run.sh"; printf 'id: demo\n' > "$wt/contracts/demo.yaml"
git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m $'proof(demo): add Good\n\nSigned-off-by: demo <demo@example.com>'
git -C "$wt" checkout -q -b good-m3 main && printf 'l1\nl2\nl3-branch\n' > "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "m3"
git -C "$wt" checkout -q -b bad-conf main && printf 'l1-branch\nl2\nl3\n' > "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "conf"
git -C "$wt" checkout -q -b bad-pdir main && mkdir -p "$wt/contracts/symdir" && printf 'x\n' > "$wt/contracts/symdir/esc.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "pdir"
git -C "$wt" checkout -q -b bad-shared main && printf 'theorem ch : False := sorry\n' > "$wt/crates/aprender-contracts-staging/lean/Challenge/demo.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "ch"
git -C "$wt" checkout -q -b bad-glue main && printf 'theorem t : False := by/- -/sorry\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/G.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "glue"
git -C "$wt" checkout -q -b bad-chr main && printf 'def q : Char := '\''"'\''\ntheorem t : False := sorry\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Ch.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "chr"
git -C "$wt" checkout -q -b bad-raw main && printf 'def s := r#"\\"#\ntheorem t : False := admit\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/R.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "raw"
git -C "$wt" checkout -q -b bad-interp main && printf 'def s := s!"{(sorryAx _ : Nat)}"\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/I.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "interp"
git -C "$wt" checkout -q -b bad-rs main && git -C "$wt" mv src/lib.rs src/lib2.rs && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "rs"
git -C "$wt" checkout -q -b bad-sym main && ln -s /etc/hosts "$wt/contracts/link[a]" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "sym"
git -C "$wt" checkout -q -b bad-bin main && printf '\x00\x01\x02\x03' > "$wt/contracts/b.bin" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "bin"
git -C "$wt" checkout -q -b bad-dash main && printf 'x\n' > "$wt/-i" && printf 'fn x(){}\n' > "$wt/src/x.rs" && git -C "$wt" add -- -i src/x.rs && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "dash"
git -C "$wt" checkout -q -b bad-del main && git -C "$wt" rm -q contracts/del.yaml && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "del"
git -C "$wt" checkout -q main && ln -s "$outside" "$wt/contracts/symdir" && printf 'l1-main\nl2\nl3\n' > "$wt/contracts/merge.yaml" && chmod 0755 "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "main-advance"
orig_sha="$(git -C "$wt" rev-parse HEAD)"

assert_fail "requires a value" bash -- "$TARGET_BIN" --worktree
printf 'good-b\n' > "$_SELF_TEST_TMP/m.txt"
assert_fail "invalid worktree path" bash -- "$TARGET_BIN" --worktree "" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
assert_fail "invalid worktree path" bash -- "$TARGET_BIN" --worktree "--version" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
assert_fail "not a git worktree" bash -- "$TARGET_BIN" --worktree "$wt/.git" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
assert_fail "git repository root" bash -- "$TARGET_BIN" --worktree "$wt/contracts" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf '# only\n' > "$_SELF_TEST_TMP/e.txt"; assert_fail "0 branches" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/e.txt" --dry-run
printf 'bad-rs\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "modifies Rust file" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-glue\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-chr\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-raw\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-interp\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-shared\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "0 applicable non-shared files" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-sym\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "symlink/submodule" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-bin\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "binary file" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-dash\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "modifies Rust file" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --dry-run
printf 'bad-del\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "exceeds non-Lean cap" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --max-non-lean-lines 5 --dry-run
printf 'good-b\n' > "$_SELF_TEST_TMP/g.txt"
dry_out="$(bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/g.txt" --dry-run)"
grep -qF 'dry-run ok (1 branches validated)' <<< "$dry_out" || die "self-test: dry-run happy path failed"
printf 'good-b\nbad-conf\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "3-way merge conflict" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
[ "$(git -C "$wt" rev-parse HEAD)" = "$orig_sha" ] && [ -z "$(git -C "$wt" status --porcelain)" ] || die "self-test: rollback failed after conflict"
printf 'bad-pdir\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "symlink in path" bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
[ ! -e "$outside/esc.yaml" ] || die "self-test: wrote through parent dir symlink"
printf 'good-b\ngood-m3\n' > "$_SELF_TEST_TMP/g.txt"
apply_out="$(bash -- "$TARGET_BIN" --worktree "$wt" --manifest "$_SELF_TEST_TMP/g.txt" --skip-pv)"
grep -qF 'lean_batch_integrate: ok (2 branches integrated)' <<< "$apply_out" || die "self-test: apply happy path failed"
grep -qF 'import ProvableContracts.Theorems.Demo.Good' "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean" || die "self-test: missing import"
! grep -qF 'import ProvableContracts.Theorems.Demo.Old' "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean" || die "self-test: dangling import"
[ ! -x "$wt/contracts/run.sh" ] || die "self-test: mode downgrade dropped"
[ -x "$wt/contracts/merge.yaml" ] || die "self-test: 3-way merge clobbered HEAD +x mode"
log_out="$(git -C "$wt" log -2 --format=%B)"
grep -qF 'Signed-off-by: demo <demo@example.com>' <<< "$log_out" || die "self-test: trailer dropped"
printf 'lean_batch_integrate: self-test ok (25 checks passed)\n'
