#!/usr/bin/env bash
# git_wrap_test.sh -- case table for scripts/git-wrap/git (PATH wrapper).
#
# Each row runs `git <argv>` with scripts/git-wrap first on PATH, from a working
# directory, and checks the exit code. A refusal must exit 2 and say "refused".
# Every other row must behave exactly like the real git: same exit code, and the
# wrapper must not refuse it. The shared root is a fixture directory passed in
# GIT_WRAP_SHARED_ROOT, so nothing here touches /home/noah/src.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
WRAP="$ROOT/scripts/git-wrap"
fails=0
rows=0

tmp="$(mktemp -d "${TMPDIR:-/tmp}/git-wrap-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

if [[ ! -x "$WRAP/git" ]]; then
  echo "FAIL: $WRAP/git is missing or not executable"
  exit 1
fi

SHARED="$tmp/src"
OTHER="$tmp/src-other"
OUT="$tmp/outside"
mkdir -p "$SHARED" "$OTHER" "$OUT" "$tmp/none"

# A repo with one commit, so `reset --hard` has a HEAD to reset to.
mkrepo() {
  git init -q --template= "$1"
  git -C "$1" -c user.name=t -c user.email=t@t commit -q --allow-empty -m init
}
mkrepo "$SHARED/r1"
mkdir -p "$SHARED/r1/sub"
mkrepo "$OTHER/r3"
mkrepo "$OUT/r2"

# row NAME CWD WANT_RC ARGS...  RUNROOT=<dir> overrides the shared root for one row.
row() {
  local name="$1" cwd="$2" want="$3" rc=0
  shift 3
  rows=$((rows + 1))
  (cd "$cwd" && PATH="$WRAP:$PATH" GIT_WRAP_SHARED_ROOT="${RUNROOT:-$SHARED}" git "$@") \
    >"$tmp/out" 2>"$tmp/err" || rc=$?
  if [[ "$rc" != "$want" ]]; then
    echo "FAIL: $name: want rc $want, got $rc"
    sed 's/^/  stderr: /' "$tmp/err"
    fails=$((fails + 1))
  elif [[ "$want" == 2 ]] && ! grep -q refused "$tmp/err"; then
    echo "FAIL: $name: rc 2 without a refusal message"
    fails=$((fails + 1))
  fi
}

# --- refused: reset --hard whose toplevel is under the shared root ---------
row "plain reset --hard in shared repo" "$SHARED/r1" 2 reset --hard
row "reset --hard from a subdirectory" "$SHARED/r1/sub" 2 reset --hard
row "reset --hard via -C from outside" "$OUT" 2 -C "$SHARED/r1" reset --hard
row "reset --hard after -c" "$OUT" 2 -c user.name=x -C "$SHARED/r1" reset --hard
row "reset --hard after --no-pager" "$OUT" 2 --no-pager -C "$SHARED/r1" reset --hard
row "reset --hard via attached -C<path>" "$OUT" 2 -C"$SHARED/r1" reset --hard
row "reset --hard after attached -c<name=value>" "$OUT" 2 -cuser.name=x -C "$SHARED/r1" reset --hard
row "reset --hard after attached -C and -c" "$OUT" 2 -C"$OUT" -cuser.name=x -C"$SHARED/r1" reset --hard
row "reset --hard via --git-dir/--work-tree" "$OUT" 2 \
  --git-dir="$SHARED/r1/.git" --work-tree="$SHARED/r1" reset --hard
row "reset --hard HEAD (pathspec-free, hard later)" "$SHARED/r1" 2 reset HEAD --hard

# The shared root reached through a symlink, with trailing slashes, or equal to
# the repo root. git reports the physical toplevel, so the root must be canonical.
LINK="$tmp/src-link"
ln -s "$SHARED" "$LINK"
RUNROOT="$LINK" row "reset --hard, shared root is a symlink" "$SHARED/r1" 2 reset --hard
RUNROOT="$LINK/" row "reset --hard, shared root symlink with slash" "$SHARED/r1" 2 reset --hard
RUNROOT="$SHARED//" row "reset --hard, shared root with double slash" "$SHARED/r1" 2 reset --hard
RUNROOT="$SHARED/r1" row "reset --hard, shared root is the repo root" "$SHARED/r1" 2 reset --hard
RUNROOT="$LINK" row "reset --hard via -C, symlinked shared root" "$OUT" 2 -C "$SHARED/r1" reset --hard

# git accepts unambiguous abbreviations of --hard; each must be refused too.
row "reset --h abbreviation" "$SHARED/r1" 2 reset --h
row "reset --ha abbreviation" "$SHARED/r1" 2 reset --ha
row "reset --har abbreviation" "$SHARED/r1" 2 reset --har

# --- passed through unchanged ---------------------------------------------
row "reset --hard outside the shared root" "$OUT/r2" 0 reset --hard
row "reset --hard via -C to outside, cwd inside" "$SHARED/r1" 0 -C "$OUT/r2" reset --hard
row "reset --hard via attached -C to outside" "$SHARED/r1" 0 -C"$OUT/r2" reset --hard
row "sibling dir sharing the name prefix" "$OTHER/r3" 0 reset --hard
RUNROOT="$LINK" row "outside repo, symlinked shared root" "$OUT/r2" 0 reset --hard
RUNROOT="$LINK" row "sibling dir, symlinked shared root" "$OTHER/r3" 0 reset --hard
RUNROOT="$SHARED/r1" row "outside repo, shared root is a repo" "$OUT/r2" 0 reset --hard
row "reset --soft in shared repo" "$SHARED/r1" 0 reset --soft
row "reset without --hard in shared repo" "$SHARED/r1" 0 reset
row "reset -- --hard is a pathspec, not the flag" "$SHARED/r1" 0 reset -- --hard
row "status in shared repo" "$SHARED/r1" 0 status
row "-C shared repo, status" "$OUT" 0 -C "$SHARED/r1" status
row "not a repository: git's own error" "$tmp/none" 128 reset --hard
row "no arguments" "$SHARED/r1" 1

echo "git-wrap: $rows rows, $fails failed"
[[ "$fails" == 0 ]]
