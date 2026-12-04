#!/usr/bin/env bash
# sccache_probe.sh DIR: print the directory a container should mount as /sccache.
#
# Prints DIR when this user can create and delete a file in it (a real write test, not `test -w`,
# which misses read-only mounts and ACL/ownership cases). Otherwise prints a fresh writable
# directory under ${RUNNER_TEMP:-${TMPDIR:-/tmp}} and logs ONE line on stderr saying so, so the
# build runs with a cold but WORKING sccache instead of failing a build script with
# "sccache: error: ... Permission denied" (main run 44583965968, guard-cargo#m60, burst runner).
#
#   usage: sccache_probe.sh DIR      prints the chosen dir on stdout
#          sccache_probe.sh --self-test
set -euo pipefail

writable_dir() { # dir -> 0 when a file can be created and removed in it
  local f
  mkdir -p "${1:?}" 2>/dev/null || return 1
  f=$(mktemp "${1:?}/.sccache-probe.XXXXXX" 2>/dev/null) || return 1
  rm -f "${f:?}" 2>/dev/null || return 1
  return 0
}

probe_writable() { # dir -> 0 when dir and every entry sccache writes into below it is usable
  writable_dir "${1:?}" || return 1
  # sccache dies with "fatal error" when it cannot create preprocessor/ (guard-cargo#m5 rc=101), and the
  # 0-f shard dirs (top level and nested, incl. preprocessor/x/y) must be usable too. One bounded find,
  # depth 3, stops at the first blocker: an unwritable or untraversable dir, a broken symlink, or a
  # non-directory at a hex shard name. Files are never stat'ed (-name and -type filter first), and an
  # unreadable subtree makes find fail, which is a blocker, not a pass.
  local bad=""
  bad=$(find "$1" -mindepth 1 -maxdepth 3 \( -type d \( ! -writable -o ! -executable \) -o -type l -xtype l -o \( \( -name '[0-9a-f]' -o -name preprocessor \) ! -type d \) \) -print -quit 2>/dev/null) || return 1
  [ -z "$bad" ]
}

choose() { # dir -> chosen dir on stdout, one log line on stderr when it fell back
  local want=$1 alt
  if probe_writable "$want"; then
    printf '%s\n' "$want"
    return 0
  fi
  alt=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/sccache.XXXXXX")
  printf 'sccache_probe: %s is not writable by uid %s; using %s (cold cache, sccache still works)\n' "$want" "$(id -u)" "$alt" >&2
  printf '%s\n' "$alt"
}

if [ "${1:-}" = "--self-test" ]; then
  fails=0
  t=$(mktemp -d)
  trap 'rm -rf "${t:?}"' EXIT
  # check NAME DIR keep|fallback: keep = DIR returned as is with no log; fallback = a writable temp dir
  # under $t, exactly one log line. A skipped row prints "skip", never "ok".
  check() {
    local name=$1 dir=$2 want=$3 got ok=0
    got=$(RUNNER_TEMP="$t" choose "$dir" 2>"$t/err") || got=""
    if [ "$want" = keep ]; then
      [ "$got" = "$dir" ] && [ ! -s "$t/err" ] && ok=1
    else
      [ -n "$got" ] && [ "$got" != "$dir" ] && [ -d "$got" ] && probe_writable "$got" && [ "$(wc -l < "$t/err")" = 1 ] && ok=1
    fi
    if [ "$ok" = 1 ]; then echo "ok    $name"; else echo "FAIL  $name got=$got err=$(cat "$t/err")"; fails=1; fi
    rm -f "$t/err"
  }
  # row 1: a writable dir is returned as is, with no log line
  mkdir -p "$t/ok"; check "row 1 writable dir is kept, no log" "$t/ok" keep
  # row 2: a dir that cannot be created (parent is a regular file) falls back, with exactly one log line
  : > "$t/file"
  check "row 2 unusable dir falls back to a writable temp dir, one log line" "$t/file/sub" fallback
  # row 3: an existing dir without write permission falls back (mode-based: skipped when uid 0 ignores modes)
  if [ "$(id -u)" = 0 ]; then echo "skip  row 3 read-only dir: uid 0 ignores directory modes"
  else
    mkdir -p "$t/ro"; chmod 555 "$t/ro"
    check "row 3 read-only dir falls back" "$t/ro" fallback
    chmod 755 "$t/ro"
  fi
  # row 4: a writable top dir whose preprocessor/ subdir is unwritable falls back. sccache creates
  # preprocessor/ itself and dies with "fatal error" (guard-cargo#m5 rc=101) when it cannot; the top-level
  # probe alone passed on a host where a root container had left that subdir root-owned.
  # The file variant is mode-independent, so it also runs under uid 0 (where modes are ignored).
  mkdir -p "$t/pp4"; : > "$t/pp4/preprocessor"
  check "row 4a regular file where preprocessor/ must be falls back (any uid)" "$t/pp4" fallback
  if [ "$(id -u)" = 0 ]; then echo "skip  row 4b unwritable preprocessor/: uid 0 ignores directory modes"
  else
    mkdir -p "$t/pp"; mkdir "$t/pp/preprocessor"; chmod 555 "$t/pp/preprocessor"
    check "row 4b unwritable preprocessor/ subdir falls back" "$t/pp" fallback
    chmod 755 "$t/pp/preprocessor"
  fi
  # row 5: hex shard dirs (0-f) directly under the cache dir are written by sccache too
  mkdir -p "$t/sh5"; : > "$t/sh5/0"
  check "row 5a regular file where shard dir 0 must be falls back (any uid)" "$t/sh5" fallback
  if [ "$(id -u)" = 0 ]; then echo "skip  row 5b unwritable shard dir: uid 0 ignores directory modes"
  else
    mkdir -p "$t/sh5b/0"; chmod 555 "$t/sh5b/0"
    check "row 5b unwritable shard dir 0 falls back" "$t/sh5b" fallback
    chmod 755 "$t/sh5b/0"
  fi
  # row 6: nested shard dirs under preprocessor/ (preprocessor/0/0) must be checked too
  mkdir -p "$t/nq6/preprocessor/0"; : > "$t/nq6/preprocessor/0/0"
  check "row 6a regular file at nested preprocessor/0/0 falls back (any uid)" "$t/nq6" fallback
  if [ "$(id -u)" = 0 ]; then echo "skip  row 6b unwritable nested shard: uid 0 ignores directory modes"
  else
    mkdir -p "$t/nq6b/preprocessor/0/0"; chmod 555 "$t/nq6b/preprocessor/0/0"
    check "row 6b unwritable nested preprocessor/0/0 falls back" "$t/nq6b" fallback
    chmod 755 "$t/nq6b/preprocessor/0/0"
  fi
  # row 7: a dangling symlink at preprocessor/ is a blocker (-e follows links and hides it)
  mkdir -p "$t/dl7"; ln -sfn "$t/nowhere" "$t/dl7/preprocessor"
  check "row 7 dangling symlink at preprocessor/ falls back (any uid)" "$t/dl7" fallback
  # row 8: positive control: a cache tree whose shard and nested dirs are all writable is kept, no log
  mkdir -p "$t/good8/preprocessor/0/0" "$t/good8/0/0"
  check "row 8 writable tree with shard and nested dirs is kept, no log" "$t/good8" keep
  exit "$fails"
fi

[ "$#" -eq 1 ] || { echo "usage: sccache_probe.sh DIR | --self-test" >&2; exit 2; }
choose "$1"
