#!/usr/bin/env bash
# sccache_probe.sh DIR: print the directory a container should mount as /sccache.
#
# Prints DIR when this user can create and delete a file in it (a real write test, not `test -w`,
# which misses read-only mounts and ACL/ownership cases). Otherwise prints a fresh writable
# directory under ${RUNNER_TEMP:-${TMPDIR:-/tmp}} and logs ONE line on stderr saying so, so the
# build runs with a cold but WORKING sccache instead of failing a build script with
# "sccache: error: ... Permission denied" (main run 44583965968, guard-cargo#m60, burst runner).
#
#   usage: sccache_probe.sh DIR                  prints the chosen dir on stdout (host uid)
#          sccache_probe.sh --in-container DIR IMAGE  same, but probed as the build container user inside IMAGE
#          sccache_probe.sh --self-test
set -euo pipefail

writable_dir() { # dir -> 0 when a file can be created and removed in it
  local f
  mkdir -p "${1:?}" 2>/dev/null || return 1
  f=$(mktemp "${1:?}/.sccache-probe.XXXXXX" 2>/dev/null) || return 1
  rm -f "${f:?}" 2>/dev/null || return 1
  return 0
}

shard_ok() { # path -> 0 when path is absent, or a directory sccache can read, write and traverse
  if [ -L "$1" ] && [ ! -e "$1" ]; then return 1; fi # dangling symlink: -e follows the link and hides it
  [ -e "$1" ] || return 0                             # absent, or gone since the glob: sccache creates it
  [ -d "$1" ] && [ -r "$1" ] && [ -w "$1" ] && [ -x "$1" ]
}

probe_writable() { # dir -> 0 when dir and every shard dir sccache writes into below it is usable
  writable_dir "${1:?}" || return 1
  # sccache dies with "fatal error" when it cannot create preprocessor/ (guard-cargo#m5 rc=101), and the
  # 0-f shard dirs (top level and nested, incl. preprocessor/x/y) must be usable too. Only these names are
  # checked: <dir>/h, <dir>/h/h, preprocessor, preprocessor/h, preprocessor/h/h (h = 0-f). Globs list shard
  # names; no cache object is opened, read or stat'ed, so a concurrent create or unlink cannot fail the
  # probe, and lost+found or a stray entry cannot force a fallback. Checks run top-down and stop at the first
  # blocker, so a shard that cannot be read is never globbed into.
  local p
  for p in "$1"/[0-9a-f] "$1"/preprocessor; do shard_ok "$p" || return 1; done
  for p in "$1"/[0-9a-f]/[0-9a-f] "$1"/preprocessor/[0-9a-f]; do shard_ok "$p" || return 1; done
  for p in "$1"/preprocessor/[0-9a-f]/[0-9a-f]; do shard_ok "$p" || return 1; done
  return 0
}

fallback_dir() { # -> a fresh temp dir any uid can write. mktemp makes 0700, owned by the host uid: unusable by a
  local alt                # container uid that differs (userns-remap, rootless), so it is chmod'ed 1777
  alt=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/sccache.XXXXXX") || return 1
  chmod 1777 "$alt" || { rm -rf "${alt:?}"; return 1; }
  printf '%s\n' "$alt"
}

choose() { # dir -> chosen dir on stdout, one log line on stderr when it fell back
  local want=$1 alt
  if probe_writable "$want"; then
    printf '%s\n' "$want"
    return 0
  fi
  alt=$(fallback_dir) || return 1
  printf 'sccache_probe: %s is not writable by uid %s; using %s (cold cache, sccache still works)\n' "$want" "$(id -u)" "$alt" >&2
  printf '%s\n' "$alt"
}

# CONTAINER_PROBE: POSIX sh run inside the container against /sccache. It walks the SAME dirs as probe_writable
# (the top dir, then the 0-f shards and preprocessor/, then their nested shards), top-down, and in each existing dir
# creates and removes a file. A level is globbed only after the level above passed, as probe_writable does, so a
# shard that cannot be read is never globbed into. An absent dir is skipped: sccache creates it.
CONTAINER_PROBE='chk() {
  if [ -L "$1" ] && [ ! -e "$1" ]; then exit 1; fi
  [ -e "$1" ] || return 0
  f=$(mktemp "$1/.sccache-probe.XXXXXX" 2>/dev/null) || exit 1; rm -f "$f" || exit 1
}
chk /sccache
for p in /sccache/[0-9a-f] /sccache/preprocessor; do chk "$p"; done
for p in /sccache/[0-9a-f]/[0-9a-f] /sccache/preprocessor/[0-9a-f]; do chk "$p"; done
for p in /sccache/preprocessor/[0-9a-f]/[0-9a-f]; do chk "$p"; done'

# container_writable DIR IMAGE -> 0 when the container user can write DIR and every shard dir sccache writes below
# it (CONTAINER_PROBE). It runs as the SAME uid:gid as the real build container (ci/sections.yml `docker run --user`),
# so it probes the identity sccache actually uses. docker's own errors (daemon, image pull) stay on stderr.
container_writable() {
  "${SCCACHE_PROBE_DOCKER:-docker}" run --rm --user "$(id -u):$(id -g)" -v "$1:/sccache" "$2" \
    sh -c "$CONTAINER_PROBE" >/dev/null
}

choose_in_container() { # dir image -> dir on stdout. Created on the host first, so docker never makes it root-owned.
  # Falls back to a 1777 temp dir when the container cannot write it; exits 1 when the fallback is not writable either.
  local want=$1 alt
  if mkdir -p "$want" 2>/dev/null && container_writable "$want" "$2"; then
    printf '%s\n' "$want"
    return 0
  fi
  alt=$(fallback_dir) || { echo "sccache_probe: FAIL cannot create a fallback cache dir" >&2; return 1; }
  if ! container_writable "$alt" "$2"; then
    rm -rf "${alt:?}"
    echo "sccache_probe: FAIL neither $want nor $alt is writable by the container uid $(id -u) in $2" >&2
    return 1
  fi
  printf 'sccache_probe: %s is not writable by the container uid %s in %s; using %s (cold cache, sccache still works)\n' "$want" "$(id -u)" "$2" "$alt" >&2
  printf '%s\n' "$alt"
}

if [ "${1:-}" = "--in-container" ]; then
  [ "$#" -eq 3 ] || { echo "usage: sccache_probe.sh --in-container DIR IMAGE" >&2; exit 2; }
  choose_in_container "$2" "$3"
  exit 0
fi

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
  # row 1b: a target that does not exist yet is created and kept, no log (row 1 pre-creates its dir)
  check "row 1b nonexistent writable dir is created and kept, no log" "$t/new1b/ok" keep
  # row 9a: a cache dir that is itself a symlink must still be walked. find without -H does not follow
  # a symlink at the start path, so a broken preprocessor/ behind it passed silently.
  mkdir -p "$t/real9"; : > "$t/real9/preprocessor"; ln -sfn "$t/real9" "$t/sym9"
  check "row 9a symlinked cache dir with a file at preprocessor/ falls back (any uid)" "$t/sym9" fallback
  # row 10a: entries sccache never writes (a stray dangling link beside the shard tree) must not force a fallback
  mkdir -p "$t/oos10"; ln -sfn "$t/nowhere" "$t/oos10/stray"
  check "row 10a dangling symlink outside the shard tree is kept (any uid)" "$t/oos10" keep
  # row 10b: an unwritable lost+found (ext4 mountpoint) must not force a fallback (mode-based: skipped as uid 0)
  if [ "$(id -u)" = 0 ]; then echo "skip  row 10b unwritable lost+found: uid 0 ignores directory modes"
  else
    mkdir -p "$t/oos10b/lost+found"; chmod 000 "$t/oos10b/lost+found"
    check "row 10b unwritable lost+found outside the shard tree is kept" "$t/oos10b" keep
    chmod 755 "$t/oos10b/lost+found"
  fi
  # row 11: a cache object at hex/hex/<hash> is never stat'ed, so a dangling link there is not a blocker
  mkdir -p "$t/obj11/0/0"; ln -sfn "$t/nowhere" "$t/obj11/0/0/abcd"
  check "row 11 dangling symlink at a cache object path is kept (any uid)" "$t/obj11" keep
  # row 12: an unreadable (mode 300) preprocessor/x/y shard dir is a blocker (mode-based: skipped as uid 0)
  if [ "$(id -u)" = 0 ]; then echo "skip  row 12 unreadable preprocessor/0/0: uid 0 ignores directory modes"
  else
    mkdir -p "$t/ur12/preprocessor/0/0"; chmod 300 "$t/ur12/preprocessor/0/0"
    check "row 12 unreadable preprocessor/0/0 falls back" "$t/ur12" fallback
    chmod 755 "$t/ur12/preprocessor/0/0"
  fi
  # row 13: a stray unreadable dir under preprocessor/ is outside sccache's shard tree, so it is kept (no slash)
  mkdir -p "$t/s13/preprocessor/lost"; chmod 000 "$t/s13/preprocessor/lost"
  check "row 13 unreadable stray dir under preprocessor/ is kept (no slash)" "$t/s13" keep
  # row 14: the same stray dir with a trailing slash on the cache dir gives the same answer
  check "row 14 unreadable stray dir under preprocessor/ is kept (trailing slash)" "$t/s13/" keep
  chmod 755 "$t/s13/preprocessor/lost"
  # row 15: churn. A leaf shard dir holding thousands of cache objects, emptied while the probe runs, must not
  # fall back. A walk that lists a leaf and stats each entry fails with ENOENT on the first unlink.
  mkdir -p "$t/ch15/0/0"
  ( while :; do for i in $(seq 3000); do : > "$t/ch15/0/0/f$i"; done
      for f in "$t"/ch15/0/0/f*; do rm -f "${f:?}"; done; done ) >/dev/null 2>&1 &
  churn=$!
  miss=0
  for _ in $(seq 20); do
    got=$(RUNNER_TEMP="$t" choose "$t/ch15" 2>/dev/null) || got=""
    [ "$got" = "$t/ch15" ] || miss=$((miss + 1))
  done
  kill "$churn" 2>/dev/null || true
  wait "$churn" 2>/dev/null || true
  if [ "$miss" = 0 ]; then echo "ok    row 15 churn in a leaf shard dir keeps the cache (20 runs)"
  else echo "FAIL  row 15 churn in a leaf shard dir fell back $miss of 20 runs"; fails=1; fi
  # row 16: the host probe above runs as the host uid, but sccache writes as the container uid inside the
  # mount (guard-cargo#m5: "failed to create directory /sccache/preprocessor"). A mount the container cannot
  # write is replaced by a temp dir with one log line. Stub docker: false = cannot write, true = can write.
  mkdir -p "$t/c16"
  # The stub docker records its argv in $t/dlog and accepts a mount when the host dir is 1777 or holds .accept (a stand-in for a container uid that differs).
  printf '%s\n' '#!/usr/bin/env bash' 'printf "%s " "$@" >> "$DOCKER_LOG"; printf "\n" >> "$DOCKER_LOG"' \
    'h=${6%:/sccache}; [ -e "$h/.accept" ] || [ "$(stat -c %a "$h")" = 1777 ] && exit 0; exit 1' > "$t/docker16"
  chmod 755 "$t/docker16"
  dk() { RUNNER_TEMP="$t" SCCACHE_PROBE_DOCKER="$t/docker16" DOCKER_LOG="$t/dlog" bash "${BASH_SOURCE[0]}" --in-container "$@"; }
  # row 16a: a cache dir the container cannot write (mode 755) is replaced by a fallback the container CAN write
  # (mode 1777, not mktemp's 0700), with one log line
  mkdir -p "$t/c16a"; chmod 755 "$t/c16a"
  got=$(dk "$t/c16a" img:x 2>"$t/err16a") || got=""
  if [ -n "$got" ] && [ "$got" != "$t/c16a" ] && [ -d "$got" ] && [ "$(stat -c %a "$got")" = 1777 ] \
     && [ "$(wc -l < "$t/err16a")" = 1 ]; then echo "ok    row 16a unwritable cache falls back to a container-writable 1777 dir, one log line"
  else echo "FAIL  row 16a unwritable cache falls back to a container-writable dir, got=$got"; fails=1; fi
  # row 16b: a cache dir the container can write (mode 777) is kept, no log
  mkdir -p "$t/c16b"; : > "$t/c16b/.accept"
  got=$(dk "$t/c16b" img:x 2>"$t/err16b") || got=""
  if [ "$got" = "$t/c16b" ] && [ ! -s "$t/err16b" ]; then echo "ok    row 16b cache the container can write is kept, no log"
  else echo "FAIL  row 16b cache the container can write is kept, got=$got"; fails=1; fi
  # row 16c: when neither the cache nor the fallback is writable by the container, fail loudly: exit non-zero,
  # no path on stdout (never hand a build a mount that cannot work)
  got=$(SCCACHE_PROBE_DOCKER=false RUNNER_TEMP="$t" bash "${BASH_SOURCE[0]}" --in-container "$t/c16c" img:x 2>"$t/err16c") && rc=0 || rc=$?
  if [ "$rc" != 0 ] && [ -z "$got" ]; then echo "ok    row 16c no writable dir in the container exits non-zero"
  else echo "FAIL  row 16c no writable dir in the container must exit non-zero, rc=$rc got=$got"; fails=1; fi
  # row 16d: a cache dir that does not exist yet is created on the host BEFORE docker mounts it (else the daemon
  # creates it root-owned); the stub accepts everything here, so the dir must be kept and must exist
  got=$(SCCACHE_PROBE_DOCKER=true RUNNER_TEMP="$t" bash "${BASH_SOURCE[0]}" --in-container "$t/c16d/sub" img:x 2>"$t/err16d") || got=""
  if [ "$got" = "$t/c16d/sub" ] && [ -d "$t/c16d/sub" ]; then echo "ok    row 16d absent cache dir is created on the host before the mount"
  else echo "FAIL  row 16d absent cache dir is created on the host before the mount, got=$got"; fails=1; fi
  # row 16e: the probe runs as the same uid:gid the real build container uses, with the cache mounted at /sccache
  mkdir -p "$t/c16e"; : > "$t/c16e/.accept"
  rm -f "$t/dlog"; dk "$t/c16e" img:x >/dev/null 2>&1 || true
  if grep -qF -- "--user $(id -u):$(id -g) -v $t/c16e:/sccache img:x" "$t/dlog"; then echo "ok    row 16e probe runs as the build container user with the cache at /sccache"
  else echo "FAIL  row 16e probe argv does not match the build container: $(cat "$t/dlog" 2>/dev/null)"; fails=1; fi
  # row 16f: the container probe checks the same shard dirs as the host probe. Stub docker17 runs the probe
  # command on the host with /sccache mapped to the mount, so a regular file where shard 0 must be is seen
  # (mode-independent). The top dir is writable, so only a shard-level check can reject it.
  printf '%s\n' '#!/usr/bin/env bash' 'h=${6%:/sccache}; c=${!#}; exec sh -c "${c//\/sccache/$h}"' > "$t/docker17"
  chmod 755 "$t/docker17"
  mkdir -p "$t/c16f" "$t/c16f-rt"; : > "$t/c16f/0"
  got=$(SCCACHE_PROBE_DOCKER="$t/docker17" RUNNER_TEMP="$t/c16f-rt" bash "${BASH_SOURCE[0]}" --in-container "$t/c16f" img:x 2>"$t/err16f") || got=""
  if [ -n "$got" ] && [ "$got" != "$t/c16f" ] && [ -d "$got" ]; then echo "ok    row 16f container probe rejects a shard the container cannot write, falls back"
  else echo "FAIL  row 16f container probe must check shard dirs, got=$got"; fails=1; fi
  # row 16g: when the fallback also fails the container probe, the temp fallback dir is removed (no leftover dir)
  mkdir -p "$t/c16g-rt"
  got=$(SCCACHE_PROBE_DOCKER=false RUNNER_TEMP="$t/c16g-rt" bash "${BASH_SOURCE[0]}" --in-container "$t/c16g" img:x 2>"$t/err16g") && rc=0 || rc=$?
  if [ "$rc" != 0 ] && [ -z "$(ls -A "$t/c16g-rt")" ]; then echo "ok    row 16g failed fallback leaves no temp dir behind"
  else echo "FAIL  row 16g failed fallback left a temp dir: $(ls -A "$t/c16g-rt" | tr '\n' ' ')"; fails=1; fi
  # row 16h: in a container, sh is PID 1, so $$ is always 1. Stub docker18 runs the probe with $$ forced to 1
  # and a leftover .sccache-probe.1 (a dir here) in the cache dir. The probe must pick a unique name, not collide.
  mkdir -p "$t/c16h/.sccache-probe.1"; chmod 777 "$t/c16h"; : > "$t/c16h/.accept"
  cat > "$t/docker18" <<'STUB'
#!/bin/bash
for a; do case $a in *:/sccache) h=${a%:/sccache} ;; esac; done
for last; do :; done
s=${last//\$\$/1}; s=${s//\/sccache/$h}
exec sh -c "$s"
STUB
  chmod 755 "$t/docker18"
  got=$(SCCACHE_PROBE_DOCKER="$t/docker18" RUNNER_TEMP="$t/c16h-rt" bash "${BASH_SOURCE[0]}" --in-container "$t/c16h" img:x 2>"$t/err16h") || got=""
  if [ "$got" = "$t/c16h" ]; then echo "ok    row 16h probe file name is unique when sh is PID 1 (\$\$ = 1)"
  else echo "FAIL  row 16h probe collides on .sccache-probe.1 when \$\$ = 1, got=$got"; fails=1; fi
  # row 16i: sections.yml runs the host mkdir of the sccache dir under set -e; it must not abort before the fallback
  sec="$(dirname "${BASH_SOURCE[0]}")/../../ci/sections.yml"
  if grep -qF 'mkdir -p "$sc" 2>/dev/null || true' "$sec"; then echo "ok    row 16i sccache host mkdir cannot abort the step under set -e"
  else echo "FAIL  row 16i ci/sections.yml host mkdir of \$sc is unguarded under set -e"; fails=1; fi
  exit "$fails"
fi

[ "$#" -eq 1 ] || { echo "usage: sccache_probe.sh DIR | --in-container DIR IMAGE | --self-test" >&2; exit 2; }
choose "$1"
