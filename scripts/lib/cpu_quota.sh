#!/usr/bin/env bash
# cpu_quota.sh -- how many cores may this process use, when a cgroup limits it?
#
# WHY. The speed receipt of 0.83.0 was taken inside a build slice limited to 6 cores: apr ran 16 threads
# on them and showed about half its speed. nproc does not see such a quota (it counts CPUs, not time), so
# nothing in the receipt said so.
#
# usage: source it and call `cpu_quota`; or run it:  cpu_quota.sh | cpu_quota.sh --self-test
# Prints the smallest quota from this process's cgroup up to the root, in cores with one decimal, and
# nothing when there is none (also on macOS, and where cgroup v2 is not mounted).
# bash-3.2 safe: host_receipt.sh runs it on macOS too.

cpu_quota() { # cpu_quota [cgroup mount] [/proc/<pid>/cgroup]
  local root=${1:-/sys/fs/cgroup} self=${2:-/proc/self/cgroup} dir quota period min=""
  [ -r "$self" ] || return 0
  dir=$(sed -n 's/^0:://p' "$self")
  [ -n "$dir" ] || return 0
  dir=${dir%/}
  while :; do # the top one too: in a container it is the container's own and carries its limit
    if read -r quota period 2> /dev/null < "$root$dir/cpu.max" && [ "$quota" != max ]; then
      quota=$((quota * 10 / period))
      if [ -z "$min" ] || [ "$quota" -lt "$min" ]; then min=$quota; fi
    fi
    [ -n "$dir" ] || break
    dir=${dir%/*}
  done
  [ -z "$min" ] || printf '%s.%s\n' "$((min / 10))" "$((min % 10))"
}

cpu_quota_self_test() {
  local d bad=0
  d=$(mktemp -d) || return 2
  mkdir -p "$d/cg/user/build/job"
  t() { # t <name> <want> <user> <build> <job>   each a cpu.max line, or - for no file
    local got f; rm -f "$d"/cg/user/cpu.max "$d"/cg/user/build/cpu.max "$d"/cg/user/build/job/cpu.max
    f=$d/cg/user; [ "$3" = - ] || printf '%s\n' "$3" > "$f/cpu.max"
    f=$f/build;   [ "$4" = - ] || printf '%s\n' "$4" > "$f/cpu.max"
    f=$f/job;     [ "$5" = - ] || printf '%s\n' "$5" > "$f/cpu.max"
    got=$(cpu_quota "$d/cg" "$d/self")
    if [ "$got" = "$2" ]; then echo "ok    $1: '$got'"; else echo "FAIL  $1: '$got', want '$2'"; bad=1; fi
  }
  printf '0::/user/build/job\n' > "$d/self"
  t "no limit anywhere"             ""    "max 100000"     "max 100000"    "max 100000"
  t "the parent slice is limited"   6.0   "max 100000"     "600000 100000" "max 100000"
  t "the smallest of two counts"    4.2   "1600000 100000" "420000 100000" "max 100000"
  t "the outer one is the smaller"  2.0   "200000 100000"  "420000 100000" -
  t "another period"                1.5   -                -               "75000 50000"
  printf '0::/\n' > "$d/self"; printf '600000 100000\n' > "$d/cg/cpu.max"
  t "a container with its own limit" 6.0  -                -               -
  printf '0::/user/build/job\n' > "$d/self"
  t "the top limits, a slice does not" 6.0 "max 100000"    -               -
  rm -f "$d/cg/cpu.max"
  printf '1:cpu:/user\n' > "$d/self"
  t "no cgroup v2 line"             ""    "600000 100000"  -               -
  rm -f "$d/self"
  t "no /proc (macOS)"              ""    "600000 100000"  -               -
  rm -rf "${d:?}"
  [ "$bad" -eq 0 ] && echo "PASS  cpu_quota self-test: 9 rows"
  return "$bad"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    --self-test) cpu_quota_self_test ;;
    "") cpu_quota ;;
    *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
  esac
fi
