#!/usr/bin/env bash
# Fast-forward-only release/green-main pointer ratchet and lag monitor.
#
# Advances `refs/heads/release/green-main` ONLY when BOTH Tier-1 (fast pre-merge)
# and Tier-2 (full workspace + GPU) statuses are `success` AND the target SHA is
# a strict fast-forward descendant of the current pointer.
#
# Usage:
#   scripts/release/advance-green-main.sh --self-test
#   scripts/release/advance-green-main.sh --target <sha> --tier1 <status> --tier2 <status> [--ref <ref>] [--dry-run] [--push]
#   scripts/release/advance-green-main.sh --check-lag --green-sha <sha> --main-sha <sha> [--max-commits 10] [--max-hours 6]

set -euo pipefail

MAX_LAG_COMMITS_DEFAULT=10
MAX_LAG_HOURS_DEFAULT=6

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

validate_status_pair() {
  local tier1="$1"
  local tier2="$2"
  if [ "$tier1" != "success" ]; then
    printf 'ERROR: tier1 status is "%s" (must be "success")\n' "$tier1" >&2
    return 1
  fi
  if [ "$tier2" != "success" ]; then
    printf 'ERROR: tier2 status is "%s" (must be "success")\n' "$tier2" >&2
    return 1
  fi
  return 0
}

validate_lag_metrics() {
  local lag_commits="$1"
  local lag_hours="$2"
  local max_commits="$3"
  local max_hours="$4"
  if [ "$lag_commits" -gt "$max_commits" ]; then
    printf 'ALERT: release/green-main lags main by %s commits (limit %s)\n' "$lag_commits" "$max_commits" >&2
    return 1
  fi
  if [ "$lag_hours" -gt "$max_hours" ]; then
    printf 'ALERT: release/green-main lags main by %s hours (limit %s)\n' "$lag_hours" "$max_hours" >&2
    return 1
  fi
  return 0
}

advance_pointer() {
  local repo_dir="$1"
  local target_sha="$2"
  local tier1="$3"
  local tier2="$4"
  local ref_name="$5"
  local dry_run="$6"
  local do_push="$7"

  [ -n "$target_sha" ] || die "target SHA must be non-empty"
  validate_status_pair "$tier1" "$tier2" || exit 1

  git -C "$repo_dir" rev-parse --verify "${target_sha}^{commit}" >/dev/null 2>&1 \
    || die "target SHA '${target_sha}' is not a valid commit in ${repo_dir}"
  local resolved_target
  resolved_target=$(git -C "$repo_dir" rev-parse "${target_sha}^{commit}")

  if git -C "$repo_dir" show-ref --verify --quiet "$ref_name"; then
    local current_sha
    current_sha=$(git -C "$repo_dir" rev-parse "$ref_name")
    if [ "$current_sha" = "$resolved_target" ]; then
      printf 'OK: %s already at %s\n' "$ref_name" "$resolved_target"
      return 0
    fi
    if ! git -C "$repo_dir" merge-base --is-ancestor "$current_sha" "$resolved_target"; then
      die "non-fast-forward refused: ${current_sha} is not an ancestor of ${resolved_target}"
    fi
  fi

  if [ "$dry_run" = "1" ]; then
    printf 'DRY-RUN: would advance %s -> %s\n' "$ref_name" "$resolved_target"
    return 0
  fi

  git -C "$repo_dir" update-ref "$ref_name" "$resolved_target"
  printf 'ADVANCED: %s -> %s\n' "$ref_name" "$resolved_target"

  if [ "$do_push" = "1" ]; then
    git -C "$repo_dir" push origin "${resolved_target}:${ref_name}"
    printf 'PUSHED: %s -> origin\n' "$ref_name"
  fi
}

check_lag() {
  local repo_dir="$1"
  local green_sha="$2"
  local main_sha="$3"
  local max_commits="$4"
  local max_hours="$5"

  [ -n "$green_sha" ] || die "green SHA must be non-empty"
  [ -n "$main_sha" ] || die "main SHA must be non-empty"

  local lag_commits
  lag_commits=$(git -C "$repo_dir" rev-list --count "${green_sha}..${main_sha}")

  local green_ts main_ts diff_s lag_hours
  green_ts=$(git -C "$repo_dir" show -s --format=%ct "$green_sha")
  main_ts=$(git -C "$repo_dir" show -s --format=%ct "$main_sha")
  diff_s=$((main_ts - green_ts))
  if [ "$diff_s" -lt 0 ]; then
    diff_s=0
  fi
  lag_hours=$((diff_s / 3600))

  validate_lag_metrics "$lag_commits" "$lag_hours" "$max_commits" "$max_hours"
  printf 'OK: release/green-main lag_commits=%s (<=%s) lag_hours=%s (<=%s)\n' \
    "$lag_commits" "$max_commits" "$lag_hours" "$max_hours"
}

safe_cleanup_dir() {
  local target="$1"
  if [[ -n "$target" && "$target" != "/" && -d "$target" ]]; then
    rm -rf "${target:?}"
  fi
}

run_self_test() {
  printf 'Running advance-green-main.sh --self-test...\n'
  local tmp_base="${TMPDIR:-/mnt/nvme-raid0/tmp/noah}"
  mkdir -p "$tmp_base"
  local tmp_repo
  tmp_repo=$(mktemp -d "${tmp_base}/green-main-selftest.XXXXXX")
  trap 'safe_cleanup_dir "${tmp_repo:-}"' EXIT

  git -C "$tmp_repo" init -q -b main
  git -C "$tmp_repo" config user.email 'selftest@paiml.local'
  git -C "$tmp_repo" config user.name 'selftest'

  printf 'one\n' > "$tmp_repo/a.txt"
  git -C "$tmp_repo" add a.txt
  git -C "$tmp_repo" commit --no-verify -q -m 'c1'
  local sha1
  sha1=$(git -C "$tmp_repo" rev-parse HEAD)

  printf 'two\n' > "$tmp_repo/a.txt"
  git -C "$tmp_repo" add a.txt
  git -C "$tmp_repo" commit --no-verify -q -m 'c2'
  local sha2
  sha2=$(git -C "$tmp_repo" rev-parse HEAD)

  local rc=0
  # 1. Anti-vacuity: empty target SHA must fail
  rc=0
  (advance_pointer "$tmp_repo" '' 'success' 'success' 'refs/heads/release/green-main' '0' '0') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: empty SHA was accepted'

  # 2. Tier-1 or Tier-2 failure must block advance
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'failure' 'success' 'refs/heads/release/green-main' '0' '0') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: tier1=failure was accepted'
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'success' 'pending' 'refs/heads/release/green-main' '0' '0') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: tier2=pending was accepted'

  # 3. Valid initial set + valid FF advance (sha1 -> sha2) must succeed
  advance_pointer "$tmp_repo" "$sha1" 'success' 'success' 'refs/heads/release/green-main' '0' '0' >/dev/null
  advance_pointer "$tmp_repo" "$sha2" 'success' 'success' 'refs/heads/release/green-main' '0' '0' >/dev/null
  local got_sha
  got_sha=$(git -C "$tmp_repo" rev-parse refs/heads/release/green-main)
  [[ "$got_sha" == "$sha2" ]] || die "self-test failed: expected ${sha2}, got ${got_sha}"

  # 4. Non-FF rewind (sha2 -> sha1) must be refused
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'success' 'success' 'refs/heads/release/green-main' '0' '0') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: non-fast-forward rewind was accepted'

  # 5. Lag threshold alerts
  rc=0
  validate_lag_metrics 11 0 10 6 >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: lag_commits=11 > 10 was accepted'
  rc=0
  validate_lag_metrics 0 7 10 6 >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: lag_hours=7 > 6 was accepted'
  validate_lag_metrics 2 1 10 6

  safe_cleanup_dir "$tmp_repo"
  trap - EXIT
  printf 'PASS: advance-green-main.sh --self-test\n'
}

main() {
  local mode="advance"
  local repo_dir="."
  local target_sha=""
  local tier1=""
  local tier2=""
  local ref_name="refs/heads/release/green-main"
  local dry_run="0"
  local do_push="0"
  local green_sha=""
  local main_sha=""
  local max_commits="$MAX_LAG_COMMITS_DEFAULT"
  local max_hours="$MAX_LAG_HOURS_DEFAULT"

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --self-test)
        run_self_test
        return 0
        ;;
      --check-lag)
        mode="lag"
        shift
        ;;
      --repo)
        repo_dir="${2:-}"
        shift 2
        ;;
      --target)
        target_sha="${2:-}"
        shift 2
        ;;
      --tier1)
        tier1="${2:-}"
        shift 2
        ;;
      --tier2)
        tier2="${2:-}"
        shift 2
        ;;
      --ref)
        ref_name="${2:-}"
        shift 2
        ;;
      --dry-run)
        dry_run="1"
        shift
        ;;
      --push)
        do_push="1"
        shift
        ;;
      --green-sha)
        green_sha="${2:-}"
        shift 2
        ;;
      --main-sha)
        main_sha="${2:-}"
        shift 2
        ;;
      --max-commits)
        max_commits="${2:-}"
        shift 2
        ;;
      --max-hours)
        max_hours="${2:-}"
        shift 2
        ;;
      *)
        die "unknown argument: $1"
        ;;
    esac
  done

  if [ "$mode" = "lag" ]; then
    check_lag "$repo_dir" "$green_sha" "$main_sha" "$max_commits" "$max_hours"
  else
    advance_pointer "$repo_dir" "$target_sha" "$tier1" "$tier2" "$ref_name" "$dry_run" "$do_push"
  fi
}

main "$@"
