#!/usr/bin/env bash
# Fast-forward-only release/green-main pointer ratchet and lag monitor.
#
# Advances `refs/heads/release/green-main` ONLY when BOTH Tier-1 (fast pre-merge)
# and Tier-2 (full workspace + GPU) statuses are `success` AND the target SHA is
# a strict fast-forward descendant of the current pointer.
#
# Usage:
#   scripts/release/advance-green-main.sh --self-test
#   scripts/release/advance-green-main.sh --target <sha> --tier1 <status> --tier2 <status> [--ref <ref>] [--main-ref <ref>] [--dry-run] [--push]
#   scripts/release/advance-green-main.sh --check-lag --green-sha <sha> --main-sha <sha> [--max-commits 10] [--max-hours 6]

set -euo pipefail

MAX_LAG_COMMITS_DEFAULT=10
MAX_LAG_HOURS_DEFAULT=6

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

require_uint() {
  local name="$1"
  local val="$2"
  if [[ "$val" == *$'\n'* ]] || [[ ! "$val" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: invalid non-negative integer for %s: "%s"\n' "$name" "$val" >&2
    return 1
  fi
  return 0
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
  local lag_seconds="$2"
  local max_commits="$3"
  local max_hours="$4"
  require_uint "lag_commits" "$lag_commits" || return 1
  require_uint "lag_seconds" "$lag_seconds" || return 1
  require_uint "max_commits" "$max_commits" || return 1
  require_uint "max_hours" "$max_hours" || return 1

  if [ "$lag_commits" -gt "$max_commits" ]; then
    printf 'ALERT: release/green-main lags main by %s commits (limit %s)\n' "$lag_commits" "$max_commits" >&2
    return 1
  fi
  local max_seconds=$((max_hours * 3600))
  if [ "$lag_seconds" -gt "$max_seconds" ]; then
    printf 'ALERT: release/green-main lags main by %ss (limit %sh = %ss)\n' "$lag_seconds" "$max_hours" "$max_seconds" >&2
    return 1
  fi
  return 0
}

validate_ref_name() {
  local ref_name="$1"
  if [[ "$ref_name" == *$'\n'* ]]; then
    printf 'ERROR: ref name must not contain newlines\n' >&2
    return 1
  fi
  case "$ref_name" in
    -*)
      printf 'ERROR: ref name "%s" must not start with "-"\n' "$ref_name" >&2
      return 1
      ;;
    *..*)
      printf 'ERROR: ref name "%s" must not contain ".."\n' "$ref_name" >&2
      return 1
      ;;
    *.|*.lock)
      printf 'ERROR: ref name "%s" has forbidden suffix\n' "$ref_name" >&2
      return 1
      ;;
  esac
  if [[ ! "$ref_name" =~ ^refs/heads/release/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    printf 'ERROR: ref name "%s" outside allowed refs/heads/release/* namespace\n' "$ref_name" >&2
    return 1
  fi
  if ! git check-ref-format "$ref_name" >/dev/null 2>&1; then
    printf 'ERROR: ref name "%s" failed git check-ref-format\n' "$ref_name" >&2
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
  local main_ref="$8"

  [ -n "$target_sha" ] || die "target SHA must be non-empty"
  [ -n "$main_ref" ] || die "main ref must be non-empty"
  validate_ref_name "$ref_name" || exit 1
  validate_status_pair "$tier1" "$tier2" || exit 1

  local resolved_target resolved_main
  resolved_target=$(git -C "$repo_dir" rev-parse --verify "${target_sha}^{commit}" 2>/dev/null) \
    || die "target SHA '${target_sha}' is not a valid commit in ${repo_dir}"
  resolved_main=$(git -C "$repo_dir" rev-parse --verify "${main_ref}^{commit}" 2>/dev/null) \
    || die "main ref '${main_ref}' is not a valid commit in ${repo_dir}"

  if ! git -C "$repo_dir" merge-base --is-ancestor "$resolved_target" "$resolved_main"; then
    die "target ${resolved_target} is not an ancestor of ${main_ref} (${resolved_main})"
  fi

  local old_sha="0000000000000000000000000000000000000000"
  local already_at_target="0"
  if git -C "$repo_dir" show-ref --verify --quiet "$ref_name"; then
    local current_sha
    current_sha=$(git -C "$repo_dir" rev-parse "$ref_name")
    old_sha="$current_sha"
    if [ "$current_sha" = "$resolved_target" ]; then
      already_at_target="1"
    elif ! git -C "$repo_dir" merge-base --is-ancestor "$current_sha" "$resolved_target"; then
      die "non-fast-forward refused: ${current_sha} is not an ancestor of ${resolved_target}"
    fi
  fi

  if [ "$dry_run" = "1" ]; then
    if [ "$already_at_target" = "1" ]; then
      printf 'DRY-RUN: %s already at %s\n' "$ref_name" "$resolved_target"
    else
      printf 'DRY-RUN: would advance %s -> %s\n' "$ref_name" "$resolved_target"
    fi
    return 0
  fi

  # Push BEFORE local ref update so a push failure never diverges local vs remote,
  # and retries when already_at_target=1 still push idempotently.
  if [ "$do_push" = "1" ]; then
    git -C "$repo_dir" push origin -- "${resolved_target}:${ref_name}" \
      || die "push failed for ${ref_name} -> origin"
    printf 'PUSHED: %s -> origin (%s)\n' "$ref_name" "$resolved_target"
  fi

  if [ "$already_at_target" = "1" ]; then
    printf 'OK: %s already at %s\n' "$ref_name" "$resolved_target"
    return 0
  fi

  git -C "$repo_dir" update-ref "$ref_name" "$resolved_target" "$old_sha" \
    || die "update-ref failed for ${ref_name}"
  printf 'ADVANCED: %s -> %s\n' "$ref_name" "$resolved_target"
}

check_lag() {
  local repo_dir="$1"
  local green_sha="$2"
  local main_sha="$3"
  local max_commits="$4"
  local max_hours="$5"

  [ -n "$green_sha" ] || die "green SHA must be non-empty"
  [ -n "$main_sha" ] || die "main SHA must be non-empty"
  require_uint "max_commits" "$max_commits" || exit 1
  require_uint "max_hours" "$max_hours" || exit 1

  local resolved_green resolved_main
  resolved_green=$(git -C "$repo_dir" rev-parse --verify "${green_sha}^{commit}" 2>/dev/null) \
    || die "green SHA '${green_sha}' is not a valid commit"
  resolved_main=$(git -C "$repo_dir" rev-parse --verify "${main_sha}^{commit}" 2>/dev/null) \
    || die "main SHA '${main_sha}' is not a valid commit"

  if ! git -C "$repo_dir" merge-base --is-ancestor "$resolved_green" "$resolved_main"; then
    die "inverted or diverged pointer: ${resolved_green} is not an ancestor of ${resolved_main}"
  fi

  local lag_commits
  lag_commits=$(git -C "$repo_dir" rev-list --count "${resolved_green}..${resolved_main}")

  local green_ts main_ts diff_s
  green_ts=$(git -C "$repo_dir" show -s --format=%ct "$resolved_green")
  main_ts=$(git -C "$repo_dir" show -s --format=%ct "$resolved_main")
  diff_s=$((main_ts - green_ts))
  if [ "$diff_s" -lt 0 ]; then
    diff_s=0
  fi

  validate_lag_metrics "$lag_commits" "$diff_s" "$max_commits" "$max_hours" || exit 1
  printf 'OK: release/green-main lag_commits=%s (<=%s) lag_seconds=%s (<=%sh)\n' \
    "$lag_commits" "$max_commits" "$diff_s" "$max_hours"
}

safe_cleanup_dir() {
  local target="$1"
  if [[ -n "$target" && "$target" != "/" && -d "$target" ]]; then
    rm -rf "${target:?}"
  fi
}

run_self_test() {
  printf 'Running advance-green-main.sh --self-test...\n'
  local tmp_base="${TMPDIR:-/tmp}"
  mkdir -p "$tmp_base"
  local tmp_root
  tmp_root=$(mktemp -d "${tmp_base}/green-main-selftest.XXXXXX")
  trap 'safe_cleanup_dir "${tmp_root:-}"' EXIT

  local tmp_repo="${tmp_root}/work"
  local tmp_origin="${tmp_root}/origin.git"
  mkdir -p "$tmp_repo" "$tmp_origin"
  git init --bare -q "$tmp_origin"

  git -C "$tmp_repo" init -q -b main
  git -C "$tmp_repo" config user.email 'selftest@paiml.local'
  git -C "$tmp_repo" config user.name 'selftest'
  git -C "$tmp_repo" remote add origin "$tmp_origin"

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
  # 1. Anti-vacuity: empty target SHA and empty main_ref must fail
  rc=0
  (advance_pointer "$tmp_repo" '' 'success' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: empty SHA was accepted'
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'success' 'success' 'refs/heads/release/green-main' '0' '0' '') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: empty main_ref was accepted'

  # 2. Tier-1 or Tier-2 failure must block advance
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'failure' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: tier1=failure was accepted'
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'success' 'pending' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: tier2=pending was accepted'

  # 3. Valid initial set + valid FF advance (sha1 -> sha2) must succeed
  advance_pointer "$tmp_repo" "$sha1" 'success' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main' >/dev/null
  advance_pointer "$tmp_repo" "$sha2" 'success' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main' >/dev/null
  local got_sha
  got_sha=$(git -C "$tmp_repo" rev-parse refs/heads/release/green-main)
  [[ "$got_sha" == "$sha2" ]] || die "self-test failed: expected ${sha2}, got ${got_sha}"

  # 4. Non-FF rewind (sha2 -> sha1) must be refused
  rc=0
  (advance_pointer "$tmp_repo" "$sha1" 'success' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: non-fast-forward rewind was accepted'

  # 5. Forbidden --ref (refs/heads/main, leading dash, .., .lock, trailing dot, multiline) must be refused
  local bad_ref
  for bad_ref in \
    'refs/heads/main' \
    '-bad' \
    'refs/heads/release/a..b' \
    'refs/heads/release/foo.lock' \
    'refs/heads/release/foo.' \
    $'refs/heads/release/ok\nrefs/heads/main'; do
    rc=0
    (advance_pointer "$tmp_repo" "$sha2" 'success' 'success' "$bad_ref" '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
    [[ "$rc" -ne 0 ]] || die "self-test failed: forbidden ref '${bad_ref}' was accepted"
  done

  # 6. Feature branch commit (not ancestor of main) must be refused; custom --main-ref accepted
  git -C "$tmp_repo" checkout -q -b feat-side "$sha1"
  printf 'side\n' > "$tmp_repo/side.txt"
  git -C "$tmp_repo" add side.txt
  git -C "$tmp_repo" commit --no-verify -q -m 'side1'
  local side_sha
  side_sha=$(git -C "$tmp_repo" rev-parse HEAD)
  git -C "$tmp_repo" checkout -q main
  rc=0
  (advance_pointer "$tmp_repo" "$side_sha" 'success' 'success' 'refs/heads/release/green-main' '0' '0' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: non-main feature commit was accepted'
  advance_pointer "$tmp_repo" "$side_sha" 'success' 'success' 'refs/heads/release/side-green' '0' '0' 'refs/heads/feat-side' >/dev/null

  # 7. --push atomicity & idempotent retry:
  # (a) Local ref already at sha2 (from step 3), remote has nothing -> --push must still push!
  advance_pointer "$tmp_repo" "$sha2" 'success' 'success' 'refs/heads/release/green-main' '0' '1' 'refs/heads/main' >/dev/null
  local remote_sha
  remote_sha=$(git -C "$tmp_origin" rev-parse refs/heads/release/green-main)
  [[ "$remote_sha" == "$sha2" ]] || die "self-test failed: idempotent --push did not update origin (got ${remote_sha})"
  # (b) Broken remote must fail WITHOUT advancing local ref
  git -C "$tmp_repo" remote set-url origin "${tmp_root}/nonexistent.git"
  rc=0
  (advance_pointer "$tmp_repo" "$sha2" 'success' 'success' 'refs/heads/release/push-atomic' '0' '1' 'refs/heads/main') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: push to missing remote succeeded'
  if git -C "$tmp_repo" show-ref --verify --quiet refs/heads/release/push-atomic; then
    die 'self-test failed: local ref advanced despite failed push'
  fi
  git -C "$tmp_repo" remote set-url origin "$tmp_origin"

  # 8. check_lag must reject inverted or diverged pointers, accept valid ancestor
  check_lag "$tmp_repo" "$sha1" "$sha2" 10 6 >/dev/null
  rc=0
  (check_lag "$tmp_repo" "$sha2" "$sha1" 10 6) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: inverted green/main lag was accepted'
  rc=0
  (check_lag "$tmp_repo" "$side_sha" "$sha2" 10 6) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: diverged green/main lag was accepted'

  # 9. Lag threshold alerts: exact seconds (6h00m01s fails 6h, 6h00m00s passes) + fail-closed invalid inputs
  rc=0
  validate_lag_metrics 11 0 10 6 >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: lag_commits=11 > 10 was accepted'
  rc=0
  validate_lag_metrics 0 21601 10 6 >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: lag_seconds=21601 (6h00m01s) > 6h was accepted'
  validate_lag_metrics 0 21600 10 6
  rc=0
  validate_lag_metrics 0 0 'abc' 6 >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: non-numeric max_commits accepted'
  rc=0
  validate_lag_metrics 0 0 10 '' >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: empty max_hours accepted'

  # 10. Missing flag value must fail cleanly
  rc=0
  (main --max-commits) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: trailing --max-commits without value accepted'

  safe_cleanup_dir "$tmp_root"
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
  local main_ref="refs/heads/main"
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
        [ "$#" -ge 2 ] || die "missing value for $1"
        repo_dir="$2"
        shift 2
        ;;
      --target)
        [ "$#" -ge 2 ] || die "missing value for $1"
        target_sha="$2"
        shift 2
        ;;
      --tier1)
        [ "$#" -ge 2 ] || die "missing value for $1"
        tier1="$2"
        shift 2
        ;;
      --tier2)
        [ "$#" -ge 2 ] || die "missing value for $1"
        tier2="$2"
        shift 2
        ;;
      --ref)
        [ "$#" -ge 2 ] || die "missing value for $1"
        ref_name="$2"
        shift 2
        ;;
      --main-ref)
        [ "$#" -ge 2 ] || die "missing value for $1"
        main_ref="$2"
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
        [ "$#" -ge 2 ] || die "missing value for $1"
        green_sha="$2"
        shift 2
        ;;
      --main-sha)
        [ "$#" -ge 2 ] || die "missing value for $1"
        main_sha="$2"
        shift 2
        ;;
      --max-commits)
        [ "$#" -ge 2 ] || die "missing value for $1"
        max_commits="$2"
        shift 2
        ;;
      --max-hours)
        [ "$#" -ge 2 ] || die "missing value for $1"
        max_hours="$2"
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
    advance_pointer "$repo_dir" "$target_sha" "$tier1" "$tier2" "$ref_name" "$dry_run" "$do_push" "$main_ref"
  fi
}

main "$@"
