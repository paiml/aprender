#!/usr/bin/env bash
# Fast pre-merge release-check gate (<=3m budget).
#
# Verifies version sync, semver validity across root and facade workspaces,
# absence of dev .cargo/config.toml patch overrides, and crate packaging hygiene
# with anti-vacuity enforcement.
#
# Usage:
#   scripts/ci/release-check.sh --self-test
#   scripts/ci/release-check.sh [--repo <path>]

set -euo pipefail

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

is_valid_semver() {
  local ver="$1"
  printf '%s\n' "$ver" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$'
}

extract_workspace_version() {
  local manifest="$1"
  [ -f "$manifest" ] || die "missing manifest: ${manifest}"
  local ver
  ver=$(awk -F'"' '/^version = "/ { print $2; exit }' "$manifest")
  if ! is_valid_semver "$ver"; then
    die "invalid semver '${ver}' in ${manifest}"
  fi
  printf '%s\n' "$ver"
}

check_no_dev_cargo_config() {
  local repo_dir="$1"
  if [ -f "${repo_dir}/.cargo/config.toml" ]; then
    die "dev .cargo/config.toml found in ${repo_dir}; release trees must not carry local [patch.crates-io]"
  fi
}

check_crate_count_non_vacuous() {
  local count="$1"
  local min_crates="$2"
  if [ "$count" -lt "$min_crates" ]; then
    die "vacuous crate check: saw ${count} crate(s), expected >= ${min_crates}"
  fi
}

safe_cleanup_dir() {
  local target="$1"
  if [[ -n "$target" && "$target" != "/" && -d "$target" ]]; then
    rm -rf "${target:?}"
  fi
}

run_self_test() {
  printf 'Running release-check.sh --self-test...\n'
  local tmp_base="${TMPDIR:-/mnt/nvme-raid0/tmp/noah}"
  mkdir -p "$tmp_base"
  local tmp_dir
  tmp_dir=$(mktemp -d "${tmp_base}/release-check-selftest.XXXXXX")
  trap 'safe_cleanup_dir "${tmp_dir:-}"' EXIT

  local rc=0
  # 1. Invalid semver must fail
  printf '[workspace.package]\nversion = "not-a-version"\n' > "$tmp_dir/bad.toml"
  rc=0
  (extract_workspace_version "$tmp_dir/bad.toml") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: invalid semver accepted'

  # 2. Valid semver must pass
  printf '[workspace.package]\nversion = "0.83.3"\n' > "$tmp_dir/good.toml"
  local got
  got=$(extract_workspace_version "$tmp_dir/good.toml")
  [[ "$got" == '0.83.3' ]] || die "self-test failed: expected 0.83.3, got ${got}"

  # 3. Dev .cargo/config.toml must be refused
  mkdir -p "$tmp_dir/.cargo"
  printf '[patch.crates-io]\n' > "$tmp_dir/.cargo/config.toml"
  rc=0
  (check_no_dev_cargo_config "$tmp_dir") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: dev .cargo/config.toml was accepted'
  rm -f "$tmp_dir/.cargo/config.toml"
  check_no_dev_cargo_config "$tmp_dir"

  # 4. Anti-vacuity: 0 crates must fail, 70+ must pass
  rc=0
  (check_crate_count_non_vacuous 0 70) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: 0-crate vacuous check accepted'
  check_crate_count_non_vacuous 82 70

  safe_cleanup_dir "$tmp_dir"
  trap - EXIT
  printf 'PASS: release-check.sh --self-test\n'
}

run_release_check() {
  local repo_dir="$1"
  local root_ver facade_ver
  root_ver=$(extract_workspace_version "${repo_dir}/Cargo.toml")
  facade_ver=$(extract_workspace_version "${repo_dir}/crates/facades/Cargo.toml")
  check_no_dev_cargo_config "$repo_dir"

  printf 'release-check: root=%s facade=%s\n' "$root_ver" "$facade_ver"

  (cd "$repo_dir" && bash scripts/bump-version.sh --check)

  local contents_out crates_checked
  contents_out=$(cd "$repo_dir" && bash scripts/release/check_crate_contents.sh)
  printf '%s\n' "$contents_out"
  crates_checked=$(printf '%s\n' "$contents_out" | awk 'match($0, /crates=([0-9]+)/, m) { print m[1] }')
  crates_checked="${crates_checked:-0}"
  check_crate_count_non_vacuous "$crates_checked" 70

  printf 'PASS: release-check (root=%s facade=%s crates=%s)\n' "$root_ver" "$facade_ver" "$crates_checked"
}

main() {
  local repo_dir="."
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --self-test)
        run_self_test
        return 0
        ;;
      --repo)
        repo_dir="${2:-}"
        shift 2
        ;;
      *)
        die "unknown argument: $1"
        ;;
    esac
  done

  run_release_check "$repo_dir"
}

main "$@"
