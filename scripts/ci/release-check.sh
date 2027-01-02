#!/usr/bin/env bash
# Fast pre-merge release-check gate (<=3m budget).
#
# Verifies version sync, semver validity across root and facade workspaces,
# absence of dev .cargo/config(.toml) patch overrides, and crate packaging
# hygiene with anti-vacuity enforcement.
#
# Usage:
#   scripts/ci/release-check.sh --self-test
#   scripts/ci/release-check.sh [--repo <path>]

set -euo pipefail

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

require_uint() {
  local name="$1"
  local val="$2"
  if [[ "$val" == *$'\n'* ]] || [[ ! "$val" =~ ^[0-9]+$ ]]; then
    die "invalid non-negative integer for ${name}: '${val}'"
  fi
}

is_valid_semver() {
  local ver="$1"
  local re='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'
  [[ "$ver" != *$'\n'* ]] && [[ "$ver" =~ $re ]]
}

extract_workspace_version() {
  local manifest="$1"
  [ -f "$manifest" ] || die "missing manifest: ${manifest}"
  local ver
  ver=$(awk -F'"' '
    /^\[workspace\.package\][[:space:]]*$/ { in_wp=1; next }
    /^\[/ { in_wp=0 }
    in_wp && /^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }
  ' "$manifest")
  if ! is_valid_semver "$ver"; then
    die "invalid semver '${ver}' in ${manifest}"
  fi
  printf '%s\n' "$ver"
}

check_version_parity() {
  local root_ver="$1"
  local upstream_pin_ver="$2"
  if [ "$root_ver" != "$upstream_pin_ver" ]; then
    die "facade upstream pin mismatch: root=${root_ver} != facade_upstream=${upstream_pin_ver}"
  fi
}

extract_facade_upstream_version() {
  local manifest="$1"
  [ -f "$manifest" ] || die "missing manifest: ${manifest}"
  local ver
  ver=$(awk '
    /^\[dependencies\][[:space:]]*$/ { in_dep=1; next }
    /^\[/ { in_dep=0 }
    in_dep && /^upstream[[:space:]]*=/ {
      if (match($0, /version[[:space:]]*=[[:space:]]*"[^"]*"/)) {
        s = substr($0, RSTART, RLENGTH)
        sub(/^version[[:space:]]*=[[:space:]]*"/, "", s)
        sub(/"$/, "", s)
        print s
        exit
      }
    }
  ' "$manifest")
  if ! is_valid_semver "$ver"; then
    die "invalid facade upstream semver '${ver}' in ${manifest}"
  fi
  printf '%s\n' "$ver"
}

parse_crates_checked() {
  local text="$1"
  local val
  val=$(printf '%s\n' "$text" | sed -n 's/.*crates=\([0-9][0-9]*\).*/\1/p' | tail -n 1)
  printf '%s\n' "${val:-0}"
}

check_no_dev_cargo_config() {
  local repo_dir="$1"
  local cfg
  for cfg in \
    "${repo_dir}/.cargo/config.toml" \
    "${repo_dir}/.cargo/config" \
    "${repo_dir}/crates/facades/.cargo/config.toml" \
    "${repo_dir}/crates/facades/.cargo/config"; do
    if [ -f "$cfg" ]; then
      die "dev cargo config found at ${cfg}; release trees must not carry local [patch.crates-io]"
    fi
  done
}

check_crate_count_non_vacuous() {
  local count="$1"
  local min_crates="$2"
  require_uint "count" "$count"
  require_uint "min_crates" "$min_crates"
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
  local tmp_base="${TMPDIR:-/tmp}"
  mkdir -p "$tmp_base"
  local tmp_dir
  tmp_dir=$(mktemp -d "${tmp_base}/release-check-selftest.XXXXXX")
  trap 'safe_cleanup_dir "${tmp_dir:-}"' EXIT

  local rc=0
  # 1. Invalid, leading-zero, and multiline semver must fail
  printf '[workspace.package]\nversion = "not-a-version"\n' > "$tmp_dir/bad.toml"
  rc=0
  (extract_workspace_version "$tmp_dir/bad.toml") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: invalid semver accepted'

  rc=0
  (is_valid_semver '01.2.3') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: leading-zero semver accepted'

  rc=0
  (is_valid_semver $'0.83.3\nbad') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: multiline semver accepted'

  # 2. Valid semver must pass and ignore [package] version before [workspace.package]
  printf '[package]\nversion = "9.9.9"\n[workspace.package]\nversion = "0.83.3"\n' > "$tmp_dir/good.toml"
  local got
  got=$(extract_workspace_version "$tmp_dir/good.toml")
  [[ "$got" == '0.83.3' ]] || die "self-test failed: expected 0.83.3, got ${got}"

  # 3. extract_facade_upstream_version scoped to [dependencies] + parity check
  printf '[package]\nupstream = { version = "9.9.9" }\n[dev-dependencies]\nupstream = { version = "8.8.8" }\n[dependencies]\nupstream = { package = "aprender-contracts", version = "0.83.3" }\n' > "$tmp_dir/facade.toml"
  local facade_got
  facade_got=$(extract_facade_upstream_version "$tmp_dir/facade.toml")
  [[ "$facade_got" == '0.83.3' ]] || die "self-test failed: expected facade upstream 0.83.3, got ${facade_got}"

  printf '[dev-dependencies]\nupstream = { version = "0.83.3" }\n' > "$tmp_dir/facade-nodep.toml"
  rc=0
  (extract_facade_upstream_version "$tmp_dir/facade-nodep.toml") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: upstream outside [dependencies] was accepted'

  rc=0
  (check_version_parity '0.83.3' '0.83.2') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: root/facade version mismatch was accepted'
  check_version_parity '0.83.3' '0.83.3'

  # 4. Dev .cargo/config.toml, legacy .cargo/config, and facades/.cargo/config must be refused
  mkdir -p "$tmp_dir/.cargo" "$tmp_dir/crates/facades/.cargo"
  printf '[patch.crates-io]\n' > "$tmp_dir/.cargo/config.toml"
  rc=0
  (check_no_dev_cargo_config "$tmp_dir") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: dev .cargo/config.toml was accepted'
  rm -f "$tmp_dir/.cargo/config.toml"

  printf '[patch.crates-io]\n' > "$tmp_dir/.cargo/config"
  rc=0
  (check_no_dev_cargo_config "$tmp_dir") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: legacy .cargo/config was accepted'
  rm -f "$tmp_dir/.cargo/config"

  printf '[patch.crates-io]\n' > "$tmp_dir/crates/facades/.cargo/config"
  rc=0
  (check_no_dev_cargo_config "$tmp_dir") >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: crates/facades/.cargo/config was accepted'
  rm -f "$tmp_dir/crates/facades/.cargo/config"
  check_no_dev_cargo_config "$tmp_dir"

  # 5. POSIX crates=N parser + anti-vacuity + fail-closed non-numeric thresholds
  local parsed_ok parsed_missing
  parsed_ok=$(parse_crates_checked 'PASS: check_crate_contents crates=82')
  [[ "$parsed_ok" == '82' ]] || die "self-test failed: expected parsed crates=82, got ${parsed_ok}"
  parsed_missing=$(parse_crates_checked 'PASS: no count here')
  [[ "$parsed_missing" == '0' ]] || die "self-test failed: expected parsed crates=0, got ${parsed_missing}"
  rc=0
  (check_crate_count_non_vacuous "$parsed_missing" 70) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: 0-crate vacuous check accepted'
  rc=0
  (check_crate_count_non_vacuous '' 70) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: empty crate count accepted'
  rc=0
  (check_crate_count_non_vacuous 82 'abc') >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: non-numeric min_crates accepted'
  check_crate_count_non_vacuous "$parsed_ok" 70

  # 6. Missing flag argument must fail cleanly with ERROR
  rc=0
  (main --repo) >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 ]] || die 'self-test failed: trailing --repo without value accepted'

  safe_cleanup_dir "$tmp_dir"
  trap - EXIT
  printf 'PASS: release-check.sh --self-test\n'
}

run_release_check() {
  local repo_dir="$1"
  [ -n "$repo_dir" ] || die "repo directory must be non-empty"
  local root_ver facade_ver
  root_ver=$(extract_workspace_version "${repo_dir}/Cargo.toml")
  # Facade workspace version (e.g. 0.4.0) is intentionally independent of aprender's
  # semver line (#2546), while every facade upstream dependency pin MUST match root_ver.
  facade_ver=$(extract_workspace_version "${repo_dir}/crates/facades/Cargo.toml")

  local facade_checked=0
  local facade_manifest facade_upstream_ver
  for facade_manifest in "${repo_dir}"/crates/facades/*/Cargo.toml; do
    [ -f "$facade_manifest" ] || continue
    if grep -Eq '^upstream[[:space:]]*=' "$facade_manifest"; then
      facade_upstream_ver=$(extract_facade_upstream_version "$facade_manifest")
      check_version_parity "$root_ver" "$facade_upstream_ver"
      facade_checked=$((facade_checked + 1))
    fi
  done
  if [ "$facade_checked" -eq 0 ]; then
    die "vacuous facade check: no upstream dependency pin found under ${repo_dir}/crates/facades/*/Cargo.toml"
  fi

  check_no_dev_cargo_config "$repo_dir"

  printf 'release-check: root=%s facade=%s facade_upstream_pins=%s\n' "$root_ver" "$facade_ver" "$facade_checked"

  (cd -- "$repo_dir" && bash scripts/bump-version.sh --check)

  local contents_out crates_checked
  contents_out=$(cd -- "$repo_dir" && bash scripts/release/check_crate_contents.sh)
  printf '%s\n' "$contents_out"
  crates_checked=$(parse_crates_checked "$contents_out")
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
        [ "$#" -ge 2 ] || die "missing value for $1"
        repo_dir="$2"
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
