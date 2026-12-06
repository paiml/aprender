#!/usr/bin/env bash
# lint-dp1-dp5-release.sh -- Enforce DP-1 (no tag-time test ceremony, R283/R311a)
# and DP-5 (stable vX.Y.Z tags reject nightly*/build-*, verify crates.io parity,
# and publish full non-draft --latest GitHub Releases) in paiml/aprender.
#
# Usage:
#   bash scripts/lint-dp1-dp5-release.sh [--root DIR]
#   bash scripts/lint-dp1-dp5-release.sh --self-test
#   bash scripts/lint-dp1-dp5-release.sh --falsify-revert [--root DIR]
#
# Exit codes:
#   0  all DP-1/DP-5 invariants hold (or self-test / falsifier passed)
#   1  one or more invariants failed (or vacuous scan)
#   2  usage or environment error
set -uo pipefail

SELF_PATH=$(readlink -f -- "${BASH_SOURCE[0]}") || exit 2
SCRIPT_DIR=${SELF_PATH%/*}
DEFAULT_ROOT=${SCRIPT_DIR%/scripts}

_LINT_TMPDIRS=""
cleanup_tmpdirs() {
  local d
  for d in ${_LINT_TMPDIRS}; do
    if [ -n "${d}" ] && [ -d "${d}" ]; then
      rm -rf -- "${d}"
    fi
  done
}
trap cleanup_tmpdirs EXIT

mk_tmpdir() {
  local d
  d=$(mktemp -d) || return 2
  case "${d}" in
    /tmp/*|/var/folders/*|"${TMPDIR:-/tmp}"/*) ;;
    *) printf 'lint-dp1-dp5-release: refused tmpdir outside temp root: %s\n' "${d}" >&2; return 2 ;;
  esac
  case "${d}" in
    *..*) printf 'lint-dp1-dp5-release: refused tmpdir with ..: %s\n' "${d}" >&2; return 2 ;;
  esac
  _LINT_TMPDIRS="${_LINT_TMPDIRS} ${d}"
  printf '%s\n' "${d}"
}

usage() {
  cat >&2 <<'EOF'
usage: lint-dp1-dp5-release.sh [--root DIR]
       lint-dp1-dp5-release.sh --self-test
       lint-dp1-dp5-release.sh --falsify-revert [--root DIR]
EOF
  exit 2
}

# Strip YAML/shell full-line comments and trailing whitespace+# comments outside quotes.
strip_comments() {
  local file="$1"
  awk '
    /^[[:space:]]*#/ { print ""; next }
    {
      s = $0
      in_sq = 0
      in_dq = 0
      out = ""
      n = length(s)
      for (i = 1; i <= n; i++) {
        c = substr(s, i, 1)
        prev = (i > 1) ? substr(s, i - 1, 1) : ""
        if (c == "\047" && !in_dq) {
          in_sq = !in_sq
        } else if (c == "\"" && !in_sq && prev != "\\") {
          in_dq = !in_dq
        } else if (c == "#" && !in_sq && !in_dq && (i == 1 || prev == " " || prev == "\t")) {
          break
        }
        out = out c
      }
      print out
    }
  ' "${file}"
}

# Extract executable run: lines (with job name prefix) from a comment-stripped workflow.
extract_run_lines() {
  local file="$1"
  strip_comments "${file}" | awk '
    function ind(s) { match(s, /^ */); return RLENGTH }
    {
      line = $0
      if (line ~ /^[[:space:]]*$/) {
        if (in_block && buf != "") {
          printf "%s\t%s\n", job, buf
          buf = ""
        }
        next
      }
      ci = ind(line)
      if (in_block) {
        if (ci >= block_min_ind) {
          t = line
          sub(/^[[:space:]]+/, "", t)
          if (t ~ /\\$/) {
            sub(/\\$/, "", t)
            buf = (buf == "" ? t : buf " " t)
          } else {
            buf = (buf == "" ? t : buf " " t)
            printf "%s\t%s\n", job, buf
            buf = ""
          }
          next
        } else {
          if (buf != "") {
            printf "%s\t%s\n", job, buf
            buf = ""
          }
          in_block = 0
        }
      }
      if (ci == 0) {
        in_jobs = (line ~ /^jobs:[[:space:]]*$/)
        job = ""
        next
      }
      if (!in_jobs) next
      if (ci == 2 && line ~ /^  [A-Za-z0-9_-]+:[[:space:]]*$/) {
        job = line
        sub(/^  /, "", job)
        sub(/:.*/, "", job)
        next
      }
      if (job == "") next
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?run:[[:space:]]*[|>][-+]?[[:space:]]*$/) {
        in_block = 1
        block_min_ind = ci + 1
        buf = ""
        next
      }
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?run:[[:space:]]*[^|>[:space:]]/) {
        t = line
        sub(/^[[:space:]]*(-[[:space:]]+)?run:[[:space:]]*/, "", t)
        gsub(/^["\047]|["\047]$/, "", t)
        printf "%s\t%s\n", job, t
      }
    }
    END {
      if (buf != "") printf "%s\t%s\n", job, buf
    }
  '
}

_CHECK_FAILS=0
fail_msg() {
  printf 'FAIL  %s\n' "$1" >&2
  _CHECK_FAILS=$((_CHECK_FAILS + 1))
}

check_repo() {
  local root="$1"
  local wf_dir="${root}/.github/workflows"
  local rel_wf="${wf_dir}/release.yml"
  local forjar_cfg="${root}/deploy/forjar/dp1-dp5-release.yaml"
  local wf_count=0
  local rel_lines=0
  local wf stripped run_lines cfg_stripped
  _CHECK_FAILS=0

  # 1. Anti-vacuity: workflow dir and release.yml must exist and be non-empty.
  if [ ! -d "${wf_dir}" ]; then
    fail_msg "anti-vacuity: missing ${wf_dir}"
    return 1
  fi
  for wf in "${wf_dir}"/*.yml "${wf_dir}"/*.yaml; do
    if [ -f "${wf}" ]; then
      wf_count=$((wf_count + 1))
    fi
  done
  if [ "${wf_count}" -lt 1 ]; then
    fail_msg "anti-vacuity: 0 workflow files found under ${wf_dir}"
    return 1
  fi
  if [ ! -s "${rel_wf}" ]; then
    fail_msg "anti-vacuity: missing or empty ${rel_wf}"
    return 1
  fi
  rel_lines=$(wc -l < "${rel_wf}")

  stripped=$(strip_comments "${rel_wf}")
  run_lines=$(extract_run_lines "${rel_wf}")

  # 2. Fail-closed: no continue-on-error: true in release.yml.
  if awk '/^[[:space:]]*continue-on-error:[[:space:]]*true([[:space:]]|$)/ { hit = 1 } END { exit(hit ? 0 : 1) }' <<< "${stripped}"; then
    fail_msg "R283: release.yml carries continue-on-error: true"
  fi

  # 3. Permissions: release.yml must carry contents: write and actions: read|write.
  if ! awk '
    /^permissions:[[:space:]]*$/ { in_p = 1; next }
    /^[^[:space:]]/ { in_p = 0 }
    in_p && /^[[:space:]]+actions:[[:space:]]*(read|write)([[:space:]]|$)/ { ok_a = 1 }
    in_p && /^[[:space:]]+contents:[[:space:]]*write([[:space:]]|$)/ { ok_c = 1 }
    END { exit((ok_a && ok_c) ? 0 : 1) }
  ' <<< "${stripped}"; then
    fail_msg "R283: release.yml permissions must include contents: write and actions: read|write"
  fi

  # 4. DP-5a: release.yml must reject nightly* and build-* versions/tags and require strict X.Y.Z semver.
  if ! awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /nightly\*/ && line ~ /build-\*/) hit_rej = 1
      if (line ~ /\^\[0-9\]\+\\\.\[0-9\]\+\\\.\[0-9\]\+\$/) hit_sem = 1
    }
    END { exit((hit_rej && hit_sem) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "DP-5a: release.yml must reject nightly* and build-* inputs and require strict X.Y.Z semver"
  fi

  # 5. R283: release.yml must verify origin/main ancestry AND green clean-room CI provenance on branch=main.
  if ! awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /git[[:space:]]+merge-base[[:space:]]+--is-ancestor/ && line ~ /origin\/main/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit = 1
      }
    }
    END { exit((hit && !masked) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "R283: release.yml must verify unmasked git merge-base --is-ancestor against origin/main"
  fi

  if ! awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /actions\/workflows\/ci\.yml\/runs/ && line ~ /branch=main/ && line ~ /head_sha=/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit_api = 1
      }
      if (line ~ /conclusion[[:space:]]*==[[:space:]]*"success"/) hit_ok = 1
    }
    END { exit((hit_api && hit_ok && !masked) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "R283: release.yml must verify a completed green ci.yml run on branch=main for head_sha"
  fi

  # 6. DP-1 / R311a: ZERO tag-time test/nextest/clippy/fmt/coverage/audit ceremony in release.yml.
  if awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /(^|[[:space:];&|(])cargo([[:space:]]+\+[^[:space:]]+)?[[:space:]]+(test|nextest|clippy|fmt|llvm-cov|tarpaulin|audit)([[:space:];&|)]|$)/) {
        printf "CEREMONY %s: %s\n", $1, line > "/dev/stderr"
        hit = 1
      }
    }
    END { exit(hit ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "DP-1/R311a: release.yml runs tag-time test/nextest/clippy/fmt/coverage ceremony"
  fi

  # 7. DP-5b: release.yml must NEVER create draft or prerelease GitHub releases.
  if awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /--draft([^=]|=true|$)/) hit = 1
      if (line ~ /--prerelease([^=]|=true|$)/) hit = 1
    }
    END { exit(hit ? 0 : 1) }
  ' <<< "${run_lines}" || awk '/^[[:space:]]*(draft|prerelease):[[:space:]]*true([[:space:]]|$)/ { hit = 1 } END { exit(hit ? 0 : 1) }' <<< "${stripped}"; then
    fail_msg "DP-5b: release.yml must never set draft: true, --draft, or --prerelease"
  fi

  # 8. DP-5b: release.yml must publish full non-draft --latest GitHub Release and assert draft=false prerelease=false + releases/latest.
  if ! awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /gh[[:space:]]+release[[:space:]]+create/ && line ~ /--latest([[:space:]]|$)/ && line ~ /--verify-tag/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit_create = 1
      }
      if (line ~ /gh[[:space:]]+release[[:space:]]+edit/ && line ~ /--draft=false/ && line ~ /--prerelease=false/ && line ~ /--latest([[:space:]]|$)/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit_edit = 1
      }
      if (line ~ /draft=false prerelease=false/) hit_state = 1
      if (line ~ /releases\/latest/) hit_latest = 1
    }
    END { exit((hit_create && hit_edit && hit_state && hit_latest && !masked) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "DP-5b: release.yml must create/promote full --latest GitHub Release and verify draft=false prerelease=false + releases/latest"
  fi

  # 9. DP-5c: release.yml must enforce crates.io parity check for aprender before/at GitHub Release publication.
  if ! awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /crates\.io\/api\/v1\/crates\/aprender\//) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit_url = 1
      }
      if (line ~ /\.version\.yanked[[:space:]]*==[[:space:]]*false/) hit_yanked = 1
    }
    END { exit((hit_url && hit_yanked && !masked) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "DP-5c: release.yml must enforce crates.io parity check (exact version, yanked == false)"
  fi

  # 10. Forjar declarative guard manifest must exist and wire this lint script.
  if [ ! -s "${forjar_cfg}" ]; then
    fail_msg "forjar-guard: missing or empty ${forjar_cfg}"
  else
    cfg_stripped=$(strip_comments "${forjar_cfg}")
    if ! awk '
      /aprender-dp1-dp5-release-guard:/ { ok_name = 1 }
      /completion_check:[[:space:]]*["\047]?bash scripts\/lint-dp1-dp5-release\.sh["\047]?/ { ok_chk = 1 }
      END { exit((ok_name && ok_chk) ? 0 : 1) }
    ' <<< "${cfg_stripped}"; then
      fail_msg "forjar-guard: ${forjar_cfg} must declare aprender-dp1-dp5-release-guard with completion_check: bash scripts/lint-dp1-dp5-release.sh"
    fi
  fi

  if [ "${_CHECK_FAILS}" -gt 0 ]; then
    printf 'DP1-DP5 GUARD FAIL (%s finding(s); scanned %s workflow(s), release.yml %s lines)\n' \
      "${_CHECK_FAILS}" "${wf_count}" "${rel_lines}" >&2
    return 1
  fi
  printf 'DP1-DP5 GUARD PASS (scanned %s workflow(s), release.yml %s lines)\n' \
    "${wf_count}" "${rel_lines}"
  return 0
}

write_good_fixture() {
  local dir="$1"
  mkdir -p "${dir}/.github/workflows" "${dir}/deploy/forjar"
  cat > "${dir}/.github/workflows/release.yml" <<'YAML'
name: Release
on:
  workflow_dispatch:
permissions:
  contents: write
  actions: write
jobs:
  release:
    runs-on: [self-hosted, Linux, X64, clean-room, release]
    steps:
      - uses: actions/checkout@v4
        with:
          ref: main
          fetch-depth: 0
      - name: DP-1/DP-5 provenance gate
        run: |
          case "$VERSION" in
            nightly*|build-*|vnightly*|vbuild-*) echo "::error::forbidden tag"; exit 1 ;;
          esac
          [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
          git merge-base --is-ancestor "$TARGET_SHA" origin/main
          gh api "repos/${{ github.repository }}/actions/workflows/ci.yml/runs?branch=main&head_sha=${TARGET_SHA}&status=completed&per_page=20" \
            --jq '[.workflow_runs[] | select(.conclusion == "success")] | length'
      - name: Publish full non-draft GitHub Release and verify crates.io parity
        run: |
          curl -fsSL -H "User-Agent: aprender-release/1.0" "https://crates.io/api/v1/crates/aprender/${VERSION}" \
            | jq -e --arg v "$VERSION" '.version.num == $v and .version.yanked == false' >/dev/null
          if gh release view "v${VERSION}" --repo "${{ github.repository }}" >/dev/null 2>&1; then
            gh release edit "v${VERSION}" --draft=false --prerelease=false --latest --repo "${{ github.repository }}"
          else
            gh release create "v${VERSION}" --title "v${VERSION}" --generate-notes --verify-tag --latest --repo "${{ github.repository }}"
          fi
          state="$(gh release view "v${VERSION}" --repo "${{ github.repository }}" --json isDraft,isPrerelease --jq '"draft=\(.isDraft) prerelease=\(.isPrerelease)"')"
          [ "$state" = "draft=false prerelease=false" ] || exit 1
          latest="$(gh api "repos/${{ github.repository }}/releases/latest" --jq '.tag_name')"
          [ "$latest" = "v${VERSION}" ] || exit 1
YAML
  cat > "${dir}/deploy/forjar/dp1-dp5-release.yaml" <<'YAML'
version: "1.0"
name: aprender-dp1-dp5-release-guard
machines:
  localhost:
    hostname: localhost
    addr: 127.0.0.1
resources:
  aprender-dp1-dp5-release-guard:
    type: task
    machine: localhost
    command: "bash scripts/lint-dp1-dp5-release.sh --self-test && bash scripts/lint-dp1-dp5-release.sh"
    completion_check: "bash scripts/lint-dp1-dp5-release.sh"
YAML
}

_ST_CASES=0
_ST_FAILS=0
st_expect_rc() {
  local label="$1" want="$2" dir="$3" got=0
  _ST_CASES=$((_ST_CASES + 1))
  check_repo "${dir}" >/dev/null 2>&1 || got=$?
  if [ "${got}" -eq "${want}" ]; then
    printf '  ok   %s (rc=%s)\n' "${label}" "${got}"
  else
    printf '  FAIL %s: expected rc=%s, got rc=%s\n' "${label}" "${want}" "${got}" >&2
    _ST_FAILS=$((_ST_FAILS + 1))
  fi
}

run_self_test() {
  local base d
  _ST_CASES=0
  _ST_FAILS=0
  base=$(mk_tmpdir) || exit 2

  # 1. Good baseline must PASS.
  d="${base}/good"
  write_good_fixture "${d}"
  st_expect_rc "good_baseline" 0 "${d}"

  # 2. Anti-vacuity: empty workflows dir must FAIL.
  d="${base}/vacuous"
  mkdir -p "${d}/.github/workflows"
  st_expect_rc "anti_vacuity_empty_workflows" 1 "${d}"

  # 3. Missing nightly*/build-* reject must FAIL.
  d="${base}/no_reject"
  write_good_fixture "${d}"
  sed -i '/nightly\*|build-\*/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5a_missing_nightly_build_reject" 1 "${d}"

  # 4. Missing origin/main ancestry must FAIL.
  d="${base}/no_ancestry"
  write_good_fixture "${d}"
  sed -i '/merge-base --is-ancestor/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_missing_main_ancestry" 1 "${d}"

  # 5. Masked ancestry (|| true) must FAIL.
  d="${base}/masked_ancestry"
  write_good_fixture "${d}"
  sed -i 's/origin\/main/origin\/main || true/' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_masked_ancestry_or_true" 1 "${d}"

  # 6. Missing ci.yml green provenance must FAIL.
  d="${base}/no_ci_prov"
  write_good_fixture "${d}"
  sed -i '/workflows\/ci\.yml\/runs/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_missing_ci_provenance" 1 "${d}"

  # 7. Tag-time cargo nextest ceremony must FAIL.
  d="${base}/ceremony_nextest"
  write_good_fixture "${d}"
  sed -i '/merge-base --is-ancestor/a\          cargo nextest run --profile ci' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp1_ceremony_cargo_nextest" 1 "${d}"

  # 8. Tag-time cargo test ceremony must FAIL.
  d="${base}/ceremony_test"
  write_good_fixture "${d}"
  sed -i '/merge-base --is-ancestor/a\          cargo test --locked' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp1_ceremony_cargo_test" 1 "${d}"

  # 9. Introducing --draft must FAIL.
  d="${base}/has_draft"
  write_good_fixture "${d}"
  sed -i 's/--verify-tag --latest/--verify-tag --draft --latest/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_forbid_draft_flag" 1 "${d}"

  # 10. Introducing --prerelease must FAIL.
  d="${base}/has_prerelease"
  write_good_fixture "${d}"
  sed -i 's/--verify-tag --latest/--verify-tag --prerelease --latest/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_forbid_prerelease_flag" 1 "${d}"

  # 11. Dropping --latest must FAIL.
  d="${base}/no_latest"
  write_good_fixture "${d}"
  sed -i 's/--latest//g' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_latest" 1 "${d}"

  # 12. Removing crates.io parity check must FAIL.
  d="${base}/no_crates_io"
  write_good_fixture "${d}"
  sed -i '/crates\.io\/api\/v1\/crates\/aprender/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5c_missing_crates_io_parity" 1 "${d}"

  # 13. Comment-only bypass must FAIL.
  d="${base}/comment_bypass"
  write_good_fixture "${d}"
  sed -i 's/git merge-base --is-ancestor/# git merge-base --is-ancestor/' "${d}/.github/workflows/release.yml"
  st_expect_rc "comment_bypass_ancestry" 1 "${d}"

  # 14. continue-on-error: true must FAIL.
  d="${base}/coe"
  write_good_fixture "${d}"
  sed -i '/name: DP-1\/DP-5 provenance gate/a\        continue-on-error: true' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_continue_on_error" 1 "${d}"

  # 15. Missing forjar yaml must FAIL.
  d="${base}/no_forjar"
  write_good_fixture "${d}"
  rm -f "${d}/deploy/forjar/dp1-dp5-release.yaml"
  st_expect_rc "forjar_guard_yaml_missing" 1 "${d}"

  printf 'lint-dp1-dp5-release --self-test: %s case(s), %s failure(s)\n' "${_ST_CASES}" "${_ST_FAILS}"
  [ "${_ST_FAILS}" -eq 0 ]
}

_MUT_CASES=0
_MUT_FAILS=0
run_release_mutant() {
  local base="$1" snap="$2" label="$3" sed_expr="$4"
  local m="${base}/m_${_MUT_CASES}" rc=0
  _MUT_CASES=$((_MUT_CASES + 1))
  cp -a "${snap}" "${m}"
  sed -i -E "${sed_expr}" "${m}/.github/workflows/release.yml"
  check_repo "${m}" >/dev/null 2>&1 || rc=$?
  if [ "${rc}" -ne 0 ]; then
    printf '  ok   1-line revert caught: %s (rc=%s)\n' "${label}" "${rc}"
  else
    printf '  FAIL 1-line revert NOT caught: %s (rc=0)\n' "${label}" >&2
    _MUT_FAILS=$((_MUT_FAILS + 1))
  fi
}

# Explicit 1-line revert falsifier run against an isolated temp copy of the REAL repo.
run_falsify_revert() {
  local root="$1"
  local base snap
  _MUT_CASES=0
  _MUT_FAILS=0
  base=$(mk_tmpdir) || exit 2
  snap="${base}/repo"
  mkdir -p "${snap}/.github/workflows" "${snap}/deploy/forjar"
  cp -a "${root}/.github/workflows/release.yml" "${snap}/.github/workflows/release.yml"
  if [ -f "${root}/deploy/forjar/dp1-dp5-release.yaml" ]; then
    cp -a "${root}/deploy/forjar/dp1-dp5-release.yaml" "${snap}/deploy/forjar/"
  fi

  if ! check_repo "${snap}" >/dev/null 2>&1; then
    printf 'FAIL  falsify-revert: baseline repo copy is not green; fix repo first\n' >&2
    return 1
  fi

  run_release_mutant "${base}" "${snap}" "drop --latest from release.yml" 's/--latest//g'
  run_release_mutant "${base}" "${snap}" "add --draft to gh release create" 's/--verify-tag/--verify-tag --draft/'
  run_release_mutant "${base}" "${snap}" "remove origin/main ancestry check" '/merge-base --is-ancestor/d'
  run_release_mutant "${base}" "${snap}" "remove ci.yml provenance check" '/workflows\/ci\.yml\/runs/d'
  run_release_mutant "${base}" "${snap}" "inject tag-time cargo nextest ceremony" 's/git merge-base --is-ancestor/cargo nextest run; git merge-base --is-ancestor/'
  run_release_mutant "${base}" "${snap}" "remove crates.io parity check" '/crates\.io\/api\/v1\/crates\/aprender/d'
  run_release_mutant "${base}" "${snap}" "remove nightly*/build-* rejection" '/nightly\*\|build-\*/d'

  printf 'lint-dp1-dp5-release --falsify-revert: %s mutant(s), %s escaped\n' "${_MUT_CASES}" "${_MUT_FAILS}"
  [ "${_MUT_FAILS}" -eq 0 ]
}

main() {
  local mode="check"
  local root="${DEFAULT_ROOT}"
  while [ $# -gt 0 ]; do
    case "$1" in
      --self-test|--selftest) mode="self-test"; shift ;;
      --falsify-revert) mode="falsify-revert"; shift ;;
      --root)
        [ $# -ge 2 ] || usage
        root="$2"
        shift 2
        ;;
      -h|--help) usage ;;
      *) usage ;;
    esac
  done
  case "${mode}" in
    self-test) run_self_test ;;
    falsify-revert) run_falsify_revert "${root}" ;;
    check) check_repo "${root}" ;;
  esac
}

main "$@"
