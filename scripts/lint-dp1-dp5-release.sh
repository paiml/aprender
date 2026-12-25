#!/usr/bin/env bash
# lint-dp1-dp5-release.sh -- Enforce DP-1 (no tag-time test ceremony, R283/R311a
# origin/main + green ci.yml + gate provenance) and DP-5 (stable vX.Y.Z tags
# reject nightly*/build-*, draft-until-assets invariant #4690, binary upload
# completion + non-empty asset verification strictly before --draft=false
# --latest promotion, and crates.io parity) in paiml/aprender.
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

# Extract per-job metadata: "<job>\t<needs_csv>\t<if_expr>" from a comment-stripped workflow.
extract_job_meta() {
  local file="$1"
  strip_comments "${file}" | awk '
    function flush_job() {
      if (job != "") {
        printf "%s\t%s\t%s\n", job, needs_csv, job_if
      }
      needs_csv = ""
      job_if = ""
      in_needs_list = 0
    }
    {
      line = $0
      if (line ~ /^[[:space:]]*$/) next
      match(line, /^ */)
      ci = RLENGTH
      if (ci == 0) {
        flush_job()
        in_jobs = (line ~ /^jobs:[[:space:]]*$/)
        job = ""
        next
      }
      if (!in_jobs) next
      if (ci == 2 && line ~ /^  [A-Za-z0-9_-]+:[[:space:]]*$/) {
        flush_job()
        job = line
        sub(/^  /, "", job)
        sub(/:.*/, "", job)
        next
      }
      if (job == "") next
      if (in_needs_list) {
        if (ci > 4 && line ~ /^[[:space:]]*-[[:space:]]+/) {
          n = line
          sub(/^[[:space:]]*-[[:space:]]+/, "", n)
          sub(/[[:space:]]+$/, "", n)
          gsub(/["\047]/, "", n)
          needs_csv = (needs_csv == "" ? n : needs_csv "," n)
          next
        } else {
          in_needs_list = 0
        }
      }
      if (ci == 4 && line ~ /^    needs:[[:space:]]*/) {
        val = line
        sub(/^    needs:[[:space:]]*/, "", val)
        sub(/[[:space:]]+$/, "", val)
        if (val == "") {
          in_needs_list = 1
        } else {
          gsub(/^\[|\][[:space:]]*$/, "", val)
          gsub(/[[:space:]"\047]/, "", val)
          needs_csv = val
        }
        next
      }
      if (ci == 4 && line ~ /^    if:[[:space:]]*/) {
        val = line
        sub(/^    if:[[:space:]]*/, "", val)
        sub(/[[:space:]]+$/, "", val)
        job_if = val
        next
      }
    }
    END { flush_job() }
  '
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
  local wf stripped job_meta run_lines cfg_stripped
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
  job_meta=$(extract_job_meta "${rel_wf}")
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

  # 5. R283: release.yml must verify origin/main ancestry, green clean-room ci.yml run on branch=main,
  # and a successful gate job in that run.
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
      if (line ~ /actions\/runs\/.*\/jobs/ && line ~ /\.name[[:space:]]*==[[:space:]]*"gate"/ && line ~ /\.conclusion[[:space:]]*==[[:space:]]*"success"/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else hit_gate = 1
      }
    }
    END { exit((hit_api && hit_ok && hit_gate && !masked) ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "R283: release.yml must verify a completed green ci.yml run on branch=main and its gate job for head_sha"
  fi

  # 5b. R283: a push run is the quick test tier only, so the commit also needs a green FULL run of ci.yml. The line
  # must be exactly the call: a "|| x", another commit or an echo of it asks nothing that can stop the release.
  if ! awk -F '\t' '
    $2 ~ /^[[:space:]]*bash[[:space:]]+scripts\/release\/sha_checks\.sh[[:space:]]+--full[[:space:]]+"\$TARGET_SHA"[[:space:]]*(#.*)?$/ { hit = 1 }
    END { exit(hit ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "R283: release.yml must run, unmasked, bash scripts/release/sha_checks.sh --full \"\$TARGET_SHA\""
  fi

  # 5c. #7073: on the bump path the commit released is the version bump made later, which can have no full run, so
  # release.yml must stop a real run of that path.
  if ! awk -F '\t' '
    $2 ~ /^[[:space:]]*\[ "\$[{][{] inputs\.dry_run [}][}]" = true \] \|\| [{] echo "::error::This way cannot release: [^"]*"; exit 1; [}][[:space:]]*$/ { hit = 1 }
    END { exit(hit ? 0 : 1) }
  ' <<< "${run_lines}"; then
    fail_msg "R283: release.yml must stop a real run of its bump path: the version commit it makes has no full run"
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

  # 7. DP-5b (#4690): release.yml must NEVER set --prerelease or create a public/--latest release.
  # Every gh release create MUST be a --draft (never public, never --draft=false, never --latest).
  if awk -F '\t' '
    {
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next
      if (line ~ /--prerelease([^=]|=true|$)/) hit = 1
      if (line ~ /gh[[:space:]]+release[[:space:]]+create/) {
        if (line !~ /--draft([[:space:]]|=true|$)/) hit = 1
        if (line ~ /--draft=false/) hit = 1
        if (line ~ /--latest([[:space:]]|$)/) hit = 1
      }
    }
    END { exit(hit ? 0 : 1) }
  ' <<< "${run_lines}" || awk '/^[[:space:]]*prerelease:[[:space:]]*true([[:space:]]|$)/ { hit = 1 } END { exit(hit ? 0 : 1) }' <<< "${stripped}"; then
    fail_msg "DP-5b: release.yml must never set --prerelease or create a non-draft/--latest GitHub release (#4690)"
  fi

  # 8. DP-5b (#4690): Strict after-binaries-and-assets-verified ordering invariant.
  #   - Binary upload job dispatches binary-release.yml AND waits for conclusion == "success".
  #   - Non-draft --latest promotion (`gh release edit --draft=false --prerelease=false --latest`)
  #     runs STRICTLY AFTER binary upload (via job `needs:` + result gating, or later in same job).
  #   - Strictly BEFORE `gh release edit --draft=false --latest`, the promotion job verifies:
  #       (a) crates.io parity (`crates.io/api/v1/crates/aprender/`, `.version.yanked == false`),
  #       (b) non-empty release assets (`.assets | length` with `< 1` / `-lt 1` guard),
  #       (c) unmasked `scripts/check_release_assets.sh` pass.
  #   - Strictly AFTER promotion, verifies `draft=false prerelease=false` and `releases/latest`.
  if ! { printf '%s\n__RUN_LINES__\n%s\n' "${job_meta}" "${run_lines}"; } | awk -F '\t' '
    $0 == "__RUN_LINES__" { in_runs = 1; next }
    !in_runs {
      if ($1 != "") {
        has_job[$1] = 1
        job_needs[$1] = "," $2 ","
        job_if[$1] = $3
      }
      next
    }
    {
      idx++
      j = $1
      line = $2
      if (line ~ /^[[:space:]]*(echo|printf)[[:space:]]/) next

      if (line ~ /gh[[:space:]]+workflow[[:space:]]+run[[:space:]]+binary-release\.yml/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else if (!bin_dispatch_idx) {
          bin_job = j
          bin_dispatch_idx = idx
        }
      }
      if (line ~ /gh[[:space:]]+run[[:space:]]+view/ && line ~ /conclusion/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else bin_wait_idx[j] = idx
      }
      if (line ~ /conclusion/ && line ~ /"success"/) {
        bin_ok_idx[j] = idx
      }
      if (line ~ /gh[[:space:]]+release[[:space:]]+edit/ && (line ~ /--draft=false/ || line ~ /--latest([[:space:]]|$)/)) {
        any_pub_job[j] = 1
        if (line ~ /--draft=false/ && line ~ /--prerelease=false/ && line ~ /--latest([[:space:]]|$)/) {
          if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
          else {
            pub_job = j
            pub_idx = idx
            pub_count++
          }
        } else {
          bad_edit = 1
        }
      }
      if (line ~ /gh[[:space:]]+release[[:space:]]+view/ && line ~ /--json[[:space:]]+assets/ && line ~ /\.assets[[:space:]]*\|[[:space:]]*length/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else if (!asset_len_first[j]) asset_len_first[j] = idx
      }
      if (asset_len_first[j] && !asset_guard_first[j] && idx > asset_len_first[j] && line ~ /(-lt[[:space:]]+1|<[[:space:]]*1|-ge[[:space:]]+1|>=[[:space:]]*1|-eq[[:space:]]+0)/) {
        asset_guard_first[j] = idx
      }
      if (line ~ /scripts\/check_release_assets\.sh/) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else if (!asset_chk_first[j]) asset_chk_first[j] = idx
      }
      if (line ~ /crates\.io\/api\/v1\/crates\/aprender\//) {
        if (line ~ /\|\|[[:space:]]*(true|:)([[:space:];]|$)/) masked = 1
        else if (!crates_url_first[j]) crates_url_first[j] = idx
      }
      if (line ~ /\.version\.yanked[[:space:]]*==[[:space:]]*false/) {
        if (!crates_yank_first[j]) crates_yank_first[j] = idx
      }
      if (line ~ /draft=false prerelease=false/) {
        post_state_last[j] = idx
      }
      if (line ~ /releases\/latest/) {
        post_latest_last[j] = idx
      }
    }
    END {
      if (masked || bad_edit) exit 1
      if (bin_job == "" || !bin_dispatch_idx) exit 1
      if (!(bin_wait_idx[bin_job] > bin_dispatch_idx && bin_ok_idx[bin_job] > bin_dispatch_idx)) exit 1
      if (pub_job == "" || !pub_idx || pub_count != 1) exit 1
      for (k in any_pub_job) {
        if (k != pub_job) exit 1
      }
      if (pub_job == bin_job) {
        if (!(pub_idx > bin_dispatch_idx && pub_idx > bin_wait_idx[bin_job] && pub_idx > bin_ok_idx[bin_job])) exit 1
      } else {
        if (index(job_needs[pub_job], "," bin_job ",") == 0) exit 1
        if (job_if[pub_job] ~ /^[[:space:]]*(\$\{\{[[:space:]]*)?always\(\)([[:space:]]*\}\})?[[:space:]]*$/) exit 1
        if (job_if[pub_job] !~ ("needs\\." bin_job "\\.result[[:space:]]*==[[:space:]]*\047success\047")) exit 1
        if (has_job["release"] && bin_job != "release") {
          if (index(job_needs[pub_job], ",release,") == 0) exit 1
          if (job_if[pub_job] !~ /needs\.release\.result[[:space:]]*==[[:space:]]*\047success\047/) exit 1
        }
      }
      if (!(asset_len_first[pub_job] > 0 && asset_len_first[pub_job] < pub_idx)) exit 1
      if (!(asset_guard_first[pub_job] > asset_len_first[pub_job] && asset_guard_first[pub_job] < pub_idx)) exit 1
      if (!(asset_chk_first[pub_job] > 0 && asset_chk_first[pub_job] < pub_idx)) exit 1
      if (!(crates_url_first[pub_job] > 0 && crates_url_first[pub_job] < pub_idx)) exit 1
      if (!(crates_yank_first[pub_job] > 0 && crates_yank_first[pub_job] < pub_idx)) exit 1
      if (!(post_state_last[pub_job] > pub_idx && post_latest_last[pub_job] > pub_idx)) exit 1
      exit 0
    }
  '; then
    fail_msg "DP-5b/#4690: --draft=false --latest promotion must run strictly after binary-release.yml completion, crates.io parity, non-empty asset count, and scripts/check_release_assets.sh, then verify draft=false prerelease=false + releases/latest"
  fi

  # 9. Forjar declarative guard manifest must exist and wire this lint script.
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
          [ "${{ inputs.dry_run }}" = true ] || { echo "::error::This way cannot release: fixture"; exit 1; }
          GREEN_RUN_ID=$(gh api "repos/${{ github.repository }}/actions/workflows/ci.yml/runs?branch=main&head_sha=${TARGET_SHA}&status=completed&per_page=20" \
            --jq '[.workflow_runs[] | select(.conclusion == "success")] | .[0].id // empty')
          GATE_OK=$(gh api "repos/${{ github.repository }}/actions/runs/${GREEN_RUN_ID}/jobs?per_page=100" \
            --jq '[.jobs[] | select(.name == "gate" and .conclusion == "success")] | length')
          [ -n "$GATE_OK" ] && [ "$GATE_OK" -ge 1 ] || exit 1
          bash scripts/release/sha_checks.sh --full "$TARGET_SHA"
  release-binaries:
    needs: [release]
    if: ${{ !inputs.dry_run && !inputs.publish_only }}
    runs-on: [self-hosted, Linux, X64, clean-room, release]
    steps:
      - name: Draft release and wait for binary-release.yml
        run: |
          gh release create "v${VERSION}" --draft --title "v${VERSION}" --generate-notes --verify-tag --repo "${{ github.repository }}"
          gh workflow run binary-release.yml --repo "${{ github.repository }}" --ref "v${VERSION}" -f tag="v${VERSION}"
          view="$(gh run view "$run_id" --repo "${{ github.repository }}" --json status,conclusion --jq '"\(.status) \(.conclusion // "")"')"
          [ "$conclusion" = "success" ] || exit 1
  publish-release:
    needs: [release, release-binaries]
    if: ${{ !cancelled() && !inputs.dry_run && needs.release.result == 'success' && (needs.release-binaries.result == 'success' || (inputs.publish_only && needs.release-binaries.result == 'skipped')) }}
    runs-on: [self-hosted, Linux, X64, clean-room, release]
    steps:
      - uses: actions/checkout@v4
        with:
          ref: main
      - name: Verify crates.io parity and binary assets, then promote non-draft --latest GitHub Release
        run: |
          curl -fsSL -H "User-Agent: aprender-release/1.0" "https://crates.io/api/v1/crates/aprender/${VERSION}" \
            | jq -e --arg v "$VERSION" '.version.num == $v and .version.yanked == false' >/dev/null
          asset_count="$(gh release view "v${VERSION}" --repo "${{ github.repository }}" --json assets --jq '.assets | length')"
          [ -n "$asset_count" ] && [ "$asset_count" -ge 1 ] || exit 1
          setsid --wait bash scripts/check_release_assets.sh "v${VERSION}"
          gh release edit "v${VERSION}" --draft=false --prerelease=false --latest --repo "${{ github.repository }}"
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

  # 7. Missing gate job provenance check must FAIL.
  d="${base}/no_gate_prov"
  write_good_fixture "${d}"
  sed -i '/\.name == "gate"/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_missing_gate_job_check" 1 "${d}"

  # 8. Tag-time cargo nextest ceremony must FAIL.
  d="${base}/ceremony_nextest"
  write_good_fixture "${d}"
  sed -i '/merge-base --is-ancestor/a\          cargo nextest run --profile ci' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp1_ceremony_cargo_nextest" 1 "${d}"

  # 9. Tag-time cargo test ceremony must FAIL.
  d="${base}/ceremony_test"
  write_good_fixture "${d}"
  sed -i '/merge-base --is-ancestor/a\          cargo test --locked' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp1_ceremony_cargo_test" 1 "${d}"

  # 10. Dropping --draft from gh release create (public before binaries) must FAIL.
  d="${base}/public_create"
  write_good_fixture "${d}"
  sed -i 's/ --draft / /' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_forbid_public_release_create" 1 "${d}"

  # 11. Adding --latest to gh release create must FAIL.
  d="${base}/create_latest"
  write_good_fixture "${d}"
  sed -i 's/--verify-tag/--verify-tag --latest/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_forbid_create_with_latest" 1 "${d}"

  # 12. Introducing --prerelease must FAIL.
  d="${base}/has_prerelease"
  write_good_fixture "${d}"
  sed -i 's/--verify-tag/--verify-tag --prerelease/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_forbid_prerelease_flag" 1 "${d}"

  # 13. Dropping --latest from gh release edit must FAIL.
  d="${base}/no_latest"
  write_good_fixture "${d}"
  sed -i 's/--latest//g' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_latest" 1 "${d}"

  # 14. Dropping release-binaries from publish-release needs must FAIL.
  d="${base}/drop_needs_bin"
  write_good_fixture "${d}"
  sed -i 's/needs: \[release, release-binaries\]/needs: [release]/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_promote_before_binaries_drop_needs" 1 "${d}"

  # 14b. Weakening publish-release if: to allow failed release-binaries must FAIL.
  d="${base}/weaken_needs_bin_if"
  write_good_fixture "${d}"
  sed -i "s/needs\.release-binaries\.result == 'success'/needs.release-binaries.result != 'cancelled'/" "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_weaken_release_binaries_result_gate" 1 "${d}"

  # 15. Placing gh release edit --draft=false --latest inside release job BEFORE binaries must FAIL.
  d="${base}/promote_in_release"
  write_good_fixture "${d}"
  sed -i '/GATE_OK/a\          gh release edit "v${VERSION}" --draft=false --prerelease=false --latest' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_promote_before_binaries_in_release_job" 1 "${d}"

  # 16. Dropping binary-release.yml completion wait must FAIL.
  d="${base}/drop_bin_wait"
  write_good_fixture "${d}"
  sed -i '/gh run view/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_binary_wait" 1 "${d}"

  # 17. Dropping release asset count check (.assets | length) must FAIL.
  d="${base}/drop_asset_len"
  write_good_fixture "${d}"
  sed -i '/\.assets | length/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_asset_count_check" 1 "${d}"

  # 18. Dropping release asset count guard (-ge 1 / -lt 1) must FAIL.
  d="${base}/drop_asset_guard"
  write_good_fixture "${d}"
  sed -i '/asset_count.*-ge 1/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_asset_count_guard" 1 "${d}"

  # 19. Dropping scripts/check_release_assets.sh must FAIL.
  d="${base}/drop_check_assets"
  write_good_fixture "${d}"
  sed -i '/check_release_assets\.sh/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_drop_check_release_assets" 1 "${d}"

  # 20. Masking scripts/check_release_assets.sh with || true must FAIL.
  d="${base}/mask_check_assets"
  write_good_fixture "${d}"
  sed -i 's/check_release_assets\.sh "v\${VERSION}"/check_release_assets.sh "v${VERSION}" || true/' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_mask_check_release_assets" 1 "${d}"

  # 21. Moving asset verification AFTER gh release edit --draft=false --latest must FAIL.
  d="${base}/assets_after_promote"
  write_good_fixture "${d}"
  sed -i '/check_release_assets\.sh/d; /gh release edit/a\          setsid --wait bash scripts/check_release_assets.sh "v${VERSION}"' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5b_asset_check_after_promote" 1 "${d}"

  # 22. Removing crates.io parity check must FAIL.
  d="${base}/no_crates_io"
  write_good_fixture "${d}"
  sed -i '/crates\.io\/api\/v1\/crates\/aprender/d' "${d}/.github/workflows/release.yml"
  st_expect_rc "dp5c_missing_crates_io_parity" 1 "${d}"

  # 23. Comment-only bypass must FAIL.
  d="${base}/comment_bypass"
  write_good_fixture "${d}"
  sed -i 's/git merge-base --is-ancestor/# git merge-base --is-ancestor/' "${d}/.github/workflows/release.yml"
  st_expect_rc "comment_bypass_ancestry" 1 "${d}"

  # 24. continue-on-error: true must FAIL.
  d="${base}/coe"
  write_good_fixture "${d}"
  sed -i '/name: DP-1\/DP-5 provenance gate/a\        continue-on-error: true' "${d}/.github/workflows/release.yml"
  st_expect_rc "r283_continue_on_error" 1 "${d}"

  # 25. Missing forjar yaml must FAIL.
  d="${base}/no_forjar"
  write_good_fixture "${d}"
  rm -f "${d}/deploy/forjar/dp1-dp5-release.yaml"
  st_expect_rc "forjar_guard_yaml_missing" 1 "${d}"

  # 26-29. R283, the full run: missing, masked, asked about another commit, or only echoed must FAIL.
  local label expr
  while IFS='^' read -r label expr; do
    d="${base}/${label}"
    write_good_fixture "${d}"
    sed -i "${expr}" "${d}/.github/workflows/release.yml"
    st_expect_rc "${label}" 1 "${d}"
  done <<'ROWS'
r283_missing_full_run^/sha_checks\.sh --full/d
r283_masked_full_run^s/--full "\$TARGET_SHA"/--full "$TARGET_SHA" || true/
r283_full_run_of_another_commit^s/--full "\$TARGET_SHA"/--full "$SHA"/
r283_full_run_only_echoed^s/bash scripts\/release\/sha_checks\.sh --full/echo bash scripts\/release\/sha_checks.sh --full/
r283_bump_path_goes_on^/This way cannot release/d
r283_bump_path_stop_turned_round^s/inputs\.dry_run }}" = true/inputs.dry_run }}" = false/
ROWS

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
  if cmp -s "${snap}/.github/workflows/release.yml" "${m}/.github/workflows/release.yml"; then
    printf '  FAIL 1-line revert mutant was a no-op: %s\n' "${label}" >&2
    _MUT_FAILS=$((_MUT_FAILS + 1))
    return 0
  fi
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
  run_release_mutant "${base}" "${snap}" "drop --draft from gh release create (public before binaries)" '/^[[:space:]]*--draft[[:space:]]*\\$/d'
  run_release_mutant "${base}" "${snap}" "add --latest to gh release create" 's/--verify-tag/--verify-tag --latest/'
  run_release_mutant "${base}" "${snap}" "drop release-binaries from publish-release needs" 's/needs: \[release, release-binaries\]/needs: [release]/'
  run_release_mutant "${base}" "${snap}" "weaken release-binaries result gate in publish-release if" "s/needs\.release-binaries\.result == 'success'/needs.release-binaries.result != 'cancelled'/"
  run_release_mutant "${base}" "${snap}" "promote --latest inside release job before binaries" 's/bash scripts\/release\/one_command\.sh "\$VERSION" "\$DRY" "\$SHA"/bash scripts\/release\/one_command.sh "$VERSION" "$DRY" "$SHA"; gh release edit "v$VERSION" --draft=false --prerelease=false --latest/'
  run_release_mutant "${base}" "${snap}" "drop binary-release.yml completion wait" '/gh run view "\$run_id"/d'
  run_release_mutant "${base}" "${snap}" "drop pre-publish release asset count check" '/asset_count=/d'
  run_release_mutant "${base}" "${snap}" "drop scripts/check_release_assets.sh before promotion" '/check_release_assets\.sh/d'
  run_release_mutant "${base}" "${snap}" "mask scripts/check_release_assets.sh with || true" 's/check_release_assets\.sh "\$TAG"/check_release_assets.sh "$TAG" || true/'
  run_release_mutant "${base}" "${snap}" "remove origin/main ancestry check" '/merge-base --is-ancestor/d'
  run_release_mutant "${base}" "${snap}" "remove ci.yml provenance check" '/workflows\/ci\.yml\/runs/d'
  run_release_mutant "${base}" "${snap}" "remove gate job provenance check" '/\.name == "gate"/d'
  run_release_mutant "${base}" "${snap}" "remove the full-run check" '/sha_checks\.sh --full/d'
  run_release_mutant "${base}" "${snap}" "let a real run of the bump path go on" '/This way cannot release/d'
  run_release_mutant "${base}" "${snap}" "turn the stop of the bump path round" 's/inputs\.dry_run }}" = true/inputs.dry_run }}" = false/'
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
