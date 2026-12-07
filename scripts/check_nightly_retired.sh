#!/usr/bin/env bash
# NIGHTLY-001 slice 1 (#8000, master #7073): the dogfood-nightly lane is retired.
# RED while any part of it remains: its workflow, its LAB guard, its explain helper/test,
# the release-tree helper that only its workflow ran, its CI explicit-test fragments,
# a nightly_train.sh LANES row naming it, or an active readiness-nightly.yml trigger naming it.
# Usage: check_nightly_retired.sh [--self-test | --help | REPO_ROOT]
set -euo pipefail

usage() {
  printf '%s\n' "usage: bash scripts/check_nightly_retired.sh [--self-test | --help | REPO_ROOT]"
}

check_root() {
  local root="$1"
  local fails=0
  local p train readiness rc

  if [ -z "$root" ] || [ ! -d "$root" ]; then
    echo "FAIL nightly-retired: repo root does not exist or is not a directory: ${root:-<empty>}"
    return 1
  fi

  for p in \
    .github/workflows/dogfood-nightly.yml \
    scripts/check_dogfood_nightly_lab.sh \
    scripts/release/dogfood_night_sha.sh \
    ci/explicit-test-commands.d/884-dogfood-nightly-lab.cmd \
    scripts/dogfood_nightly_explain.sh \
    scripts/test_dogfood_nightly_explain.sh \
    ci/explicit-test-commands.d/862-dogfood-nightly-explain.cmd; do
    if [ -e "$root/$p" ] || [ -L "$root/$p" ]; then
      echo "FAIL $p still present (NIGHTLY-001)"
      fails=$((fails+1))
    fi
  done

  train="$root/scripts/release/nightly_train.sh"
  if [ ! -f "$train" ] || [ ! -r "$train" ]; then
    echo "FAIL scripts/release/nightly_train.sh is missing or unreadable (fail-closed)"
    fails=$((fails+1))
  else
    rc=0
    # (^|LANES=['"]): a restored dogfood row may be the FIRST row, on the LANES= line itself.
    grep -qE -- "(dogfood-nightly\\.yml|(^|LANES=['\"])dogfood;)" "$train" || rc=$?
    case "$rc" in
      0)
        echo "FAIL scripts/release/nightly_train.sh still names dogfood-nightly.yml or a dogfood LANES row"
        fails=$((fails+1))
        ;;
      1) ;;
      *)
        echo "FAIL scripts/release/nightly_train.sh grep failed with rc=$rc (fail-closed)"
        fails=$((fails+1))
        ;;
    esac
  fi

  readiness="$root/.github/workflows/readiness-nightly.yml"
  if [ -e "$readiness" ] || [ -L "$readiness" ]; then
    if [ ! -f "$readiness" ] || [ ! -r "$readiness" ]; then
      echo "FAIL .github/workflows/readiness-nightly.yml is not a readable regular file (fail-closed)"
      fails=$((fails+1))
    else
      rc=0
      awk '{ sub(/#.*$/, ""); if ($0 ~ /dogfood-nightly/) found=1 } END { exit (found ? 0 : 1) }' "$readiness" || rc=$?
      case "$rc" in
        0)
          echo "FAIL .github/workflows/readiness-nightly.yml still references dogfood-nightly in active YAML"
          fails=$((fails+1))
          ;;
        1) ;;
        *)
          echo "FAIL .github/workflows/readiness-nightly.yml scan failed with rc=$rc (fail-closed)"
          fails=$((fails+1))
          ;;
      esac
    fi
  fi

  if [ "$fails" -ne 0 ]; then
    echo "FAIL nightly-retired: $fails check(s) failed"
    return 1
  fi
  echo "PASS nightly-retired: dogfood-nightly is fully retired"
  return 0
}

self_test() {
  local self bad=0
  self="${BASH_SOURCE[0]}"
  ST_TD="$(mktemp -d)" || return 1
  trap 'rm -rf -- "${ST_TD:?}"' EXIT

  make_clean() {
    local d="$1"
    mkdir -p "$d/.github/workflows" "$d/scripts/release" "$d/ci/explicit-test-commands.d"
    printf '%s\n' \
      '#!/usr/bin/env bash' \
      "LANES='deep-bins-smoke;lab;smoke;.github/workflows/deep-nightly.yml;^(schedule|workflow_dispatch)\$;^deep-bins-smoke\$'" \
      >"$d/scripts/release/nightly_train.sh"
    printf '%s\n' \
      '# dogfood-nightly.yml was retired in NIGHTLY-001 slice 1' \
      'on:' \
      '  workflow_run:' \
      '    workflows: [models-nightly]' \
      >"$d/.github/workflows/readiness-nightly.yml"
  }

  expect_rc() {
    local name="$1" want="$2"
    shift 2
    local out rc=0
    out="$(bash "$self" "$@" 2>&1)" || rc=$?
    if [ "$rc" -eq "$want" ]; then
      printf '  ok    %-36s rc=%d\n' "$name" "$rc"
    else
      printf '  FAIL  %-36s got rc=%d want rc=%d (%s)\n' "$name" "$rc" "$want" "$out"
      bad=1
    fi
  }

  make_clean "$ST_TD/clean"
  expect_rc clean-tree 0 "$ST_TD/clean"

  local p slug
  for p in \
    .github/workflows/dogfood-nightly.yml \
    scripts/check_dogfood_nightly_lab.sh \
    scripts/release/dogfood_night_sha.sh \
    ci/explicit-test-commands.d/884-dogfood-nightly-lab.cmd \
    scripts/dogfood_nightly_explain.sh \
    scripts/test_dogfood_nightly_explain.sh \
    ci/explicit-test-commands.d/862-dogfood-nightly-explain.cmd; do
    slug="${p//\//_}"
    slug="${slug//./_}"
    make_clean "$ST_TD/f_$slug"
    : >"$ST_TD/f_$slug/$p"
    expect_rc "planted-$slug" 1 "$ST_TD/f_$slug"
  done

  make_clean "$ST_TD/dangling"
  ln -sfn /nonexistent/dogfood-nightly.yml "$ST_TD/dangling/.github/workflows/dogfood-nightly.yml"
  expect_rc dangling-symlink-workflow 1 "$ST_TD/dangling"

  make_clean "$ST_TD/train_wf"
  printf '%s\n' 'other;lab;x;.github/workflows/dogfood-nightly.yml;^schedule$;^x$' >>"$ST_TD/train_wf/scripts/release/nightly_train.sh"
  expect_rc train-names-dogfood-workflow 1 "$ST_TD/train_wf"

  make_clean "$ST_TD/train_row"
  printf '%s\n' 'dogfood;lab;x;.github/workflows/other.yml;^schedule$;^dogfood$' >>"$ST_TD/train_row/scripts/release/nightly_train.sh"
  expect_rc train-has-dogfood-lanes-row 1 "$ST_TD/train_row"

  # A restored dogfood row placed FIRST sits on the LANES= assignment line, not at ^.
  make_clean "$ST_TD/train_row_first_sq"
  printf '%s\n' '#!/usr/bin/env bash' \
    "LANES='dogfood;lab;x;.github/workflows/other.yml;^schedule\$;^dogfood\$" \
    >"$ST_TD/train_row_first_sq/scripts/release/nightly_train.sh"
  expect_rc train-dogfood-row-first-squote 1 "$ST_TD/train_row_first_sq"

  make_clean "$ST_TD/train_row_first_dq"
  printf '%s\n' '#!/usr/bin/env bash' \
    "LANES=\"dogfood;lab;x;.github/workflows/other.yml;^schedule\$;^dogfood\$" \
    >"$ST_TD/train_row_first_dq/scripts/release/nightly_train.sh"
  expect_rc train-dogfood-row-first-dquote 1 "$ST_TD/train_row_first_dq"

  make_clean "$ST_TD/train_missing"
  rm -f "$ST_TD/train_missing/scripts/release/nightly_train.sh"
  expect_rc fail-closed-missing-nightly-train 1 "$ST_TD/train_missing"

  make_clean "$ST_TD/readiness_active"
  printf '%s\n' 'on:' '  workflow_run:' '    workflows: [dogfood-nightly, models-nightly]' \
    >"$ST_TD/readiness_active/.github/workflows/readiness-nightly.yml"
  expect_rc readiness-triggers-dogfood 1 "$ST_TD/readiness_active"

  make_clean "$ST_TD/readiness_gone"
  rm -f "$ST_TD/readiness_gone/.github/workflows/readiness-nightly.yml"
  expect_rc readiness-also-retired-ok 0 "$ST_TD/readiness_gone"

  expect_rc fail-closed-nonexistent-root 1 "$ST_TD/does-not-exist"
  expect_rc unknown-flag-caller-error 2 --bogus-flag

  if [ "$bad" -ne 0 ]; then
    echo "FAIL check_nightly_retired.sh --self-test"
    return 1
  fi
  echo "PASS check_nightly_retired.sh --self-test"
  return 0
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --self-test)
    self_test
    exit $?
    ;;
  -*)
    echo "FAIL nightly-retired: unknown option: $1" >&2
    usage >&2
    exit 2
    ;;
  "")
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd -- "$script_dir/.." && pwd)"
    check_root "$repo_root"
    exit $?
    ;;
  *)
    if [ "$#" -gt 1 ]; then
      echo "FAIL nightly-retired: too many arguments" >&2
      usage >&2
      exit 2
    fi
    check_root "$1"
    exit $?
    ;;
esac
