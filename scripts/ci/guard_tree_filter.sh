#!/usr/bin/env bash
# guard_tree_filter.sh -- BP-37 (#8497): path filter for guard-tree on pull_request.
set -euo pipefail

SCRATCH=()
trap 'rm -rf -- "${SCRATCH[@]}"' EXIT

PROG="guard_tree_filter.sh"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${HERE%/*/*}"

usage() {
  printf 'usage: %s --decide [--event EVT] [--base BASE] [--head HEAD] [--repo DIR] | --plan | --ask-skipped | --self-test\n' "$PROG" >&2
  exit 2
}

is_guard_input() {
  local p="$1" rest seg
  case "$p" in
    scripts/*|tests/*|*.sh|*.mk|.github/*|ci/*|Makefile) return 0 ;;
    contracts/*|schemas/*|evidence/*|docs/*|book/*) return 0 ;;
    README.md|CLAUDE.md|CHANGELOG.md|Cargo.toml|Cargo.lock) return 0 ;;
    crates/facades/Cargo.lock|fuzz/Cargo.toml|tools/review-tiers.yaml|tools.toml) return 0 ;;
    deny.toml|rust-toolchain.toml|.gitattributes|.gitignore|.cargo/*|.config/*|.claude/*|.pmat*|pmat.toml) return 0 ;;
    crates/aprender-contracts-staging/lean/*|crates/*.py) return 0 ;;
    crates/Cargo.toml|crates/*/Cargo.toml|tools/Cargo.toml|tools/*/Cargo.toml) return 0 ;;
    crates/.githooks/*|crates/*/.githooks/*|crates/.gitignore|crates/*/.gitignore|*/.gitignore) return 0 ;;
    roadmap*.yaml|*/roadmap*.yaml|ROADMAP*.yaml|*/ROADMAP*.yaml) return 0 ;;
    crates/*/Makefile)
      rest="${p#crates/}"; rest="${rest%/Makefile}"
      [ -n "$rest" ] && [ "${rest#*/}" = "$rest" ] && return 0 ;;
    crates/*/docs/*)
      rest="${p#crates/}"; seg="${rest%%/docs/*}"
      [ -n "$seg" ] && [ "${seg#*/}" = "$seg" ] && return 0 ;;
  esac
  return 1
}

plan_stdin() {
  local p
  while IFS= read -r p || [ -n "$p" ]; do
    [ -n "$p" ] || continue
    if is_guard_input "$p"; then printf 'run\n'; return 0; fi
  done
  printf 'skip\n'
}

decide() {
  local evt="$1" base="$2" head="$3" repo="$4" head_ref="${GITHUB_HEAD_REF:-}" base_sha head_sha mb p1 p2 p_extra k v changed p count=0
  if [ "$evt" != "pull_request" ]; then
    printf '%s: run (event=%s)\n' "$PROG" "${evt:-unset}" >&2; printf 'run\n'; return 0
  fi
  case "$head_ref" in
    laya-train/*) printf '%s: run (laya-train branch: %s)\n' "$PROG" "$head_ref" >&2; printf 'run\n'; return 0 ;;
  esac
  if [ -z "$base" ] || [ -z "$head" ] || [ -z "$repo" ] || [ ! -d "$repo" ]; then
    printf '%s: run (unreadable diff: invalid repo or ref)\n' "$PROG" >&2; printf 'run\n'; return 0
  fi
  base_sha="$(git -C "$repo" rev-parse --verify --quiet "${base}^{commit}" 2>/dev/null || true)"
  head_sha="$(git -C "$repo" rev-parse --verify --quiet "${head}^{commit}" 2>/dev/null || true)"
  if [ -z "$base_sha" ] || [ -z "$head_sha" ]; then
    printf '%s: run (unreadable diff: missing commit)\n' "$PROG" >&2; printf 'run\n'; return 0
  fi
  mb="$(git -C "$repo" merge-base "$base_sha" "$head_sha" 2>/dev/null || true)"
  if [ -z "$mb" ]; then
    # actions/checkout depth=1 + pin_build_base.sh pins origin/main to HEAD^1 (first parent of PR merge commit).
    p1="" p2="" p_extra=""
    while IFS=' ' read -r k v; do
      [ -n "$k" ] || break
      if [ "$k" = "parent" ]; then
        if [ -z "$p1" ]; then p1="$v"; elif [ -z "$p2" ]; then p2="$v"; else p_extra="$v"; fi
      fi
    done < <(git -C "$repo" cat-file -p "$head_sha" 2>/dev/null)
    if [ -n "$p1" ] && [ -n "$p2" ] && [ -z "$p_extra" ] && [ "$p1" = "$base_sha" ]; then mb="$base_sha"; fi
  fi
  if [ -z "$mb" ]; then
    printf '%s: run (unreadable diff: no merge-base)\n' "$PROG" >&2; printf 'run\n'; return 0
  fi
  if ! changed="$(git -C "$repo" -c core.quotepath=off diff --no-renames --name-only "$mb" "$head_sha" 2>/dev/null)"; then
    printf '%s: run (unreadable diff: git diff failed)\n' "$PROG" >&2; printf 'run\n'; return 0
  fi
  while IFS= read -r p; do
    [ -n "$p" ] || continue
    count=$((count + 1))
    if is_guard_input "$p"; then
      printf '%s: run (matched guard input: %s)\n' "$PROG" "$p" >&2; printf 'run\n'; return 0
    fi
  done <<<"$changed"
  printf '%s: skip (%d product path(s), 0 guard inputs)\n' "$PROG" "$count" >&2
  printf 'skip\n'
}

# What a skipped request is still asked: a new test that no lane runs is a product file. Called from here and not from
# the step, because the step has `env:`, and guard_tree.sh reads a call there as "wired with arguments".
ask_skipped() { bash "$REPO_ROOT/scripts/check_bin_cli_tests_wired.sh"; }

self_test() {
  local td bad=0 n=0 got p o w c0 m d1 out_skip out_run sec_text="" ci_text=""
  local w_filter=0 w_self_sec=0 w_self_ci=0
  td="$(mktemp -d)" || return 2
  SCRATCH+=("$td")
  cd -- "$td" || return 2
  export GIT_CEILING_DIRECTORIES="${td%/*}"
  chk() { n=$((n + 1)); if [ "$3" = "$2" ]; then printf '  ok    %s\n' "$1"; else printf '  FAIL  %s: got=%s want=%s\n' "$1" "$3" "$2"; bad=$((bad + 1)); fi; }
  prw() { got="$(printf '%b' "$3" | plan_stdin)"; chk "$1" "$2" "$got"; }
  gcommit() { git -C "$1" add -A && git -C "$1" -c user.name=st -c user.email=st@example.invalid -c commit.gpgsign=false commit -q -m "$2"; }

  prw "product_only_skips" "skip" 'crates/aprender-core/src/lib.rs\nsrc/main.rs\ncrates/apr-cli/tests/unit.rs\ntools/x/src/lib.rs\nfuzz/fuzz_targets/a.rs\n'
  prw "empty_input_skips" "skip" ''
  prw "neg_nested_makefile" "skip" 'crates/a/b/Makefile\n'
  prw "neg_nested_crate_docs" "skip" 'crates/a/b/docs/x.md\n'
  prw "neg_nonprefix_roadmap" "skip" 'crates/a/my_roadmap.yaml\n'
  prw "neg_nested_readme" "skip" 'crates/a/README.md\n'
  prw "neg_cargo_toml_bak" "skip" 'crates/a/Cargo.toml.bak\n'
  prw "neg_unrelated_sh_txt" "skip" 'xscripts/foo.sh.txt\n'

  for p in scripts/guard_tree.sh tests/integration.rs crates/a/run.sh crates/a/rules.mk .github/workflows/ci.yml ci/sections.yml \
    Makefile crates/aprender-core/Makefile contracts/tensor-v1.yaml schemas/manifest.json evidence/parity/r.json \
    docs/perf/bp002/guard-tree.md book/src/SUMMARY.md crates/aprender-core/docs/note.md crates/aprender-core/docs/roadmaps/r.yaml \
    crates/a/roadmap-v1.yaml ROADMAP_2026.yaml README.md CLAUDE.md CHANGELOG.md Cargo.toml Cargo.lock \
    crates/facades/Cargo.lock crates/aprender-core/Cargo.toml tools/checker/Cargo.toml fuzz/Cargo.toml \
    tools/review-tiers.yaml tools.toml crates/aprender-contracts-staging/lean/Main.lean crates/a/.githooks/pre-commit \
    crates/a/helper.py deny.toml rust-toolchain.toml .gitattributes .gitignore crates/a/.gitignore tools/.gitignore \
    .cargo/config.toml .config/nextest.toml .claude/skills/x.md .pmat-gates.toml pmat.toml; do
    prw "glob_matches[$p]" "run" "${p}\n"
  done

  o="$td/origin.git"; w="$td/w"; d1="$td/d1"
  git init -q --template= --bare -b main "$o"; git init -q --template= -b main "$w"
  mkdir -p "$w/crates/a/src" "$w/scripts"
  printf 'fn a() {}\n' > "$w/crates/a/src/lib.rs"; gcommit "$w" c0; c0="$(git -C "$w" rev-parse HEAD)"
  git -C "$w" push -q "file://$o" main
  git -C "$w" checkout -q -b pr
  printf 'fn a_changed() {}\n' > "$w/crates/a/src/lib.rs"; gcommit "$w" pr
  git -C "$w" checkout -q --detach "$c0"; git -C "$w" merge -q --no-ff --no-edit pr; m="$(git -C "$w" rev-parse HEAD)"
  git -C "$w" push -q "file://$o" HEAD:refs/pull/1/merge
  git init -q --template= "$d1"; git -C "$d1" remote add origin "file://$o"
  git -C "$d1" fetch -q --no-tags --depth=1 origin refs/pull/1/merge && git -C "$d1" checkout -q --detach FETCH_HEAD
  git -C "$d1" fetch -q --no-tags --depth=1 origin main && git -C "$d1" update-ref refs/remotes/origin/main FETCH_HEAD

  chk "git_pr_product_only_skips" "skip" "$(env GITHUB_HEAD_REF=feat/prod bash "$HERE/guard_tree_filter.sh" --decide --event pull_request --base origin/main --head HEAD --repo "$d1" 2>/dev/null)"
  chk "git_pr_laya_train_branch_runs" "run" "$(env GITHUB_EVENT_NAME=pull_request GITHUB_HEAD_REF=laya-train/feat bash "$HERE/guard_tree_filter.sh" --decide --base origin/main --head HEAD --repo "$d1" 2>/dev/null)"
  chk "git_merge_group_always_runs" "run" "$(decide merge_group origin/main HEAD "$d1" 2>/dev/null)"
  chk "git_push_always_runs" "run" "$(decide push origin/main HEAD "$d1" 2>/dev/null)"
  chk "git_schedule_always_runs" "run" "$(decide schedule origin/main HEAD "$d1" 2>/dev/null)"
  chk "git_unset_event_runs" "run" "$(decide "" origin/main HEAD "$d1" 2>/dev/null)"
  printf '#!/usr/bin/env bash\n' > "$w/scripts/new_guard.sh"; gcommit "$w" g
  chk "git_pr_guard_input_runs" "run" "$(decide pull_request "$c0" HEAD "$w" 2>/dev/null)"
  chk "git_missing_base_runs" "run" "$(decide pull_request refs/heads/missing HEAD "$d1" 2>/dev/null)"
  chk "git_absent_repo_runs" "run" "$(decide pull_request origin/main HEAD "$td/absent" 2>/dev/null)"

  # The step's own text from ci/sections.yml, run on the product-only request above, with stubs for what it calls.
  awk '/guard_tree_filter\.sh --decide\)"/ { n = match($0, /[^ ]/); on = 1 }
       on { m = match($0, /[^ ]/); if (m && m < n) exit; print substr($0, n) }' "$REPO_ROOT/ci/sections.yml" >"$td/step.sh"
  mkdir -p "$d1/scripts/ci"
  cp -- "$HERE/guard_tree_filter.sh" "$d1/scripts/ci/guard_tree_filter.sh"
  printf 'echo full\n' >"$d1/scripts/ci_guards.sh"
  printf 'echo asked; exit "${STUB_RC:-0}"\n' >"$d1/scripts/check_bin_cli_tests_wired.sh"
  step() { local rc=0 text; text="$(cd -- "$d1" && env GITHUB_EVENT_NAME="$1" GITHUB_HEAD_REF=feat/prod STUB_RC="$2" bash -e "$td/step.sh" 2>/dev/null)" || rc=$?; printf '%s|rc=%s' "${text//$'\n'/|}" "$rc"; }
  chk "skipped_request_is_asked_about_dark_tests" "skipped: no guard input changed|asked|rc=0" "$(step pull_request 0)"
  chk "skipped_request_with_a_dark_test_is_red" "skipped: no guard input changed|asked|rc=1" "$(step pull_request 1)"
  chk "a_full_run_is_not_asked_twice" "full|rc=0" "$(step push 1)"
  # A call in that step would carry its `env:`, and guard_tree.sh then leaves the guard out of every full run.
  chk "dark_test_guard_is_not_called_from_the_step_file" "0" "$(grep -c 'check_bin_cli_tests_wired' "$REPO_ROOT/ci/sections.yml" || true)"
  git -C "$w" checkout -q --orphan orph && git -C "$w" rm -rq --cached . >/dev/null 2>&1 || true
  printf 'x\n' > "$w/crates/a/src/lib.rs"; gcommit "$w" orph
  chk "git_no_merge_base_runs" "run" "$(decide pull_request "$c0" HEAD "$w" 2>/dev/null)"
  git -C "$d1" update-ref -d refs/remotes/origin/main
  chk "git_unreadable_origin_main_runs" "run" "$(decide pull_request origin/main HEAD "$d1" 2>/dev/null)"

  dispatch() { local dec; dec="$(decide "$1" "$2" "$3" "$4")" || dec="run"; if [ "$dec" = "skip" ]; then printf 'skipped: no guard input changed\n'; else printf 'ran_full\n'; fi; }
  chk "e2e_skip_prints_expected_line" "skipped: no guard input changed" "$(dispatch pull_request "$c0" "$m" "$w" 2>/dev/null)"
  chk "e2e_unreadable_runs_full" "ran_full" "$(dispatch pull_request origin/main HEAD "$d1" 2>/dev/null)"

  sec_text="$(cat "$REPO_ROOT/ci/sections.yml" 2>/dev/null || true)"; ci_text="$(cat "$REPO_ROOT/.github/workflows/ci.yml" 2>/dev/null || true)"
  grep -q 'scripts/ci/guard_tree_filter\.sh --decide' <<<"$sec_text" && w_filter=1
  grep -q 'scripts/ci/guard_tree_filter\.sh --self-test' <<<"$sec_text" && w_self_sec=1
  grep -q 'scripts/ci/guard_tree_filter\.sh --self-test' <<<"$ci_text" && w_self_ci=1
  chk "wired_in_ci_sections_guard_tree" "1" "$w_filter"
  chk "wired_selftest_in_guard_tree_steps" "1" "$w_self_sec"
  chk "wired_selftest_in_ci_pr_light" "1" "$w_self_ci"
  printf '%s self-test: %d checks, %d failed\n' "$PROG" "$n" "$bad"
  [ "$bad" -eq 0 ]
}

mode="" evt="${GITHUB_EVENT_NAME:-}" base="origin/main" head="HEAD" repo=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --decide) mode="decide"; shift ;; --plan) mode="plan"; shift ;; --self-test) mode="self-test"; shift ;;
    --ask-skipped) mode="ask"; shift ;;
    --event) [ "$#" -ge 2 ] || usage; evt="$2"; shift 2 ;; --base) [ "$#" -ge 2 ] || usage; base="$2"; shift 2 ;;
    --head) [ "$#" -ge 2 ] || usage; head="$2"; shift 2 ;; --repo) [ "$#" -ge 2 ] || usage; repo="$2"; shift 2 ;;
    -h|--help) printf 'usage: %s --decide [--event EVT] [--base BASE] [--head HEAD] [--repo DIR] | --plan | --ask-skipped | --self-test\n' "$PROG"; exit 0 ;;
    *) usage ;;
  esac
done
case "$mode" in
  plan) plan_stdin ;;
  ask) ask_skipped ;;
  decide) [ -n "$repo" ] || repo="$(git rev-parse --show-toplevel 2>/dev/null || true)"; decide "$evt" "$base" "$head" "$repo" ;;
  self-test) self_test ;;
  *) usage ;;
esac
