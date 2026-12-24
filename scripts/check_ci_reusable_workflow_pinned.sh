#!/usr/bin/env bash
# check_ci_reusable_workflow_pinned.sh — the `uses:` reference to the
# paiml/.github sovereign-ci.yml reusable workflow in ci/sections.yml (#4433; was ci.yml)
# is pinned to a full 40-hex-char commit sha, never a branch or tag ref.
#
# WHY THIS EXISTS (PMAT-976, C0-2, #2891, epic #2873)
# ----------------------------------------------------
# `uses: paiml/.github/.github/workflows/sovereign-ci.yml@main` re-resolves on
# every push: whatever paiml/.github merges next runs on this repo's very next
# CI run, with no diff in THIS repository to review. A commit sha is
# immutable — the callee's content at pin time is exactly what re-runs until
# someone deliberately re-pins it, and re-pinning shows up as a reviewable
# one-line diff.
#
# WHAT THIS DOES NOT DO (read before wiring more onto it)
# ---------------------------------------------------------
# Pinning by sha does NOT make `pmat comply check`'s CB-2100 (Comply Gate
# Effect) reachability rule pass. Verified directly against pmat 3.39.0's
# source (services/gate_effect/resolve.rs::local_reusable_path): an external
# `uses:` reference — `owner/repo/...@<anything>`, branch, tag, or sha alike —
# is always `Resolution::Opaque`, never `Resolution::Job`. Only a workflow
# referenced as `./...` (local to this repository) is readable. Confirmed
# empirically too: pinning ci.yml's `uses:` to a real, content-identical sha
# left CB-2100's output byte-for-byte the same (still "whose steps this
# repository cannot read"). Closing CB-2100 needs a required, LOCAL job that
# actually invokes `pmat comply check`/`comply status` unsuppressed — see the
# comment above `uses:` in ci.yml and #2891 for why that isn't wired here yet
# (it would red every PR on six untracked pre-existing failures).
#
# Text-only: reads .github/workflows/ci.yml, builds nothing.
#
#   bash scripts/check_ci_reusable_workflow_pinned.sh
#   bash scripts/check_ci_reusable_workflow_pinned.sh --self-test
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# #4433: the pin moved out of ci.yml into ci/sections.yml (sovereign-ci.uses);
# ci/vendor/sovereign-ci.yml is the copy of that pin fat_driver.py actually runs.
WORKFLOW_REL="ci/sections.yml"
VENDOR_REL="ci/vendor/sovereign-ci.yml"
CALLEE_REPO="paiml/.github"
CALLEE_PATH=".github/workflows/sovereign-ci.yml"

# ref_is_pinned_sha <ref> -> 0 when ref is a full 40-char lowercase-hex commit
# sha, 1 otherwise (a branch name, a tag, a short sha, or garbage).
ref_is_pinned_sha() {
  ref="$1"
  [ "${#ref}" -eq 40 ] && case "$ref" in
    *[!0-9a-f]*) return 1 ;;
    *) return 0 ;;
  esac
  return 1
}

# find_uses_ref <file> -> prints the ref after `@` on the line whose `uses:`
# names $CALLEE_REPO/$CALLEE_PATH, or nothing (and a non-zero return) when no
# such line exists in the file.
find_uses_ref() {
  file="$1"
  [ -r "$file" ] || return 2
  line="$(grep -E "^\s*uses:\s*${CALLEE_REPO}/${CALLEE_PATH}@" "$file" | head -n1)" || true
  [ -n "$line" ] || return 1
  printf '%s\n' "${line##*@}" | tr -d ' \t\r'
}

# ---------------------------------------------------------------------------
# NO MOVING TOOLCHAIN NAME. Several runners on one machine share one ~/.rustup:
# installing or updating `stable`, `beta` or `nightly` swaps that folder under another
# job's build, and `rustup default` changes it for the whole machine. A full x.y.z
# release or a dated nightly does not move.
#
# Read: .github/workflows, *.sh, *.yml and *.cmd under ci/ and scripts/ (not this
# file), and the root rust-toolchain.toml.
#
# OPEN SITES, each one exact line in one file. When the line or its file goes, the entry is stale
# and the guard is RED until the entry goes too.
#   1. The newest-stable clippy script installs stable on purpose (nightly job).
#   2. The vendored `security` job's toolchain step names no version, so the driver
#      installs stable. The copy is hash-checked: the source workflow changes first.
# ---------------------------------------------------------------------------
TC_OPEN=(
  "scripts/check_clippy_current_stable.sh|rustup toolchain install stable --profile minimal --component clippy --no-self-update"
  "ci/vendor/sovereign-ci.yml|uses: dtolnay/rust-toolchain@631a55b12751854ce901bb631d5902ceb48146f7 # stable"
)

# scan_toolchains <root> -> one line per finding. rc 0 clean, 1 findings, 2 nothing read.
scan_toolchains() {
  local root=$1 f files=()
  for f in "$root"/.github/workflows/*.yml "$root"/.github/workflows/*.yaml; do
    [ -f "$f" ] && files+=("$f")
  done
  if [ "${#files[@]}" -eq 0 ]; then
    printf 'no workflow under %s/.github/workflows: nothing read is not a pass\n' "$root"
    return 2
  fi
  while IFS= read -r f; do files+=("$f"); done < <(
    find "$root/ci" "$root/scripts" -type f \( -name '*.sh' -o -name '*.yml' -o -name '*.cmd' \) \
      ! -name check_ci_reusable_workflow_pinned.sh 2>/dev/null | LC_ALL=C sort)
  if [ -f "$root/rust-toolchain.toml" ]; then files+=("$root/rust-toolchain.toml"); fi
  # \047 is the single quote; no {n} intervals (mawk).
  TC_OPEN_LINES="$(printf '%s\n' "${TC_OPEN[@]}")" LC_ALL=C awk -v root="$root/" '
    function report(ln, why, txt) {
      if ((rel "|" txt) in open) { used[rel "|" txt] = 1; return }
      printf "%s:%d: %s: %s\n", rel, ln, why, txt; bad++
    }
    function end_step() {
      if (step_col && !step_ok) report(step_ln, "no exact toolchain, so the driver installs stable", step_txt)
      step_col = 0
    }
    # A message is text, not a command: drop what echo or printf quotes, in any command of
    # the line. A double-quoted string that runs a command is still read.
    function quiet(s,   out, a) {
      while (match(s, /(^|[ \t;&|({])(echo|printf)/)) {
        out = out substr(s, 1, RSTART + RLENGTH - 1); s = substr(s, RSTART + RLENGTH)
        while (match(s, /^[ \t]+("([^"\\]|\\.)*"|\047[^\047]*\047|[^ \t;&|<>"\047]+)/)) {
          a = substr(s, 1, RLENGTH); s = substr(s, RLENGTH + 1)
          if (a !~ /^[ \t]+["\047]/ || a ~ /^[ \t]+"(.*[^\\])?([$][(]|`)/) out = out a
        }
      }
      return out s
    }
    BEGIN {
      n = split(ENVIRON["TC_OPEN_LINES"], o, "\n")
      for (i = 1; i <= n; i++) if (o[i] != "") open[o[i]] = 1
      name = "(stable|beta|nightly)"
      word = "(^|[ \t\"\047=:,[{])" name "($|[] \t\"\047,;&|)}]|-[a-z0-9_])"
    }
    FNR == 1 {
      end_step()
      rel = substr(FILENAME, length(root) + 1); buf = ""
      yaml = (rel ~ /\.ya?ml$/); wf = (rel ~ /^\.github\//)
    }
    # A backslash continues a command: judge the joined line and name its first line.
    { if (buf == "") at = FNR; $0 = buf $0; buf = "" }
    /(^|[^\\])\\$/ && !/(^|[ \t])#/ { buf = substr($0, 1, length($0) - 1); next }
    /^[ \t]*(#|$)/ { next }
    {
      line = $0; sub(/[ \t]#.*$/, "", line)
      gsub(/(stable|beta|nightly)-[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/, "dated", line)
      txt = $0; sub(/^[ \t]*(-[ \t]+)?/, "", txt); sub(/[ \t]+$/, "", txt)
      # A driver step ends at the first line left of its `uses:` column.
      if (step_col) {
        match($0, /[^ ]/)
        if (RSTART < step_col) end_step()
        else if (line ~ /toolchain:[ \t]*["\047]?([0-9]+\.[0-9]+\.[0-9]+|dated)/) step_ok = 1
      }
      # A line that writes GITHUB_ENV selects for the later steps, so it is read whole.
      if (line !~ /GITHUB_ENV/) line = quiet(line)
      gsub(/rustup([ \t]+(-v|-q|--verbose|--quiet))+/, "rustup", line)
      if (rel == "rust-toolchain.toml") {
        if (line ~ /^[ \t]*channel[ \t]*=/ && line !~ /"([0-9]+\.[0-9]+\.[0-9]+|dated)"/) report(at, "the root pin is not an exact release", txt)
        next
      }
      if (line ~ /uses:[ \t]*["\047]?(dtolnay\/rust-toolchain|actions-rs\/toolchain)@/) {
        if (wf) report(at, "this action runs rustup default, for the whole machine", txt)
        else { step_col = index($0, "uses:"); step_ok = 0; step_ln = at; step_txt = txt }
      }
      if ((match(line, /rustup[ \t]+((toolchain|override)[ \t]+)?(install|add|set)[ \t]/) && substr(line, RSTART + RLENGTH - 1) ~ word) ||
          line ~ ("--default-toolchain[ =]+[\"\047]?" name))
        report(at, "installs a moving toolchain", txt)
      else if (match(line, /rustup[ \t]+(component|target)[ \t]+add[ \t]/) && substr(line, RSTART) ~ ("--toolchain[ =]+[\"\047]?" name))
        report(at, "changes a moving toolchain", txt)
      else if (line ~ /rustup[ \t]+(toolchain[ \t]+)?(update|upgrade)($|[ \t;&|)"\047])/)
        report(at, "updates installed toolchains", txt)
      cmd = line; gsub(/[0-9&]?>+&?[ \t]*[^ \t;|&)]*/, "", cmd)
      if (cmd ~ /rustup[ \t]+default[ \t]+[^-;&|) \t]/) report(at, "changes the machine-wide default", txt)
      if (line ~ ("RUSTUP_TOOLCHAIN[ \t]*[=:][ \t]*[\"\047]?" name "($|[^A-Za-z0-9_])") ||
          line ~ ("(rustup|cargo|rustc|rustfmt|rustdoc)[ \t]+[+]" name "($|[^A-Za-z0-9_])"))
        report(at, "selects a moving toolchain", txt)
      else if (yaml && line ~ /^[ \t]*(-[ \t]+)?toolchain:/ && substr(line, index(line, "toolchain:") + 10) ~ word)
        report(at, "names a moving toolchain", txt)
    }
    END {
      end_step()
      for (k in open) if (!(k in used)) { printf "stale open entry, delete it: %s\n", k; bad++ }
      exit (bad > 0)
    }' "${files[@]}"
}

# ---------------------------------------------------------------------------
# --self-test: both polarities of ref_is_pinned_sha, plus find_uses_ref
# against synthetic workflow files — including the exact mutation this guard
# exists to catch (re-pointing at @main).
# ---------------------------------------------------------------------------
self_test() {
  printf '=== case table: check_ci_reusable_workflow_pinned.sh ===\n'
  tmp="$(mktemp -d)"
  trap 'rm -rf "${tmp:?}"' RETURN

  fails=0
  assert() {  # assert <label> <expected_rc> <actual_rc>
    if [ "$2" -eq "$3" ]; then
      printf '  ok   %-46s rc=%s\n' "$1" "$3"
    else
      printf '  FAIL %-46s expected rc=%s got rc=%s\n' "$1" "$2" "$3"
      fails=$((fails + 1))
    fi
  }

  # ref_is_pinned_sha: MUST PASS (rc=0) — a real 40-char lowercase hex sha.
  ref_is_pinned_sha "4453399ee3794714800ff8db316ea7e1d3705a00"; assert 'ref: 40-char lowercase hex sha'   0 $?
  zeros="$(printf '0%.0s' $(seq 1 40))"
  ref_is_pinned_sha "$zeros"; assert 'ref: all-zero but valid 40-hex sha' 0 $?

  # ref_is_pinned_sha: MUST FAIL (rc=1) — the mutation this guard exists for,
  # plus every other shape a `uses:` ref can take.
  ref_is_pinned_sha "main";                                    assert 'ref: @main (the registered mutation)' 1 $?
  ref_is_pinned_sha "master";                                  assert 'ref: @master'                          1 $?
  ref_is_pinned_sha "v1.2.3";                                  assert 'ref: a tag'                             1 $?
  ref_is_pinned_sha "4453399";                                 assert 'ref: a short (abbreviated) sha'         1 $?
  ref_is_pinned_sha "4453399ee3794714800ff8db316ea7e1d3705a0G"; assert 'ref: 40 chars but non-hex tail'        1 $?
  ref_is_pinned_sha "";                                        assert 'ref: empty'                             1 $?

  # find_uses_ref: MUST FIND (rc=0), extracting exactly the ref after `@`.
  cat > "$tmp/pinned.yml" <<'EOF'
jobs:
  ci:
    uses: paiml/.github/.github/workflows/sovereign-ci.yml@4453399ee3794714800ff8db316ea7e1d3705a00
EOF
  got="$(find_uses_ref "$tmp/pinned.yml")"; rc=$?
  assert 'find_uses_ref: locates the pinned line' 0 "$rc"
  [ "$got" = "4453399ee3794714800ff8db316ea7e1d3705a00" ] && assert 'find_uses_ref: extracts the exact sha' 0 0 || assert 'find_uses_ref: extracts the exact sha' 0 1

  # find_uses_ref: MUST FIND but return the mutant ref (the check on top of it fails, not this parser).
  cat > "$tmp/unpinned.yml" <<'EOF'
jobs:
  ci:
    uses: paiml/.github/.github/workflows/sovereign-ci.yml@main
EOF
  got="$(find_uses_ref "$tmp/unpinned.yml")"; rc=$?
  assert 'find_uses_ref: locates the @main line too' 0 "$rc"
  [ "$got" = "main" ] && assert 'find_uses_ref: extracts "main" verbatim' 0 0 || assert 'find_uses_ref: extracts "main" verbatim' 0 1

  # find_uses_ref: MUST NOT FIND (rc=1) — no such uses: line, or an unrelated caller.
  cat > "$tmp/other-caller.yml" <<'EOF'
jobs:
  pr-gate:
    uses: paiml/.github/.github/workflows/pr-gate.yml@main
EOF
  find_uses_ref "$tmp/other-caller.yml" > /dev/null 2>&1; assert 'find_uses_ref: unrelated callee is not a match' 1 $?

  # find_uses_ref: MUST FAIL CLOSED (rc=2) — a missing file certifies nothing.
  find_uses_ref "$tmp/does-not-exist.yml" > /dev/null 2>&1; assert 'find_uses_ref: missing file is not clean'    2 $?

  # scan_toolchains: planted trees, read by the same function as the live run.
  tc_case() {  # tc_case <label> <want rc> [<file> <text with \n, or @rm>]...
    local label=$1 want=$2 rc=0; shift 2
    rm -rf "${tmp:?}/tree"; mkdir -p "$tmp/tree/.github/workflows" "$tmp/tree/ci/vendor" "$tmp/tree/scripts"
    printf 'jobs: {}\n' >"$tmp/tree/.github/workflows/base.yml"
    printf '%s\n' "$old" >"$tmp/tree/$v"; printf '%s\n' "$line" >"$tmp/tree/$clippy"  # the open sites
    while [ $# -ge 2 ]; do
      case $2 in @rm) rm "$tmp/tree/$1" ;; *) printf '%b\n' "$2" >"$tmp/tree/$1" ;; esac; shift 2
    done
    found=$(scan_toolchains "$tmp/tree" 2>&1) || rc=$?
    assert "$label" "$want" "$rc"
  }
  local w=.github/workflows/x.yml s=ci/sections.yml v=ci/vendor/sovereign-ci.yml
  local clippy=scripts/check_clippy_current_stable.sh
  local old='      - uses: dtolnay/rust-toolchain@631a55b12751854ce901bb631d5902ceb48146f7 # stable'
  local line='rustup toolchain install stable --profile minimal --component clippy --no-self-update'
  tc_case 'toolchain: clean tree'                        0
  tc_case 'workflow: the action at @stable'              1 "$w" '      - uses: dtolnay/rust-toolchain@stable'
  tc_case 'workflow: the action, even at an exact one'   1 "$w" '      - uses: dtolnay/rust-toolchain@1.93.0'
  tc_case 'workflow: rustup toolchain install stable'    1 "$w" '        run: rustup toolchain install stable'
  tc_case 'workflow: options before the name (nightly)'  1 "$w" '          rustup install --profile minimal nightly'
  tc_case 'workflow: rustup update'                      1 "$w" '          rustup update'
  tc_case 'workflow: rustup default, even exact'         1 "$w" '          rustup default 1.93.0'
  tc_case 'workflow: rustup override set stable'         1 "$w" '          rustup override set stable'
  tc_case 'workflow: rustup-init with a moving default'  1 "$w" '          sh rustup-init.sh -y --default-toolchain stable'
  tc_case 'workflow: a command after an echo is read'    1 "$w" '          echo "go" && rustup update'
  tc_case 'workflow: echo into GITHUB_ENV selects'       1 "$w" '          echo "RUSTUP_TOOLCHAIN=stable" >> "$GITHUB_ENV"'
  tc_case 'workflow: component add on stable'            1 "$w" '          rustup component add clippy --toolchain stable'
  tc_case 'workflow: RUSTUP_TOOLCHAIN: beta'             1 "$w" '      RUSTUP_TOOLCHAIN: beta'
  tc_case 'workflow: cargo +nightly'                     1 "$w" '          cargo +nightly test'
  tc_case 'workflow: toolchain: [stable] matrix'         1 "$w" '        toolchain: [stable]'
  tc_case 'script: stable with a host triple'            1 scripts/a.sh 'rustup toolchain install stable-x86_64-unknown-linux-gnu'
  tc_case 'explicit command: cargo +stable'              1 ci/b.cmd 'cargo +stable test'
  tc_case 'root pin: channel = "stable"'                 1 rust-toolchain.toml '[toolchain]\nchannel = "stable"'
  tc_case 'exact, dated, read-only and quoted text pass' 0 scripts/a.sh 'rustup toolchain install 1.93.0\nrustup toolchain install nightly-2026-04-03\ncargo +1.93.0 check\nRUSTUP_TOOLCHAIN=1.93.0\nrustup default\nrustup default 2>/dev/null\n# rustup update\necho "Fix: rustup update stable"'
  tc_case 'driver: action step with no toolchain'        1 "$s" '      - uses: dtolnay/rust-toolchain@v1\n      - run: true'
  tc_case 'driver: action step with an exact one'        0 "$s" '      - uses: dtolnay/rust-toolchain@v1\n        with:\n          toolchain: 1.93.0'
  tc_case 'driver: a partial version still moves'        1 "$s" '      - uses: dtolnay/rust-toolchain@v1\n        with:\n          toolchain: 1.93'
  tc_case "driver: the next step's version is not ours"  1 "$s" '      - uses: dtolnay/rust-toolchain@v1\n      - name: b\n        with:\n          toolchain: 1.93.0'
  tc_case 'open: the vendored step as it is'             0 "$v" "$old"
  tc_case 'open: the same step at another sha'           1 "$v" "${old/631a/0000}"
  tc_case 'open: stale once that step names a version'   1 "$v" "$old\n        with:\n          toolchain: 1.93.0"
  tc_case 'open: the clippy ceiling install'             0 "$clippy" "$line"
  tc_case 'open: a second moving line in that script'    1 "$clippy" "$line\nrustup default stable"
  tc_case 'open: stale once the file is gone'            1 "$v" @rm
  tc_case 'a message behind || inside braces passes'     0 scripts/a.sh 'cmd || { echo "run rustup update"; exit 1; }'
  tc_case 'a quoted message behind || passes'            0 scripts/a.sh 'cmd || echo \047rustup default stable\047'
  tc_case 'a command a message runs is read'             1 scripts/a.sh 'cmd || echo "$(rustup update)"'
  tc_case 'workflow: rustup -v toolchain install stable' 1 "$w" '          rustup -v toolchain install stable'
  tc_case 'workflow: rustup --verbose update'            1 "$w" '          rustup --verbose update'
  tc_case 'workflow: rustup +nightly component add'      1 "$w" '          rustup +nightly component add miri'
  tc_case 'a name after a backslash'                     1 scripts/a.sh 'rustup toolchain install \\\n  stable'
  grep -q '^scripts/a\.sh:1: ' <<<"$found"; assert 'a joined command is named by its first line' 0 $?
  rm -rf "${tmp:?}/tree/.github"; scan_toolchains "$tmp/tree" >/dev/null 2>&1; assert 'toolchain: no workflow read is not clean' 2 $?

  # The REAL ci.yml with the action put back into ONE book job: that line must be named.
  local job n found hit
  for job in book-chapter-examples-compile book-chapter-examples-run book-integration-tests; do
    rm -rf "${tmp:?}/tree"; mkdir -p "$tmp/tree/.github/workflows"
    n=$(awk -v job="  $job:" -v out="$tmp/tree/.github/workflows/ci.yml" '
      { print >out }
      /^  [^ #]/ { in_job = ($0 == job) }
      in_job && !n && /- uses: actions\/checkout@/ { print "      - uses: dtolnay/rust-toolchain@stable" >out; n = NR + 1 }
      END { print n }' "$REPO_ROOT/.github/workflows/ci.yml")
    found=$(scan_toolchains "$tmp/tree" 2>&1); hit=$?
    grep -q "^\.github/workflows/ci\.yml:$n: " <<<"$found" || hit=0
    assert "ci.yml: action back in $job" 1 "$hit"
  done

  if [ "$fails" -gt 0 ]; then
    printf '\nFAIL: %s case(s) failed. The guard does not do what it claims.\n' "$fails"
    return 1
  fi
  printf 'PASS: all cases behave as declared.\n'
  return 0
}

if [ "${1:-}" = "--self-test" ]; then
  self_test
  exit $?
fi

printf '=== sovereign-ci.yml is pinned by commit sha in %s (check_ci_reusable_workflow_pinned.sh) ===\n' "$WORKFLOW_REL"

ref="$(find_uses_ref "$REPO_ROOT/$WORKFLOW_REL")"
rc=$?
if [ "$rc" -eq 2 ]; then
  printf 'FAIL: %s is unreadable -- a check that read nothing certifies nothing.\n' "$WORKFLOW_REL"
  exit 1
fi
if [ "$rc" -eq 1 ]; then
  printf 'FAIL: no `uses: %s/%s@...` line found in %s.\n' "$CALLEE_REPO" "$CALLEE_PATH" "$WORKFLOW_REL"
  exit 1
fi

if ! ref_is_pinned_sha "$ref"; then
  printf 'FAIL: %s references %s/%s@%s -- not a full 40-char commit sha.\n' "$WORKFLOW_REL" "$CALLEE_REPO" "$CALLEE_PATH" "$ref"
  printf 'A branch or tag ref re-resolves on every push; only a sha is immutable and reviewable.\n'
  exit 1
fi

# The vendored copy must be the pinned one: its first line names the sha it
# was copied from. A re-pin that forgets to re-vendor runs the OLD callee.
vend="$(head -n1 "$REPO_ROOT/$VENDOR_REL" 2>/dev/null | grep -oE "@ ?[0-9a-f]{40}" | tr -d "@ ")"
if [ "$vend" != "$ref" ]; then
  printf "FAIL: %s was vendored from @%s but %s pins @%s -- re-vendor from the pin.\n" "$VENDOR_REL" "${vend:-<none>}" "$WORKFLOW_REL" "$ref"
  exit 1
fi

printf 'PASS: %s references %s/%s@%s (a pinned commit sha), and %s is that copy.\n' "$WORKFLOW_REL" "$CALLEE_REPO" "$CALLEE_PATH" "$ref" "$VENDOR_REL"

if ! scan_toolchains "$REPO_ROOT"; then
  printf 'FAIL: a moving toolchain name (the lines above). Runners on one machine share ~/.rustup:\n'
  printf 'name an exact release; scripts/ci/install_pinned_toolchain.sh installs the pin.\n'
  exit 1
fi
printf 'PASS: no moving toolchain name outside the %s open sites this file lists.\n' "${#TC_OPEN[@]}"
exit 0
