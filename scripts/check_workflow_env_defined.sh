#!/usr/bin/env bash
# check_workflow_env_defined.sh -- every ${VAR} a workflow `run:` block
# interpolates must resolve to something that job actually defines.
#
# aprender#2627. The model-tests step added by #2627 was written by copying
# workspace-test's docker mount lines, which read:
#
#     -v "/mnt/nvme-raid0/cargo-ci/registry/${PR_OR_REF}:/usr/local/cargo/registry"
#     -v "/mnt/nvme-raid0/targets/aprender-ci/${PR_OR_REF}/run-${GITHUB_RUN_ID}:/workspace/target"
#
# `PR_OR_REF` is JOB-level `env:` on workspace-test. The step went into
# guard-runner-labels, which never defined it. An undefined shell variable is
# the empty string, so the registry mount collapsed to the SHARED PARENT
# `/mnt/nvme-raid0/cargo-ci/registry/` -- bind-mounted as the cargo registry,
# whose children are PR numbers rather than cache/index/src -- and the target
# mount to `.../aprender-ci//run-<id>`, which no other step in the run shares.
#
# Nothing fails. Docker creates missing bind sources, cargo re-downloads, the
# step goes green, and the mechanism its own comment describes never engages.
# That is the "gate that cannot fail" class one level up: the step is real, its
# plumbing is not.
#
# What this checks: for every `run:` block in every workflow, every `$VAR` /
# `${VAR}` reference must be (a) an env key defined at workflow, job or step
# level, (b) assigned earlier in that same job's shell, (c) exported by a file
# the block `source`s, or (d) provided by the runner (GITHUB_*, RUNNER_*, ...).
#
# What it does NOT check: `${{ }}` GitHub expressions (substituted before bash
# ever runs, and a bad one is a workflow parse error, not a silent empty), and
# non-POSIX `shell:` blocks (pwsh/python have their own scoping rules).
#
# Usage:
#   bash scripts/check_workflow_env_defined.sh              # scan the repo
#   bash scripts/check_workflow_env_defined.sh --self-test  # case table

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---------------------------------------------------------------------------
# The scanner. Emits UNDEFINED rows on stdout; silent means clean.
#   $1 = workflow file, $2 = root to resolve `source`d paths against
# ---------------------------------------------------------------------------
scan_workflow() {
    awk -v src_root="$2" -v wf="$1" \
        -f "${REPO_ROOT}/scripts/lib/workflow_env_scan.awk" "$1"
}

# ---------------------------------------------------------------------------
# Self-test: a case table plus a fixture proving the enumerator can emit a row.
# ---------------------------------------------------------------------------
self_test() {
    tmp="$(mktemp -d)"
    trap 'rm -rf "${tmp}"' RETURN
    mkdir -p "${tmp}/scripts"
    printf 'export SOURCED_VAR=1\nPLAIN_IN_LIB=2\n' > "${tmp}/scripts/lib.sh"

    fail=0
    n=0

    # $1 = expectation (fail|pass), $2 = label, $3 = yaml body
    probe() {
        n=$((n + 1))
        printf '%s\n' "$3" > "${tmp}/wf.yml"
        scan_workflow "${tmp}/wf.yml" "${tmp}" > "${tmp}/out.txt" 2>&1
        rc=$?
        if [ "$1" = "fail" ] && [ "${rc}" -eq 0 ]; then
            echo "SELF-TEST FAIL [${2}]: expected a finding, got none"; fail=1
        elif [ "$1" = "pass" ] && [ "${rc}" -ne 0 ]; then
            echo "SELF-TEST FAIL [${2}]: expected clean, got:"; sed 's/^/    /' "${tmp}/out.txt"; fail=1
        fi
    }

    probe_run() {
        probe "$1" "$2" "jobs:
  guard:
    steps:
      - env:
          VERSION: 0.76.1
        run: |
$3"
    }

    # --- must FAIL: the aprender#2627 defect itself, and its neighbours ----
    probe fail "the #2627 defect: mount interpolates a var the job never defines" \
'jobs:
  guard:
    steps:
      - run: |
          docker run -v "/reg/${PR_OR_REF}:/r" img'

    probe fail "bare \$VAR form, no braces" \
'jobs:
  guard:
    steps:
      - run: echo "$PR_OR_REF"'

    probe fail "defined in a DIFFERENT job is not defined here" \
'jobs:
  a:
    env:
      PR_OR_REF: 1
    steps:
      - run: echo "${PR_OR_REF}"
  b:
    steps:
      - run: echo "${PR_OR_REF}"'

    probe fail "assigned in a different job does not carry over" \
'jobs:
  a:
    steps:
      - run: PR_OR_REF=7
  b:
    steps:
      - run: echo "${PR_OR_REF}"'

    probe fail "\${VAR:-default} still needs VAR to exist as a name we know" \
'jobs:
  guard:
    steps:
      - run: echo "${UNKNOWN_THING:-x}"'

    probe_run fail "single quotes inside double quotes still expand shell vars" '          echo "'\''$UNDEF'\''"'
    probe_run fail "apostrophes inside double quotes do not hide an undefined var" '          echo "don'\''t drop $UNDEF, won'\''t skip"'
    probe_run fail "escaped double quote inside double quotes still keeps single quote literal" '          echo "a\"'\''$UNDEF'\''"'
    probe_run fail "undefined var alongside a single-quoted jq filter is still caught" '          jq -e --arg v "$UNDEF_VER" '\''.version.num == $v'\'''
    probe_run fail "undefined var inside command substitution with single-quoted jq filter" '          out="$(jq -r --arg v "$UNDEF_VER" '\''.version.num == $v'\'' f)"'
    probe_run fail "escaped backslash before a variable still expands the variable" '          test "\\$UNDEF" = ok'
    probe_run fail "backslash inside single quotes does not escape the closing quote" '          echo '\''foo\'\'' "$UNDEF"'
    probe_run fail "unquoted heredoc prose with apostrophe still catches undefined var" '          cat <<EOF
          it'\''s fine $UNDEF
          EOF'
    probe_run fail "multi-line single-quoted arg still catches undefined var on closing line" '          jq '\''
            .a
          '\'' --arg v "$UNDEF"'
    probe_run fail "multi-line double-quoted string with apostrophe still catches undefined var" '          echo "first line
          line'\''s $UNDEF"'
    probe_run fail "multi-line command substitution in double quotes catches undefined var" '          out="$(
            jq -r --arg v "$UNDEF_VER" '\''.a == $v'\''
          )"'
    probe_run fail "undefined var after a quoted heredoc closes is still caught" '          cat <<'\''EOF'\''
          literal $NOT_A_VAR
          EOF
          echo "$UNDEF"'
    probe_run fail "quoted herestring does not open a heredoc that hides later undefined vars" '          read -r x <<< '\''abc'\''
          echo "$UNDEF"'
    probe_run fail "second heredoc on the same line is tracked so its apostrophe cannot hide a var" '          cat <<A; cat <<B
          x
          A
          it'\''s
          B
          echo "$UNDEF"'
    probe_run fail "quoted heredoc delimiter with punctuation or digits still closes cleanly" '          cat <<'\''END.SQL'\''
          it'\''s $NOT_A_VAR
          END.SQL
          echo "$UNDEF"'
    probe_run fail "assignment text inside single quotes or comment does not define a shell var" '          echo '\''foo UNDEF_Q=1'\'' # UNDEF_Q=2
          echo "$UNDEF_Q"'
    probe_run fail "unquoted digit-leading heredoc delimiter still catches undefined var" '          cat <<1X
          it'\''s fine $UNDEF
          1X'
    probe_run fail "case pattern paren inside double-quoted command substitution does not hide var" '          echo "$(case a in a) echo "it'\''s $UNDEF" ;; esac)"'
    probe_run fail "heredoc to a plain file does not define its NAME= lines" '          cat > f <<EOF
          NOT_ENV=1
          EOF
          echo "$NOT_ENV"'
    probe fail "inline YAML single-quoted run: is unquoted before shell stripping" "jobs:
  guard:
    steps:
      - run: 'echo \"\$UNDEF\"'"
    probe_run fail "indented delimiter does not close a plain <<EOF heredoc early" '          cat <<EOF
            EOF
          it'\''s
          EOF
          echo "$UNDEF"'
    tab="$(printf '\t')"
    probe_run fail "tab-indented delimiter closes a <<-EOF heredoc" "          cat <<-'EOF'
          ${tab}literal \$NOT_A_VAR
          ${tab}EOF
          echo \"\$UNDEF\""
    probe_run fail "echo NAME= in a different ;-command than the GITHUB_ENV write does not define it" '          echo "DEBUG=1"; echo done >> "$GITHUB_ENV"
          echo "$DEBUG"'
    probe_run fail "echo NAME= before && does not ride on a later GITHUB_ENV write" '          echo "DEBUG=1" && echo done >> "$GITHUB_ENV"
          echo "$DEBUG"'
    probe_run fail "multi-line { } redirected to a plain file does not define its NAME= lines" '          {
            echo '\''NOPE=1'\''
          } > /tmp/x
          echo "$NOPE"'
    probe_run fail "one-line { } redirected to a plain file does not define its NAME= lines" '          { echo '\''NOPE=1'\''; } > /tmp/x
          echo "$NOPE"'
    probe_run fail "inner { } redirected to a file stays undefined inside an outer GITHUB_ENV group" '          { { echo '\''NOPE=1'\''; } > /tmp/x; echo '\''OK_ENV=1'\''; } >> "$GITHUB_ENV"
          echo "$NOPE $OK_ENV"'
    probe_run fail "heredoc inside a { } redirected to a plain file does not define its NAME= lines" '          {
            cat <<EOF
          NOPE=1
          EOF
          } > /tmp/x
          echo "$NOPE"'
    probe_run fail "tee to a plain file does not define NAME= lines" '          echo '\''NO_TEE=1'\'' | tee /tmp/out
          echo "$NO_TEE"'
    probe fail "multi-line inline run: keeps quote state across its continuation lines" \
'jobs:
  guard:
    steps:
      - run: jq '\''
          .a
          '\'' --arg v "$UNDEF"'
    probe_run fail "heredoc body starts after a trailing-backslash continuation line" '          cat <<'\''EOF'\'' \
            | grep "$UNDEF"
          it'\''s
          EOF'
    probe_run fail "backslash-quoted heredoc delimiter still closes, later var caught" '          cat <<\EOF
          it'\''s $NOT_A_VAR
          EOF
          echo "$UNDEF"'
    probe fail "inline YAML double-quoted run: unescapes backslash-quote before shell stripping" \
'jobs:
  guard:
    steps:
      - run: "echo \"'\''\" $UNDEF"'
    probe fail "inline YAML double-quoted run: unescapes double backslash before shell stripping" \
'jobs:
  guard:
    steps:
      - run: "echo \\'\''$UNDEF'\''"'
    probe fail "unterminated inline YAML double-quoted run: falls back to raw shell text" \
'jobs:
  guard:
    steps:
      - run: "echo \"$UNDEF\"'

    # --- must PASS -------------------------------------------------------
    probe pass "job-level env (the fix)" \
'jobs:
  guard:
    env:
      PR_OR_REF: 1
    steps:
      - run: |
          docker run -v "/reg/${PR_OR_REF}:/r" img'

    probe pass "workflow-level env reaches every job" \
'env:
  GLOBAL_THING: 1
jobs:
  guard:
    steps:
      - run: echo "${GLOBAL_THING}"'

    probe pass "step-level env" \
'jobs:
  guard:
    steps:
      - env:
          STEP_THING: 1
        run: echo "${STEP_THING}"'

    probe pass "plain shell assignment" \
'jobs:
  guard:
    steps:
      - run: |
          THING=1
          echo "${THING}"'

    probe pass "assignment inside a case branch (binary-release.yml STRIP=)" \
'jobs:
  guard:
    steps:
      - run: |
          case "$1" in
            a) STRIP=aarch64-linux-musl-strip ;;
            *) STRIP="" ;;
          esac
          echo "$STRIP"'

    probe pass "while IFS= read -r NAME (book-contracts.yml)" \
'jobs:
  guard:
    steps:
      - run: |
          while IFS= read -r line; do
            echo "$line"
          done < f'

    probe pass "for NAME in" \
'jobs:
  guard:
    steps:
      - run: |
          for f in a b; do echo "$f"; done'

    probe pass "export in a sourced library (qwen-story-daily.yml \$APR)" \
'jobs:
  guard:
    steps:
      - run: |
          . scripts/lib.sh
          echo "$SOURCED_VAR $PLAIN_IN_LIB"'

    probe pass "runner-provided GITHUB_* / RUNNER_*" \
'jobs:
  guard:
    steps:
      - run: echo "${GITHUB_WORKSPACE} ${GITHUB_RUN_ID} ${RUNNER_OS}"'

    probe pass "\${{ }} expressions are not shell variables" \
'jobs:
  guard:
    steps:
      - run: echo "${{ github.event.pull_request.number }}"'

    probe pass "pwsh blocks are out of scope (nightly.yml \$archive)" \
'jobs:
  guard:
    steps:
      - shell: pwsh
        run: |
          $archive = "x"
          Write-Host "$archive"'

    probe pass "positional and special parameters" \
'jobs:
  guard:
    steps:
      - run: |
          echo "$1 $? $@ $# $$ $!"'

    probe_run pass "single-quoted jq, command substitution, ANSI-C, escapes, and comments (release.yml)" \
'          jq -e --arg v "$VERSION" '\''.version.num == $v and .version.yanked == false'\''
          out="$(jq -r --arg v "$VERSION" '\''.version.num == $v'\'' f)"
          echo "$out" "\$ESCAPED_IN_DQ" \$ESCAPED_BARE
          printf $'\''literal $NOT_A_VAR\n'\''
          # don'\''t touch $NOT_A_VAR
          echo "ok" # won'\''t expand $ALSO_NOT_A_VAR'
    probe_run pass "multi-line single quotes, quoted/unquoted heredocs, and herestrings" \
'          jq '\''
            .version.num == $v
          '\'' --arg v "$VERSION"
          python3 - <<'\''PY'\''
          # don'\''t treat $NOT_A_VAR as shell
          print("$ALSO_NOT_A_VAR")
          PY
          cat <<EOF
          it'\''s $VERSION and \$LITERAL
          EOF
          read -r x <<< word
          echo "$x $VERSION"
          cat <<'\''END.SQL'\''; cat <<'\''1X'\''
          select $NOT_A_VAR
          END.SQL
          it'\''s $ALSO_NOT_A_VAR
          1X
          echo "$(case a in a) echo '\''$NOT_A_VAR'\'' ;; esac)"'

    probe_run pass "<< inside bare (( )) arithmetic is a shift, not a heredoc" \
'          (( x = 1 << 2 ))
          for ((i = 1 << 0; i < 2; i++)); do :; done
          SHIFTED=1
          echo "$SHIFTED"'
    probe_run pass "GITHUB_ENV writes define names: quoted echo/printf and heredoc" \
'          echo '\''SQ_ENV=bar'\'' >> "$GITHUB_ENV"
          { echo "DQ_ENV=$VERSION"; printf '\''PF_ENV=%s\n'\'' x; } >> "$GITHUB_ENV"
          cat >> "$GITHUB_ENV" <<EOF
          HD_ENV=1
          ML_ENV<<END
          EOF
          echo "$SQ_ENV $DQ_ENV $PF_ENV $HD_ENV $ML_ENV"'
    probe pass "inline YAML double-quoted run: keeps inner single quotes as shell quotes" "jobs:
  guard:
    steps:
      - run: \"echo '\$NOT_A_VAR'\""
    probe pass "inline YAML single-quoted run: '' is one literal quote" "jobs:
  guard:
    steps:
      - run: 'echo ''\$NOT_A_VAR'''"
    probe_run pass "multi-line { } >> GITHUB_ENV defines its echo/printf/heredoc NAME= lines" \
'          {
            echo '\''B_ENV=2'\''
            printf '\''C_ENV=%s\n'\'' x
            cat <<EOF
          HG_ENV=1
          EOF
          } >> "$GITHUB_ENV"
          { { echo '\''IN_ENV=1'\''; }; echo '\''OUT_ENV=1'\''; } >> "$GITHUB_ENV"
          echo "$B_ENV $C_ENV $HG_ENV $IN_ENV $OUT_ENV"'
    probe_run pass "tee and tee -a to GITHUB_ENV define NAME= lines" \
'          echo '\''TEE_ENV=1'\'' | tee -a "$GITHUB_ENV"
          echo '\''TEE2_ENV=1'\'' | tee "$GITHUB_ENV" >/dev/null
          echo "$TEE_ENV $TEE2_ENV"'
    probe_run pass "backslash-quoted heredoc and continuation-deferred heredoc bodies are literal" \
'          cat <<\EOF
          it'\''s $NOT_A_VAR
          EOF
          cat <<'\''EOF'\'' \
            | grep x
          it'\''s $ALSO_NOT_A_VAR
          EOF'
    probe pass "inline YAML double-quoted run: unescapes \\t so a following # is a comment" \
'jobs:
  guard:
    steps:
      - run: "echo x\t# $NOT_A_VAR"'
    probe pass "multi-line inline YAML quoted run: values are unquoted as one scalar" \
"jobs:
  guard:
    steps:
      - run: \"echo '\$NOT_A_VAR'
          done\"
      - run: 'echo ''\$NOT_A_VAR''
          done'"
    probe pass "step env: after an inline run: is the step's env, not shell text" \
'jobs:
  guard:
    steps:
      - run: echo "$LATE_ENV"
        env:
          LATE_ENV: 1'

    # --- the enumerator itself must be able to produce a row --------------
    n=$((n + 1))
    printf '%s\n' 'jobs:
  guard:
    steps:
      - run: echo "${NOPE}"' > "${tmp}/fixture.yml"
    rows="$(scan_workflow "${tmp}/fixture.yml" "${tmp}" | wc -l)"
    if [ "${rows}" -lt 1 ]; then
        echo "SELF-TEST FAIL [enumerator]: fixture produced 0 rows -- the scan is inert"
        fail=1
    fi

    # --- and it must actually be READING the workflow directory -----------
    n=$((n + 1))
    found=0
    for f in "${REPO_ROOT}"/.github/workflows/*.yml; do
        [ -f "${f}" ] && found=$((found + 1))
    done
    if [ "${found}" -lt 1 ]; then
        echo "SELF-TEST FAIL [universe]: no workflows found under .github/workflows/"
        fail=1
    fi

    if [ "${fail}" -ne 0 ]; then
        echo "check_workflow_env_defined.sh: self-test FAILED"
        return 1
    fi
    echo "check_workflow_env_defined.sh: self-test passed (${n} cases, ${found} workflows in scope)"
    return 0
}

main() {
    if [ "${1:-}" = "--self-test" ]; then
        self_test
        return $?
    fi

    scanned=0
    bad=0
    for f in "${REPO_ROOT}"/.github/workflows/*.yml; do
        [ -f "${f}" ] || continue
        scanned=$((scanned + 1))
        scan_workflow "${f}" "${REPO_ROOT}" || bad=$((bad + 1))
    done

    if [ "${scanned}" -eq 0 ]; then
        echo "ERROR: scanned 0 workflows -- an empty scan is not a pass"
        return 1
    fi
    if [ "${bad}" -ne 0 ]; then
        echo ""
        echo "FAIL: ${bad} of ${scanned} workflow(s) interpolate a variable their job does not define."
        echo "An undefined shell variable is the empty string: the step runs, goes green,"
        echo "and silently stops doing what it says. Define it in the job's \`env:\` block."
        return 1
    fi
    echo "OK: ${scanned} workflows -- every run: block interpolates only names its job defines"
    return 0
}

main "$@"
