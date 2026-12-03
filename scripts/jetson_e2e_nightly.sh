#!/usr/bin/env bash
# jetson_e2e_nightly.sh: stage 2 of the Jetson showcase e2e (#7816), the command sweep.
#
# Reads the `commands:` list of contracts/apr-cli-commands-v1.yaml and runs each
# registered command once from ci/jetson-e2e/cases.d/<command>.case. One row per
# registered command in <out>/sweep.json:
#
#   measured-green  the case ran, exited with the expected code and its assertion held
#   measured-gap    the case ran and failed (wrong exit, assertion missing, timeout); reason says why
#   not-measured    no case file (or a malformed one, or a fixture missing); reason says why
#
# A gap is NOT a failure. A registered command with no case file shows up as a
# not-measured row, so a new command is visible the night it lands.
#
# Case file (plain key=value lines, no shell evaluation):
#   args=<words>              words split on spaces; {fixture} is replaced by the fixture path
#   fixture=<path>           repo-relative (or absolute) model file
#   exit=<code>              the expected exit code
#   assert=fixed:<text>      stdout+stderr contains <text>
#   assert=regex:<ere>       stdout+stderr matches <ere>
#
# Usage: . scripts/apr_bin.sh || exit 1   (exports $APR, the binary under test)
#        scripts/jetson_e2e_nightly.sh --out <dir> [--timeout <s>]
#          [--registry <yaml>] [--cases <dir>]
#        scripts/jetson_e2e_nightly.sh --self-test
#
# Exit: 0 every registered command has a row · 1 a row is missing or the tooling broke
#       · 2 usage.
#
# Not `set -e`: every status is captured as `cmd; rc=$?`, never read through a pipe (#2336, #2360).
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 2
SELF="$ROOT/scripts/jetson_e2e_nightly.sh"

usage() { printf 'jetson-e2e: %s\n' "$*" >&2; exit 2; }
tool_fail() { printf 'jetson-e2e: TOOLING: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Self-test: planted registry, planted cases, stub apr. Proves the three row
# states and that a planted command with no case file is not-measured.
# ---------------------------------------------------------------------------
# st_cleanup: remove the self-test's temp dir (ST_DIR is set only after mktemp succeeded).
st_cleanup() {
    if [ -n "${ST_DIR:-}" ] && [ -d "$ST_DIR" ] && [ "$ST_DIR" != / ]; then
        rm -rf -- "${ST_DIR:?}"
    fi
}

self_test() {
    local t fails=0 cmd want got
    t=$(mktemp -d) || tool_fail "mktemp failed"
    [ -n "$t" ] && [ -d "$t" ] && [ "$t" != / ] || tool_fail "mktemp gave an unusable dir: '$t'"
    ST_DIR=$t
    trap st_cleanup EXIT
    mkdir -p "$t/cases" || tool_fail "cannot create $t/cases"
    : > "$t/fixture.apr" || tool_fail "cannot create planted fixture"

    cat > "$t/apr" <<'STUB'
#!/usr/bin/env bash
case "$1" in
    --version) echo "apr 0.0.0 (stub)"; exit 0 ;;
    alpha) echo "ALPHA-OK"; exit 0 ;;
    beta) echo "beta printed"; exit 3 ;;
    gamma) echo "gamma printed"; exit 0 ;;
    hang) sleep 30; exit 0 ;;
    *) echo "stub: unknown $1" >&2; exit 1 ;;
esac
STUB
    chmod +x "$t/apr" || tool_fail "cannot chmod stub"

    cat > "$t/registry.yaml" <<'REG'
commands:
  - name: alpha
    category: inspection
  - name: beta
    category: inspection
  - name: gamma
    category: inspection
  - name: hang
    category: inspection
  - name: zeta
    category: inspection
REG
    printf '%s\n' 'args=--json {fixture}' "fixture=$t/fixture.apr" 'exit=0' 'assert=fixed:ALPHA-OK' > "$t/cases/alpha.case"
    printf '%s\n' 'args={fixture}' "fixture=$t/fixture.apr" 'exit=0' 'assert=fixed:ALPHA-OK' > "$t/cases/beta.case"
    printf '%s\n' 'args={fixture}' "fixture=$t/fixture.apr" 'exit=0' 'assert=fixed:NEVER-PRINTED' > "$t/cases/gamma.case"
    printf '%s\n' 'args={fixture}' "fixture=$t/fixture.apr" 'exit=0' 'assert=fixed:x' > "$t/cases/hang.case"

    APR="$t/apr" "$SELF" --out "$t/out" --registry "$t/registry.yaml" --cases "$t/cases" --timeout 1 \
        > "$t/driver.log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "self-test: FAIL driver exited $rc, expected 0"; cat "$t/driver.log"; return 1
    fi
    echo "self-test: driver exit 0 (gaps are not failures)"

    local -A expect=(
        [alpha]=measured-green
        [beta]=measured-gap
        [gamma]=measured-gap
        [hang]=measured-gap
        [zeta]=not-measured
    )
    for cmd in alpha beta gamma hang zeta; do
        want=${expect[$cmd]}
        got=$(jq -r --arg c "$cmd" '.rows[] | select(.command == $c) | .state' "$t/out/sweep.json" 2>/dev/null)
        if [ "$got" = "$want" ]; then
            echo "self-test: $cmd=$got ok"
        else
            echo "self-test: $cmd=${got:-MISSING} want $want FAIL"; fails=$((fails + 1))
        fi
    done

    # Tooling and usage exits.
    APR="$t/apr" "$SELF" --bogus > /dev/null 2>&1; rc=$?
    if [ "$rc" -eq 2 ]; then echo "self-test: usage exit 2 ok"; else echo "self-test: usage exit $rc want 2 FAIL"; fails=$((fails + 1)); fi
    APR="$t/apr" "$SELF" --out "$t/out2" --registry "$t/absent.yaml" --cases "$t/cases" > /dev/null 2>&1; rc=$?
    if [ "$rc" -eq 1 ]; then echo "self-test: missing registry exit 1 ok"; else echo "self-test: missing registry exit $rc want 1 FAIL"; fails=$((fails + 1)); fi

    if [ "$fails" -eq 0 ]; then echo "self-test: PASS"; return 0; fi
    echo "self-test: FAIL $fails check(s)"; return 1
}

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# cf_get KEY FILE: print the value of KEY= in FILE; status 1 when absent.
cf_get() {
    local key=$1 file=$2 line
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            "$key="*) printf '%s' "${line#"$key="}"; return 0 ;;
        esac
    done < "$file"
    return 1
}

# row_json COMMAND STATE REASON [RC]: one sweep row as a JSON object.
row_json() {
    jq -nc --arg c "$1" --arg s "$2" --arg r "$3" --arg rc "${4:-}" \
        '{command: $c, state: $s, reason: (if $r == "" then null else $r end),
          rc: (if $rc == "" then null else ($rc | tonumber) end)}'
}

# run_case NAME CASEFILE: one row on stdout. Status 1 only on a tooling fault.
run_case() {
    local name=$1 cf=$2 args_s fixture exp_rc assert fx out rc all
    local -a words=() argv=()
    local w
    args_s=$(cf_get args "$cf") || { row_json "$name" not-measured "malformed case: no args"; return 0; }
    fixture=$(cf_get fixture "$cf") || { row_json "$name" not-measured "malformed case: no fixture"; return 0; }
    exp_rc=$(cf_get exit "$cf") || { row_json "$name" not-measured "malformed case: no exit"; return 0; }
    assert=$(cf_get assert "$cf") || { row_json "$name" not-measured "malformed case: no assert"; return 0; }
    case "$exp_rc" in '' | *[!0-9]*) row_json "$name" not-measured "malformed case: exit '$exp_rc'"; return 0 ;; esac
    case "$assert" in
        fixed:* | regex:*) ;;
        *) row_json "$name" not-measured "malformed case: assert must be fixed: or regex:"; return 0 ;;
    esac

    case "$fixture" in /*) fx=$fixture ;; *) fx="$ROOT/$fixture" ;; esac
    [ -f "$fx" ] || { row_json "$name" not-measured "fixture missing: $fixture"; return 0; }

    read -r -a words <<< "$args_s"
    for w in ${words[@]+"${words[@]}"}; do
        [ "$w" = "{fixture}" ] && w=$fx
        argv+=("$w")
    done

    out="$OUT/cases/$name"
    mkdir -p "$out" || tool_fail "cannot create $out"
    timeout --kill-after=5 "$TMO" "$APR" "$name" ${argv[@]+"${argv[@]}"} > "$out/stdout" 2> "$out/stderr"
    rc=$?
    cat "$out/stdout" "$out/stderr" > "$out/all" || tool_fail "cannot write $out/all"

    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        row_json "$name" measured-gap "timeout after ${TMO}s" "$rc"; return 0
    fi
    if [ "$rc" -ne "$exp_rc" ]; then
        row_json "$name" measured-gap "exit $rc, expected $exp_rc" "$rc"; return 0
    fi
    case "$assert" in
        fixed:*)
            grep -F -q -- "${assert#fixed:}" "$out/all"; rc=$? ;;
        regex:*)
            grep -E -q -- "${assert#regex:}" "$out/all"; rc=$? ;;
    esac
    if [ "$rc" -ne 0 ]; then
        row_json "$name" measured-gap "assertion not found: $assert" "$exp_rc"; return 0
    fi
    row_json "$name" measured-green "" "$exp_rc"
}

main() {
    local out="" reg="$ROOT/contracts/apr-cli-commands-v1.yaml" cases="$ROOT/ci/jetson-e2e/cases.d"
    local names name cf rows ver n_reg n_rows
    TMO=120
    while [ $# -gt 0 ]; do
        case "$1" in
            --out) out=${2:-}; shift 2 || usage "--out needs a value" ;;
            --registry) reg=${2:-}; shift 2 || usage "--registry needs a value" ;;
            --cases) cases=${2:-}; shift 2 || usage "--cases needs a value" ;;
            --timeout)
                TMO=${2:-}; shift 2 || usage "--timeout needs a value"
                case "$TMO" in '' | *[!0-9]* | 0) usage "--timeout must be a positive number of seconds" ;; esac ;;
            --self-test) self_test; exit $? ;;
            *) usage "unknown argument: $1" ;;
        esac
    done
    [ -n "$out" ] || usage "--out is required"
    case "$out" in *..*) usage "--out must not contain '..'" ;; esac

    [ -n "${APR:-}" ] && [ -x "$APR" ] || tool_fail "APR unset or not executable; the caller must . scripts/apr_bin.sh"
    [ -f "$reg" ] || tool_fail "no registry: $reg"
    [ -d "$cases" ] || tool_fail "no cases dir: $cases"
    command -v jq >/dev/null 2>&1 || tool_fail "missing tool: jq"
    command -v yq >/dev/null 2>&1 || tool_fail "missing tool: yq"

    mkdir -p "$out" || tool_fail "cannot create $out"
    OUT=$out
    rows="$OUT/.rows.jsonl"
    : > "$rows" || tool_fail "cannot write $rows"

    names=$(yq -r '.commands[].name' "$reg") || tool_fail "cannot parse the commands list of $reg"
    ver=$("$APR" --version 2>/dev/null) || tool_fail "$APR --version failed"

    while IFS= read -r name; do
        [ -n "$name" ] || continue
        cf="$cases/$name.case"
        if [ -f "$cf" ]; then
            run_case "$name" "$cf" >> "$rows" || tool_fail "run_case broke on $name"
        else
            row_json "$name" not-measured "no case file" >> "$rows" || tool_fail "cannot append row for $name"
        fi
    done <<< "$names"

    n_reg=$(printf '%s\n' "$names" | grep -c .) || tool_fail "cannot count registry"
    n_rows=$(jq -s 'map(.command) | unique | length' "$rows") || tool_fail "cannot count rows"
    [ "$n_rows" -eq "$n_reg" ] || tool_fail "row count $n_rows != registered $n_reg"

    jq -s --arg ver "$ver" --argjson reg "$n_reg" '{
        schema: "jetson-e2e-sweep-v1",
        apr: $ver,
        registered: $reg,
        measured_green: (map(select(.state == "measured-green")) | length),
        measured_gap: (map(select(.state == "measured-gap")) | length),
        not_measured: (map(select(.state == "not-measured")) | length),
        rows: .
    }' "$rows" > "$OUT/sweep.json" || tool_fail "cannot write $OUT/sweep.json"
    rm -f "$rows"
    jq -r '"sweep: \(.registered) registered: \(.measured_green) green, \(.measured_gap) gap, \(.not_measured) not-measured"' "$OUT/sweep.json"
    exit 0
}

if [ "${1:-}" = "--self-test" ]; then
    self_test; exit $?
fi
main "$@"
