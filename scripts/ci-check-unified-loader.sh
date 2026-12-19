#!/usr/bin/env bash
# UMD-03: Zero-Python self-testing CI gate enforcing contracts/unified-model-invocation-v1.yaml.
# 1. Static ban on MappedGGUFModel::from_path / OwnedQuantizedModel::from_mapped outside
#    invocation_context.rs (ratcheted via --baseline until UMD-05..07 drain it to 0).
# 2. Verifies every non-foreign Role::Model verb in apr surface --json is ModelInspect/ModelExecute.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMANDS_DIR="crates/apr-cli/src/commands"
BASELINE_FILE="${SCRIPT_DIR}/ci-check-unified-loader.baseline"
SURFACE_JSON=""
SELF_TEST=0

while [ $# -gt 0 ]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --commands-dir) COMMANDS_DIR="$2"; shift 2 ;;
        --baseline) BASELINE_FILE="$2"; shift 2 ;;
        --no-baseline) BASELINE_FILE=""; shift ;;
        --surface-json) SURFACE_JSON="$2"; shift 2 ;;
        *) echo "ERR: unknown argument: $1" >&2; exit 2 ;;
    esac
done

check_loader_ban() {
    local dir="$1"
    local baseline="$2"
    if [ ! -d "$dir" ]; then
        echo "ERR: commands dir not found: $dir" >&2
        return 1
    fi
    local files_list
    files_list="$(find "$dir" -type f -name '*.rs' ! -name '*_tests.rs' ! -name '*tests_*.rs' ! -name 'invocation_context.rs' | sort)"
    if [ -z "$files_list" ]; then
        echo "ERR: anti-vacuity failure: zero Rust files scanned under $dir" >&2
        return 1
    fi
    local hits=""
    local f
    while IFS= read -r f; do
        if awk '
            /^[[:space:]]*\/\// { next }
            /MappedGGUFModel::from_path|OwnedQuantizedModel::from_mapped/ { found=1; exit 0 }
            END { exit(found ? 0 : 1) }
        ' "$f"; then
            hits="${hits}${f}"$'\n'
        fi
    done <<< "$files_list"

    local violations=0
    while IFS= read -r h; do
        [ -z "$h" ] && continue
        if [ -n "$baseline" ] && [ -f "$baseline" ] && grep -Fxq "$h" "$baseline"; then
            continue
        fi
        echo "FAIL: forbidden direct GGUF loader outside invocation_context.rs: $h" >&2
        violations=$((violations + 1))
    done <<< "$hits"

    if [ "$violations" -gt 0 ]; then
        echo "ERR: $violations unbaselined direct GGUF loader file(s) detected" >&2
        return 1
    fi
    return 0
}

check_surface_json() {
    local sfile="$1"
    if [ ! -f "$sfile" ]; then
        echo "ERR: surface JSON not found: $sfile" >&2
        return 1
    fi
    awk '
        BEGIN { cmds=0; bad=0; in_cmd=0; key=""; foreign=0; inv=""; has_model=0 }
        function flush_cmd() {
            if (!in_cmd) return
            cmds++
            if (has_model && !foreign && inv != "ModelInspect" && inv != "ModelExecute") {
                printf("FAIL: surface command \"%s\" has role=model but invocation_class=\"%s\"\n", key, inv) > "/dev/stderr"
                bad++
            }
        }
        /"key"[[:space:]]*:/ {
            flush_cmd()
            in_cmd=1; foreign=0; inv=""; has_model=0
            line=$0; sub(/^.*"key"[[:space:]]*:[[:space:]]*"/, "", line); sub(/".*$/, "", line)
            key=line
        }
        /"foreign"[[:space:]]*:[[:space:]]*true/ { if (in_cmd) foreign=1 }
        /"invocation_class"[[:space:]]*:/ {
            if (in_cmd) {
                line=$0; sub(/^.*"invocation_class"[[:space:]]*:[[:space:]]*"/, "", line); sub(/".*$/, "", line)
                inv=line
            }
        }
        /"role"[[:space:]]*:[[:space:]]*"model"/ { if (in_cmd) has_model=1 }
        END {
            flush_cmd()
            if (cmds == 0) {
                print "ERR: anti-vacuity failure: zero commands parsed from surface JSON" > "/dev/stderr"
                exit 1
            }
            if (bad > 0) {
                printf("ERR: %d Role::Model command(s) misclassified in surface JSON\n", bad) > "/dev/stderr"
                exit 1
            }
        }
    ' "$sfile"
}

run_self_test() {
    local base_tmp="${TMPDIR:-/mnt/nvme-raid0/tmp/noah}"
    mkdir -p "$base_tmp"
    local td
    td="$(mktemp -d "${base_tmp}/umd03-selftest.XXXXXX")"
    if [ -z "$td" ] || [ "$td" = "/" ]; then echo "ERR: bad tempdir" >&2; return 1; fi
    # 1. Anti-vacuity on empty dir must FAIL
    mkdir -p "${td}/empty" "${td}/bad1" "${td}/bad2" "${td}/good"
    if check_loader_ban "${td}/empty" "" >/dev/null 2>&1; then
        rm -rf "${td:?}"; echo "SELF-TEST FAIL: empty dir passed" >&2; return 1
    fi
    # 2. Direct MappedGGUFModel::from_path must FAIL
    printf 'fn load() { let _ = MappedGGUFModel::from_path(p); }\n' > "${td}/bad1/foo.rs"
    if check_loader_ban "${td}/bad1" "" >/dev/null 2>&1; then
        rm -rf "${td:?}"; echo "SELF-TEST FAIL: from_path passed" >&2; return 1
    fi
    # 3. Direct OwnedQuantizedModel::from_mapped must FAIL
    printf 'fn load() { let _ = OwnedQuantizedModel::from_mapped(m); }\n' > "${td}/bad2/bar.rs"
    if check_loader_ban "${td}/bad2" "" >/dev/null 2>&1; then
        rm -rf "${td:?}"; echo "SELF-TEST FAIL: from_mapped passed" >&2; return 1
    fi
    # 4. Clean dir must PASS
    printf '// MappedGGUFModel::from_path comment\nfn ok() {}\n' > "${td}/good/ok.rs"
    check_loader_ban "${td}/good" ""
    # 5. Surface JSON with Role::Model + NoModel must FAIL
    printf '{"commands":[{"key":"x","foreign":false,"invocation_class":"NoModel","args":[{"role":"model"}]}]}\n' > "${td}/bad.json"
    if check_surface_json "${td}/bad.json" >/dev/null 2>&1; then
        rm -rf "${td:?}"; echo "SELF-TEST FAIL: NoModel passed" >&2; return 1
    fi
    # 6. Surface JSON with Role::Model + ModelExecute must PASS
    printf '{"commands":[{"key":"run","foreign":false,"invocation_class":"ModelExecute","args":[{"role":"model"}]}]}\n' > "${td}/good.json"
    check_surface_json "${td}/good.json"
    rm -rf "${td:?}"
    echo "OK: ci-check-unified-loader.sh --self-test passed (6/6 assertions)"
}

if [ "$SELF_TEST" -eq 1 ]; then
    run_self_test
    exit 0
fi

check_loader_ban "$COMMANDS_DIR" "$BASELINE_FILE"
if [ -n "$SURFACE_JSON" ]; then
    check_surface_json "$SURFACE_JSON"
fi
echo "OK: ci-check-unified-loader.sh passed"
