#!/usr/bin/env bash
# UMD-03: Zero-Python self-testing CI gate enforcing contracts/unified-model-invocation-v1.yaml.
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

count_direct_loaders() {
    awk '
        /^[[:space:]]*\/\// { next }
        /MappedGGUFModel[[:space:]]+as[[:space:]]+[A-Za-z0-9_]+/ {
            s=$0; sub(/^.*MappedGGUFModel[[:space:]]+as[[:space:]]+/, "", s); sub(/[^A-Za-z0-9_].*$/, "", s); mp[s]=1
        }
        /OwnedQuantizedModel[[:space:]]+as[[:space:]]+[A-Za-z0-9_]+/ {
            s=$0; sub(/^.*OwnedQuantizedModel[[:space:]]+as[[:space:]]+/, "", s); sub(/[^A-Za-z0-9_].*$/, "", s); om[s]=1
        }
        {
            hit=0
            if ($0 ~ /(MappedGGUFModel>?::from_path|OwnedQuantizedModel>?::from_mapped)/) hit=1
            for (a in mp) if ($0 ~ (a ">?::from_path")) hit=1
            for (a in om) if ($0 ~ (a ">?::from_mapped")) hit=1
            if (hit) n++
        }
        END { print n+0 }
    ' "$1"
}

check_loader_ban() {
    local dir="$1" baseline="$2"
    if [ ! -d "$dir" ]; then echo "ERR: commands dir not found: $dir" >&2; return 1; fi
    local files_list
    files_list="$(find "$dir" -type f -name '*.rs' ! -name '*_tests.rs' ! -name '*_test.rs' ! -name 'invocation_context.rs' | sort)"
    if [ -z "$files_list" ]; then echo "ERR: anti-vacuity: zero files under $dir" >&2; return 1; fi
    local violations=0 f cnt allowed
    while IFS= read -r f; do
        cnt="$(count_direct_loaders "$f")"
        [ "$cnt" -eq 0 ] && continue
        allowed=0
        if [ -n "$baseline" ] && [ -f "$baseline" ]; then
            allowed="$(awk -v p="$f" '$2 == p { print $1; exit }' "$baseline")"
            allowed="${allowed:-0}"
        fi
        if [ "$cnt" -gt "$allowed" ]; then
            echo "FAIL: $f has $cnt direct GGUF loader call(s) (baseline allows $allowed)" >&2
            violations=$((violations + 1))
        fi
    done <<< "$files_list"
    if [ "$violations" -gt 0 ]; then
        echo "ERR: $violations file(s) exceed direct GGUF loader baseline" >&2
        return 1
    fi
    return 0
}

check_surface_json() {
    local sfile="$1"
    if [ ! -f "$sfile" ]; then echo "ERR: surface JSON not found: $sfile" >&2; return 1; fi
    tr '{},' '\n\n\n' < "$sfile" | awk '
        BEGIN { cmds=0; bad=0; in_cmd=0; key=""; foreign=0; inv=""; has_model=0 }
        function flush_cmd() {
            if (!in_cmd) return
            cmds++
            if (has_model && !foreign && inv != "ModelInspect" && inv != "ModelExecute") {
                printf("FAIL: surface \"%s\" has role=model but invocation_class=\"%s\"\n", key, inv) > "/dev/stderr"
                bad++
            }
        }
        /"key"[[:space:]]*:/ {
            flush_cmd(); in_cmd=1; foreign=0; inv=""; has_model=0
            s=$0; sub(/^.*"key"[[:space:]]*:[[:space:]]*"/, "", s); sub(/".*$/, "", s); key=s
        }
        /"foreign"[[:space:]]*:[[:space:]]*true/ { if (in_cmd) foreign=1 }
        /"invocation_class"[[:space:]]*:/ {
            if (in_cmd) { s=$0; sub(/^.*"invocation_class"[[:space:]]*:[[:space:]]*"/, "", s); sub(/".*$/, "", s); inv=s }
        }
        /"role"[[:space:]]*:[[:space:]]*"model"/ { if (in_cmd) has_model=1 }
        END {
            flush_cmd()
            if (cmds == 0) { print "ERR: anti-vacuity: zero commands in surface JSON" > "/dev/stderr"; exit 1 }
            if (bad > 0) { printf("ERR: %d Role::Model command(s) misclassified\n", bad) > "/dev/stderr"; exit 1 }
        }
    '
}

run_self_test() {
    local base_tmp="${TMPDIR:-/mnt/nvme-raid0/tmp/noah}"
    mkdir -p "$base_tmp"
    local td
    td="$(mktemp -d "${base_tmp}/umd03-selftest.XXXXXX")"
    if [ -z "$td" ] || [ "$td" = "/" ]; then echo "ERR: bad tempdir" >&2; return 1; fi
    mkdir -p "${td}/empty" "${td}/bad1" "${td}/bad2" "${td}/alias" "${td}/ufcs" "${td}/ratchet" "${td}/good"
    # 1. Anti-vacuity
    if check_loader_ban "${td}/empty" "" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 2. Direct from_path & prod file containing *tests_*
    printf 'fn f() { let _ = MappedGGUFModel::from_path(p); }\n' > "${td}/bad1/perf_tests_loader.rs"
    if check_loader_ban "${td}/bad1" "" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 3. Direct from_mapped
    printf 'fn f() { let _ = OwnedQuantizedModel::from_mapped(m); }\n' > "${td}/bad2/bar.rs"
    if check_loader_ban "${td}/bad2" "" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 4. Import alias bypass must FAIL
    printf 'use realizar::gguf::MappedGGUFModel as Mg;\nfn f() { let _ = Mg::from_path(p); }\n' > "${td}/alias/a.rs"
    if check_loader_ban "${td}/alias" "" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 5. UFCS <MappedGGUFModel>::from_path must FAIL
    printf 'fn f() { let _ = <MappedGGUFModel>::from_path(p); }\n' > "${td}/ufcs/u.rs"
    if check_loader_ban "${td}/ufcs" "" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 6. Per-occurrence baseline ratchet: 2 calls > baseline 1 must FAIL
    printf 'fn a() { MappedGGUFModel::from_path(p); }\nfn b() { MappedGGUFModel::from_path(q); }\n' > "${td}/ratchet/c.rs"
    printf '1 %s/ratchet/c.rs\n' "$td" > "${td}/ratchet.base"
    if check_loader_ban "${td}/ratchet" "${td}/ratchet.base" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 7. Clean dir must PASS
    printf '// MappedGGUFModel::from_path comment\nfn ok() {}\n' > "${td}/good/ok.rs"
    check_loader_ban "${td}/good" ""
    # 8. One-line multi-command surface JSON with first cmd NoModel+model must FAIL
    printf '{"commands":[{"key":"a","foreign":false,"invocation_class":"NoModel","args":[{"role":"model"}]},{"key":"b","foreign":false,"invocation_class":"ModelExecute","args":[]}]}\n' > "${td}/bad.json"
    if check_surface_json "${td}/bad.json" >/dev/null 2>&1; then rm -rf "${td:?}"; return 1; fi
    # 9. Valid surface JSON must PASS
    printf '{"commands":[{"key":"run","foreign":false,"invocation_class":"ModelExecute","args":[{"role":"model"}]}]}\n' > "${td}/good.json"
    check_surface_json "${td}/good.json"
    rm -rf "${td:?}"
    echo "OK: ci-check-unified-loader.sh --self-test passed (9/9 assertions)"
}

if [ "$SELF_TEST" -eq 1 ]; then run_self_test; exit 0; fi
check_loader_ban "$COMMANDS_DIR" "$BASELINE_FILE"
if [ -f "crates/apr-cli/src/surface.rs" ] && grep -q 'apr-cli-surface/v1.2' crates/apr-cli/src/surface.rs; then
    grep -q 'classify_surface_command' crates/apr-cli/src/surface.rs || {
        echo "FAIL: surface.rs v1.2 missing classify_surface_command wiring" >&2; exit 1
    }
fi
if [ -n "$SURFACE_JSON" ]; then check_surface_json "$SURFACE_JSON"; fi
echo "OK: ci-check-unified-loader.sh passed"
