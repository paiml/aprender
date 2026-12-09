#!/usr/bin/env bash
# HF-DAILY-001 v3 preflight gate:
#   (a) scripts/llama_pin.toml freshness + 14-day pre-expiry warning (COMPARATOR_STALE on <0)
#   (b) owner-protected evidence/hf-daily/{gate-config,licence-allowlist}.yaml and
#       contracts/hf-daily-publish-v1.yaml exist and are non-empty (anti-vacuity >= 3)
#   (c) free disk >= 20% on repo filesystem (HF-DAILY-001 line 71 intake floor)
#   (d) credential separation: producer mode refuses if HF_PUBLIC_GATE_TOKEN is set
#
# Pure bash + coreutils (zero Python). Supports mandatory --self-test.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

die() {
    printf 'FAIL  %s\n' "$1" >&2
    exit 1
}

warn() {
    printf 'WARN  %s\n' "$1" >&2
}

ok() {
    printf 'ok    %s\n' "$1"
}

is_ymd() {
    case "$1" in
        [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]) return 0 ;;
        *) return 1 ;;
    esac
}

is_uint() {
    case "$1" in
        ''|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

# Trim leading and trailing spaces/tabs using pure POSIX parameter expansion.
TRIMMED_VAL=""
trim_ws() {
    local s="$1"
    while :; do
        case "$s" in
            ' '*|'	'*) s="${s#?}" ;;
            *) break ;;
        esac
    done
    while :; do
        case "$s" in
            *' '|*'	') s="${s%?}" ;;
            *) break ;;
        esac
    done
    TRIMMED_VAL="$s"
}

# Extract a quoted TOML string value for `key` from `file` into global `EXTRACTED_VAL`.
# Pure bash (zero Python, zero awk/sed, zero command substitution inside loops).
EXTRACTED_VAL=""
read_toml_string_key() {
    local file="$1"
    local wanted_key="$2"
    local line key rest val
    EXTRACTED_VAL=""

    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            '#'*|'') continue ;;
        esac
        case "$line" in
            *=*)
                key="${line%%=*}"
                rest="${line#*=}"
                trim_ws "$key"
                key="$TRIMMED_VAL"
                if [ "$key" = "$wanted_key" ]; then
                    trim_ws "$rest"
                    rest="$TRIMMED_VAL"
                    case "$rest" in
                        '"'*)
                            val="${rest#\"}"
                            val="${val%%\"*}"
                            EXTRACTED_VAL="$val"
                            return 0
                            ;;
                    esac
                fi
                ;;
        esac
    done < "$file"
    return 1
}

check_llama_pin_freshness() {
    local repo_root="$1"
    local today_ymd="$2"
    local warn_days="$3"
    local pin_file="${repo_root}/scripts/llama_pin.toml"
    local build_commit pin_expiry today_epoch expiry_epoch days_left expired_days

    if [ ! -s "$pin_file" ]; then
        die "COMPARATOR_PIN_MISSING: ${pin_file} does not exist or is empty"
    fi
    if ! is_ymd "$today_ymd"; then
        die "INVALID_DATE: --today '${today_ymd}' must be YYYY-MM-DD"
    fi
    if ! is_uint "$warn_days"; then
        die "INVALID_THRESHOLD: --warn-pin-days '${warn_days}' must be unsigned integer"
    fi

    if ! read_toml_string_key "$pin_file" "build_commit" || [ -z "$EXTRACTED_VAL" ]; then
        die "COMPARATOR_PIN_MALFORMED: missing build_commit in ${pin_file}"
    fi
    build_commit="$EXTRACTED_VAL"

    if ! read_toml_string_key "$pin_file" "pin_expiry" || [ -z "$EXTRACTED_VAL" ]; then
        die "COMPARATOR_PIN_MALFORMED: missing pin_expiry in ${pin_file}"
    fi
    pin_expiry="$EXTRACTED_VAL"

    if ! is_ymd "$pin_expiry"; then
        die "COMPARATOR_PIN_MALFORMED: pin_expiry '${pin_expiry}' is not YYYY-MM-DD"
    fi

    today_epoch="$(date -u -d "${today_ymd} 00:00:00" +%s 2>/dev/null || true)"
    expiry_epoch="$(date -u -d "${pin_expiry} 00:00:00" +%s 2>/dev/null || true)"
    if [ -z "$today_epoch" ] || [ -z "$expiry_epoch" ]; then
        die "COMPARATOR_PIN_DATE_ERROR: unable to parse today='${today_ymd}' or pin_expiry='${pin_expiry}'"
    fi

    days_left=$(( (expiry_epoch - today_epoch) / 86400 ))
    if (( days_left < 0 )); then
        expired_days=$(( -days_left ))
        die "COMPARATOR_STALE: build_commit=${build_commit} expired ${expired_days} day(s) ago (pin_expiry=${pin_expiry}, today=${today_ymd})"
    fi

    if (( days_left <= warn_days )); then
        warn "COMPARATOR_EXPIRING_SOON: build_commit=${build_commit} expires in ${days_left} day(s) (pin_expiry=${pin_expiry}; warn threshold=${warn_days}d)"
    fi
    ok "comparator pin build_commit=${build_commit} pin_expiry=${pin_expiry} (${days_left}d remaining at ${today_ymd})"
}

check_required_configs() {
    local repo_root="$1"
    local checked=0
    local rel full

    for rel in \
        "evidence/hf-daily/gate-config.yaml" \
        "evidence/hf-daily/licence-allowlist.yaml" \
        "contracts/hf-daily-publish-v1.yaml"
    do
        full="${repo_root}/${rel}"
        if [ ! -f "$full" ]; then
            die "CONFIG_MISSING: required file '${rel}' not found under '${repo_root}'"
        fi
        if [ ! -s "$full" ]; then
            die "CONFIG_EMPTY: required file '${rel}' is zero bytes"
        fi
        checked=$(( checked + 1 ))
    done

    if (( checked < 3 )); then
        die "ANTI_VACUITY: expected at least 3 config/contract files, checked ${checked}"
    fi
    ok "owner-protected configs & contract present and non-empty (${checked}/3)"
}

DISK_FREE_PCT=""
measure_disk_free_pct() {
    local target_dir="$1"
    local header="" data="" line=""
    local fs="" blocks="" used="" avail="" cap="" mount="" total=0

    while IFS= read -r line; do
        if [ -z "$header" ]; then
            header="$line"
        else
            data="$line"
            break
        fi
    done < <(df -Pk "$target_dir")

    if [ -z "$data" ]; then
        die "DISK_CHECK_ERROR: could not parse df -Pk output for '${target_dir}'"
    fi

    read -r fs blocks used avail cap mount <<< "$data"
    : "${fs}" "${blocks}" "${cap}" "${mount}"
    if ! is_uint "$used" || ! is_uint "$avail"; then
        die "DISK_CHECK_ERROR: non-numeric df columns used='${used}' avail='${avail}'"
    fi
    total=$(( used + avail ))
    if (( total <= 0 )); then
        die "DISK_CHECK_ERROR: zero filesystem capacity for '${target_dir}'"
    fi
    DISK_FREE_PCT="$(( avail * 100 / total ))"
}

check_disk_headroom() {
    local repo_root="$1"
    local min_free_pct="$2"
    local override_pct="$3"
    local free_pct=""

    if ! is_uint "$min_free_pct"; then
        die "INVALID_THRESHOLD: --min-disk-free-pct '${min_free_pct}' must be unsigned integer"
    fi

    if [ -n "$override_pct" ]; then
        if ! is_uint "$override_pct"; then
            die "INVALID_OVERRIDE: --test-disk-free-pct '${override_pct}' must be unsigned integer"
        fi
        free_pct="$override_pct"
    else
        measure_disk_free_pct "$repo_root"
        free_pct="$DISK_FREE_PCT"
    fi

    if (( free_pct < min_free_pct )); then
        die "DISK_BELOW_FLOOR: free disk ${free_pct}% < minimum ${min_free_pct}% (HF-DAILY-001 stops intake below 20%)"
    fi
    ok "disk headroom ${free_pct}% free (>= ${min_free_pct}% floor)"
}

check_credential_separation() {
    local mode="$1"
    local pub_env_val="${HF_PUBLIC_GATE_TOKEN:-}"

    case "$mode" in
        producer)
            if [ -n "$pub_env_val" ]; then
                die "CREDENTIAL_LEAK: HF_PUBLIC_GATE_TOKEN is set in producer mode; public write tokens are restricted to the hf-daily-gate environment"
            fi
            ok "credential separation (producer mode: HF_PUBLIC_GATE_TOKEN absent)"
            ;;
        gate)
            if [ -z "$pub_env_val" ]; then
                warn "HF_PUBLIC_GATE_TOKEN unset in gate mode (dry-run verification only; public promotion requires protected hf-daily-gate environment)"
            else
                ok "credential separation (gate mode: protected HF_PUBLIC_GATE_TOKEN present)"
            fi
            ;;
        *)
            die "INVALID_MODE: --mode '${mode}' must be 'producer' or 'gate'"
            ;;
    esac
}

run_preflight() {
    local mode="$1"
    local repo_root="$2"
    local today_ymd="$3"
    local min_disk_free_pct="$4"
    local warn_pin_days="$5"
    local disk_override="$6"
    local disk_path="$7"

    check_llama_pin_freshness "$repo_root" "$today_ymd" "$warn_pin_days"
    check_required_configs "$repo_root"
    check_disk_headroom "$disk_path" "$min_disk_free_pct" "$disk_override"
    check_credential_separation "$mode"
    printf 'PASS  hf-daily-preflight (%s mode)\n' "$mode"
}

seed_fixture_repo() {
    local root="$1"
    local pin_expiry="$2"
    mkdir -p "${root}/scripts" "${root}/evidence/hf-daily" "${root}/contracts"
    printf 'build_commit = "dee778bd0"\npinned_on = "2026-12-09"\npin_expiry = "%s"\n' \
        "$pin_expiry" > "${root}/scripts/llama_pin.toml"
    printf 'version: 1\n' > "${root}/evidence/hf-daily/gate-config.yaml"
    printf 'allowed_licences:\n  - spdx: "Apache-2.0"\n' > "${root}/evidence/hf-daily/licence-allowlist.yaml"
    printf 'metadata:\n  version: "1.0.0"\n' > "${root}/contracts/hf-daily-publish-v1.yaml"
}

SELF_TEST_TMP=""
cleanup_self_test() {
    if [ -n "$SELF_TEST_TMP" ] && [ -d "$SELF_TEST_TMP" ]; then
        rm -rf "${SELF_TEST_TMP:?}"
    fi
}

run_case_capture() {
    local out_file="$1"
    shift
    local rc=0
    "$@" >"$out_file" 2>&1 || rc=$?
    return "$rc"
}

assert_case_passes() {
    local label="$1"
    local out_file="$2"
    shift 2
    local rc=0
    run_case_capture "$out_file" "$@" || rc=$?
    if (( rc != 0 )); then
        printf 'SELF-TEST FAIL [%s]: expected rc=0, got rc=%d\n' "$label" "$rc" >&2
        while IFS= read -r err_line; do
            printf '  %s\n' "$err_line" >&2
        done < "$out_file"
        exit 1
    fi
    ok "self-test: ${label}"
}

assert_case_fails_with() {
    local label="$1"
    local needle="$2"
    local out_file="$3"
    shift 3
    local rc=0
    local found=0
    local line=""
    run_case_capture "$out_file" "$@" || rc=$?
    if (( rc == 0 )); then
        printf 'SELF-TEST FAIL [%s]: expected non-zero exit, got rc=0\n' "$label" >&2
        exit 1
    fi
    while IFS= read -r line; do
        case "$line" in
            *"$needle"*) found=1 ;;
        esac
    done < "$out_file"
    if (( found == 0 )); then
        printf 'SELF-TEST FAIL [%s]: expected output containing "%s"\n' "$label" "$needle" >&2
        exit 1
    fi
    ok "self-test: ${label} (refused with ${needle})"
}

assert_case_warns_with() {
    local label="$1"
    local needle="$2"
    local out_file="$3"
    shift 3
    local rc=0
    local found=0
    local line=""
    run_case_capture "$out_file" "$@" || rc=$?
    if (( rc != 0 )); then
        printf 'SELF-TEST FAIL [%s]: expected rc=0 with warning, got rc=%d\n' "$label" "$rc" >&2
        exit 1
    fi
    while IFS= read -r line; do
        case "$line" in
            *"$needle"*) found=1 ;;
        esac
    done < "$out_file"
    if (( found == 0 )); then
        printf 'SELF-TEST FAIL [%s]: missing expected warning "%s"\n' "$label" "$needle" >&2
        exit 1
    fi
    ok "self-test: ${label}"
}

run_with_exported_gate_var() {
    local val="$1"
    shift
    (
        export HF_PUBLIC_GATE_TOKEN="$val"
        "$@"
    )
}

run_without_gate_var() {
    (
        unset HF_PUBLIC_GATE_TOKEN
        "$@"
    )
}

run_self_test() {
    local self_script="$1"
    local synthetic_val="selftest-placeholder-value"

    SELF_TEST_TMP="$(mktemp -d)"
    trap cleanup_self_test EXIT

    local cap="${SELF_TEST_TMP}/capture.log"

    # 1. Healthy fixture -> PASS
    local good_repo="${SELF_TEST_TMP}/good"
    seed_fixture_repo "$good_repo" "2027-03-09"
    assert_case_passes "healthy producer fixture" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$good_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 2. Expiring-soon pin (<= 14 days) -> PASS with COMPARATOR_EXPIRING_SOON warning
    local warn_repo="${SELF_TEST_TMP}/warn"
    seed_fixture_repo "$warn_repo" "2026-12-20"
    assert_case_warns_with "14-day pre-expiry warning emitted" "COMPARATOR_EXPIRING_SOON" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$warn_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 3. Expired pin -> FAIL (COMPARATOR_STALE)
    local stale_repo="${SELF_TEST_TMP}/stale"
    seed_fixture_repo "$stale_repo" "2026-12-01"
    assert_case_fails_with "expired comparator pin refused" "COMPARATOR_STALE" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$stale_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 4. Missing config -> FAIL (CONFIG_MISSING)
    local missing_repo="${SELF_TEST_TMP}/missing"
    seed_fixture_repo "$missing_repo" "2027-03-09"
    rm -f "${missing_repo}/evidence/hf-daily/licence-allowlist.yaml"
    assert_case_fails_with "missing allowlist refused" "CONFIG_MISSING" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$missing_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 5. Empty contract file -> FAIL (CONFIG_EMPTY / anti-vacuity)
    local empty_repo="${SELF_TEST_TMP}/empty"
    seed_fixture_repo "$empty_repo" "2027-03-09"
    : > "${empty_repo}/contracts/hf-daily-publish-v1.yaml"
    assert_case_fails_with "empty contract refused (anti-vacuity)" "CONFIG_EMPTY" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$empty_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 6. Disk below 20% floor -> FAIL (DISK_BELOW_FLOOR)
    assert_case_fails_with "disk < 20% refused" "DISK_BELOW_FLOOR" "$cap" \
        run_without_gate_var bash "$self_script" \
        --mode producer --repo-root "$good_repo" --today 2026-12-09 --test-disk-free-pct 19

    # 7. Public gate credential leaked in producer mode -> FAIL (CREDENTIAL_LEAK)
    assert_case_fails_with "leaked HF_PUBLIC_GATE_TOKEN in producer mode refused" "CREDENTIAL_LEAK" "$cap" \
        run_with_exported_gate_var "$synthetic_val" bash "$self_script" \
        --mode producer --repo-root "$good_repo" --today 2026-12-09 --test-disk-free-pct 50

    # 8. Gate mode with protected credential -> PASS
    assert_case_passes "gate mode with protected credential" "$cap" \
        run_with_exported_gate_var "$synthetic_val" bash "$self_script" \
        --mode gate --repo-root "$good_repo" --today 2026-12-09 --test-disk-free-pct 50

    printf 'SELF-TEST PASSED (8/8 assertions)\n'
}

main() {
    local mode="producer"
    local repo_root="$DEFAULT_REPO_ROOT"
    local disk_path=""
    local today_ymd=""
    local min_disk_free_pct="20"
    local warn_pin_days="14"
    local disk_override=""
    local self_test="0"

    while (( $# > 0 )); do
        case "$1" in
            --self-test)
                self_test="1"
                shift
                ;;
            --mode)
                if (( $# < 2 )); then
                    die "missing value for --mode"
                fi
                mode="$2"
                shift 2
                ;;
            --repo-root)
                if (( $# < 2 )); then
                    die "missing value for --repo-root"
                fi
                repo_root="$2"
                shift 2
                ;;
            --disk-path)
                if (( $# < 2 )); then
                    die "missing value for --disk-path"
                fi
                disk_path="$2"
                shift 2
                ;;
            --today)
                if (( $# < 2 )); then
                    die "missing value for --today"
                fi
                today_ymd="$2"
                shift 2
                ;;
            --min-disk-free-pct)
                if (( $# < 2 )); then
                    die "missing value for --min-disk-free-pct"
                fi
                min_disk_free_pct="$2"
                shift 2
                ;;
            --warn-pin-days)
                if (( $# < 2 )); then
                    die "missing value for --warn-pin-days"
                fi
                warn_pin_days="$2"
                shift 2
                ;;
            --test-disk-free-pct)
                if (( $# < 2 )); then
                    die "missing value for --test-disk-free-pct"
                fi
                disk_override="$2"
                shift 2
                ;;
            -h|--help)
                printf 'Usage: %s [--self-test] [--mode producer|gate] [--repo-root DIR] [--today YYYY-MM-DD] [--min-disk-free-pct N] [--warn-pin-days N]\n' "$0"
                exit 0
                ;;
            *)
                die "unknown argument: $1"
                ;;
        esac
    done

    if [ "$self_test" = "1" ]; then
        run_self_test "${BASH_SOURCE[0]}"
        exit 0
    fi

    if [ -z "$today_ymd" ]; then
        today_ymd="$(date -u +%Y-%m-%d)"
    fi
    if [ -z "$disk_path" ]; then
        disk_path="$repo_root"
    fi

    run_preflight "$mode" "$repo_root" "$today_ymd" "$min_disk_free_pct" "$warn_pin_days" "$disk_override" "$disk_path"
}

main "$@"
