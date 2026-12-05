#!/usr/bin/env bash
# Reproducible WASM build recipe & gzipped size-budget gate for aprender-simulate-webgl.
#
# Usage:
#   build_wasm.sh [--out-dir DIR] [--budget BYTES]
#   build_wasm.sh --self-test
#
# Environment overrides:
#   OUT_DIR       Output directory (default: crates/aprender-simulate-webgl/dist)
#   BUDGET_BYTES  Max total gzip -9n bytes for sim_web.js + sim_web_bg.wasm + sim_boot.js (default: 65000)
#   SIM_BOOT_BIN  Optional prebuilt sim_boot binary path

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd -- "${CRATE_DIR}/../.." && pwd)"

DEFAULT_BUDGET_BYTES=65000
DEFAULT_OUT_DIR="${CRATE_DIR}/dist"
OUT_DIR_ENV="${OUT_DIR:-}"
BUDGET_BYTES_ENV="${BUDGET_BYTES:-}"
SIM_BOOT_BIN_ENV="${SIM_BOOT_BIN:-}"
CARGO_TARGET_DIR_ENV="${CARGO_TARGET_DIR:-}"

SELF_TEST_TMP_DIR=""

fail() {
    printf 'error: %s\n' "$1" >&2
    return 1
}

require_tool() {
    local tool="$1"
    if ! command -v "${tool}" >/dev/null 2>&1; then
        fail "required tool not found on PATH: ${tool}"
    fi
}

file_bytes() {
    local path="$1"
    wc -c < "${path}" | awk '{print $1}'
}

gzip_bytes() {
    local path="$1"
    gzip -9n -c "${path}" | wc -c | awk '{print $1}'
}

file_sha256() {
    local path="$1"
    sha256sum "${path}" | awk '{print $1}'
}

verify_one_file() {
    local dir="$1"
    local name="$2"
    local path="${dir}/${name}"

    if [[ ! -f "${path}" ]]; then
        fail "anti-vacuity failure: missing required bundle artifact ${path}" || return 1
    fi

    local raw
    raw="$(file_bytes "${path}")"
    if [[ "${raw}" -eq 0 ]]; then
        fail "anti-vacuity failure: bundle artifact is empty: ${path}" || return 1
    fi

    local gz
    gz="$(gzip_bytes "${path}")"
    local sha
    sha="$(file_sha256 "${path}")"

    VERIFIED_RAW="${raw}"
    VERIFIED_GZ="${gz}"
    VERIFIED_LINE="FILE ${name} sha256=${sha} raw=${raw} gz=${gz}"
}

verify_bundle() {
    local dir="$1"
    local budget="$2"

    if [[ ! -d "${dir}" ]]; then
        fail "bundle directory does not exist: ${dir}" || return 1
    fi
    if [[ ! "${budget}" =~ ^[0-9]+$ ]] || [[ "${budget}" -eq 0 ]]; then
        fail "invalid budget (must be positive integer bytes): ${budget}" || return 1
    fi

    local total_raw=0
    local total_gz=0
    local manifest_lines=()
    manifest_lines+=("MANIFEST_VERSION=1")
    manifest_lines+=("BUDGET_GZ=${budget}")

    VERIFIED_RAW=0
    VERIFIED_GZ=0
    VERIFIED_LINE=""

    verify_one_file "${dir}" 'sim_web.js' || return 1
    total_raw=$((total_raw + VERIFIED_RAW))
    total_gz=$((total_gz + VERIFIED_GZ))
    manifest_lines+=("${VERIFIED_LINE}")

    verify_one_file "${dir}" 'sim_web_bg.wasm' || return 1
    total_raw=$((total_raw + VERIFIED_RAW))
    total_gz=$((total_gz + VERIFIED_GZ))
    manifest_lines+=("${VERIFIED_LINE}")

    verify_one_file "${dir}" 'sim_boot.js' || return 1
    total_raw=$((total_raw + VERIFIED_RAW))
    total_gz=$((total_gz + VERIFIED_GZ))
    manifest_lines+=("${VERIFIED_LINE}")

    manifest_lines+=("TOTAL_RAW=${total_raw}")
    manifest_lines+=("TOTAL_GZ=${total_gz}")

    local manifest_path="${dir}/MANIFEST.txt"
    printf '%s\n' "${manifest_lines[@]}" | tee "${manifest_path}"

    if [[ "${total_gz}" -gt "${budget}" ]]; then
        fail "bundle gzipped size ${total_gz} bytes exceeds budget ${budget} bytes" || return 1
    fi
}

run_self_test() {
    require_tool 'gzip'
    require_tool 'sha256sum'

    cleanup_self_test() {
        if [[ -n "${SELF_TEST_TMP_DIR}" && -d "${SELF_TEST_TMP_DIR}" ]]; then
            rm -rf "${SELF_TEST_TMP_DIR:?}"
        fi
    }
    trap cleanup_self_test EXIT INT TERM

    SELF_TEST_TMP_DIR="$(mktemp -d)"

    # 1. Missing required tool must fail loudly.
    if require_tool '__aprender_nonexistent_tool_xyz__' >/dev/null 2>&1; then
        fail 'self-test failed: require_tool did not reject nonexistent tool'
    fi

    # 2. Empty directory (anti-vacuity) must fail loudly.
    local empty_dir="${SELF_TEST_TMP_DIR}/empty"
    mkdir -p "${empty_dir}"
    if verify_bundle "${empty_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted empty directory'
    fi

    # 3. Missing sim_boot.js must fail loudly.
    local partial_dir="${SELF_TEST_TMP_DIR}/partial"
    mkdir -p "${partial_dir}"
    printf 'export default () => {};\n' > "${partial_dir}/sim_web.js"
    printf '\000asm\001\000\000\000' > "${partial_dir}/sim_web_bg.wasm"
    if verify_bundle "${partial_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted bundle missing sim_boot.js'
    fi

    # 4. Over-budget artifact (> 65000 gzipped bytes) must fail loudly.
    local over_dir="${SELF_TEST_TMP_DIR}/over_budget"
    mkdir -p "${over_dir}"
    printf 'export default () => {};\n' > "${over_dir}/sim_web.js"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${over_dir}/sim_boot.js"
    dd if=/dev/urandom of="${over_dir}/sim_web_bg.wasm" bs=1024 count=80 status=none
    if verify_bundle "${over_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail "self-test failed: verify_bundle accepted over-budget bundle (> ${DEFAULT_BUDGET_BYTES} gz bytes)"
    fi

    # 5. Valid under-budget bundle must pass and emit MANIFEST.
    local ok_dir="${SELF_TEST_TMP_DIR}/ok_bundle"
    mkdir -p "${ok_dir}"
    printf 'export default () => {};\n' > "${ok_dir}/sim_web.js"
    printf '\000asm\001\000\000\000' > "${ok_dir}/sim_web_bg.wasm"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${ok_dir}/sim_boot.js"
    local manifest_out
    manifest_out="$(verify_bundle "${ok_dir}" "${DEFAULT_BUDGET_BYTES}")"
    if [[ "${manifest_out}" != *"TOTAL_GZ="* ]] || [[ ! -f "${ok_dir}/MANIFEST.txt" ]]; then
        fail 'self-test failed: valid bundle did not emit expected MANIFEST'
    fi

    printf 'build_wasm.sh --self-test: PASS (5/5 checks)\n'
}

build_bundle() {
    local dest_dir="$1"
    local budget="$2"

    require_tool 'cargo'
    require_tool 'wasm-bindgen'
    require_tool 'wasm-opt'
    require_tool 'gzip'
    require_tool 'sha256sum'

    mkdir -p "${dest_dir}"

    local remap_flags="--remap-path-prefix=${REPO_ROOT}=/aprender"
    if [[ -n "${HOME:-}" ]]; then
        remap_flags="${remap_flags} --remap-path-prefix=${HOME}=/home"
    fi
    local merged_rustflags="${RUSTFLAGS:+${RUSTFLAGS} }${remap_flags}"

    local target_dir="${CARGO_TARGET_DIR_ENV:-${REPO_ROOT}/target}"

    (
        cd "${REPO_ROOT}" || exit 1
        CARGO_PROFILE_RELEASE_OPT_LEVEL='z' \
        CARGO_PROFILE_RELEASE_LTO='true' \
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1' \
        CARGO_PROFILE_RELEASE_PANIC='abort' \
        CARGO_PROFILE_RELEASE_STRIP='symbols' \
        RUSTFLAGS="${merged_rustflags}" \
        cargo build --release --target wasm32-unknown-unknown -p aprender-simulate-webgl --lib
    )

    local wasm_in="${target_dir}/wasm32-unknown-unknown/release/aprender_simulate_webgl.wasm"
    if [[ ! -f "${wasm_in}" ]]; then
        fail "compiled wasm artifact not found: ${wasm_in}"
    fi

    wasm-bindgen \
        --target web \
        --out-dir "${dest_dir}" \
        --out-name sim_web \
        "${wasm_in}"

    wasm-opt \
        -Oz \
        --strip-debug \
        --strip-producers \
        -o "${dest_dir}/sim_web_bg.wasm" \
        "${dest_dir}/sim_web_bg.wasm"

    if [[ -n "${SIM_BOOT_BIN_ENV}" ]]; then
        "${SIM_BOOT_BIN_ENV}" 'sim_web.js' > "${dest_dir}/sim_boot.js"
    else
        (
            cd "${REPO_ROOT}" || exit 1
            cargo run --quiet -p aprender-simulate-webgl --example sim_boot -- 'sim_web.js'
        ) > "${dest_dir}/sim_boot.js"
    fi

    verify_bundle "${dest_dir}" "${budget}"
}

main() {
    local dest_dir="${OUT_DIR_ENV:-${DEFAULT_OUT_DIR}}"
    local budget="${BUDGET_BYTES_ENV:-${DEFAULT_BUDGET_BYTES}}"
    local self_test='0'

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --self-test)
                self_test='1'
                shift
                ;;
            --out-dir)
                [[ $# -ge 2 ]] || fail '--out-dir requires a value'
                dest_dir="$2"
                shift 2
                ;;
            --budget)
                [[ $# -ge 2 ]] || fail '--budget requires a value'
                budget="$2"
                shift 2
                ;;
            -h|--help)
                printf 'Usage: %s [--out-dir DIR] [--budget BYTES] | --self-test\n' "$0"
                exit 0
                ;;
            *)
                fail "unknown argument: $1"
                ;;
        esac
    done

    if [[ "${self_test}" == '1' ]]; then
        run_self_test
    else
        build_bundle "${dest_dir}" "${budget}"
    fi
}

main "$@"
