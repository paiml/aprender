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
CARGO_HOME_ENV="${CARGO_HOME:-}"
RUSTFLAGS_ENV="${RUSTFLAGS:-}"
CARGO_ENCODED_RUSTFLAGS_ENV="${CARGO_ENCODED_RUSTFLAGS:-}"

ACTIVE_TMP_DIR=""

cleanup_tmp() {
    if [[ -n "${ACTIVE_TMP_DIR}" && -d "${ACTIVE_TMP_DIR}" ]]; then
        rm -rf "${ACTIVE_TMP_DIR:?}"
    fi
}

install_tmp_traps() {
    trap 'cleanup_tmp' EXIT
    trap 'cleanup_tmp; exit 130' INT
    trap 'cleanup_tmp; exit 143' TERM
}

fail() {
    printf 'error: %s\n' "$1" >&2
    return 1
}

validate_budget() {
    local budget="$1"
    if [[ ! "${budget}" =~ ^[1-9][0-9]*$ ]]; then
        fail "invalid budget (must be positive decimal integer bytes without leading zero): ${budget}" || return 1
    fi
}

require_tool() {
    local tool="$1"
    if ! command -v "${tool}" >/dev/null 2>&1; then
        fail "required tool not found on PATH: ${tool}" || return 1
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
    sha256sum -- "${path}" | awk '{print $1}'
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
    validate_budget "${budget}" || return 1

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

    # Enforce budget BEFORE emitting MANIFEST.txt so over-budget runs never
    # leave a manifest behind.
    if [[ "${total_gz}" -gt "${budget}" ]]; then
        fail "bundle gzipped size ${total_gz} bytes exceeds budget ${budget} bytes" || return 1
    fi

    local manifest_path="${dir}/MANIFEST.txt"
    printf '%s\n' "${manifest_lines[@]}" | tee "${manifest_path}"
}

resolve_target_dir() {
    local raw="${CARGO_TARGET_DIR_ENV:-${REPO_ROOT}/target}"
    if [[ "${raw}" == /* ]]; then
        printf '%s\n' "${raw}"
    else
        printf '%s/%s\n' "${REPO_ROOT}" "${raw}"
    fi
}

build_encoded_rustflags() {
    local sep=$'\x1f'
    local encoded=""

    if [[ -n "${CARGO_ENCODED_RUSTFLAGS_ENV}" ]]; then
        encoded="${CARGO_ENCODED_RUSTFLAGS_ENV}"
    elif [[ -n "${RUSTFLAGS_ENV}" ]]; then
        local token
        for token in ${RUSTFLAGS_ENV}; do
            if [[ -n "${encoded}" ]]; then
                encoded="${encoded}${sep}${token}"
            else
                encoded="${token}"
            fi
        done
    fi

    # rustc applies the LAST matching --remap-path-prefix, so emit broader
    # prefixes (${HOME}, ${CARGO_HOME}) BEFORE the more specific ${REPO_ROOT}.
    if [[ -n "${HOME:-}" ]]; then
        local cargo_dir="${CARGO_HOME_ENV:-${HOME}/.cargo}"
        if [[ -n "${encoded}" ]]; then
            encoded="${encoded}${sep}--remap-path-prefix=${HOME}=/home"
        else
            encoded="--remap-path-prefix=${HOME}=/home"
        fi
        encoded="${encoded}${sep}--remap-path-prefix=${cargo_dir}=/cargo"
    elif [[ -n "${CARGO_HOME_ENV}" ]]; then
        if [[ -n "${encoded}" ]]; then
            encoded="${encoded}${sep}--remap-path-prefix=${CARGO_HOME_ENV}=/cargo"
        else
            encoded="--remap-path-prefix=${CARGO_HOME_ENV}=/cargo"
        fi
    fi

    local remap_repo="--remap-path-prefix=${REPO_ROOT}=/aprender"
    if [[ -n "${encoded}" ]]; then
        encoded="${encoded}${sep}${remap_repo}"
    else
        encoded="${remap_repo}"
    fi
    # Required by getrandom 0.3 on wasm32-unknown-unknown (matches check_wasm32_viz_builds.sh).
    encoded="${encoded}${sep}--cfg${sep}getrandom_backend=\"custom\""

    printf '%s' "${encoded}"
}

run_self_test() {
    require_tool 'gzip'
    require_tool 'sha256sum'

    install_tmp_traps
    ACTIVE_TMP_DIR="$(mktemp -d)"

    # 1. Missing required tool must fail loudly.
    if require_tool '__aprender_nonexistent_tool_xyz__' >/dev/null 2>&1; then
        fail 'self-test failed: require_tool did not reject nonexistent tool'
    fi

    # 2. Nonexistent bundle directory must fail loudly.
    if verify_bundle "${ACTIVE_TMP_DIR}/does_not_exist" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted nonexistent directory'
    fi

    # 3. Invalid / zero budget must fail loudly.
    local ok_dir="${ACTIVE_TMP_DIR}/ok_bundle"
    mkdir -p "${ok_dir}"
    printf 'export default () => {};\n' > "${ok_dir}/sim_web.js"
    printf '\000asm\001\000\000\000' > "${ok_dir}/sim_web_bg.wasm"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${ok_dir}/sim_boot.js"
    if verify_bundle "${ok_dir}" '0' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted zero budget'
    fi
    if verify_bundle "${ok_dir}" '08' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted leading-zero octal budget 08'
    fi
    if verify_bundle "${ok_dir}" 'not_a_number' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted non-numeric budget'
    fi

    # 4. Empty directory (anti-vacuity) must fail loudly.
    local empty_dir="${ACTIVE_TMP_DIR}/empty"
    mkdir -p "${empty_dir}"
    if verify_bundle "${empty_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted empty directory'
    fi

    # 5. Missing sim_web.js, sim_web_bg.wasm, or sim_boot.js must each fail loudly.
    local miss_boot="${ACTIVE_TMP_DIR}/miss_boot"
    mkdir -p "${miss_boot}"
    printf 'export default () => {};\n' > "${miss_boot}/sim_web.js"
    printf '\000asm\001\000\000\000' > "${miss_boot}/sim_web_bg.wasm"
    if verify_bundle "${miss_boot}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted bundle missing sim_boot.js'
    fi

    local miss_js="${ACTIVE_TMP_DIR}/miss_js"
    mkdir -p "${miss_js}"
    printf '\000asm\001\000\000\000' > "${miss_js}/sim_web_bg.wasm"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${miss_js}/sim_boot.js"
    if verify_bundle "${miss_js}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted bundle missing sim_web.js'
    fi

    local miss_wasm="${ACTIVE_TMP_DIR}/miss_wasm"
    mkdir -p "${miss_wasm}"
    printf 'export default () => {};\n' > "${miss_wasm}/sim_web.js"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${miss_wasm}/sim_boot.js"
    if verify_bundle "${miss_wasm}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted bundle missing sim_web_bg.wasm'
    fi

    # 6. Zero-byte empty file (anti-vacuity) must fail loudly.
    local zero_dir="${ACTIVE_TMP_DIR}/zero_file"
    mkdir -p "${zero_dir}"
    : > "${zero_dir}/sim_web.js"
    printf '\000asm\001\000\000\000' > "${zero_dir}/sim_web_bg.wasm"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${zero_dir}/sim_boot.js"
    if verify_bundle "${zero_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted 0-byte artifact'
    fi

    # 7. Over-budget artifact (> 65000 gzipped bytes) must fail loudly and NOT emit MANIFEST.txt.
    local over_dir="${ACTIVE_TMP_DIR}/over_budget"
    mkdir -p "${over_dir}"
    printf 'export default () => {};\n' > "${over_dir}/sim_web.js"
    printf 'import init from "./sim_web.js";\ninit();\n' > "${over_dir}/sim_boot.js"
    dd if=/dev/urandom of="${over_dir}/sim_web_bg.wasm" bs=1024 count=80 status=none
    if verify_bundle "${over_dir}" "${DEFAULT_BUDGET_BYTES}" >/dev/null 2>&1; then
        fail "self-test failed: verify_bundle accepted over-budget bundle (> ${DEFAULT_BUDGET_BYTES} gz bytes)"
    fi
    if [[ -f "${over_dir}/MANIFEST.txt" ]]; then
        fail 'self-test failed: over-budget bundle wrote MANIFEST.txt'
    fi

    # 8. Valid under-budget bundle must pass and emit MANIFEST.txt.
    local manifest_out
    manifest_out="$(verify_bundle "${ok_dir}" "${DEFAULT_BUDGET_BYTES}")"
    if [[ "${manifest_out}" != *"TOTAL_GZ="* ]] || [[ ! -f "${ok_dir}/MANIFEST.txt" ]]; then
        fail 'self-test failed: valid bundle did not emit expected MANIFEST'
    fi

    printf 'build_wasm.sh --self-test: PASS (8/8 checks)\n'
}

build_bundle() {
    local dest_dir="$1"
    local budget="$2"

    validate_budget "${budget}"
    require_tool 'cargo'
    require_tool 'wasm-bindgen'
    require_tool 'wasm-opt'
    require_tool 'gzip'
    require_tool 'sha256sum'

    install_tmp_traps
    ACTIVE_TMP_DIR="$(mktemp -d)"
    local stage_dir="${ACTIVE_TMP_DIR}/stage"
    mkdir -p "${stage_dir}"

    local encoded_rustflags
    encoded_rustflags="$(build_encoded_rustflags)"
    local target_dir
    target_dir="$(resolve_target_dir)"

    (
        cd "${REPO_ROOT}" || exit 1
        env -u RUSTFLAGS \
            CARGO_PROFILE_RELEASE_OPT_LEVEL='z' \
            CARGO_PROFILE_RELEASE_LTO='true' \
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1' \
            CARGO_PROFILE_RELEASE_PANIC='abort' \
            CARGO_PROFILE_RELEASE_STRIP='symbols' \
            CARGO_ENCODED_RUSTFLAGS="${encoded_rustflags}" \
            cargo build --locked --release --target wasm32-unknown-unknown -p aprender-simulate-webgl --lib
    )

    local wasm_in="${target_dir}/wasm32-unknown-unknown/release/aprender_simulate_webgl.wasm"
    if [[ ! -f "${wasm_in}" ]]; then
        fail "compiled wasm artifact not found: ${wasm_in}"
    fi

    wasm-bindgen \
        --target web \
        --no-typescript \
        --out-dir "${stage_dir}" \
        --out-name sim_web \
        "${wasm_in}"

    if [[ -d "${stage_dir}/snippets" ]]; then
        fail "unexpected wasm-bindgen snippets directory emitted at ${stage_dir}/snippets"
    fi

    local opt_tmp="${stage_dir}/sim_web_bg.opt.wasm"
    wasm-opt \
        -Oz \
        --enable-bulk-memory \
        --enable-nontrapping-float-to-int \
        --enable-sign-ext \
        --enable-mutable-globals \
        --enable-reference-types \
        --strip-debug \
        --strip-producers \
        -o "${opt_tmp}" \
        "${stage_dir}/sim_web_bg.wasm"
    mv -f "${opt_tmp}" "${stage_dir}/sim_web_bg.wasm"

    if [[ -n "${SIM_BOOT_BIN_ENV}" ]]; then
        "${SIM_BOOT_BIN_ENV}" 'sim_web.js' > "${stage_dir}/sim_boot.js"
    else
        (
            cd "${REPO_ROOT}" || exit 1
            cargo run --locked --quiet -p aprender-simulate-webgl --example sim_boot -- 'sim_web.js'
        ) > "${stage_dir}/sim_boot.js"
    fi

    # Verify size budget in staging BEFORE touching dest_dir so an over-budget
    # failure never leaves stale artifacts or MANIFEST.txt in dest_dir.
    verify_bundle "${stage_dir}" "${budget}"

    if [[ "${dest_dir}" == *".."* ]]; then
        fail "refusing output directory containing '..': ${dest_dir}"
    fi
    mkdir -p "${dest_dir}"
    install -m 0644 "${stage_dir}/sim_web.js" "${dest_dir}/sim_web.js"
    install -m 0644 "${stage_dir}/sim_web_bg.wasm" "${dest_dir}/sim_web_bg.wasm"
    install -m 0644 "${stage_dir}/sim_boot.js" "${dest_dir}/sim_boot.js"
    install -m 0644 "${stage_dir}/MANIFEST.txt" "${dest_dir}/MANIFEST.txt"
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

    validate_budget "${budget}"

    if [[ "${self_test}" == '1' ]]; then
        run_self_test
    else
        build_bundle "${dest_dir}" "${budget}"
    fi
}

main "$@"
