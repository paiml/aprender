#!/usr/bin/env bash
# Reproducible WASM build recipe & gzipped size-budget gate for aprender-simulate-yaml-wasm.
#
# Builds two ultra-lean Maya Studio bundles:
#   - sim-yaml-2d (Canvas2D, --features render-2d): <= 60,000 bytes gz combined (within 65 KB SIM_ENVELOPE)
#   - sim-yaml-3d (WebGL2,   --features render-3d): <= 65,000 bytes gz combined
#
# Usage:
#   build_wasm.sh [--out-dir DIR] [--variant 2d|3d|all] [--budget-2d BYTES] [--budget-3d BYTES]
#   build_wasm.sh --self-test

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd -- "${CRATE_DIR}/../.." && pwd)"

DEFAULT_BUDGET_2D=60000
DEFAULT_BUDGET_3D=65000
DEFAULT_OUT_DIR="${CRATE_DIR}/dist"
OUT_DIR_ENV="${OUT_DIR:-}"
BUDGET_2D_ENV="${BUDGET_2D:-}"
BUDGET_3D_ENV="${BUDGET_3D:-}"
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

validate_wasm_binary() {
    local wasm_path="$1"
    if [[ ! -f "${wasm_path}" ]]; then
        fail "wasm binary not found for validation: ${wasm_path}" || return 1
    fi
    if ! node -e 'const fs=require("fs"); const b=fs.readFileSync(process.argv[1]); if(!WebAssembly.validate(b)){process.exit(1);}' "${wasm_path}"; then
        fail "WebAssembly.validate() rejected artifact: ${wasm_path}" || return 1
    fi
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
    local prefix="$2"
    local budget="$3"

    if [[ ! -d "${dir}" ]]; then
        fail "bundle directory does not exist: ${dir}" || return 1
    fi
    validate_budget "${budget}" || return 1

    local js_name="${prefix}.js"
    local wasm_name="${prefix}_bg.wasm"
    local total_raw=0
    local total_gz=0
    local manifest_lines=()
    manifest_lines+=("MANIFEST_VERSION=1")
    manifest_lines+=("BUNDLE=${prefix}")
    manifest_lines+=("BUDGET_GZ=${budget}")

    VERIFIED_RAW=0
    VERIFIED_GZ=0
    VERIFIED_LINE=""

    verify_one_file "${dir}" "${js_name}" || return 1
    total_raw=$((total_raw + VERIFIED_RAW))
    total_gz=$((total_gz + VERIFIED_GZ))
    manifest_lines+=("${VERIFIED_LINE}")

    verify_one_file "${dir}" "${wasm_name}" || return 1
    total_raw=$((total_raw + VERIFIED_RAW))
    total_gz=$((total_gz + VERIFIED_GZ))
    manifest_lines+=("${VERIFIED_LINE}")

    validate_wasm_binary "${dir}/${wasm_name}" || return 1

    manifest_lines+=("TOTAL_RAW=${total_raw}")
    manifest_lines+=("TOTAL_GZ=${total_gz}")

    if [[ "${total_gz}" -gt "${budget}" ]]; then
        fail "${prefix} gzipped size ${total_gz} bytes exceeds budget ${budget} bytes" || return 1
    fi

    local manifest_path="${dir}/MANIFEST.${prefix}.txt"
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
    encoded="${encoded}${sep}--cfg${sep}getrandom_backend=\"custom\""

    printf '%s' "${encoded}"
}

build_variant() {
    local dest_dir="$1"
    local prefix="$2"
    local feature="$3"
    local budget="$4"

    validate_budget "${budget}"
    local stage_dir="${ACTIVE_TMP_DIR}/stage_${prefix}"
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
            cargo build --locked --release --target wasm32-unknown-unknown \
                -p aprender-simulate-yaml-wasm --lib \
                --no-default-features --features "${feature}"
    )

    local wasm_in="${target_dir}/wasm32-unknown-unknown/release/simular_yaml_wasm.wasm"
    if [[ ! -f "${wasm_in}" ]]; then
        fail "compiled wasm artifact not found: ${wasm_in}"
    fi

    wasm-bindgen \
        --target web \
        --no-typescript \
        --out-dir "${stage_dir}" \
        --out-name "${prefix}" \
        "${wasm_in}"

    if [[ -d "${stage_dir}/snippets" ]]; then
        fail "unexpected wasm-bindgen snippets directory emitted at ${stage_dir}/snippets"
    fi

    local wasm_bg="${stage_dir}/${prefix}_bg.wasm"
    local opt_tmp="${stage_dir}/${prefix}_bg.opt.wasm"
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
        "${wasm_bg}"
    mv -f "${opt_tmp}" "${wasm_bg}"

    verify_bundle "${stage_dir}" "${prefix}" "${budget}"

    if [[ "${dest_dir}" == *".."* ]]; then
        fail "refusing output directory containing '..': ${dest_dir}"
    fi
    mkdir -p "${dest_dir}"
    install -m 0644 "${stage_dir}/${prefix}.js" "${dest_dir}/${prefix}.js"
    install -m 0644 "${wasm_bg}" "${dest_dir}/${prefix}_bg.wasm"
    install -m 0644 "${stage_dir}/MANIFEST.${prefix}.txt" "${dest_dir}/MANIFEST.${prefix}.txt"
}

run_self_test() {
    require_tool 'gzip'
    require_tool 'sha256sum'
    require_tool 'node'

    install_tmp_traps
    ACTIVE_TMP_DIR="$(mktemp -d)"

    # 1. Missing required tool must fail loudly.
    if require_tool '__aprender_nonexistent_tool_xyz__' >/dev/null 2>&1; then
        fail 'self-test failed: require_tool did not reject nonexistent tool'
    fi

    # 2. Nonexistent bundle directory must fail loudly.
    if verify_bundle "${ACTIVE_TMP_DIR}/missing" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted nonexistent directory'
    fi

    # 3. Invalid / zero / octal budgets must fail loudly.
    local ok_2d="${ACTIVE_TMP_DIR}/ok_2d"
    mkdir -p "${ok_2d}"
    printf 'export default () => {};\n' > "${ok_2d}/sim-yaml-2d.js"
    printf '\000asm\001\000\000\000' > "${ok_2d}/sim-yaml-2d_bg.wasm"
    if verify_bundle "${ok_2d}" 'sim-yaml-2d' '0' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted zero budget'
    fi
    if verify_bundle "${ok_2d}" 'sim-yaml-2d' '08' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted leading-zero budget 08'
    fi
    if verify_bundle "${ok_2d}" 'sim-yaml-2d' 'abc' >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted non-numeric budget'
    fi

    # 4. Empty directory (anti-vacuity) must fail loudly.
    local empty_dir="${ACTIVE_TMP_DIR}/empty"
    mkdir -p "${empty_dir}"
    if verify_bundle "${empty_dir}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted empty directory'
    fi

    # 5. Missing .js or _bg.wasm must fail loudly.
    local miss_wasm="${ACTIVE_TMP_DIR}/miss_wasm"
    mkdir -p "${miss_wasm}"
    printf 'export default () => {};\n' > "${miss_wasm}/sim-yaml-2d.js"
    if verify_bundle "${miss_wasm}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted bundle missing _bg.wasm'
    fi

    # 6. Zero-byte artifact (anti-vacuity) must fail loudly.
    local zero_dir="${ACTIVE_TMP_DIR}/zero"
    mkdir -p "${zero_dir}"
    : > "${zero_dir}/sim-yaml-2d.js"
    printf '\000asm\001\000\000\000' > "${zero_dir}/sim-yaml-2d_bg.wasm"
    if verify_bundle "${zero_dir}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted 0-byte artifact'
    fi

    # 7. Corrupt wasm rejected by WebAssembly.validate().
    local bad_wasm="${ACTIVE_TMP_DIR}/bad_wasm"
    mkdir -p "${bad_wasm}"
    printf 'export default () => {};\n' > "${bad_wasm}/sim-yaml-2d.js"
    printf 'not-valid-wasm-bytes' > "${bad_wasm}/sim-yaml-2d_bg.wasm"
    if verify_bundle "${bad_wasm}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: WebAssembly.validate accepted corrupt wasm'
    fi

    # 8. Over-budget artifact (> 60000 gz bytes) fails loudly and writes no manifest.
    local over_dir="${ACTIVE_TMP_DIR}/over"
    mkdir -p "${over_dir}"
    dd if=/dev/urandom of="${over_dir}/sim-yaml-2d.js" bs=1024 count=65 status=none
    printf '\000asm\001\000\000\000' > "${over_dir}/sim-yaml-2d_bg.wasm"
    if verify_bundle "${over_dir}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}" >/dev/null 2>&1; then
        fail 'self-test failed: verify_bundle accepted over-budget 2D bundle'
    fi
    if [[ -f "${over_dir}/MANIFEST.sim-yaml-2d.txt" ]]; then
        fail 'self-test failed: over-budget bundle wrote MANIFEST'
    fi

    # 9. Valid under-budget 2D and 3D bundles pass and emit MANIFEST files.
    local ok_3d="${ACTIVE_TMP_DIR}/ok_3d"
    mkdir -p "${ok_3d}"
    printf 'export default () => {};\n' > "${ok_3d}/sim-yaml-3d.js"
    printf '\000asm\001\000\000\000' > "${ok_3d}/sim-yaml-3d_bg.wasm"

    local out2d
    out2d="$(verify_bundle "${ok_2d}" 'sim-yaml-2d' "${DEFAULT_BUDGET_2D}")"
    local out3d
    out3d="$(verify_bundle "${ok_3d}" 'sim-yaml-3d' "${DEFAULT_BUDGET_3D}")"
    if [[ "${out2d}" != *"TOTAL_GZ="* ]] || [[ "${out3d}" != *"TOTAL_GZ="* ]]; then
        fail 'self-test failed: valid bundles did not emit TOTAL_GZ'
    fi

    printf 'build_wasm.sh --self-test: PASS (9/9 checks)\n'
}

main() {
    local dest_dir="${OUT_DIR_ENV:-${DEFAULT_OUT_DIR}}"
    local limit_2d="${BUDGET_2D_ENV:-${DEFAULT_BUDGET_2D}}"
    local limit_3d="${BUDGET_3D_ENV:-${DEFAULT_BUDGET_3D}}"
    local variant='all'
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
            --variant)
                [[ $# -ge 2 ]] || fail '--variant requires a value (2d|3d|all)'
                variant="$2"
                shift 2
                ;;
            --budget-2d)
                [[ $# -ge 2 ]] || fail '--budget-2d requires a value'
                limit_2d="$2"
                shift 2
                ;;
            --budget-3d)
                [[ $# -ge 2 ]] || fail '--budget-3d requires a value'
                limit_3d="$2"
                shift 2
                ;;
            -h|--help)
                printf 'Usage: %s [--out-dir DIR] [--variant 2d|3d|all] [--budget-2d BYTES] [--budget-3d BYTES] | --self-test\n' "$0"
                exit 0
                ;;
            *)
                fail "unknown argument: $1"
                ;;
        esac
    done

    validate_budget "${limit_2d}"
    validate_budget "${limit_3d}"

    if [[ "${self_test}" == '1' ]]; then
        run_self_test
        return 0
    fi

    require_tool 'cargo'
    require_tool 'wasm-bindgen'
    require_tool 'wasm-opt'
    require_tool 'gzip'
    require_tool 'sha256sum'
    require_tool 'node'

    install_tmp_traps
    ACTIVE_TMP_DIR="$(mktemp -d)"

    case "${variant}" in
        2d)
            build_variant "${dest_dir}" 'sim-yaml-2d' 'render-2d' "${limit_2d}"
            ;;
        3d)
            build_variant "${dest_dir}" 'sim-yaml-3d' 'render-3d' "${limit_3d}"
            ;;
        all)
            build_variant "${dest_dir}" 'sim-yaml-2d' 'render-2d' "${limit_2d}"
            build_variant "${dest_dir}" 'sim-yaml-3d' 'render-3d' "${limit_3d}"
            ;;
        *)
            fail "invalid --variant (expected 2d|3d|all): ${variant}"
            ;;
    esac
}

main "$@"
