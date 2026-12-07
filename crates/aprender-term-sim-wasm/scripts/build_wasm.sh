#!/usr/bin/env bash
# build_wasm.sh -- Build, wasm-opt, WebAssembly.validate, and budget-gate termsim_web.
set -euo pipefail

MAX_WASM_GZ=38000
MAX_COMBINED_GZ=42000
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(dirname "${SCRIPT_DIR}")"
REPO_ROOT="$(cd "${CRATE_DIR}/../.." && pwd)"
TMP_WORK=''

cleanup() {
    if [ -n "${TMP_WORK}" ] && [ -e "${TMP_WORK}" ]; then
        rm -rf -- "${TMP_WORK:?}"
    fi
}
trap cleanup EXIT

err() {
    printf 'build_wasm: %s\n' "$1" >&2
    return 1
}

die() {
    err "$1" || true
    exit 1
}

must_fail() {
    if "$@" >/dev/null 2>&1; then
        return 1
    fi
    return 0
}

validate_safe_path() {
    case "$1" in
        *..*) err "unsafe traversal sequence in path: $1"; return 1 ;;
    esac
    return 0
}

gz_size() {
    local file="$1"
    validate_safe_path "${file}" || return 1
    if [ ! -f "${file}" ]; then
        err "missing file for gz_size: ${file}"
        return 1
    fi
    gzip -9 -c "${file}" | wc -c | tr -d ' '
}

validate_wasm_bytes() {
    local wasm_file="$1"
    validate_safe_path "${wasm_file}" || return 1
    if [ ! -s "${wasm_file}" ]; then
        err "missing or empty wasm file: ${wasm_file}"
        return 1
    fi
    if ! command -v node >/dev/null 2>&1; then
        err "node not found on PATH for WebAssembly.validate()"
        return 1
    fi
    node -e 'const fs = require("fs"); if (!WebAssembly.validate(fs.readFileSync(process.argv[1]))) process.exit(1);' "${wasm_file}"
}

check_bundle_budget() {
    local wasm_file="$1"
    local web_js="$2"
    local boot_js="$3"
    local wasm_gz
    local js_gz
    local boot_gz
    local combined_gz
    wasm_gz="$(gz_size "${wasm_file}")" || return 1
    js_gz="$(gz_size "${web_js}")" || return 1
    boot_gz="$(gz_size "${boot_js}")" || return 1
    combined_gz=$((wasm_gz + js_gz + boot_gz))
    printf 'build_wasm: wasm_gz=%s B (limit %s B), js_gz=%s B, boot_gz=%s B, combined_gz=%s B (limit %s B)\n' \
        "${wasm_gz}" "${MAX_WASM_GZ}" "${js_gz}" "${boot_gz}" "${combined_gz}" "${MAX_COMBINED_GZ}"
    if [ "${wasm_gz}" -gt "${MAX_WASM_GZ}" ]; then
        err "wasm_gz ${wasm_gz} B exceeds limit ${MAX_WASM_GZ} B"
        return 1
    fi
    if [ "${combined_gz}" -gt "${MAX_COMBINED_GZ}" ]; then
        err "combined_gz ${combined_gz} B exceeds limit ${MAX_COMBINED_GZ} B"
        return 1
    fi
    return 0
}

optimize_and_verify() {
    local out_dir="$1"
    validate_safe_path "${out_dir}" || return 1
    local wasm_file="${out_dir}/termsim_web_bg.wasm"
    local web_js="${out_dir}/termsim_web.js"
    local boot_js="${out_dir}/termsim_boot.js"
    if ! command -v wasm-opt >/dev/null 2>&1; then
        die "wasm-opt not found on PATH"
    fi
    wasm-opt -Oz \
        --enable-bulk-memory \
        --enable-nontrapping-float-to-int \
        --enable-sign-ext \
        --enable-mutable-globals \
        --enable-reference-types \
        --strip-debug \
        --strip-producers \
        "${wasm_file}" -o "${wasm_file}"
    printf "import init from './termsim_web.js';\ninit();\n" > "${boot_js}"
    validate_wasm_bytes "${wasm_file}" || die "WebAssembly.validate() failed on ${wasm_file}"
    check_bundle_budget "${wasm_file}" "${web_js}" "${boot_js}" || die "bundle exceeded gzip budget"
}

build_wasm() {
    local out_dir="$1"
    validate_safe_path "${out_dir}" || exit 1
    mkdir -p "${out_dir}" # bashrs disable-line=SEC010
    if ! command -v wasm-bindgen >/dev/null 2>&1; then
        die "wasm-bindgen not found on PATH"
    fi
    CARGO_PROFILE_RELEASE_OPT_LEVEL=z \
        CARGO_PROFILE_RELEASE_LTO=true \
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
        CARGO_PROFILE_RELEASE_PANIC=abort \
        CARGO_PROFILE_RELEASE_STRIP=true \
        cargo build --locked --manifest-path "${REPO_ROOT}/Cargo.toml" \
            -p aprender-term-sim-wasm \
            --target wasm32-unknown-unknown \
            --release
    local target_dir="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
    local raw_wasm="${target_dir}/wasm32-unknown-unknown/release/termsim_web.wasm"
    wasm-bindgen --target web --no-typescript --out-dir "${out_dir}" "${raw_wasm}"
    optimize_and_verify "${out_dir}"
}

self_test() {
    local work
    work="$(mktemp -d)"
    TMP_WORK="${work}"
    # 1. Invalid WASM bytes refused by WebAssembly.validate()
    printf 'not-a-wasm-binary' > "${work}/bad.wasm"
    if ! must_fail validate_wasm_bytes "${work}/bad.wasm"; then
        die "self-test failed: invalid wasm bytes accepted"
    fi
    # 2. Valid minimal 8-byte WASM magic+version accepted by WebAssembly.validate()
    printf '\000asm\001\000\000\000' > "${work}/ok.wasm"
    validate_wasm_bytes "${work}/ok.wasm" || die "self-test failed: valid minimal wasm rejected"
    # 3. Oversized wasm refused by budget gate
    dd if=/dev/urandom of="${work}/big.wasm" bs=1024 count=50 >/dev/null 2>&1
    printf 'export default 0;\n' > "${work}/web.js"
    printf 'import init from "./web.js";\ninit();\n' > "${work}/boot.js"
    if ! must_fail check_bundle_budget "${work}/big.wasm" "${work}/web.js" "${work}/boot.js"; then
        die "self-test failed: oversized wasm accepted"
    fi
    # 4. Small valid bundle passes budget gate
    check_bundle_budget "${work}/ok.wasm" "${work}/web.js" "${work}/boot.js" >/dev/null \
        || die "self-test failed: small valid bundle rejected"
    rm -rf -- "${work:?}"
    TMP_WORK=''
    printf 'build_wasm: self-test PASS\n'
}

main() {
    case "${1:-}" in
        --self-test)
            self_test
            ;;
        --optimize-dir)
            optimize_and_verify "${2:?missing OUT_DIR}"
            ;;
        "")
            build_wasm "${CRATE_DIR}/pkg"
            ;;
        *)
            build_wasm "$1"
            ;;
    esac
}

main "$@"
