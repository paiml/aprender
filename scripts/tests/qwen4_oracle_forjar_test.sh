#!/usr/bin/env bash
# qwen4_oracle_forjar_test.sh -- verify QWEN4-001 P0-A step 3 gx10 oracle config & patch (#8080).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORACLE_DIR="${REPO_ROOT}/scripts/qwen4-oracle"
FORJAR_FILE="${ORACLE_DIR}/forjar.yaml"
PATCH_FILE="${ORACLE_DIR}/eval-callback-bin-dump.patch"
MAKEFILE="${REPO_ROOT}/Makefile"
PIN_COMMIT="74e7f44650e264c311e777cd894e24f9847dc050"
NEW_DIR="/home/noah/src/llama.cpp-74e7f4465"

fail() { printf 'FAIL  %s\n' "$1" >&2; exit 1; }
pass() { printf 'ok    %s\n' "$1"; }

check_bundle() {
    local cfg="$1" patch="$2" mk="$3"
    [ -f "$cfg" ] || fail "missing forjar config: $cfg"
    [ -f "$patch" ] || fail "missing patch file: $patch"
    [ -f "$mk" ] || fail "missing Makefile: $mk"

    # 1. Host gx10 (aarch64) and exact pinned commit in a NEW directory
    grep -Eq '^[[:space:]]*hostname:[[:space:]]*gx10([[:space:]]|$)' "$cfg" || fail "forjar config does not target host gx10"
    grep -Eq '^[[:space:]]*arch:[[:space:]]*aarch64([[:space:]]|$)' "$cfg" || fail "forjar config missing aarch64 arch for gx10"
    grep -Fq "$PIN_COMMIT" "$cfg" || fail "forjar config missing pinned commit $PIN_COMMIT"
    grep -Fq 'ggml-org/llama.cpp' "$cfg" || fail "forjar config missing ggml-org/llama.cpp repo"
    grep -Fq "$NEW_DIR" "$cfg" || fail "forjar config missing new checkout dir $NEW_DIR"

    # 2. Must NEVER touch ~/llama.cpp or /home/noah/llama.cpp
    if grep -Eq '(~|\$HOME|\$\{HOME\}|/home/noah)/llama\.cpp(/|[[:space:]]|"|'"'"'|$)' "$cfg"; then
        fail "forjar config touches forbidden ~/llama.cpp path"
    fi

    # 3. CUDA sm_121 build including llama-eval-callback and llama-debug
    grep -Fq -- '-DGGML_CUDA=ON' "$cfg" || fail "forjar config missing -DGGML_CUDA=ON"
    grep -Fq -- '-DCMAKE_CUDA_ARCHITECTURES=121' "$cfg" || fail "forjar config missing -DCMAKE_CUDA_ARCHITECTURES=121"
    grep -Fq -- '-DLLAMA_BUILD_EXAMPLES=ON' "$cfg" || fail "forjar config missing -DLLAMA_BUILD_EXAMPLES=ON"
    grep -Fq 'llama-eval-callback' "$cfg" || fail "forjar config missing llama-eval-callback target"
    grep -Fq 'llama-debug' "$cfg" || fail "forjar config missing llama-debug target"
    grep -Fq 'eval-callback-bin-dump.patch' "$cfg" || fail "forjar config does not reference eval-callback-bin-dump.patch"

    # 4. Patch is a unified diff for common/debug.cpp writing full binary tensors
    grep -Fq -- '--- a/common/debug.cpp' "$patch" || fail "patch missing --- a/common/debug.cpp header"
    grep -Fq -- '+++ b/common/debug.cpp' "$patch" || fail "patch missing +++ b/common/debug.cpp header"
    grep -Fq 'LLAMA_EVAL_DUMP_DIR' "$patch" || fail "patch missing LLAMA_EVAL_DUMP_DIR trigger"
    grep -Fq 'fwrite' "$patch" || fail "patch missing binary fwrite"
    grep -Fq 'manifest.tsv' "$patch" || fail "patch missing manifest.tsv writer"

    # 5. forjar validate + lint (no remote connection)
    command -v forjar >/dev/null 2>&1 || fail "forjar binary not found on PATH"
    forjar validate --deny-unknown-fields -f "$cfg" >/dev/null || fail "forjar validate failed on $cfg"
    forjar lint -f "$cfg" >/dev/null || fail "forjar lint failed on $cfg"

    # 6. Makefile exposes qwen4-oracle-gx10 target
    grep -Eq '^qwen4-oracle-gx10:' "$mk" || fail "Makefile missing qwen4-oracle-gx10 target"
    grep -Fq 'scripts/qwen4-oracle/forjar.yaml' "$mk" || fail "Makefile target not wired to scripts/qwen4-oracle/forjar.yaml"
}

expect_reject() {
    local label="$1" c="$2" p="$3" m="$4"
    if bash "$0" --check "$c" "$p" "$m" >/dev/null 2>&1; then
        fail "self-test: $label mutant was not rejected"
    fi
}

run_self_test() {
    TD="$(mktemp -d)"
    trap 'rm -rf "${TD:?}"' EXIT

    # Copy valid bundle into temp dir
    mkdir -p "$TD/scripts/qwen4-oracle"
    cp "$FORJAR_FILE" "$TD/scripts/qwen4-oracle/forjar.yaml"
    cp "$PATCH_FILE" "$TD/scripts/qwen4-oracle/eval-callback-bin-dump.patch"
    cp "$MAKEFILE" "$TD/Makefile"
    local c="$TD/scripts/qwen4-oracle/forjar.yaml"
    local p="$TD/scripts/qwen4-oracle/eval-callback-bin-dump.patch"
    local m="$TD/Makefile"

    # Mutant 1: touching forbidden llama.cpp dir must FAIL
    sed "s|$NEW_DIR|/home/noah/llama.cpp|g" "$FORJAR_FILE" > "$c"
    expect_reject 'forbidden-llama-dir' "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"

    # Mutant 2: wrong commit hash must FAIL
    sed "s|$PIN_COMMIT|0000000000000000000000000000000000000000|g" "$FORJAR_FILE" > "$c"
    expect_reject "wrong commit" "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"

    # Mutant 3: missing llama-debug target must FAIL
    sed 's/llama-debug/llama-other/g' "$FORJAR_FILE" > "$c"
    expect_reject "missing llama-debug" "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"

    # Mutant 4: empty patch file must FAIL (anti-vacuity)
    : > "$p"
    expect_reject "empty patch" "$c" "$p" "$m"
    cp "$PATCH_FILE" "$p"

    # Mutant 5: missing Makefile target must FAIL
    : > "$m"
    expect_reject "empty Makefile" "$c" "$p" "$m"

    pass "self-test: all 5 known-bad mutants rejected"
}

case "${1:-}" in
    --check)
        check_bundle "${2:?}" "${3:?}" "${4:?}"
        ;;
    --self-test)
        run_self_test
        ;;
    "")
        check_bundle "$FORJAR_FILE" "$PATCH_FILE" "$MAKEFILE"
        pass "qwen4-oracle forjar config, patch, and Makefile verified"
        run_self_test
        ;;
    *)
        printf 'usage: %s [--self-test]\n' "$0" >&2
        exit 2
        ;;
esac
