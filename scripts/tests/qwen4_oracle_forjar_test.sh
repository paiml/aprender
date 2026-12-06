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
    grep -Fq 'std::error_code' "$patch" || fail "patch missing std::error_code for non-throwing create_directories"
    grep -Eq 'create_directories\([^)]*ec\)' "$patch" || fail "patch must use error_code create_directories overload"
    grep -Fq 'directory_iterator(env, ec)' "$patch" && grep -Fq '== ".f32"' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv or .f32"

    # 5. forjar validate + lint (no remote connection)
    forjar validate --deny-unknown-fields -f "$cfg" >/dev/null || fail "forjar validate failed on $cfg"
    forjar lint -f "$cfg" >/dev/null || fail "forjar lint failed on $cfg"

    # 6. Makefile exposes qwen4-oracle-gx10 target
    grep -Eq '^qwen4-oracle-gx10:' "$mk" || fail "Makefile missing qwen4-oracle-gx10 target"
    grep -Fq 'scripts/qwen4-oracle/forjar.yaml' "$mk" || fail "Makefile target not wired to scripts/qwen4-oracle/forjar.yaml"
}

expect_reject() {
    local label="$1" want="$2" c="$3" p="$4" m="$5" out
    if out="$(bash "$0" --check "$c" "$p" "$m" 2>&1)"; then
        fail "self-test: $label mutant was not rejected"
    fi
    printf '%s\n' "$out" | grep -Fq "$want" || fail "self-test: $label rejected for wrong reason: $out"
}

run_self_test() {
    TD="$(mktemp -d)"
    trap 'rm -rf "${TD:?}"' EXIT
    local c="$TD/forjar.yaml" p="$TD/eval-callback-bin-dump.patch" m="$TD/Makefile"
    cp "$FORJAR_FILE" "$c"; cp "$PATCH_FILE" "$p"; cp "$MAKEFILE" "$m"
    # Mutants 1-3: forjar.yaml rules (each keeps earlier checks passing so its own rule fires)
    { cat "$FORJAR_FILE"; printf '# /home/noah/llama.cpp\n'; } > "$c"
    expect_reject 'forbidden-llama-dir' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    sed "s|$PIN_COMMIT|0000000000000000000000000000000000000000|g" "$FORJAR_FILE" > "$c"
    expect_reject 'wrong-commit' 'missing pinned commit' "$c" "$p" "$m"
    sed 's/llama-debug/llama-other/g' "$FORJAR_FILE" > "$c"
    expect_reject 'missing-llama-debug' 'missing llama-debug target' "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"
    # Mutants 4-6: patch rules (anti-vacuity, non-throwing create_directories, rerun mix-runs guard)
    : > "$p"
    expect_reject 'empty-patch' 'patch missing --- a/common/debug.cpp header' "$c" "$p" "$m"
    sed 's/std::error_code/int/g' "$PATCH_FILE" > "$p"
    expect_reject 'throwing-create-dirs' 'missing std::error_code' "$c" "$p" "$m"
    sed 's/directory_iterator(env, ec)/directory_iterator(env)/g' "$PATCH_FILE" > "$p"
    expect_reject 'mix-runs-guard' 'guard against mixing runs' "$c" "$p" "$m"
    cp "$PATCH_FILE" "$p"
    # Mutant 7: Makefile target rule
    : > "$m"
    expect_reject 'empty-Makefile' 'Makefile missing qwen4-oracle-gx10 target' "$c" "$p" "$m"
    pass "self-test: all 7 known-bad mutants rejected by expected rules"
}

command -v forjar >/dev/null 2>&1 || fail "forjar binary not found on PATH; install forjar before running this test"

case "${1:-}" in
    --check)     check_bundle "${2:?}" "${3:?}" "${4:?}" ;;
    --self-test) run_self_test ;;
    "")          check_bundle "$FORJAR_FILE" "$PATCH_FILE" "$MAKEFILE"
                 pass "qwen4-oracle forjar config, patch, and Makefile verified"
                 run_self_test ;;
    *)           printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2 ;;
esac
