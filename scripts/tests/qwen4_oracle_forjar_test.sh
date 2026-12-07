#!/usr/bin/env bash
# qwen4_oracle_forjar_test.sh -- verify QWEN4-001 P0-A step 3 gx10 oracle config & patch (#8080).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORACLE_DIR="${REPO_ROOT}/scripts/qwen4-oracle"
FORJAR_FILE="${ORACLE_DIR}/forjar.yaml"
PATCH_FILE="${ORACLE_DIR}/eval-callback-bin-dump.patch"
MAKEFILE="${REPO_ROOT}/Makefile"
PIN_COMMIT="74e7f44650e264c311e777cd894e24f9847dc050"
NEW_DIR='${HOME}/src/llama.cpp-74e7f4465'

fail() { printf 'FAIL  %s\n' "$1" >&2; exit 1; }
pass() { printf 'ok    %s\n' "$1"; }

check_forjar_reconverge() {
    local cfg="$1" td snippet origin src p1 p2 c1 c2
    td="$(mktemp -d)"
    snippet="$td/reconverge.sh"
    awk '
        /git -C "\$\{SRC_DIR\}" fetch/ { cap = 1 }
        cap && /cmake -S "\$\{SRC_DIR\}"/ { cap = 0 }
        cap { sub(/^      /, ""); print }
    ' "$cfg" > "$snippet"
    if [ ! -s "$snippet" ]; then
        rm -rf "${td:?}"
        fail "forjar config missing git fetch/checkout/apply block"
    fi

    origin="$td/origin.git"
    src="$td/work"
    git init -q --bare "$origin" >/dev/null 2>&1
    git clone -q "$origin" "$td/seed" >/dev/null 2>&1
    git -C "$td/seed" config user.email "test@example.com"
    git -C "$td/seed" config user.name "Test"
    mkdir -p "$td/seed/common"
    printf 'line1\nline2\nline3\n' > "$td/seed/common/debug.cpp"
    git -C "$td/seed" add common/debug.cpp
    git -C "$td/seed" commit -q -m "c1" >/dev/null 2>&1
    c1="$(git -C "$td/seed" rev-parse HEAD)"
    git -C "$td/seed" push -q origin HEAD:refs/heads/main >/dev/null 2>&1

    printf 'line1\nline2\nline3\nline4\n' > "$td/seed/common/debug.cpp"
    git -C "$td/seed" commit -q -am "c2" >/dev/null 2>&1
    c2="$(git -C "$td/seed" rev-parse HEAD)"
    git -C "$td/seed" push -q origin HEAD:refs/heads/main >/dev/null 2>&1

    p1="$td/v1.patch"
    p2="$td/v2.patch"
    cat > "$p1" <<'EOF'
diff --git a/common/debug.cpp b/common/debug.cpp
--- a/common/debug.cpp
+++ b/common/debug.cpp
@@ -1,3 +1,4 @@
 line1
+patch_v1
 line2
 line3
EOF
    cat > "$p2" <<'EOF'
diff --git a/common/debug.cpp b/common/debug.cpp
--- a/common/debug.cpp
+++ b/common/debug.cpp
@@ -1,3 +1,4 @@
 line1
+patch_v2
 line2
 line3
EOF

    git clone -q "$origin" "$src" >/dev/null 2>&1
    if ! (
        set -euo pipefail
        export SRC_DIR="$src"
        # 1. Initial converge at c1 + p1
        COMMIT="$c1" PATCH="$p1" bash -euo pipefail "$snippet"
        grep -Fq 'patch_v1' "$src/common/debug.cpp"
        # 2. Idempotent re-run at c1 + p1
        COMMIT="$c1" PATCH="$p1" bash -euo pipefail "$snippet"
        grep -Fq 'patch_v1' "$src/common/debug.cpp"
        # 3. Patch update on dirty tree at same commit c1 + p2
        COMMIT="$c1" PATCH="$p2" bash -euo pipefail "$snippet"
        grep -Fq 'patch_v2' "$src/common/debug.cpp"
        ! grep -Fq 'patch_v1' "$src/common/debug.cpp"
        # 4. Commit update on dirty tree to c2 + p2
        COMMIT="$c2" PATCH="$p2" bash -euo pipefail "$snippet"
        test "$(git -C "$src" rev-parse HEAD)" = "$c2"
        grep -Fq 'patch_v2' "$src/common/debug.cpp"
        grep -Fq 'line4' "$src/common/debug.cpp"
    ) >/dev/null 2>&1; then
        rm -rf "${td:?}"
        fail "forjar patch/commit re-convergence failed"
    fi
    rm -rf "${td:?}"
}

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

    # 2. Must NEVER touch ~/llama.cpp or /home/noah/llama.cpp, or stage patch under /var/tmp
    if grep -Eq '(~|\$HOME|\$\{HOME\}|/home/noah)/llama\.cpp(/|[[:space:]]|"|'"'"'|$)' "$cfg"; then
        fail "forjar config touches forbidden ~/llama.cpp path"
    fi
    if grep -Fq '/var/tmp/' "$cfg"; then
        fail "forjar config must not stage patch under /var/tmp"
    fi

    # 3. CUDA sm_121 build including llama-eval-callback and llama-debug
    grep -Fq -- '-DGGML_CUDA=ON' "$cfg" || fail "forjar config missing -DGGML_CUDA=ON"
    grep -Fq -- '-DCMAKE_CUDA_ARCHITECTURES=121' "$cfg" || fail "forjar config missing -DCMAKE_CUDA_ARCHITECTURES=121"
    grep -Fq -- '-DLLAMA_BUILD_EXAMPLES=ON' "$cfg" || fail "forjar config missing -DLLAMA_BUILD_EXAMPLES=ON"
    grep -Fq 'llama-eval-callback' "$cfg" || fail "forjar config missing llama-eval-callback target"
    grep -Fq 'llama-debug' "$cfg" || fail "forjar config missing llama-debug target"
    grep -Fq 'eval-callback-bin-dump.patch' "$cfg" || fail "forjar config does not reference eval-callback-bin-dump.patch"

    # 3b. Re-convergence on patch update and commit update (behavioral git check)
    check_forjar_reconverge "$cfg"

    # 4. Patch is a unified diff for common/debug.cpp writing full binary tensors safely
    grep -Fq -- '--- a/common/debug.cpp' "$patch" || fail "patch missing --- a/common/debug.cpp header"
    grep -Fq -- '+++ b/common/debug.cpp' "$patch" || fail "patch missing +++ b/common/debug.cpp header"
    grep -Fq 'LLAMA_EVAL_DUMP_DIR' "$patch" || fail "patch missing LLAMA_EVAL_DUMP_DIR trigger"
    grep -Fq 'fwrite' "$patch" || fail "patch missing binary fwrite"
    grep -Fq 'manifest.tsv' "$patch" || fail "patch missing manifest.tsv writer"
    grep -Fq 'std::error_code' "$patch" || fail "patch missing std::error_code for non-throwing create_directories"
    grep -Eq 'create_directories\([^)]*ec\)' "$patch" || fail "patch must use error_code create_directories overload"
    grep -Fq 'directory_iterator(env, ec)' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Fq 'name == "manifest.tsv"' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Fq 'name == "DUMP_INCOMPLETE"' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Fq '== ".f32"' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Fq 'pimpl->dump_failed = true;' "$patch" || fail "patch must latch pimpl->dump_failed on mid-run dump failure"
    grep -Fq 'common_debug_mark_dump_incomplete(' "$patch" || fail "patch must prevent partial dump manifest publication and exit non-zero on failure"
    grep -Fq 'manifest.tsv.tmp' "$patch" || fail "patch must prevent partial dump manifest publication and exit non-zero on failure"
    grep -Fq 'std::filesystem::rename(' "$patch" || fail "patch must prevent partial dump manifest publication and exit non-zero on failure"
    grep -Fq 'std::_Exit(1)' "$patch" || fail "patch must prevent partial dump manifest publication and exit non-zero on failure"

    # 5. forjar validate + lint (no remote connection)
    forjar validate --deny-unknown-fields --check-templates -f "$cfg" >/dev/null || fail "forjar validate failed on $cfg"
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
    grep -Fq "$want" <<<"$out" || fail "self-test: $label rejected for wrong reason: $out"
}

run_self_test() {
    TD="$(mktemp -d)"
    trap 'rm -rf "${TD:?}"' EXIT
    local c="$TD/forjar.yaml" p="$TD/eval-callback-bin-dump.patch" m="$TD/Makefile"
    cp "$FORJAR_FILE" "$c"; cp "$PATCH_FILE" "$p"; cp "$MAKEFILE" "$m"
    # Mutants 1-5: forjar.yaml rules (each keeps earlier checks passing so its own rule fires)
    { cat "$FORJAR_FILE"; printf '# /home/noah/llama.cpp\n'; } > "$c"
    expect_reject 'forbidden-llama-dir' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    sed "s|$PIN_COMMIT|0000000000000000000000000000000000000000|g" "$FORJAR_FILE" > "$c"
    expect_reject 'wrong-commit' 'missing pinned commit' "$c" "$p" "$m"
    sed 's/llama-debug/llama-other/g' "$FORJAR_FILE" > "$c"
    expect_reject 'missing-llama-debug' 'missing llama-debug target' "$c" "$p" "$m"
    sed 's|/home/{{machine\.gx10\.user}}/src/qwen4-oracle|/var/''tmp/qwen4-oracle|g' "$FORJAR_FILE" > "$c"
    expect_reject 'var-tmp-staging' 'must not stage patch under /var/tmp' "$c" "$p" "$m"
    sed 's/checkout --force --detach/checkout --detach/g' "$FORJAR_FILE" > "$c"
    expect_reject 'non-reconverging-patch' 'forjar patch/commit re-convergence failed' "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"
    # Mutants 6-11: patch rules
    : > "$p"
    expect_reject 'empty-patch' 'patch missing --- a/common/debug.cpp header' "$c" "$p" "$m"
    sed 's/std::error_code/int/g' "$PATCH_FILE" > "$p"
    expect_reject 'missing-error-code-type' 'missing std::error_code' "$c" "$p" "$m"
    sed 's/create_directories(env, ec)/create_directories(env)/g' "$PATCH_FILE" > "$p"
    expect_reject 'throwing-create-dirs' 'must use error_code create_directories overload' "$c" "$p" "$m"
    sed 's/name == "manifest.tsv" || //g' "$PATCH_FILE" > "$p"
    expect_reject 'mix-runs-guard-manifest' 'guard against mixing runs' "$c" "$p" "$m"
    sed 's/pimpl->dump_failed = true;//g' "$PATCH_FILE" > "$p"
    expect_reject 'unlatched-mid-run-fail' 'must latch pimpl->dump_failed' "$c" "$p" "$m"
    sed 's/manifest\.tsv\.tmp/manifest.tsv/g' "$PATCH_FILE" > "$p"
    expect_reject 'unmarked-partial-dump' 'prevent partial dump manifest publication' "$c" "$p" "$m"
    cp "$PATCH_FILE" "$p"
    # Mutant 12: Makefile target rule
    : > "$m"
    expect_reject 'empty-Makefile' 'Makefile missing qwen4-oracle-gx10 target' "$c" "$p" "$m"
    pass "self-test: all 12 known-bad mutants rejected by expected rules"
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
