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
# Any char that cannot continue a path segment (/, space, quote, ;, &, ), |, ...) or EOL terminates the forbidden dir.
FORBIDDEN_LLAMA_RE='(~|\$HOME|\$\{HOME\}|/home/[^/[:space:]]+)/llama\.cpp([^A-Za-z0-9._-]|$)'
CB_EVAL_HUNK_RE='^@@ .* @@ bool common_debug_cb_eval[(]'

fail() { printf 'FAIL  %s\n' "$1" >&2; exit 1; }
pass() { printf 'ok    %s\n' "$1"; }

# Print only the patch lines that belong to the body of common_debug_cb_eval in common/debug.cpp:
# hunks whose @@ function context is common_debug_cb_eval (or that start at its definition line),
# ending at the next diff/hunk header or the function's closing brace.
cb_eval_body() {
    awk -v hunk_re="$CB_EVAL_HUNK_RE" '
        /^diff --git / { file = $0; cap = 0; next }
        file !~ / b\/common\/debug\.cpp$/ { next }
        /^@@ / { cap = ($0 ~ hunk_re); next }
        /^[ +]bool common_debug_cb_eval\(/ { cap = 1; next }
        cap && /^[ +]}[[:space:]]*$/ { cap = 0; next }
        cap { print }
    ' "$1"
}

check_forjar_reconverge() {
    local cfg="$1" td snippet verify origin src p1 p2 c1 c2
    td="$(mktemp -d)"
    snippet="$td/reconverge.sh"
    verify="$td/verify.sh"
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
    printf 'extra_clean\n' > "$td/seed/common/extra.cpp"
    git -C "$td/seed" add common/debug.cpp common/extra.cpp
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
diff --git a/common/extra.cpp b/common/extra.cpp
--- a/common/extra.cpp
+++ b/common/extra.cpp
@@ -1 +1,2 @@
 extra_clean
+dropped_hunk_v1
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

    cat > "$verify" <<'EOF'
set -euo pipefail
src="$1" snippet="$2" c1="$3" c2="$4" p1="$5" p2="$6"
export SRC_DIR="$src"
# 1. Initial converge at c1 + p1 (touches debug.cpp + extra.cpp)
COMMIT="$c1" PATCH="$p1" bash -euo pipefail "$snippet"
grep -Fq 'patch_v1' "$src/common/debug.cpp"
grep -Fq 'dropped_hunk_v1' "$src/common/extra.cpp"
# 2. Idempotent re-run at c1 + p1
COMMIT="$c1" PATCH="$p1" bash -euo pipefail "$snippet"
grep -Fq 'patch_v1' "$src/common/debug.cpp"
# 3. Patch update on dirty tree at same commit c1 + p2 (replaces hunk AND drops extra.cpp hunk)
COMMIT="$c1" PATCH="$p2" bash -euo pipefail "$snippet"
grep -Fq 'patch_v2' "$src/common/debug.cpp"
if grep -Fq 'patch_v1' "$src/common/debug.cpp"; then exit 1; fi
if grep -Fq 'dropped_hunk_v1' "$src/common/extra.cpp"; then exit 1; fi
# 4. Unrelated local edit on tracked file while HEAD==c1 and p2 still reverse-applies must be wiped
printf 'stray_local_edit\n' >> "$src/common/extra.cpp"
COMMIT="$c1" PATCH="$p2" bash -euo pipefail "$snippet"
grep -Fq 'patch_v2' "$src/common/debug.cpp"
if grep -Fq 'stray_local_edit' "$src/common/extra.cpp"; then exit 1; fi
# 5. Commit update on dirty tree to c2 + p2
COMMIT="$c2" PATCH="$p2" bash -euo pipefail "$snippet"
test "$(git -C "$src" rev-parse HEAD)" = "$c2"
grep -Fq 'patch_v2' "$src/common/debug.cpp"
grep -Fq 'line4' "$src/common/debug.cpp"
EOF

    git clone -q "$origin" "$src" >/dev/null 2>&1
    # Run in a child bash process so errexit is NOT disabled by the if-condition context.
    if ! bash -euo pipefail "$verify" "$src" "$snippet" "$c1" "$c2" "$p1" "$p2" >/dev/null 2>&1; then
        rm -rf "${td:?}"
        fail "forjar patch/commit re-convergence failed"
    fi
    rm -rf "${td:?}"
}

# Apply the real common/debug.{h,cpp} hunks of the patch onto minimal llama.cpp stubs,
# compile with g++ -std=c++17, and verify runtime behavior:
#   1. .f32 element order (i3,i2,i1,i0) & conversion, sanitized filename, manifest.tsv row,
#      DUMP_INCOMPLETE created on init and removed only after finalize_dump()
#   2. empty-dump refusal (finalize_dump() == false, no manifest.tsv, DUMP_INCOMPLETE kept)
#   3. stale-directory refusal (pre-existing manifest.tsv / .f32 / DUMP_INCOMPLETE)
#   4. unset LLAMA_EVAL_DUMP_DIR no-op (finalize_dump() == true, writes nothing)
#   5. idempotent finalize_dump()
check_patch_cpp_behavior() {
    local patch="$1" td
    td="$(mktemp -d)"
    mkdir -p "$td/common"

    cat > "$td/common/log.h" <<'EOF'
#pragma once
#include <cstdio>
#define LOG_ERR(...) do { std::fprintf(stderr, __VA_ARGS__); } while (0)
EOF

    cat > "$td/common/common.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

enum ggml_type {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
};

struct ggml_tensor {
    ggml_type type;
    int64_t ne[4];
    size_t nb[4];
    void * data;
    char name[64];
};

struct common_params {
    bool (*cb_eval)(struct ggml_tensor *, bool, void *) = nullptr;
    void * cb_eval_user_data = nullptr;
};

static inline int64_t ggml_nelements(const ggml_tensor * t) {
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}

static inline const char * ggml_type_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return "f32";
        case GGML_TYPE_F16: return "f16";
        case GGML_TYPE_Q4_0: return "q4_0";
    }
    return "unknown";
}

static inline bool ggml_is_quantized(ggml_type type) {
    return type == GGML_TYPE_Q4_0;
}

static inline float common_ggml_get_float_value(
    const uint8_t * data, ggml_type type, const size_t * nb,
    int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const size_t off = static_cast<size_t>(i3) * nb[3]
                     + static_cast<size_t>(i2) * nb[2]
                     + static_cast<size_t>(i1) * nb[1]
                     + static_cast<size_t>(i0) * nb[0];
    if (type == GGML_TYPE_F32) {
        float v = 0.0f;
        std::memcpy(&v, data + off, sizeof(float));
        return v;
    }
    if (type == GGML_TYPE_F16) {
        int16_t raw = 0;
        std::memcpy(&raw, data + off, sizeof(int16_t));
        return static_cast<float>(raw) * 0.5f;
    }
    return 0.0f;
}
EOF

    cat > "$td/common/debug.h" <<'EOF'
#pragma once
#include "common.h"
#include <memory>
#include <string>
#include <vector>

bool common_debug_cb_eval(struct ggml_tensor * t, bool ask, void * user_data);

struct common_debug_cb_user_data {
    struct impl;
    std::unique_ptr<impl> pimpl;

    common_debug_cb_user_data();
    ~common_debug_cb_user_data();
    common_debug_cb_user_data(const common_debug_cb_user_data &) = delete;
    common_debug_cb_user_data & operator=(const common_debug_cb_user_data &) = delete;

    common_debug_cb_user_data(common_params & params, const std::vector<std::string> & filter_patterns, bool abort_on_nan = false);
};
EOF

    cat > "$td/common/debug.cpp" <<'EOF'
#include "debug.h"

#include "common.h"
#include "log.h"

#include <cmath>
#include <regex>
#include <string>
#include <vector>

struct common_debug_cb_user_data::impl {
    std::vector<uint8_t>    data;
    std::vector<std::regex> tensor_filters;
    bool                    abort_on_nan{false};
};

common_debug_cb_user_data::common_debug_cb_user_data() : pimpl(std::make_unique<impl>()) {}
common_debug_cb_user_data::~common_debug_cb_user_data() = default;

common_debug_cb_user_data::common_debug_cb_user_data(
    common_params & params, const std::vector<std::string> & filter_patterns, bool abort_on_nan)
    : pimpl(std::make_unique<impl>()) {
    pimpl->abort_on_nan = abort_on_nan;
    for (const auto & pat : filter_patterns) {
        pimpl->tensor_filters.emplace_back(pat);
    }
    params.cb_eval           = common_debug_cb_eval;
    params.cb_eval_user_data = this;
}

static std::string common_ggml_ne_string(const ggml_tensor * t) {
    std::string str;
    (void) t;
    return str;
}

static void common_debug_print_tensor(uint8_t * data, ggml_type type, const int64_t * ne, const size_t * nb, int64_t n, bool abort_on_nan) {
    (void) data; (void) type; (void) ne; (void) nb; (void) n; (void) abort_on_nan;
    if (false) {
        (void) common_ggml_ne_string(nullptr);
    }
}

/**
 * GGML operations callback during the graph execution.
 *
 */
bool common_debug_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = static_cast<common_debug_cb_user_data *>(user_data);
    auto & pimpl = cb_data->pimpl;
    if (ask) {
        return true;  // Always retrieve data
    }

    bool matches_filter = pimpl->tensor_filters.empty();

    for (const auto & re : pimpl->tensor_filters) {
        if (std::regex_search(t->name, re)) {
            matches_filter = true;
            break;
        }
    }
    const bool is_host = true;

    if (!ggml_is_quantized(t->type) && matches_filter) {
        uint8_t * data = is_host ? (uint8_t *) t->data : pimpl->data.data();
        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);
    }

    return true;
}
EOF

    cat > "$td/test_driver.cpp" <<'EOF'
#include "common/debug.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<float> read_f32(const fs::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    assert(ifs.good());
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    assert(sz >= 0 && (sz % static_cast<std::streamoff>(sizeof(float))) == 0);
    ifs.seekg(0, std::ios::beg);
    std::vector<float> out(static_cast<size_t>(sz) / sizeof(float));
    if (!out.empty()) {
        ifs.read(reinterpret_cast<char *>(out.data()), sz);
        assert(ifs.good());
    }
    return out;
}

static std::string read_text(const fs::path & p) {
    std::ifstream ifs(p);
    assert(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    const fs::path base(argv[1]);

    // Case 1: unset LLAMA_EVAL_DUMP_DIR is a clean no-op
    ::unsetenv("LLAMA_EVAL_DUMP_DIR");
    {
        common_params params;
        common_debug_cb_user_data cb(params, {});
        float raw[2] = {1.0f, 2.0f};
        ggml_tensor t{};
        t.type = GGML_TYPE_F32;
        t.ne[0] = 2; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0] = sizeof(float); t.nb[1] = 8; t.nb[2] = 8; t.nb[3] = 8;
        t.data = raw;
        std::snprintf(t.name, sizeof(t.name), "noop_tensor");
        assert(common_debug_cb_eval(&t, false, &cb));
        assert(cb.finalize_dump());
        assert(cb.finalize_dump()); // idempotent
    }

    // Case 2: normal dump verifies .f32 order/conversion, sanitized name, manifest.tsv, DUMP_INCOMPLETE lifecycle, idempotent finalize
    const fs::path d_ok = base / "ok";
    ::setenv("LLAMA_EVAL_DUMP_DIR", d_ok.c_str(), 1);
    {
        common_params params;
        common_debug_cb_user_data cb(params, {});
        assert(fs::exists(d_ok / "DUMP_INCOMPLETE"));
        assert(!fs::exists(d_ok / "manifest.tsv"));

        // 2x2 F32 with non-trivial stride (ne[0]=2, ne[1]=2; expected order i0 fastest: [10,20,30,40])
        float f32_buf[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        ggml_tensor t0{};
        t0.type = GGML_TYPE_F32;
        t0.ne[0] = 2; t0.ne[1] = 2; t0.ne[2] = 1; t0.ne[3] = 1;
        t0.nb[0] = sizeof(float);
        t0.nb[1] = 2 * sizeof(float);
        t0.nb[2] = 4 * sizeof(float);
        t0.nb[3] = 4 * sizeof(float);
        t0.data = f32_buf;
        std::snprintf(t0.name, sizeof(t0.name), "blk.0/attn:q");
        assert(common_debug_cb_eval(&t0, true, &cb));
        assert(common_debug_cb_eval(&t0, false, &cb));

        // F16 conversion check (scaled int16 stub: 3 -> 1.5f, -4 -> -2.0f)
        int16_t f16_buf[2] = {3, -4};
        ggml_tensor t1{};
        t1.type = GGML_TYPE_F16;
        t1.ne[0] = 2; t1.ne[1] = 1; t1.ne[2] = 1; t1.ne[3] = 1;
        t1.nb[0] = sizeof(int16_t);
        t1.nb[1] = 2 * sizeof(int16_t);
        t1.nb[2] = 2 * sizeof(int16_t);
        t1.nb[3] = 2 * sizeof(int16_t);
        t1.data = f16_buf;
        std::snprintf(t1.name, sizeof(t1.name), "norm");
        assert(common_debug_cb_eval(&t1, false, &cb));

        // Before finalize_dump: marker still exists, manifest.tsv not yet published
        assert(fs::exists(d_ok / "DUMP_INCOMPLETE"));
        assert(!fs::exists(d_ok / "manifest.tsv"));

        assert(cb.finalize_dump());
        assert(cb.finalize_dump()); // idempotent
        assert(!fs::exists(d_ok / "DUMP_INCOMPLETE"));
        assert(!fs::exists(d_ok / "manifest.tsv.tmp"));
        assert(fs::exists(d_ok / "manifest.tsv"));

        const auto v0 = read_f32(d_ok / "000000_blk.0_attn_q.f32");
        assert(v0.size() == 4);
        assert(v0[0] == 10.0f && v0[1] == 20.0f && v0[2] == 30.0f && v0[3] == 40.0f);

        const auto v1 = read_f32(d_ok / "000001_norm.f32");
        assert(v1.size() == 2);
        assert(std::fabs(v1[0] - 1.5f) < 1e-6f && std::fabs(v1[1] + 2.0f) < 1e-6f);

        const std::string manifest = read_text(d_ok / "manifest.tsv");
        const std::string want =
            "000000\tblk.0/attn:q\tf32\t2\t2\t1\t1\t000000_blk.0_attn_q.f32\n"
            "000001\tnorm\tf16\t2\t1\t1\t1\t000001_norm.f32\n";
        assert(manifest == want);
    }

    // Case 3: stale directory refusal (reusing d_ok which already has manifest.tsv and .f32)
    ::setenv("LLAMA_EVAL_DUMP_DIR", d_ok.c_str(), 1);
    {
        common_params params;
        common_debug_cb_user_data cb(params, {});
        float raw[1] = {99.0f};
        ggml_tensor t{};
        t.type = GGML_TYPE_F32;
        t.ne[0] = 1; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0] = sizeof(float); t.nb[1] = 4; t.nb[2] = 4; t.nb[3] = 4;
        t.data = raw;
        std::snprintf(t.name, sizeof(t.name), "stale_write");
        assert(!common_debug_cb_eval(&t, false, &cb));
        assert(!cb.finalize_dump());
        assert(!cb.finalize_dump()); // idempotent failure
        assert(!fs::exists(d_ok / "000000_stale_write.f32"));
    }

    // Case 4: empty-dump refusal (no tensors captured -> finalize_dump() returns false, DUMP_INCOMPLETE kept, no manifest.tsv)
    const fs::path d_empty = base / "empty";
    ::setenv("LLAMA_EVAL_DUMP_DIR", d_empty.c_str(), 1);
    {
        common_params params;
        common_debug_cb_user_data cb(params, {"^never_matches$"});
        assert(fs::exists(d_empty / "DUMP_INCOMPLETE"));
        assert(!cb.finalize_dump());
        assert(!cb.finalize_dump()); // idempotent failure
        assert(fs::exists(d_empty / "DUMP_INCOMPLETE"));
        assert(!fs::exists(d_empty / "manifest.tsv"));
    }

    // Case 5: stale directory with pre-existing DUMP_INCOMPLETE is refused
    ::setenv("LLAMA_EVAL_DUMP_DIR", d_empty.c_str(), 1);
    {
        common_params params;
        common_debug_cb_user_data cb(params, {});
        assert(!cb.finalize_dump());
    }

    return 0;
}
EOF

    if ! git -C "$td" apply --include=common/debug.h --include=common/debug.cpp "$patch" >/dev/null 2>&1; then
        rm -rf "${td:?}"
        fail "patch failed to apply cleanly to common/debug.{h,cpp} stubs"
    fi
    if ! g++ -std=c++17 -Wall -Wextra -Werror -I"$td" -I"$td/common" "$td/common/debug.cpp" "$td/test_driver.cpp" -o "$td/test_driver" >/dev/null 2>&1; then
        rm -rf "${td:?}"
        fail "patched common/debug.{h,cpp} failed to compile with g++ -std=c++17"
    fi
    if ! "$td/test_driver" "$td/runs" >/dev/null 2>&1; then
        rm -rf "${td:?}"
        fail "patched common/debug.{h,cpp} runtime behavioral test failed"
    fi
    rm -rf "${td:?}"
}

check_bundle() {
    local cfg="$1" patch="$2" mk="$3" expanded cb_body
    [ -f "$cfg" ] || fail "missing forjar config: $cfg"
    [ -f "$patch" ] || fail "missing patch file: $patch"
    [ -f "$mk" ] || fail "missing Makefile: $mk"

    # 1. Host gx10 (aarch64) and exact pinned commit in a NEW directory
    grep -Eq '^[[:space:]]*hostname:[[:space:]]*gx10([[:space:]]|$)' "$cfg" || fail "forjar config does not target host gx10"
    grep -Eq '^[[:space:]]*arch:[[:space:]]*aarch64([[:space:]]|$)' "$cfg" || fail "forjar config missing aarch64 arch for gx10"
    grep -Fq "$PIN_COMMIT" "$cfg" || fail "forjar config missing pinned commit $PIN_COMMIT"
    grep -Fq 'ggml-org/llama.cpp' "$cfg" || fail "forjar config missing ggml-org/llama.cpp repo"
    grep -Fq "$NEW_DIR" "$cfg" || fail "forjar config missing new checkout dir $NEW_DIR"

    # 2. Must NEVER touch ~/llama.cpp, /home/<user>/llama.cpp (including templates), or stage under /var/tmp
    if grep -Eq "$FORBIDDEN_LLAMA_RE" "$cfg"; then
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

    # 3b. Re-convergence on patch update, dropped hunk, stray edit, and commit update
    check_forjar_reconverge "$cfg"

    # 4. Patch is a valid unified diff for common/debug.{h,cpp} and both oracle binaries with explicit finalize_dump()
    grep -Fq -- '--- a/common/debug.h' "$patch" || fail "patch missing --- a/common/debug.h header"
    grep -Fq -- '+++ b/common/debug.h' "$patch" || fail "patch missing +++ b/common/debug.h header"
    grep -Fq -- '--- a/common/debug.cpp' "$patch" || fail "patch missing --- a/common/debug.cpp header"
    grep -Fq -- '+++ b/common/debug.cpp' "$patch" || fail "patch missing +++ b/common/debug.cpp header"
    grep -Fq -- '--- a/examples/eval-callback/eval-callback.cpp' "$patch" || fail "patch missing eval-callback.cpp header"
    grep -Fq -- '--- a/examples/debug/debug.cpp' "$patch" || fail "patch missing examples/debug/debug.cpp header"
    git apply --stat "$patch" >/dev/null 2>&1 || fail "patch failed git apply --stat (malformed unified diff or hunk counts)"
    grep -Eq '^\+[[:space:]]*bool finalize_dump\(\);' "$patch" || fail "patch missing finalize_dump declaration in common/debug.h"
    grep -Eq '^\+[[:space:]]*bool common_debug_cb_user_data::finalize_dump\(\) \{' "$patch" || fail "patch missing finalize_dump definition in common/debug.cpp"
    grep -Eq '^\+[[:space:]]*if \(!cb_data\.finalize_dump\(\)\) \{' "$patch" || fail "patch must check cb_data.finalize_dump() after eval-callback run succeeds"
    grep -Eq '^\+[[:space:]]*if \(cb_data && !cb_data->finalize_dump\(\)\) \{' "$patch" || fail "patch must check cb_data->finalize_dump() after llama-debug run succeeds"
    if grep -Eq '^\+[[:space:]]*~impl\(\)' "$patch"; then
        fail "patch must not publish manifest.tsv from ~impl(); require explicit finalize_dump()"
    fi
    grep -Eq '^\+[[:space:]]*if \(.*std::getenv\("LLAMA_EVAL_DUMP_DIR"\)' "$patch" || fail "patch missing LLAMA_EVAL_DUMP_DIR trigger"
    grep -Eq '^\+[[:space:]]*.*std::fwrite\(' "$patch" || fail "patch missing binary fwrite"
    grep -Eq '^\+[[:space:]]*std::error_code[[:space:]]+ec;' "$patch" || fail "patch missing std::error_code for non-throwing create_directories"
    grep -Eq '^\+[[:space:]]*std::filesystem::create_directories\(env,[[:space:]]*ec\);' "$patch" || fail "patch must use error_code create_directories overload"
    grep -Eq '^\+[[:space:]]*for \(.*std::filesystem::directory_iterator\(env,[[:space:]]*ec\)' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Eq '^\+[[:space:]]*if \(name == "manifest\.tsv" \|\| name == "manifest\.tsv\.tmp" \|\| name == "DUMP_INCOMPLETE" \|\| name\.extension\(\) == "\.f32"\)' "$patch" || fail "patch must guard against mixing runs on existing manifest.tsv, DUMP_INCOMPLETE, or .f32"
    grep -Eq '^\+[[:space:]]*if \(!common_debug_mark_dump_incomplete\(env\)\)' "$patch" || fail "patch must write DUMP_INCOMPLETE marker before dumping begins"
    grep -Eq '^\+[[:space:]]*if \(std::fclose\(marker_f\) != 0 \|\| !marker_ok\) \{' "$patch" || fail "patch must check fclose and fputs on DUMP_INCOMPLETE marker"
    # Scope callback checks to the common_debug_cb_eval body: finalize_dump() has its own copies of both lines.
    cb_body="$(cb_eval_body "$patch")"
    [ -n "$cb_body" ] || fail "patch missing common_debug_cb_eval hunks in common/debug.cpp"
    grep -Eq '^\+[[:space:]]*if \(pimpl->dump_failed\) \{' <<<"$cb_body" || fail "patch must early-return false in common_debug_cb_eval when dump_failed is set"
    grep -Eq '^\+[[:space:]]*pimpl->dump_failed = true;' <<<"$cb_body" || fail "patch must latch pimpl->dump_failed in common_debug_cb_eval on mid-run dump failure"
    grep -Eq '^\+[[:space:]]*if \(std::fclose\(f\) != 0 \|\| !ok\) \{' "$patch" || fail "patch must check fclose and fwrite on .f32 writes"
    grep -Eq '^\+[[:space:]]*if \(pimpl->manifest_rows\.empty\(\)\) \{' "$patch" || fail "patch must fail closed when zero tensors are dumped"
    grep -Eq '^\+[[:space:]]*if \(std::fclose\(mf\) != 0 \|\| !mf_ok\) \{' "$patch" || fail "patch must check fclose and fwrite on manifest.tsv.tmp writes"
    grep -Eq '^\+[[:space:]]*const std::string tmp_path[[:space:]]*=[[:space:]]*pimpl->dump_dir \+ "/manifest\.tsv\.tmp";' "$patch" || fail "patch must stage manifest.tsv via manifest.tsv.tmp"
    grep -Eq '^\+[[:space:]]*std::filesystem::rename\(tmp_path,[[:space:]]*final_path,[[:space:]]*rename_ec\);' "$patch" || fail "patch must atomically rename manifest.tsv.tmp to manifest.tsv"
    grep -Eq '^\+[[:space:]]*if \(rename_ec\) \{' "$patch" || fail "patch must check rename error_code before completing"
    grep -Eq '^\+[[:space:]]*std::filesystem::remove\(marker_path,[[:space:]]*marker_ec\);' "$patch" || fail "patch must remove DUMP_INCOMPLETE only after manifest.tsv is published"
    grep -Eq '^\+[[:space:]]*if \(marker_ec\) \{' "$patch" || fail "patch must check DUMP_INCOMPLETE removal error_code"

    # 4b. Compile & execute the real patched common/debug.{h,cpp} hunks against behavioral assertions
    check_patch_cpp_behavior "$patch"

    # 5. forjar validate + lint + template-expanded forbidden-path check (no remote connection)
    forjar validate --deny-unknown-fields --check-templates -f "$cfg" >/dev/null || fail "forjar validate failed on $cfg"
    forjar lint -f "$cfg" >/dev/null || fail "forjar lint failed on $cfg"
    expanded="$(forjar show -f "$cfg")" || fail "forjar show failed on $cfg"
    if grep -Eq "$FORBIDDEN_LLAMA_RE" <<<"$expanded"; then
        fail "expanded forjar config touches forbidden ~/llama.cpp path"
    fi

    # 6. Makefile exposes qwen4-oracle-gx10 target
    grep -Eq '^qwen4-oracle-gx10:' "$mk" || fail "Makefile missing qwen4-oracle-gx10 target"
    grep -Fq 'scripts/qwen4-oracle/forjar.yaml' "$mk" || fail "Makefile target not wired to scripts/qwen4-oracle/forjar.yaml"
}

# Mutate exactly ONE occurrence of a fixed string inside common_debug_cb_eval (never /g across the file).
mutate_cb_eval_once() {
    local from="$1" to="$2" src="$3" dst="$4" before after
    awk -v hunk_re="$CB_EVAL_HUNK_RE" -v from="$from" -v to="$to" '
        /^diff --git / { cap = 0 }
        /^@@ / { cap = ($0 ~ hunk_re) }
        cap && !done && (i = index($0, from)) {
            $0 = substr($0, 1, i - 1) to substr($0, i + length(from)); done = 1
        }
        { print }
    ' "$src" > "$dst"
    before="$(grep -cF -- "$from" "$src" || true)"
    after="$(grep -cF -- "$from" "$dst" || true)"
    [ "$after" -eq $((before - 1)) ] || fail "self-test: cb_eval mutant must remove exactly one '$from' ($before -> $after)"
    [ "$after" -ge 1 ] || fail "self-test: cb_eval mutant must keep finalize_dump copies of '$from'"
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
    # Mutants 1-10: forjar.yaml rules (each keeps earlier checks passing so its own rule fires)
    { cat "$FORJAR_FILE"; printf '# /home/noah/llama.cpp\n'; } > "$c"
    expect_reject 'forbidden-llama-dir' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    { cat "$FORJAR_FILE"; printf '# /home/matt/llama.cpp\n'; } > "$c"
    expect_reject 'forbidden-matt-llama-dir' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    { cat "$FORJAR_FILE"; printf '# /home/{{machine.gx10.user}}/llama.cpp\n'; } > "$c"
    expect_reject 'forbidden-template-llama-dir' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    { cat "$FORJAR_FILE"; printf '# rm -rf ~/llama.cpp;\n'; } > "$c"
    expect_reject 'forbidden-llama-dir-semicolon' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    { cat "$FORJAR_FILE"; printf '# cd ~/llama.cpp&&make\n'; } > "$c"
    expect_reject 'forbidden-llama-dir-and' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    { cat "$FORJAR_FILE"; printf '# echo $(ls ~/llama.cpp)\n'; } > "$c"
    expect_reject 'forbidden-llama-dir-subshell' 'touches forbidden ~/llama.cpp path' "$c" "$p" "$m"
    sed "s|$PIN_COMMIT|0000000000000000000000000000000000000000|g" "$FORJAR_FILE" > "$c"
    expect_reject 'wrong-commit' 'missing pinned commit' "$c" "$p" "$m"
    sed 's/llama-debug/llama-other/g' "$FORJAR_FILE" > "$c"
    expect_reject 'missing-llama-debug' 'missing llama-debug target' "$c" "$p" "$m"
    sed 's|/home/{{machine\.gx10\.user}}/src/qwen4-oracle|/var/''tmp/qwen4-oracle|g' "$FORJAR_FILE" > "$c"
    expect_reject 'var-tmp-staging' 'must not stage patch under /var/tmp' "$c" "$p" "$m"
    sed 's/checkout --force --detach/checkout --detach/g' "$FORJAR_FILE" > "$c"
    expect_reject 'non-reconverging-patch' 'forjar patch/commit re-convergence failed' "$c" "$p" "$m"
    awk '
        /git -C "\$\{SRC_DIR\}" checkout --force --detach "\$\{COMMIT\}"/ {
            print "      if ! git -C \"${SRC_DIR}\" apply --reverse --check \"${PATCH}\" 2>/dev/null; then"
            print "        git -C \"${SRC_DIR}\" checkout --force --detach \"${COMMIT}\""
            next
        }
        /git -C "\$\{SRC_DIR\}" apply "\$\{PATCH\}"/ {
            print "        git -C \"${SRC_DIR}\" apply \"${PATCH}\""
            print "      fi"
            next
        }
        { print }
    ' "$FORJAR_FILE" > "$c"
    expect_reject 'conditional-skip-reset' 'forjar patch/commit re-convergence failed' "$c" "$p" "$m"
    cp "$FORJAR_FILE" "$c"
    # Mutants 11-27: patch rules (hunk validity, explicit finalize_dump, distinct fail-closed checks)
    : > "$p"
    expect_reject 'empty-patch' 'patch missing --- a/common/debug.h header' "$c" "$p" "$m"
    sed 's/^@@ -3,15 +3,[0-9]* @@$/@@ -3,15 +3,999 @@/' "$PATCH_FILE" > "$p"
    expect_reject 'corrupt-patch-hunk' 'patch failed git apply --stat' "$c" "$p" "$m"
    sed 's/if (!cb_data.finalize_dump()) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-eval-callback-finalize' 'must check cb_data.finalize_dump()' "$c" "$p" "$m"
    sed 's/if (cb_data && !cb_data->finalize_dump()) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-debug-finalize' 'must check cb_data->finalize_dump()' "$c" "$p" "$m"
    sed 's/std::error_code ec;/int ec;/g' "$PATCH_FILE" > "$p"
    expect_reject 'missing-error-code-type' 'missing std::error_code' "$c" "$p" "$m"
    sed 's/create_directories(env, ec)/create_directories(env)/g' "$PATCH_FILE" > "$p"
    expect_reject 'throwing-create-dirs' 'must use error_code create_directories overload' "$c" "$p" "$m"
    sed 's/name == "manifest.tsv" || //g' "$PATCH_FILE" > "$p"
    expect_reject 'mix-runs-guard-manifest' 'guard against mixing runs' "$c" "$p" "$m"
    sed 's/if (!common_debug_mark_dump_incomplete(env))/if (false)/g' "$PATCH_FILE" > "$p"
    expect_reject 'missing-init-marker' 'must write DUMP_INCOMPLETE marker before dumping begins' "$c" "$p" "$m"
    sed 's/if (std::fclose(marker_f) != 0 || !marker_ok) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-marker-fclose' 'must check fclose and fputs on DUMP_INCOMPLETE marker' "$c" "$p" "$m"
    mutate_cb_eval_once 'if (pimpl->dump_failed) {' 'if (false) {' "$PATCH_FILE" "$p"
    expect_reject 'missing-cb-early-out' 'must early-return false in common_debug_cb_eval' "$c" "$p" "$m"
    mutate_cb_eval_once 'pimpl->dump_failed = true;' '' "$PATCH_FILE" "$p"
    expect_reject 'unlatched-mid-run-fail' 'must latch pimpl->dump_failed in common_debug_cb_eval' "$c" "$p" "$m"
    sed 's/if (std::fclose(f) != 0 || !ok) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-f32-fclose' 'must check fclose and fwrite on .f32 writes' "$c" "$p" "$m"
    sed 's/if (pimpl->manifest_rows.empty()) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'silent-empty-dump' 'must fail closed when zero tensors are dumped' "$c" "$p" "$m"
    sed 's/if (std::fclose(mf) != 0 || !mf_ok) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-manifest-fclose' 'must check fclose and fwrite on manifest.tsv.tmp writes' "$c" "$p" "$m"
    sed 's|"/manifest\.tsv\.tmp"|"/manifest.tsv"|g' "$PATCH_FILE" > "$p"
    expect_reject 'unmarked-partial-dump' 'must stage manifest.tsv via manifest.tsv.tmp' "$c" "$p" "$m"
    sed 's/if (rename_ec) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-rename-ec' 'must check rename error_code before completing' "$c" "$p" "$m"
    sed 's/if (marker_ec) {/if (false) {/g' "$PATCH_FILE" > "$p"
    expect_reject 'unchecked-marker-ec' 'must check DUMP_INCOMPLETE removal error_code' "$c" "$p" "$m"
    # Behavioral C++ mutant: passes all static greps and compiles cleanly, caught only by compiled runtime test
    sed 's/i0, i1, i2, i3)/0, i1, i2, i3)/' "$PATCH_FILE" > "$p"
    expect_reject 'broken-f32-index-order' 'runtime behavioral test failed' "$c" "$p" "$m"
    cp "$PATCH_FILE" "$p"
    # Final mutant: Makefile target rule
    : > "$m"
    expect_reject 'empty-Makefile' 'Makefile missing qwen4-oracle-gx10 target' "$c" "$p" "$m"
    pass "self-test: all 30 known-bad mutants rejected by expected rules"
}

command -v forjar >/dev/null 2>&1 || fail "forjar binary not found on PATH; install forjar before running this test"
command -v g++ >/dev/null 2>&1 || fail "g++ compiler not found on PATH; install g++ before running this test"

case "${1:-}" in
    --check)     check_bundle "${2:?}" "${3:?}" "${4:?}" ;;
    --self-test) run_self_test ;;
    "")          check_bundle "$FORJAR_FILE" "$PATCH_FILE" "$MAKEFILE"
                 pass "qwen4-oracle forjar config, patch, and Makefile verified"
                 run_self_test ;;
    *)           printf 'usage: %s [--self-test]\n' "$0" >&2; exit 2 ;;
esac
