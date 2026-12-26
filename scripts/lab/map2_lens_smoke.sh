#!/usr/bin/env bash
# lab/map2_lens_smoke.sh - APR-MAP-001 MAP-8 active-lens delta browser smoke (PMAT-7782).
#
# The wasm export map2_lens_check (crates/aprender-viz/src/wasm_map2_lens.rs) runs the canned
# lens scenario from map2_lens.rs in a real headless Chrome and returns its verdict as JSON.
# The wasm is built on kfocus, the only wasm32 build host; the browser runs on this machine
# against the artifacts copied back, as in map2_smoke.sh.
#
# Two cases, both must hold:
#   real     ?plant=0  verdict green, no failures, both frames the same length, frames differ;
#   planted  ?plant=1  verdict red, exactly one failure on the changed cell, frames identical.
# The planted case is the proof the smoke can fail: a repaint that does not move the changed
# cell's pixels must turn the run red. Exit 0 = both hold, 1 = either does not.
#
# Fails closed: a missing tool, kfocus, wasm artifact, unreadable verdict, or a dirty tree is
# FAIL. This is a LAB check: it is never wired into a PR, merge or release job.

set -euo pipefail

KFOCUS="${MAP8_KFOCUS_HOST:-kfocus}"
REMOTE_TREE_REL="wt/map8-lens-pixels"
REMOTE_TARGET_REL="wt/map8-lens-target"
REMOTE_PKG_REL="wt/map8-lens-pkg"
REL_SITE_HTML="crates/aprender-viz/tests/map2_lens_smoke/index.html"
REL_SRC="crates/aprender-viz/src/map2_lens.rs"
PORT="${MAP8_PORT:-18766}"
# Lens column: 4 columns by 3 rows of 4 px cells, RGBA8.
EXPECT_LEN=$((4 * 4 * 3 * 4 * 4))
PLANT_FAILURE='"changed cell 5: pixels unchanged"'

LOCAL_TMP=""
SERVER_PID=""
REPO_ROOT=""
HEAD_SHA=""

cleanup() {
    if [ -n "${SERVER_PID}" ]; then
        kill "${SERVER_PID}" 2> /dev/null || true
        wait "${SERVER_PID}" 2> /dev/null || true
        SERVER_PID=""
    fi
    if [ -n "${LOCAL_TMP}" ] && [ -d "${LOCAL_TMP}" ]; then
        rm -rf "${LOCAL_TMP:?}"
    fi
    LOCAL_TMP=""
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

ssh_k() {
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${KFOCUS}" "$@"
}

preflight() {
    local t
    for t in git ssh rsync scp curl probador google-chrome; do
        command -v "${t}" > /dev/null 2>&1 || fail "required tool '${t}' not found on PATH"
    done
    ssh_k 'true' > /dev/null 2>&1 || fail "kfocus unreachable over ssh (BatchMode)"
    REPO_ROOT="$(git rev-parse --show-toplevel 2> /dev/null)" || fail "not inside a git checkout"
    [ -f "${REPO_ROOT}/${REL_SITE_HTML}" ] || fail "missing ${REL_SITE_HTML}"
    [ -f "${REPO_ROOT}/${REL_SRC}" ] || fail "missing ${REL_SRC}"
    # The synced tree is the committed tree: uncommitted work under crates/ or scripts/ would
    # silently not be the thing under test, so it is refused.
    if [ -n "$(git -C "${REPO_ROOT}" status --porcelain -- crates scripts)" ]; then
        fail "uncommitted changes under crates/ or scripts/; commit first"
    fi
    HEAD_SHA="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
    LOCAL_TMP="$(mktemp -d)"
}

# Copies the checkout to kfocus. Scratch build output lives outside the tree, in ${REMOTE_TARGET_REL}.
sync_tree() {
    rsync -a --delete --exclude target --exclude .git/ \
        "${REPO_ROOT}/" "${KFOCUS}:${REMOTE_TREE_REL}/" > /dev/null 2>&1 \
        || fail "rsync of the checkout to kfocus failed"
}

# Runs on kfocus. Arg 1: HEAD sha being built (printed in the receipt).
read -r -d '' REMOTE_BUILD << 'REMOTE_EOF' || true
set -euo pipefail
SHA="$1"
export PATH="$HOME/.cargo/bin:$PATH"
TREE="$HOME/wt/map8-lens-pixels"
[ -d "$TREE" ] || { echo "tree missing" >&2; exit 1; }
cd "$TREE"
unset CARGO_ENCODED_RUSTFLAGS
# const-random bakes random constants into each wasm32 build unless seeded; the fixed seed keeps
# the artifact reproducible, as in map2_smoke.sh.
export CONST_RANDOM_SEED="apr-map-wasm32"
export CARGO_TARGET_DIR="$HOME/wt/map8-lens-target"
export RUSTFLAGS="--cfg getrandom_backend=\"custom\" --remap-path-prefix=$TREE=/src --remap-path-prefix=$HOME/.cargo=/cargo"
env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO \
    nice -n 10 cargo build --target wasm32-unknown-unknown --release \
    -p aprender-viz --features geo,wasm,bundle --example trueno_viz_web
want="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/"/, "", $3); print $3; exit }' Cargo.lock)"
wbg=""
for c in "$HOME"/.cache/.wasm-pack/wasm-bindgen-*/wasm-bindgen; do
    if [ -x "$c" ] && [ "$("$c" --version | awk '{print $2}')" = "$want" ]; then wbg="$c"; break; fi
done
[ -n "$wbg" ] || { echo "WBG-FAIL: no wasm-bindgen $want in the wasm-pack cache" >&2; exit 1; }
PKG="$HOME/wt/map8-lens-pkg"
mkdir -p "$PKG"
nice -n 10 "$wbg" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/examples/trueno_viz_web.wasm" \
    --target web --out-dir "$PKG" --out-name map2_lens
echo "REMOTE built sha=$SHA wasm_bindgen=$want wasm_bytes=$(wc -c < "$PKG/map2_lens_bg.wasm")"
REMOTE_EOF

# Build on kfocus, then copy the two generated files back into LOCAL_TMP/pkg.
remote_build() {
    local remote_out dest="${LOCAL_TMP}/pkg"
    remote_out="$(printf '%s\n' "${REMOTE_BUILD}" | ssh_k bash -s -- "${HEAD_SHA}")" \
        || fail "kfocus wasm build failed (see the remote output above)"
    printf '%s\n' "${remote_out}"
    mkdir -p "${dest}"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_PKG_REL}/map2_lens.js" "${dest}/" \
        || fail "copy-back of map2_lens.js from kfocus failed"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_PKG_REL}/map2_lens_bg.wasm" "${dest}/" \
        || fail "copy-back of map2_lens_bg.wasm from kfocus failed"
    [ -s "${dest}/map2_lens_bg.wasm" ] || fail "wasm artifact is empty"
}

# Serves the page, dumps the DOM of headless Chrome after the wasm has run, and checks the JSON
# verdict. Arg 1: plant (0 or 1). Prints one MAP8-LENS-SMOKE line. Returns 0 only if the verdict
# matches what the case expects.
run_case() {
    local plant="$1" label site dom json
    case "${plant}" in
        0) label=real ;;
        1) label=planted ;;
        *) fail "bad plant value '${plant}'" ;;
    esac
    site="${LOCAL_TMP}/site-${label}"
    dom="${LOCAL_TMP}/dom-${label}.html"
    mkdir -p "${site}"
    cp "${REPO_ROOT}/${REL_SITE_HTML}" "${site}/index.html"
    cp "${LOCAL_TMP}/pkg/map2_lens.js" "${LOCAL_TMP}/pkg/map2_lens_bg.wasm" "${site}/"

    probador serve -d "${site}" -p "${PORT}" > "${LOCAL_TMP}/serve-${label}.log" 2>&1 &
    SERVER_PID=$!
    local i up=0
    for i in $(seq 1 40); do
        if curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/index.html" 2> /dev/null; then
            up=1
            break
        fi
        sleep 0.5
    done
    [ "${up}" = 1 ] || fail "probador serve did not come up on port ${PORT} (see ${LOCAL_TMP}/serve-${label}.log)"

    local rc=0
    timeout 180 google-chrome --headless=new --no-sandbox --disable-gpu --disable-dev-shm-usage \
        --no-first-run --user-data-dir="${LOCAL_TMP}/profile-${label}" \
        --virtual-time-budget=20000 --dump-dom \
        "http://127.0.0.1:${PORT}/index.html?plant=${plant}" > "${dom}" 2> "${LOCAL_TMP}/chrome-${label}.log" || rc=$?
    kill "${SERVER_PID}" 2> /dev/null || true
    wait "${SERVER_PID}" 2> /dev/null || true
    SERVER_PID=""
    [ "${rc}" -eq 0 ] || fail "headless Chrome exited ${rc} (see ${LOCAL_TMP}/chrome-${label}.log)"

    json="$(sed -n 's/.*<pre id="verdict">\(.*\)<\/pre>.*/\1/p' "${dom}" | tail -n 1)"
    if [ -z "${json}" ] || [ "${json}" = "pending" ]; then
        echo "MAP8-LENS-SMOKE[${label}] verdict=unreadable (the wasm did not run to a verdict)"
        return 1
    fi
    echo "MAP8-LENS-SMOKE[${label}] json=${json}"

    local verdict="unreadable" len_ok=0 hashes_ok=0 failures_ok=0
    case "${json}" in *'"verdict":"green"'*) verdict=green ;; *'"verdict":"red"'*) verdict=red ;; esac
    case "${json}" in *"\"before_len\":${EXPECT_LEN},\"after_len\":${EXPECT_LEN}"*) len_ok=1 ;; esac
    local bh ah
    bh="$(printf '%s' "${json}" | sed -n 's/.*"before_hash":"\([0-9a-f]*\)".*/\1/p')"
    ah="$(printf '%s' "${json}" | sed -n 's/.*"after_hash":"\([0-9a-f]*\)".*/\1/p')"
    if [ -n "${bh}" ] && [ -n "${ah}" ]; then
        if [ "${plant}" = 0 ] && [ "${bh}" != "${ah}" ]; then hashes_ok=1; fi
        if [ "${plant}" = 1 ] && [ "${bh}" = "${ah}" ]; then hashes_ok=1; fi
    fi
    if [ "${plant}" = 0 ]; then
        case "${json}" in *'"failures":[]'*) failures_ok=1 ;; esac
        [ "${verdict}" = green ] || return 1
    else
        case "${json}" in *"\"failures\":[${PLANT_FAILURE}]"*) failures_ok=1 ;; esac
        [ "${verdict}" = red ] || return 1
    fi
    [ "${len_ok}" = 1 ] || { echo "MAP8-LENS-SMOKE[${label}] frame length is not ${EXPECT_LEN}"; return 1; }
    [ "${hashes_ok}" = 1 ] || { echo "MAP8-LENS-SMOKE[${label}] frame hashes do not match the case"; return 1; }
    [ "${failures_ok}" = 1 ] || { echo "MAP8-LENS-SMOKE[${label}] failures do not match the case"; return 1; }
    echo "MAP8-LENS-SMOKE[${label}] verdict=${verdict} as_expected=yes"
    return 0
}

main() {
    preflight
    sync_tree
    remote_build

    local real_rc=0 planted_rc=0
    run_case 0 || real_rc=$?
    run_case 1 || planted_rc=$?

    [ "${real_rc}" -eq 0 ] || fail "real case was not green as expected"
    [ "${planted_rc}" -eq 0 ] || fail "planted case did not go red as expected"
    echo "MAP8-LENS-SMOKE PASS: real case green; planted no-op repaint red on the changed cell (head ${HEAD_SHA})"
}

case "${1:-}" in
    "") main ;;
    *) fail "unknown argument '${1}' (no arguments)" ;;
esac
