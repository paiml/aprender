#!/usr/bin/env bash
# lab/map2_smoke.sh - APR-MAP-001 MAP-2 browser smoke (PMAT-7510).
#
# One Mercator-projected polygon, drawn by aprender-viz (--features geo,wasm) in a real headless
# Chrome, then read back pixel by pixel from a screenshot. The wasm is built on kfocus, the only
# wasm32 build host; the browser runs on this machine against the artifacts copied back.
#
# The page is crates/aprender-viz/tests/map2_smoke/index.html. Its only script is the wasm-bindgen
# bootstrap (init, then map2_smoke_draw). The export is crates/aprender-viz/src/wasm_map2.rs; the frame it draws is map2_frame.rs.
#
# Modes:
#   (no args)     ship HEAD to kfocus, build, serve, screenshot in headless Chrome, compare pixels.
#   --self-test   1. clean build must PASS;
#                 2. a PLANTED one-channel change to MAP2_FILL (kfocus scratch clone only, never
#                    this checkout) must FAIL on a pixel mismatch;
#                 3. the scratch clone is restored (tree clean) and a clean build PASSes again.
#
# Fails closed: a missing browser, probador, ImageMagick, kfocus, wasm artifact, or a run that
# compares fewer pixels than expected is FAIL. Exit 0 = pass, 1 = fail.

set -euo pipefail

KFOCUS="${MAP2_KFOCUS_HOST:-kfocus}"
REMOTE_ROOT_REL="map2-7510"
REL_SITE_HTML="crates/aprender-viz/tests/map2_smoke/index.html"
REL_SRC="crates/aprender-viz/src/map2_frame.rs"
PORT="${MAP2_PORT:-18765}"
EXPECT_SIDE=256

# x y r g b label. Every point is at least 20 px from a polygon edge.
# Fill and background are the values in map2_frame.rs (MAP2_FILL, MAP2_BACKGROUND).
PIXELS="128 128 31 119 180 interior-centre
60 128 31 119 180 interior-left
128 200 31 119 180 interior-lower
10 10 255 255 255 exterior-corner
250 128 255 255 255 exterior-right
10 128 255 255 255 exterior-left"
EXPECT_N=6

LOCAL_TMP=""
SERVER_PID=""
REPO_ROOT=""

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
    for t in git ssh scp curl convert identify probador google-chrome; do
        command -v "${t}" > /dev/null 2>&1 || fail "required tool '${t}' not found on PATH"
    done
    ssh_k 'true' > /dev/null 2>&1 || fail "kfocus unreachable over ssh (BatchMode)"
    REPO_ROOT="$(git rev-parse --show-toplevel 2> /dev/null)" || fail "not inside a git checkout"
    [ -f "${REPO_ROOT}/${REL_SITE_HTML}" ] || fail "missing ${REL_SITE_HTML}"
    [ -f "${REPO_ROOT}/${REL_SRC}" ] || fail "missing ${REL_SRC}"
    # The expectation must match the source constants, or the check measures the wrong thing.
    grep -q -F 'pub const MAP2_FILL: Rgba = Rgba::rgb(31, 119, 180);' "${REPO_ROOT}/${REL_SRC}" \
        || fail "MAP2_FILL in ${REL_SRC} no longer matches the smoke expectation (31,119,180)"
    grep -q -F 'pub const MAP2_BACKGROUND: Rgba = Rgba::WHITE;' "${REPO_ROOT}/${REL_SRC}" \
        || fail "MAP2_BACKGROUND in ${REL_SRC} no longer matches the smoke expectation (white)"
    LOCAL_TMP="$(mktemp -d)"
}

# Ship HEAD to kfocus as a bundle. Uncommitted work under crates/ or scripts/ would silently
# not be tested, so it is refused.
ship_bundle() {
    if ! git -C "${REPO_ROOT}" diff --quiet HEAD -- crates scripts; then
        fail "uncommitted changes under crates/ or scripts/ would not reach kfocus; commit first"
    fi
    local base head
    base="$(ssh_k "git -C \$HOME/${REMOTE_ROOT_REL}/repo rev-parse HEAD")" \
        || fail "kfocus scratch clone is missing"
    head="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
    if [ "${base}" = "${head}" ]; then
        # The clone is already at HEAD (a re-run on an unchanged commit). Drop any old bundle so the
        # remote build resets to its own HEAD instead of fetching a stale one.
        echo "note: kfocus already has ${head}; nothing to ship"
        ssh_k "rm -f \$HOME/${REMOTE_ROOT_REL}/map2.bundle" || fail "could not clear the old bundle on kfocus"
        return 0
    fi
    git -C "${REPO_ROOT}" bundle create "${LOCAL_TMP}/map2.bundle" HEAD "^${base}" > /dev/null 2>&1 \
        || fail "git bundle create failed (kfocus base ${base} must be an ancestor of HEAD)"
    scp -q -o BatchMode=yes "${LOCAL_TMP}/map2.bundle" "${KFOCUS}:${REMOTE_ROOT_REL}/map2.bundle" \
        || fail "scp of the bundle to kfocus failed"
}

# Runs on kfocus. Args: MODE (clean|planted) and OUT (pkg directory name under the scratch root).
read -r -d '' REMOTE_BUILD << 'REMOTE_EOF' || true
set -euo pipefail
MODE="$1"
OUT="$2"
case "$MODE" in clean | planted) ;; *) echo "bad MODE" >&2; exit 1 ;; esac
case "$OUT" in pkg-clean | pkg-planted | pkg-restored) ;; *) echo "bad OUT" >&2; exit 1 ;; esac
ROOT="$HOME/map2-7510"
[ -d "$ROOT" ] || { echo "scratch root missing" >&2; exit 1; }
REPO="$ROOT/repo"
export PATH="$HOME/.cargo/bin:$PATH"
cd "$REPO"
if [ -f "$ROOT/map2.bundle" ]; then
    git fetch -q "$ROOT/map2.bundle" HEAD
    REV=FETCH_HEAD
else
    REV="$(git rev-parse HEAD)"
fi
git reset -q --hard "$REV"
SRC=crates/aprender-viz/src/map2_frame.rs
if [ "$MODE" = planted ]; then
    sed -i '/^pub const MAP2_FILL: Rgba/ s/180);/181);/' "$SRC"
    changed="$(git diff --numstat -- "$SRC" | awk '{print $1 + $2}')"
    [ "$changed" = 2 ] || { echo "PLANT-FAIL: expected 1 line changed, got ${changed}" >&2; exit 1; }
    echo "PLANT: $(git diff -U0 -- "$SRC" | grep -E '^[-+]pub const MAP2_FILL' | tr '\n' ' ')"
fi
unset CARGO_ENCODED_RUSTFLAGS
# const-random (pulled in by ahash via arrow-array, with the bundle feature) bakes random constants into
# each wasm32 build unless seeded, so trueno_viz.wasm size flaps run to run. A fixed seed pins them. Kept so a later bundle smoke stays reproducible.
export CONST_RANDOM_SEED="apr-map-wasm32"
export CARGO_TARGET_DIR="$ROOT/target"
export RUSTFLAGS="--cfg getrandom_backend=\"custom\" --remap-path-prefix=$REPO=/src --remap-path-prefix=$HOME/.cargo=/cargo"
env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO \
    nice -n 10 cargo build --target wasm32-unknown-unknown --release \
    -p aprender-viz --features geo,wasm --lib
# The wasm-bindgen CLI must match the Cargo.lock crate version exactly. It is taken from the
# wasm-pack cache on this host; nothing is installed.
want="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/"/, "", $3); print $3; exit }' Cargo.lock)"
wbg=""
for c in "$HOME"/.cache/.wasm-pack/wasm-bindgen-*/wasm-bindgen; do
    if [ -x "$c" ] && [ "$("$c" --version | awk '{print $2}')" = "$want" ]; then wbg="$c"; break; fi
done
[ -n "$wbg" ] || { echo "WBG-FAIL: no wasm-bindgen $want in the wasm-pack cache" >&2; exit 1; }
case "$ROOT/$OUT" in
    "$HOME"/map2-7510/pkg-*) rm -rf "${ROOT:?}/${OUT:?}" ;;
    *) echo "refusing to clear '$ROOT/$OUT'" >&2; exit 1 ;;
esac
nice -n 10 "$wbg" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/trueno_viz.wasm" \
    --target web --out-dir "$ROOT/$OUT" --out-name map2_smoke
git reset -q --hard "$REV"
echo "REMOTE built=$OUT mode=$MODE wasm_bindgen=$want restored_tree_dirty=$(git status --porcelain | wc -l)"
REMOTE_EOF

# Build on kfocus, then copy the two generated files back into LOCAL_TMP/<out>.
remote_build() {
    local mode="$1" out="$2" dest="${LOCAL_TMP}/${2}" remote_out dirty
    remote_out="$(printf '%s\n' "${REMOTE_BUILD}" | ssh_k bash -s -- "${mode}" "${out}")" \
        || fail "kfocus ${mode} build failed (see the remote output above)"
    printf '%s\n' "${remote_out}"
    # The remote script ends with restored_tree_dirty=N, the count of changed paths in the scratch
    # clone. Anything but 0, or a missing field, means the clone was left dirty.
    dirty="$(printf '%s\n' "${remote_out}" | sed -n 's/.*restored_tree_dirty=\([0-9]*\).*/\1/p' | tail -n 1)"
    [ "${dirty}" = 0 ] || fail "kfocus scratch clone not clean after ${out} (restored_tree_dirty=${dirty:-missing})"
    mkdir -p "${dest}"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/map2_smoke.js" "${dest}/" \
        || fail "copy-back of ${out}/map2_smoke.js from kfocus failed"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/map2_smoke_bg.wasm" "${dest}/" \
        || fail "copy-back of ${out}/map2_smoke_bg.wasm from kfocus failed"
    [ -s "${dest}/map2_smoke_bg.wasm" ] || fail "wasm artifact ${out} is empty"
}

# Serve the page and the artifacts, screenshot the page in headless Chrome, read six pixels.
# Prints one PIXEL line per point and returns 0 only if every point matches and all were read.
run_browser() {
    local label="$1" pkg="${LOCAL_TMP}/$1" site shot profile
    site="${LOCAL_TMP}/site-${label}"
    shot="${LOCAL_TMP}/shot-${label}.png"
    profile="${LOCAL_TMP}/profile-${label}"
    [ -s "${pkg}/map2_smoke_bg.wasm" ] || fail "wasm artifact missing: ${pkg}/map2_smoke_bg.wasm"
    [ -s "${pkg}/map2_smoke.js" ] || fail "glue missing: ${pkg}/map2_smoke.js"
    mkdir -p "${site}"
    cp "${REPO_ROOT}/${REL_SITE_HTML}" "${site}/index.html"
    cp "${pkg}/map2_smoke.js" "${pkg}/map2_smoke_bg.wasm" "${site}/"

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
        --no-first-run --user-data-dir="${profile}" --window-size="${EXPECT_SIDE},${EXPECT_SIDE}" \
        --hide-scrollbars --virtual-time-budget=20000 --screenshot="${shot}" \
        "http://127.0.0.1:${PORT}/index.html" > "${LOCAL_TMP}/chrome-${label}.log" 2>&1 || rc=$?
    kill "${SERVER_PID}" 2> /dev/null || true
    wait "${SERVER_PID}" 2> /dev/null || true
    SERVER_PID=""
    [ "${rc}" -eq 0 ] || fail "headless Chrome exited ${rc} (see ${LOCAL_TMP}/chrome-${label}.log)"
    [ -s "${shot}" ] || fail "headless Chrome wrote no screenshot"

    local dims
    dims="$(identify -format '%wx%h' "${shot}")"
    [ "${dims}" = "${EXPECT_SIDE}x${EXPECT_SIDE}" ] \
        || fail "screenshot is ${dims}, expected ${EXPECT_SIDE}x${EXPECT_SIDE}"

    local x y r g b name obs n_read=0 n_bad=0 want got
    while read -r x y r g b name; do
        [ -n "${x}" ] || continue
        obs="$(convert "${shot}" -format "%[pixel:p{${x},${y}}]" info:)"
        if [[ ! "${obs}" =~ ^srgba?\(([0-9]+),([0-9]+),([0-9]+) ]]; then
            echo "PIXEL (${x},${y}) ${name}: unreadable colour '${obs}'"
            n_bad=$((n_bad + 1))
            continue
        fi
        got="${BASH_REMATCH[1]},${BASH_REMATCH[2]},${BASH_REMATCH[3]}"
        want="${r},${g},${b}"
        n_read=$((n_read + 1))
        if [ "${got}" = "${want}" ]; then
            echo "PIXEL (${x},${y}) ${name}: expected ${want} observed ${got} ok"
        else
            echo "PIXEL (${x},${y}) ${name}: expected ${want} observed ${got} MISMATCH"
            n_bad=$((n_bad + 1))
        fi
    done <<< "${PIXELS}"

    echo "MAP2-SMOKE[${label}] pixels_checked=${n_read} pixels_expected=${EXPECT_N} pixels_failed=${n_bad}"
    [ "${n_read}" -eq "${EXPECT_N}" ] || return 1
    [ "${n_bad}" -eq 0 ] || return 1
    return 0
}

normal_run() {
    preflight
    ship_bundle
    remote_build clean pkg-clean
    run_browser pkg-clean
}

self_test() {
    preflight
    ship_bundle

    echo "--- step 1: clean build must PASS"
    remote_build clean pkg-clean
    run_browser pkg-clean || fail "self-test step 1: clean build did not pass"

    echo "--- step 2: planted one-channel fill change must FAIL"
    remote_build planted pkg-planted
    local planted_log="${LOCAL_TMP}/planted-run.log" rc=0
    run_browser pkg-planted > "${planted_log}" 2>&1 || rc=$?
    cat "${planted_log}"
    [ "${rc}" -ne 0 ] || fail "self-test step 2: the planted colour change did NOT turn the run red"
    grep -q 'MISMATCH' "${planted_log}" \
        || fail "self-test step 2: run failed, but not on a pixel mismatch"

    echo "--- step 3: scratch clone restored; a clean build must PASS again"
    remote_build clean pkg-restored
    run_browser pkg-restored || fail "self-test step 3: restored build did not pass"

    echo "SELF-TEST PASS: planted one-channel change went red on a pixel mismatch; clean runs green before and after restore"
}

case "${1:-}" in
    "") normal_run ;;
    --self-test) self_test ;;
    *) fail "unknown argument '${1}' (use no arguments or --self-test)" ;;
esac
