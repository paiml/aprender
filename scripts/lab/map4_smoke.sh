#!/usr/bin/env bash
# lab/map4_smoke.sh - APR-MAP-001 MAP-4 browser smoke: bundle load in a real headless Chrome
# (PMAT-7512 S6b).
#
# The wasm (aprender-viz, --features bundle,wasm) is built on kfocus, the only wasm32 build host.
# The browser runs here against the artifacts copied back. The page is
# crates/aprender-viz/tests/map4_smoke/index.html; its export is crates/aprender-viz/src/wasm_map4.rs.
# The bundle is the committed fixture crates/aprender-viz/tests/map4_smoke/bundle/, written by the
# native test bundle::store_tests::the_committed_smoke_fixture_is_reproducible.
#
# The site served to Chrome holds:
#   bundle/          the committed fixture (manifest.json, cells eager, notes lazy)
#   bundle-mflip/    the fixture with one hex digit of cells' sha256 changed (made here, by sed)
#   bundle-dflip/    the fixture with one bit flipped in the middle byte of cells (made here, by dd)
#
# The page writes one line per case, `CASE <name> PASS|FAIL <detail>`, then `DONE <n>`. This
# script reads those lines back from the dumped DOM. PASS needs every expected case name exactly
# once with PASS, no other CASE line, and `DONE <n>` with n equal to the expected count.
#
# Modes:
#   (no args)     ship HEAD to kfocus, build, serve, run the page in headless Chrome, read results.
#   --self-test   1. clean build must PASS;
#                 2. a PLANTED defect in bundle/verify.rs (sha256 comparison skipped; kfocus scratch
#                    clone only, never this checkout) must turn every flip case FAIL;
#                 3. the scratch clone is restored (tree clean) and a clean build PASSes again.
#
# Fails closed: a missing tool, a missing fixture, a wasm artifact that is absent, or any result
# that is not exactly the expected set is FAIL. Exit 0 = pass, 1 = fail.

set -euo pipefail

KFOCUS="${MAP4_KFOCUS_HOST:-kfocus}"
REMOTE_ROOT_REL="map4-7512"
REL_SITE_HTML="crates/aprender-viz/tests/map4_smoke/index.html"
REL_FIXTURE="crates/aprender-viz/tests/map4_smoke/bundle"
REL_SRC="crates/aprender-viz/src/bundle/verify.rs"
PORT="${MAP4_PORT:-18766}"

# Every case the page runs. The five flip cases are the ones the planted defect must turn red.
EXPECT_CASES=(
    url-open
    url-lazy-once
    buf-open
    buf-manifest-flip
    buf-data-flip
    buf-lazy-flip
    url-manifest-flip
    url-data-flip
)
FLIP_CASES=(
    buf-manifest-flip
    buf-data-flip
    buf-lazy-flip
    url-manifest-flip
    url-data-flip
)
EXPECT_N=8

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
    for t in git ssh scp curl od dd sed awk grep google-chrome probador; do
        command -v "${t}" > /dev/null 2>&1 || fail "required tool '${t}' not found on PATH"
    done
    ssh_k 'true' > /dev/null 2>&1 || fail "kfocus unreachable over ssh (BatchMode)"
    REPO_ROOT="$(git rev-parse --show-toplevel 2> /dev/null)" || fail "not inside a git checkout"
    [ -f "${REPO_ROOT}/${REL_SITE_HTML}" ] || fail "missing ${REL_SITE_HTML}"
    [ -f "${REPO_ROOT}/${REL_FIXTURE}/manifest.json" ] || fail "missing ${REL_FIXTURE}/manifest.json"
    [ -f "${REPO_ROOT}/${REL_SRC}" ] || fail "missing ${REL_SRC}"
    # The planted defect's target must exist exactly once, or the self-test measures nothing.
    [ "$(grep -c -F 'if crate::manifest::digest_bytes(&bytes) != part.sha256 {' "${REPO_ROOT}/${REL_SRC}")" = 1 ] \
        || fail "the sha256 comparison in ${REL_SRC} is not where the plant expects it"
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
    [ "${base}" != "${head}" ] || fail "kfocus already has HEAD; nothing to ship (commit first)"
    git -C "${REPO_ROOT}" bundle create "${LOCAL_TMP}/map4.bundle" HEAD "^${base}" > /dev/null 2>&1 \
        || fail "git bundle create failed (kfocus base ${base} must be an ancestor of HEAD)"
    scp -q -o BatchMode=yes "${LOCAL_TMP}/map4.bundle" "${KFOCUS}:${REMOTE_ROOT_REL}/map4.bundle" \
        || fail "scp of the bundle to kfocus failed"
}

# Runs on kfocus. Args: MODE (clean|planted) and OUT (pkg directory name under the scratch root).
read -r -d '' REMOTE_BUILD << 'REMOTE_EOF' || true
set -euo pipefail
MODE="$1"
OUT="$2"
case "$MODE" in clean | planted) ;; *) echo "bad MODE" >&2; exit 1 ;; esac
case "$OUT" in pkg-clean | pkg-planted | pkg-restored) ;; *) echo "bad OUT" >&2; exit 1 ;; esac
ROOT="$HOME/map4-7512"
[ -d "$ROOT" ] || { echo "scratch root missing" >&2; exit 1; }
REPO="$ROOT/repo"
CARGO="$HOME/.cargo/bin/cargo"
[ -x "$CARGO" ] || { echo "cargo missing at $CARGO" >&2; exit 1; }
cd "$REPO"
git fetch -q "$ROOT/map4.bundle" HEAD
git reset -q --hard FETCH_HEAD
SRC=crates/aprender-viz/src/bundle/verify.rs
if [ "$MODE" = planted ]; then
    sed -i 's/if crate::manifest::digest_bytes(&bytes) != part.sha256 {/if false {/' "$SRC"
    changed="$(git diff --numstat -- "$SRC" | awk '{print $1 + $2}')"
    [ "$changed" = 2 ] || { echo "PLANT-FAIL: expected 1 line changed, got ${changed}" >&2; exit 1; }
    echo "PLANT: $(git diff -U0 -- "$SRC" | grep -E '^\+' | grep -v '^+++' | tr '\n' ' ')"
fi
unset CARGO_ENCODED_RUSTFLAGS
# const-random (pulled in by ahash via arrow-array, with the bundle feature) bakes random constants into
# each wasm32 build unless seeded, so the wasm size flaps run to run. A fixed seed pins them.
export CONST_RANDOM_SEED="apr-map-wasm32"
export CARGO_TARGET_DIR="$ROOT/target"
export RUSTFLAGS="--cfg getrandom_backend=\"custom\" --remap-path-prefix=$REPO=/src --remap-path-prefix=$HOME/.cargo=/cargo"
env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO \
    nice -n 10 "$CARGO" build --target wasm32-unknown-unknown --release \
    -p aprender-viz --features bundle,wasm --example trueno_viz_web
# The wasm-bindgen CLI must match the Cargo.lock crate version exactly. It is taken from the
# wasm-pack cache on this host; nothing is installed.
want="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/"/, "", $3); print $3; exit }' Cargo.lock)"
wbg=""
for c in "$HOME"/.cache/.wasm-pack/wasm-bindgen-*/wasm-bindgen; do
    if [ -x "$c" ] && [ "$("$c" --version | awk '{print $2}')" = "$want" ]; then wbg="$c"; break; fi
done
[ -n "$wbg" ] || { echo "WBG-FAIL: no wasm-bindgen $want in the wasm-pack cache" >&2; exit 1; }
case "$ROOT/$OUT" in
    "$HOME"/map4-7512/pkg-*) rm -rf "${ROOT:?}/${OUT:?}" ;;
    *) echo "refusing to clear '$ROOT/$OUT'" >&2; exit 1 ;;
esac
nice -n 10 "$wbg" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/examples/trueno_viz_web.wasm" \
    --target web --out-dir "$ROOT/$OUT" --out-name map4_smoke
git reset -q --hard FETCH_HEAD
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
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/map4_smoke.js" "${dest}/" \
        || fail "copy-back of ${out}/map4_smoke.js from kfocus failed"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/map4_smoke_bg.wasm" "${dest}/" \
        || fail "copy-back of ${out}/map4_smoke_bg.wasm from kfocus failed"
    [ -s "${dest}/map4_smoke_bg.wasm" ] || fail "wasm artifact ${out} is empty"
}

# Change the first hex digit of the first sha256 in a manifest to a different hex digit. The
# first sha256 in manifest order is the eager part cells (parts are sorted by name). Still valid
# hex, so the refusal has to come from the part check, not from the manifest parser.
flip_first_digest_digit() {
    local f="$1" line c new before
    line="$(grep -m 1 -o '"sha256": "[0-9a-f]' "${f}")" || fail "no sha256 entry in ${f}"
    c="${line: -1}"
    case "${c}" in
        0) new=1 ;;
        *) new=0 ;;
    esac
    before="$(cat "${f}")"
    sed -i "0,/\"sha256\": \"${c}/s/\"sha256\": \"${c}/\"sha256\": \"${new}/" "${f}"
    [ "$(cat "${f}")" != "${before}" ] || fail "digest flip did not change ${f}"
}

# Flip bit 0 of the middle byte of a file, in place. The byte is read with od and written back
# with dd, so the file keeps its length.
flip_middle_byte() {
    local f="$1" size off b octal
    size="$(wc -c < "${f}")"
    off=$((size / 2))
    b="$(od -An -tu1 -j "${off}" -N 1 "${f}" | tr -d ' ')"
    [[ "${b}" =~ ^[0-9]+$ ]] || fail "could not read byte ${off} of ${f}"
    octal="$(printf '\\%03o' "$((b ^ 1))")"
    printf '%b' "${octal}" | dd of="${f}" bs=1 seek="${off}" conv=notrunc 2> /dev/null \
        || fail "byte flip failed in ${f}"
}

# Parse the dumped DOM into the result lines. Prints the page's lines, nothing else.
result_lines() {
    awk '
        /<pre id="result">/ { inpre = 1; sub(/.*<pre id="result">/, "") }
        inpre {
            if (match($0, /<\/pre>/)) { print substr($0, 1, RSTART - 1); inpre = 0; exit }
            print
        }' "$1" | tr -d '\r'
}

# Decide PASS or FAIL from the result lines. Prints one line per case and a summary line.
# Returns 0 only when every expected case is exactly one PASS, nothing else is present, and
# DONE carries the expected count.
check_results() {
    local label="$1" file="$2" name count line done_n="" n_pass=0 n_bad=0 n_unknown=0 n_case=0
    local all
    all="$(result_lines "${file}")"
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        if [[ "${line}" =~ ^CASE\ [a-z-]+\ (PASS|FAIL)\  ]]; then
            n_case=$((n_case + 1))
            echo "${line}"
        elif [[ "${line}" =~ ^DONE\ ([0-9]+)$ ]]; then
            done_n="${BASH_REMATCH[1]}"
        else
            echo "UNEXPECTED: ${line}"
            n_unknown=$((n_unknown + 1))
        fi
    done <<< "${all}"

    for name in "${EXPECT_CASES[@]}"; do
        count="$(grep -c -E "^CASE ${name} " <<< "${all}" || true)"
        if [ "${count}" = 1 ] && grep -q -E "^CASE ${name} PASS " <<< "${all}"; then
            n_pass=$((n_pass + 1))
        else
            echo "CASE ${name}: not exactly one PASS (matching lines: ${count})"
            n_bad=$((n_bad + 1))
        fi
    done

    local verdict_ok=1
    [ "${n_bad}" -eq 0 ] || verdict_ok=0
    [ "${n_unknown}" -eq 0 ] || verdict_ok=0
    [ "${n_case}" -eq "${EXPECT_N}" ] || verdict_ok=0
    [ "${done_n}" = "${EXPECT_N}" ] || verdict_ok=0
    echo "MAP4-SMOKE[${label}] cases_passed=${n_pass} cases_expected=${EXPECT_N} case_lines=${n_case} done=${done_n:-missing} unexpected=${n_unknown}"
    [ "${verdict_ok}" -eq 1 ]
}

# Assemble the site, serve it, run the page in headless Chrome, and check its result lines.
run_browser() {
    local label="$1" pkg="${LOCAL_TMP}/$1" site dom profile
    site="${LOCAL_TMP}/site-${label}"
    dom="${LOCAL_TMP}/dom-${label}.html"
    profile="${LOCAL_TMP}/profile-${label}"
    [ -s "${pkg}/map4_smoke_bg.wasm" ] || fail "wasm artifact missing: ${pkg}/map4_smoke_bg.wasm"
    [ -s "${pkg}/map4_smoke.js" ] || fail "glue missing: ${pkg}/map4_smoke.js"

    mkdir -p "${site}"
    cp "${REPO_ROOT}/${REL_SITE_HTML}" "${site}/index.html"
    cp "${pkg}/map4_smoke.js" "${pkg}/map4_smoke_bg.wasm" "${site}/"
    cp -R "${REPO_ROOT}/${REL_FIXTURE}" "${site}/bundle"
    cp -R "${site}/bundle" "${site}/bundle-mflip"
    flip_first_digest_digit "${site}/bundle-mflip/manifest.json"
    cp -R "${site}/bundle" "${site}/bundle-dflip"
    flip_middle_byte "${site}/bundle-dflip/cells"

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
        --no-first-run --user-data-dir="${profile}" --virtual-time-budget=20000 --dump-dom \
        "http://127.0.0.1:${PORT}/index.html" > "${dom}" 2> "${LOCAL_TMP}/chrome-${label}.log" || rc=$?
    kill "${SERVER_PID}" 2> /dev/null || true
    wait "${SERVER_PID}" 2> /dev/null || true
    SERVER_PID=""
    [ "${rc}" -eq 0 ] || fail "headless Chrome exited ${rc} (see ${LOCAL_TMP}/chrome-${label}.log)"
    [ -s "${dom}" ] || fail "headless Chrome dumped no DOM"

    check_results "${label}" "${dom}"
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

    echo "--- step 2: planted sha256 skip in bundle/verify.rs must turn every flip case FAIL"
    remote_build planted pkg-planted
    local planted_log="${LOCAL_TMP}/planted-run.log" rc=0 name
    run_browser pkg-planted > "${planted_log}" 2>&1 || rc=$?
    cat "${planted_log}"
    [ "${rc}" -ne 0 ] || fail "self-test step 2: the planted defect did NOT turn the run red"
    for name in "${FLIP_CASES[@]}"; do
        grep -q -E "^CASE ${name} FAIL " "${planted_log}" \
            || fail "self-test step 2: flip case ${name} did not FAIL under the planted defect"
    done

    echo "--- step 3: scratch clone restored; a clean build must PASS again"
    remote_build clean pkg-restored
    run_browser pkg-restored || fail "self-test step 3: restored build did not pass"

    echo "SELF-TEST PASS: planted sha256 skip turned all ${#FLIP_CASES[@]} flip cases red; clean runs green before and after restore"
}

case "${1:-}" in
    "") normal_run ;;
    --self-test) self_test ;;
    *) fail "unknown argument '${1}' (use no arguments or --self-test)" ;;
esac
