#!/usr/bin/env bash
# lab/map_lab.sh - APR-MAP-001 MAP-8 browser lab: live delta paint in a real headless Chrome
# (PMAT-7763).
#
# The wasm (aprender-present-lib, wasm32) is built on kfocus, the only wasm32 build host. The
# browser runs here against the artifacts copied back. The page is
# crates/aprender-present-lib/tests/map_lab/index.html; its export is
# crates/aprender-present-lib/src/browser/map_lab.rs, and the painter is
# crates/aprender-present-core/src/map/paint.rs.
#
# The page writes one line per case, `CASE <name> PASS|FAIL <detail>`, then `DONE <n>`. This
# script reads those lines back from the dumped DOM. PASS needs every expected case name exactly
# once with PASS, no other CASE line, and `DONE <n>` with n equal to the expected count.
#
# Modes:
#   (no args)     ship HEAD to kfocus, build, serve, run the page in headless Chrome, read results.
#   --self-test   1. clean build must PASS;
#                 2. a PLANTED defect in paint.rs (the ramp ignores the value and paints the low
#                    colour for every finite value; kfocus scratch clone only, never this checkout)
#                    must turn DELTA_CHANGED_PIXEL FAIL;
#                 2c. a PLANTED drop in brush_scatter.rs (the last selected cell is dropped from the
#                    scatter brush) must turn BRUSH_SCATTER_TO_MAP FAIL;
#                 2d. a PLANTED one-colour change in paint.rs (the low end of the ramp moves in one
#                    channel) must turn PAGE_PIXELS FAIL;
#                 2b. an unlisted data-control button must turn CONTROL_LIST FAIL;
#                 3. the scratch clone is restored (tree clean) and a clean build PASSes again.
#                 A planted build must turn ITS case red; other red cases are allowed.
#   --print-golden  clean build; prints `sha256 <hex>`, the hash the page measures, for a person to
#                 copy into tests/map_lab/golden.txt. Writes nothing.
#
# PAGE_PIXELS compares the page's canvas hash with tests/map_lab/golden.txt, served next to the page.
# An UNMEASURED golden is a FAIL, never a PASS.
#
# Fails closed: a missing tool, a missing page, a wasm artifact that is absent, or any result
# that is not exactly the expected set is FAIL. Exit 0 = pass, 1 = fail.

set -euo pipefail

KFOCUS="${MAP_LAB_KFOCUS_HOST:-kfocus}"
REMOTE_ROOT_REL="map-lab-7763"
REL_SITE_HTML="crates/aprender-present-lib/tests/map_lab/index.html"
REL_CONTROLS="crates/aprender-present-lib/tests/map_lab/controls.txt"
REL_GOLDEN="crates/aprender-present-lib/tests/map_lab/golden.txt"
REL_SRC="crates/aprender-present-core/src/map/paint.rs"
REL_SRC_BRUSH="crates/aprender-present-core/src/map/brush_scatter.rs"
PORT="${MAP_LAB_PORT:-18767}"
WASM_NAME="aprender_present_lib"
OUT_NAME="map_lab"

# Every case the page runs. The planted defect must turn DELTA_CHANGED_PIXEL red.
EXPECT_CASES=(
    DELTA_RENDERS
    DELTA_CHANGED_PIXEL
    DELTA_UNCHANGED_PIXEL
    INACTIVE_ZERO
    PNG_EQUALS_CANVAS
    HELP_OVERLAY
    DRAG_POINTER
    PINCH_POINTER
    COPY_LINK
    REPAINT_ONLY_ON_LENS
    BRUSH_SCATTER_TO_MAP
    BRUSH_LEGEND_TO_SCATTER
    LENS_SWITCH_RENDERS
    BOTTOM_SHEET_NARROW
    CONTROL_LIST
    PAGE_PIXELS
)
EXPECT_N=16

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
    for t in git ssh scp curl sed awk grep google-chrome probador; do
        command -v "${t}" > /dev/null 2>&1 || fail "required tool '${t}' not found on PATH"
    done
    ssh_k 'true' > /dev/null 2>&1 || fail "kfocus unreachable over ssh (BatchMode)"
    REPO_ROOT="$(git rev-parse --show-toplevel 2> /dev/null)" || fail "not inside a git checkout"
    [ -f "${REPO_ROOT}/${REL_SITE_HTML}" ] || fail "missing ${REL_SITE_HTML}"
    [ -f "${REPO_ROOT}/${REL_CONTROLS}" ] || fail "missing ${REL_CONTROLS}"
    [ -f "${REPO_ROOT}/${REL_GOLDEN}" ] || fail "missing ${REL_GOLDEN}"
    local src="${REPO_ROOT}/${REL_SRC}" hits
    [ -f "${src}" ] || fail "missing ${REL_SRC}"
    # The planted defect's target must exist exactly once, or the self-test measures nothing.
    hits="$(grep -c -F 'ramp(value, min, max)' "${src}" || true)"
    case "${hits}" in
        1) ;;
        *) fail "the ramp call in ${REL_SRC} is not where the plant expects it" ;;
    esac
    # The one-colour plant's target: the low end of the ramp, exactly once.
    local low_pat='0.10, 0.20, 0.60];'
    hits="$(grep -c -F "${low_pat}" "${src}" || true)"
    case "${hits}" in
        1) ;;
        *) fail "the LOW ramp colour in ${REL_SRC} is not where the colour plant expects it" ;;
    esac
    # The brush plant's target: the scatter helper's final selection must exist exactly once.
    local brush_src="${REPO_ROOT}/${REL_SRC_BRUSH}"
    hits="$(grep -c -F 'Ok(hits)' "${brush_src}" || true)"
    case "${hits}" in
        1) ;;
        *) fail "the selection return in ${REL_SRC_BRUSH} is not where the plant expects it" ;;
    esac
    LOCAL_TMP="$(mktemp -d)"
}

# Ship HEAD to kfocus as a bundle. Uncommitted work under crates/ or scripts/ would silently
# not be tested, so it is refused.
ship_bundle() {
    if ! git -C "${REPO_ROOT}" diff --quiet HEAD -- crates scripts; then
        fail "uncommitted changes under crates/ or scripts/ would not reach kfocus; commit first"
    fi
    local base head
    # The scratch clone path is the literal REMOTE_ROOT_REL (map-lab-7763); the remote shell expands $HOME.
    base="$(ssh_k 'git -C "$HOME/map-lab-7763/repo" rev-parse HEAD')" \
        || fail "kfocus scratch clone is missing"
    head="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
    [[ "${base}" != "${head}" ]] || fail "kfocus already has HEAD; nothing to ship (commit first)"
    git -C "${REPO_ROOT}" bundle create "${LOCAL_TMP}/map_lab.bundle" HEAD "^${base}" > /dev/null 2>&1 \
        || fail "git bundle create failed (kfocus base ${base} must be an ancestor of HEAD)"
    scp -q -o BatchMode=yes "${LOCAL_TMP}/map_lab.bundle" "${KFOCUS}:${REMOTE_ROOT_REL}/map_lab.bundle" \
        || fail "scp of the bundle to kfocus failed"
}

# Runs on kfocus. Args: MODE (clean|planted) and OUT (pkg directory name under the scratch root).
read -r -d '' REMOTE_BUILD << 'REMOTE_EOF' || true
set -euo pipefail
MODE="$1"
OUT="$2"
case "$MODE" in clean | planted | brush | colour) ;; *) echo "bad MODE" >&2; exit 1 ;; esac
case "$OUT" in pkg-clean | pkg-planted | pkg-brush | pkg-colour | pkg-restored) ;; *) echo "bad OUT" >&2; exit 1 ;; esac
ROOT="$HOME/map-lab-7763"
[ -d "$ROOT" ] || { echo "scratch root missing" >&2; exit 1; }
REPO="$ROOT/repo"
CARGO="$HOME/.cargo/bin/cargo"
[ -x "$CARGO" ] || { echo "cargo missing at $CARGO" >&2; exit 1; }
cd "$REPO"
git fetch -q "$ROOT/map_lab.bundle" HEAD
git reset -q --hard FETCH_HEAD
SRC=crates/aprender-present-core/src/map/paint.rs
if [ "$MODE" = brush ]; then SRC=crates/aprender-present-core/src/map/brush_scatter.rs; fi
if [ "$MODE" = planted ]; then
    sed -i 's/ramp(value, min, max)/ramp(0.0, min, max)/' "$SRC"
fi
if [ "$MODE" = brush ]; then
    # Drops the last selected cell (the largest id) from the scatter brush's result.
    sed -i 's/Ok(hits)/Ok(hits.into_iter().rev().skip(1).collect())/' "$SRC"
fi
if [ "$MODE" = colour ]; then
    # Moves one ramp endpoint (the low, blue end) by 0.02 in the red channel: one colour, no logic.
    sed -i 's/const LOW: \[f64; 3\] = \[0.10, 0.20, 0.60\];/const LOW: [f64; 3] = [0.12, 0.20, 0.60];/' "$SRC"
fi
if [ "$MODE" = planted ] || [ "$MODE" = brush ] || [ "$MODE" = colour ]; then
    changed="$(git diff --numstat -- "$SRC" | awk '{print $1 + $2}')"
    [ "$changed" = 2 ] || { echo "PLANT-FAIL: expected 1 line changed, got ${changed}" >&2; exit 1; }
    echo "PLANT: $(git diff -U0 -- "$SRC" | grep -E '^\+' | grep -v '^+++' | tr '\n' ' ')"
fi
unset CARGO_ENCODED_RUSTFLAGS
export CARGO_TARGET_DIR="$ROOT/target"
export RUSTFLAGS="--remap-path-prefix=$REPO=/src --remap-path-prefix=$HOME/.cargo=/cargo"
env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO \
    nice -n 10 "$CARGO" build --target wasm32-unknown-unknown --release \
    -p aprender-present-lib --lib
# The wasm-bindgen CLI must match the Cargo.lock crate version exactly. It is taken from the
# wasm-pack cache on this host; nothing is installed.
want="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/"/, "", $3); print $3; exit }' Cargo.lock)"
wbg=""
for c in "$HOME"/.cache/.wasm-pack/wasm-bindgen-*/wasm-bindgen; do
    if [ -x "$c" ] && [ "$("$c" --version | awk '{print $2}')" = "$want" ]; then wbg="$c"; break; fi
done
[ -n "$wbg" ] || { echo "WBG-FAIL: no wasm-bindgen $want in the wasm-pack cache" >&2; exit 1; }
case "$ROOT/$OUT" in
    "$HOME"/map-lab-7763/pkg-*) rm -rf "${ROOT:?}/${OUT:?}" ;;
    *) echo "refusing to clear '$ROOT/$OUT'" >&2; exit 1 ;;
esac
nice -n 10 "$wbg" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/aprender_present_lib.wasm" \
    --target web --out-dir "$ROOT/$OUT" --out-name map_lab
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
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/${OUT_NAME}.js" "${dest}/" \
        || fail "copy-back of ${out}/${OUT_NAME}.js from kfocus failed"
    scp -q -o BatchMode=yes "${KFOCUS}:${REMOTE_ROOT_REL}/${out}/${OUT_NAME}_bg.wasm" "${dest}/" \
        || fail "copy-back of ${out}/${OUT_NAME}_bg.wasm from kfocus failed"
    [ -s "${dest}/${OUT_NAME}_bg.wasm" ] || fail "wasm artifact ${out} is empty"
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
    local label="$1" file="$2" name line done_n="" n_pass=0 n_bad=0 n_unknown=0 n_case=0
    local cname cstatus
    local all
    local -A seen=() passed=()
    all="$(result_lines "${file}")"
    # Counts are taken in this shell (here-string, not a pipe) so the loop keeps them.
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        if [[ "${line}" =~ ^CASE\ [A-Z_]+\ (PASS|FAIL)\  ]]; then
            n_case=$((n_case + 1))
            read -r _ cname cstatus _ <<< "${line}"
            seen["${cname}"]=$((${seen["${cname}"]:-0} + 1))
            case "${cstatus}" in PASS) passed["${cname}"]=1 ;; esac
            echo "${line}"
        elif [[ "${line}" =~ ^DONE\ ([0-9]+)$ ]]; then
            done_n="${BASH_REMATCH[1]}"
        else
            echo "UNEXPECTED: ${line}"
            n_unknown=$((n_unknown + 1))
        fi
    done <<< "${all}"

    for name in "${EXPECT_CASES[@]}"; do
        if [[ "${seen["${name}"]:-0}" == 1 && "${passed["${name}"]:-0}" == 1 ]]; then
            n_pass=$((n_pass + 1))
        else
            echo "CASE ${name}: not exactly one PASS (matching lines: ${seen["${name}"]:-0})"
            n_bad=$((n_bad + 1))
        fi
    done

    local verdict_ok=1
    [ "${n_bad}" -eq 0 ] || verdict_ok=0
    [ "${n_unknown}" -eq 0 ] || verdict_ok=0
    [ "${n_case}" -eq "${EXPECT_N}" ] || verdict_ok=0
    [[ "${done_n}" == "${EXPECT_N}" ]] || verdict_ok=0
    echo "MAP-LAB[${label}] cases_passed=${n_pass} cases_expected=${EXPECT_N} case_lines=${n_case} done=${done_n:-missing} unexpected=${n_unknown}"
    [ "${verdict_ok}" -eq 1 ]
}

# Copies one file into the site. Every path is built by this script from the repo root and the
# scratch root; a '..' in either is refused anyway.
copy_asset() {
    local src="$1" dst="$2"
    case "${src}${dst}" in
        *..*) fail "refusing a path containing '..': ${src} -> ${dst}" ;;
    esac
    cp -- "${src}" "${dst}"
}

# Plant 2: an unlisted data-control button in the served page copy only, never the repo.
plant_control() {
    [ "$(grep -c -F '</body>' "$1")" = 1 ] || fail "served page has no single </body> to plant before"
    sed -i 's|</body>|<button type="button" data-control="planted-unlisted">planted</button></body>|' "$1"
}

# Assemble the site, serve it, run the page in headless Chrome, and check its result lines.
# Optional second argument: `control` adds the unlisted-control plant to the served copy.
run_browser() {
    local label="$1" plant="${2:-}" pkg="${LOCAL_TMP}/$1" site dom profile tag
    tag="${label}${plant:+-${plant}}"
    site="${LOCAL_TMP}/site-${tag}"
    dom="${LOCAL_TMP}/dom-${tag}.html"
    profile="${LOCAL_TMP}/profile-${tag}"
    [ -s "${pkg}/${OUT_NAME}_bg.wasm" ] || fail "wasm artifact missing: ${pkg}/${OUT_NAME}_bg.wasm"
    [ -s "${pkg}/${OUT_NAME}.js" ] || fail "glue missing: ${pkg}/${OUT_NAME}.js"

    mkdir -p "${site}"
    copy_asset "${REPO_ROOT}/${REL_SITE_HTML}" "${site}/index.html"
    copy_asset "${REPO_ROOT}/${REL_CONTROLS}" "${site}/controls.txt"
    copy_asset "${REPO_ROOT}/${REL_GOLDEN}" "${site}/golden.txt"
    copy_asset "${pkg}/${OUT_NAME}.js" "${site}/${OUT_NAME}.js"
    copy_asset "${pkg}/${OUT_NAME}_bg.wasm" "${site}/${OUT_NAME}_bg.wasm"
    if [ "${plant}" = control ]; then plant_control "${site}/index.html"; fi

    probador serve -d "${site}" -p "${PORT}" > "${LOCAL_TMP}/serve-${label}.log" 2>&1 &
    SERVER_PID=$!
    local i up=0
    for ((i = 1; i <= 40; i++)); do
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

# One planted build (kfocus MODE into scratch OUT) must turn the run red, and its own case
# (CASE_NAME) must be FAIL. Other red cases are allowed: a planted build may also redden later cases.
plant_red() {
    local mode="$1" out="$2" case_name="$3" log rc=0
    log="${LOCAL_TMP}/${out}-run.log"
    remote_build "${mode}" "${out}"
    run_browser "${out}" > "${log}" 2>&1 || rc=$?
    cat "${log}"
    [ "${rc}" -ne 0 ] || fail "self-test: the planted ${mode} build did NOT turn the run red"
    grep -q -E "^CASE ${case_name} FAIL " "${log}" \
        || fail "self-test: ${case_name} did not FAIL under the planted ${mode} build"
}

# Prints the hash the page measures, as a golden.txt line. Writes nothing; a person copies it in.
print_golden() {
    preflight
    ship_bundle
    remote_build clean pkg-clean
    local log="${LOCAL_TMP}/golden-run.log" rc=0 measured
    run_browser pkg-clean > "${log}" 2>&1 || rc=$?
    cat "${log}"
    measured="$(sed -n 's/^CASE PAGE_PIXELS [A-Z]* measured=\([0-9a-f]*\) .*/\1/p' "${log}" | tail -n 1)"
    [[ "${measured}" =~ ^[0-9a-f]{64}$ ]] || fail "no measured hash in the PAGE_PIXELS line (run exit ${rc})"
    echo "GOLDEN sha256 ${measured}"
}

self_test() {
    preflight
    ship_bundle

    echo "--- step 1: clean build must PASS"
    remote_build clean pkg-clean
    run_browser pkg-clean || fail "self-test step 1: clean build did not pass"

    echo "--- step 2: planted ramp in paint.rs must turn DELTA_CHANGED_PIXEL FAIL"
    plant_red planted pkg-planted DELTA_CHANGED_PIXEL

    echo "--- step 2c: a planted drop in brush_scatter.rs must turn BRUSH_SCATTER_TO_MAP FAIL"
    plant_red brush pkg-brush BRUSH_SCATTER_TO_MAP

    echo "--- step 2d: a planted one-colour change in paint.rs must turn PAGE_PIXELS FAIL"
    plant_red colour pkg-colour PAGE_PIXELS

    echo "--- step 2b: an unlisted data-control button must turn CONTROL_LIST FAIL"
    local control_log="${LOCAL_TMP}/control-run.log" rc_control=0
    run_browser pkg-clean control > "${control_log}" 2>&1 || rc_control=$?
    cat "${control_log}"
    [ "${rc_control}" -ne 0 ] && grep -q -E "^CASE CONTROL_LIST FAIL " "${control_log}" \
        || fail "self-test step 2b: unlisted control did not turn CONTROL_LIST FAIL"

    echo "--- step 3: scratch clone restored; a clean build must PASS again"
    remote_build clean pkg-restored
    run_browser pkg-restored || fail "self-test step 3: restored build did not pass"

    echo "SELF-TEST PASS: planted ramp turned DELTA_CHANGED_PIXEL red; clean runs green before and after restore"
}

case "${1:-}" in
    "") normal_run ;;
    --self-test) self_test ;;
    --print-golden) print_golden ;;
    *) fail "unknown argument '${1}' (use no arguments, --self-test or --print-golden)" ;;
esac
