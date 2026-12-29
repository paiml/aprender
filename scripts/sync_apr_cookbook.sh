#!/usr/bin/env bash
# sync_apr_cookbook.sh — Sync paiml/apr-cookbook and active sibling repos to a
# published aprender crates.io version after SMOKE_RESULT PASS.
# Pure bash/awk (zero Python). Supports --self-test / --verify-sync, --dry-run, --non-blocking.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_MANIFEST="${SCRIPT_DIR}/sibling-repos.tsv"
DEFAULT_IGNORE="${SCRIPT_DIR}/sibling-repos-ignore.tsv"

SCRATCH=()
cleanup() {
    local d tmp_root
    tmp_root="${TMPDIR:-/tmp}"
    tmp_root="${tmp_root%/}"
    [ -n "$tmp_root" ] || tmp_root="/tmp"
    for d in "${SCRATCH[@]}"; do
        if [ -n "$d" ] && [ -d "$d" ]; then
            case "$d" in
                /tmp/?*|"${tmp_root}"/?*) rm -rf -- "${d:?}" ;;
            esac
        fi
    done
}
trap cleanup EXIT

err() { printf 'sync_apr_cookbook: error: %s\n' "$*" >&2; return 1; }
die() { printf 'sync_apr_cookbook: error: %s\n' "$*" >&2; exit 1; }
require_arg() { [ "$2" -ge 2 ] || die "option $1 requires a value"; }
norm_tmp_base() {
    local base="${TMPDIR:-/tmp}"
    base="${base%/}"
    printf '%s\n' "${base:-/tmp}"
}

valid_semver() {
    grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?$' <<< "$1"
}

valid_sha() { grep -Eq '^[0-9a-f]{40}$' <<< "$1"; }
valid_repo() { grep -Eq '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$' <<< "$1"; }
valid_pos_int() { grep -Eq '^[1-9][0-9]*$' <<< "$1"; }

# Validate and emit matching rows from sibling-repos.tsv (6 tab-separated columns).
select_manifest_rows() {
    local manifest="$1" scope_filter="$2" repo_filter="$3"
    [ -f "$manifest" ] && [ -r "$manifest" ] || { err "missing/unreadable manifest: $manifest"; return 1; }
    local line_no=0 matched=0 tab_count line repo strategy pin_kind files check_cmd scope extra seen=" "
    while IFS= read -r line || [ -n "$line" ]; do
        line_no=$((line_no + 1))
        case "$line" in ""|\#*) continue ;; esac
        [ "$line" = $'repo\tstrategy\tpin_kind\tfiles\tcheck_cmd\tscope' ] && continue
        tab_count=$(awk -F'\t' '{print NF}' <<< "$line")
        [ "$tab_count" -eq 6 ] || { err "malformed TSV at ${manifest}:${line_no}: expected 6 cols, got ${tab_count}"; return 1; }
        IFS=$'\t' read -r repo strategy pin_kind files check_cmd scope extra <<< "$line"
        [ -z "${extra:-}" ] || { err "malformed TSV at ${manifest}:${line_no}: trailing data"; return 1; }
        valid_repo "$repo" || { err "malformed TSV at ${manifest}:${line_no}: invalid repo '${repo}'"; return 1; }
        case "$seen" in *" ${repo} "*) err "duplicate repo '${repo}' at ${manifest}:${line_no}"; return 1 ;; esac
        seen="${seen}${repo} "
        case "$strategy" in cargo_bump|crates_migrate|workflow_dispatch) ;; *) err "invalid strategy '${strategy}' at ${manifest}:${line_no}"; return 1 ;; esac
        case "$pin_kind" in semver|exact|crates_exact) ;; *) err "invalid pin_kind '${pin_kind}' at ${manifest}:${line_no}"; return 1 ;; esac
        [ -n "$files" ] && [ -n "$check_cmd" ] || { err "empty files/check_cmd at ${manifest}:${line_no}"; return 1; }
        case "$scope" in lockstep|sibling|opt-in) ;; *) err "invalid scope '${scope}' at ${manifest}:${line_no}"; return 1 ;; esac
        if [ -n "$repo_filter" ]; then
            [ "$repo" = "$repo_filter" ] || continue
        else
            case "$scope_filter" in
                lockstep) [ "$scope" = "lockstep" ] || continue ;;
                sibling) [ "$scope" = "lockstep" ] || [ "$scope" = "sibling" ] || continue ;;
                all) ;;
                *) err "invalid --scope '${scope_filter}' (expected lockstep|sibling|all)"; return 1 ;;
            esac
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$repo" "$strategy" "$pin_kind" "$files" "$check_cmd" "$scope"
        matched=$((matched + 1))
    done < "$manifest"
    [ "$matched" -gt 0 ] || { err "anti-vacuity: 0 manifest rows matched (scope=${scope_filter}, repo=${repo_filter:-*})"; return 1; }
}

# Validate and emit ignored repo names from sibling-repos-ignore.tsv (2 tab-separated columns).
load_ignore_repos() {
    local ignore_file="$1"
    [ -f "$ignore_file" ] && [ -r "$ignore_file" ] || { err "missing/unreadable ignore manifest: $ignore_file"; return 1; }
    local line_no=0 count=0 tab_count line repo reason extra seen=" "
    while IFS= read -r line || [ -n "$line" ]; do
        line_no=$((line_no + 1))
        case "$line" in ""|\#*) continue ;; esac
        [ "$line" = $'repo\treason' ] && continue
        tab_count=$(awk -F'\t' '{print NF}' <<< "$line")
        [ "$tab_count" -eq 2 ] || { err "malformed ignore TSV at ${ignore_file}:${line_no}: expected 2 cols, got ${tab_count}"; return 1; }
        IFS=$'\t' read -r repo reason extra <<< "$line"
        [ -z "${extra:-}" ] || { err "malformed ignore TSV at ${ignore_file}:${line_no}: trailing data"; return 1; }
        valid_repo "$repo" || { err "malformed ignore TSV at ${ignore_file}:${line_no}: invalid repo '${repo}'"; return 1; }
        [ -n "$reason" ] || { err "empty reason at ${ignore_file}:${line_no}"; return 1; }
        case "$seen" in *" ${repo} "*) err "duplicate ignore repo '${repo}' at ${ignore_file}:${line_no}"; return 1 ;; esac
        seen="${seen}${repo} "
        printf '%s\n' "$repo"
        count=$((count + 1))
    done < "$ignore_file"
    [ "$count" -gt 0 ] || { err "anti-vacuity: 0 repos found in ignore manifest $ignore_file"; return 1; }
}

# Fail loudly if any repo appears in both active manifest and ignore list.
validate_manifest_disjoint() {
    local manifest="$1" ignore_file="$2" active ignored overlap
    active=$(select_manifest_rows "$manifest" "all" "" | awk -F'\t' '{print $1}' | sort -u) || return 1
    ignored=$(load_ignore_repos "$ignore_file" | sort -u) || return 1
    overlap=$(comm -12 <(printf '%s\n' "$active") <(printf '%s\n' "$ignored"))
    [ -z "$overlap" ] || { err "manifest/ignore overlap: $(tr '\n' ' ' <<< "$overlap")"; return 1; }
}

# Bumps all active aprender / aprender-* dependency pins in Cargo.toml to $1.
# Optional $3 pin_kind: semver (default, preserves "=" if present) | exact | crates_exact.
# Optional $4 allow_zero: 0 (default, anti-vacuity) | 1 (caller enforces repo-level anti-vacuity).
bump_cargo_toml() {
    local target_ver="$1" cargo_toml="$2" pin_kind="${3:-semver}" allow_zero="${4:-0}"
    [ -f "$cargo_toml" ] || { err "missing Cargo.toml: $cargo_toml"; return 1; }
    local force_exact=0
    case "$pin_kind" in
        exact|crates_exact) force_exact=1 ;;
        semver) force_exact=0 ;;
        *) err "invalid pin_kind: $pin_kind"; return 1 ;;
    esac
    local tmp_out="${cargo_toml}.sync.tmp" count_file="${cargo_toml}.sync.cnt" bumped
    awk -v ver="$target_ver" -v exact="$force_exact" -v cf="$count_file" '
        function fmt_ver(ex) { return (exact == 1 || substr(ex, 1, 1) == "=") ? "=" ver : ver }
        function repl_q(s,   b, oldv, a) {
            if (match(s, /"[^"]+"/)) {
                b = substr(s, 1, RSTART - 1); oldv = substr(s, RSTART + 1, RLENGTH - 2)
                a = substr(s, RSTART + RLENGTH); return b "\"" fmt_ver(oldv) "\"" a
            }
            return s
        }
        function repl_vk(s,   b, seg, a, oldv) {
            if (match(s, /version[[:space:]]*=[[:space:]]*"[^"]+"/)) {
                b = substr(s, 1, RSTART - 1); seg = substr(s, RSTART, RLENGTH); a = substr(s, RSTART + RLENGTH)
                if (match(seg, /"[^"]+"/)) {
                    oldv = substr(seg, RSTART + 1, RLENGTH - 2)
                    return b "version = \"" fmt_ver(oldv) "\"" a
                }
            }
            return s
        }
        BEGIN { n = 0; in_deps = 0; in_apr_tbl = 0 }
        /^[[:space:]]*#/ { print; next }
        /^[[:space:]]*\[/ {
            in_apr_tbl = ($0 ~ /^[[:space:]]*\[[^]]*dependencies\.aprender(-[A-Za-z0-9_-]+)?[[:space:]]*\]/) ? 1 : 0
            in_deps = ($0 ~ /^[[:space:]]*\[((dev-|build-|workspace\.)?dependencies|target\.[^]]+\.(dev-|build-)?dependencies)[[:space:]]*\]/) ? 1 : 0
            print; next
        }
        in_apr_tbl && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]+"/ { $0 = repl_q($0); n++; print; next }
        !in_deps { print; next }
        /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{.*package[[:space:]]*=[[:space:]]*"/ {
            if ($0 ~ /package[[:space:]]*=[[:space:]]*"aprender(-[A-Za-z0-9_-]+)?"/ && $0 ~ /version[[:space:]]*=[[:space:]]*"[^"]+"/) {
                $0 = repl_vk($0); n++
            }
            print; next
        }
        /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?[[:space:]]*=[[:space:]]*"[^"]+"/ { $0 = repl_q($0); n++; print; next }
        /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?[[:space:]]*=[[:space:]]*\{/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]+"/) { $0 = repl_vk($0); n++ }
            print; next
        }
        { print }
        END { printf "%d\n", n > cf }
    ' "$cargo_toml" > "$tmp_out" || { rm -f -- "$tmp_out" "$count_file"; return 1; }
    bumped=$(cat "$count_file")
    rm -f -- "$count_file"
    if [ "${bumped:-0}" -eq 0 ] && [ "$allow_zero" -eq 0 ]; then
        rm -f -- "$tmp_out"
        err "anti-vacuity: 0 aprender-* pins found in $cargo_toml"
        return 1
    fi
    mv -- "$tmp_out" "$cargo_toml"
    printf '%s\n' "$bumped"
}

# Extract unique sorted aprender / aprender-* crate names from dependency sections.
extract_aprender_crates() {
    local crates
    crates=$(awk '
        BEGIN { in_deps = 0 }
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*\[/ {
            if ($0 ~ /^[[:space:]]*\[[^]]*dependencies\.aprender(-[A-Za-z0-9_-]+)?[[:space:]]*\]/) {
                s = $0; sub(/.*dependencies\./, "", s); sub(/[[:space:]]*\].*$/, "", s)
                print s; in_deps = 0; next
            }
            in_deps = ($0 ~ /^[[:space:]]*\[((dev-|build-|workspace\.)?dependencies|target\.[^]]+\.(dev-|build-)?dependencies)[[:space:]]*\]/) ? 1 : 0
            next
        }
        !in_deps { next }
        /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{.*package[[:space:]]*=[[:space:]]*"/ {
            if (match($0, /package[[:space:]]*=[[:space:]]*"aprender(-[A-Za-z0-9_-]+)?"/)) {
                s = substr($0, RSTART, RLENGTH); gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s); print s
            }
            next
        }
        /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?[[:space:]]*=/ {
            if (match($0, /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?/)) {
                s = substr($0, RSTART, RLENGTH); gsub(/^[[:space:]]*/, "", s); print s
            }
            next
        }
    ' "$@" | sort -u)
    [ -n "$crates" ] || { err "anti-vacuity: 0 aprender-* crates found for scoped cargo update"; return 1; }
    printf '%s\n' "$crates"
}

# Run `cargo update` ALWAYS scoped with `-p <crate>` for bumped aprender crates.
run_scoped_cargo_update() {
    local cargo_bin="$1" target_dir="$2"
    shift 2
    [ "$#" -gt 0 ] || { err "anti-vacuity: no Cargo.toml files provided for scoped cargo update"; return 1; }
    local crates crate
    crates=$(extract_aprender_crates "$@") || return 1
    local p_flags=()
    while IFS= read -r crate; do
        [ -n "$crate" ] || continue
        p_flags+=("-p" "$crate")
    done <<< "$crates"
    [ "${#p_flags[@]}" -gt 0 ] || { err "anti-vacuity: 0 -p flags built for scoped cargo update"; return 1; }
    CARGO_TARGET_DIR="$target_dir" "$cargo_bin" update --quiet "${p_flags[@]}"
}

run_self_test() {
    local work_base td
    work_base=$(norm_tmp_base)
    mkdir -p "$work_base"
    td=$(mktemp -d "${work_base}/sync-cookbook-st.XXXXXX")
    SCRATCH+=("$td")

    # 1. Valid mixed-form Cargo.toml (both direct aprender-* and package="aprender-*")
    cat > "$td/Cargo.toml" <<'EOF'
[package]
name = "apr-cookbook"
version = "0.1.0"

[features]
aprender-gpu = ["aprender-compute/cuda"]

[dependencies]
# aprender-core = "0.76.1"
aprender = { version = "0.76.1", package = "aprender-core", features = ["format-compression"] }
aprender-compute = "0.76.1"
aprender-train = { version = "=0.76.1", features = ["cuda"] }
alimentar = { version = "0.76.1", package = "aprender-data", features = ["doctest"] }
aprender-fake = { version = "1.0.0", package = "other-crate" }
ndarray = "0.16"

[dependencies.aprender-shell]
version = "0.76.1"
EOF
    local cnt
    cnt=$(bump_cargo_toml "0.77.0" "$td/Cargo.toml")
    [ "$cnt" = "5" ] || die "selftest: expected 5 bumped pins, got $cnt"
    grep -Fq 'version = "0.1.0"' "$td/Cargo.toml" || die "selftest: package version mutated"
    grep -Fq 'ndarray = "0.16"' "$td/Cargo.toml" || die "selftest: unrelated dep mutated"
    grep -Fq '# aprender-core = "0.76.1"' "$td/Cargo.toml" || die "selftest: comment mutated"
    grep -Fq 'aprender-gpu = ["aprender-compute/cuda"]' "$td/Cargo.toml" || die "selftest: features mutated"
    grep -Fq 'aprender-fake = { version = "1.0.0", package = "other-crate" }' "$td/Cargo.toml" || die "selftest: non-aprender pkg mutated"
    grep -Fq 'aprender-compute = "0.77.0"' "$td/Cargo.toml" || die "selftest: direct pin not bumped"
    grep -Fq 'aprender-train = { version = "=0.77.0", features = ["cuda"] }' "$td/Cargo.toml" || die "selftest: exact pin prefix not preserved"
    grep -Fq 'version = "0.77.0", package = "aprender-core"' "$td/Cargo.toml" || die "selftest: package pin not bumped"
    awk '/^\[dependencies\.aprender-shell\]/{f=1;next} f && /version = "0\.77\.0"/{ok=1} END{exit !ok}' "$td/Cargo.toml" || die "selftest: table aprender-* pin not bumped"

    # 2. Anti-vacuity: 0 aprender-* pins must fail loudly
    printf '[package]\nname = "empty"\nversion = "0.1.0"\n[dependencies]\nserde = "1"\n' > "$td/empty.toml"
    if ( bump_cargo_toml "0.77.0" "$td/empty.toml" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on 0-pin Cargo.toml"
    fi

    # 3. Invalid semver must fail loudly
    if valid_semver "not-a-semver" || valid_semver ""; then
        die "selftest: accepted invalid semver"
    fi
    valid_semver "0.78.0" || die "selftest: rejected valid semver 0.78.0"

    # 4. Exact pin_kind, scoped cargo update, CLI arity, and trailing-slash cleanup
    cnt=$(bump_cargo_toml "0.84.0" "$td/Cargo.toml" "exact")
    [ "$cnt" = "5" ] || die "selftest: expected 5 exact bumps, got $cnt"
    grep -Fq 'aprender-compute = "=0.84.0"' "$td/Cargo.toml" || die "selftest: exact mode missed ="
    printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" > "${MOCK_CARGO_LOG}"\n' > "$td/mock_cargo.sh"
    chmod +x "$td/mock_cargo.sh"
    MOCK_CARGO_LOG="$td/cargo_args.log" run_scoped_cargo_update "$td/mock_cargo.sh" "$td/target" "$td/Cargo.toml"
    [ "$(cat "$td/cargo_args.log")" = "update --quiet -p aprender-compute -p aprender-core -p aprender-data -p aprender-shell -p aprender-train" ] \
        || die "selftest: unexpected scoped cargo update args: '$(cat "$td/cargo_args.log")'"
    if MOCK_CARGO_LOG="$td/cargo_args.log" run_scoped_cargo_update "$td/mock_cargo.sh" "$td/target" "$td/empty.toml" >/dev/null 2>&1; then
        die "selftest: expected anti-vacuity failure on 0-crate scoped cargo update"
    fi
    if bash "${SCRIPT_DIR}/sync_apr_cookbook.sh" --repo >/dev/null 2>&1; then
        die "selftest: expected failure on trailing --repo without value"
    fi
    local trail_dir
    trail_dir=$(mktemp -d "${work_base}/sync-trail.XXXXXX")
    ( TMPDIR="${work_base}/"; SCRATCH=("$trail_dir"); cleanup )
    [ ! -d "$trail_dir" ] || die "selftest: cleanup failed with trailing slash"

    # 5. Validators, real manifests, duplicate & overlap rejection
    valid_sha "8d5bf9b39aa436b49569302c68a4d39d4b321d64" || die "selftest: rejected valid sha"
    if valid_sha "deadbeef" || valid_repo "bad repo" || valid_pos_int "0"; then
        die "selftest: accepted invalid sha/repo/int"
    fi
    local lock_cnt sib_cnt all_cnt ign_cnt
    lock_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "lockstep" "" | wc -l)
    sib_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "sibling" "" | wc -l)
    all_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "all" "" | wc -l)
    [ "$lock_cnt" -ge 1 ] && [ "$sib_cnt" -gt "$lock_cnt" ] && [ "$all_cnt" -gt "$sib_cnt" ] || die "selftest: bad manifest scope counts"
    ign_cnt=$(load_ignore_repos "$DEFAULT_IGNORE" | wc -l)
    [ "$ign_cnt" -ge 30 ] || die "selftest: expected >=30 ignore rows, got $ign_cnt"
    validate_manifest_disjoint "$DEFAULT_MANIFEST" "$DEFAULT_IGNORE" || die "selftest: real manifest/ignore overlap"
    printf 'repo\tstrategy\tpin_kind\tfiles\tcheck_cmd\tscope\npaiml/a\tcargo_bump\tsemver\tCargo.toml\ttrue\tlockstep\npaiml/a\tcargo_bump\tsemver\tCargo.toml\ttrue\tlockstep\n' > "$td/dup.tsv"
    if select_manifest_rows "$td/dup.tsv" "all" "" >/dev/null 2>&1; then die "selftest: accepted duplicate manifest repo"; fi
    printf 'repo\treason\npaiml/a\treason\npaiml/a\treason\n' > "$td/dup_ign.tsv"
    if load_ignore_repos "$td/dup_ign.tsv" >/dev/null 2>&1; then die "selftest: accepted duplicate ignore repo"; fi
    printf 'repo\tstrategy\tpin_kind\tfiles\tcheck_cmd\tscope\npaiml/a\tcargo_bump\tsemver\tCargo.toml\ttrue\tlockstep\n' > "$td/one.tsv"
    printf 'repo\treason\npaiml/a\toverlap\n' > "$td/one_ign.tsv"
    if validate_manifest_disjoint "$td/one.tsv" "$td/one_ign.tsv" >/dev/null 2>&1; then die "selftest: accepted manifest/ignore overlap"; fi

    printf 'sync_apr_cookbook self-test: PASS (5/5)\n'
    exit 0
}

VERSION=""
DRY_RUN=0
NON_BLOCKING=0
REPO="paiml/apr-cookbook"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync|--self-test) run_self_test ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --repo) require_arg "$1" "$#"; REPO="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s <version> [--dry-run] [--non-blocking] [--repo owner/name] | --verify-sync\n' "$0"
            exit 0
            ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$VERSION" ] || die "unexpected arg: $1"; VERSION="$1"; shift ;;
    esac
done

[ -n "$VERSION" ] || die "missing target version (e.g. 0.77.0)"
valid_semver "$VERSION" || die "invalid semver: '$VERSION'"

GH_BIN="${GH:-$(command -v gh || true)}"
[ -n "$GH_BIN" ] || die "gh CLI not found in PATH"

WORK_BASE=$(norm_tmp_base)
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-cookbook-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")
TARGET_DIR="${CARGO_TARGET_DIR:-"$WORK/target"}"

git clone --depth=50 "https://github.com/${REPO}.git" "$WORK/repo" --quiet
cd "$WORK/repo" || die "failed to enter $WORK/repo"

BUMPED=$(bump_cargo_toml "$VERSION" "$WORK/repo/Cargo.toml")
printf 'sync_apr_cookbook: bumped %s aprender-* pin(s) to %s\n' "$BUMPED" "$VERSION"

if git diff --quiet -- Cargo.toml; then
    printf 'COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s repo=%s\n' "$VERSION" "$REPO"
    exit 0
fi

BRANCH="chore/sync-aprender-${VERSION}"
git checkout -b "$BRANCH" --quiet

check_rc=0
set +e
(
    set -euo pipefail
    run_scoped_cargo_update "${CARGO:-cargo}" "$TARGET_DIR" "$WORK/repo/Cargo.toml"
    CARGO_TARGET_DIR="$TARGET_DIR" cargo check --examples --tests --quiet
) >"$WORK/check.log" 2>&1
check_rc=$?
set -e

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'COOKBOOK_SYNC_STATUS=DRY_RUN version=%s bumped=%s check_rc=%s\n' "$VERSION" "$BUMPED" "$check_rc"
    [ "$check_rc" -eq 0 ] || tail -n 20 "$WORK/check.log" >&2
    exit "$check_rc"
fi

if [ "$check_rc" -ne 0 ] && [ "$NON_BLOCKING" -eq 0 ]; then
    tail -n 30 "$WORK/check.log" >&2
    die "cargo check --examples --tests failed for $VERSION (rc=$check_rc)"
fi

git add Cargo.toml Cargo.lock
TITLE="chore(deps): sync aprender-* pins to ${VERSION}"
STATUS_TAG="PASS"
BODY="Automated post-publish sync after aprender v${VERSION} crates.io SMOKE_RESULT PASS.
- Bumped ${BUMPED} \`aprender-*\` pins in \`Cargo.toml\` and regenerated \`Cargo.lock\`.
- \`cargo check --examples --tests\`: PASS."

if [ "$check_rc" -ne 0 ]; then
    TITLE="[needs-fix] ${TITLE}"
    STATUS_TAG="NEEDS_FIX"
    ERR_TAIL=$(tail -n 25 "$WORK/check.log")
    BODY="Automated post-publish sync after aprender v${VERSION} crates.io SMOKE_RESULT PASS.
- Bumped ${BUMPED} \`aprender-*\` pins in \`Cargo.toml\` and regenerated \`Cargo.lock\`.
- \`cargo check --examples --tests\`: FAILED (rc=${check_rc}) — needs API adaptation:
\`\`\`
${ERR_TAIL}
\`\`\`"
fi

git commit -m "$TITLE" --quiet
git push -u origin "$BRANCH" --quiet
PR_URL=$("$GH_BIN" pr create --repo "$REPO" --head "$BRANCH" --base main --title "$TITLE" --body "$BODY")
printf 'COOKBOOK_SYNC_STATUS=%s version=%s bumped=%s pr=%s\n' "$STATUS_TAG" "$VERSION" "$BUMPED" "$PR_URL"
