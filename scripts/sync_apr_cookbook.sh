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
valid_nonneg_int() { [[ "$1" =~ ^(0|[1-9][0-9]{0,5})$ ]]; }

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

# Check whether crate@version is live on crates.io: 0=live(200), 1=absent(404), 2=error.
crate_live_on_crates_io() {
    local crate="$1" ver="$2" rc=0 code
    if [ -n "${CRATES_CHECK_CMD:-}" ]; then
        "$CRATES_CHECK_CMD" "$crate" "$ver" || rc=$?
        return "$rc"
    fi
    code=$(curl -sS --connect-timeout 10 --max-time 20 -o /dev/null -w '%{http_code}' \
        -A 'aprender-sibling-sync/1.0' "https://crates.io/api/v1/crates/${crate}/${ver}" || printf '000')
    case "$code" in
        200) return 0 ;; 404) return 1 ;;
        *) err "crates.io lookup failed for ${crate}@${ver} (HTTP ${code})"; return 2 ;;
    esac
}

# Extract aprender / aprender-* crate names referenced via git = "...paiml/aprender...".
extract_aprender_git_crates() {
    awk '/^[[:space:]]*#/ { next } /github\.com\/paiml\/aprender(\.git)?"/ {
        if (match($0, /package[[:space:]]*=[[:space:]]*"aprender(-[A-Za-z0-9_-]+)?"/)) {
            s = substr($0, RSTART, RLENGTH); gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s); print s
        } else if (match($0, /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?[[:space:]]*=/)) {
            s = substr($0, RSTART, RLENGTH); gsub(/^[[:space:]]*|[[:space:]]*=$/, "", s); print s
        }
    }' "$1" | sort -u
}

# Migrate git rev pins for paiml/aprender in Cargo.toml, plus any regular aprender pins.
# Optional $4 allow_empty_ws=1 permits a [workspace] root with 0 pins after prior patch removal.
migrate_cargo_git_or_bump() {
    local target_ver="$1" target_sha="$2" cargo_toml="$3" allow_empty_ws="${4:-0}"
    [ -f "$cargo_toml" ] || { err "missing Cargo.toml: $cargo_toml"; return 1; }
    local git_crates
    git_crates=$(extract_aprender_git_crates "$cargo_toml")
    if [ -z "$git_crates" ]; then
        local az=0
        if [ "$allow_empty_ws" -eq 1 ] && grep -Eq '^[[:space:]]*\[workspace\][[:space:]]*$' "$cargo_toml"; then az=1; fi
        bump_cargo_toml "$target_ver" "$cargo_toml" "crates_exact" "$az"
        return $?
    fi
    local live_list=" " crate rc
    while IFS= read -r crate; do
        [ -n "$crate" ] || continue
        rc=0; crate_live_on_crates_io "$crate" "$target_ver" || rc=$?
        if [ "$rc" -eq 0 ]; then live_list="${live_list}${crate} "
        elif [ "$rc" -eq 1 ]; then
            valid_sha "$target_sha" || { err "crate ${crate}@${target_ver} absent on crates.io and --sha <40-hex> not provided"; return 1; }
        else return 1; fi
    done <<< "$git_crates"
    local tmp_out="${cargo_toml}.sync.tmp" count_file="${cargo_toml}.sync.cnt" git_bumped
    awk -v ver="$target_ver" -v sha="$target_sha" -v live="$live_list" -v cf="$count_file" '
        function is_live(nm) { return index(live, " " nm " ") > 0 }
        function cname_of(ln,   s) {
            if (match(ln, /package[[:space:]]*=[[:space:]]*"aprender(-[A-Za-z0-9_-]+)?"/)) {
                s = substr(ln, RSTART, RLENGTH); gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s); return s
            }
            if (match(ln, /^[[:space:]]*aprender(-[A-Za-z0-9_-]+)?[[:space:]]*=/)) {
                s = substr(ln, RSTART, RLENGTH); gsub(/^[[:space:]]*|[[:space:]]*=$/, "", s); return s
            }
            return ""
        }
        function strip_kv(s, pat) {
            if (sub(",[[:space:]]*" pat, "", s)) return s
            if (sub(pat "[[:space:]]*,[[:space:]]*", "", s)) return s
            sub(pat, "", s); return s
        }
        function migrate_inline(ln,   s, gpat, rpat) {
            gpat = "git[[:space:]]*=[[:space:]]*\"https://github\\.com/paiml/aprender(\\.git)?\""
            rpat = "rev[[:space:]]*=[[:space:]]*\"[0-9a-f][0-9a-f]*\""
            if (ln !~ gpat) return ""
            s = strip_kv(strip_kv(ln, gpat), rpat)
            if (s ~ /version[[:space:]]*=[[:space:]]*"[^"]+"/) sub(/version[[:space:]]*=[[:space:]]*"[^"]+"/, "version = \"=" ver "\"", s)
            else if (s ~ /\{[[:space:]]*\}/) sub(/\{[[:space:]]*\}/, "{ version = \"=" ver "\" }", s)
            else sub(/\{[[:space:]]*/, "{ version = \"=" ver "\", ", s)
            return s
        }
        function flush_patch(   i) {
            if (p_keep || !p_rem) { for (i = 1; i <= p_len; i++) print p_buf[i] }
            p_len = 0; p_keep = 0; p_rem = 0
        }
        BEGIN { n = 0; in_p = 0; p_len = 0; p_keep = 0; p_rem = 0 }
        /^[[:space:]]*\[/ {
            if (in_p) { flush_patch(); in_p = 0 }
            if ($0 ~ /^[[:space:]]*\[patch\.crates-io\][[:space:]]*$/) { in_p = 1; p_buf[++p_len] = $0; next }
            print; next
        }
        in_p {
            if ($0 !~ /^[[:space:]]*#/ && $0 ~ /github\.com\/paiml\/aprender(\.git)?"/) {
                cn = cname_of($0)
                if (cn != "" && is_live(cn)) { n++; p_rem = 1; next }
                if (sub(/rev[[:space:]]*=[[:space:]]*"[0-9a-f][0-9a-f]*"/, "rev = \"" sha "\"")) n++
                p_keep = 1; p_buf[++p_len] = $0; next
            }
            if ($0 !~ /^[[:space:]]*$/ && $0 !~ /^[[:space:]]*#/) p_keep = 1
            p_buf[++p_len] = $0; next
        }
        /^[[:space:]]*#/ { print; next }
        /github\.com\/paiml\/aprender(\.git)?"/ {
            cn = cname_of($0)
            if (cn != "" && is_live(cn)) {
                migrated = migrate_inline($0)
                if (migrated != "") { $0 = migrated; n++ }
                print; next
            }
            if (sub(/rev[[:space:]]*=[[:space:]]*"[0-9a-f][0-9a-f]*"/, "rev = \"" sha "\"")) n++
            print; next
        }
        { print }
        END { if (in_p) flush_patch(); printf "%d\n", n > cf }
    ' "$cargo_toml" > "$tmp_out" || { rm -f -- "$tmp_out" "$count_file"; return 1; }
    git_bumped=$(cat "$count_file"); rm -f -- "$count_file"
    if [ "${git_bumped:-0}" -eq 0 ]; then
        rm -f -- "$tmp_out"; err "anti-vacuity: 0 aprender git pins migrated/updated in $cargo_toml"; return 1
    fi
    mv -- "$tmp_out" "$cargo_toml"
    bump_cargo_toml "$target_ver" "$cargo_toml" "crates_exact" 1 >/dev/null || return 1
    printf '%s\n' "$git_bumped"
}

bump_plain_version_file() {
    local target_ver="$1" ver_file="$2" cur
    [ -f "$ver_file" ] || { err "missing version file: $ver_file"; return 1; }
    cur=$(tr -d '[:space:]' < "$ver_file")
    valid_semver "$cur" || { err "anti-vacuity: invalid semver '${cur}' in $ver_file"; return 1; }
    printf '%s\n' "$target_ver" > "${ver_file}.sync.tmp"
    mv -- "${ver_file}.sync.tmp" "$ver_file"
    printf '1\n'
}

bump_rust_version_const() {
    local target_ver="$1" rs_file="$2" tmp_out count_file bumped
    [ -f "$rs_file" ] || { err "missing Rust file: $rs_file"; return 1; }
    tmp_out="${rs_file}.sync.tmp"; count_file="${rs_file}.sync.cnt"
    awk -v ver="$target_ver" -v cf="$count_file" '
        BEGIN { n = 0 } /^[[:space:]]*\/\// { print; next }
        /const[[:space:]]+APRENDER_VERSION[[:space:]]*:[[:space:]]*&str[[:space:]]*=[[:space:]]*"[^"]+"/ { sub(/"[^"]+"/, "\"" ver "\""); n++ }
        { print } END { printf "%d\n", n > cf }
    ' "$rs_file" > "$tmp_out" || { rm -f -- "$tmp_out" "$count_file"; return 1; }
    bumped=$(cat "$count_file"); rm -f -- "$count_file"
    [ "${bumped:-0}" -gt 0 ] || { rm -f -- "$tmp_out"; err "anti-vacuity: 0 APRENDER_VERSION constants found in $rs_file"; return 1; }
    mv -- "$tmp_out" "$rs_file"
    printf '%s\n' "$bumped"
}

bump_target_file() {
    local strategy="$1" pin_kind="$2" target_ver="$3" target_sha="$4" filepath="$5" allow_empty_ws="${6:-0}"
    case "$(basename "$filepath")" in
        Cargo.toml)
            if [ "$strategy" = "crates_migrate" ]; then migrate_cargo_git_or_bump "$target_ver" "$target_sha" "$filepath" "$allow_empty_ws"
            else bump_cargo_toml "$target_ver" "$filepath" "$pin_kind"; fi ;;
        APR_VERSION) bump_plain_version_file "$target_ver" "$filepath" ;;
        *.rs) bump_rust_version_const "$target_ver" "$filepath" ;;
        *) err "unsupported sync target file: $filepath"; return 1 ;;
    esac
}

# Inspect open PRs without mutating them: EXISTING:<b#n>, CAP:<n>, or OK:<n>:<old_csv>.
check_open_prs() {
    local gh_bin="$1" repo="$2" target_ver="$3" max_open="$4" pr_list branch num existing="" unrelated=0 old_csv=""
    pr_list=$("$gh_bin" pr list --repo "$repo" --state open --limit 50 --json headRefName,number \
        --template '{{range .}}{{.headRefName}}{{"\t"}}{{.number}}{{"\n"}}{{end}}') || return 1
    while IFS=$'\t' read -r branch num; do
        [ -n "${branch:-}" ] || continue
        case "$branch" in
            "chore/sync-aprender-${target_ver}") existing="${branch}#${num}" ;;
            chore/sync-aprender-*) old_csv="${old_csv:+${old_csv},}${num}" ;;
            *) unrelated=$((unrelated + 1)) ;;
        esac
    done <<< "$pr_list"
    [ -z "$existing" ] || { printf 'EXISTING:%s\n' "$existing"; return 0; }
    if [ "$max_open" -gt 0 ] && [ "$unrelated" -ge "$max_open" ]; then printf 'CAP:%s\n' "$unrelated"; return 0; fi
    printf 'OK:%s:%s\n' "$unrelated" "$old_csv"
}

close_superseded_prs() {
    local gh_bin="$1" repo="$2" target_ver="$3" pr_url="$4" old_csv="$5" nums=() old_num
    [ -n "$old_csv" ] || return 0
    IFS=',' read -r -a nums <<< "$old_csv"
    for old_num in "${nums[@]}"; do
        [ -n "$old_num" ] || continue
        "$gh_bin" pr close "$old_num" --repo "$repo" --comment "Superseded by aprender v${target_ver} sync (${pr_url})." >/dev/null || return 1
    done
}

# Stage only bumped files plus any modified tracked Cargo.lock files (never git add -A).
stage_synced_files() {
    local repo_dir="$1" files_csv="$2" file_arr=() to_add=() rel_file dir_lock
    IFS=',' read -r -a file_arr <<< "$files_csv"
    for rel_file in "${file_arr[@]}"; do
        [ -n "$rel_file" ] || continue
        to_add+=("$rel_file")
        if [ "$(basename "$rel_file")" = "Cargo.toml" ]; then
            dir_lock="$(dirname "$rel_file")/Cargo.lock"; dir_lock="${dir_lock#./}"
            [ -f "${repo_dir}/${dir_lock}" ] && git -C "$repo_dir" ls-files --error-unmatch -- "$dir_lock" >/dev/null 2>&1 && to_add+=("$dir_lock")
        fi
    done
    [ -f "${repo_dir}/Cargo.lock" ] && git -C "$repo_dir" ls-files --error-unmatch -- "Cargo.lock" >/dev/null 2>&1 && to_add+=("Cargo.lock")
    git -C "$repo_dir" add -- "${to_add[@]}" || return 1
}

sync_one_repo() {
    local gh_bin="$1" work="$2" version="$3" sha="$4" dry_run="$5" non_blocking="$6" max_open="$7"
    local repo="$8" strategy="$9" pin_kind="${10}" files="${11}" check_cmd="${12}"
    if [ "$strategy" = "workflow_dispatch" ]; then
        local wf_file; wf_file=$(basename "$files")
        if [ "$dry_run" -eq 1 ]; then printf 'SIBLING_SYNC_STATUS=DRY_RUN_DISPATCH repo=%s version=%s workflow=%s\n' "$repo" "$version" "$wf_file"; return 0; fi
        "$gh_bin" workflow run "$wf_file" --repo "$repo" -f "version=${version}" || return 1
        printf 'SIBLING_SYNC_STATUS=DISPATCHED repo=%s version=%s workflow=%s\n' "$repo" "$version" "$wf_file"; return 0
    fi
    local pr_state="" old_csv=""
    if [ -n "$gh_bin" ]; then
        pr_state=$(check_open_prs "$gh_bin" "$repo" "$version" "$max_open") || return 1
        case "$pr_state" in
            EXISTING:*) printf 'SIBLING_SYNC_STATUS=SKIP_EXISTING_PR repo=%s version=%s existing=%s\n' "$repo" "$version" "${pr_state#EXISTING:}"; return 0 ;;
            CAP:*)
                printf 'SIBLING_SYNC_ALERT=PR_CAP_EXCEEDED repo=%s version=%s open_prs=%s max=%s\n' "$repo" "$version" "${pr_state#CAP:}" "$max_open" >&2
                [ "$non_blocking" -eq 0 ] && [ "$dry_run" -eq 0 ] && return 1; return 0 ;;
            OK:*) old_csv="${pr_state#OK:*:}" ;;
        esac
    fi
    local repo_slug="${repo//\//__}" repo_dir target_dir clone_url
    repo_dir="${work}/${repo_slug}"; target_dir="${CARGO_TARGET_DIR:-"${work}/target"}"; clone_url="${GIT_CLONE_BASE:-https://github.com}/${repo}.git"
    git clone --depth=50 "$clone_url" "$repo_dir" --quiet || return 1
    local total_bumped=0 rel_file abs_file cnt allow_ws=0 file_arr=() cargo_files=()
    IFS=',' read -r -a file_arr <<< "$files"
    [ "$strategy" = "crates_migrate" ] && [ "${#file_arr[@]}" -gt 1 ] && allow_ws=1
    for rel_file in "${file_arr[@]}"; do
        [ -n "$rel_file" ] || continue
        abs_file="${repo_dir}/${rel_file}"
        cnt=$(bump_target_file "$strategy" "$pin_kind" "$version" "$sha" "$abs_file" "$allow_ws") || return 1
        total_bumped=$((total_bumped + cnt))
        [ "$(basename "$abs_file")" = "Cargo.toml" ] && cargo_files+=("$abs_file")
    done
    [ "$total_bumped" -gt 0 ] || { err "anti-vacuity: 0 pins bumped across ${repo}"; return 1; }
    if git -C "$repo_dir" diff --quiet; then printf 'COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s repo=%s\n' "$version" "$repo"; return 0; fi
    local branch="chore/sync-aprender-${version}" check_rc=0 check_log="${work}/${repo_slug}.check.log" check_argv=()
    git -C "$repo_dir" checkout -b "$branch" --quiet || return 1
    read -r -a check_argv <<< "$check_cmd"
    set +e
    (
        set -euo pipefail
        case "$repo_dir" in *..* | "") exit 1 ;; esac
        # bashrs disable-next-line=SEC010
        cd -- "$repo_dir" || exit 1
        [ "${#cargo_files[@]}" -eq 0 ] || run_scoped_cargo_update "${CARGO:-cargo}" "$target_dir" "${cargo_files[@]}" || exit $?
        CARGO_TARGET_DIR="$target_dir" "${check_argv[@]}"
    ) > "$check_log" 2>&1
    check_rc=$?; set -e
    if [ "$dry_run" -eq 1 ]; then
        printf 'COOKBOOK_SYNC_STATUS=DRY_RUN version=%s repo=%s bumped=%s check_rc=%s\n' "$version" "$repo" "$total_bumped" "$check_rc"
        [ "$check_rc" -eq 0 ] || tail -n 20 "$check_log" >&2; return "$check_rc"
    fi
    if [ "$check_rc" -ne 0 ] && [ "$non_blocking" -eq 0 ]; then tail -n 30 "$check_log" >&2; err "check failed for ${repo} (${version}, rc=${check_rc})"; return 1; fi
    stage_synced_files "$repo_dir" "$files" || return 1
    local title="chore(deps): sync aprender-* pins to ${version}" status_tag="PASS" body base_branch pr_url err_tail
    body="Automated post-publish sync after aprender v${version} crates.io SMOKE_RESULT PASS.
- Updated ${total_bumped} pin(s) (${strategy}/${pin_kind}).
- ${check_cmd}: PASS."
    if [ "$check_rc" -ne 0 ]; then
        title="[needs-fix] ${title}"; status_tag="NEEDS_FIX"; err_tail=$(tail -n 25 "$check_log")
        body="Automated post-publish sync after aprender v${version} crates.io SMOKE_RESULT PASS.
- Updated ${total_bumped} pin(s) (${strategy}/${pin_kind}).
- ${check_cmd}: FAILED (rc=${check_rc}) — needs adaptation:
\`\`\`
${err_tail}
\`\`\`"
    fi
    base_branch=$(git -C "$repo_dir" symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||' || true)
    git -C "$repo_dir" commit -m "$title" --quiet || return 1
    git -C "$repo_dir" push -u origin "$branch" --quiet || return 1
    pr_url=$("$gh_bin" pr create --repo "$repo" --head "$branch" --base "${base_branch:-main}" --title "$title" --body "$body") || return 1
    close_superseded_prs "$gh_bin" "$repo" "$version" "$pr_url" "$old_csv" || return 1
    printf 'COOKBOOK_SYNC_STATUS=%s version=%s repo=%s bumped=%s pr=%s\n' "$status_tag" "$version" "$repo" "$total_bumped" "$pr_url"
}

# Fetch a gh api endpoint; return 0 with body on stdout, 1 on 404/409, 2 on hard API error.
gh_api_checked() {
    local gh_bin="$1" endpoint="$2" template="$3" err_file out rc=0 err_msg
    err_file=$(mktemp "$(norm_tmp_base)/sync-gh-err.XXXXXX")
    out=$("$gh_bin" api "$endpoint" --template "$template" 2>"$err_file") || rc=$?
    err_msg=$(cat "$err_file")
    rm -f -- "$err_file"
    if [ "$rc" -eq 0 ]; then
        printf '%s\n' "$out"
        return 0
    fi
    if grep -Eq '404|409|Not Found|Git Repository is empty' <<< "$err_msg"; then
        return 1
    fi
    err "gh api ${endpoint} failed (rc=${rc}): ${err_msg}"
    return 2
}

# Scan non-archived paiml repos via `gh repo list` + recursive tree Cargo.toml inspection
# (NEVER `gh search code`). Exits non-zero if any unlisted repo depends on aprender*.
run_discover_drift() {
    local gh_bin="$1" manifest="$2" ignore_file="$3"
    [ -n "$gh_bin" ] || { err "gh CLI not found in PATH for --discover-drift"; return 1; }
    validate_manifest_disjoint "$manifest" "$ignore_file" || return 1

    local known_active known_ignore known_all org_repos
    known_active=$(select_manifest_rows "$manifest" "all" "" | awk -F'\t' '{print $1}') || return 1
    known_ignore=$(load_ignore_repos "$ignore_file") || return 1
    known_all=$(printf '%s\n%s\n' "$known_active" "$known_ignore" | sort -u)
    org_repos=$("$gh_bin" repo list paiml --no-archived --limit 500 \
        --json nameWithOwner --template '{{range .}}{{.nameWithOwner}}{{"\n"}}{{end}}') || return 1
    [ -n "$org_repos" ] || { err "anti-vacuity: gh repo list paiml returned 0 repositories"; return 1; }

    local drift=0 checked=0 repo tree_paths cargo_paths cpath b64 cargo_text api_rc found
    while IFS= read -r repo; do
        [ -n "$repo" ] || continue
        checked=$((checked + 1))
        if grep -Fxq "$repo" <<< "$known_all"; then continue; fi
        api_rc=0
        tree_paths=$(gh_api_checked "$gh_bin" "repos/${repo}/git/trees/HEAD?recursive=1" '{{range .tree}}{{.path}}{{"\n"}}{{end}}') || api_rc=$?
        if [ "$api_rc" -eq 1 ]; then continue; fi
        [ "$api_rc" -eq 0 ] || return 1
        cargo_paths=$(grep -E '(^|/)Cargo\.toml$' <<< "$tree_paths" || true)
        [ -n "$cargo_paths" ] || continue
        found=0
        while IFS= read -r cpath; do
            [ -n "$cpath" ] || continue
            api_rc=0
            b64=$(gh_api_checked "$gh_bin" "repos/${repo}/contents/${cpath}" '{{.content}}') || api_rc=$?
            if [ "$api_rc" -eq 1 ]; then continue; fi
            [ "$api_rc" -eq 0 ] || return 1
            cargo_text=$(tr -d '\r\n' <<< "$b64" | base64 -d 2>/dev/null | grep -v '^[[:space:]]*#' || true)
            if grep -Eq '(^|[[:space:]"])aprender(-[A-Za-z0-9_-]+)?([[:space:]]*=|")|github\.com/paiml/aprender' <<< "$cargo_text"; then
                found=1; break
            fi
        done <<< "$cargo_paths"
        if [ "$found" -eq 1 ]; then
            printf 'DRIFT_UNLISTED_REPO=%s\n' "$repo"
            drift=$((drift + 1))
        fi
    done <<< "$org_repos"

    [ "$checked" -gt 0 ] || { err "anti-vacuity: 0 repositories inspected in --discover-drift"; return 1; }
    if [ "$drift" -gt 0 ]; then
        printf 'DISCOVER_DRIFT_STATUS=FAIL checked=%s unlisted=%s\n' "$checked" "$drift" >&2
        return 1
    fi
    printf 'DISCOVER_DRIFT_STATUS=PASS checked=%s unlisted=0\n' "$checked"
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

    # 6. Companion bumpers (APR_VERSION, APRENDER_VERSION) + failure modes
    local old_sha="00bf0d95324fa5451608b5e91e9b27c5ef781235" new_sha="8d5bf9b39aa436b49569302c68a4d39d4b321d64"
    printf '0.82.0\n' > "$td/APR_VERSION"
    [ "$(bump_target_file "cargo_bump" "exact" "0.84.0" "$new_sha" "$td/APR_VERSION")" = "1" ] || die "selftest: APR_VERSION"
    [ "$(cat "$td/APR_VERSION")" = "0.84.0" ] || die "selftest: APR_VERSION content"
    printf 'not-semver\n' > "$td/APR_VERSION"
    if bump_target_file "cargo_bump" "exact" "0.84.0" "$new_sha" "$td/APR_VERSION" >/dev/null 2>&1; then die "selftest: bad APR_VERSION"; fi
    printf 'pub const APRENDER_VERSION: &str = "0.82.0";\n' > "$td/prelude.rs"
    [ "$(bump_target_file "cargo_bump" "exact" "0.84.0" "$new_sha" "$td/prelude.rs")" = "1" ] || die "selftest: prelude.rs"
    grep -Fq 'pub const APRENDER_VERSION: &str = "0.84.0";' "$td/prelude.rs" || die "selftest: prelude.rs content"
    printf 'pub const OTHER: &str = "0.82.0";\n' > "$td/empty.rs"
    if bump_target_file "cargo_bump" "exact" "0.84.0" "$new_sha" "$td/empty.rs" >/dev/null 2>&1; then die "selftest: empty.rs"; fi

    # 7. crates_migrate: order-independent, no dup version, mixed pins, patch strip, API error
    printf '#!/usr/bin/env bash\ncase "$1" in aprender-present-core|aprender-present-lib) exit 0 ;; aprender-err) exit 2 ;; *) exit 1 ;; esac\n' > "$td/mock_crates.sh"
    chmod +x "$td/mock_crates.sh"
    cat > "$td/mig.toml" <<EOF
[dependencies]
aprender-present-lib = { rev = "${old_sha}", features = ["x"], git = "https://github.com/paiml/aprender" }
presentar-core = { package = "aprender-present-core", version = "0.82.0", git = "https://github.com/paiml/aprender", rev = "${old_sha}" }
aprender-unpub = { git = "https://github.com/paiml/aprender", rev = "${old_sha}" }
aprender-core = "0.82.0"
EOF
    cnt=$(CRATES_CHECK_CMD="$td/mock_crates.sh" migrate_cargo_git_or_bump "0.84.0" "$new_sha" "$td/mig.toml")
    [ "$cnt" = "3" ] || die "selftest: expected 3 git migrate updates, got $cnt"
    grep -Fq 'aprender-present-lib = { version = "=0.84.0", features = ["x"] }' "$td/mig.toml" || die "selftest: reversed git/rev"
    grep -Fq 'presentar-core = { package = "aprender-present-core", version = "=0.84.0" }' "$td/mig.toml" || die "selftest: dup version key"
    grep -Fq "aprender-unpub = { git = \"https://github.com/paiml/aprender\", rev = \"${new_sha}\" }" "$td/mig.toml" || die "selftest: rev fallback"
    grep -Fq 'aprender-core = "=0.84.0"' "$td/mig.toml" || die "selftest: mixed regular pin not bumped"
    printf '[dependencies]\naprender-err = { git = "https://github.com/paiml/aprender", rev = "%s" }\n' "$old_sha" > "$td/mig_err.toml"
    if CRATES_CHECK_CMD="$td/mock_crates.sh" migrate_cargo_git_or_bump "0.84.0" "$new_sha" "$td/mig_err.toml" >/dev/null 2>&1; then die "selftest: transient crates.io error swallowed"; fi
    printf '[workspace]\nmembers = ["crates/a"]\n\n[patch.crates-io]\naprender-present-core = { git = "https://github.com/paiml/aprender.git", rev = "%s" }\n' "$old_sha" > "$td/patch.toml"
    [ "$(CRATES_CHECK_CMD="$td/mock_crates.sh" migrate_cargo_git_or_bump "0.84.0" "$new_sha" "$td/patch.toml")" = "1" ] || die "selftest: patch strip"
    if grep -Fq '[patch.crates-io]' "$td/patch.toml"; then die "selftest: empty patch header kept"; fi
    [ "$(CRATES_CHECK_CMD="$td/mock_crates.sh" migrate_cargo_git_or_bump "0.84.0" "$new_sha" "$td/patch.toml" 1)" = "0" ] || die "selftest: second-release workspace root"
    if CRATES_CHECK_CMD="$td/mock_crates.sh" migrate_cargo_git_or_bump "0.84.0" "$new_sha" "$td/patch.toml" 0 >/dev/null 2>&1; then die "selftest: strict anti-vacuity missed"; fi

    # 8. PR guard (exact branch match, no premature close, cap-of-3) & supersede after PR create
    cat > "$td/mock_gh_pr.sh" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then cat "${MOCK_PR_DATA}"; exit 0; fi
if [ "$1" = "pr" ] && [ "$2" = "close" ]; then printf 'closed:%s\n' "$3" >> "${MOCK_PR_LOG}"; exit 0; fi
exit 1
EOF
    chmod +x "$td/mock_gh_pr.sh"
    printf 'chore/sync-aprender-0.84.0-rc.1\t41\nfeat/other\t42\n' > "$td/prs_sup.tsv"
    : > "$td/pr_close.log"
    local pr_res
    pr_res=$(MOCK_PR_DATA="$td/prs_sup.tsv" MOCK_PR_LOG="$td/pr_close.log" check_open_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.84.0" 3)
    [ "$pr_res" = "OK:1:41" ] || die "selftest: expected OK:1:41 (no rc collision), got $pr_res"
    [ ! -s "$td/pr_close.log" ] || die "selftest: check_open_prs closed PR prematurely"
    MOCK_PR_LOG="$td/pr_close.log" close_superseded_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.84.0" "https://example/pr/9" "41"
    grep -Fxq 'closed:41' "$td/pr_close.log" || die "selftest: close_superseded_prs did not close #41"
    printf 'feat/a\t1\nfeat/b\t2\nfeat/c\t3\n' > "$td/prs_cap.tsv"
    [ "$(MOCK_PR_DATA="$td/prs_cap.tsv" check_open_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.84.0" 3)" = "CAP:3" ] || die "selftest: CAP:3"
    [ "$(MOCK_PR_DATA="$td/prs_cap.tsv" check_open_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.84.0" 0)" = "OK:3:" ] || die "selftest: max_open=0 unlimited"
    valid_nonneg_int "0" && valid_nonneg_int "12" || die "selftest: valid_nonneg_int rejected valid"
    if valid_nonneg_int "" || valid_nonneg_int "-1" || valid_nonneg_int "00" || valid_nonneg_int "08" || valid_nonneg_int $'1\nbad'; then
        die "selftest: valid_nonneg_int accepted invalid"
    fi
    printf 'chore/sync-aprender-0.84.0\t99\n' > "$td/prs_dup.tsv"
    [ "$(MOCK_PR_DATA="$td/prs_dup.tsv" check_open_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.84.0" 3)" = "EXISTING:chore/sync-aprender-0.84.0#99" ] || die "selftest: EXISTING"

    # 9. sync_one_repo fail-closed: workflow error not swallowed, cargo update failure aborts before check_cmd, targeted staging
    printf '#!/usr/bin/env bash\nexit 1\n' > "$td/fail_gh.sh"; chmod +x "$td/fail_gh.sh"
    local st_rc=0; set +e; ( set -euo pipefail; sync_one_repo "$td/fail_gh.sh" "$td" "0.84.0" "" 0 0 3 "paiml/bashrs" "workflow_dispatch" "exact" "wf.yml" "true" >/dev/null 2>&1 ); st_rc=$?; set -e
    [ "$st_rc" -ne 0 ] || die "selftest: sync_one_repo swallowed workflow_dispatch failure"
    mkdir -p "$td/gitbase/paiml" && git -c core.hooksPath=/dev/null init -q --bare "$td/gitbase/paiml/demo.git"
    git -c core.hooksPath=/dev/null clone -q "$td/gitbase/paiml/demo.git" "$td/seed" 2>/dev/null && printf '[dependencies]\naprender-core = "0.82.0"\n' > "$td/seed/Cargo.toml" && printf '# lock\n' > "$td/seed/Cargo.lock"
    git -C "$td/seed" -c core.hooksPath=/dev/null -c user.email=t@e -c user.name=t add Cargo.toml Cargo.lock && git -C "$td/seed" -c core.hooksPath=/dev/null -c user.email=t@e -c user.name=t commit -q -m init && git -C "$td/seed" -c core.hooksPath=/dev/null push -q origin HEAD
    printf '#!/usr/bin/env bash\nexit 42\n' > "$td/fail_cargo.sh"; chmod +x "$td/fail_cargo.sh"
    printf '#!/usr/bin/env bash\ntouch "%s/check_ran"\nexit 0\n' "$td" > "$td/mark_check.sh"; chmod +x "$td/mark_check.sh"
    st_rc=0; set +e; ( set -euo pipefail; GIT_CLONE_BASE="file://${td}/gitbase" CARGO="$td/fail_cargo.sh" sync_one_repo "" "$td/w1" "0.84.0" "" 1 0 3 "paiml/demo" "cargo_bump" "semver" "Cargo.toml" "$td/mark_check.sh" >/dev/null 2>&1 ); st_rc=$?; set -e
    [ "$st_rc" -ne 0 ] && [ ! -f "$td/check_ran" ] || die "selftest: cargo update failure masked or check_cmd ran"
    touch "$td/seed/untracked.tmp" && printf '\n' >> "$td/seed/Cargo.toml" && stage_synced_files "$td/seed" "Cargo.toml"
    local staged_names
    staged_names="$(git -C "$td/seed" diff --cached --name-only)"
    if grep -Fxq 'untracked.tmp' <<< "$staged_names"; then die "selftest: stage_synced_files staged untracked file"; fi

    # 10. --discover-drift: nested Cargo.toml caught, comments ignored, 403 API error fails loudly, clean org passes
    printf 'repo\tstrategy\tpin_kind\tfiles\tcheck_cmd\tscope\npaiml/apr-cookbook\tcargo_bump\tsemver\tCargo.toml\ttrue\tlockstep\n' > "$td/m_drift.tsv"
    printf 'repo\treason\npaiml/legacy-one\tlegacy\n' > "$td/i_drift.tsv"
    cat > "$td/mock_gh_drift.sh" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "repo" ] && [ "$2" = "list" ]; then cat "${MOCK_REPOS_FILE}"; exit 0; fi
if [ "$1" = "api" ]; then
    case "$2" in
        repos/paiml/nested-apr/git/trees/HEAD?recursive=1) printf 'crates/sub/Cargo.toml\n'; exit 0 ;;
        repos/paiml/nested-apr/contents/crates/sub/Cargo.toml) printf '[dependencies]\naprender-core = "0.82.0"\n' | base64 -w 0; printf '\n'; exit 0 ;;
        repos/paiml/comment-only/git/trees/HEAD?recursive=1) printf 'Cargo.toml\n'; exit 0 ;;
        repos/paiml/comment-only/contents/Cargo.toml) printf '[dependencies]\n# aprender-core = "0.82.0"\nserde = "1.0"\n' | base64 -w 0; printf '\n'; exit 0 ;;
        repos/paiml/empty-repo/git/trees/HEAD?recursive=1) printf 'gh: Git Repository is empty. (HTTP 409)\n' >&2; exit 1 ;;
        repos/paiml/rate-limited/git/trees/HEAD?recursive=1) printf 'gh: API rate limit exceeded (HTTP 403)\n' >&2; exit 1 ;;
        *) printf 'gh: Not Found (HTTP 404)\n' >&2; exit 1 ;;
    esac
fi
exit 1
EOF
    chmod +x "$td/mock_gh_drift.sh"
    printf 'paiml/apr-cookbook\npaiml/legacy-one\npaiml/nested-apr\n' > "$td/r_nested.txt"
    if MOCK_REPOS_FILE="$td/r_nested.txt" run_discover_drift "$td/mock_gh_drift.sh" "$td/m_drift.tsv" "$td/i_drift.tsv" >/dev/null 2>&1; then die "selftest: missed nested Cargo.toml drift"; fi
    printf 'paiml/apr-cookbook\npaiml/rate-limited\n' > "$td/r_403.txt"
    if MOCK_REPOS_FILE="$td/r_403.txt" run_discover_drift "$td/mock_gh_drift.sh" "$td/m_drift.tsv" "$td/i_drift.tsv" >/dev/null 2>&1; then die "selftest: swallowed 403 API error"; fi
    printf 'paiml/apr-cookbook\npaiml/legacy-one\npaiml/comment-only\npaiml/empty-repo\n' > "$td/r_clean.txt"
    MOCK_REPOS_FILE="$td/r_clean.txt" run_discover_drift "$td/mock_gh_drift.sh" "$td/m_drift.tsv" "$td/i_drift.tsv" >/dev/null || die "selftest: clean org drift failed"

    printf 'sync_apr_cookbook self-test: PASS (10/10)\n'
    exit 0
}

VERSION=""; SHA=""; DRY_RUN=0; NON_BLOCKING=0; DISCOVER_DRIFT=0; MULTI_MODE=0; SCOPE=""
REPO="paiml/apr-cookbook"; REPO_EXPLICIT=0; MANIFEST="$DEFAULT_MANIFEST"; IGNORE_FILE="$DEFAULT_IGNORE"; MAX_OPEN_PRS=0
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync|--self-test) run_self_test ;;
        --discover-drift) DISCOVER_DRIFT=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --all) MULTI_MODE=1; SCOPE="all"; shift ;;
        --scope) require_arg "$1" "$#"; MULTI_MODE=1; SCOPE="$2"; shift 2 ;;
        --version) require_arg "$1" "$#"; VERSION="$2"; shift 2 ;;
        --sha) require_arg "$1" "$#"; SHA="$2"; shift 2 ;;
        --repo) require_arg "$1" "$#"; REPO="$2"; REPO_EXPLICIT=1; shift 2 ;;
        --manifest) require_arg "$1" "$#"; MANIFEST="$2"; shift 2 ;;
        --ignore) require_arg "$1" "$#"; IGNORE_FILE="$2"; shift 2 ;;
        --max-open-prs) require_arg "$1" "$#"; MAX_OPEN_PRS="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s [--version] <X.Y.Z> [--all|--scope lockstep|sibling|all] [--repo owner/name] [--sha <40-hex>] [--manifest <path>] [--ignore <path>] [--max-open-prs <N>] [--dry-run] [--non-blocking] | --self-test | --verify-sync\n' "$0"
            exit 0
            ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$VERSION" ] || die "unexpected arg: $1"; VERSION="$1"; shift ;;
    esac
done

GH_BIN="${GH:-$(command -v gh || true)}"
if [ "$DISCOVER_DRIFT" -eq 1 ]; then
    run_discover_drift "$GH_BIN" "$MANIFEST" "$IGNORE_FILE"
    exit $?
fi

[ -n "$VERSION" ] || die "missing target version (e.g. 0.84.0)"
valid_semver "$VERSION" || die "invalid semver: '$VERSION'"
valid_repo "$REPO" || die "invalid --repo: '$REPO'"
[ -z "$SHA" ] || valid_sha "$SHA" || die "invalid --sha (expected 40 lowercase hex chars): '$SHA'"
valid_nonneg_int "$MAX_OPEN_PRS" || die "invalid --max-open-prs: '$MAX_OPEN_PRS'"

[ "$DRY_RUN" -eq 1 ] || [ -n "$GH_BIN" ] || die "gh CLI not found in PATH"

WORK_BASE=$(norm_tmp_base)
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-cookbook-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")

if [ "$MULTI_MODE" -eq 0 ]; then
    if [ -f "$MANIFEST" ] && ROWS=$(select_manifest_rows "$MANIFEST" "all" "$REPO" 2>/dev/null); then
        IFS=$'\t' read -r r_repo r_strategy r_pin r_files r_check _ <<< "$ROWS"
        sync_one_repo "$GH_BIN" "$WORK" "$VERSION" "$SHA" "$DRY_RUN" "$NON_BLOCKING" "$MAX_OPEN_PRS" \
            "$r_repo" "$r_strategy" "$r_pin" "$r_files" "$r_check"
    else
        sync_one_repo "$GH_BIN" "$WORK" "$VERSION" "$SHA" "$DRY_RUN" "$NON_BLOCKING" "$MAX_OPEN_PRS" \
            "$REPO" "cargo_bump" "semver" "Cargo.toml" "cargo check --examples --tests"
    fi
    exit $?
fi

REPO_FILTER=""; [ "$REPO_EXPLICIT" -eq 1 ] && REPO_FILTER="$REPO"
ROWS=$(select_manifest_rows "$MANIFEST" "$SCOPE" "$REPO_FILTER")
FAILURES=0; SYNCED=0
while IFS=$'\t' read -r r_repo r_strategy r_pin r_files r_check _; do
    [ -n "$r_repo" ] || continue
    repo_rc=0; set +e
    ( set -euo pipefail; sync_one_repo "$GH_BIN" "$WORK" "$VERSION" "$SHA" "$DRY_RUN" "$NON_BLOCKING" "$MAX_OPEN_PRS" "$r_repo" "$r_strategy" "$r_pin" "$r_files" "$r_check" )
    repo_rc=$?; set -e
    if [ "$repo_rc" -eq 0 ]; then SYNCED=$((SYNCED + 1)); else FAILURES=$((FAILURES + 1)); fi
done <<< "$ROWS"
[ "$FAILURES" -eq 0 ] || [ "$NON_BLOCKING" -eq 1 ] || die "${FAILURES} sibling repo(s) failed sync"
printf 'SIBLING_SYNC_SUMMARY synced=%s failures=%s version=%s scope=%s\n' "$SYNCED" "$FAILURES" "$VERSION" "$SCOPE"
