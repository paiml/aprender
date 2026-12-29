#!/usr/bin/env bash
# sync_apr_cookbook.sh — Sync paiml/apr-cookbook and active sibling repos to a
# published aprender crates.io version after SMOKE_RESULT PASS.
# Pure bash/awk (zero Python). Backward-compatible single-repo mode plus
# manifest-driven multi-repo sync, crates.io migration, workflow_dispatch,
# PR supersede/cap guard, and --discover-drift.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DEFAULT_MANIFEST="${SCRIPT_DIR}/sibling-repos.tsv"
DEFAULT_IGNORE="${SCRIPT_DIR}/sibling-repos-ignore.tsv"

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        if [ -n "$d" ] && [ -d "$d" ]; then
            case "$d" in
                /tmp/?*|"${TMPDIR:-/tmp}"/?*)
                    rm -rf -- "${d:?}"
                    ;;
            esac
        fi
    done
}
trap cleanup EXIT

die() {
    printf 'sync_apr_cookbook: error: %s\n' "$*" >&2
    exit 1
}

valid_semver() {
    grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?$' <<< "$1"
}

valid_sha() {
    grep -Eq '^[0-9a-f]{40}$' <<< "$1"
}

valid_repo() {
    grep -Eq '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$' <<< "$1"
}

valid_pos_int() {
    grep -Eq '^[1-9][0-9]*$' <<< "$1"
}

# Validate and emit matching rows from sibling-repos.tsv (6 tab-separated columns).
select_manifest_rows() {
    local manifest="$1" scope_filter="$2" repo_filter="$3"
    [ -f "$manifest" ] || die "missing manifest: $manifest"
    [ -r "$manifest" ] || die "unreadable manifest: $manifest"

    local line_no=0 matched=0 tab_count line repo strategy pin_kind files check_cmd scope extra
    while IFS= read -r line || [ -n "$line" ]; do
        line_no=$((line_no + 1))
        case "$line" in
            ""|\#*) continue ;;
        esac
        if [ "$line" = $'repo\tstrategy\tpin_kind\tfiles\tcheck_cmd\tscope' ]; then
            continue
        fi

        tab_count=$(awk -F'\t' '{print NF}' <<< "$line")
        if [ "$tab_count" -ne 6 ]; then
            die "malformed TSV at ${manifest}:${line_no}: expected 6 tab-separated columns, got ${tab_count}"
        fi

        IFS=$'\t' read -r repo strategy pin_kind files check_cmd scope extra <<< "$line"
        [ -z "${extra:-}" ] || die "malformed TSV at ${manifest}:${line_no}: unexpected trailing data"
        valid_repo "$repo" || die "malformed TSV at ${manifest}:${line_no}: invalid repo '${repo}'"
        case "$strategy" in
            cargo_bump|crates_migrate|workflow_dispatch) ;;
            *) die "malformed TSV at ${manifest}:${line_no}: invalid strategy '${strategy}'" ;;
        esac
        case "$pin_kind" in
            semver|exact|crates_exact) ;;
            *) die "malformed TSV at ${manifest}:${line_no}: invalid pin_kind '${pin_kind}'" ;;
        esac
        [ -n "$files" ] || die "malformed TSV at ${manifest}:${line_no}: empty files column"
        [ -n "$check_cmd" ] || die "malformed TSV at ${manifest}:${line_no}: empty check_cmd column"
        case "$scope" in
            lockstep|sibling|opt-in) ;;
            *) die "malformed TSV at ${manifest}:${line_no}: invalid scope '${scope}'" ;;
        esac

        if [ -n "$repo_filter" ]; then
            if [ "$repo" != "$repo_filter" ]; then
                continue
            fi
        else
            case "$scope_filter" in
                lockstep)
                    [ "$scope" = "lockstep" ] || continue
                    ;;
                sibling)
                    [ "$scope" = "lockstep" ] || [ "$scope" = "sibling" ] || continue
                    ;;
                all)
                    ;;
                *)
                    die "invalid --scope '${scope_filter}' (expected lockstep|sibling|all)"
                    ;;
            esac
        fi

        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$repo" "$strategy" "$pin_kind" "$files" "$check_cmd" "$scope"
        matched=$((matched + 1))
    done < "$manifest"

    if [ "$matched" -eq 0 ]; then
        die "anti-vacuity: 0 manifest rows matched (scope=${scope_filter}, repo=${repo_filter:-*})"
    fi
}

# Validate and emit ignored repo names from sibling-repos-ignore.tsv (2 tab-separated columns).
load_ignore_repos() {
    local ignore_file="$1"
    [ -f "$ignore_file" ] || die "missing ignore manifest: $ignore_file"
    [ -r "$ignore_file" ] || die "unreadable ignore manifest: $ignore_file"

    local line_no=0 count=0 tab_count line repo reason extra
    while IFS= read -r line || [ -n "$line" ]; do
        line_no=$((line_no + 1))
        case "$line" in
            ""|\#*) continue ;;
        esac
        if [ "$line" = $'repo\treason' ]; then
            continue
        fi
        tab_count=$(awk -F'\t' '{print NF}' <<< "$line")
        if [ "$tab_count" -ne 2 ]; then
            die "malformed ignore TSV at ${ignore_file}:${line_no}: expected 2 columns, got ${tab_count}"
        fi
        IFS=$'\t' read -r repo reason extra <<< "$line"
        [ -z "${extra:-}" ] || die "malformed ignore TSV at ${ignore_file}:${line_no}: trailing data"
        valid_repo "$repo" || die "malformed ignore TSV at ${ignore_file}:${line_no}: invalid repo '${repo}'"
        [ -n "$reason" ] || die "malformed ignore TSV at ${ignore_file}:${line_no}: empty reason"
        printf '%s\n' "$repo"
        count=$((count + 1))
    done < "$ignore_file"

    if [ "$count" -eq 0 ]; then
        die "anti-vacuity: 0 repos found in ignore manifest $ignore_file"
    fi
}

# Bumps all active aprender-* dependency pins in Cargo.toml to $1.
# Optional $3 pin_kind: semver (default, preserves "=" if already present) | exact | crates_exact.
# Prints bumped count; refuses if 0 lines bumped (anti-vacuity).
bump_cargo_toml() {
    local target_ver="$1" cargo_toml="$2" pin_kind="${3:-semver}"
    [ -f "$cargo_toml" ] || die "missing Cargo.toml: $cargo_toml"

    local force_exact=0
    case "$pin_kind" in
        exact|crates_exact) force_exact=1 ;;
        semver) force_exact=0 ;;
        *) die "invalid pin_kind: $pin_kind" ;;
    esac

    local tmp_out="${cargo_toml}.sync.tmp"
    local count_file="${cargo_toml}.sync.cnt"
    local bumped
    awk -v ver="$target_ver" -v exact="$force_exact" -v cf="$count_file" '
        function fmt_ver(existing) {
            if (exact == 1 || substr(existing, 1, 1) == "=") {
                return "=" ver
            }
            return ver
        }
        function replace_quoted_val(s,   before, rest, oldv, after) {
            if (match(s, /"[^"]+"/)) {
                before = substr(s, 1, RSTART - 1)
                oldv = substr(s, RSTART + 1, RLENGTH - 2)
                after = substr(s, RSTART + RLENGTH)
                return before "\"" fmt_ver(oldv) "\"" after
            }
            return s
        }
        function replace_version_kv(s,   before, seg, after, oldv) {
            if (match(s, /version[[:space:]]*=[[:space:]]*"[^"]+"/)) {
                before = substr(s, 1, RSTART - 1)
                seg = substr(s, RSTART, RLENGTH)
                after = substr(s, RSTART + RLENGTH)
                if (match(seg, /"[^"]+"/)) {
                    oldv = substr(seg, RSTART + 1, RLENGTH - 2)
                    return before "version = \"" fmt_ver(oldv) "\"" after
                }
            }
            return s
        }
        BEGIN { n = 0; in_apr_tbl = 0 }
        /^[[:space:]]*#/ { print; next }
        /^[[:space:]]*\[/ {
            in_apr_tbl = ($0 ~ /^[[:space:]]*\[[^]]*dependencies\.aprender-[A-Za-z0-9_-]+[[:space:]]*\]/) ? 1 : 0
            print
            next
        }
        in_apr_tbl && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]+"/ {
            $0 = replace_quoted_val($0)
            n++
            print
            next
        }
        /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*"[^"]+"/ {
            $0 = replace_quoted_val($0)
            n++
            print
            next
        }
        /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]+"/) {
                $0 = replace_version_kv($0)
                n++
            }
            print
            next
        }
        /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{.*package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]+"/) {
                $0 = replace_version_kv($0)
                n++
            }
            print
            next
        }
        { print }
        END { printf "%d\n", n > cf }
    ' "$cargo_toml" > "$tmp_out"

    bumped=$(cat "$count_file")
    rm -f -- "$count_file"
    if [ "${bumped:-0}" -eq 0 ]; then
        rm -f -- "$tmp_out"
        die "anti-vacuity: 0 aprender-* pins found in $cargo_toml"
    fi
    mv -- "$tmp_out" "$cargo_toml"
    printf '%s\n' "$bumped"
}

# Check whether crate@version is live on crates.io (HTTP 200).
# Supports CRATES_CHECK_CMD override for offline testing.
crate_live_on_crates_io() {
    local crate="$1" ver="$2"
    if [ -n "${CRATES_CHECK_CMD:-}" ]; then
        "$CRATES_CHECK_CMD" "$crate" "$ver"
        return $?
    fi
    local code
    code=$(curl -sS -o /dev/null -w '%{http_code}' -A 'aprender-sibling-sync/1.0' \
        "https://crates.io/api/v1/crates/${crate}/${ver}" || printf '000')
    [ "$code" = "200" ]
}

# Extract unique sorted aprender-* crate names from one or more Cargo.toml files.
# Fails loudly if 0 aprender-* crates are found (anti-vacuity).
extract_aprender_crates() {
    local crates
    crates=$(awk '
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*\[[^]]*dependencies\.aprender-[A-Za-z0-9_-]+[[:space:]]*\]/ {
            s = $0
            sub(/.*dependencies\./, "", s)
            sub(/[[:space:]]*\].*$/, "", s)
            print s
            next
        }
        /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{.*package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/ {
            if (match($0, /package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/)) {
                s = substr($0, RSTART, RLENGTH)
                gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s)
                print s
            }
            next
        }
        /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=/ {
            if (match($0, /^[[:space:]]*aprender-[A-Za-z0-9_-]+/)) {
                s = substr($0, RSTART, RLENGTH)
                gsub(/^[[:space:]]*/, "", s)
                print s
            }
            next
        }
    ' "$@" | sort -u)
    if [ -z "$crates" ]; then
        die "anti-vacuity: 0 aprender-* crates found for scoped cargo update"
    fi
    printf '%s\n' "$crates"
}

# Run `cargo update` ALWAYS scoped with `-p <crate>` for the bumped aprender-* crates.
# Never runs unscoped `cargo update`.
run_scoped_cargo_update() {
    local cargo_bin="$1" target_dir="$2"
    shift 2
    [ "$#" -gt 0 ] || die "anti-vacuity: no Cargo.toml files provided for scoped cargo update"

    local crates crate
    crates=$(extract_aprender_crates "$@")
    local p_flags=()
    while IFS= read -r crate; do
        [ -n "$crate" ] || continue
        p_flags+=("-p" "$crate")
    done <<< "$crates"
    [ "${#p_flags[@]}" -gt 0 ] || die "anti-vacuity: 0 -p flags built for scoped cargo update"

    CARGO_TARGET_DIR="$target_dir" "$cargo_bin" update --quiet "${p_flags[@]}"
}

# Extract aprender-* crate names referenced via git = "...paiml/aprender..." in a Cargo.toml.
extract_aprender_git_crates() {
    local cargo_toml="$1"
    awk '
        /^[[:space:]]*#/ { next }
        /github\.com\/paiml\/aprender(\.git)?"/ {
            if (match($0, /package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/)) {
                s = substr($0, RSTART, RLENGTH)
                gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s)
                print s
            } else if (match($0, /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=/)) {
                s = substr($0, RSTART, RLENGTH)
                gsub(/^[[:space:]]*|[[:space:]]*=$/, "", s)
                print s
            }
        }
    ' "$cargo_toml" | sort -u
}

# Migrate git rev pins for paiml/aprender in Cargo.toml:
# - If crate is live on crates.io at target_ver:
#   * In [patch.crates-io]: removes the git override entry (and empty [patch.crates-io] header).
#   * In dependency tables: replaces git="..." + rev="..." with version="=<ver>".
# - If crate is absent on crates.io: falls back to updating rev to target_sha (refusing if missing).
# - If file has no git pins (e.g. workspace member Cargo.toml): falls back to bump_cargo_toml exact.
migrate_cargo_git_or_bump() {
    local target_ver="$1" target_sha="$2" cargo_toml="$3"
    [ -f "$cargo_toml" ] || die "missing Cargo.toml: $cargo_toml"

    local git_crates
    git_crates=$(extract_aprender_git_crates "$cargo_toml")
    if [ -z "$git_crates" ]; then
        bump_cargo_toml "$target_ver" "$cargo_toml" "crates_exact"
        return 0
    fi

    local live_list=" " crate
    while IFS= read -r crate; do
        [ -n "$crate" ] || continue
        if crate_live_on_crates_io "$crate" "$target_ver"; then
            live_list="${live_list}${crate} "
        else
            valid_sha "$target_sha" || die "crate ${crate}@${target_ver} absent on crates.io and --sha <40-hex> not provided for fallback"
        fi
    done <<< "$git_crates"

    local tmp_out="${cargo_toml}.sync.tmp"
    local count_file="${cargo_toml}.sync.cnt"
    local bumped
    awk -v ver="$target_ver" -v sha="$target_sha" -v live="$live_list" -v cf="$count_file" '
        function is_live(name) {
            return index(live, " " name " ") > 0
        }
        function crate_name_of(line,   s) {
            if (match(line, /package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/)) {
                s = substr(line, RSTART, RLENGTH)
                gsub(/^package[[:space:]]*=[[:space:]]*"|"[[:space:]]*$/, "", s)
                return s
            }
            if (match(line, /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=/)) {
                s = substr(line, RSTART, RLENGTH)
                gsub(/^[[:space:]]*|[[:space:]]*=$/, "", s)
                return s
            }
            return ""
        }
        function flush_patch_buf(   i) {
            if (patch_has_non_removed || !patch_removed_any) {
                for (i = 1; i <= patch_len; i++) {
                    print patch_buf[i]
                }
            }
            patch_len = 0
            patch_has_non_removed = 0
            patch_removed_any = 0
        }
        BEGIN {
            n = 0
            in_patch = 0
            patch_len = 0
            patch_has_non_removed = 0
            patch_removed_any = 0
        }
        /^[[:space:]]*\[/ {
            if (in_patch) {
                flush_patch_buf()
                in_patch = 0
            }
            if ($0 ~ /^[[:space:]]*\[patch\.crates-io\][[:space:]]*$/) {
                in_patch = 1
                patch_buf[++patch_len] = $0
                next
            }
            print
            next
        }
        in_patch {
            if ($0 !~ /^[[:space:]]*#/ && $0 ~ /github\.com\/paiml\/aprender(\.git)?"/) {
                cname = crate_name_of($0)
                if (cname != "" && is_live(cname)) {
                    n++
                    patch_removed_any = 1
                    next
                }
                if (sub(/rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/, "rev = \"" sha "\"")) {
                    n++
                }
                patch_has_non_removed = 1
                patch_buf[++patch_len] = $0
                next
            }
            if ($0 !~ /^[[:space:]]*$/ && $0 !~ /^[[:space:]]*#/) {
                patch_has_non_removed = 1
            }
            patch_buf[++patch_len] = $0
            next
        }
        /^[[:space:]]*#/ { print; next }
        /github\.com\/paiml\/aprender(\.git)?"/ && /rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/ {
            cname = crate_name_of($0)
            if (cname != "" && is_live(cname)) {
                sub(/git[[:space:]]*=[[:space:]]*"https:\/\/github\.com\/paiml\/aprender(\.git)?"[[:space:]]*,[[:space:]]*rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/, "version = \"=" ver "\"")
                n++
                print
                next
            }
            if (sub(/rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/, "rev = \"" sha "\"")) {
                n++
            }
            print
            next
        }
        { print }
        END {
            if (in_patch) {
                flush_patch_buf()
            }
            printf "%d\n", n > cf
        }
    ' "$cargo_toml" > "$tmp_out"

    bumped=$(cat "$count_file")
    rm -f -- "$count_file"
    if [ "${bumped:-0}" -eq 0 ]; then
        rm -f -- "$tmp_out"
        die "anti-vacuity: 0 aprender git pins migrated/updated in $cargo_toml"
    fi
    mv -- "$tmp_out" "$cargo_toml"
    printf '%s\n' "$bumped"
}

# Bump single-line semver file (e.g. APR_VERSION).
bump_plain_version_file() {
    local target_ver="$1" ver_file="$2"
    [ -f "$ver_file" ] || die "missing version file: $ver_file"

    local cur
    cur=$(tr -d '[:space:]' < "$ver_file")
    valid_semver "$cur" || die "anti-vacuity: invalid semver '${cur}' in $ver_file"
    printf '%s\n' "$target_ver" > "${ver_file}.sync.tmp"
    mv -- "${ver_file}.sync.tmp" "$ver_file"
    printf '1\n'
}

# Bump Rust `APRENDER_VERSION: &str = "X.Y.Z";` constant.
bump_rust_version_const() {
    local target_ver="$1" rs_file="$2"
    [ -f "$rs_file" ] || die "missing Rust file: $rs_file"

    local tmp_out="${rs_file}.sync.tmp"
    local count_file="${rs_file}.sync.cnt"
    local bumped
    awk -v ver="$target_ver" -v cf="$count_file" '
        BEGIN { n = 0 }
        /^[[:space:]]*\/\// { print; next }
        /const[[:space:]]+APRENDER_VERSION[[:space:]]*:[[:space:]]*&str[[:space:]]*=[[:space:]]*"[^"]+"/ {
            sub(/"[^"]+"/, "\"" ver "\"")
            n++
            print
            next
        }
        { print }
        END { printf "%d\n", n > cf }
    ' "$rs_file" > "$tmp_out"

    bumped=$(cat "$count_file")
    rm -f -- "$count_file"
    if [ "${bumped:-0}" -eq 0 ]; then
        rm -f -- "$tmp_out"
        die "anti-vacuity: 0 APRENDER_VERSION constants found in $rs_file"
    fi
    mv -- "$tmp_out" "$rs_file"
    printf '%s\n' "$bumped"
}

# Bump `version = X.Y.Z` (or `version = "X.Y.Z"`) in contracts/TOOLCHAIN.
bump_toolchain_file() {
    local target_ver="$1" tc_file="$2"
    [ -f "$tc_file" ] || die "missing TOOLCHAIN file: $tc_file"

    local tmp_out="${tc_file}.sync.tmp"
    local count_file="${tc_file}.sync.cnt"
    local bumped
    awk -v ver="$target_ver" -v cf="$count_file" '
        BEGIN { n = 0 }
        /^[[:space:]]*#/ { print; next }
        /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?"/ {
            sub(/"[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?"/, "\"" ver "\"")
            n++
            print
            next
        }
        /^[[:space:]]*version[[:space:]]*=[[:space:]]*[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?([[:space:]]|$)/ {
            sub(/[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?/, ver)
            n++
            print
            next
        }
        { print }
        END { printf "%d\n", n > cf }
    ' "$tc_file" > "$tmp_out"

    bumped=$(cat "$count_file")
    rm -f -- "$count_file"
    if [ "${bumped:-0}" -eq 0 ]; then
        rm -f -- "$tmp_out"
        die "anti-vacuity: 0 version pins found in $tc_file"
    fi
    mv -- "$tmp_out" "$tc_file"
    printf '%s\n' "$bumped"
}

bump_target_file() {
    local strategy="$1" pin_kind="$2" target_ver="$3" target_sha="$4" filepath="$5"
    local base
    base=$(basename "$filepath")
    case "$base" in
        Cargo.toml)
            if [ "$strategy" = "crates_migrate" ]; then
                migrate_cargo_git_or_bump "$target_ver" "$target_sha" "$filepath"
            else
                bump_cargo_toml "$target_ver" "$filepath" "$pin_kind"
            fi
            ;;
        APR_VERSION)
            bump_plain_version_file "$target_ver" "$filepath"
            ;;
        TOOLCHAIN)
            bump_toolchain_file "$target_ver" "$filepath"
            ;;
        *.rs)
            bump_rust_version_const "$target_ver" "$filepath"
            ;;
        *)
            die "unsupported sync target file: $filepath"
            ;;
    esac
}

# Guard open PRs before creating a new sync PR:
# - Prints "EXISTING:<branch>#<num>" if a PR for target_ver is already open.
# - Closes older unmerged chore/sync-aprender-* PRs (unless dry_run=1) to supersede them.
# - Prints "CAP:<remaining_count>" if remaining open PRs >= max_open from unrelated PRs.
# - Otherwise prints "OK:<remaining_count>".
guard_and_supersede_prs() {
    local gh_bin="$1" repo="$2" target_ver="$3" max_open="$4" dry_run="$5"
    local pr_list branch num existing="" unrelated=0
    local old_nums=()
    pr_list=$("$gh_bin" pr list --repo "$repo" --state open --limit 50 \
        --json headRefName,number \
        --template '{{range .}}{{.headRefName}}{{"\t"}}{{.number}}{{"\n"}}{{end}}')

    while IFS=$'\t' read -r branch num; do
        [ -n "${branch:-}" ] || continue
        case "$branch" in
            "chore/sync-aprender-${target_ver}"|*"sync-aprender-${target_ver}"*)
                existing="${branch}#${num}"
                ;;
            chore/sync-aprender-*)
                old_nums+=("$num")
                ;;
            *)
                unrelated=$((unrelated + 1))
                ;;
        esac
    done <<< "$pr_list"

    if [ -n "$existing" ]; then
        printf 'EXISTING:%s\n' "$existing"
        return 0
    fi

    if [ "$unrelated" -ge "$max_open" ]; then
        printf 'CAP:%s\n' "$unrelated"
        return 0
    fi

    local old_num
    for old_num in "${old_nums[@]}"; do
        if [ "$dry_run" -eq 0 ]; then
            "$gh_bin" pr close "$old_num" --repo "$repo" \
                --comment "Superseded by aprender v${target_ver} sync." >/dev/null
        fi
    done

    printf 'OK:%s\n' "$unrelated"
}

# Scan non-archived paiml repos via `gh repo list` + `gh api repos/<repo>/contents/Cargo.toml`
# (NEVER `gh search code`). Exits non-zero if any unlisted repo depends on aprender*.
run_discover_drift() {
    local gh_bin="$1" manifest="$2" ignore_file="$3"
    [ -n "$gh_bin" ] || die "gh CLI not found in PATH for --discover-drift"

    local known_active known_ignore known_all
    known_active=$(select_manifest_rows "$manifest" "all" "" | awk -F'\t' '{print $1}')
    known_ignore=$(load_ignore_repos "$ignore_file")
    known_all=$(printf '%s\n%s\n' "$known_active" "$known_ignore" | sort -u)

    local org_repos
    org_repos=$("$gh_bin" repo list paiml --no-archived --limit 500 \
        --json nameWithOwner --template '{{range .}}{{.nameWithOwner}}{{"\n"}}{{end}}')
    [ -n "$org_repos" ] || die "anti-vacuity: gh repo list paiml returned 0 repositories"

    local drift=0 checked=0 repo b64 cargo_text
    while IFS= read -r repo; do
        [ -n "$repo" ] || continue
        checked=$((checked + 1))
        if grep -Fxq "$repo" <<< "$known_all"; then
            continue
        fi
        b64=$("$gh_bin" api "repos/${repo}/contents/Cargo.toml" --template '{{.content}}' 2>/dev/null || true)
        [ -n "$b64" ] || continue
        cargo_text=$(tr -d '\r\n' <<< "$b64" | base64 -d 2>/dev/null || true)
        if grep -Eq '(^|[[:space:]"])aprender(-[A-Za-z0-9_-]+)?([[:space:]]*=|")|github\.com/paiml/aprender' <<< "$cargo_text"; then
            printf 'DRIFT_UNLISTED_REPO=%s\n' "$repo"
            drift=$((drift + 1))
        fi
    done <<< "$org_repos"

    if [ "$checked" -eq 0 ]; then
        die "anti-vacuity: 0 repositories inspected in --discover-drift"
    fi
    if [ "$drift" -gt 0 ]; then
        printf 'DISCOVER_DRIFT_STATUS=FAIL checked=%s unlisted=%s\n' "$checked" "$drift" >&2
        return 1
    fi
    printf 'DISCOVER_DRIFT_STATUS=PASS checked=%s unlisted=0\n' "$checked"
    return 0
}

run_self_test() {
    local work_base="${TMPDIR:-/tmp}"
    mkdir -p "$work_base"
    local td
    td=$(mktemp -d "${work_base}/sync-cookbook-st.XXXXXX")
    SCRATCH+=("$td")

    local old_sha="00bf0d95324fa5451608b5e91e9b27c5ef781235"
    local new_sha="8d5bf9b39aa436b49569302c68a4d39d4b321d64"

    # 1. Valid mixed-form Cargo.toml (direct, inline, exact, package="aprender-*", table)
    cat > "$td/Cargo.toml" <<'EOF'
[package]
name = "apr-cookbook"
version = "0.1.0"

[dependencies]
# aprender-core = "0.76.1"
aprender = { version = "0.76.1", package = "aprender-core", features = ["format-compression"] }
aprender-compute = "0.76.1"
aprender-train = { version = "=0.76.1", features = ["cuda"] }
alimentar = { version = "0.76.1", package = "aprender-data", features = ["doctest"] }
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
    grep -Fq 'aprender-compute = "0.77.0"' "$td/Cargo.toml" || die "selftest: direct pin not bumped"
    grep -Fq 'aprender-train = { version = "=0.77.0", features = ["cuda"] }' "$td/Cargo.toml" || die "selftest: exact pin prefix not preserved"
    grep -Fq 'version = "0.77.0", package = "aprender-core"' "$td/Cargo.toml" || die "selftest: package pin not bumped"
    awk '/^\[dependencies\.aprender-shell\]/{f=1;next} f && /version = "0\.77\.0"/{ok=1} END{exit !ok}' "$td/Cargo.toml" || die "selftest: table aprender-* pin not bumped"

    # 2. Anti-vacuity: 0 aprender-* pins must fail loudly
    printf '[package]\nname = "empty"\nversion = "0.1.0"\n[dependencies]\nserde = "1"\n' > "$td/empty.toml"
    if ( bump_cargo_toml "0.77.0" "$td/empty.toml" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on 0-pin Cargo.toml"
    fi

    # 3. Invalid semver & SHA must fail loudly
    if valid_semver "not-a-semver" || valid_semver ""; then
        die "selftest: accepted invalid semver"
    fi
    valid_semver "0.83.0" || die "selftest: rejected valid semver 0.83.0"
    if valid_sha "deadbeef" || valid_sha ""; then
        die "selftest: accepted invalid sha"
    fi
    valid_sha "$new_sha" || die "selftest: rejected valid sha"

    # 4. APR_VERSION, APRENDER_VERSION, TOOLCHAIN bumps
    printf '0.82.0\n' > "$td/APR_VERSION"
    cnt=$(bump_target_file "cargo_bump" "exact" "0.83.0" "$new_sha" "$td/APR_VERSION")
    [ "$cnt" = "1" ] || die "selftest: expected 1 APR_VERSION bump"
    [ "$(cat "$td/APR_VERSION")" = "0.83.0" ] || die "selftest: APR_VERSION not bumped"

    printf 'pub const APRENDER_VERSION: &str = "0.82.0";\n' > "$td/prelude.rs"
    cnt=$(bump_target_file "cargo_bump" "exact" "0.83.0" "$new_sha" "$td/prelude.rs")
    [ "$cnt" = "1" ] || die "selftest: expected 1 APRENDER_VERSION bump"
    grep -Fq 'pub const APRENDER_VERSION: &str = "0.83.0";' "$td/prelude.rs" || die "selftest: APRENDER_VERSION not bumped"

    printf 'version = 0.82.0\n' > "$td/TOOLCHAIN"
    cnt=$(bump_target_file "cargo_bump" "exact" "0.83.0" "$new_sha" "$td/TOOLCHAIN")
    [ "$cnt" = "1" ] || die "selftest: expected 1 TOOLCHAIN bump"
    grep -Fq 'version = 0.83.0' "$td/TOOLCHAIN" || die "selftest: TOOLCHAIN not bumped"

    # 5. crates_migrate: live on crates.io migrates to =0.83.0 & strips empty [patch.crates-io];
    #    absent crate falls back to tag rev SHA.
    cat > "$td/mock_crates_check.sh" <<'EOF'
#!/usr/bin/env bash
case "$1" in
    aprender-present-core|aprender-present-lib) exit 0 ;;
    *) exit 1 ;;
esac
EOF
    chmod +x "$td/mock_crates_check.sh"

    cat > "$td/migrate_deps.toml" <<EOF
[dependencies]
aprender-present-lib = { git = "https://github.com/paiml/aprender", rev = "${old_sha}", default-features = false }
presentar-core = { package = "aprender-present-core", git = "https://github.com/paiml/aprender", rev = "${old_sha}" }
aprender-unpub = { git = "https://github.com/paiml/aprender", rev = "${old_sha}" }
EOF
    cnt=$(CRATES_CHECK_CMD="$td/mock_crates_check.sh" migrate_cargo_git_or_bump "0.83.0" "$new_sha" "$td/migrate_deps.toml")
    [ "$cnt" = "3" ] || die "selftest: expected 3 crates_migrate updates, got $cnt"
    grep -Fq 'aprender-present-lib = { version = "=0.83.0", default-features = false }' "$td/migrate_deps.toml" || die "selftest: live dep not migrated"
    grep -Fq 'presentar-core = { package = "aprender-present-core", version = "=0.83.0" }' "$td/migrate_deps.toml" || die "selftest: renamed live dep not migrated"
    grep -Fq "aprender-unpub = { git = \"https://github.com/paiml/aprender\", rev = \"${new_sha}\" }" "$td/migrate_deps.toml" || die "selftest: absent dep did not fall back to tag rev"

    cat > "$td/migrate_patch.toml" <<EOF
[workspace]
members = ["crates/a"]

[patch.crates-io]
aprender-present-core = { git = "https://github.com/paiml/aprender.git", rev = "${old_sha}" }
EOF
    cnt=$(CRATES_CHECK_CMD="$td/mock_crates_check.sh" migrate_cargo_git_or_bump "0.83.0" "$new_sha" "$td/migrate_patch.toml")
    [ "$cnt" = "1" ] || die "selftest: expected 1 patch removal, got $cnt"
    if grep -Fq '[patch.crates-io]' "$td/migrate_patch.toml"; then
        die "selftest: empty [patch.crates-io] header was not removed"
    fi

    # 6. PR supersede & cap-of-3 guard (mock gh CLI)
    cat > "$td/mock_gh_pr.sh" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then
    cat "${MOCK_PR_DATA}"
    exit 0
fi
if [ "$1" = "pr" ] && [ "$2" = "close" ]; then
    printf 'closed:%s\n' "$3" >> "${MOCK_PR_LOG}"
    exit 0
fi
exit 1
EOF
    chmod +x "$td/mock_gh_pr.sh"

    printf 'chore/sync-aprender-0.82.0\t41\nfeat/other\t42\n' > "$td/prs_supersede.tsv"
    : > "$td/pr_close.log"
    local pr_res
    pr_res=$(MOCK_PR_DATA="$td/prs_supersede.tsv" MOCK_PR_LOG="$td/pr_close.log" \
        guard_and_supersede_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.83.0" 3 0)
    [ "$pr_res" = "OK:1" ] || die "selftest: expected OK:1 after supersede, got $pr_res"
    grep -Fxq 'closed:41' "$td/pr_close.log" || die "selftest: older sync PR #41 was not closed"

    printf 'feat/a\t1\nfeat/b\t2\nfeat/c\t3\n' > "$td/prs_cap.tsv"
    pr_res=$(MOCK_PR_DATA="$td/prs_cap.tsv" MOCK_PR_LOG="$td/pr_close.log" \
        guard_and_supersede_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.83.0" 3 0)
    [ "$pr_res" = "CAP:3" ] || die "selftest: expected CAP:3 for 3 unrelated PRs, got $pr_res"

    printf 'chore/sync-aprender-0.83.0\t99\n' > "$td/prs_dup.tsv"
    pr_res=$(MOCK_PR_DATA="$td/prs_dup.tsv" MOCK_PR_LOG="$td/pr_close.log" \
        guard_and_supersede_prs "$td/mock_gh_pr.sh" "paiml/demo" "0.83.0" 3 0)
    [ "$pr_res" = "EXISTING:chore/sync-aprender-0.83.0#99" ] || die "selftest: expected EXISTING, got $pr_res"

    # 7. --discover-drift fixture test (fail-closed on unlisted aprender repo, pass when listed)
    cat > "$td/mock_manifest.tsv" <<'EOF'
repo	strategy	pin_kind	files	check_cmd	scope
paiml/apr-cookbook	cargo_bump	semver	Cargo.toml	true	lockstep
EOF
    cat > "$td/mock_ignore.tsv" <<'EOF'
repo	reason
paiml/legacy-one	legacy
EOF
    cat > "$td/mock_gh_drift.sh" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "repo" ] && [ "$2" = "list" ]; then
    cat "${MOCK_REPOS_FILE}"
    exit 0
fi
if [ "$1" = "api" ]; then
    case "$2" in
        repos/paiml/unlisted-apr/contents/Cargo.toml)
            printf '[dependencies]\naprender-core = "0.82.0"\n' | base64 -w 0
            printf '\n'
            exit 0
            ;;
        repos/paiml/unrelated-rs/contents/Cargo.toml)
            printf '[dependencies]\nserde = "1.0"\n' | base64 -w 0
            printf '\n'
            exit 0
            ;;
        *) exit 1 ;;
    esac
fi
exit 1
EOF
    chmod +x "$td/mock_gh_drift.sh"

    printf 'paiml/apr-cookbook\npaiml/legacy-one\npaiml/unrelated-rs\npaiml/unlisted-apr\n' > "$td/repos_drift.txt"
    if MOCK_REPOS_FILE="$td/repos_drift.txt" run_discover_drift "$td/mock_gh_drift.sh" "$td/mock_manifest.tsv" "$td/mock_ignore.tsv" >/dev/null 2>&1; then
        die "selftest: --discover-drift failed to reject unlisted aprender repo"
    fi

    printf 'paiml/apr-cookbook\npaiml/legacy-one\npaiml/unrelated-rs\n' > "$td/repos_clean.txt"
    MOCK_REPOS_FILE="$td/repos_clean.txt" run_discover_drift "$td/mock_gh_drift.sh" "$td/mock_manifest.tsv" "$td/mock_ignore.tsv" >/dev/null \
        || die "selftest: --discover-drift failed on clean org fixture"

    # 8. Validate real sibling-repos.tsv & sibling-repos-ignore.tsv
    if [ -f "$DEFAULT_MANIFEST" ]; then
        local lock_cnt sib_cnt all_cnt ign_cnt
        lock_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "lockstep" "" | wc -l)
        sib_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "sibling" "" | wc -l)
        all_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "all" "" | wc -l)
        [ "$lock_cnt" -ge 1 ] || die "selftest: expected >=1 lockstep row"
        [ "$sib_cnt" -gt "$lock_cnt" ] || die "selftest: expected sibling > lockstep"
        [ "$all_cnt" -gt "$sib_cnt" ] || die "selftest: expected all > sibling"
        ign_cnt=$(load_ignore_repos "$DEFAULT_IGNORE" | wc -l)
        [ "$ign_cnt" -ge 30 ] || die "selftest: expected >=30 ignore rows, got $ign_cnt"
    fi

    # 9. Scoped cargo update: must pass -p ONLY for bumped aprender-* crates, never unscoped
    cat > "$td/scoped.toml" <<'EOF'
[dependencies]
# aprender-commented = "0.83.0"
aprender-viz = { version = "0.83.0" }
presentar-core = { package = "aprender-present-core", version = "=0.83.0" }
serde = "1.0"
ureq = "3.5"

[dependencies.aprender-shell]
version = "0.83.0"
EOF
    cat > "$td/mock_cargo.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" > "${MOCK_CARGO_LOG}"
EOF
    chmod +x "$td/mock_cargo.sh"
    MOCK_CARGO_LOG="$td/cargo_args.log" run_scoped_cargo_update "$td/mock_cargo.sh" "$td/target" "$td/scoped.toml"
    local got_args
    got_args=$(cat "$td/cargo_args.log")
    [ "$got_args" = "update --quiet -p aprender-present-core -p aprender-shell -p aprender-viz" ] \
        || die "selftest: unexpected scoped cargo update args: '$got_args'"
    if ( MOCK_CARGO_LOG="$td/cargo_args.log" run_scoped_cargo_update "$td/mock_cargo.sh" "$td/target" "$td/empty.toml" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on 0-crate scoped cargo update"
    fi

    printf 'sync_apr_cookbook self-test: PASS (9/9)\n'
    exit 0
}

sync_one_repo() {
    local gh_bin="$1" work="$2" version="$3" sha="$4" dry_run="$5" non_blocking="$6" max_open="$7"
    local repo="$8" strategy="$9" pin_kind="${10}" files="${11}" check_cmd="${12}"

    if [ "$strategy" = "workflow_dispatch" ]; then
        local wf_file
        wf_file=$(basename "$files")
        if [ "$dry_run" -eq 1 ]; then
            printf 'SIBLING_SYNC_STATUS=DRY_RUN_DISPATCH repo=%s version=%s workflow=%s\n' "$repo" "$version" "$wf_file"
            return 0
        fi
        "$gh_bin" workflow run "$wf_file" --repo "$repo" -f "version=${version}"
        printf 'SIBLING_SYNC_STATUS=DISPATCHED repo=%s version=%s workflow=%s\n' "$repo" "$version" "$wf_file"
        return 0
    fi

    local pr_state
    if [ -n "$gh_bin" ]; then
        pr_state=$(guard_and_supersede_prs "$gh_bin" "$repo" "$version" "$max_open" "$dry_run")
        case "$pr_state" in
            EXISTING:*)
                printf 'SIBLING_SYNC_STATUS=SKIP_EXISTING_PR repo=%s version=%s existing=%s\n' \
                    "$repo" "$version" "${pr_state#EXISTING:}"
                return 0
                ;;
            CAP:*)
                printf 'SIBLING_SYNC_ALERT=PR_CAP_EXCEEDED repo=%s version=%s open_prs=%s max=%s\n' \
                    "$repo" "$version" "${pr_state#CAP:}" "$max_open" >&2
                if [ "$non_blocking" -eq 0 ] && [ "$dry_run" -eq 0 ]; then
                    return 1
                fi
                return 0
                ;;
        esac
    fi

    local repo_slug="${repo//\//__}"
    local repo_dir="${work}/${repo_slug}"
    local target_dir="${CARGO_TARGET_DIR:-${work}/target}"
    git clone --depth=50 "https://github.com/${repo}.git" "$repo_dir" --quiet

    local total_bumped=0 rel_file abs_file cnt
    local file_arr=()
    local cargo_files=()
    IFS=',' read -r -a file_arr <<< "$files"
    for rel_file in "${file_arr[@]}"; do
        [ -n "$rel_file" ] || continue
        abs_file="${repo_dir}/${rel_file}"
        cnt=$(bump_target_file "$strategy" "$pin_kind" "$version" "$sha" "$abs_file")
        total_bumped=$((total_bumped + cnt))
        if [ "$(basename "$abs_file")" = "Cargo.toml" ]; then
            cargo_files+=("$abs_file")
        fi
    done

    if git -C "$repo_dir" diff --quiet; then
        printf 'COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s repo=%s\n' "$version" "$repo"
        return 0
    fi

    local branch="chore/sync-aprender-${version}"
    git -C "$repo_dir" checkout -b "$branch" --quiet

    local check_rc=0
    local check_log="${work}/${repo_slug}.check.log"
    local check_argv=()
    read -r -a check_argv <<< "$check_cmd"
    (
        cd "$repo_dir" || exit 1
        if [ "${check_argv[0]}" = "cargo" ]; then
            run_scoped_cargo_update "${CARGO:-cargo}" "$target_dir" "${cargo_files[@]}"
            CARGO_TARGET_DIR="$target_dir" "${check_argv[@]}"
        else
            "${check_argv[@]}"
        fi
    ) > "$check_log" 2>&1 || check_rc=$?

    if [ "$dry_run" -eq 1 ]; then
        printf 'COOKBOOK_SYNC_STATUS=DRY_RUN version=%s repo=%s bumped=%s check_rc=%s\n' \
            "$version" "$repo" "$total_bumped" "$check_rc"
        [ "$check_rc" -eq 0 ] || tail -n 20 "$check_log" >&2
        return "$check_rc"
    fi

    if [ "$check_rc" -ne 0 ] && [ "$non_blocking" -eq 0 ]; then
        tail -n 30 "$check_log" >&2
        printf 'sync_apr_cookbook: error: check failed for %s (%s, rc=%s)\n' "$repo" "$version" "$check_rc" >&2
        return 1
    fi

    git -C "$repo_dir" add -A
    local title="chore(deps): sync aprender-* pins to ${version}"
    local status_tag="PASS"
    local body="Automated post-publish sync after aprender v${version} crates.io SMOKE_RESULT PASS.
- Updated ${total_bumped} pin(s) (${strategy}/${pin_kind}).
- \`${check_cmd}\`: PASS."

    if [ "$check_rc" -ne 0 ]; then
        title="[needs-fix] ${title}"
        status_tag="NEEDS_FIX"
        local err_tail
        err_tail=$(tail -n 25 "$check_log")
        body="Automated post-publish sync after aprender v${version} crates.io SMOKE_RESULT PASS.
- Updated ${total_bumped} pin(s) (${strategy}/${pin_kind}).
- \`${check_cmd}\`: FAILED (rc=${check_rc}) — needs adaptation:
\`\`\`
${err_tail}
\`\`\`"
    fi

    git -C "$repo_dir" commit -m "$title" --quiet
    git -C "$repo_dir" push -u origin "$branch" --quiet
    local pr_url
    pr_url=$("$gh_bin" pr create --repo "$repo" --head "$branch" --base main --title "$title" --body "$body")
    printf 'COOKBOOK_SYNC_STATUS=%s version=%s repo=%s bumped=%s pr=%s\n' \
        "$status_tag" "$version" "$repo" "$total_bumped" "$pr_url"
    return 0
}

usage() {
    cat <<'EOF'
Usage:
  sync_apr_cookbook.sh <version> [--dry-run] [--non-blocking] [--repo owner/name]
  sync_apr_cookbook.sh --version <X.Y.Z> [--all | --scope <lockstep|sibling|all>] [--sha <40-hex>]
                       [--manifest <path>] [--ignore <path>] [--max-open-prs <N>] [--dry-run] [--non-blocking]
  sync_apr_cookbook.sh --discover-drift [--manifest <path>] [--ignore <path>]
  sync_apr_cookbook.sh --verify-sync
EOF
}

VERSION=""
SHA=""
DRY_RUN=0
NON_BLOCKING=0
DISCOVER_DRIFT=0
MULTI_MODE=0
SCOPE=""
REPO="paiml/apr-cookbook"
REPO_EXPLICIT=0
MANIFEST="$DEFAULT_MANIFEST"
IGNORE_FILE="$DEFAULT_IGNORE"
MAX_OPEN_PRS=3

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync) run_self_test ;;
        --discover-drift) DISCOVER_DRIFT=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --all) MULTI_MODE=1; SCOPE="all"; shift ;;
        --scope) MULTI_MODE=1; SCOPE="${2:-}"; shift 2 ;;
        --version) VERSION="${2:-}"; shift 2 ;;
        --sha) SHA="${2:-}"; shift 2 ;;
        --repo) REPO="${2:-}"; REPO_EXPLICIT=1; shift 2 ;;
        --manifest) MANIFEST="${2:-}"; shift 2 ;;
        --ignore) IGNORE_FILE="${2:-}"; shift 2 ;;
        --max-open-prs) MAX_OPEN_PRS="${2:-}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$VERSION" ] || die "unexpected arg: $1"; VERSION="$1"; shift ;;
    esac
done

GH_BIN="${GH:-$(command -v gh || true)}"

if [ "$DISCOVER_DRIFT" -eq 1 ]; then
    run_discover_drift "$GH_BIN" "$MANIFEST" "$IGNORE_FILE"
    exit $?
fi

[ -n "$VERSION" ] || die "missing target version (e.g. 0.83.0)"
valid_semver "$VERSION" || die "invalid semver: '$VERSION'"
if [ -n "$SHA" ]; then
    valid_sha "$SHA" || die "invalid --sha (expected 40 lowercase hex chars): '$SHA'"
fi
valid_pos_int "$MAX_OPEN_PRS" || die "invalid --max-open-prs: '$MAX_OPEN_PRS'"
if [ "$DRY_RUN" -eq 0 ] && [ -z "$GH_BIN" ]; then
    die "gh CLI not found in PATH"
fi

WORK_BASE="${TMPDIR:-/tmp}"
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-cookbook-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")

if [ "$MULTI_MODE" -eq 0 ]; then
    sync_one_repo "$GH_BIN" "$WORK" "$VERSION" "$SHA" "$DRY_RUN" "$NON_BLOCKING" "$MAX_OPEN_PRS" \
        "$REPO" "cargo_bump" "semver" "Cargo.toml" "cargo check --examples --tests"
    exit $?
fi

REPO_FILTER=""
if [ "$REPO_EXPLICIT" -eq 1 ]; then
    REPO_FILTER="$REPO"
fi
ROWS=$(select_manifest_rows "$MANIFEST" "$SCOPE" "$REPO_FILTER")

FAILURES=0
SYNCED=0
while IFS=$'\t' read -r r_repo r_strategy r_pin r_files r_check r_scope; do
    [ -n "$r_repo" ] || continue
    if sync_one_repo "$GH_BIN" "$WORK" "$VERSION" "$SHA" "$DRY_RUN" "$NON_BLOCKING" "$MAX_OPEN_PRS" \
        "$r_repo" "$r_strategy" "$r_pin" "$r_files" "$r_check"; then
        SYNCED=$((SYNCED + 1))
    else
        FAILURES=$((FAILURES + 1))
    fi
done <<< "$ROWS"

if [ "$FAILURES" -gt 0 ] && [ "$NON_BLOCKING" -eq 0 ]; then
    die "${FAILURES} sibling repo(s) failed sync"
fi
printf 'SIBLING_SYNC_SUMMARY synced=%s failures=%s version=%s scope=%s\n' \
    "$SYNCED" "$FAILURES" "$VERSION" "$SCOPE"
