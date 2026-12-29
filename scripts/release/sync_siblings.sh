#!/usr/bin/env bash
# sync_siblings.sh — Post-release multi-repo sibling pin synchronizer for paiml/aprender.
# Pure bash/awk (zero Python). Supports --self-test, --dry-run, --non-blocking,
# --scope <lockstep|sibling|all>, --repo <owner/name>, --version <X.Y.Z>,
# --sha <40-hex>, --manifest <path>, --max-open-prs <N>.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DEFAULT_MANIFEST="${SCRIPT_DIR}/sibling-repos.tsv"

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
    printf 'sync_siblings: error: %s\n' "$*" >&2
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

# Validate and emit matching manifest rows (tab-separated).
# Fails loudly on missing manifest, malformed rows, or 0 matched rows (anti-vacuity).
select_manifest_rows() {
    local manifest="$1" scope_filter="$2" repo_filter="$3"
    [ -f "$manifest" ] || die "missing manifest: $manifest"
    [ -r "$manifest" ] || die "unreadable manifest: $manifest"

    local line_no=0 matched=0 line repo pin_kind files check_cmd scope extra
    while IFS= read -r line || [ -n "$line" ]; do
        line_no=$((line_no + 1))
        case "$line" in
            ""|\#*) continue ;;
        esac
        if [ "$line" = $'repo\tpin_kind\tfiles\tcheck_cmd\tscope' ]; then
            continue
        fi

        local tab_count
        tab_count=$(awk -F'\t' '{print NF}' <<< "$line")
        if [ "$tab_count" -ne 5 ]; then
            die "malformed TSV at ${manifest}:${line_no}: expected 5 tab-separated columns, got ${tab_count}"
        fi

        IFS=$'\t' read -r repo pin_kind files check_cmd scope extra <<< "$line"
        [ -z "${extra:-}" ] || die "malformed TSV at ${manifest}:${line_no}: unexpected trailing data"
        valid_repo "$repo" || die "malformed TSV at ${manifest}:${line_no}: invalid repo '${repo}'"
        case "$pin_kind" in
            semver|exact|git_rev) ;;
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

        printf '%s\t%s\t%s\t%s\t%s\n' "$repo" "$pin_kind" "$files" "$check_cmd" "$scope"
        matched=$((matched + 1))
    done < "$manifest"

    if [ "$matched" -eq 0 ]; then
        die "anti-vacuity: 0 manifest rows matched (scope=${scope_filter}, repo=${repo_filter:-*})"
    fi
}

# Bump aprender-* semver or exact pins in a Cargo.toml file.
# Prints bumped count; fails loudly if 0 pins matched (anti-vacuity).
bump_cargo_version() {
    local pin_kind="$1" target_ver="$2" cargo_toml="$3"
    [ -f "$cargo_toml" ] || die "missing Cargo.toml: $cargo_toml"

    local target_str="$target_ver"
    if [ "$pin_kind" = "exact" ]; then
        target_str="=${target_ver}"
    fi

    local tmp_out="${cargo_toml}.sync.tmp"
    local count_file="${cargo_toml}.sync.cnt"
    local bumped
    awk -v ver="$target_str" -v cf="$count_file" '
        BEGIN { n = 0; in_apr_tbl = 0 }
        /^[[:space:]]*#/ { print; next }
        /^[[:space:]]*\[/ {
            in_apr_tbl = ($0 ~ /^[[:space:]]*\[[^]]*dependencies\.aprender-[A-Za-z0-9_-]+[[:space:]]*\]/) ? 1 : 0
            print
            next
        }
        in_apr_tbl && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]+"/ {
            sub(/"[^"]+"/, "\"" ver "\"")
            n++
            print
            next
        }
        /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*"[^"]+"/ {
            sub(/"[^"]+"/, "\"" ver "\"")
            n++
            print
            next
        }
        /^[[:space:]]*aprender-[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{/ {
            if (sub(/version[[:space:]]*=[[:space:]]*"[^"]+"/, "version = \"" ver "\"")) {
                n++
            }
            print
            next
        }
        /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=[[:space:]]*\{.*package[[:space:]]*=[[:space:]]*"aprender-[A-Za-z0-9_-]+"/ {
            if (sub(/version[[:space:]]*=[[:space:]]*"[^"]+"/, "version = \"" ver "\"")) {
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
        die "anti-vacuity: 0 aprender-* version pins found in $cargo_toml"
    fi
    mv -- "$tmp_out" "$cargo_toml"
    printf '%s\n' "$bumped"
}

# Bump aprender git rev pins in a Cargo.toml file to $1 (40-hex SHA).
# Prints bumped count; fails loudly if 0 pins matched (anti-vacuity).
bump_cargo_git_rev() {
    local target_sha="$1" cargo_toml="$2"
    [ -f "$cargo_toml" ] || die "missing Cargo.toml: $cargo_toml"
    valid_sha "$target_sha" || die "invalid 40-hex SHA: '$target_sha'"

    local tmp_out="${cargo_toml}.sync.tmp"
    local count_file="${cargo_toml}.sync.cnt"
    local bumped
    awk -v sha="$target_sha" -v cf="$count_file" '
        BEGIN { n = 0; in_apr_tbl = 0 }
        /^[[:space:]]*#/ { print; next }
        /^[[:space:]]*\[/ {
            in_apr_tbl = ($0 ~ /^[[:space:]]*\[[^]]*dependencies\.aprender-[A-Za-z0-9_-]+[[:space:]]*\]/) ? 1 : 0
            print
            next
        }
        in_apr_tbl && /^[[:space:]]*rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/ {
            sub(/"[0-9a-f]{40}"/, "\"" sha "\"")
            n++
            print
            next
        }
        /github\.com\/paiml\/aprender(\.git)?"/ && /rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/ {
            if (sub(/rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"/, "rev = \"" sha "\"")) {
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
        die "anti-vacuity: 0 paiml/aprender git rev pins found in $cargo_toml"
    fi
    mv -- "$tmp_out" "$cargo_toml"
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

# Dispatch file bump based on filename and pin_kind.
bump_file() {
    local pin_kind="$1" target_ver="$2" target_sha="$3" filepath="$4"
    local base
    base=$(basename "$filepath")
    case "$base" in
        Cargo.toml)
            if [ "$pin_kind" = "git_rev" ]; then
                bump_cargo_git_rev "$target_sha" "$filepath"
            else
                bump_cargo_version "$pin_kind" "$target_ver" "$filepath"
            fi
            ;;
        TOOLCHAIN)
            bump_toolchain_file "$target_ver" "$filepath"
            ;;
        APR_VERSION)
            bump_plain_version_file "$target_ver" "$filepath"
            ;;
        *.rs)
            bump_rust_version_const "$target_ver" "$filepath"
            ;;
        *)
            die "unsupported sync target file: $filepath"
            ;;
    esac
}

# Check open PRs via gh CLI. Prints "EXISTING:<branch>" or "CAP:<count>" or "OK:<count>".
check_open_prs() {
    local gh_bin="$1" repo="$2" target_ver="$3" max_open="$4"
    local pr_list count=0 existing="" branch num
    pr_list=$("$gh_bin" pr list --repo "$repo" --state open --limit 50 \
        --template '{{range .}}{{.headRefName}}{{"\t"}}{{.number}}{{"\n"}}{{end}}')

    while IFS=$'\t' read -r branch num; do
        [ -n "${branch:-}" ] || continue
        count=$((count + 1))
        case "$branch" in
            *"sync-aprender-${target_ver}"*)
                existing="${branch}#${num}"
                ;;
        esac
    done <<< "$pr_list"

    if [ -n "$existing" ]; then
        printf 'EXISTING:%s\n' "$existing"
    elif [ "$count" -ge "$max_open" ]; then
        printf 'CAP:%s\n' "$count"
    else
        printf 'OK:%s\n' "$count"
    fi
}

run_self_test() {
    local work_base="${TMPDIR:-/tmp}"
    mkdir -p "$work_base"
    local td
    td=$(mktemp -d "${work_base}/sync-siblings-st.XXXXXX")
    SCRATCH+=("$td")

    local old_sha="00bf0d95324fa5451608b5e91e9b27c5ef781235"
    local new_sha="8d5bf9b39aa436b49569302c68a4d39d4b321d64"

    # 1. Invalid semver & invalid SHA must fail loudly
    if valid_semver "not-a-semver" || valid_semver "" || valid_semver "0.82"; then
        die "selftest: accepted invalid semver"
    fi
    valid_semver "0.83.0" || die "selftest: rejected valid semver 0.83.0"
    if valid_sha "deadbeef" || valid_sha "" || valid_sha "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"; then
        die "selftest: accepted invalid sha"
    fi
    valid_sha "$new_sha" || die "selftest: rejected valid sha"

    # 2. Missing manifest must fail loudly
    if ( select_manifest_rows "$td/missing.tsv" "sibling" "" >/dev/null 2>&1 ); then
        die "selftest: accepted missing manifest"
    fi

    # 3. Malformed TSV row must fail loudly (bad col count, bad pin_kind, bad scope)
    printf 'paiml/foo\tsemver\tCargo.toml\n' > "$td/bad_cols.tsv"
    if ( select_manifest_rows "$td/bad_cols.tsv" "all" "" >/dev/null 2>&1 ); then
        die "selftest: accepted TSV row with 3 columns"
    fi
    printf 'paiml/foo\tbogus\tCargo.toml\tcargo check\tsibling\n' > "$td/bad_kind.tsv"
    if ( select_manifest_rows "$td/bad_kind.tsv" "all" "" >/dev/null 2>&1 ); then
        die "selftest: accepted TSV row with bogus pin_kind"
    fi
    printf 'paiml/foo\tsemver\tCargo.toml\tcargo check\tbogus\n' > "$td/bad_scope.tsv"
    if ( select_manifest_rows "$td/bad_scope.tsv" "all" "" >/dev/null 2>&1 ); then
        die "selftest: accepted TSV row with bogus scope"
    fi

    # 4. Anti-vacuity: 0-pin files must fail loudly
    printf '[package]\nname = "empty"\nversion = "0.1.0"\n[dependencies]\nserde = "1"\n' > "$td/empty.toml"
    if ( bump_cargo_version "semver" "0.83.0" "$td/empty.toml" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on 0-pin semver Cargo.toml"
    fi
    if ( bump_cargo_git_rev "$new_sha" "$td/empty.toml" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on 0-pin git_rev Cargo.toml"
    fi
    printf '# empty toolchain\n' > "$td/TOOLCHAIN.empty"
    if ( bump_toolchain_file "0.83.0" "$td/TOOLCHAIN.empty" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on empty TOOLCHAIN"
    fi
    printf 'pub const OTHER: &str = "0.82.0";\n' > "$td/empty.rs"
    if ( bump_rust_version_const "0.83.0" "$td/empty.rs" >/dev/null 2>&1 ); then
        die "selftest: expected anti-vacuity failure on empty Rust file"
    fi

    # 5. Semver bump: direct, inline, renamed package, table
    cat > "$td/semver.toml" <<'EOF'
[package]
name = "demo"
version = "0.1.0"

[dependencies]
# aprender-core = "0.82.0"
aprender-compute = "0.82.0"
aprender-train = { version = "0.82.0", features = ["cuda"] }
aprender = { version = "0.82.0", package = "aprender-core" }
serde = "1.0"

[dependencies.aprender-shell]
version = "0.82.0"
EOF
    local cnt
    cnt=$(bump_cargo_version "semver" "0.83.0" "$td/semver.toml")
    [ "$cnt" = "4" ] || die "selftest: expected 4 semver pins bumped, got $cnt"
    grep -Fq 'version = "0.1.0"' "$td/semver.toml" || die "selftest: package version mutated"
    grep -Fq '# aprender-core = "0.82.0"' "$td/semver.toml" || die "selftest: comment mutated"
    grep -Fq 'aprender-compute = "0.83.0"' "$td/semver.toml" || die "selftest: direct semver not bumped"
    grep -Fq 'aprender-train = { version = "0.83.0", features = ["cuda"] }' "$td/semver.toml" || die "selftest: inline semver not bumped"
    grep -Fq 'aprender = { version = "0.83.0", package = "aprender-core" }' "$td/semver.toml" || die "selftest: package semver not bumped"
    awk '/^\[dependencies\.aprender-shell\]/{f=1;next} f && /version = "0\.83\.0"/{ok=1} END{exit !ok}' "$td/semver.toml" || die "selftest: table semver not bumped"

    # 6. Exact bump: direct "=0.82.0", inline "=0.82.0", package="aprender-*", table
    cat > "$td/exact.toml" <<'EOF'
[dev-dependencies]
aprender-fft = "=0.82.0"
aprender-serve = { version = "=0.82.0", default-features = false }
presentar = { version = "=0.82.0", package = "aprender-present-core" }

[dev-dependencies.aprender-tensor]
version = "=0.82.0"
EOF
    cnt=$(bump_cargo_version "exact" "0.83.0" "$td/exact.toml")
    [ "$cnt" = "4" ] || die "selftest: expected 4 exact pins bumped, got $cnt"
    grep -Fq 'aprender-fft = "=0.83.0"' "$td/exact.toml" || die "selftest: direct exact not bumped"
    grep -Fq 'aprender-serve = { version = "=0.83.0", default-features = false }' "$td/exact.toml" || die "selftest: inline exact not bumped"
    grep -Fq 'presentar = { version = "=0.83.0", package = "aprender-present-core" }' "$td/exact.toml" || die "selftest: package exact not bumped"
    awk '/^\[dev-dependencies\.aprender-tensor\]/{f=1;next} f && /version = "=0\.83\.0"/{ok=1} END{exit !ok}' "$td/exact.toml" || die "selftest: table exact not bumped"

    # 7. Git rev bump: direct & renamed & .git suffix
    cat > "$td/git.toml" <<EOF
[patch.crates-io]
# aprender-present-core = { git = "https://github.com/paiml/aprender.git", rev = "${old_sha}" }
aprender-present-core = { git = "https://github.com/paiml/aprender.git", rev = "${old_sha}" }
presentar-core = { package = "aprender-present-core", git = "https://github.com/paiml/aprender", rev = "${old_sha}" }
other = { git = "https://github.com/paiml/other", rev = "${old_sha}" }
EOF
    cnt=$(bump_cargo_git_rev "$new_sha" "$td/git.toml")
    [ "$cnt" = "2" ] || die "selftest: expected 2 git rev pins bumped, got $cnt"
    grep -Fq "aprender-present-core = { git = \"https://github.com/paiml/aprender.git\", rev = \"${new_sha}\" }" "$td/git.toml" || die "selftest: git .git rev not bumped"
    grep -Fq "presentar-core = { package = \"aprender-present-core\", git = \"https://github.com/paiml/aprender\", rev = \"${new_sha}\" }" "$td/git.toml" || die "selftest: git renamed rev not bumped"
    grep -Fq "other = { git = \"https://github.com/paiml/other\", rev = \"${old_sha}\" }" "$td/git.toml" || die "selftest: unrelated git repo mutated"

    # 8. contracts/TOOLCHAIN, APR_VERSION, and APRENDER_VERSION constant
    mkdir -p "$td/contracts"
    printf '# toolchain pin\nversion = 0.82.0\n' > "$td/contracts/TOOLCHAIN"
    cnt=$(bump_file "exact" "0.83.0" "$new_sha" "$td/contracts/TOOLCHAIN")
    [ "$cnt" = "1" ] || die "selftest: expected 1 TOOLCHAIN pin bumped, got $cnt"
    grep -Fq 'version = 0.83.0' "$td/contracts/TOOLCHAIN" || die "selftest: TOOLCHAIN not bumped"

    printf '0.82.0\n' > "$td/APR_VERSION"
    cnt=$(bump_file "exact" "0.83.0" "$new_sha" "$td/APR_VERSION")
    [ "$cnt" = "1" ] || die "selftest: expected 1 APR_VERSION pin bumped, got $cnt"
    [ "$(cat "$td/APR_VERSION")" = "0.83.0" ] || die "selftest: APR_VERSION not bumped"

    printf 'pub const APRENDER_VERSION: &str = "0.82.0";\n' > "$td/prelude.rs"
    cnt=$(bump_file "exact" "0.83.0" "$new_sha" "$td/prelude.rs")
    [ "$cnt" = "1" ] || die "selftest: expected 1 APRENDER_VERSION const bumped, got $cnt"
    grep -Fq 'pub const APRENDER_VERSION: &str = "0.83.0";' "$td/prelude.rs" || die "selftest: APRENDER_VERSION const not bumped"

    # 9. Validate real sibling-repos.tsv manifest and scope filtering
    if [ -f "$DEFAULT_MANIFEST" ]; then
        local lock_cnt sib_cnt all_cnt
        lock_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "lockstep" "" | wc -l)
        sib_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "sibling" "" | wc -l)
        all_cnt=$(select_manifest_rows "$DEFAULT_MANIFEST" "all" "" | wc -l)
        [ "$lock_cnt" -ge 1 ] || die "selftest: expected >=1 lockstep row"
        [ "$sib_cnt" -gt "$lock_cnt" ] || die "selftest: expected sibling count > lockstep count"
        [ "$all_cnt" -gt "$sib_cnt" ] || die "selftest: expected all count > sibling count"
        if ( select_manifest_rows "$DEFAULT_MANIFEST" "all" "paiml/does-not-exist" >/dev/null 2>&1 ); then
            die "selftest: expected anti-vacuity failure on unknown --repo"
        fi
    fi

    printf 'sync_siblings self-test: PASS (9/9)\n'
    exit 0
}

usage() {
    cat <<'EOF'
Usage: sync_siblings.sh --version <X.Y.Z> [options] | --self-test

Options:
  --version <X.Y.Z>              Target aprender semver version (required unless --self-test)
  --sha <40-hex>                 Target aprender git commit SHA (required for git_rev repos)
  --scope <lockstep|sibling|all> Manifest scope filter (default: sibling)
  --repo <owner/name>            Sync only this repository from the manifest
  --manifest <path>              Path to sibling-repos.tsv manifest
  --max-open-prs <N>             Skip PR creation if repo has >= N open PRs (default: 3)
  --dry-run                      Clone, bump, and run check_cmd without pushing or opening PRs
  --non-blocking                 Continue on check/cap failures instead of exiting non-zero
  --self-test                    Run built-in self-test suite and exit
  -h, --help                     Show this help message
EOF
}

VERSION=""
SHA=""
SCOPE="sibling"
REPO_FILTER=""
MANIFEST="$DEFAULT_MANIFEST"
MAX_OPEN_PRS=3
DRY_RUN=0
NON_BLOCKING=0

while [ $# -gt 0 ]; do
    case "$1" in
        --self-test) run_self_test ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --version) VERSION="${2:-}"; shift 2 ;;
        --sha) SHA="${2:-}"; shift 2 ;;
        --scope) SCOPE="${2:-}"; shift 2 ;;
        --repo) REPO_FILTER="${2:-}"; shift 2 ;;
        --manifest) MANIFEST="${2:-}"; shift 2 ;;
        --max-open-prs) MAX_OPEN_PRS="${2:-}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown flag: $1" ;;
        *) die "unexpected positional argument: $1" ;;
    esac
done

[ -n "$VERSION" ] || die "missing --version <X.Y.Z>"
valid_semver "$VERSION" || die "invalid --version: '${VERSION}'"
if [ -n "$SHA" ]; then
    valid_sha "$SHA" || die "invalid --sha (expected 40 lowercase hex chars): '${SHA}'"
fi
valid_pos_int "$MAX_OPEN_PRS" || die "invalid --max-open-prs: '${MAX_OPEN_PRS}'"

ROWS=$(select_manifest_rows "$MANIFEST" "$SCOPE" "$REPO_FILTER")

# Verify --sha is provided if any selected repo uses git_rev.
if awk -F'\t' '$2 == "git_rev" { found = 1 } END { exit !found }' <<< "$ROWS"; then
    [ -n "$SHA" ] || die "--sha <40-hex> is required because selected scope includes git_rev repos"
fi

GH_BIN="${GH:-$(command -v gh || true)}"
if [ "$DRY_RUN" -eq 0 ] && [ -z "$GH_BIN" ]; then
    die "gh CLI not found in PATH"
fi

WORK_BASE="${TMPDIR:-/tmp}"
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-siblings-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")

FAILURES=0
SYNCED=0

while IFS=$'\t' read -r repo pin_kind files check_cmd scope; do
    [ -n "$repo" ] || continue
    repo_slug="${repo//\//__}"
    repo_dir="${WORK}/${repo_slug}"
    branch="chore/sync-aprender-${VERSION}"

    if [ -n "$GH_BIN" ]; then
        pr_state=$(check_open_prs "$GH_BIN" "$repo" "$VERSION" "$MAX_OPEN_PRS")
        case "$pr_state" in
            EXISTING:*)
                printf 'SIBLING_SYNC_STATUS=SKIP_EXISTING_PR repo=%s version=%s existing=%s\n' \
                    "$repo" "$VERSION" "${pr_state#EXISTING:}"
                continue
                ;;
            CAP:*)
                printf 'SIBLING_SYNC_STATUS=SKIP_PR_CAP repo=%s version=%s open_prs=%s max=%s\n' \
                    "$repo" "$VERSION" "${pr_state#CAP:}" "$MAX_OPEN_PRS"
                if [ "$NON_BLOCKING" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
                    FAILURES=$((FAILURES + 1))
                fi
                continue
                ;;
        esac
    fi

    git clone --depth=50 "https://github.com/${repo}.git" "$repo_dir" --quiet

    total_bumped=0
    IFS=',' read -r -a file_arr <<< "$files"
    for rel_file in "${file_arr[@]}"; do
        [ -n "$rel_file" ] || continue
        abs_file="${repo_dir}/${rel_file}"
        cnt=$(bump_file "$pin_kind" "$VERSION" "$SHA" "$abs_file")
        total_bumped=$((total_bumped + cnt))
    done

    if git -C "$repo_dir" diff --quiet; then
        printf 'SIBLING_SYNC_STATUS=UP_TO_DATE repo=%s version=%s\n' "$repo" "$VERSION"
        continue
    fi

    git -C "$repo_dir" checkout -b "$branch" --quiet

    check_rc=0
    check_log="${WORK}/${repo_slug}.check.log"
    read -r -a check_argv <<< "$check_cmd"
    (
        cd "$repo_dir" || exit 1
        "${check_argv[@]}"
    ) > "$check_log" 2>&1 || check_rc=$?

    if [ "$DRY_RUN" -eq 1 ]; then
        printf 'SIBLING_SYNC_STATUS=DRY_RUN repo=%s version=%s bumped=%s check_rc=%s\n' \
            "$repo" "$VERSION" "$total_bumped" "$check_rc"
        if [ "$check_rc" -ne 0 ]; then
            tail -n 20 "$check_log" >&2
            FAILURES=$((FAILURES + 1))
        fi
        SYNCED=$((SYNCED + 1))
        continue
    fi

    if [ "$check_rc" -ne 0 ] && [ "$NON_BLOCKING" -eq 0 ]; then
        tail -n 30 "$check_log" >&2
        printf 'SIBLING_SYNC_STATUS=CHECK_FAIL repo=%s version=%s check_rc=%s\n' \
            "$repo" "$VERSION" "$check_rc" >&2
        FAILURES=$((FAILURES + 1))
        continue
    fi

    git -C "$repo_dir" add -A
    title="chore(deps): sync aprender pins to ${VERSION}"
    status_tag="PASS"
    body="Automated post-release sync to aprender v${VERSION}."
    if [ "$pin_kind" = "git_rev" ]; then
        body="${body}
- Updated ${total_bumped} git \`rev\` pin(s) to \`${SHA}\` (v${VERSION})."
    else
        body="${body}
- Updated ${total_bumped} \`aprender-*\` pin(s) to \`${VERSION}\` (${pin_kind})."
    fi

    if [ "$check_rc" -ne 0 ]; then
        title="[needs-fix] ${title}"
        status_tag="NEEDS_FIX"
        err_tail=$(tail -n 25 "$check_log")
        body="${body}
- \`${check_cmd}\`: FAILED (rc=${check_rc}):
\`\`\`
${err_tail}
\`\`\`"
    else
        body="${body}
- \`${check_cmd}\`: PASS."
    fi

    git -C "$repo_dir" commit -m "$title" --quiet
    git -C "$repo_dir" push -u origin "$branch" --quiet
    pr_url=$("$GH_BIN" pr create --repo "$repo" --head "$branch" --base main --title "$title" --body "$body")
    printf 'SIBLING_SYNC_STATUS=%s repo=%s version=%s bumped=%s pr=%s\n' \
        "$status_tag" "$repo" "$VERSION" "$total_bumped" "$pr_url"
    SYNCED=$((SYNCED + 1))
done <<< "$ROWS"

if [ "$FAILURES" -gt 0 ] && [ "$NON_BLOCKING" -eq 0 ]; then
    die "${FAILURES} sibling repo(s) failed sync"
fi
printf 'SIBLING_SYNC_SUMMARY synced=%s failures=%s version=%s scope=%s\n' \
    "$SYNCED" "$FAILURES" "$VERSION" "$SCOPE"
