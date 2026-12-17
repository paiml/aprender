#!/usr/bin/env bash
# sync_pv_cookbook.sh - Standalone post-release sync for the 4 aprender cookbooks
# (apr-cookbook, pv-cookbook, apr-test-cookbook, apr-trace-cookbook) after crates.io
# SMOKE_RESULT PASS (#8971 PV-3, #8467 TT-5). Pins provable-contracts* to the facade
# version (crates/facades/Cargo.toml, e.g. 0.4.0) and aprender*/apr-cli to TARGET_VERSION.
# Pure bash/awk (zero Python). Run `--self-test` or `--verify-sync` for offline self-test.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
REPO="paiml/pv-cookbook"
COOKBOOKS_MODE=""
DRY_RUN=0
VERSION=""
FACADE_VERSION=""
SCRATCH=()
ALL_COOKBOOKS=(
    "paiml/apr-cookbook"
    "paiml/pv-cookbook"
    "paiml/apr-test-cookbook"
    "paiml/apr-trace-cookbook"
)

cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() {
    printf 'sync_pv_cookbook: %s\n' "$*" >&2
    exit 2
}

valid_semver() {
    grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$' <<< "$1"
}

read_facade_version() {
    local manifest="${1:-$ROOT/crates/facades/Cargo.toml}" ver=""
    [ -f "$manifest" ] && [ -s "$manifest" ] || die "facade manifest missing or empty: $manifest"
    ver=$(awk '
        /^\[workspace\.package\]/ { in_wp = 1; next }
        /^\[/ { in_wp = 0; next }
        in_wp && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]*"/ {
            sub(/^[^"]*"/, ""); sub(/".*$/, ""); print; exit
        }
    ' "$manifest")
    valid_semver "$ver" || die "invalid or missing facade version in $manifest: '$ver'"
    printf '%s\n' "$ver"
}

extract_managed_crates() {
    local file=$1
    [ -f "$file" ] && [ -s "$file" ] || die "anti-vacuity: manifest missing or empty: $file"
    awk '
        /^\[(dev-|build-)?dependencies\.(provable-contracts|aprender|apr-cli|apr-format)[a-z0-9_-]*\]/ {
            s = $0
            sub(/^\[(dev-|build-)?dependencies\./, "", s)
            sub(/\].*$/, "", s)
            if (!seen[s]++) print s
            next
        }
        /^[[:space:]]*(provable-contracts|aprender|apr-cli|apr-format)[a-z0-9_-]*[[:space:]]*=/ {
            s = $1
            sub(/=.*/, "", s)
            if (!seen[s]++) print s
        }
    ' "$file"
}

bump_cargo_toml() {
    local ver=$1 fver=$2 file=$3 tmp="${3}.sync.tmp" cnt=""
    [ -f "$file" ] && [ -s "$file" ] || die "anti-vacuity: manifest missing or empty: $file"
    awk -v ver="$ver" -v fver="$fver" '
        BEGIN { bumped = 0; in_tbl = 0 }
        /^\[/ {
            if ($0 ~ /^\[(dev-|build-)?dependencies\.provable-contracts[a-z0-9_-]*\]/) { in_tbl = 1 }
            else if ($0 ~ /^\[(dev-|build-)?dependencies\.(aprender[a-z0-9_-]*|apr-cli|apr-format)\]/) { in_tbl = 2 }
            else { in_tbl = 0 }
            print; next
        }
        in_tbl > 0 && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]*"/ {
            tv = (in_tbl == 1) ? fver : ver
            sub(/"[^"]*"/, "\"" tv "\"")
            bumped++
            print; next
        }
        /^[[:space:]]*provable-contracts[a-z0-9_-]*[[:space:]]*=/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]*"/) {
                sub(/version[[:space:]]*=[[:space:]]*"[^"]*"/, "version = \"" fver "\""); bumped++
            } else if ($0 ~ /=[[:space:]]*"[^"]*"/) {
                sub(/=[[:space:]]*"[^"]*"/, "= \"" fver "\""); bumped++
            }
            print; next
        }
        /^[[:space:]]*(aprender[a-z0-9_-]*|apr-cli|apr-format)[[:space:]]*=/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]*"/) {
                sub(/version[[:space:]]*=[[:space:]]*"[^"]*"/, "version = \"" ver "\""); bumped++
            } else if ($0 ~ /=[[:space:]]*"[^"]*"/) {
                sub(/=[[:space:]]*"[^"]*"/, "= \"" ver "\""); bumped++
            }
            print; next
        }
        { print }
        END { printf "%d\n", bumped > (FILENAME ".count") }
    ' "$file" > "$tmp"
    mv "$tmp" "$file"
    cnt=$(cat "${file}.count")
    rm -f "${file}.count"
    printf '%s\n' "$cnt"
}

verify_sync() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
    mkdir -p "$work_base"
    local tmp fver cnt crates
    tmp=$(mktemp -d "${work_base}/pv-cookbook-verify.XXXXXX")
    SCRATCH+=("$tmp")

    # 1. Dynamic facade version lookup from crates/facades/Cargo.toml.
    fver=$(read_facade_version)
    [ "$fver" = "0.4.0" ] || die "verify: expected facade version 0.4.0, got '$fver'"

    # 2. Facade crates stay at 0.4.0 while aprender* / apr-cli bump to 0.79.1.
    cat > "$tmp/Cargo.toml" <<'EOF'
[package]
name = "cookbook-fixture"
version = "0.1.0"

[dependencies]
provable-contracts = "0.3.1"
aprender-contracts = { version = "0.78.0", features = ["cli"] }
aprender-test-lib = "0.78.0"
aprender-profile = "0.78.0"
apr-cli = "0.78.0"

[dependencies.provable-contracts-macros]
version = "0.3.1"
EOF
    cnt=$(bump_cargo_toml "0.79.1" "$fver" "$tmp/Cargo.toml")
    [ "$cnt" -eq 6 ] || die "verify: expected 6 bumps, got $cnt"
    grep -Fq 'provable-contracts = "0.4.0"' "$tmp/Cargo.toml" || die "verify: provable-contracts must stay at facade 0.4.0"
    grep -Fq 'aprender-contracts = { version = "0.79.1"' "$tmp/Cargo.toml" || die "verify: aprender-contracts not bumped to 0.79.1"
    grep -Fq 'aprender-test-lib = "0.79.1"' "$tmp/Cargo.toml" || die "verify: aprender-test-lib not bumped to 0.79.1"
    grep -Fq 'aprender-profile = "0.79.1"' "$tmp/Cargo.toml" || die "verify: aprender-profile not bumped to 0.79.1"
    grep -Fq 'apr-cli = "0.79.1"' "$tmp/Cargo.toml" || die "verify: apr-cli not bumped to 0.79.1"
    awk '/^\[dependencies\.provable-contracts-macros\]/{f=1;next} f && /version = "0\.4\.0"/{ok=1} END{exit ok?0:1}' "$tmp/Cargo.toml" \
        || die "verify: provable-contracts-macros must stay at facade 0.4.0"

    # 3. Scoped crate extraction returns all 6 managed crates (no unscoped update).
    crates=$(extract_managed_crates "$tmp/Cargo.toml" | wc -l)
    [ "$crates" -eq 6 ] || die "verify: expected 6 extracted crates, got $crates"

    # 4. Negative control: invalid semver refused.
    if valid_semver "not-a-semver"; then die "verify: invalid semver accepted"; fi

    # 5. Negative control: empty/missing manifest refused (anti-vacuity).
    : > "$tmp/zero.toml"
    if (bump_cargo_toml "0.79.1" "$fver" "$tmp/zero.toml") >/dev/null 2>&1; then
        die "verify: empty manifest was not refused"
    fi
    if (bump_cargo_toml "0.79.1" "$fver" "$tmp/missing.toml") >/dev/null 2>&1; then
        die "verify: missing manifest was not refused"
    fi

    # 6. Negative control: zero-pin manifest reports 0 bumps (anti-vacuity).
    cat > "$tmp/unrelated.toml" <<'EOF'
[package]
name = "unrelated"
version = "0.1.0"
EOF
    cnt=$(bump_cargo_toml "0.79.1" "$fver" "$tmp/unrelated.toml")
    [ "$cnt" -eq 0 ] || die "verify: expected 0 bumps on unrelated Cargo.toml, got $cnt"

    printf 'sync_pv_cookbook --self-test: PASS (6/6, facade=%s)\n' "$fver"
    exit 0
}

sync_one_repo() {
    local repo=$1 work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" work target_dir bumped branch check_rc=0 title body pr_url
    mkdir -p "$work_base"
    work=$(mktemp -d "${work_base}/sync-cookbook-${VERSION}.XXXXXX")
    SCRATCH+=("$work")
    target_dir="${CARGO_TARGET_DIR:-$work/target}"

    git clone --depth=50 "https://github.com/${repo}.git" "$work/repo" --quiet
    (
        cd "$work/repo"
        bumped=$(bump_cargo_toml "$VERSION" "$FACADE_VERSION" "$work/repo/Cargo.toml")
        [ "$bumped" -ge 1 ] || die "anti-vacuity: bumped 0 managed pins in $repo"
        printf 'sync_pv_cookbook: %s bumped %s pin(s) (workspace=%s facade=%s)\n' "$repo" "$bumped" "$VERSION" "$FACADE_VERSION"

        if git diff --quiet -- Cargo.toml; then
            printf 'COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s facade=%s repo=%s\n' "$VERSION" "$FACADE_VERSION" "$repo"
            exit 0
        fi

        branch="chore/sync-aprender-${VERSION}"
        git checkout -b "$branch" --quiet

        local -a update_args=()
        local crate
        while IFS= read -r crate; do
            [ -n "$crate" ] && update_args+=(-p "$crate")
        done < <(extract_managed_crates "$work/repo/Cargo.toml")
        [ "${#update_args[@]}" -ge 2 ] || die "anti-vacuity: no scoped crates to update in $repo"

        CARGO_TARGET_DIR="$target_dir" cargo update "${update_args[@]}" --quiet 2>"$work/check.log" || check_rc=$?
        if [ "$check_rc" -eq 0 ]; then
            CARGO_TARGET_DIR="$target_dir" cargo check --examples --tests --quiet >>"$work/check.log" 2>&1 || check_rc=$?
        fi
        if [ "$check_rc" -ne 0 ]; then
            tail -n 25 "$work/check.log" >&2
            die "cargo check failed for $repo (rc=${check_rc}); refusing to push unverified sync"
        fi
        if [ "$DRY_RUN" -eq 1 ]; then
            printf 'COOKBOOK_SYNC_STATUS=DRY_RUN repo=%s version=%s facade=%s bumped=%s check_rc=0\n' "$repo" "$VERSION" "$FACADE_VERSION" "$bumped"
            exit 0
        fi

        git add Cargo.toml Cargo.lock 2>/dev/null || git add Cargo.toml
        title="chore(deps): sync aprender crates to ${VERSION} (facades ${FACADE_VERSION})"
        body="Automated post-publish sync after aprender v${VERSION} crates.io SMOKE_RESULT PASS.
- Bumped ${bumped} pin(s) in \`Cargo.toml\` (workspace=${VERSION}, provable-contracts facades=${FACADE_VERSION}) and ran scoped \`cargo update\`.
- \`cargo check --examples --tests\`: PASS."
        git commit -m "$title" --quiet
        git push -u origin "$branch" --quiet
        pr_url=$("$GH_BIN" pr create --repo "$repo" --head "$branch" --base main --title "$title" --body "$body")
        printf 'COOKBOOK_SYNC_STATUS=PASS repo=%s version=%s facade=%s bumped=%s pr=%s\n' "$repo" "$VERSION" "$FACADE_VERSION" "$bumped" "$pr_url"
    )
}

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync|--self-test) verify_sync ;;
        --dry-run) DRY_RUN=1; shift ;;
        --repo) [ $# -ge 2 ] || die "--repo needs value"; REPO="$2"; shift 2 ;;
        --cookbooks) [ $# -ge 2 ] || die "--cookbooks needs value"; COOKBOOKS_MODE="$2"; shift 2 ;;
        --facade-version) [ $# -ge 2 ] || die "--facade-version needs value"; FACADE_VERSION="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s <version> [--facade-version <ver>] [--dry-run] [--repo owner/name | --cookbooks all] | --self-test | --verify-sync\n' "$0"
            exit 0
            ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$VERSION" ] || die "unexpected arg: $1"; VERSION="$1"; shift ;;
    esac
done

[ -n "$VERSION" ] || die "missing target version (e.g. 0.79.1)"
valid_semver "$VERSION" || die "invalid semver: '$VERSION'"
if [ -z "$FACADE_VERSION" ]; then
    FACADE_VERSION=$(read_facade_version)
else
    valid_semver "$FACADE_VERSION" || die "invalid facade semver: '$FACADE_VERSION'"
fi

GH_BIN="${GH:-$(command -v gh || true)}"
[ -n "$GH_BIN" ] || die "gh CLI not found in PATH"

if [ "$COOKBOOKS_MODE" = "all" ]; then
    for cb in "${ALL_COOKBOOKS[@]}"; do
        sync_one_repo "$cb"
    done
elif [ -n "$COOKBOOKS_MODE" ]; then
    die "unsupported --cookbooks value: '$COOKBOOKS_MODE' (expected 'all')"
else
    sync_one_repo "$REPO"
fi
