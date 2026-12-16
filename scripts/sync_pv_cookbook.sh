#!/usr/bin/env bash
# sync_pv_cookbook.sh - Auto-sync paiml/pv-cookbook Cargo.toml pins to a new
# aprender/provable-contracts release after crates.io SMOKE_RESULT PASS (#8971 PV-3).
# Pure bash/awk (zero Python). Supports --verify-sync offline self-test.
set -euo pipefail

REPO="paiml/pv-cookbook"
DRY_RUN=0
NON_BLOCKING=0
VERSION=""
SCRATCH=()

cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() {
    printf 'sync_pv_cookbook: %s\n' "$*" >&2
    if [ "$NON_BLOCKING" -eq 1 ]; then
        printf 'PV_COOKBOOK_SYNC_STATUS=SKIPPED reason=%s\n' "$*" >&2
        exit 0
    fi
    exit 2
}

valid_semver() {
    grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$' <<< "$1"
}

bump_cargo_toml() {
    local ver=$1 file=$2 tmp="${2}.sync.tmp" cnt=""
    awk -v ver="$ver" '
        BEGIN { bumped = 0; in_tbl = 0 }
        /^\[/ {
            in_tbl = ($0 ~ /^\[(dev-|build-)?dependencies\.(provable-contracts|aprender-contracts)/) ? 1 : 0
            print; next
        }
        in_tbl == 1 && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]*"/ {
            sub(/"[^"]*"/, "\"" ver "\"")
            bumped++
            print; next
        }
        /^[[:space:]]*(provable-contracts|aprender-contracts)[a-z0-9_-]*[[:space:]]*=/ {
            if ($0 ~ /version[[:space:]]*=[[:space:]]*"[^"]*"/) {
                sub(/version[[:space:]]*=[[:space:]]*"[^"]*"/, "version = \"" ver "\"")
                bumped++
            } else if ($0 ~ /=[[:space:]]*"[^"]*"/) {
                sub(/=[[:space:]]*"[^"]*"/, "= \"" ver "\"")
                bumped++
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
    local tmp
    tmp=$(mktemp -d "${work_base}/pv-cookbook-verify.XXXXXX")
    SCRATCH+=("$tmp")

    # 1. Happy path: direct, inline-table, and [dependencies.*] table forms all bump.
    cat > "$tmp/Cargo.toml" <<'EOF'
[package]
name = "pv-cookbook"
version = "0.1.0"

[dependencies]
provable-contracts = "0.4.0"
aprender-contracts = { version = "0.78.0", features = ["cli"] }

[dependencies.aprender-contracts-macros]
version = "0.78.0"
EOF
    local cnt
    cnt=$(bump_cargo_toml "0.79.0" "$tmp/Cargo.toml")
    [ "$cnt" -eq 3 ] || die "verify: expected 3 bumps, got $cnt"
    grep -Fq 'provable-contracts = "0.79.0"' "$tmp/Cargo.toml" || die "verify: direct pin not bumped"
    grep -Fq 'aprender-contracts = { version = "0.79.0"' "$tmp/Cargo.toml" || die "verify: inline pin not bumped"
    grep -Fq 'version = "0.79.0"' "$tmp/Cargo.toml" || die "verify: table pin not bumped"

    # 2. Negative control: invalid semver refused.
    if valid_semver "not-a-semver"; then
        die "verify: invalid semver accepted"
    fi

    # 3. Negative control: zero-pin manifest reports 0 bumps (anti-vacuity).
    cat > "$tmp/empty.toml" <<'EOF'
[package]
name = "unrelated"
version = "0.1.0"
EOF
    cnt=$(bump_cargo_toml "0.79.0" "$tmp/empty.toml")
    [ "$cnt" -eq 0 ] || die "verify: expected 0 bumps on unrelated Cargo.toml, got $cnt"

    printf 'sync_pv_cookbook --verify-sync: PASS (3/3)\n'
    exit 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync) verify_sync ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --repo) [ $# -ge 2 ] || die "--repo needs value"; REPO="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s <version> [--dry-run] [--non-blocking] [--repo owner/name] | --verify-sync\n' "$0"
            exit 0
            ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$VERSION" ] || die "unexpected arg: $1"; VERSION="$1"; shift ;;
    esac
done

[ -n "$VERSION" ] || die "missing target version (e.g. 0.79.0)"
valid_semver "$VERSION" || die "invalid semver: '$VERSION'"

GH_BIN="${GH:-$(command -v gh || true)}"
[ -n "$GH_BIN" ] || die "gh CLI not found in PATH"

WORK_BASE="${TMPDIR:-/mnt/nvme-raid0/tmp}"
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-pv-cookbook-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")
TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"

git clone --depth=50 "https://github.com/${REPO}.git" "$WORK/repo" --quiet
cd "$WORK/repo"

BUMPED=$(bump_cargo_toml "$VERSION" "$WORK/repo/Cargo.toml")
[ "$BUMPED" -ge 1 ] || die "anti-vacuity: bumped 0 provable/aprender-contracts pins in $REPO"
printf 'sync_pv_cookbook: bumped %s pin(s) to %s\n' "$BUMPED" "$VERSION"

if git diff --quiet -- Cargo.toml; then
    printf 'PV_COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s repo=%s\n' "$VERSION" "$REPO"
    exit 0
fi

BRANCH="chore/sync-pv-${VERSION}"
git checkout -b "$BRANCH" --quiet

check_rc=0
CARGO_TARGET_DIR="$TARGET_DIR" cargo update --quiet 2>"$WORK/check.log" || check_rc=$?
if [ "$check_rc" -eq 0 ]; then
    CARGO_TARGET_DIR="$TARGET_DIR" cargo check --examples --tests --quiet >>"$WORK/check.log" 2>&1 || check_rc=$?
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'PV_COOKBOOK_SYNC_STATUS=DRY_RUN version=%s bumped=%s check_rc=%s\n' "$VERSION" "$BUMPED" "$check_rc"
    [ "$check_rc" -eq 0 ] || tail -n 20 "$WORK/check.log" >&2
    exit "$check_rc"
fi

git add Cargo.toml Cargo.lock 2>/dev/null || git add Cargo.toml
TITLE="chore(deps): sync provable-contracts/aprender-contracts to ${VERSION}"
STATUS_TAG="PASS"
BODY="Automated post-publish sync after aprender v${VERSION} crates.io SMOKE_RESULT PASS.
- Bumped ${BUMPED} contract crate pin(s) in \`Cargo.toml\` and regenerated \`Cargo.lock\`.
- \`cargo check --examples --tests\`: PASS."

if [ "$check_rc" -ne 0 ]; then
    TITLE="[needs-fix] ${TITLE}"
    STATUS_TAG="NEEDS_FIX"
    ERR_TAIL=$(tail -n 25 "$WORK/check.log")
    BODY="Automated post-publish sync after aprender v${VERSION} crates.io SMOKE_RESULT PASS.
- Bumped ${BUMPED} contract crate pin(s) in \`Cargo.toml\` and regenerated \`Cargo.lock\`.
- \`cargo check --examples --tests\`: FAILED (rc=${check_rc}):
\`\`\`
${ERR_TAIL}
\`\`\`"
fi

git commit -m "$TITLE" --quiet
git push -u origin "$BRANCH" --quiet
PR_URL=$("$GH_BIN" pr create --repo "$REPO" --head "$BRANCH" --base main --title "$TITLE" --body "$BODY")
printf 'PV_COOKBOOK_SYNC_STATUS=%s version=%s bumped=%s pr=%s\n' "$STATUS_TAG" "$VERSION" "$BUMPED" "$PR_URL"
