#!/usr/bin/env bash
# sync_apr_cookbook.sh — Sync paiml/apr-cookbook aprender-* pins to a published
# aprender crates.io version after SMOKE_RESULT PASS.
# Pure bash/awk (zero Python). Supports --verify-sync, --dry-run, --non-blocking.
set -euo pipefail

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() { printf 'sync_apr_cookbook: error: %s\n' "$*" >&2; exit 1; }

valid_semver() {
    grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([+-][0-9A-Za-z.-]+)?$' <<< "$1"
}

# Bumps all active aprender-* dependency pins in Cargo.toml to $1.
# Prints the number of bumped lines to stdout; refuses if 0 lines bumped (anti-vacuity).
bump_cargo_toml() {
    local target_ver="$1" cargo_toml="$2"
    [ -f "$cargo_toml" ] || die "missing Cargo.toml: $cargo_toml"
    local tmp_out="${cargo_toml}.sync.tmp" count_file="${cargo_toml}.sync.cnt"
    awk -v ver="$target_ver" -v cf="$count_file" '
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
        die "anti-vacuity: 0 aprender-* pins found in $cargo_toml"
    fi
    mv -- "$tmp_out" "$cargo_toml"
    printf '%s\n' "$bumped"
}

run_self_test() {
    local td
    td=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/sync-cookbook-st.XXXXXX")
    SCRATCH+=("$td")

    # 1. Valid mixed-form Cargo.toml (both direct aprender-* and package="aprender-*")
    cat > "$td/Cargo.toml" <<'EOF'
[package]
name = "apr-cookbook"
version = "0.1.0"

[dependencies]
# aprender-core = "0.76.1"
aprender = { version = "0.76.1", package = "aprender-core", features = ["format-compression"] }
aprender-compute = "0.76.1"
aprender-train = { version = "0.76.1", features = ["cuda"] }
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
    grep -Fq 'aprender-train = { version = "0.77.0", features = ["cuda"] }' "$td/Cargo.toml" || die "selftest: inline aprender-* pin not bumped"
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

    printf 'sync_apr_cookbook self-test: PASS (3/3)\n'
    exit 0
}

VERSION=""
DRY_RUN=0
NON_BLOCKING=0
REPO="paiml/apr-cookbook"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-sync) run_self_test ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-blocking) NON_BLOCKING=1; shift ;;
        --repo) REPO="${2:-}"; shift 2 ;;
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

WORK_BASE="${TMPDIR:-/mnt/nvme-raid0/tmp}"
mkdir -p "$WORK_BASE"
WORK=$(mktemp -d "${WORK_BASE}/sync-cookbook-${VERSION}.XXXXXX")
SCRATCH+=("$WORK")
TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"

git clone --depth=50 "https://github.com/${REPO}.git" "$WORK/repo" --quiet
cd "$WORK/repo"

BUMPED=$(bump_cargo_toml "$VERSION" "$WORK/repo/Cargo.toml")
printf 'sync_apr_cookbook: bumped %s aprender-* pin(s) to %s\n' "$BUMPED" "$VERSION"

if git diff --quiet -- Cargo.toml; then
    printf 'COOKBOOK_SYNC_STATUS=UP_TO_DATE version=%s repo=%s\n' "$VERSION" "$REPO"
    exit 0
fi

BRANCH="chore/sync-aprender-${VERSION}"
git checkout -b "$BRANCH" --quiet

check_rc=0
CARGO_TARGET_DIR="$TARGET_DIR" cargo update --quiet 2>"$WORK/check.log" || check_rc=$?
if [ "$check_rc" -eq 0 ]; then
    CARGO_TARGET_DIR="$TARGET_DIR" cargo check --examples --tests --quiet >>"$WORK/check.log" 2>&1 || check_rc=$?
fi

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
