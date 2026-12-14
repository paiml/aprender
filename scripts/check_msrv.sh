#!/usr/bin/env bash
# check_msrv.sh — verify workspace MSRV pins and buildability on declared MSRV.
# PMAT-MSRV-GATE-001 / KZN-MSRV (#2303, #8467).
# Usage: bash scripts/check_msrv.sh [--manifests-only | --self-test | --help]
set -euo pipefail
SCRATCH=()
trap 'rm -rf -- "${SCRATCH[@]}"' EXIT
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SELF_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

usage() {
    printf 'Usage: %s [--manifests-only | --self-test | --help]\n' "$(basename "$0")"
    printf '  --manifests-only  verify workspace Cargo.toml rust-version.workspace pins\n'
    printf '  --self-test       run synthetic manifest fixtures\n'
}

read_workspace_msrv() {
    awk '/^\[workspace\.package\][[:space:]]*(#.*)?$/{w=1;next} /^\[/{w=0} w && /^[[:space:]]*rust-version[[:space:]]*=/{sub(/#.*/,""); if(match($0,/[0-9]+\.[0-9]+(\.[0-9]+)?/)){print substr($0,RSTART,RLENGTH);exit}}' "$1"
}

list_workspace_members() {
    awk '/^\[workspace\][[:space:]]*(#.*)?$/{w=1;next} /^\[/{w=0;m=0} w && /^[[:space:]]*members[[:space:]]*=/{m=1} m{s=$0; sub(/#.*/,"",s); while(match(s,/["'\''][^"'\'']+["'\'']/)){print substr(s,RSTART+1,RLENGTH-2); s=substr(s,RSTART+RLENGTH)} if(index(s,"]")>0){m=0}}' "$1"
}

has_workspace_rust_version() {
    awk '/^\[package\][[:space:]]*(#.*)?$/{p=1;next} /^\[/ && !/^\[\[/{p=0} p{s=$0; sub(/#.*/,"",s); if(s~/^[[:space:]]*rust-version\.workspace[[:space:]]*=[[:space:]]*true([[:space:]]|$)/ || s~/^[[:space:]]*rust-version[[:space:]]*=[[:space:]]*\{[^}]*workspace[[:space:]]*=[[:space:]]*true[^}]*\}/){ok=1;exit}} END{exit(ok?0:1)}' "$1"
}

check_root_package_msrv() {
    awk -v msrv="$2" '/^\[package\][[:space:]]*(#.*)?$/{p=1;next} /^\[/ && !/^\[\[/{p=0} p{s=$0; sub(/#.*/,"",s); if(s~/^[[:space:]]*rust-version\.workspace[[:space:]]*=[[:space:]]*true([[:space:]]|$)/ || (s~/^[[:space:]]*rust-version[[:space:]]*=[[:space:]]*["'\'']/ && index(s,msrv)>0)){ok=1;exit}} END{exit(ok?0:1)}' "$1"
}

check_manifests() {
    local root="$1" root_toml msrv member manifest count=0 bad=0
    root_toml="${root}/Cargo.toml"
    [ -r "$root_toml" ] || { printf 'check_msrv: unreadable %s\n' "$root_toml" >&2; return 2; }
    msrv="$(read_workspace_msrv "$root_toml")"
    [ -n "$msrv" ] || { printf 'check_msrv: missing [workspace.package] rust-version in %s\n' "$root_toml" >&2; return 2; }
    while IFS= read -r member; do
        [ -n "$member" ] || continue
        count=$((count + 1))
        if [ "$member" = "." ]; then
            check_root_package_msrv "$root_toml" "$msrv" || { printf 'FAIL: root Cargo.toml [package] rust-version != %s\n' "$msrv" >&2; bad=1; }
            continue
        fi
        manifest="${root}/${member}/Cargo.toml"
        if [ ! -r "$manifest" ] || ! has_workspace_rust_version "$manifest"; then
            printf 'FAIL: %s/Cargo.toml must pin rust-version.workspace = true\n' "$member" >&2
            bad=1
        fi
    done < <(list_workspace_members "$root_toml")
    [ "$count" -gt 0 ] || { printf 'FAIL (vacuity): zero workspace members in %s\n' "$root_toml" >&2; return 1; }
    [ "$bad" -eq 0 ] || return 1
    printf '✓ %s workspace member manifests pin rust-version.workspace = true (MSRV %s)\n' "$count" "$msrv"
}

self_test() {
    local td pass=0 fail=0 rc=0 out="" help_out=""
    td="$(mktemp -d "${TMPDIR:-/tmp}/check-msrv-st.XXXXXX")"
    SCRATCH+=("$td")
    row() { if [ "$2" = "$3" ]; then pass=$((pass + 1)); printf '  ok    %s\n' "$1"; else fail=$((fail + 1)); printf '  FAIL  %s (got=%s want=%s)\n' "$1" "$2" "$3"; fi; }
    mkdir -p "$td/ok/crates/a" "$td/ok/crates/b" "$td/miss/crates/missing" "$td/lit/crates/stale" "$td/empty" "$td/nomsrv/crates/a"
    printf '[workspace]\nmembers = ["crates/a", "crates/b"]\n[workspace.package]\nrust-version = "1.91"\n' > "$td/ok/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\n' > "$td/ok/crates/a/Cargo.toml"
    printf '[package]\nname = "b"\nrust-version = { workspace = true }\n' > "$td/ok/crates/b/Cargo.toml"
    set +e; out="$(check_manifests "$td/ok" 2>&1)"; rc=$?; set -e
    row "valid workspace passes" "$rc" "0"

    printf '[workspace]\nmembers = [\n  # [[bin]] comment must not end members\n  "crates/missing",\n]\n[workspace.package]\nrust-version = "1.91"\n' > "$td/miss/Cargo.toml"
    printf '[package]\nname = "missing"\nedition = "2021"\n' > "$td/miss/crates/missing/Cargo.toml"
    set +e; out="$(check_manifests "$td/miss" 2>&1)"; rc=$?; set -e
    row "missing rust-version fails" "$rc" "1"
    grep -q 'crates/missing/Cargo.toml' <<< "$out" && row "missing diagnostic names crate" "ok" "ok" || row "missing diagnostic names crate" "no" "ok"

    printf '[workspace]\nmembers = ["crates/stale"]\n[workspace.package]\nrust-version = "1.91"\n' > "$td/lit/Cargo.toml"
    printf '[package]\nname = "stale"\nrust-version = "1.75"\n' > "$td/lit/crates/stale/Cargo.toml"
    set +e; out="$(check_manifests "$td/lit" 2>&1)"; rc=$?; set -e
    row "literal rust-version fails" "$rc" "1"
    grep -q 'crates/stale/Cargo.toml' <<< "$out" && row "literal diagnostic names crate" "ok" "ok" || row "literal diagnostic names crate" "no" "ok"

    printf '[workspace]\nmembers = []\n[workspace.package]\nrust-version = "1.91"\n' > "$td/empty/Cargo.toml"
    set +e; out="$(check_manifests "$td/empty" 2>&1)"; rc=$?; set -e
    row "vacuous workspace refused" "$rc" "1"

    printf '[workspace]\nmembers = ["crates/a"]\n[workspace.package]\nedition = "2021"\n' > "$td/nomsrv/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\n' > "$td/nomsrv/crates/a/Cargo.toml"
    set +e; out="$(check_manifests "$td/nomsrv" 2>&1)"; rc=$?; set -e
    row "missing workspace rust-version refused" "$rc" "2"

    help_out="$(bash "$SELF_PATH" --help 2>&1)"
    grep -q 'self-test' <<< "$help_out" && row "--help advertises --self-test" "ok" "ok" || row "--help advertises --self-test" "no" "ok"
    printf 'check_msrv self-test: %s passed, %s failed\n' "$pass" "$fail"
    [ "$fail" -eq 0 ]
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --self-test|--selftest) self_test; exit $? ;;
    --manifests-only) check_manifests "$REPO_ROOT"; exit $? ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac

cd "$REPO_ROOT"
check_manifests "$REPO_ROOT"
MSRV="$(read_workspace_msrv "Cargo.toml")"
echo "Declared MSRV (Cargo.toml rust-version): $MSRV"
toolchains="$(rustup toolchain list 2>/dev/null || true)"
if ! grep -q "^${MSRV}" <<< "$toolchains"; then
    echo "Installing rust ${MSRV} toolchain ..."
    rustup toolchain install "${MSRV}" --profile minimal --no-self-update
fi
log="$(mktemp "${TMPDIR:-/tmp}/check-msrv.XXXXXX")"
SCRATCH+=("$log")
echo "→ cargo +${MSRV} check --workspace"
set +e; cargo "+${MSRV}" check --workspace > "$log" 2>&1; rc=$?; set -e
cat "$log"
if [ "$rc" -eq 0 ]; then
    echo "✓ workspace builds on its declared MSRV ${MSRV}"
    exit 0
fi
if grep -q 'cargo-memcap: REFUSED' "$log"; then
    echo "not_measured (ENV): cargo check refused by host cargo-memcap; rerun on clean-room CI runner." >&2
    exit 2
fi
echo "✗ MSRV DRIFT: workspace does NOT build on declared rust-version ${MSRV}." >&2
echo "  Fix: bump rust-version in Cargo.toml to the true minimum, or pin the offending dependency." >&2
exit 1
