#!/usr/bin/env bash
#
# bump-version.sh — bump the release version across EVERY workspace, including
# the one a workspace-wide version edit cannot reach.
#
# WHY THIS EXISTS (aprender#2559)
# -------------------------------
# The release bump was `cargo set-version --workspace <v>` plus a written-down
# reminder that three more files have to ride in the same commit. `--workspace`
# means "every member of THIS workspace"; `crates/facades/` is `exclude`d from
# the root, so cargo does not see it and does not warn about it. The three files
# it cannot touch are:
#
#   crates/facades/provable-contracts/Cargo.toml         upstream version pin
#   crates/facades/provable-contracts-macros/Cargo.toml  upstream version pin
#   crates/facades/Cargo.lock                            resolved versions
#
# Omitting them does not fail quietly — it fails LOUDLY and in the worst place:
# the bump commit reds its own CI, because check_facade_compat.sh rows R3 and R5
# compare those exact files against the workspace version. A reminder in prose is
# not a mechanism; this script is, and the existing R3/R5 rows stay as the
# backstop that catches a hand-edited bump that skipped it.
#
# WHAT IS DELIBERATELY *NOT* BUMPED
# ---------------------------------
# `crates/facades/Cargo.toml`'s own `[workspace.package] version` (0.4.0). The
# facade crate NAMES version independently of the aprender version line, and
# that independence is deliberate and documented (aprender#2546): 0.3.1 -> 0.4.0
# signals "something changed" without claiming a 0.63.0 history these names do
# not have. This script asserts that value is unchanged after it runs, so a
# future edit cannot quietly couple the two lines.
#
# What DOES track the aprender version is the facades' `upstream = { version =
# "..." }` requirement — the version of `aprender-contracts*` a PUBLISHED facade
# resolves from the registry. Two different version lines in the same directory,
# which is exactly why this is scripted rather than remembered.
#
#   bash scripts/bump-version.sh 0.64.0
#   bash scripts/bump-version.sh --check          # are all workspaces consistent NOW?
#   bash scripts/bump-version.sh --self-test      # case table
#
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The facade manifests whose `upstream` pin tracks the aprender version. Derived,
# not listed: a fourth facade added later is picked up without editing this file,
# and the signpost facade (no `upstream` line at all) is skipped by the same rule
# that makes it publishable at any point in the cascade.
facade_pinned_manifests() {  # root
    local f
    for f in "$1"/crates/facades/*/Cargo.toml; do
        [ -f "$f" ] || continue
        grep -q '^upstream *=.*version *= *"' "$f" && printf '%s\n' "$f"
    done
    return 0
}

facade_pin() {  # manifest
    sed -n 's/^upstream *=.*version *= *"\([^"]*\)".*/\1/p' "$1" | head -1
}

# The facades' own package version — the one that must NOT move.
facade_own_version() {  # root
    sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$1/crates/facades/Cargo.toml" | head -1
}

root_version() {  # root
    grep -E '^version = "' "$1/Cargo.toml" | head -1 | sed 's/.*"\(.*\)".*/\1/'
}

# facade_upstream_version <root> <manifest> - the version the facade's `upstream`
# path crate actually carries. A crate on `version.workspace = true` (or with no
# literal version) carries the root workspace version. #4587: the scoped pv set
# (aprender-contracts{,-macros} 0.69.4) moves ahead of the 0.69.3 workspace, and a
# facade pin must name the crate it re-exports, not the workspace it sits beside.
facade_upstream_version() {  # root manifest
    local rel dir v
    rel="$(sed -n 's/^upstream *=.*path *= *"\([^"]*\)".*/\1/p' "$2" | head -1)"
    [ -n "$rel" ] || { root_version "$1"; return 0; }
    dir="$(dirname "$2")/$rel"
    [ -f "$dir/Cargo.toml" ] || { printf 'MISSING:%s\n' "$dir/Cargo.toml"; return 0; }
    v="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$dir/Cargo.toml" | head -1)"
    if [ -n "$v" ]; then printf '%s\n' "$v"; else root_version "$1"; fi
}

# check_facade_pins <root> - every pinned facade names its upstream crate's version.
check_facade_pins() {  # root
    local f got want rc=0
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        got="$(facade_pin "$f")"
        want="$(facade_upstream_version "$1" "$f")"
        if [ -n "$got" ] && [ "$got" = "$want" ]; then
            printf 'ok    %s upstream pin %s\n' "${f#"$1"/}" "$got"
        else
            printf 'FAIL  %s upstream pin %s, the crate it re-exports is %s\n' \
                "${f#"$1"/}" "$got" "$want"
            rc=1
        fi
    done < <(facade_pinned_manifests "$1")
    return "$rc"
}

# Rewrite every `upstream = { ..., version = "X", ... }` pin to $2. Anchored at
# line start and scoped to the version field so it cannot touch the `path`, the
# `package` rename, or any other key on the line.
set_facade_pins() {  # root new_version
    local f n=0
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        sed -i -E "s|^(upstream *=.*version *= *\")[^\"]*(\".*)$|\1$2\2|" "$f"
        n=$((n + 1))
    done < <(facade_pinned_manifests "$1")
    printf '%s\n' "$n"
}

# KZ-001/PMAT-6729: `cargo set-version` is a cargo-edit subcommand, not cargo; the release runner has
# no cargo-edit, so the bump died with "is cargo-edit installed?" (Release Rehearsal 42478090078).
# Edit the version with sed instead: no third-party dependency. Touches only (a) a bare
# `version = "OLD"` line (workspace.package / package) and (b) the `version = "OLD"` field of an
# intra-repo `path =` dependency line, in the root manifest and crates/*/Cargo.toml. crates/facades
# is a separate workspace with its own version line (#2546) and is never visited here.
set_workspace_version() {  # root new_version
    local old mm f n=0
    old="$(root_version "$1")"
    [ -n "$old" ] || return 1
    mm="${old%.*}"; mm="${mm//./\\.}"   # 0.72.4 -> 0\.72: a short path-dep requirement (row 19b)
    for f in "$1/Cargo.toml" "$1"/crates/*/Cargo.toml; do
        [ -f "$f" ] || continue
        case "$f" in */crates/facades/Cargo.toml) continue ;; esac
        sed -i -E \
            -e "s|^(version *= *\")$old(\")|\1$2\2|" \
            -e "/path *= *\"/ s|(version *= *\")$old(\")|\1$2\2|" \
            -e "/path *= *\"/ s|(version *= *\")$mm(\")|\1$2\2|" "$f"
        n=$((n + 1))
    done
    # #7829: crate README install pins at the old exact version move too, in both forms:
    # `aprender-x = { version = "OLD", ... }` and bare `aprender-x = "OLD"`. A short X.Y pin moves to
    # the new X.Y whatever it said before, but only for a published crate of this repo.
    local oldre="${old//./\\.}" short="${2%.*}" re
    re="$(short_pin_re "$1")" || re=""
    for f in "$1"/crates/*/README.md; do
        [ -f "$f" ] || continue
        sed -i -E \
            -e "s|^(aprender[a-z0-9-]* = \{ version = \")$oldre(\")|\1$2\2|" \
            -e "s|^(aprender[a-z0-9-]* = \")$oldre(\")|\1$2\2|" "$f"
        [ -z "$re" ] || sed -i -E "s#$re#\1$short\"#" "$f"
    done
    [ "$n" -ge 1 ]
}

# short_pin_re <root> - matches a README dependency line that pins a published crate of this repo
# to a short X.Y version. Group 1 is everything before the number. Fails when no crate is found.
short_pin_re() {  # root
    local f names
    names="$(for f in "$1/Cargo.toml" "$1"/crates/*/Cargo.toml; do
        [ -f "$f" ] || continue
        awk -F'"' '/^\[/ { p = ($0 == "[package]") } p && /^name *=/ { n = $2 }
            p && /^publish *= *(false|\[\])/ { no = 1 } END { if (n != "" && !no) print n }' "$f"
    done | paste -sd'|' -)"
    [ -n "$names" ] || return 1
    printf '^((%s) *= *(\\{[^}]*version *= *)?")[0-9]+\\.[0-9]+"' "$names"
}

# check_readme_short_pins <root> - every such pin in crates/*/README.md names the current X.Y.
check_readme_short_pins() {  # root
    local re want stale
    want="$(root_version "$1")"; want="${want%.*}"
    re="$(short_pin_re "$1")" || { printf 'FAIL  no published crate found in %s (nothing to check)\n' "$1"; return 1; }
    stale="$(grep -HnE "$re" "$1"/crates/*/README.md \
        | grep -vE ":[0-9]+:[a-z0-9-]+ *= *(\{[^}]*version *= *)?\"${want//./\\.}\"")"
    if [ -z "$stale" ]; then
        printf 'ok    crate README short version pins name %s\n' "$want"
        return 0
    fi
    printf 'FAIL  crate README short version pins do not name %s:\n' "$want"
    printf '%s\n' "${stale//"$1"\//}" | sed 's/^/        /'
    return 1
}

# ---------------------------------------------------------------------------
# #6270: roadmap PRs add only entries/*.yaml, so docs/roadmaps/roadmap.yaml lags them until a bump PR
# regenerates it. The regeneration is part of the bump, not left to whoever remembers.
regen_roadmap() { ( cd "$1" && make roadmap-aggregate ); }

# #6719: mktemp -d honours TMPDIR, so a CI job with TMPDIR outside /tmp made the self-test print
# "bad tmp" and dequeued a PR. A scratch dir is under /tmp, /var/folders, or "${TMPDIR:-/tmp}" and
# nowhere else; a TMPDIR of "" or "/" falls back to /tmp so it cannot widen the set to every path.
scratch_ok() {  # path
    local base="${TMPDIR:-/tmp}"
    base="${base%/}"
    [ -n "$base" ] || base=/tmp
    case "$1" in /tmp/*|/var/folders/*|"$base"/*) return 0 ;; *) return 1 ;; esac
}

if [ "${1:-}" = "--scratch-ok" ]; then scratch_ok "${2:-}"; exit; fi

if [ "${1:-}" = "--self-test" ]; then
    fails=0
    TD="$(mktemp -d)" || exit 1
    scratch_ok "$TD" || { printf 'bad tmp\n'; exit 1; }
    trap 'rm -rf "${TD:?}"' EXIT

    mkdir -p "$TD/crates/facades/reexport" "$TD/crates/facades/signpost"
    printf '[workspace]\n[workspace.package]\nversion = "0.4.0"\n' \
        > "$TD/crates/facades/Cargo.toml"
    printf '[dependencies]\nupstream = { path = "../../up", version = "0.63.0", package = "up" }\n' \
        > "$TD/crates/facades/reexport/Cargo.toml"
    printf '[package]\nname = "signpost"\n# NO [dependencies].\n' \
        > "$TD/crates/facades/signpost/Cargo.toml"

    # Row 1: the pinned facade is rewritten.
    n="$(set_facade_pins "$TD" 0.64.0)"
    if [ "$(facade_pin "$TD/crates/facades/reexport/Cargo.toml")" = "0.64.0" ]; then
        printf 'ok    row 1 a re-export facade pin is bumped\n'
    else
        printf 'FAIL  row 1 pin not bumped\n'; fails=1
    fi

    # Row 2: exactly one manifest was eligible. Without this, row 1 passes even
    # if the rewrite sprayed every file in the tree.
    if [ "$n" = "1" ]; then
        printf 'ok    row 2 exactly the 1 pinned manifest was rewritten (signpost skipped)\n'
    else
        printf 'FAIL  row 2 rewrote %s manifest(s), expected 1\n' "$n"; fails=1
    fi

    # Row 3: THE INDEPENDENCE. The facades' own version must be untouched. This
    # is the row that stops a future "simplification" from coupling the two
    # version lines (#2546).
    if [ "$(facade_own_version "$TD")" = "0.4.0" ]; then
        printf 'ok    row 3 crates/facades/Cargo.toml version = 0.4.0 is UNTOUCHED\n'
    else
        printf 'FAIL  row 3 the facades own version moved to %s -- #2546 says it must not\n' \
            "$(facade_own_version "$TD")"; fails=1
    fi

    # Row 4: the signpost facade, which has no upstream at all, is left alone
    # rather than acquiring a pin.
    if ! grep -q 'upstream' "$TD/crates/facades/signpost/Cargo.toml"; then
        printf 'ok    row 4 the signpost facade did not acquire an upstream pin\n'
    else
        printf 'FAIL  row 4 an upstream pin appeared in the signpost facade\n'; fails=1
    fi

    # Row 5: the rewrite preserves the rest of the dependency line. A pin that
    # bumps the version but eats `path` or `package` breaks the build in a way
    # the version check would still call correct.
    if grep -q 'path = "../../up"' "$TD/crates/facades/reexport/Cargo.toml" \
       && grep -q 'package = "up"' "$TD/crates/facades/reexport/Cargo.toml"; then
        printf 'ok    row 5 path and package survive the rewrite\n'
    else
        printf 'FAIL  row 5 the rewrite damaged the dependency line:\n'
        sed 's/^/        /' "$TD/crates/facades/reexport/Cargo.toml"; fails=1
    fi

    # Row 6: idempotence. A bump re-run must be a no-op, not a corruption.
    before="$(cat "$TD/crates/facades/reexport/Cargo.toml")"
    set_facade_pins "$TD" 0.64.0 >/dev/null
    if [ "$before" = "$(cat "$TD/crates/facades/reexport/Cargo.toml")" ]; then
        printf 'ok    row 6 re-running the same bump is a no-op\n'
    else
        printf 'FAIL  row 6 re-running the bump changed the file again\n'; fails=1
    fi

    # Rows 7-10: --check compares a pin with the crate it RE-EXPORTS (#4587).
    mkdir -p "$TD/crates/up"   # ../../up from crates/facades/reexport
    printf '[workspace.package]\nversion = "0.64.0"\n' > "$TD/Cargo.toml"
    printf '[package]\nname = "up"\nversion = "0.64.1"\n' > "$TD/crates/up/Cargo.toml"
    set_facade_pins "$TD" 0.64.1 >/dev/null
    if check_facade_pins "$TD" >/dev/null; then
        printf 'ok    row 7 pin 0.64.1 == upstream crate 0.64.1 (workspace 0.64.0) passes\n'
    else printf 'FAIL  row 7 a pin equal to its upstream crate was refused\n'; fails=1; fi
    set_facade_pins "$TD" 0.64.0 >/dev/null
    if check_facade_pins "$TD" >/dev/null; then
        printf 'FAIL  row 8 pin 0.64.0 vs upstream crate 0.64.1 was ACCEPTED\n'; fails=1
    else printf 'ok    row 8 pin 0.64.0 == workspace but != upstream crate 0.64.1 is RED\n'; fi
    printf '[package]\nname = "up"\nversion.workspace = true\n' > "$TD/crates/up/Cargo.toml"
    if check_facade_pins "$TD" >/dev/null; then
        printf 'ok    row 9 upstream on version.workspace = true: pin 0.64.0 == workspace passes\n'
    else printf 'FAIL  row 9 a workspace-versioned upstream pinned at the workspace was refused\n'; fails=1; fi
    set_facade_pins "$TD" 0.64.1 >/dev/null
    if check_facade_pins "$TD" >/dev/null; then
        printf 'FAIL  row 10 pin 0.64.1 vs a workspace-versioned upstream (0.64.0) was ACCEPTED\n'; fails=1
    else printf 'ok    row 10 pin 0.64.1 vs a workspace-versioned upstream (0.64.0) is RED\n'; fi

    # Rows 11-13: the bump regenerates roadmap.yaml from entries/ (#6270).
    mkdir -p "$TD/rg-ok" "$TD/rg-bad"
    printf 'roadmap-aggregate:\n\t@echo regenerated > regen.marker\n' > "$TD/rg-ok/Makefile"
    printf 'roadmap-aggregate:\n\t@echo ran > ran.marker\n\t@exit 3\n' > "$TD/rg-bad/Makefile"
    if regen_roadmap "$TD/rg-ok" >/dev/null 2>&1 && [ -f "$TD/rg-ok/regen.marker" ]; then
        printf 'ok    row 11 regen_roadmap runs the roadmap-aggregate target\n'
    else printf 'FAIL  row 11 regen_roadmap did not run the target\n'; fails=1; fi
    if regen_roadmap "$TD/rg-bad" >/dev/null 2>&1 || [ ! -f "$TD/rg-bad/ran.marker" ]; then
        printf 'FAIL  row 12 a failing roadmap-aggregate was reported as success (or never ran)\n'; fails=1
    else printf 'ok    row 12 a failing roadmap-aggregate fails the bump\n'; fi
    call_ln=$(grep -n '^regen_roadmap "\$REPO_ROOT" ||' "$0" | head -1 | cut -d: -f1)
    list_ln=$(grep -n "^printf -- .*MUST ride" "$0" | head -1 | cut -d: -f1)
    if [ -n "$call_ln" ] && [ -n "$list_ln" ] && [ "$call_ln" -lt "$list_ln" ]; then
        printf 'ok    row 13 the bump calls regen_roadmap before it lists the files that must ride\n'
    else printf 'FAIL  row 13 regen_roadmap is not called before the ride list (call=%s list=%s)\n' "${call_ln:-none}" "${list_ln:-none}"; fails=1; fi

    # Rows 14-15 pin the call site's text, so deleting the `exit 1`, softening `|| {` to `|| true`, or
    # dropping roadmap.yaml from the ride list turns the self-test red (MT-2).
    if [ -n "$call_ln" ] && [ "$(sed -n "${call_ln}p" "$0")" = 'regen_roadmap "$REPO_ROOT" || {' ] \
        && [ "$(sed -n "$((call_ln + 2))p" "$0")" = '    exit 1' ] && [ "$(sed -n "$((call_ln + 3))p" "$0")" = '}' ]; then
        printf 'ok    row 14 a failed regeneration exits 1 (no `|| true`, `exit 1` present)\n'
    else printf 'FAIL  row 14 the regen_roadmap call no longer fails the bump on error\n'; fails=1; fi
    if [ -n "$list_ln" ] && [[ "$(sed -n "$((list_ln + 1))p" "$0")" == *'git status --porcelain -- crates/facades docs/roadmaps/roadmap.yaml'* ]]; then
        printf 'ok    row 15 docs/roadmaps/roadmap.yaml is on the must-ride list\n'
    else printf 'FAIL  row 15 docs/roadmaps/roadmap.yaml is not on the must-ride list\n'; fails=1; fi

    # Rows 16-17: a stray edit that unbalances the script, or drops the success line, is red.
    if bash -n "$0" 2>/dev/null; then printf 'ok    row 16 the script parses (bash -n)\n'
    else printf 'FAIL  row 16 the script does not parse\n'; fails=1; fi
    if grep -q "^printf 'regenerated docs/roadmaps/roadmap.yaml from entries/" "$0"; then
        printf 'ok    row 17 the bump reports the regeneration\n'
    else printf 'FAIL  row 17 the bump no longer reports the regeneration\n'; fails=1; fi

    # Rows 18-22: the workspace version is edited WITHOUT cargo-edit (the release runner has none).
    mkdir -p "$TD/sv/crates/m1" "$TD/sv/crates/facades"
    printf '[workspace.package]\nversion = "0.64.0"\n[workspace.dependencies]\nm1 = { path = "crates/m1", version = "0.64.0" }\nserde = { version = "0.64.0" }\n' > "$TD/sv/Cargo.toml"
    printf '[package]\nname = "m1"\nversion = "0.64.0"\n[dependencies]\nm1x = { version = "0.64.0", path = "../m1x", package = "m1x" }\nthird = "0.64.0"\nm1y = { path = "../m1y", version = "0.64" }\nregy = { version = "0.64" }\n' > "$TD/sv/crates/m1/Cargo.toml"
    printf '[workspace.package]\nversion = "0.64.0"\n' > "$TD/sv/crates/facades/Cargo.toml"
    set_workspace_version "$TD/sv" 0.65.0 >/dev/null 2>&1
    if grep -q '^version = "0.65.0"' "$TD/sv/Cargo.toml" && grep -q '^version = "0.65.0"' "$TD/sv/crates/m1/Cargo.toml"; then
        printf 'ok    row 18 workspace.package and member package versions are bumped\n'
    else printf 'FAIL  row 18 a package version was not bumped\n'; fails=1; fi
    if grep -q 'path = "crates/m1", version = "0.65.0"' "$TD/sv/Cargo.toml" \
       && grep -q 'version = "0.65.0", path = "../m1x", package = "m1x"' "$TD/sv/crates/m1/Cargo.toml"; then
        printf 'ok    row 19 path-dependency version fields are bumped in both key orders\n'
    else printf 'FAIL  row 19 a path-dependency version was not bumped\n'; fails=1; fi
    # Row 19b (APR-RELEASE-TRAIN T5): #6412 wrote apr-format = { path, version = "0.72" } into aprender-core. ^0.72
    # matches every 0.72.z, so patch bumps worked, but 0.73.0 and 0.74.0-dev both failed `cargo update`.
    if grep -q 'm1y = { path = "../m1y", version = "0.65.0" }' "$TD/sv/crates/m1/Cargo.toml" \
       && grep -q 'regy = { version = "0.64" }' "$TD/sv/crates/m1/Cargo.toml"; then
        printf 'ok    row 19b a short X.Y path-dependency requirement moves to the full new version; a registry one stays\n'
    else printf 'FAIL  row 19b a short X.Y path-dependency requirement was not moved (minor bump breaks cargo update)\n'; fails=1; fi
    if grep -q 'serde = { version = "0.64.0" }' "$TD/sv/Cargo.toml" && grep -q 'third = "0.64.0"' "$TD/sv/crates/m1/Cargo.toml"; then
        printf 'ok    row 20 a registry dependency that happens to share the number is untouched\n'
    else printf 'FAIL  row 20 a non-path dependency was rewritten\n'; fails=1; fi
    if [ "$(facade_own_version "$TD/sv")" = "0.64.0" ]; then
        printf 'ok    row 21 crates/facades own version is untouched by the workspace bump\n'
    else printf 'FAIL  row 21 crates/facades own version moved\n'; fails=1; fi
    # Row 22: no executable `cargo set-version` call remains (comments and printf text excluded).
    if ! grep -qE '^[[:space:]]*(if ! )?cargo set-version' "$0"; then
        printf 'ok    row 22 the bump does not invoke cargo set-version (cargo-edit)\n'
    else printf 'FAIL  row 22 the bump still invokes cargo set-version\n'; fails=1; fi
    # Rows 23-25 (APR-RELEASE-TRAIN T3): the 0.73.0 release bump on a fixture workspace, re-run idempotent, offline.
    mkdir -p "$TD/t3/crates/m1"
    printf '[workspace.package]\nversion = "0.72.4"\n[workspace.dependencies]\nm1 = { path = "crates/m1", version = "0.72.4" }\n' > "$TD/t3/Cargo.toml"
    printf '[package]\nname = "m1"\nversion = "0.72.4"\n' > "$TD/t3/crates/m1/Cargo.toml"
    set_workspace_version "$TD/t3" 0.73.0 >/dev/null 2>&1
    if [ "$(root_version "$TD/t3")" = 0.73.0 ] && grep -q 'path = "crates/m1", version = "0.73.0"' "$TD/t3/Cargo.toml" \
       && grep -q '^version = "0.73.0"' "$TD/t3/crates/m1/Cargo.toml"; then
        printf 'ok    row 23 0.72.4 -> 0.73.0 bumps the workspace, the member and the path pin\n'
    else printf 'FAIL  row 23 the 0.73.0 bump missed a version field\n'; fails=1; fi
    t3a="$(cat "$TD/t3/Cargo.toml" "$TD/t3/crates/m1/Cargo.toml")"
    set_workspace_version "$TD/t3" 0.73.0 >/dev/null 2>&1
    if [ "$t3a" = "$(cat "$TD/t3/Cargo.toml" "$TD/t3/crates/m1/Cargo.toml")" ]; then
        printf 'ok    row 24 re-running the 0.73.0 bump is byte-identical\n'
    else printf 'FAIL  row 24 re-running the 0.73.0 bump changed the files\n'; fails=1; fi
    if grep -qE '^if ! \( cd "\$REPO_ROOT" && cargo update --workspace --offline \)' "$0"; then
        printf 'ok    row 25 the lockfile refresh is offline (no fetch, no tool install at release time)\n'
    else printf 'FAIL  row 25 the lockfile refresh is not cargo update --workspace --offline\n'; fails=1; fi
    # Row 26 (#7829): a crate README install pin at the old version moves with the bump; other lines do not.
    mkdir -p "$TD/t4/crates/m2"
    printf '[workspace.package]\nversion = "0.72.4"\n' > "$TD/t4/Cargo.toml"
    printf '[package]\nname = "m2"\nversion = "0.72.4"\n' > "$TD/t4/crates/m2/Cargo.toml"
    printf 'aprender-m2 = { version = "0.72.4", features = ["gpu"] }\nserde = { version = "0.72.4" }\naprender-m3 = { version = "0.71", features = ["gpu"] }\n' > "$TD/t4/crates/m2/README.md"
    set_workspace_version "$TD/t4" 0.73.0 >/dev/null 2>&1
    if grep -qx 'aprender-m2 = { version = "0.73.0", features = \["gpu"\] }' "$TD/t4/crates/m2/README.md" \
       && grep -qx 'serde = { version = "0.72.4" }' "$TD/t4/crates/m2/README.md" \
       && grep -qx 'aprender-m3 = { version = "0.71", features = \["gpu"\] }' "$TD/t4/crates/m2/README.md"; then
        printf 'ok    row 26 a README install pin at the old version moves with the bump; other lines stay\n'
    else printf 'FAIL  row 26 the README install pin did not follow the bump\n'; fails=1; fi
    # Row 27 (#7829): the bare-form install pin `aprender-x = "OLD"` moves too; a short X.Y pin does not.
    # Its own fixture: row 26 already moved t4 to 0.73.0, so reusing it would bump from the wrong version.
    mkdir -p "$TD/t5/crates/m2"
    printf '[workspace.package]\nversion = "0.72.4"\n' > "$TD/t5/Cargo.toml"
    printf '[package]\nname = "m2"\nversion = "0.72.4"\n' > "$TD/t5/crates/m2/Cargo.toml"
    printf 'aprender-m4 = "0.72.4"\naprender-m5 = "0.71"\n' > "$TD/t5/crates/m2/README.md"
    set_workspace_version "$TD/t5" 0.73.0 >/dev/null 2>&1
    if grep -qx 'aprender-m4 = "0.73.0"' "$TD/t5/crates/m2/README.md" \
       && grep -qx 'aprender-m5 = "0.71"' "$TD/t5/crates/m2/README.md"; then
        printf 'ok    row 27 a bare-form README install pin at the old version moves; a short X.Y pin stays\n'
    else printf 'FAIL  row 27 the bare-form README install pin did not follow the bump\n'; fails=1; fi

    # Rows 28-32: a short X.Y pin of one of this repo's published crates follows the bump, and --check
    # reports a stale one. A foreign crate (even one named aprender-*) and an unpublished one are not touched.
    mkdir -p "$TD/t6/crates/m2" "$TD/t6/crates/m3"
    printf '[package]\nname = "aprender"\nversion = "0.72.4"\n' > "$TD/t6/Cargo.toml"
    printf '[package]\nname = "aprender-m2"\nversion = "0.72.4"\n' > "$TD/t6/crates/m2/Cargo.toml"
    printf '[package]\nname = "aprender-m3"\nversion = "0.72.4"\npublish = false\n' > "$TD/t6/crates/m3/Cargo.toml"
    printf 'aprender = "0.29"\naprender-m2 = "0.29"\naprender-m2 = { version = "0.71", features = ["gpu"] }\nserde = "0.29"\naprender-other = "0.29"\naprender-m3 = "0.29"\n' > "$TD/t6/crates/m2/README.md"
    if ! check_readme_short_pins "$TD/t6" > "$TD/t6.out" 2>&1 && grep -q 'README.md:2:aprender-m2 = "0.29"' "$TD/t6.out"; then
        printf 'ok    row 28 a stale short pin is RED and named\n'
    else printf 'FAIL  row 28 a stale short pin was not reported\n'; fails=1; fi
    set_workspace_version "$TD/t6" 0.73.0 >/dev/null 2>&1
    if grep -qx 'aprender = "0.73"' "$TD/t6/crates/m2/README.md" && grep -qx 'aprender-m2 = "0.73"' "$TD/t6/crates/m2/README.md" \
       && grep -qx 'aprender-m2 = { version = "0.73", features = \["gpu"\] }' "$TD/t6/crates/m2/README.md"; then
        printf 'ok    row 29 a stale short pin of an own crate is rewritten in the short form\n'
    else printf 'FAIL  row 29 a stale short pin was not rewritten\n'; fails=1; fi
    if [ "$(grep -cxE '(serde|aprender-other|aprender-m3) = "0\.29"' "$TD/t6/crates/m2/README.md")" = 3 ]; then
        printf 'ok    row 30 foreign and unpublished short pins are left alone\n'
    else printf 'FAIL  row 30 a foreign or unpublished short pin was rewritten\n'; fails=1; fi
    if check_readme_short_pins "$TD/t6" >/dev/null 2>&1; then
        printf 'ok    row 31 the short-pin check is green after the bump\n'
    else printf 'FAIL  row 31 the short-pin check is still red after the bump\n'; fails=1; fi
    if grep -qx '    check_readme_short_pins "\$REPO_ROOT" || rc=1' "$0"; then
        printf 'ok    row 32 --check runs the short-pin check\n'
    else printf 'FAIL  row 32 --check does not run the short-pin check\n'; fails=1; fi

    [ "$fails" -eq 0 ] || { printf '\nSELF-TEST FAILED\n'; exit 1; }
    printf '\nSELF-TEST PASSED (32/32)\n'
    exit 0
fi

# ---------------------------------------------------------------------------
if [ "${1:-}" = "--check" ]; then
    WS="$(root_version "$REPO_ROOT")"
    printf '=== version consistency across workspaces ===\n'
    printf 'root workspace:            %s\n' "$WS"
    printf 'crates/facades own version: %s  (INDEPENDENT by design, #2546)\n' \
        "$(facade_own_version "$REPO_ROOT")"
    rc=0
    check_facade_pins "$REPO_ROOT" || rc=1
    check_readme_short_pins "$REPO_ROOT" || rc=1
    if( cd "$REPO_ROOT/crates/facades" && cargo metadata --format-version 1 --locked ) >/dev/null 2>&1; then
        printf 'ok    crates/facades/Cargo.lock matches its manifests (--locked)\n'
    else
        printf 'FAIL  crates/facades/Cargo.lock is stale\n'; rc=1
    fi
    exit "$rc"
fi

NEW="${1:-}"
if ! grep -qE '^[0-9]+\.[0-9]+\.[0-9]+(-dev)?$' <<< "$NEW" ; then
    printf 'Usage: %s <x.y.z[-dev]> | --check | --self-test\n' "$0" >&2
    exit 2
fi

OLD_FACADE_OWN="$(facade_own_version "$REPO_ROOT")"
printf '=== bumping to %s ===\n' "$NEW"

printf -- '--- root workspace (version fields, no cargo-edit) ---\n'
if ! set_workspace_version "$REPO_ROOT" "$NEW"; then
    printf 'FAIL  could not rewrite the workspace version in %s/Cargo.toml\n' "$REPO_ROOT" >&2
    exit 1
fi
# Refresh the lockfile for the new member versions; offline, no resolution change.
upd_log="$(mktemp "${TMPDIR:-/tmp}/bump-cargo-update.XXXXXX")" || exit 1
if ! ( cd "$REPO_ROOT" && cargo update --workspace --offline ) >"$upd_log" 2>&1; then
    printf 'FAIL  could not refresh Cargo.lock for %s\n' "$NEW" >&2
    printf -- '--- last 15 lines of cargo output ---\n' >&2
    tail -n 15 "$upd_log" >&2
    printf -- '--- hint: --offline needs every dependency in the local registry; run with a populated CARGO_HOME ---\n' >&2
    rm -f "$upd_log"
    exit 1
fi
rm -f "$upd_log"

# THE PART --workspace CANNOT REACH.
printf -- '--- crates/facades (excluded from the root workspace) ---\n'
N="$(set_facade_pins "$REPO_ROOT" "$NEW")"
printf 'rewrote %s facade upstream pin(s)\n' "$N"
# Vacuity: zero rewrites means the pattern stopped matching, not that there is
# nothing to do. Silently bumping nothing is the exact failure being fixed.
if [ "${N:-0}" -lt 1 ]; then
    printf 'FAIL (vacuity): no facade upstream pin matched. The REWRITE is broken,\n' >&2
    printf '      not the tree -- crates/facades still needs bumping by hand.\n' >&2
    exit 1
fi

# Regenerate the second lockfile. `cargo metadata` resolves and writes it; no
# build, about a second. check_lockfile_current.sh resolves the ROOT workspace
# only and cannot see this file.
if ! ( cd "$REPO_ROOT/crates/facades" && cargo metadata --format-version 1 ) >/dev/null; then
    printf 'FAIL  could not regenerate crates/facades/Cargo.lock\n' >&2
    exit 1
fi
printf 'regenerated crates/facades/Cargo.lock\n'

# THE INDEPENDENCE ASSERTION. `cargo set-version --workspace` run from inside
# crates/facades would move this, and so would a plausible "fix" to the rewrite
# above. #2546 says it must not move.
NOW_FACADE_OWN="$(facade_own_version "$REPO_ROOT")"
if [ "$NOW_FACADE_OWN" != "$OLD_FACADE_OWN" ]; then
    printf 'FAIL  crates/facades/Cargo.toml version moved %s -> %s. The facade crate\n' \
        "$OLD_FACADE_OWN" "$NOW_FACADE_OWN" >&2
    printf '      NAMES version independently of the aprender line (#2546) -- these\n' >&2
    printf '      names have no %s history. Revert that file.\n' "$NEW" >&2
    exit 1
fi
printf 'crates/facades/Cargo.toml version left at %s (independent, #2546)\n' "$NOW_FACADE_OWN"

regen_roadmap "$REPO_ROOT" || {
    printf 'FAIL  make roadmap-aggregate failed; docs/roadmaps/roadmap.yaml would lag entries/\n' >&2
    exit 1
}
printf 'regenerated docs/roadmaps/roadmap.yaml from entries/\n'

printf -- '\n--- files that MUST ride in the bump commit ---\n'
( cd "$REPO_ROOT" && git status --porcelain -- crates/facades docs/roadmaps/roadmap.yaml ) | sed 's/^/  /'

printf -- '\n--- verifying ---\n'
exec bash "$REPO_ROOT/scripts/bump-version.sh" --check
