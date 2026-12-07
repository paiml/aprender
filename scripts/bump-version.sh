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
    # `aprender-x = { version = "OLD", ... }` and bare `aprender-x = "OLD"`. Short X.Y pins and
    # non-aprender dependencies are left alone.
    local oldre="${old//./\\.}"
    for f in "$1"/crates/*/README.md; do
        [ -f "$f" ] || continue
        sed -i -E \
            -e "s|^(aprender[a-z0-9-]* = \{ version = \")$oldre(\")|\1$2\2|" \
            -e "s|^(aprender[a-z0-9-]* = \")$oldre(\")|\1$2\2|" "$f"
    done
    [ "$n" -ge 1 ]
}

# ---------------------------------------------------------------------------
# #6270: roadmap PRs add only entries/*.yaml, so docs/roadmaps/roadmap.yaml lags them until a bump PR
# regenerates it. The regeneration is part of the bump, not left to whoever remembers.
regen_roadmap() { ( cd "$1" && make roadmap-aggregate ); }

# #8032: models_t1.sh (models-crux nightly -> Nightly Train `models` verdict lane) and promote_nightly.sh
# require evidence/crux/<V>/prompt-certification.json for every final X.Y.Z covered by ladder.release_policy.
# Keeping carry + verify inside bump-version.sh ensures direct bump PRs (not only prepare_bump.sh) cannot
# drop the certification and turn the nightly train NOT RELEASABLE.
crux_policy_covers() {  # root version -> 0 covered, 1 not covered, 2 unreadable
    local root="$1" v="$2"
    [ -r "$root/scripts/lib/release_policy.sh" ] && [ -r "$root/contracts/model-capability-ladder-v1.yaml" ] || return 2
    (
        RP_AWK_DIR="$root/scripts/lib"
        unset RP_APPLIES
        # shellcheck source=scripts/lib/release_policy.sh
        . "$root/scripts/lib/release_policy.sh" || exit 2
        t="$(mktemp)" || exit 2
        release_policy_ladder "$root/contracts/model-capability-ladder-v1.yaml" "$v" > "$t"
        r=$?
        lad="$(cat "$t")"
        rm -f -- "${t:?}"
        if [ -n "$lad" ] && [ "$lad" != "$root/contracts/model-capability-ladder-v1.yaml" ]; then
            case "$lad" in
                */ladder-policy.*.yaml)
                    if scratch_ok "$lad"; then
                        rm -f -- "${lad:?}"
                    else
                        exit 2
                    fi
                    ;;
                *)
                    exit 2
                    ;;
            esac
        fi
        [ "$r" -eq 0 ] || exit 2
        case "${RP_APPLIES-__UNSET__}" in
            1) exit 0 ;;
            0) exit 1 ;;
            *) exit 2 ;;
        esac
    )
}

check_crux_cert() {  # root version
    local root="$1" v="$2" prc cert inv want p got inv_want inv_got mpath mwant mgot mcount
    if [[ ! "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        printf 'ok    CRUX prompt certification not required for pre-release %s\n' "$v"
        return 0
    fi
    crux_policy_covers "$root" "$v"
    prc=$?
    if [ "$prc" -eq 1 ]; then
        printf 'ok    CRUX prompt certification not required (policy does not cover %s)\n' "$v"
        return 0
    elif [ "$prc" -ne 0 ]; then
        printf 'FAIL  cannot read standing release policy for %s\n' "$v"
        return 1
    fi
    cert="$root/evidence/crux/$v/prompt-certification.json"
    inv="$root/evidence/crux/$v/prompt-certification-inventory.json"
    if [ ! -s "$cert" ]; then
        printf 'FAIL  missing evidence/crux/%s/prompt-certification.json (breaks nightly models-crux lane)\n' "$v"
        return 1
    fi
    if [ ! -s "$inv" ] || ! jq -e 'type == "array" and length > 0' "$inv" >/dev/null 2>&1; then
        printf 'FAIL  missing or invalid evidence/crux/%s/prompt-certification-inventory.json\n' "$v"
        return 1
    fi
    want="$(jq -er .prompts_sha256 "$cert" 2>/dev/null)" || {
        printf 'FAIL  evidence/crux/%s/prompt-certification.json missing prompts_sha256\n' "$v"
        return 1
    }
    p="$(jq -er .prompts "$cert" 2>/dev/null)" || {
        printf 'FAIL  evidence/crux/%s/prompt-certification.json missing prompts path\n' "$v"
        return 1
    }
    case "$p" in
        /*|*..*)
            printf 'FAIL  certified prompts path %s escapes repository root\n' "$p"
            return 1
            ;;
        *) ;;
    esac
    if [ ! -r "$root/$p" ]; then
        printf 'FAIL  certified prompts file %s is unreadable\n' "$p"
        return 1
    fi
    got="$(sha256sum < "$root/$p" 2>/dev/null | cut -d' ' -f1)"
    if [ "$got" != "$want" ]; then
        printf 'FAIL  evidence/crux/%s/prompt-certification.json prompts_sha256 %s != %s (%s)\n' "$v" "$want" "${got:-unreadable}" "$p"
        return 1
    fi
    inv_want="$(jq -er .inventory_sha256 "$cert" 2>/dev/null)" || {
        printf 'FAIL  evidence/crux/%s/prompt-certification.json missing inventory_sha256\n' "$v"
        return 1
    }
    inv_got="$(sha256sum < "$inv" 2>/dev/null | cut -d' ' -f1)"
    if [ "$inv_got" != "$inv_want" ]; then
        printf 'FAIL  evidence/crux/%s/prompt-certification.json inventory_sha256 %s != %s\n' "$v" "$inv_want" "${inv_got:-unreadable}"
        return 1
    fi
    if ! jq -e '(.manifests | type == "object" and length > 0)' "$cert" >/dev/null 2>&1; then
        printf 'FAIL  evidence/crux/%s/prompt-certification.json missing or empty manifests\n' "$v"
        return 1
    fi
    mcount=0
    while IFS=$'\t' read -r mpath mwant; do
        [ -n "$mpath" ] || continue
        case "$mpath" in
            /*|*..*)
                printf 'FAIL  certified manifest path %s escapes repository root\n' "$mpath"
                return 1
                ;;
            *) ;;
        esac
        if [ ! -r "$root/$mpath" ]; then
            printf 'FAIL  certified manifest %s is unreadable\n' "$mpath"
            return 1
        fi
        mgot="$(sha256sum < "$root/$mpath" 2>/dev/null | cut -d' ' -f1)"
        if [ "$mgot" != "$mwant" ]; then
            printf 'FAIL  certified manifest %s sha256 %s != %s\n' "$mpath" "${mgot:-unreadable}" "$mwant"
            return 1
        fi
        mcount=$((mcount + 1))
    done < <(jq -r '.manifests | to_entries[] | [.key, .value] | @tsv' "$cert" 2>/dev/null)
    if [ "$mcount" -lt 1 ]; then
        printf 'FAIL  evidence/crux/%s/prompt-certification.json verified 0 manifests\n' "$v"
        return 1
    fi
    printf 'ok    evidence/crux/%s/prompt-certification.json matches %s (inventory + %s manifest(s) verified)\n' "$v" "$p" "$mcount"
    return 0
}

carry_crux_cert() {  # root version [base_commit]
    local root="$1" v="$2" base="${3:-}" prc dst src prev prev_v p pv tmp_cert
    if [[ ! "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        printf 'CRUX prompt certification skipped for pre-release %s\n' "$v"
        return 0
    fi
    crux_policy_covers "$root" "$v"
    prc=$?
    if [ "$prc" -eq 1 ]; then
        printf 'CRUX prompt certification skipped (policy does not cover %s)\n' "$v"
        return 0
    elif [ "$prc" -ne 0 ]; then
        printf 'FAIL  cannot read standing release policy for %s\n' "$v" >&2
        return 1
    fi
    dst="$root/evidence/crux/$v"
    if [ -f "$dst/prompt-certification.json" ]; then
        check_crux_cert "$root" "$v"
        return $?
    fi
    if [ -z "$base" ]; then
        base="$(git -C "$root" rev-parse HEAD 2>/dev/null)" || {
            printf 'FAIL  cannot resolve HEAD in %s to stamp apr_commit\n' "$root" >&2
            return 1
        }
    fi
    prev=""
    prev_v=""
    while IFS= read -r p; do
        [ -f "$p" ] && [ -f "${p%.json}-inventory.json" ] || continue
        pv="${p%/prompt-certification.json}"
        pv="${pv##*/}"
        [[ "$pv" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
        [ "$pv" != "$v" ] || continue
        if [ "$(printf '%s\n%s\n' "$v" "$pv" | sort -V | tail -n 1)" != "$v" ]; then
            continue
        fi
        if [ -z "$prev_v" ] || [ "$(printf '%s\n%s\n' "$prev_v" "$pv" | sort -V | tail -n 1)" = "$pv" ]; then
            prev_v="$pv"
            prev="$p"
        fi
    done < <(find "$root/evidence/crux" -mindepth 2 -maxdepth 2 -name 'prompt-certification.json' 2>/dev/null | LC_ALL=C sort)
    if [ -z "$prev" ]; then
        printf 'FAIL  no earlier evidence/crux/<version>/prompt-certification.json below %s to carry\n' "$v" >&2
        return 1
    fi
    src="$prev"
    if ! check_crux_cert "$root" "$prev_v" >&2; then
        printf 'FAIL  source certification %s failed integrity check -- refusing to carry\n' "$src" >&2
        return 1
    fi
    tmp_cert="$(mktemp)" || return 1
    if ! jq --arg c "$base" '.apr_commit = $c' "$src" > "$tmp_cert" || [ ! -s "$tmp_cert" ]; then
        rm -f -- "${tmp_cert:?}"
        printf 'FAIL  could not render carried certification from %s\n' "$src" >&2
        return 1
    fi
    if ! mkdir -p "$dst" \
       || ! cp -- "${src%.json}-inventory.json" "$dst/prompt-certification-inventory.json" \
       || ! mv -- "$tmp_cert" "$dst/prompt-certification.json"; then
        rm -f -- "${tmp_cert:?}"
        return 1
    fi
    printf 'carried CRUX prompt certification %s -> evidence/crux/%s (apr_commit %s)\n' "$prev_v" "$v" "$base"
    return 0
}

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

    # Rows 28-40 (#8032): bump-version.sh carries and --check verifies evidence/crux/<V>/prompt-certification.json
    # for final X.Y.Z versions covered by ladder.release_policy (never silently missing on nightly models-crux).
    mk_crux_tree() {
        local t="$1" pol="$2" x
        shift 2
        mkdir -p "$t/scripts/lib" "$t/contracts" "$t/evidence/crux/0.69.1/prompt-certification"
        cp -- "$REPO_ROOT/scripts/lib/release_policy.sh" "$REPO_ROOT/scripts/lib"/release_policy_*.awk "$t/scripts/lib/"
        printf 'P1\n' > "$t/prompts.json"
        printf '{"row":1}\n' > "$t/evidence/crux/0.69.1/prompt-certification/manifest-lambda.jsonl"
        {
            printf 'ladder:\n'
            if [ "$pol" != "none" ]; then
                printf '  release_policy:\n'
                printf '    name: crux-smoke\n'
                printf '    since: "0.71.0"\n'
                printf '    date: "d"\n'
                printf '    quote: "q"\n'
                printf '    hosts: [lambda, gx10]\n'
                printf '    thinking: ["off"]\n'
                printf '    larger_rows: nightly\n'
                printf '    red_row_needs: ticket\n'
                printf '    ticket_owner: "#1"\n'
            fi
            if [ "$pol" = "covers" ]; then
                printf '    release_notes: known_failures\n'
            fi
            printf '  emergency_scopes:\n'
        } > "$t/contracts/model-capability-ladder-v1.yaml"
        local psha msha isha
        psha="$(sha256sum < "$t/prompts.json" | cut -d' ' -f1)"
        msha="$(sha256sum < "$t/evidence/crux/0.69.1/prompt-certification/manifest-lambda.jsonl" | cut -d' ' -f1)"
        for x in "$@"; do
            mkdir -p "$t/evidence/crux/$x"
            printf '[{"inv":"%s"}]\n' "$x" > "$t/evidence/crux/$x/prompt-certification-inventory.json"
            isha="$(sha256sum < "$t/evidence/crux/$x/prompt-certification-inventory.json" | cut -d' ' -f1)"
            printf '{"prompts":"prompts.json","prompts_sha256":"%s","inventory_sha256":"%s","manifests":{"evidence/crux/0.69.1/prompt-certification/manifest-lambda.jsonl":"%s"},"apr_commit":"old-%s"}\n' \
                "$psha" "$isha" "$msha" "$x" > "$t/evidence/crux/$x/prompt-certification.json"
        done
    }
    mk_crux_tree "$TD/cx1" covers 0.9.0 0.75.4 0.77.0
    if declare -F check_crux_cert >/dev/null 2>&1 && ! check_crux_cert "$TD/cx1" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 28 check_crux_cert refuses a covered X.Y.Z without prompt-certification.json\n'
    else printf 'FAIL  row 28 check_crux_cert did not refuse missing prompt-certification.json\n'; fails=1; fi
    if declare -F carry_crux_cert >/dev/null 2>&1 \
       && carry_crux_cert "$TD/cx1" 0.76.1 deadbeef01 >/dev/null 2>&1 \
       && [ "$(jq -r .apr_commit "$TD/cx1/evidence/crux/0.76.1/prompt-certification.json" 2>/dev/null)" = "deadbeef01" ] \
       && [ "$(jq -r '.[0].inv' "$TD/cx1/evidence/crux/0.76.1/prompt-certification-inventory.json" 2>/dev/null)" = "0.75.4" ] \
       && check_crux_cert "$TD/cx1" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 29 carry_crux_cert carries newest earlier cert (0.75.4, not 0.9.0 or 0.77.0) and check_crux_cert passes\n'
    else printf 'FAIL  row 29 carry_crux_cert did not carry 0.75.4 -> 0.76.1 cleanly\n'; fails=1; fi
    if declare -F carry_crux_cert >/dev/null 2>&1 \
       && carry_crux_cert "$TD/cx1" 0.76.1 newercommit >/dev/null 2>&1 \
       && [ "$(jq -r .apr_commit "$TD/cx1/evidence/crux/0.76.1/prompt-certification.json" 2>/dev/null)" = "deadbeef01" ]; then
        printf 'ok    row 30 carry_crux_cert is idempotent when the target cert already exists\n'
    else printf 'FAIL  row 30 carry_crux_cert overwrote an existing cert\n'; fails=1; fi
    mk_crux_tree "$TD/cx2" covers 0.75.4
    printf 'DRIFTED\n' > "$TD/cx2/prompts.json"
    if declare -F carry_crux_cert >/dev/null 2>&1 && ! carry_crux_cert "$TD/cx2" 0.76.1 deadbeef01 >/dev/null 2>&1 \
       && [ ! -e "$TD/cx2/evidence/crux/0.76.1" ] \
       && declare -F check_crux_cert >/dev/null 2>&1 && ! check_crux_cert "$TD/cx2" 0.75.4 >/dev/null 2>&1; then
        printf 'ok    row 31 drifted prompts_sha256 is refused by both carry_crux_cert and check_crux_cert\n'
    else printf 'FAIL  row 31 drifted prompts_sha256 was not refused\n'; fails=1; fi
    mk_crux_tree "$TD/cx3" covers 0.75.4
    if declare -F carry_crux_cert >/dev/null 2>&1 && carry_crux_cert "$TD/cx3" 0.77.0-dev deadbeef01 >/dev/null 2>&1 \
       && [ ! -e "$TD/cx3/evidence/crux/0.77.0-dev" ] \
       && declare -F check_crux_cert >/dev/null 2>&1 && check_crux_cert "$TD/cx3" 0.77.0-dev >/dev/null 2>&1; then
        printf 'ok    row 32 pre-release -dev versions neither create nor require a CRUX cert\n'
    else printf 'FAIL  row 32 -dev version handling failed\n'; fails=1; fi
    mk_crux_tree "$TD/cx4" bad 0.75.4
    mk_crux_tree "$TD/cx4m" covers 0.75.4
    rm -f -- "$TD/cx4m/contracts/model-capability-ladder-v1.yaml"
    if declare -F check_crux_cert >/dev/null 2>&1 && ! check_crux_cert "$TD/cx4" 0.75.4 >/dev/null 2>&1 \
       && ! check_crux_cert "$TD/cx4m" 0.75.4 >/dev/null 2>&1; then
        printf 'ok    row 33 malformed or missing release_policy ladder fails closed in check_crux_cert\n'
    else printf 'FAIL  row 33 malformed or missing release_policy did not fail closed\n'; fails=1; fi
    mk_crux_tree "$TD/cx5" covers 0.76.1
    rm -f -- "$TD/cx5/evidence/crux/0.76.1/prompt-certification-inventory.json"
    if declare -F check_crux_cert >/dev/null 2>&1 && ! check_crux_cert "$TD/cx5" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 34 missing prompt-certification-inventory.json is refused by check_crux_cert\n'
    else printf 'FAIL  row 34 missing inventory file was not refused\n'; fails=1; fi
    cx_list_ln=$(grep -n "^printf -- .*MUST ride" "$0" | head -1 | cut -d: -f1)
    carry_ln=$(grep -n '^carry_crux_cert "\$REPO_ROOT" "\$NEW" ||' "$0" | head -1 | cut -d: -f1)
    if [ -n "$carry_ln" ] && [ -n "$cx_list_ln" ] && [ "$carry_ln" -lt "$cx_list_ln" ] \
       && [ "$(sed -n "$((carry_ln + 2))p" "$0")" = '    exit 1' ] \
       && [[ "$(sed -n "$((cx_list_ln + 1))p" "$0")" == *'evidence/crux'* ]] \
       && grep -q '^    check_crux_cert "\$REPO_ROOT" "\$WS" || rc=1$' "$0"; then
        printf 'ok    row 35 bump calls carry_crux_cert (fail-closed) before must-ride list and --check verifies it\n'
    else printf 'FAIL  row 35 carry_crux_cert or check_crux_cert is not wired properly\n'; fails=1; fi
    mk_crux_tree "$TD/cx6" covers 0.76.1
    printf '[{"inv":"tampered"}]\n' > "$TD/cx6/evidence/crux/0.76.1/prompt-certification-inventory.json"
    if ! check_crux_cert "$TD/cx6" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 36 tampered inventory_sha256 is refused by check_crux_cert\n'
    else printf 'FAIL  row 36 tampered inventory_sha256 was not refused\n'; fails=1; fi
    mk_crux_tree "$TD/cx7" covers 0.76.1
    printf '{"row":"tampered"}\n' > "$TD/cx7/evidence/crux/0.69.1/prompt-certification/manifest-lambda.jsonl"
    if ! check_crux_cert "$TD/cx7" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 37 tampered manifest hash is refused by check_crux_cert\n'
    else printf 'FAIL  row 37 tampered manifest hash was not refused\n'; fails=1; fi
    mk_crux_tree "$TD/cx8" covers 0.76.1
    printf 'release_policy_ladder() { unset RP_APPLIES; printf "%%s\\n" "$1"; return 0; }\n' > "$TD/cx8/scripts/lib/release_policy.sh"
    if ! check_crux_cert "$TD/cx8" 0.76.1 >/dev/null 2>&1; then
        printf 'ok    row 38 unset RP_APPLIES from release_policy_ladder fails closed\n'
    else printf 'FAIL  row 38 unset RP_APPLIES failed open\n'; fails=1; fi
    mk_crux_tree "$TD/cx9" covers 0.75.4
    mkdir -p "$TD/cx9/bin"
    printf '#!/usr/bin/env bash\ncase "$*" in *apr_commit*) exit 1 ;; esac\nexec /usr/bin/jq "$@"\n' > "$TD/cx9/bin/jq"
    chmod +x "$TD/cx9/bin/jq"
    if ! PATH="$TD/cx9/bin:$PATH" carry_crux_cert "$TD/cx9" 0.76.1 deadbeef01 >/dev/null 2>&1 \
       && [ ! -e "$TD/cx9/evidence/crux/0.76.1" ]; then
        printf 'ok    row 39 carry_crux_cert leaves no partial target directory when jq fails\n'
    else printf 'FAIL  row 39 carry_crux_cert left partial files after jq failure\n'; fails=1; fi
    mk_crux_tree "$TD/cx10" covers 0.76.1
    sentinel="$TD/must-not-delete.txt"
    printf 'keep\n' > "$sentinel"
    printf 'release_policy_ladder() { RP_APPLIES=1; printf "%%s\\n" "%s"; return 0; }\n' "$sentinel" > "$TD/cx10/scripts/lib/release_policy.sh"
    if ! check_crux_cert "$TD/cx10" 0.76.1 >/dev/null 2>&1 && [ -f "$sentinel" ]; then
        printf 'ok    row 40 crux_policy_covers refuses non-ladder temp rm target and leaves file untouched\n'
    else printf 'FAIL  row 40 crux_policy_covers deleted or accepted unexpected rm target\n'; fails=1; fi

    [ "$fails" -eq 0 ] || { printf '\nSELF-TEST FAILED\n'; exit 1; }
    printf '\nSELF-TEST PASSED (40/40)\n'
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
    if ( cd "$REPO_ROOT/crates/facades" && cargo metadata --format-version 1 --locked ) >/dev/null 2>&1; then
        printf 'ok    crates/facades/Cargo.lock matches its manifests (--locked)\n'
    else
        printf 'FAIL  crates/facades/Cargo.lock is stale\n'; rc=1
    fi
    check_crux_cert "$REPO_ROOT" "$WS" || rc=1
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

carry_crux_cert "$REPO_ROOT" "$NEW" || {
    printf 'FAIL  could not carry CRUX prompt certification for %s\n' "$NEW" >&2
    exit 1
}

printf -- '\n--- files that MUST ride in the bump commit ---\n'
( cd "$REPO_ROOT" && git status --porcelain -- crates/facades docs/roadmaps/roadmap.yaml evidence/crux ) | sed 's/^/  /'

printf -- '\n--- verifying ---\n'
exec bash "$REPO_ROOT/scripts/bump-version.sh" --check
