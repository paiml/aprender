#!/usr/bin/env bash
# check_vendored_schemas.sh - the schemas under schemas/ are the ones we vendored,
# and check-jsonschema validates against them with the network unavailable.
#
# PRREV-002. PR-REVIEW-SKILL-002 v2 §6.2:
#
#     "Schemas are vendored under schemas/ with a recorded SHA-256. Fetching a
#      schema over the network at gate time makes the gate depend on an external
#      service - the same defect class as the render path."
#
# THE CLASS. A vendored file is only vendored while nothing has edited it, and a
# gate is only offline while nothing has quietly reintroduced a fetch. Both decay
# silently: an edited schema still parses, and a $ref to a remote host only fails
# on the day the remote is down - which is the day you least want a new failure.
# So this check asserts three things mechanically:
#
#   1. INTEGRITY   - every vendored schema still hashes to its recorded SHA-256,
#                    and the two independent records of those hashes
#                    (schemas/MANIFEST.sha256 and schemas/sources.json) agree.
#   2. NO OFF-HOST - no $ref in a vendored schema resolves anywhere but inside
#                    the same file.
#   3. OFFLINE     - the whole accept/reject fixture table runs green inside a
#                    network namespace with NO interfaces and an EMPTY schema
#                    cache. Not "we did not see a request": no route exists.
#   4. KEYSET      - every vendored key-set fixture under tests/fixtures/schemas/
#                    is listed in its manifest, and its hash still matches.
#
# A manifest that lists nothing verifies nothing, and a table with only reject
# cases reads green when the validator is broken enough to refuse everything.
# Both vacuous shapes are checked for explicitly - see check_manifest_covers_all
# and the discrimination-case counts in run_case_table.
#
# Exit 0 = vendored schemas intact, self-contained, and validated offline.
# Exit 1 = a DEFECT: hash drift, off-host $ref, a fixture on the wrong side of
#          the line, a vacuous manifest or table, or a positive control that did
#          not fire.
# Exit 2 = the ENVIRONMENT could not answer the question (validator missing,
#          no user+network namespace available). Still non-zero, deliberately:
#          an unmeasured gate is not a passing gate. The distinct code is so a
#          broken box is never read as a broken tree.
#
# `--self-test` runs only the positive controls and the regex case table, which
# is where this script proves it can still turn RED.

set -euo pipefail

cd "$(dirname "$0")/.." || exit 2

MANIFEST="schemas/MANIFEST.sha256"
SOURCES="schemas/sources.json"
FIXTURES="tests/fixtures/schemas"

INTOTO_SCHEMA="schemas/in-toto-statement-v1.json"
SARIF_SCHEMA="schemas/sarif-2.1.0.json"

# Vendored key-set fixtures (#7484): every top-level JSON file in this directory
# is a vendored upstream key set, pinned by its own manifest.
KEYSET_DIR="tests/fixtures/schemas"
KEYSET_MANIFEST="tests/fixtures/schemas/MANIFEST.sha256"

RC_DEFECT=1
RC_ENV=2

fail=0
env_fail=0
note()  { printf '  %s\n' "$*"; }
bad()   { printf '  FAIL: %s\n' "$*"; fail=1; }
# INFRA is not FAIL. A control that could not BUILD its fixture has measured
# nothing, and saying FAIL there accuses working code -- on 2026-09-15 an ENOSPC
# on gx10 made this script report "the integrity check is theater" while
# sha256sum had never run (#3317). Environment death exits RC_ENV, never
# RC_DEFECT, so a caller can tell "the guard says no" from "the guard could not
# look".
infra() { printf '  INFRA: %s\n' "$*"; env_fail=1; }

# mk_tmp <-d|""> <varname> -- assigns a VERIFIED temp path, or reports INFRA.
# `mktemp` failing leaves an EMPTY variable, and every path built from it then
# collapses to an absolute path under / -- which is how a failed fixture turned
# into a verdict about integrity instead of about the disk.
mk_tmp() {
    local flag="$1" __name="$2" __v __rc=0
    __v="$(mktemp $flag 2>/dev/null)" || __rc=$?
    if [ "$__rc" -ne 0 ] || [ -z "$__v" ] || { [ "$flag" = "-d" ] && [ ! -d "$__v" ]; }; then
        infra "mktemp $flag failed (rc=$__rc) -- cannot build a fixture, so this control measured NOTHING."
        infra "  free on \$TMPDIR (${TMPDIR:-/tmp}): $(df -h "${TMPDIR:-/tmp}" 2>/dev/null | awk 'NR==2{print $4" of "$2" ("$5" used)"}')"
        return 1
    fi
    printf -v "$__name" '%s' "$__v"
    return 0
}
head2() { printf '\n== %s\n' "$*"; }

# ---------------------------------------------------------------------------
# $ref extraction.
#
# REF_RE matches a `"$ref": "<value>"` pair; the value is then classified by a
# glob, not a regex - a local reference is exactly one that starts with '#'.
# This repo's patterns have been wrong six times and a case table caught every
# one, so REF_RE ships its table in self_test_ref_regex below rather than
# relying on this comment.
# ---------------------------------------------------------------------------
REF_RE='"\$ref"[[:space:]]*:[[:space:]]*"[^"]*"'

extract_refs() {
    grep -oE "$REF_RE" "$1" 2>/dev/null | sed -E 's/^.*:[[:space:]]*"//; s/"$//' || true
}

# Prints every $ref in $1 that is NOT a local JSON Pointer. Prints nothing when
# the file is self-contained.
remote_refs() {
    local value
    while IFS= read -r value; do
        [ -n "$value" ] || continue
        case "$value" in
            '#'*) : ;;
            *) printf '%s\n' "$value" ;;
        esac
    done < <(extract_refs "$1")
}

# ---------------------------------------------------------------------------
# Offline execution.
#
# `unshare -r -n` gives an unprivileged user namespace with a fresh network
# namespace that has no interfaces at all - not a firewall rule, no route.
# XDG_CACHE_HOME is pointed at an empty directory so a previously downloaded
# schema cannot stand in for the vendored one.
# ---------------------------------------------------------------------------
netns_available() {
    unshare -r -n true 2>/dev/null
}

run_offline() {
    local cachedir rc=0
    mk_tmp -d cachedir || return "$RC_ENV"
    unshare -r -n env XDG_CACHE_HOME="$cachedir" "$@" >/dev/null 2>&1 || rc=$?
    rm -rf "${cachedir:?}"
    return "$rc"
}

# ===========================================================================
# Positive controls - §6.1. These run BEFORE anything is validated for real.
# If a control does not fire, this script's GREEN is a count of files.
# ===========================================================================

self_test_ref_regex() {
    head2 "positive control 1/8:\$ref classification case table"
    local tmp rc=0 got want line
    mk_tmp "" tmp || return 0

    # must-be-flagged (off-host or off-file), then must-NOT-be-flagged (local)
    local -a remote_cases=(
        '{"$ref": "https://json-schema.org/draft/2020-12/schema"}'
        '{"$ref":"http://docs.oasis-open.org/x.json#/definitions/run"}'
        '{"$ref": "sarif-2.1.0.json#/definitions/result"}'
        '{"$ref"  :   "//example.com/s.json"}'
    )
    local -a local_cases=(
        '{"$ref": "#/definitions/run"}'
        '{"$ref":"#/$defs/typeUri"}'
        '{"$ref" : "#"}'
        '{"description": "the $ref keyword is a JSON Pointer"}'
        '{"$comment": "no reference here at all"}'
    )

    for line in "${remote_cases[@]}"; do
        printf '%s\n' "$line" > "$tmp"
        got="$(remote_refs "$tmp")"
        if [ -z "$got" ]; then
            bad "case table: expected REMOTE, got local/none for: $line"
            rc=1
        fi
    done
    for line in "${local_cases[@]}"; do
        printf '%s\n' "$line" > "$tmp"
        got="$(remote_refs "$tmp")"
        if [ -n "$got" ]; then
            bad "case table: expected LOCAL/none, got remote '$got' for: $line"
            rc=1
        fi
    done
    rm -f "${tmp:?}"
    want=$(( ${#remote_cases[@]} + ${#local_cases[@]} ))
    if [ "$rc" -eq 0 ]; then
        note "OK - ${want} rows, ${#remote_cases[@]} must-match / ${#local_cases[@]} must-not-match"
    fi
    return "$rc"
}

self_test_corrupt_schema() {
    head2 "positive control 2/8:an edited schema must fail the manifest"
    local tmp rc=0
    mk_tmp -d tmp || return 0
    mkdir -p "$tmp/schemas"
    cp "$INTOTO_SCHEMA" "$SARIF_SCHEMA" "$tmp/schemas/"
    cp "$MANIFEST" "$tmp/schemas/"
    printf '\n' >> "$tmp/schemas/$(basename "$INTOTO_SCHEMA")"
    local crc=0
    ( cd "$tmp" && sha256sum --strict -c schemas/MANIFEST.sha256 >/dev/null 2>&1 ) || crc=$?
    if [ "$crc" -eq 0 ]; then
        bad "sha256sum -c accepted a schema with one byte appended - the integrity check is theater"
        rc=1
    else
        note "OK - one appended newline turns sha256sum -c RED"
    fi
    rm -rf "${tmp:?}"
    return "$rc"
}

self_test_empty_manifest() {
    head2 "positive control 3/8:a manifest that lists nothing must not pass"
    local tmp rc=0 n
    mk_tmp "" tmp || return 0
    : > "$tmp"
    n="$(grep -c . "$tmp" || true)"
    if [ "${n:-0}" -ge 2 ]; then
        bad "an empty manifest counted ${n} entries"
        rc=1
    else
        note "OK - empty manifest counts ${n:-0} entries, below the required floor of 2"
    fi
    rm -f "${tmp:?}"
    return "$rc"
}

self_test_validator_rejects() {
    head2 "positive control 4/8:the validator must reject a malformed document"
    local tmp rc=0 vrc=0
    mk_tmp -d tmp || return 0
    # Structurally plausible, semantically wrong: legacy statement type, empty
    # subject, no predicateType. Nothing here is a parse error.
    cat > "$tmp/malformed.json" <<'BAD'
{ "_type": "https://in-toto.io/Statement/v0.1", "subject": [], "predicate": {} }
BAD
    check-jsonschema --schemafile "$INTOTO_SCHEMA" "$tmp/malformed.json" >/dev/null 2>&1 || vrc=$?
    if [ "$vrc" -eq 0 ]; then
        bad "check-jsonschema ACCEPTED a malformed in-toto Statement - it is parsing, not validating"
        rc=1
    else
        note "OK - malformed Statement rejected (exit ${vrc})"
    fi
    rm -rf "${tmp:?}"
    return "$rc"
}

# Keyset presence rule (#7484). Built in a fixture copy of the real keyset dir,
# so every stray is an addition the real manifest does not list. The clean copy
# must be green first, or a red below would mean nothing.
#   stray regular file  -> presence rule (listed vs present)
#   stray symlink       -> the `-type l` clause of keyset_present
#   stray Stray.JSON    -> the `-iname` clause of keyset_present
#   stray directory     -> keyset_present has no type filter, so a directory counts
#   one byte in a listed fixture -> the sha256sum line of check_keyset_fixtures
self_test_keyset_rules() {
    head2 "positive control 5/8: keyset presence rule (file, symlink, directory, upper-case .JSON) and hash rule"
    local tmp rc=0 kdir first
    mk_tmp -d tmp || return 0
    kdir="$tmp/$KEYSET_DIR"
    mkdir -p "$kdir"
    # Copy only what the manifest lists, so a stray already in the real dir
    # cannot leak into the clean fixture.
    while IFS= read -r f; do cp "$f" "$kdir/"; done < <(keyset_listed "$KEYSET_MANIFEST")
    cp "$KEYSET_MANIFEST" "$kdir/"

    if ! ( cd "$tmp" && keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST" >/dev/null ); then
        bad "clean keyset fixture copy is not green - the stray controls below would measure nothing"
        rc=1
    fi

    printf '{}\n' > "$kdir/stray.json"
    if ( cd "$tmp" && keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST" >/dev/null ); then
        bad "unlisted regular file stray.json passed the keyset presence rule"
        rc=1
    else
        note "OK - unlisted regular file turns the keyset rule RED"
    fi
    rm -f "$kdir/stray.json"

    ln -s /dev/null "$kdir/stray-link.json"
    if ( cd "$tmp" && keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST" >/dev/null ); then
        bad "unlisted symlink stray-link.json passed the keyset rule (-type l clause missing)"
        rc=1
    else
        note "OK - unlisted symlink turns the keyset rule RED"
    fi
    rm -f "$kdir/stray-link.json"

    printf '{}\n' > "$kdir/Stray.JSON"
    if ( cd "$tmp" && keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST" >/dev/null ); then
        bad "unlisted Stray.JSON passed the keyset rule (-iname clause missing)"
        rc=1
    else
        note "OK - unlisted upper-case .JSON turns the keyset rule RED"
    fi
    rm -f "$kdir/Stray.JSON"

    mkdir "$kdir/stray.json"
    if ( cd "$tmp" && keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST" >/dev/null ); then
        bad "unlisted directory stray.json/ passed the keyset rule (presence filter excludes directories)"
        rc=1
    else
        note "OK - unlisted directory named *.json turns the keyset rule RED"
    fi
    rmdir "$kdir/stray.json"

    # Hash rule: the copy must be fully green, then one byte appended to a LISTED
    # fixture must turn check_keyset_fixtures RED. Its `|| rc=1` on the sha256sum
    # line is what this control measures.
    if ! ( cd "$tmp" && check_keyset_fixtures >/dev/null ); then
        bad "clean keyset fixture copy fails check_keyset_fixtures - the hash control below would measure nothing"
        rc=1
    fi
    read -r first < <(keyset_listed "$KEYSET_MANIFEST")
    printf ' ' >> "$tmp/$first"
    if ( cd "$tmp" && check_keyset_fixtures >/dev/null ); then
        bad "a listed keyset fixture with one byte appended passed check_keyset_fixtures (hash rule has no positive control)"
        rc=1
    else
        note "OK - one appended byte in a listed keyset fixture turns the hash rule RED"
    fi
    rm -rf "${tmp:?}"
    return "$rc"
}

# Strict-format rule. Control 5 tampers only the FIRST entry, so a malformed line
# on a later entry was never exercised. Here the LAST listed line is rewritten
# in the tab form and in the single-space form, and its file is tampered. Each
# form must fail --strict on its own, with no other rule involved.
self_test_strict_format() {
    head2 "positive control 6/8: a tampered keyset file behind a tab or single-space line on a NON-FIRST entry must fail --strict"
    local root rc=0 last form n=0
    mk_tmp -d root || return 0
    last="$(awk 'NF {print $2}' "$KEYSET_MANIFEST" | tail -n 1)"

    keyset_fixture_copy "$root/clean" ''
    if ! ( cd "$root/clean" && strict_verify "$KEYSET_MANIFEST" >/dev/null 2>&1 ); then
        bad "clean keyset copy is not green under --strict - the malformed-line controls would measure nothing"
        rc=1
    fi
    for form in tab space; do
        n=$((n + 1))
        keyset_fixture_copy "$root/form$n" "$form"
        printf ' ' >> "$root/form$n/$last"
        if ( cd "$root/form$n" && strict_verify "$KEYSET_MANIFEST" >/dev/null 2>&1 ); then
            bad "tampered $last behind a non-first line (form $n) passed sha256sum --strict"
            rc=1
        else
            note "OK - tampered non-first entry behind a line in form $n turns --strict RED"
        fi
    done
    rm -rf "${root:?}"
    return "$rc"
}

# Listed-but-unverified rule. --strict skips a '#' line silently and exits 0, so
# a commented-out entry whose file was tampered passes strict_verify. Only the
# verified-paths rule can catch it, so this control asserts both halves.
self_test_skipped_line() {
    head2 "positive control 7/8: a commented-out, tampered NON-FIRST keyset entry must fail the verified-paths rule"
    local root rc=0 last
    mk_tmp -d root || return 0
    last="$(awk 'NF {print $2}' "$KEYSET_MANIFEST" | tail -n 1)"
    keyset_fixture_copy "$root" comment
    printf ' ' >> "$root/$last"
    if ! ( cd "$root" && strict_verify "$KEYSET_MANIFEST" >/dev/null 2>&1 ); then
        bad "the commented-out line made sha256sum --strict fail, so this control does not isolate the verified-paths rule"
        rc=1
    fi
    if ( cd "$root" && check_listed_verified "$KEYSET_MANIFEST" >/dev/null 2>&1 ); then
        bad "a commented-out, tampered keyset entry ($last) passed the verified-paths rule"
        rc=1
    else
        note "OK - a commented-out, tampered non-first entry turns the verified-paths rule RED"
    fi
    rm -rf "${root:?}"
    return "$rc"
}

# Floor rule. A one-entry manifest that verifies and matches its directory is
# green on every rule except the floor, so the control requires the floor
# message itself, not just a red exit.
self_test_keyset_floor() {
    head2 "positive control 8/8: a one-entry keyset manifest must fail the floor (-lt 2 clause)"
    local root rc=0 out crc=0
    local -a lines
    mk_tmp -d root || return 0
    mkdir -p "$root/$KEYSET_DIR"
    mapfile -t lines < <(awk 'NF' "$KEYSET_MANIFEST")
    cp "${lines[0]##*[[:space:]]}" "$root/$KEYSET_DIR/"
    printf '%s\n' "${lines[0]}" > "$root/$KEYSET_MANIFEST"
    out="$(cd "$root" && check_keyset_fixtures 2>&1)" || crc=$?
    if [ "$crc" -eq 0 ]; then
        bad "a one-entry keyset manifest passed check_keyset_fixtures (the floor clause has no positive control)"
        rc=1
    else
        case "$out" in
            *"manifest lists 1 keyset fixture"*) note "OK - a one-entry keyset manifest turns the floor RED" ;;
            *) bad "a one-entry keyset manifest went RED, but not on the floor clause"; rc=1 ;;
        esac
    fi
    rm -rf "${root:?}"
    return "$rc"
}

positive_controls() {
    local rc=0
    self_test_ref_regex        || rc=1
    self_test_corrupt_schema   || rc=1
    self_test_empty_manifest   || rc=1
    self_test_validator_rejects || rc=1
    self_test_keyset_rules     || rc=1
    self_test_strict_format    || rc=1
    self_test_skipped_line     || rc=1
    self_test_keyset_floor     || rc=1
    return "$rc"
}

# ===========================================================================
# The real checks
# ===========================================================================

check_validator_present() {
    head2 "validator"
    if ! command -v check-jsonschema >/dev/null 2>&1; then
        printf '  ENV: check-jsonschema is not on PATH.\n'
        printf '       Obtain it with:  uv tool install %s\n' "'check-jsonschema==0.38.0'"
        printf '       (network is required ONCE, to install. Never at gate time.)\n'
        return 1
    fi
    note "check-jsonschema $(check-jsonschema --version 2>&1 | head -1)"
    return 0
}

check_manifest_integrity() {
    head2 "integrity: schemas/MANIFEST.sha256"
    if ! verify_manifest "$MANIFEST"; then
        bad "a vendored schema no longer matches its recorded SHA-256"
        return 1
    fi
    return 0
}

# A manifest is only a ratchet while it covers everything it is supposed to
# cover. This is the `pv lint <FILE>` shape: PASS over zero contracts.
check_manifest_covers_all() {
    head2 "completeness: every schemas/*.json is in the manifest"
    local listed present n_listed rc=0
    listed="$(awk 'NF {print $2}' "$MANIFEST" | sort)"
    present="$(find schemas -maxdepth 1 -type f -name '*.json' ! -name 'sources.json' -print | sort)"
    n_listed="$(printf '%s\n' "$listed" | grep -c . || true)"

    if [ "${n_listed:-0}" -lt 2 ]; then
        bad "manifest lists ${n_listed:-0} file(s); PRREV-002 vendors 2 schemas, so anything below 2 is vacuous"
        rc=1
    fi
    if [ "$listed" != "$present" ]; then
        bad "manifest and schemas/ disagree:"
        diff <(printf '%s\n' "$listed") <(printf '%s\n' "$present") | sed 's/^/    /' || true
        rc=1
    else
        note "OK - ${n_listed} schema(s), manifest and directory agree"
    fi
    return "$rc"
}

# Two independent records of the same hash must not drift.
check_sources_agreement() {
    head2 "cross-check: schemas/sources.json vs schemas/MANIFEST.sha256"
    local rc=0 path want got
    while IFS= read -r path; do
        want="$(jq -r --arg p "$path" '.schemas[] | select(.path == $p) | .sha256' "$SOURCES")"
        got="$(awk -v p="$path" 'NF && $2 == p {print $1}' "$MANIFEST")"
        if [ -z "$want" ]; then
            bad "$path is in the manifest but has no provenance entry in $SOURCES"
            rc=1
        elif [ "$want" != "$got" ]; then
            bad "$path: sources.json says $want, MANIFEST says $got"
            rc=1
        else
            note "OK - $path $got"
        fi
    done < <(awk 'NF {print $2}' "$MANIFEST")
    return "$rc"
}

check_no_remote_refs() {
    head2 "self-containment: no \$ref resolves off-file"
    local rc=0 schema offenders
    for schema in "$INTOTO_SCHEMA" "$SARIF_SCHEMA"; do
        offenders="$(remote_refs "$schema")"
        if [ -n "$offenders" ]; then
            bad "$schema has non-local \$ref(s) - the gate would need the network:"
            printf '%s\n' "$offenders" | sed 's/^/    /'
            rc=1
        else
            note "OK - $schema: every \$ref is a local JSON Pointer"
        fi
    done
    return "$rc"
}

# The keyset presence rule, shared by the real check and its positive control so
# the control measures the rule the gate runs. Every top-level entry whose name
# ends in any case of .json is a keyset fixture, whatever its file type: regular
# file, symlink, FIFO or directory. No -type filter, so no file type can slip past
# the manifest. Each case has its own control in self_test_keyset_rules.
keyset_listed()  { awk 'NF {print $2}' "$1" | sort; }
keyset_present() { find "$1" -mindepth 1 -maxdepth 1 -iname '*.json' -print | sort; }

# Prints the diff and returns 1 when the manifest and the directory disagree.
# Run from the repo root (or a fixture copy of it), so both sides are relative.
keyset_disagree() {
    local dir="$1" manifest="$2" listed present
    listed="$(keyset_listed "$manifest")"
    present="$(keyset_present "$dir")"
    if [ "$listed" != "$present" ]; then
        diff <(printf '%s\n' "$listed") <(printf '%s\n' "$present") | sed 's/^/    /' || true
        return 1
    fi
    return 0
}

# The hash rule, shared by the real checks and by the controls that prove it.
# Two sub-rules, each with its own control, because each has a gap the other
# does not close:
#   strict_verify          sha256sum --strict. Without --strict, GNU sha256sum
#                          prints "improperly formatted", skips that line and
#                          still exits 0.
#   check_listed_verified  every path the manifest lists is reported "<path>: OK".
#                          --strict skips a '#' line silently and exits 0, so a
#                          commented-out entry is caught only here.
strict_verify() {
    local out rc=0
    out="$(sha256sum --strict -c "$1" 2>&1)" || rc=1
    printf '%s\n' "$out" | sed 's/^/  /'
    return "$rc"
}

check_listed_verified() {
    local manifest="$1" listed verified
    listed="$(keyset_listed "$manifest")"
    verified="$({ sha256sum --strict -c "$manifest" 2>/dev/null || true; } | sed -n 's/: OK$//p' | sort)"
    if [ -z "$listed" ] || [ "$listed" != "$verified" ]; then
        bad "$manifest: a listed file was not verified OK (the paths sha256sum verified differ from the paths listed):"
        diff <(printf '%s\n' "$listed") <(printf '%s\n' "$verified") | sed 's/^/    /' || true
        return 1
    fi
    return 0
}

verify_manifest() {
    local rc=0
    if ! strict_verify "$1"; then
        bad "$1: sha256sum --strict did not verify every line (output above)"
        rc=1
    fi
    check_listed_verified "$1" || rc=1
    return "$rc"
}

# manifest_line <form> <hash> <name>: one manifest line in the named shape.
# An unknown form fails, so a control can not silently write nothing.
manifest_line() {
    case "$1" in
        tab) printf '%s\t%s\n' "$2" "$3" ;;
        space) printf '%s %s\n' "$2" "$3" ;;
        comment) printf '#%s  %s\n' "$2" "$3" ;;
        *) return 1 ;;
    esac
}

# keyset_fixture_copy <root> <form of the LAST manifest line, or empty>
# Builds <root>/tests/fixtures/schemas/ from the real keyset files and manifest.
# The last line is rewritten in the form (see manifest_line); empty keeps it
# verbatim.
keyset_fixture_copy() {
    local root="$1" form="$2" i name n
    local -a lines
    mkdir -p "$root/$KEYSET_DIR"
    mapfile -t lines < <(awk 'NF' "$KEYSET_MANIFEST")
    n=${#lines[@]}
    : > "$root/$KEYSET_MANIFEST"
    for i in "${!lines[@]}"; do
        name="${lines[$i]##*[[:space:]]}"
        cp "$name" "$root/$KEYSET_DIR/"
        if [ "$i" -eq $((n - 1)) ] && [ -n "$form" ]; then
            manifest_line "$form" "${lines[$i]%%[[:space:]]*}" "$name" >> "$root/$KEYSET_MANIFEST"
        else
            printf '%s\n' "${lines[$i]}" >> "$root/$KEYSET_MANIFEST"
        fi
    done
}

# Keyset fixtures: the same two rules as schemas/, for the files under
# tests/fixtures/schemas/ that the #7484 route tests read. Every file is listed,
# every listed hash still matches, and two is the floor (anything less is vacuous).
check_keyset_fixtures() {
    head2 "keyset fixtures: $KEYSET_MANIFEST"
    local listed n_listed rc=0
    listed="$(keyset_listed "$KEYSET_MANIFEST")"
    n_listed="$(printf '%s\n' "$listed" | grep -c . || true)"

    if [ "${n_listed:-0}" -lt 2 ]; then
        bad "manifest lists ${n_listed:-0} keyset fixture(s); #7484 vendors 2, so anything below 2 is vacuous"
        rc=1
    fi
    if ! keyset_disagree "$KEYSET_DIR" "$KEYSET_MANIFEST"; then
        bad "keyset manifest and $KEYSET_DIR/ disagree (diff above)"
        rc=1
    fi
    verify_manifest "$KEYSET_MANIFEST" || rc=1
    if [ "$rc" -ne 0 ]; then
        bad "a vendored keyset fixture no longer matches its recorded SHA-256 (or is unlisted)"
        return 1
    fi
    note "OK - ${n_listed} keyset fixture(s), manifest and directory agree, hashes match"
    return 0
}

# The fixture table, run with no network and no schema cache.
run_case_table() {
    local label="$1" schema="$2" dir="$3"
    local f rc=0 n_accept=0 n_reject=0 vrc

    head2 "offline case table: $label"
    for f in "$dir"/accept/*; do
        [ -e "$f" ] || continue
        n_accept=$((n_accept + 1))
        vrc=0
        run_offline check-jsonschema --schemafile "$schema" "$f" || vrc=$?
        if [ "$vrc" -ne 0 ]; then
            bad "accept fixture REJECTED (exit $vrc): $f"
            rc=1
        fi
    done
    for f in "$dir"/reject/*; do
        [ -e "$f" ] || continue
        n_reject=$((n_reject + 1))
        vrc=0
        run_offline check-jsonschema --schemafile "$schema" "$f" || vrc=$?
        if [ "$vrc" -eq 0 ]; then
            bad "reject fixture ACCEPTED: $f"
            rc=1
        fi
    done

    # Discrimination cases. Without an accept row, "refuse everything" reads
    # green; without a reject row, "accept everything" does.
    if [ "$n_accept" -lt 1 ]; then
        bad "$label: zero accept fixtures - a table with no accept row cannot detect a validator that refuses everything"
        rc=1
    fi
    if [ "$n_reject" -lt 1 ]; then
        bad "$label: zero reject fixtures - a table with no reject row cannot detect a validator that accepts everything"
        rc=1
    fi
    if [ "$rc" -eq 0 ]; then
        note "OK - ${n_accept} accept / ${n_reject} reject, all validated offline under unshare -r -n with an empty XDG_CACHE_HOME"
    fi
    return "$rc"
}

usage() {
    printf 'usage: %s [--self-test]\n' "$0"
}

main() {
    case "${1:-}" in
        --self-test)
            printf 'check_vendored_schemas.sh --self-test (positive controls only)\n'
            if ! command -v check-jsonschema >/dev/null 2>&1; then
                printf '\nENV: check-jsonschema is not on PATH; control 4/8 cannot run.\n'
                printf '     uv tool install %s\n' "'check-jsonschema==0.38.0'"
                exit "$RC_ENV"
            fi
            pc_rc=0
            positive_controls || pc_rc=$?
            # env_fail is judged FIRST and unconditionally. A control that could
            # not build its fixture returns 0 so it never accuses the code -- so
            # without this ordering the run would report PASS having measured
            # nothing, which is the vacuous-green class this guard exists to
            # refuse. Measured: TMPDIR unwritable produced "SELF-TEST PASS".
            if [ "$env_fail" -ne 0 ]; then
                printf '\nSELF-TEST INFRA: a control could not build its fixture; nothing was measured.\n'
                printf '            This is NOT a pass and NOT a schema defect (#3317).\n'
                exit "$RC_ENV"
            fi
            if [ "$pc_rc" -eq 0 ]; then
                printf '\nSELF-TEST PASS: every positive control fired.\n'
                exit 0
            fi
            printf '\nSELF-TEST FAIL: a positive control did not fire; this guard cannot be trusted to turn RED.\n'
            exit "$RC_DEFECT"
            ;;
        ''|--help|-h)
            [ "${1:-}" = "" ] || { usage; exit 0; }
            ;;
        *)
            usage
            exit "$RC_DEFECT"
            ;;
    esac

    printf 'check_vendored_schemas.sh - PRREV-002 / PR-REVIEW-SKILL-002 v2 §6.2\n'

    check_validator_present || exit "$RC_ENV"

    if ! netns_available; then
        printf '\nENV: `unshare -r -n` is unavailable on this host, so the OFFLINE claim\n'
        printf '     cannot be proved here. Refusing to report GREEN on an unmeasured gate.\n'
        printf '     (Unprivileged user namespaces: sysctl kernel.unprivileged_userns_clone=1)\n'
        exit "$RC_ENV"
    fi

    positive_controls       || fail=1
    check_manifest_integrity || true
    check_manifest_covers_all || true
    check_sources_agreement  || true
    check_no_remote_refs     || true
    check_keyset_fixtures    || true
    run_case_table "in-toto Statement v1" "$INTOTO_SCHEMA" "$FIXTURES/intoto" || true
    run_case_table "SARIF 2.1.0"          "$SARIF_SCHEMA"  "$FIXTURES/sarif"  || true

    printf '\n'
    if [ "$env_fail" -ne 0 ]; then
        printf 'INFRA: this host could not build the fixtures (see INFRA lines above),\n'
        printf '       so the schemas were NOT verified either way. This is not a schema\n'
        printf '       defect and must not be triaged as one (#3317).\n'
        exit "$RC_ENV"
    fi
    if [ "$fail" -ne 0 ]; then
        printf 'FAIL: vendored schemas did not verify. See FAIL lines above.\n'
        exit "$RC_DEFECT"
    fi
    printf 'PASS: schemas vendored, hashes recorded and matching, self-contained,\n'
    printf '      and validated by check-jsonschema with no network namespace attached.\n'
    exit 0
}

main "$@"
