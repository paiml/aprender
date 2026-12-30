# release_policy.sh -- the STANDING release policy (`ladder.release_policy` in
# contracts/model-capability-ladder-v1.yaml), read with awk only.
#
# From `since` on, every release is judged on CRUX smoke, the scope a per-release
# `emergency_scopes` entry used to grant one release at a time. The existing judge
# (scripts/lib/crux_smoke_scope.py) is not changed: for a covered version this file
# writes a copy of the ladder with that version's entry synthesized from the policy,
# and the caller points the judge at the copy. No yq: it is not installed on every
# host that runs a release gate, so the block is read by a strict awk reader
# (release_policy_block.awk) that refuses anything it does not recognise.
#
# SOURCED library: option-neutral (no `set`), fails by return status. Callers:
#   . scripts/lib/release_policy.sh || exit 1
#
# release_policy_ladder LADDER VERSION
#   stdout: the ladder the judge must read (LADDER itself when no policy covers VERSION).
#           A synthesized copy lives under ${TMPDIR:-/tmp}; the caller removes it.
#   rc 0  ok; RP_APPLIES=1 when the policy covers VERSION, else 0
#   rc 1  RED: a per-release emergency_scopes entry names a version the policy covers
#         (one release, one ruling)
#   rc 2  not measured: the policy block, VERSION or the ladder could not be read.
#         Never a pass, never "no policy".
#   RP_WHY holds the reason on rc 1 and rc 2. Call it in the current shell, not in $( ),
#   when you need RP_APPLIES or RP_WHY.
#
# The nightly must judge the FULL ladder: callers that run nightly pass --scope none
# and never call this.

RP_KEYS="name since date quote hosts thinking larger_rows red_row_needs ticket_owner release_notes"
# RP_OPT_KEYS: read when present, never required; rp_rollup_ticket requires rollup_ticket where it is used.
RP_OPT_KEYS="rollup_ticket"
# The markers of the nightly's checklist in the rollup ticket's body (this reads them; the nightly writer that fills them lands in a later PR).
RP_BEG='<!-- models-nightly-reds:begin -->'
RP_END='<!-- models-nightly-reds:end -->'
# RP_AWK_DIR: where the .awk programs live. Overridable only so a mutation run can point a
# mutated copy of this file at the real programs.
RP_AWK_DIR="${RP_AWK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# RP_ROLLUP_CONF: non-contract config holding rollup_ticket (#N) when the ladder does not declare it.
RP_ROLLUP_CONF="${RP_ROLLUP_CONF:-$RP_AWK_DIR/../release/models_nightly_rollup.conf}"

# rp_block LADDER -> sets RP_BLK to "key<TAB>raw value" per key of the policy block; rc 2 + RP_WHY on
# any line it cannot read, a duplicate or unknown key, or more than one block. rc 0 and an empty
# RP_BLK when the ladder has no policy block. Sets globals, not stdout, so RP_WHY survives.
rp_block() {
    local out rc
    out=$(awk -v keys="$RP_KEYS" -v optional="$RP_OPT_KEYS" -f "$RP_AWK_DIR/release_policy_block.awk" "$1" 2>&1)
    rc=$?
    RP_BLK=""
    if [ "$rc" != 0 ]; then
        RP_WHY=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "ERR" { print $2; exit }')
        [ -n "$RP_WHY" ] || RP_WHY="the ladder $1 could not be read"
        return 2
    fi
    RP_BLK="$out"
}

# rp_core VERSION -> X.Y.Z with any pre-release or build suffix removed; rc 2 when it is not semver.
# 0.71.0-rc.1 is a 0.71.0 cut, so it is covered from since 0.71.0 on.
rp_core() {
    local c="${1%%[-+]*}"
    [[ "$c" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || return 2
    printf '%s\n' "$c"
}

# rp_ge A B -> rc 0 when X.Y.Z A >= B (numeric per field)
rp_ge() {
    local a1 a2 a3 b1 b2 b3
    IFS=. read -r a1 a2 a3 <<< "$1"
    IFS=. read -r b1 b2 b3 <<< "$2"
    [ "$a1" -ne "$b1" ] && { [ "$a1" -gt "$b1" ]; return; }
    [ "$a2" -ne "$b2" ] && { [ "$a2" -gt "$b2" ]; return; }
    [ "$a3" -ge "$b3" ]
}

# rp_get KEY -> the raw value of KEY in the block release_policy_ladder read ($blk, dynamic scope)
rp_get() { printf '%s\n' "$blk" | awk -F '\t' -v k="$1" '$1 == k { print $2; exit }'; }

# rp_unq VALUE -> VALUE without one pair of enclosing quotes, double or single (YAML reads both the same).
rp_unq() {
    local v="$1" re_d='^"(.*)"$' re_s="^'(.*)'\$"
    if [[ "$v" =~ $re_d ]] || [[ "$v" =~ $re_s ]]; then v="${BASH_REMATCH[1]}"; fi
    printf '%s\n' "$v"
}

# rp_ticket_owner LADDER -> stdout: the one owner a nightly red-row ticket names (release_policy.ticket_owner,
# quotes removed): an issue "#N" or a lower-case name. rc 2 + RP_WHY when the ladder or its block cannot be
# read, there is no policy block, or the value is neither form. A ticket with no owner is never opened.
rp_ticket_owner() {
    local blk owner
    RP_WHY=""
    [ -r "$1" ] || { RP_WHY="cannot read the ladder $1"; return 2; }
    rp_block "$1" || return 2
    blk="$RP_BLK"
    [ -n "$blk" ] || { RP_WHY="the ladder $1 has no release_policy block, so no ticket owner"; return 2; }
    owner=$(rp_unq "$(rp_get ticket_owner)")
    [[ "$owner" =~ ^(#[1-9][0-9]*|[a-z][a-z0-9.-]*)$ ]] || { RP_WHY="release_policy.ticket_owner '$owner' is neither #N nor a name"; return 2; }
    printf '%s\n' "$owner"
}

# rp_rollup_ticket LADDER -> stdout: the one issue (#N) whose body holds the red-row checklist
# (release_policy.rollup_ticket when present, else $RP_ROLLUP_CONF, quotes removed). rc 2 + RP_WHY when
# the ladder, its block, or the rollup config cannot be read, the key is absent/duplicated, or the value
# is not #N. Missing or malformed: nothing is written, and known failures say so.
rp_rollup_ticket() {
    local blk raw ticket conf="${RP_ROLLUP_CONF:-}" out rc=0 src="release_policy"
    RP_WHY=""
    [ -r "$1" ] || { RP_WHY="cannot read the ladder $1"; return 2; }
    rp_block "$1" || return 2
    blk="$RP_BLK"
    [ -n "$blk" ] || { RP_WHY="the ladder $1 has no release_policy block, so no rollup ticket"; return 2; }
    raw=$(rp_get rollup_ticket)
    if [ -n "$raw" ]; then
        ticket=$(rp_unq "$raw")
        [ -n "$ticket" ] || { RP_WHY="release_policy has no rollup_ticket"; return 2; }
    else
        src="rollup_config"
        [ -r "$conf" ] || { RP_WHY="cannot read rollup config $conf"; return 2; }
        out=$(awk -- '
            function fail(m) { bad = 1; print "ERR\t" m; exit 2 }
            { l = $0; sub(/\r$/, "", l) }
            l ~ /^[[:space:]]*$/ || l ~ /^[[:space:]]*#/ { next }
            l ~ /^rollup_ticket:[[:space:]]+/ {
                if (seen) fail("duplicate rollup_ticket in rollup config")
                seen = 1
                v = l; sub(/^rollup_ticket:[[:space:]]+/, "", v); sub(/[[:space:]]+$/, "", v)
                val = v
                next
            }
            { fail("unrecognised line in rollup config: " l) }
            END {
                if (bad) exit 2
                if (!seen) fail("rollup config has no rollup_ticket")
                print val
            }
        ' "$conf" 2>&1) || rc=$?
        if [ "$rc" != 0 ]; then
            RP_WHY=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "ERR" { m = $2 } END { print m }')
            [ -n "$RP_WHY" ] || RP_WHY="rollup config $conf could not be read"
            return 2
        fi
        ticket=$(rp_unq "$out")
        [ -n "$ticket" ] || { RP_WHY="rollup config has no rollup_ticket"; return 2; }
    fi
    [[ "$ticket" =~ ^#[1-9][0-9]*$ ]] || { RP_WHY="${src}.rollup_ticket '$ticket' is not #N"; return 2; }
    printf '%s\n' "$ticket"
}

# rp_reds BODY -> stdout: "row<TAB>why" per checklist row between the markers of BODY (a ticket body).
# The block's grammar (the nightly writer, in a later PR, must write exactly this): blank lines aside, its FIRST line is models-nightly@<40-hex>,
# then EITHER one "none red at <same commit>" line (green) OR one or more "- [ ] row on host: why" rows (red), never
# both. Anything else, or a missing part, is rc 2 + RP_WHY (not measured). CRLF is accepted; a ticked [x] row is red.
rp_reds() {
    local out
    RP_WHY=""
    if ! out=$(awk -v b="$RP_BEG" -v e="$RP_END" '
        function fail(m) { bad = 1; print "ERR\t" m; exit 2 }
        { l = $0; sub(/\r$/, "", l) }
        l == b { if (ph != 0) fail("the begin marker is duplicated or out of order"); ph = 1; next }
        l == e { if (ph != 1) fail("the end marker is out of order, duplicated or has no begin"); ph = 2; next }
        ph != 1 || l ~ /^[ \t]*$/ { next }
        cm == "" { if (l !~ /^models-nightly@[0-9a-f]+$/ || length(l) != 55) fail("the block does not start with models-nightly@<40-hex>: " l); cm = substr(l, 16); next }
        l == "none red at " cm { if (nn) fail("the block repeats none red at " cm); nn++; next }
        l ~ /^none red at / { fail("the block says none red at another commit: " l) }
        /^- \[[ x]\] / { s = substr(l, 7); i = index(s, ": ")
            if (l ~ /\t/) fail("a checklist row holds a TAB")
            if (i < 2) fail("unreadable checklist row: " l)
            if (substr(s, i + 2) ~ /^[ \t]*$/) fail("a checklist row has no reason: " l)
            if (substr(s, 1, i - 1) ~ /\\/) fail("a checklist row name holds a backslash")
            nr++; printf "%s\t%s\n", substr(s, 1, i - 1), substr(s, i + 2); next }
        { fail("unknown line in the block: " l) }
        END { if (bad) exit 2
            if (ph != 2) fail("the models nightly block is absent or not closed")
            if (cm == "") fail("the block has no models-nightly@<40-hex> line")
            if (nn && nr) fail("the block holds both none red and checklist rows")
            if (!nn && !nr) fail("the block names neither none red nor a row") }' <<< "$1" 2>&1); then
        RP_WHY=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "ERR" { m = $2 } END { print m }'); RP_WHY=${RP_WHY:-the models nightly block could not be read}; return 2
    fi
    [ -z "$out" ] || printf '%s\n' "$out"
}

# rp_entries LIST STAGE -> sets RP_IDS to the space-separated entry ids the `release_entries` block of LIST
# (contracts/release-ready-v1.yaml) names for STAGE. Strict: rc 2 + RP_WHY on an unknown STAGE, an
# unreadable LIST or block, NO block (a stage with no list is not "no limit"), an id that is not RR-<X><N>,
# or an id named twice in one stage. A check not on its stage's list cannot stop that stage.
# Sets globals, not stdout, so RP_WHY survives: call it in the current shell.
RP_STAGES="merge tag publish"
rp_entries() {
    local out rc id ids seen=" "
    RP_WHY="" RP_IDS=""
    case " $RP_STAGES " in *" $2 "*) ;; *) RP_WHY="unknown stage '$2' (stages: $RP_STAGES)"; return 2 ;; esac
    [ -r "$1" ] || { RP_WHY="cannot read the entry list $1"; return 2; }
    out=$(awk -v block=release_entries -v keys="$RP_STAGES" -f "$RP_AWK_DIR/release_policy_block.awk" "$1" 2>&1)
    rc=$?
    if [ "$rc" != 0 ]; then
        RP_WHY=$(printf '%s\n' "$out" | awk -F '\t' '$1 == "ERR" { print $2; exit }')
        [ -n "$RP_WHY" ] || RP_WHY="the entry list $1 could not be read"
        return 2
    fi
    [ -n "$out" ] || { RP_WHY="$1 has no release_entries block"; return 2; }
    read -r -a ids <<< "$(printf '%s\n' "$out" | awk -F '\t' -v k="$2" '$1 == k { print $2; exit }')"
    for id in "${ids[@]}"; do
        [[ "$id" =~ ^RR-[A-Z][0-9]+$ ]] || { RP_WHY="release_entries.$2: '$id' is not an entry id RR-<X><N>"; return 2; }
        case "$seen" in *" $id "*) RP_WHY="release_entries.$2 names $id twice"; return 2 ;; esac
        seen="$seen$id "
    done
    RP_IDS="${seen# }"; RP_IDS="${RP_IDS% }"
}

release_policy_ladder() {
    local ladder="$1" version="$2" blk since core copy
    RP_APPLIES=0 RP_WHY=""
    if [ ! -r "$ladder" ]; then RP_WHY="cannot read the ladder $ladder"; return 2; fi
    rp_block "$ladder" || return 2
    blk="$RP_BLK"
    if [ -z "$blk" ]; then printf '%s\n' "$ladder"; return 0; fi
    since=$(rp_unq "$(rp_get since)")
    if ! [[ "$since" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        RP_WHY="release_policy.since '$since' is not X.Y.Z"; return 2
    fi
    if ! core=$(rp_core "$version"); then
        RP_WHY="version '$version' is not semver, so the policy's coverage cannot be judged"; return 2
    fi
    if ! rp_ge "$core" "$since"; then printf '%s\n' "$ladder"; return 0; fi
    # One release, one ruling: a per-release entry for a covered version is RED, never merged.
    if awk -v v="$version" -f "$RP_AWK_DIR/release_policy_has_entry.awk" "$ladder"; then
        RP_WHY="emergency_scopes records release $version, which release_policy (since $since) already covers -- one release takes one ruling"
        return 1
    fi
    copy=$(mktemp "${TMPDIR:-/tmp}/ladder-policy.XXXXXX.yaml") || { RP_WHY="mktemp failed"; return 2; }
    if ! RP_N="$(rp_get name)" RP_V="$version" RP_D="$(rp_get date)" RP_Q="$(rp_get quote)" \
            RP_H="$(rp_get hosts)" RP_T="$(rp_get thinking)" \
            awk -f "$RP_AWK_DIR/release_policy_entry.awk" "$ladder" > "$copy"; then
        rm -f "${copy:?}"
        RP_WHY="the ladder has no top-level 'emergency_scopes:' list to carry the policy's entry"
        return 2
    fi
    RP_APPLIES=1
    printf '%s\n' "$copy"
}

# rp_known_failures LADDER REPO -> stdout: the release notes' "Known failures" section for a release the
# policy covers: every ladder.known_red rung with its ticket, then every open issue the models nightly
# opened for a red row ("models-nightly red: <row> on <host>"). Lists; it never judges and never stops a
# release. A nightly list it cannot read is said in the section (not measured), never left out silently.
# rc 2 only when LADDER cannot be read. gh is ${RP_GH:-gh}.
rp_known_failures() {
    local ladder="$1" repo="$2" kr nightly
    [ -r "$ladder" ] || { RP_WHY="cannot read the ladder $ladder"; return 2; }
    kr=$(awk '/^  known_red:[[:space:]]*$/ { f = 1; next }
              f && /^  [^ ]/ { f = 0 }
              f && /^    - rung:/ { r = $3 }
              f && /^      ticket:/ { t = $2; if (t ~ /^".*"$/ || t ~ /^\047.*\047$/) t = substr(t, 2, length(t) - 2); if (r != "") printf "- %s: known red (ladder), %s\n", r, t; r = "" }' "$ladder")
    printf '## Known failures\n\nThese rows are not release gates under the standing release policy (CRUX smoke on lambda and gx10 is the gate). Each has a ticket.\n\n'
    [ -z "$kr" ] || printf '%s\n' "$kr"
    # The rows of the rollup ticket's checklist, then the open per-row tickets of earlier nightlies. A row both
    # name is listed once, under the checklist's ticket. A part that cannot be read is said, never left out.
    local rn view body reds rows="" keys="" old="" bad=0
    if rn=$(rp_rollup_ticket "$ladder") \
        && view=$("${RP_GH:-gh}" issue view "${rn#\#}" --repo "$repo" --json body 2> /dev/null) \
        && body=$(printf '%s' "$view" | jq -j '.body' 2> /dev/null) \
        && reds=$(rp_reds "$body"); then
        rows=$(printf '%s\n' "$reds" | awk -F '\t' -v n="$rn" 'NF == 2 { print "- " $1 ": red in the models nightly, " n }')
        keys=$(printf '%s\n' "$reds" | awk -F '\t' 'NF == 2 { print $1 }')
    else bad=1; fi
    # --limit 1000 is gh's ceiling; a search that fills it may have been cut, so it is not measured.
    if nightly=$("${RP_GH:-gh}" issue list --repo "$repo" --state open --limit 1000 --search '"models-nightly red:" in:title' --json number,title 2> /dev/null) \
        && [ "$(printf '%s' "$nightly" | jq 'length' 2> /dev/null)" -lt 1000 ] 2> /dev/null \
        && old=$(printf '%s' "$nightly" | jq -r '[.[] | select(.title | startswith("models-nightly red: "))] | sort_by(.number)[] | "- \(.title | ltrimstr("models-nightly red: ")): red in the models nightly, #\(.number)"' 2> /dev/null) \
        && { [ -z "$old" ] || old=$(printf '%s\n' "$old" | awk -v ks="$keys" '
            BEGIN { n = split(ks, a, "\n"); for (i = 1; i <= n; i++) skip[a[i]] = 1 }
            { k = $0; sub(/^- /, "", k); sub(/: red in the models nightly, #[0-9]+$/, "", k); if (!(k in skip)) print }'); }; then
        :
    else bad=1; fi
    [ "$bad" = 0 ] || printf -- '- the models nightly'"'"'s red rows could not be read when this release was cut (not measured): see the rollup ticket and the open issues titled "models-nightly red:"\n'
    if [ -n "$rows$old" ]; then printf '%s\n' "$rows" "$old" | awk 'NF'
    elif [ "$bad" = 0 ] && [ -z "$kr" ]; then printf -- '- none\n'; fi
}
