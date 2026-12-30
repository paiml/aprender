#!/usr/bin/env bash
# Case table for scripts/lib/release_policy.sh, the reader of the standing CRUX-smoke release policy
# (`ladder.release_policy`). Each RED row is planted on a copy of the real ladder and asserts its
# reason, so a row cannot pass for the wrong cause. Needs bash and awk only: no yq, no cargo.
# RELEASE_POLICY_LIB points the table at a mutated copy of the library (mutation runs only).
set -euo pipefail
case "${1:-}" in -h|--help) printf "Usage: %s\n" "$0"; exit 2 ;; esac
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/.." && pwd)
. "${RELEASE_POLICY_LIB:-$here/lib/release_policy.sh}" || exit 1
ladder="$root/contracts/model-capability-ladder-v1.yaml"
tmp=$(mktemp -d)
export TMPDIR="$tmp"
trap 'rm -rf "${tmp:?}"' EXIT
fail=0 n=0

# row NAME WANT_RC WANT_APPLIES LADDER VERSION PATTERN
#   rc 0: PATTERN must match a line of the effective ladder; rc 1/2: PATTERN must match RP_WHY.
row() {
    local name="$1" want="$2" wapp="$3" lad="$4" ver="$5" pat="$6" out rc
    n=$((n + 1))
    out=$(release_policy_ladder "$lad" "$ver" 2>&1) && rc=0 || rc=$?
    release_policy_ladder "$lad" "$ver" > /dev/null 2>&1 || true # this shell gets RP_APPLIES/RP_WHY
    if [ "$rc" != "$want" ] || [ "$RP_APPLIES" != "$wapp" ]; then
        printf 'FAIL %s: rc %s (want %s), applies %s (want %s), why: %s\n' "$name" "$rc" "$want" "$RP_APPLIES" "$wapp" "$RP_WHY"
        fail=$((fail + 1)); return 0
    fi
    if [ "$rc" = 0 ]; then
        # When the policy applies, match only the synthesized entry (the first one under the top-level
        # emergency_scopes:). Older per-release entries carry the same lines, so a whole-file match
        # would pass even if the policy's value never reached the entry.
        local hay="$out"
        if [ "$wapp" = 1 ] && [ -f "$out" ]; then
            hay="$tmp/entry.$n"
            awk '/^  emergency_scopes:[ ]*$/ { f = 1; next } f && /^    - / && ++e > 1 { exit } f { print }' "$out" > "$hay"
        fi
        if [ ! -f "$out" ] || ! grep -qE -- "$pat" "$hay"; then
            printf 'FAIL %s: effective ladder %s has no line /%s/\n' "$name" "$out" "$pat"
            fail=$((fail + 1)); return 0
        fi
    elif ! grep -qE -- "$pat" <<< "$RP_WHY"; then
        printf 'FAIL %s: reason "%s" is not /%s/\n' "$name" "$RP_WHY" "$pat"
        fail=$((fail + 1)); return 0
    fi
    printf 'ok   %s (rc %s%s)\n' "$name" "$rc" "${RP_WHY:+: $RP_WHY}"
}

plant() { # plant NAME SED_SCRIPT -> a ladder copy with SED_SCRIPT applied; refuses a no-op plant
    local p="$tmp/$1.yaml"
    sed -e "$2" "$ladder" > "$p"
    if cmp -s "$p" "$ladder"; then echo "PLANT $1 changed nothing" >&2; exit 2; fi
    printf '%s\n' "$p"
}

two="$tmp/two.yaml" # a second, complete policy block placed just before emergency_scopes
awk '/^  release_policy:$/ { inb = 1 } inb && /^  [a-z_]+:/ && !/^  release_policy:$/ { inb = 0 }
     inb && !/^ *#/ { blk = blk $0 "\n" } /^  emergency_scopes:$/ { printf "%s", blk } { print }' "$ladder" > "$two"

# The real ladder: a covered version gets a synthesized entry; an earlier one keeps the ladder as-is.
row real-0.71.0           0 1 "$ladder" 0.71.0      '^      release: "0\.71\.0"$'
row real-0.71.0-rc.1      0 1 "$ladder" 0.71.0-rc.1 '^      release: "0\.71\.0-rc\.1"$'
row real-0.72.3-name      0 1 "$ladder" 0.72.3      '^    - name: crux-smoke$'
row real-thinking         0 1 "$ladder" 0.72.3      '^      thinking: \["off", "on"\]$'
row real-hosts            0 1 "$ladder" 0.72.3      '^      hosts: \[lambda, gx10\]$'
row real-quote-verbatim   0 1 "$ladder" 0.71.0      '^      quote: .*"from 0\.71 on, a release ships on CRUX smoke on lambda and gx10 GPU\.'
row real-1.0.0            0 1 "$ladder" 1.0.0       '^      release: "1\.0\.0"$'
row real-0.70.2-uncovered 0 0 "$ladder" 0.70.2      '^  release_policy:$'
row real-0.70.10-numeric  0 0 "$ladder" 0.70.10     '^  release_policy:$'
row real-0.9.99-numeric   0 0 "$ladder" 0.9.99      '^  release_policy:$'
# Unjudgeable input is rc 2 (not measured), never "no policy".
row version-not-semver    2 0 "$ladder" v0.71        'not semver'
row version-empty         2 0 "$ladder" ""           'not semver'
row ladder-missing        2 0 "$tmp/none.yaml" 0.71.0 'cannot read the ladder'
row no-policy-block       0 0 "$(plant nopol '/^  release_policy:/,/^    release_notes:/d')" 0.71.0 '^  emergency_scopes:$'
# One release, one ruling.
row per-release-entry     1 0 "$(plant dup 's/^      release: "0\.70\.1"$/      release: "0.71.0"/')" 0.71.0 'one release takes one ruling'
row per-release-rc-entry  1 0 "$(plant duprc 's/^      release: "0\.70\.1"$/      release: "0.72.0-rc.1"/')" 0.72.0-rc.1 'one release takes one ruling'
row per-release-single    1 0 "$(plant dupsq "s/^      release: \"0\\.70\\.1\"\$/      release: '0.71.0'/")" 0.71.0 'one release takes one ruling'
row per-release-bare      1 0 "$(plant dupbare 's/^      release: "0\.70\.1"$/      release: 0.71.0/')" 0.71.0 'one release takes one ruling'
row per-release-comment   1 0 "$(plant dupcm 's/^      release: "0\.70\.1"$/      release: "0.71.0"  # planted/')" 0.71.0 'one release takes one ruling'
row per-release-key-first 1 0 "$(plant dupkf 's/^      release: "0\.70\.1"$/    - release: "0.71.0"/')" 0.71.0 'one release takes one ruling'
row per-release-two-blanks 1 0 "$(plant dup2b 's/^      release: "0\.70\.1"$/      release:  "0.71.0"/')" 0.71.0 'one release takes one ruling'
row per-release-tab 1 0 "$(plant dup2t 's/^      release: "0\.70\.1"$/      release:\t"0.71.0"/')" 0.71.0 'one release takes one ruling'
row per-release-final-vs-rc 1 0 "$(plant duprcf 's/^      release: "0\.70\.1"$/      release: "0.71.0"/')" 0.71.0-rc.1 'one release takes one ruling'
row per-release-rc-vs-final 1 0 "$(plant dupfrc 's/^      release: "0\.70\.1"$/      release: "0.72.0-rc.1"/')" 0.72.0 'one release takes one ruling'
row per-release-other-patch 0 1 "$(plant dupop 's/^      release: "0\.70\.1"$/      release: "0.71.1-rc.1"/')" 0.71.0 '^      release: "0\.71\.0"$'
# A block the strict reader cannot read is rc 2 with its reason.
row since-not-xyz         2 0 "$(plant since 's/^    since: "0\.71\.0"$/    since: "0.71"/')" 0.71.0 "since '0\.71' is not X\.Y\.Z"
row since-single-quoted   0 1 "$(plant ssq "s/^    since: \"0\\.71\\.0\"\$/    since: '0.71.0'/")" 0.71.0 '^      release: "0\.71\.0"$'
row unknown-key           2 0 "$(plant unk 's/^    larger_rows: nightly$/    larger_rowz: nightly/')" 0.71.0 'unknown key in release_policy: larger_rowz'
row missing-key           2 0 "$(plant miss '/^    red_row_needs: ticket$/d')" 0.71.0 'release_policy has no red_row_needs'
row missing-owner         2 0 "$(plant miso '/^    ticket_owner: /d')" 0.71.0 'release_policy has no ticket_owner'
row duplicate-key         2 0 "$(plant dkey 's/^    larger_rows: nightly$/    larger_rows: nightly\n    larger_rows: release/')" 0.71.0 'duplicate key in release_policy: larger_rows'
row empty-value           2 0 "$(plant empty 's/^    hosts: .*$/    hosts: /')" 0.71.0 'empty value for release_policy\.hosts'
row unquoted-hash         2 0 "$(plant uqh 's/^    ticket_owner: .*$/    ticket_owner: #3598/')" 0.71.0 'unquoted # in release_policy\.ticket_owner'
row trailing-comment      2 0 "$(plant tc 's/^    larger_rows: nightly$/    larger_rows: nightly # was release/')" 0.71.0 'unquoted # in release_policy\.larger_rows'
row quoted-hash-kept      0 1 "$(plant qh 's/^    quote: .*$/    quote: "a #1 b"/')" 0.71.0 '^      quote: "a #1 b"$'
row tab-hash              2 0 "$(plant th 's/^    larger_rows: nightly$/    larger_rows: nightly\t# was release/')" 0.71.0 'unquoted # in release_policy\.larger_rows'
row comment-after-quoted  2 0 "$(plant caq 's/^    ticket_owner: .*$/    ticket_owner: "#3598" # owner/')" 0.71.0 'quoted release_policy\.ticket_owner does not close'
row single-quoted-hash    0 1 "$(plant sqh "s/^    quote: .*\$/    quote: 'see #5'/")" 0.71.0 "^      quote: 'see #5'\$"
row unclosed-quote        2 0 "$(plant ucq 's/^    ticket_owner: .*$/    ticket_owner: "#3598/')" 0.71.0 'quoted release_policy\.ticket_owner does not close'
row early-close-quote     2 0 "$(plant ecq 's/^    quote: .*$/    quote: "a"b"/')" 0.71.0 'quoted release_policy\.quote does not close'
row quoted-trailing-blank 0 1 "$(plant qtb 's/^    quote: .*$/    quote: "x y"  \t/')" 0.71.0 '^      quote: "x y"$'
row unreadable-line       2 0 "$(plant unread 's/^    hosts: .*$/    - hosts: [lambda]/')" 0.71.0 'unreadable line in release_policy'
row two-blocks            2 0 "$two" 0.71.0 '2 release_policy blocks'
row header-comment        2 0 "$(plant hc 's/^  release_policy:$/  release_policy: # note/')" 0.71.0 'unreadable release_policy header'
row header-indent         2 0 "$(plant hi 's/^  release_policy:$/    release_policy:/')" 0.71.0 'unreadable release_policy header'
row key-after-blank-line  2 0 "$(plant bl 's/^    larger_rows: nightly$/\n    larger_rowz: nightly/')" 0.71.0 'unknown key in release_policy: larger_rowz'
row no-emergency-list     2 0 "$(plant noel 's/^  emergency_scopes:$/  emergency_scopez:/')" 0.71.0 "no top-level 'emergency_scopes:' list"
row hosts-carried         0 1 "$(plant h 's/^    hosts: .*$/    hosts: [gx10]/')" 0.71.0 '^      hosts: \[gx10\]$'
row backslash-kept        0 1 "$(plant bs 's/^    quote: .*$/    quote: "a\\\\nb"/')" 0.71.0 '^      quote: "a\\\\nb"$'
# A synthesized copy that cannot be written is rc 2, never the uncovered ladder.
TMPDIR="$tmp/no-such-dir" row mktemp-failed 2 0 "$ladder" 0.71.0 'mktemp failed'

# rp_known_failures: the release notes' known-failures list. A gh stub answers the rollup ticket's view (KF_VIEW,
# a JSON body; KF_VIEW_FAIL=1 fails it) and the nightly issue search (KF_JSON; KF_FAIL=1 fails it).
A=$(printf "a%.0s" $(seq 40)); B=$(printf "b%.0s" $(seq 40))
cat > "$tmp/gh" <<'GH'
#!/usr/bin/env bash
if [ "$1 $2" = "issue view" ]; then
    [ "${KF_VIEW_FAIL:-}" != 1 ] || exit 1
    printf '%s\n' "${KF_VIEW:-{\"body\":\"<!-- models-nightly-reds:begin -->\\nmodels-nightly@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\nnone red at aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\n<!-- models-nightly-reds:end -->\\n\"\}}"
    exit 0
fi
[ "${KF_FAIL:-}" != 1 ] || exit 1
printf '%s\n' "$KF_JSON"
GH
chmod +x "$tmp/gh"
# kf NAME WANT_RC LADDER ISSUES-JSON FAIL PATTERN [FORBID]   (KFV, KFVF in the environment: the rollup view)
kf() {
    local out rc
    n=$((n + 1))
    out=$(RP_GH="$tmp/gh" KF_JSON="$4" KF_FAIL="$5" KF_VIEW="${KFV:-}" KF_VIEW_FAIL="${KFVF:-}" rp_known_failures "$3" o/r 2>&1) && rc=0 || rc=$?
    if [ "$rc" != "$2" ] || ! grep -qE -- "$6" <<< "$out" || { [ -n "${7:-}" ] && grep -qE -- "$7" <<< "$out"; }; then
        printf 'FAIL %s: rc %s (want %s), output:\n%s\n' "$1" "$rc" "$2" "$out"; fail=$((fail + 1)); return 0
    fi
    printf 'ok   %s (rc %s)\n' "$1" "$rc"
}
kf kf-known-red-listed      0 "$ladder" '[]' "" '^- qwen35-0\.8b-q4km: known red \(ladder\), #4030$' 'not measured'
kf kf-nightly-rows-listed   0 "$ladder" '[{"number":12,"title":"models-nightly red: fx-1 on gx10"},{"number":9,"title":"models-nightly red: lane on all"}]' "" \
    '^- lane on all: red in the models nightly, #9$'
kf kf-nightly-sorted        0 "$ladder" '[{"number":12,"title":"models-nightly red: fx-1 on gx10"},{"number":9,"title":"models-nightly red: lane on all"}]' "" \
    '^- fx-1 on gx10: red in the models nightly, #12$'
kf kf-other-issue-not-listed 0 "$ladder" '[{"number":3,"title":"something about models-nightly red: x"}]' "" '^- qwen35' '#3$'
kf kf-unread-said           0 "$ladder" '[]' 1 'could not be read when this release was cut \(not measured\)' '^- none$'
kf kf-none                  0 "$(plant nokr '/^  known_red:$/,/^      ruling:/d')" '[]' "" '^- none$' 'known red'
kf kf-ladder-missing        2 "$tmp/none.yaml" '[]' "" '^$|.*' 'Known failures'
# A search that fills gh's 1000-row ceiling may have been cut: not measured, never a short list.
kf kf-full-search-unread    0 "$ladder" "$(jq -nc '[range(1000) | {number: (. + 1), title: "models-nightly red: r\(.) on gx10"}]')" "" \
    'could not be read when this release was cut \(not measured\)' 'red in the models nightly'
kf kf-999-rows-listed       0 "$ladder" "$(jq -nc '[range(999) | {number: (. + 1), title: "models-nightly red: r\(.) on gx10"}]')" "" \
    '^- r998 on gx10: red in the models nightly, #999$' 'not measured'
# the rollup ticket's checklist: its rows are listed under #9392; a row an old per-row ticket also names is listed once
# The rollup body grammar (rp_reds): the begin marker, then models-nightly@<40-hex>, then EITHER "none red at <same
# 40-hex>" (green) OR checklist rows; the end marker. kv wraps a block as the issue JSON; nm wraps the lines.
kv() { jq -nc --arg b "$1" '{body:$b}'; }
nm() { printf '<!-- models-nightly-reds:begin -->\n%s\n<!-- models-nightly-reds:end -->\n' "$1"; }
NK=$(plant nokr '/^  known_red:$/,/^      ruling:/d')
NOT='could not be read when this release was cut \(not measured\)'
KFV=$(kv "$(nm "models-nightly@$A
- [ ] fx-1 on gx10: why")") \
    kf kf-rollup-row-listed 0 "$ladder" '[]' "" '^- fx-1 on gx10: red in the models nightly, #9392$' 'not measured'
KFV=$(kv "$(nm "models-nightly@$A
- [ ] fx-1 on gx10: why")") \
    kf kf-rollup-row-listed-once 0 "$ladder" '[{"number":12,"title":"models-nightly red: fx-1 on gx10"}]' "" \
    '^- fx-1 on gx10: red in the models nightly, #9392$' '#12'
KFV=$(kv "$(nm "models-nightly@$A
- [ ] fx-1 on gx10: why
- [x] fx-2 on mini: ticked is red too")") \
    kf kf-rollup-two-rows-red 0 "$NK" '[]' "" '^- fx-2 on mini: red in the models nightly, #9392$' 'not measured'
KFV=$(kv "$(nm "models-nightly@$A
none red at $A")") \
    kf kf-rollup-green-none 0 "$NK" '[]' "" '^- none$' 'not measured'
KFVF=1 kf kf-rollup-unread-said 0 "$ladder" '[]' "" "$NOT" '^- none$'
# Each malformed block is "not measured": the rows and "- none" are both absent.
KFV=$(kv "$(nm "")") \
    kf kf-empty-block-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@$A")") \
    kf kf-only-commit-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@aaaaaaaa")") \
    kf kf-truncated-commit-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@$A
hello there")") \
    kf kf-unknown-text-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@$A
none red at $B")") \
    kf kf-none-red-other-commit-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@$A
none red at $A
- [ ] fx-1 on gx10: why")") \
    kf kf-both-forms-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "- [ ] fx-1 on gx10: why")") \
    kf kf-red-without-commit-line-not-measured 0 "$NK" '[]' "" "$NOT" '^- fx-1 on gx10'
KFV=$(kv "$(nm "models-nightly@aaaaaaaa
- [ ] fx-1 on gx10: why")") \
    kf kf-short-commit-not-measured 0 "$NK" '[]' "" "$NOT" '^- fx-1 on gx10'
KFV=$(kv "$(nm "models-nightly@$A
none red at $A
hello there")") \
    kf kf-none-red-plus-unknown-not-measured 0 "$NK" '[]' "" "$NOT" '^- none$'
KFV=$(kv "$(nm "models-nightly@$A
none red at $B
- [ ] fx-1 on gx10: why")") \
    kf kf-none-red-other-with-row-not-measured 0 "$NK" '[]' "" "$NOT" '^- fx-1 on gx10'
KFV=$(kv "$(printf '<!-- models-nightly-reds:begin -->\nmodels-nightly@%s\n- [ ] fx-1 on gx10: why' "$A")") \
    kf kf-rollup-unclosed-said 0 "$ladder" '[]' "" "$NOT" '^- none$'
# A row the readers cannot carry exactly is refused (not measured), never dropped: a TAB anywhere in the row line
# (the readers keep only two-field lines), or a backslash in the row name (awk -v reads it as an escape, so it
# would skip the wrong old ticket).
TB=$(printf '\t')
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] fx-1 on gx10: boom%s tail' "$A" "$TB")")") kf kf-row-tab-in-why-not-measured 0 "$NK" '[]' "" "$NOT" 'red in the models nightly|^- none$'
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] fx-1%s on gx10: why' "$A" "$TB")")") kf kf-row-tab-in-name-not-measured 0 "$NK" '[]' "" "$NOT" 'red in the models nightly|^- none$'
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] fx-1 on gx10: why%s' "$A" "$TB")")") kf kf-row-trailing-tab-not-measured 0 "$NK" '[]' "" "$NOT" 'red in the models nightly|^- none$'
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] a\\nb on gx10: why' "$A")")") kf kf-row-backslash-not-measured 0 "$NK" '[]' "" "$NOT" 'red in the models nightly|^- none$'
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] a\\nb on gx10: why' "$A")")") kf kf-row-backslash-keeps-old-ticket 0 "$NK" '[{"number":12,"title":"models-nightly red: a"}]' "" '^- a: red in the models nightly, #12$'
# Multi-row dedup exercises multiline keys in awk -v ks="$keys"; missing/bad rollup_ticket fails closed with no stderr leak.
KFV=$(kv "$(nm "$(printf 'models-nightly@%s\n- [ ] fx-1 on gx10: w1\n- [x] fx-2 on mini: w2' "$A")")") \
    kf kf-rollup-multi-row-dedup 0 "$NK" '[{"number":12,"title":"models-nightly red: fx-1 on gx10"},{"number":13,"title":"models-nightly red: fx-2 on mini"},{"number":14,"title":"models-nightly red: fx-3 on host3"}]' "" '^- fx-3 on host3: red in the models nightly, #14$' '#12|#13|not measured'
printf '# empty\n' > "$tmp/rollup-empty.conf"
printf 'rollup_ticket: "#0"\n' > "$tmp/rollup-zero.conf"
printf "rollup_ticket: '#42'\n" > "$tmp/rollup-sq.conf"
printf 'rollup_ticket: models-team\n' > "$tmp/rollup-name.conf"
printf 'rollup_ticket: "#9392"\nrollup_ticket: "#9393"\n' > "$tmp/rollup-dup.conf"
printf 'other_key: "#9392"\n' > "$tmp/rollup-unk.conf"
printf 'rollup_ticket: "#9392"\r\n' > "$tmp/rollup-crlf.conf"
printf 'rollup_ticket: ""\n' > "$tmp/rollup-empty-val.conf"
printf 'rollup_ticket: "#9392" # note\n' > "$tmp/rollup-inline.conf"
printf 'rollup_ticket: ERR\tspoof\nother_key: "#9392"\n' > "$tmp/rollup-err-spoof.conf"
RP_ROLLUP_CONF="$tmp/rollup-empty.conf" kf kf-rollup-missing-ticket 0 "$ladder" '[]' "" "$NOT" 'rollup_ticket|^- none$'
RP_ROLLUP_CONF="$tmp/rollup-zero.conf"  kf kf-rollup-bad-ticket     0 "$ladder" '[]' "" "$NOT" 'rollup_ticket|^- none$'
RP_ROLLUP_CONF="$tmp/rollup-none.conf"  kf kf-rollup-missing-conf   0 "$ladder" '[]' "" "$NOT" 'rollup_ticket|^- none$'

# rp_rollup_ticket: rc 0 stdout, rc 2 + RP_WHY, zero stderr.
rt() {
    local out err="$tmp/rt.err.$((++n))" rc got
    out=$(rp_rollup_ticket "$3" 2> "$err") && rc=0 || rc=$?
    rp_rollup_ticket "$3" > /dev/null 2>> "$err" || true
    if [ "$rc" != "$2" ] || [ -s "$err" ] || { [ "$rc" = 0 ] && got="$out" || got="$RP_WHY"; ! grep -qE -- "$4" <<< "$got"; }; then
        printf 'FAIL %s: rc %s (want %s), out "%s", why "%s", err "%s"\n' "$1" "$rc" "$2" "$out" "$RP_WHY" "$(cat "$err")"; fail=$((fail + 1)); return 0
    fi
    printf 'ok   %s (rc %s%s)\n' "$1" "$rc" "${RP_WHY:+: $RP_WHY}"
}
rt rollup-real           0 "$ladder" '^#9392$'
RP_ROLLUP_CONF="$tmp/rollup-sq.conf"        rt rollup-single-quoted  0 "$ladder" '^#42$'
RP_ROLLUP_CONF="$tmp/rollup-crlf.conf"      rt rollup-conf-crlf      0 "$ladder" '^#9392$'
RP_ROLLUP_CONF="$tmp/rollup-empty.conf"     rt rollup-missing        2 "$ladder" 'rollup config has no rollup_ticket'
RP_ROLLUP_CONF="$tmp/rollup-empty-val.conf" rt rollup-conf-empty-val 2 "$ladder" 'rollup config has no rollup_ticket'
RP_ROLLUP_CONF="$tmp/rollup-inline.conf"    rt rollup-conf-inline    2 "$ladder" 'rollup_config\.rollup_ticket .* is not #N'
RP_ROLLUP_CONF="$tmp/rollup-err-spoof.conf" rt rollup-conf-err-spoof 2 "$ladder" 'unrecognised line in rollup config'
RP_ROLLUP_CONF="$tmp/rollup-none.conf"      rt rollup-conf-missing   2 "$ladder" 'cannot read rollup config'
RP_ROLLUP_CONF="$tmp/rollup-dup.conf"       rt rollup-conf-dup       2 "$ladder" 'duplicate rollup_ticket'
RP_ROLLUP_CONF="$tmp/rollup-unk.conf"       rt rollup-conf-unknown   2 "$ladder" 'unrecognised line in rollup config'
RP_ROLLUP_CONF="$tmp/rollup-zero.conf"      rt rollup-zero           2 "$ladder" "rollup_ticket '#0' is not #N"
RP_ROLLUP_CONF="$tmp/rollup-name.conf"      rt rollup-name           2 "$ladder" "rollup_ticket 'models-team' is not #N"
rt rollup-ladder-override 0 "$(plant rlov '/^    ticket_owner:/a\    rollup_ticket: "#77"')" '^#77$'
rt rollup-ladder-empty    2 "$(plant rlemp '/^    ticket_owner:/a\    rollup_ticket: ""')" 'release_policy has no rollup_ticket'
rt rollup-no-block       2 "$(plant rtnopol '/^  release_policy:/,/^    release_notes:/d')" 'no release_policy block, so no rollup ticket'
rt rollup-ladder-missing 2 "$tmp/none.yaml" 'cannot read the ladder'

# rp_reds: CRLF, duplicate/out-of-order markers, duplicate none-red, empty name/reason, ERR row name.
reds() {
    local out rc got; n=$((n + 1))
    if out=$(rp_reds "$3" 2>&1); then rc=0; else rc=$?; fi
    rp_reds "$3" > /dev/null 2>&1 || true
    if [ "$rc" != "$2" ] || { [ "$rc" = 0 ] && got="$out" || got="$RP_WHY"; ! grep -qE -- "$4" <<< "$got"; }; then
        printf 'FAIL %s: rc %s (want %s), out "%s", why "%s"\n' "$1" "$rc" "$2" "$out" "$RP_WHY"; fail=$((fail + 1)); return 0
    fi
    printf 'ok   %s (rc %s%s)\n' "$1" "$rc" "${RP_WHY:+: $RP_WHY}"
}
reds reds-crlf-red          0 "$(printf '<!-- models-nightly-reds:begin -->\r\nmodels-nightly@%s\r\n- [ ] fx-1 on gx10: why\r\n<!-- models-nightly-reds:end -->\r\n' "$A")" '^fx-1 on gx10	why$'
reds reds-crlf-green        0 "$(printf '<!-- models-nightly-reds:begin -->\r\nmodels-nightly@%s\r\nnone red at %s\r\n<!-- models-nightly-reds:end -->\r\n' "$A" "$A")" '^$'
reds reds-dup-begin         2 "$(printf '<!-- models-nightly-reds:begin -->\n<!-- models-nightly-reds:begin -->\nmodels-nightly@%s\nnone red at %s\n<!-- models-nightly-reds:end -->\n' "$A" "$A")" 'begin marker is duplicated'
reds reds-end-before-begin  2 "$(printf '<!-- models-nightly-reds:end -->\n<!-- models-nightly-reds:begin -->\nmodels-nightly@%s\nnone red at %s\n<!-- models-nightly-reds:end -->\n' "$A" "$A")" 'end marker is out of order'
reds reds-dup-end           2 "$(printf '<!-- models-nightly-reds:begin -->\nmodels-nightly@%s\nnone red at %s\n<!-- models-nightly-reds:end -->\n<!-- models-nightly-reds:end -->\n' "$A" "$A")" 'end marker is out of order'
reds reds-dup-none-red      2 "$(nm "$(printf 'models-nightly@%s\nnone red at %s\nnone red at %s' "$A" "$A" "$A")")" 'repeats none red'
reds reds-empty-row-name    2 "$(nm "$(printf 'models-nightly@%s\n- [ ] : why' "$A")")" 'unreadable checklist row'
reds reds-empty-reason      2 "$(nm "$(printf 'models-nightly@%s\n- [ ] fx-1 on gx10: ' "$A")")" 'has no reason'
reds reds-err-row-then-fail 2 "$(nm "$(printf 'models-nightly@%s\n- [ ] ERR: ok\nbogus line' "$A")")" 'unknown line in the block: bogus line'

# rp_ticket_owner: the one owner every nightly red-row ticket names. No owner, no ticket.
# own NAME WANT_RC LADDER PATTERN  (rc 0: PATTERN matches stdout; rc 2: PATTERN matches RP_WHY)
own() {
    local out rc got
    n=$((n + 1))
    out=$(rp_ticket_owner "$3" 2>&1) && rc=0 || rc=$?
    rp_ticket_owner "$3" > /dev/null 2>&1 || true # this shell gets RP_WHY
    if [ "$rc" != "$2" ] || { [ "$rc" = 0 ] && got="$out" || got="$RP_WHY"; ! grep -qE -- "$4" <<< "$got"; }; then
        printf 'FAIL %s: rc %s (want %s), out "%s", why "%s"\n' "$1" "$rc" "$2" "$out" "$RP_WHY"; fail=$((fail + 1)); return 0
    fi
    printf 'ok   %s (rc %s%s)\n' "$1" "$rc" "${RP_WHY:+: $RP_WHY}"
}
own owner-real            0 "$ladder" '^#3598$'
own owner-name            0 "$(plant oname 's/^    ticket_owner: .*$/    ticket_owner: models-team/')" '^models-team$'
own owner-single-quoted   0 "$(plant osq "s/^    ticket_owner: .*\$/    ticket_owner: '#42'/")" '^#42$'
own owner-missing         2 "$(plant omiss '/^    ticket_owner: /d')" 'release_policy has no ticket_owner'
own owner-empty-issue     2 "$(plant ozero 's/^    ticket_owner: .*$/    ticket_owner: "#0"/')" "ticket_owner '#0' is neither"
own owner-two-words       2 "$(plant otwo 's/^    ticket_owner: .*$/    ticket_owner: "Some One"/')" "ticket_owner 'Some One' is neither"
own owner-no-block        2 "$(plant onopol '/^  release_policy:/,/^    release_notes:/d')" 'no release_policy block, so no ticket owner'
own owner-ladder-missing  2 "$tmp/none.yaml" 'cannot read the ladder'

echo "release_policy self-test: $n rows, $fail failed"
[ "$fail" = 0 ]
