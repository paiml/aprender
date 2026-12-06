#!/usr/bin/env bash
# tag_publish_andon.sh -- a tag that is not on crates.io is not a release (PMAT-5306)
#
#   bash scripts/release/tag_publish_andon.sh --repo DIR --state DIR --inbox FILE --escalate FILE (--page-target T ... | --page-dry) [--window-min 120] [--max-gap-min 45] [--since ISO8601Z] [--trigger-cmd CMD] [--trigger-cooldown-min 30] [--trigger-timeout-sec 60] [--trigger-dry]
#
# Operator ruling 2026-10-30: "a release = the version is on crates.io and passed the clean-container smoke. A tag alone is
# not a release. A tag not on crates.io within 2 h of push is an andon that pages Noah live."
# For every v<semver> tag (no pre-release) pushed at or after --since and older than --window-min: crate `aprender` must show
# that version on crates.io. Absent = ANDON: an inbox line EVERY run while open, an escalate line and a live page ONCE per tag.
# When --trigger-cmd is configured (DP-8), an open andon ALSO invokes the release resource actuator (rate-limited by
# --trigger-cooldown-min, default 30; bounded per tag by --trigger-timeout-sec, default 60) with TAG_ANDON_{TAG,VERSION,CRATE,REPO,AGE_MIN} exported; stamp is written ONLY on rc=0.
# A crates.io read that fails is NOT_MEASURED: inbox line, exit 2, no page, no decision.
# A page is stamped (once per tag) ONLY when at least one --page-target (verified with tmux has-session) accepted it; otherwise an inbox
# line "PAGE UNDELIVERED <tag>" is written and the next run retries.
# Exit 0 all clear, 1 andon fired or open, 2 usage / not measured, 3 another run holds the lock.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 2
CRATE=aprender
repo="" state="" inbox="" esc="" win=120 gap=45 since=2026-10-30T00:00:00Z dry=0 targets=()
trigger_cmd="" trigger_set=0 trigger_cooldown=30 trigger_timeout=60 trigger_dry=0 trigger_argv=()
usage() { printf 'tag_publish_andon: %s\n' "$*" >&2; exit 2; }
say() { printf 'tag_publish_andon: %s\n' "$*"; }
inbox_line() {
    local t; t=$(date -u +%H:%MZ) # bashrs disable-line=DET002
    printf '%s | tag-andon | PMAT-5306 | %s\n' "$t" "$1" | cut -c1-300 >> "$inbox" 2> /dev/null || true
}
while [ $# -gt 0 ]; do
    case "$1" in
        --repo) [ $# -ge 2 ] || usage "--repo needs a value"; repo=$2; shift 2 ;;
        --state) [ $# -ge 2 ] || usage "--state needs a value"; state=$2; shift 2 ;;
        --inbox) [ $# -ge 2 ] || usage "--inbox needs a value"; inbox=$2; shift 2 ;;
        --escalate) [ $# -ge 2 ] || usage "--escalate needs a value"; esc=$2; shift 2 ;;
        --window-min) [ $# -ge 2 ] || usage "--window-min needs a value"; win=$2; shift 2 ;;
        --max-gap-min) [ $# -ge 2 ] || usage "--max-gap-min needs a value"; gap=$2; shift 2 ;;
        --since) [ $# -ge 2 ] || usage "--since needs a value"; since=$2; shift 2 ;;
        --page-target) [ $# -ge 2 ] || usage "--page-target needs a value"; targets+=("$2"); shift 2 ;;
        --page-dry) dry=1; shift ;;
        --trigger-cmd) [ $# -ge 2 ] || usage "--trigger-cmd needs a value"; trigger_set=1; trigger_cmd=$2; shift 2 ;;
        --trigger-cooldown-min) [ $# -ge 2 ] || usage "--trigger-cooldown-min needs a value"; trigger_cooldown=$2; shift 2 ;;
        --trigger-timeout-sec) [ $# -ge 2 ] || usage "--trigger-timeout-sec needs a value"; trigger_timeout=$2; shift 2 ;;
        --trigger-dry) trigger_dry=1; shift ;;
        *) usage "unknown argument: $1" ;;
    esac
done
[ -d "${repo:-/nonexistent}" ] && [ -n "$state" ] && [ -n "$inbox" ] && [ -n "$esc" ] || usage "--repo DIR --state DIR --inbox FILE --escalate FILE are required"
[ "$dry" = 1 ] || [ "${#targets[@]}" -gt 0 ] || usage "--page-target T (repeatable) is required unless --page-dry"
pstamp=paged-; [ "$dry" = 0 ] || pstamp=dry-paged- # a --page-dry run never writes the live page stamp, so it cannot suppress a real page
tstamp=triggered-; [ "$trigger_dry" = 0 ] || tstamp=dry-triggered- # a --trigger-dry run never writes the live trigger stamp, so it cannot suppress a real trigger
[[ $win =~ ^[0-9]+$ ]] || usage "bad --window-min '$win'"
[[ $gap =~ ^[0-9]+$ ]] || usage "bad --max-gap-min '$gap'"
[[ $trigger_cooldown =~ ^[0-9]+$ ]] || usage "bad --trigger-cooldown-min '$trigger_cooldown'"
[[ $trigger_timeout =~ ^[1-9][0-9]*$ ]] || usage "bad --trigger-timeout-sec '$trigger_timeout'"
if [ "$trigger_set" = 1 ]; then
    [[ $trigger_cmd != *$'\n'* ]] || usage "bad --trigger-cmd: newline not allowed"
    if [[ $trigger_cmd == */* ]] && [ -f "$trigger_cmd" ] && [ -x "$trigger_cmd" ]; then
        trigger_argv=("$trigger_cmd")
    else
        read -r -a trigger_argv <<< "$trigger_cmd"
        [ "${#trigger_argv[@]}" -gt 0 ] || usage "bad --trigger-cmd: empty"
        t_exe=${trigger_argv[0]}
        case "$t_exe" in
            */*) [ -f "$t_exe" ] && [ -x "$t_exe" ] || usage "bad --trigger-cmd '$t_exe': not an executable file" ;;
            *) type -P -- "$t_exe" > /dev/null 2>&1 || usage "bad --trigger-cmd '$t_exe': command not found" ;;
        esac
    fi
fi
since_s=$(date -u -d "$since" +%s 2> /dev/null) || usage "bad --since '$since'"
# shellcheck source=scripts/release/lib_crates_io.sh
. "$HERE/lib_crates_io.sh" || usage "cannot source lib_crates_io.sh"
install -d -- "$state" || usage "cannot create $state"
install -d -- "$(dirname "$esc")" || usage "cannot create the escalate dir"
exec 9> "${state:?}/.lock"
flock -n 9 || { say "another run holds the lock: nothing done"; exit 3; }
G() { git -C "$repo" "$@"; }

# SUPERSEDED_TAGS: abandoned / superseded tags that will never be published (named, dated, reasoned, ruling-referenced; exact match only).
# Entry = "tag|YYYY-MM-DD|reason|ruling". A new entry is an operator ruling.
# An entry lacking its tag, a YYYY-MM-DD date, a reason, or a ruling reference is refused (exit 2), never half-applied.
SUPERSEDED_TAGS=(
    'v0.72.4|2026-11-13|superseded by 0.72.5, not published|operator ruling 2026-11-13 06:57Z'
    'v0.75.1|2026-11-21|abandoned; v0.75.3 is the real cut|operator ruling w076 (v0.75.3 cut)'
    'v0.75.2|2026-11-21|abandoned; v0.75.3 is the real cut|operator ruling w076 (v0.75.3 cut)'
)
superseded_tag() { # superseded_tag TAG: rc 0 when TAG equals an exemption entry's tag, whole string (v0.72.40 and v0.72.4-rc never match)
    local e t
    for e in "${SUPERSEDED_TAGS[@]}"; do t=${e%%|*}; [ "$t" = "$1" ] && return 0; done
    return 1
}
for e in "${SUPERSEDED_TAGS[@]}"; do
    IFS='|' read -r e_tag e_date e_reason e_ruling <<< "$e"
    [[ $e_tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] && [[ $e_date =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] && date -u -d "$e_date" > /dev/null 2>&1 \
        && [ -n "${e_reason// /}" ] && [ -n "${e_ruling// /}" ] || usage "bad exemption entry '$e': need tag|YYYY-MM-DD|reason|ruling"
done

# page_text: quotes, backticks, $, ! and backslashes stripped (tmux send-keys / echo safe), <= 240 chars (merge-drought precedent)
page_text() { printf '%s' "$1" | tr -d "'\"\`\$!\\\\" | tr '\n' ' ' | cut -c1-240; }
page() { # page LINE: rc 0 only when at least one --page-target accepted it. Each target is verified with tmux has-session first;
    # a target whose name is "apr:cop" style is a bare shell (echo only), any other is a claude TUI (send-keys -l, then Enter). --page-dry prints.
    # "aprender-flow-relay-free" is the sender label merge-drought.sh pages with, so both andons read alike in the cop window
    local msg tgt delivered=0; msg="OPERATOR-FACING ESCALATION aprender-flow-relay-free $(page_text "$1")"
    if [ "$dry" = 1 ] && [ "${#targets[@]}" -eq 0 ]; then echo "PAGE (dry): $msg"; return 0; fi
    for tgt in "${targets[@]}"; do
        if [ "$dry" = 1 ]; then echo "PAGE $tgt: $msg"; delivered=1; continue; fi
        tmux has-session -t "${tgt%%:*}" > /dev/null 2>&1 || { say "page target $tgt: no such tmux session"; continue; }
        case "$tgt" in
            apr:cop) tmux send-keys -t "$tgt" "echo '$msg'" Enter > /dev/null 2>&1 && delivered=1 ;;
            *) tmux send-keys -t "$tgt" -l "$msg" > /dev/null 2>&1 && tmux send-keys -t "$tgt" Enter > /dev/null 2>&1 && delivered=1 ;;
        esac
    done
    [ "$delivered" = 1 ]
}
trigger_due() { # trigger_due TAG: rc 0 when no valid stamp exists or --trigger-cooldown-min has elapsed since last trigger
    local stamp="$state/$tstamp$1" prev=""
    [ -s "$stamp" ] || return 0
    IFS= read -r prev < "$stamp" 2> /dev/null || [ -n "$prev" ] || return 0
    [[ $prev =~ ^[0-9]+$ ]] || return 0
    [ $((now - prev)) -ge $((trigger_cooldown * 60)) ]
}
run_trigger() { # run_trigger TAG VER AGE: invoke release resource actuator (or dry-print) with TAG_ANDON_* exported; stdin/lock-fd isolated, bounded by --trigger-timeout-sec
    local tag=$1 ver=$2 age=$3
    if [ "$trigger_dry" = 1 ]; then
        echo "TRIGGER (dry): ${trigger_cmd:-(no --trigger-cmd)} [TAG_ANDON_TAG=$tag TAG_ANDON_VERSION=$ver TAG_ANDON_CRATE=$CRATE TAG_ANDON_REPO=$repo TAG_ANDON_AGE_MIN=$age]"
        return 0
    fi
    TAG_ANDON_TAG="$tag" TAG_ANDON_VERSION="$ver" TAG_ANDON_CRATE="$CRATE" TAG_ANDON_REPO="$repo" TAG_ANDON_AGE_MIN="$age" timeout -k 5 -- "$trigger_timeout" "${trigger_argv[@]}" < /dev/null 9>&-
}
# blocking_step TAG: the first missing step visible from here
blocking_step() {
    local tag=$1
    if G remote get-url origin > /dev/null 2>&1; then
        G ls-remote --exit-code --tags origin "refs/tags/$tag" > /dev/null 2>&1
        case $? in
            0) ;;
            2) printf 'tag not on origin'; return ;;
            *) printf 'origin unreadable (tag-on-origin not measured); crates.io publish missing'; return ;;
        esac
    fi
    if ! command -v gh > /dev/null 2>&1; then printf "GitHub release state unreadable (no gh); crates.io publish missing"; return; fi
    if ! gh release view "$tag" --repo paiml/aprender > /dev/null 2>&1; then printf 'no GitHub release (assets/clean-room not started or incomplete)'; return; fi
    printf 'crates.io publish not started or incomplete (GitHub release exists)'
}

# the tag list must be current: a failed fetch is not measured, never "no tags"
# --force: an upstream tag that moved (nightly) is a normal update, not a failure ("would clobber existing tag", PMAT-2742)
if G remote get-url origin > /dev/null 2>&1 && ! G fetch -q --force --tags origin > /dev/null 2>&1; then
    inbox_line "NOT_MEASURED tag andon: cannot fetch tags from origin"; say "cannot fetch tags: not measured"; exit 2
fi
now=$(date -u +%s) # bashrs disable-line=DET002
tags=$(G tag --list 'v[0-9]*.[0-9]*.[0-9]*' 2> /dev/null) || usage "cannot list tags in $repo"
open=0 nm=0
# A tag is dated by its push, measured as the run that first saw it on origin (state/seen-<tag>; at most one timer period late).
# A run that follows a coverage gap (the first run, or no run within --max-gap-min: the timer was down) cannot know when the
# tags it sees for the first time were pushed, so it dates each by the newest lower bound it has: the tagger date of an
# annotated tag, the commit date of a lightweight one. Either can only date the push early (an early page, never a late one);
# a tag older than --since by that bound is skipped. So the timer is installed before the next tag is pushed: a tag pushed
# between --since and the first run is the one case git cannot date (measured empty at install, 2026-10-30).
baseline=1; last=""; IFS= read -r last < "$state/lastrun" 2> /dev/null || [ -n "$last" ] || last=""
[[ $last =~ ^[0-9]+$ ]] && [ $((now - last)) -le $((gap * 60)) ] && baseline=0
tag_time() { # tag_time TAG -> the epoch the tag is dated by (see above)
    local t=$1 seen="$state/seen-$1" lw=1
    [ "$(G cat-file -t "refs/tags/$t" 2> /dev/null)" = tag ] && lw=0
    if [ ! -s "$seen" ]; then
        if [ "$baseline" = 1 ]; then
            local b
            if [ "$lw" = 0 ]; then b=$(G for-each-ref --format="%(taggerdate:unix)" "refs/tags/$t" 2> /dev/null) || return 1
            else b=$(G log -1 --format=%ct "refs/tags/$t" 2> /dev/null) || return 1; fi
            [[ $b =~ ^[0-9]+$ ]] || return 1
            # a tag first seen after a gap was pushed after the previous run, so lastrun bounds it too (keeps it above --since)
            [[ $last =~ ^[0-9]+$ ]] && [ "$last" -gt "$b" ] && b=$last
            echo "$b" > "$seen" || return 1
        else
            echo "$now" > "$seen" || return 1
            [ "$lw" = 0 ] || inbox_line "LIGHTWEIGHT TAG $t: not cut by the release path; dated by first sight, not its commit"
        fi
    fi
    cat -- "$seen"
}
while IFS= read -r tag; do
    [[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
    superseded_tag "$tag" && continue
    ts=$(tag_time "$tag")
    [[ $ts =~ ^[0-9]+$ ]] || { nm=1; inbox_line "NOT_MEASURED tag $tag: cannot date it (state dir unwritable or git read failed); no decision"; continue; }
    [ "$ts" -ge "$since_s" ] || continue
    age=$(( (now - ts) / 60 ))
    [ "$age" -ge "$win" ] || continue
    ver=${tag#v}
    crates_io_has_version "$CRATE" "$ver"; rc=$?
    case "$rc" in
        0) continue ;;
        1) ;;
        *) nm=1; inbox_line "NOT_MEASURED tag $tag: crates.io read failed; no decision, no page"; continue ;;
    esac
    open=1
    step=$(blocking_step "$tag")
    line="ANDON $tag pushed ${age} min ago and $CRATE $ver is NOT on crates.io, absent or yanked (window ${win} min); blocking step: $step"
    say "$line"
    inbox_line "$line"
    if [ ! -e "$state/escalated-$tag" ]; then
        # a failed escalate write never blocks the live page below: inbox line, no stamp, retried next run
        if printf '%s %s\n' "$(date -u +%FT%TZ)" "$line" >> "$esc" 2> /dev/null; then
            : > "$state/escalated-$tag"
        else
            inbox_line "ESCALATE WRITE FAILED $tag: cannot append to $esc; paging anyway, retrying next run"
        fi
    fi
    if [ ! -e "$state/$pstamp$tag" ]; then
        # stamped ONLY on delivery: an undelivered page is an inbox line and a retry next run, never a silent "paged"
        if page "$line"; then : > "$state/$pstamp$tag"; else inbox_line "PAGE UNDELIVERED $tag: no page target accepted it; retrying next run"; fi
    fi
    if [ "$trigger_set" = 1 ] || [ "$trigger_dry" = 1 ]; then
        if trigger_due "$tag"; then
            run_trigger "$tag" "$ver" "$age"; trc=$?
            if [ "$trc" -eq 0 ]; then
                if echo "$now" > "$state/$tstamp$tag" 2> /dev/null; then
                    [ "$trigger_dry" = 1 ] || inbox_line "TRIGGERED $tag: actuator succeeded (cooldown ${trigger_cooldown} min)"
                else
                    inbox_line "TRIGGER STAMP FAILED $tag: cannot write $state/$tstamp$tag; retrying next run"
                fi
            else
                inbox_line "TRIGGER FAILED $tag (rc=$trc): retrying next run"
            fi
        fi
    fi
done <<< "$tags"
echo "$now" > "$state/lastrun" || inbox_line "LASTRUN WRITE FAILED: every run is a gap run (tags dated early, never late)"
[ "$open" = 1 ] && exit 1
[ "$nm" = 1 ] && exit 2
exit 0
