#!/usr/bin/env bash
# pin_build_base.sh — pin refs/remotes/origin/main to the commit this run's tree was BUILT on.
# It is the comparand every ratchet in guard-tree and guard-cargo reads (#4861).
#
# Both sections used to fetch the origin/main TIP when they started. A section can start hours
# after the merge commit it judges was built, so a branch that never touched a baseline went red
# when main shrank that baseline in between. #4813: built on 358e9d4d11, where
# pipe_grep_q_baseline.txt records 62; the section started when main's tip was ece9e563bd, after
# da7059c5c7 shrank it to 60; `GREW` 62 vs 60, in a file #4813 does not touch. A re-run builds
# the same merge commit, so the false red survives every re-run. #4983 is the same defect on a
# RE-RUN: #4970's m17 complexity step, attempt 2, judged its unchanged merge commit against main's
# moved tip acd599e52 and went red where attempt 1 had not. The shared ratchet library also takes
# the merge commit's first parent on its own (scripts/lib_baseline_ratchet.sh FIRSTPARENT); this
# pin covers every reader of origin/main, library or not, and the merge queue.
#
#   pull_request  the merge commit's FIRST parent. HEAD must be a two-parent merge commit whose
#                 second parent is the PR head (PR_HEAD_SHA); any other HEAD names no build base,
#                 and this refuses rather than guess one.
#   merge_group   merge_group.base_sha (MG_BASE_SHA), as the refinement-gate pin does. The queue
#                 builds on main as it merges, so an entry main already deleted that a PR adds
#                 back is still refused there.
#   push          a tag push: the tagged commit's first parent (#5172: its before is all zeros). A branch
#                 push: the event's own `before` sha (PUSH_BEFORE_SHA), 40-hex and not zero, else refuse; the
#                 depth-1 clone is deepened (bounded) until merge-base(base, HEAD) resolves. Main: --push-base or refuse. The
#                 live tip moved under a waiting run: main 2+ squashes past HEAD grafted main to two
#                 commits, HEAD left its first-parent line, and seven differential guards read
#                 NOT_MEASURED. `before` does not move; a failed fetch of it refuses.
#   full run      a run of main started by the clock or by hand (schedule, workflow_dispatch on
#                 refs/heads/main), or one started by hand on refs/heads/release/*: HEAD's first parent,
#                 as a tag push. Such a run has no event base,
#                 and HEAD is the tip, or behind it: the tip would compare the tree with itself, which
#                 every ratchet refuses, so each full run of main read red in six rows (2026-12-19..23).
#   otherwise     the origin/main tip (workflow_dispatch on any other branch, none).
#
# EXIT 0 pinned · 1 refused (no build base can be named) or a fetch failed · 64 usage
#
#   PR_HEAD_SHA=<sha> MG_BASE_SHA=<sha> PUSH_BEFORE_SHA=<sha> bash scripts/ci/pin_build_base.sh [--self-test]
#   GH_TOKEN=<t> GITHUB_REPOSITORY=<o/r> GITHUB_SHA=<sha> bash scripts/ci/pin_build_base.sh --push-base
set -euo pipefail

ZERO=0000000000000000000000000000000000000000
# #4936 (P6, operator C343 #9): every fetch below goes through fetch_p6.sh, as the sections' fetches
# do. A read that did not answer (curl 92, curl 56, a stall) is read again, up to 3 reads in all; a
# read that answered, an object origin does not have among them, is never read again.
P6="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/fetch_p6.sh"

fetch() { # fetch <repo dir> <git fetch args...>: git fetch in <repo dir>, read under P6
    local dir="$1"; shift
    bash "$P6" -C "$dir" "$@"
}

GH=${GH:-gh}
is_sha() { [[ ${1:-} =~ ^[0-9a-f]{40}$ ]] && [ "$1" != "$ZERO" ]; }

refuse() {
    printf '::error::pin_build_base: %s\n' "$1"
    return 1
}

first_parent() { # first_parent <repo dir> <what runs>: sets pin's base to HEAD^1, fetched when the clone is depth 1
    git -C "$1" rev-parse -q --verify 'HEAD^1^{commit}' >/dev/null 2>&1 \
        || fetch "$1" -q --no-tags --depth=2 origin "$(git -C "$1" rev-parse HEAD)" || return 1
    base=$(git -C "$1" rev-parse -q --verify 'HEAD^1^{commit}') || refuse "$2: HEAD has no first parent to pin"
}

# push_base <repo> <head>: the newest commit before <head> whose push run on main ended GREEN (a waiting run gives
# way, a red one may have ended early). rc 1, one line on stderr, when no such commit can be proven.
push_base() {
    local repo="$1" head="$2" runs="" why="no repository, head sha or token" n cur
    if [ -n "$repo" ] && is_sha "$head" && [ -n "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]; then
        why="GitHub did not answer in 3 reads"
        for n in 1 2 3; do
            runs=$("$GH" api "repos/$repo/actions/workflows/ci.yml/runs?branch=main&event=push&status=success&per_page=100" \
                --jq '.workflow_runs[] | select(.event == "push" and .conclusion == "success") | .head_sha') \
                && why="none of the newest 100 green push runs is proven to be before $head" && break
            runs=""
            [ "$n" = 3 ] || sleep "${PUSH_BASE_PAUSE:-10}"
        done
    fi
    for cur in $runs; do # newest first; "ahead" = <head> is ahead of it, so it is an ancestor
        [ "$cur" != "$head" ] && [ "$("$GH" api "repos/$repo/compare/$cur...$head?per_page=1" --jq .status)" = ahead ] \
            && { printf '%s\n' "$cur"; return 0; }
    done
    printf 'pin_build_base: push range NOT MEASURED (%s)\n' "$why" >&2
    return 1
}

pin() { # pin <repo dir>. A push to main that does not pin leaves NO origin/main: a reader would compare HEAD with itself
    pin_event "$1" || { [ "${GITHUB_EVENT_NAME:-}:${GITHUB_REF:-}" != push:refs/heads/main ] || git -C "$1" update-ref -d refs/remotes/origin/main; return 1; }
}

pin_event() { # pin_event <repo dir>: pins origin/main there for $GITHUB_EVENT_NAME
    local dir="$1" ev="${GITHUB_EVENT_NAME:-}" base how
    local parents=() deepen=0 i
    case "$ev" in
        pull_request) # PIN-BUILD-BASE-MUTATION-POINT
            mapfile -t parents < <(git -C "$dir" cat-file -p 'HEAD^{commit}' 2>/dev/null | awk '/^$/{exit} /^parent /{print $2}')
            [ "${#parents[@]}" -eq 2 ] \
                || refuse "pull_request: HEAD has ${#parents[@]} parent(s), not 2. Only refs/pull/N/merge names its build base." || return 1
            is_sha "${PR_HEAD_SHA:-}" || refuse "pull_request: no PR head sha (PR_HEAD_SHA='${PR_HEAD_SHA:-}')" || return 1
            [ "${parents[1]}" = "$PR_HEAD_SHA" ] \
                || refuse "pull_request: HEAD's second parent ${parents[1]} is not the PR head $PR_HEAD_SHA, so HEAD is not this PR's merge commit" || return 1
            base="${parents[0]}"; how="first parent of the merge commit"
            ;;
        merge_group)
            is_sha "${MG_BASE_SHA:-}" || refuse "merge_group: no base_sha (MG_BASE_SHA='${MG_BASE_SHA:-}')" || return 1
            base="$MG_BASE_SHA"; how="merge_group.base_sha"
            ;;
        push) # PIN-BUILD-BASE-PUSH-ARM
            # The event's own `before` is the tip main had before this push: a fact of the event,
            # immune to main moving while the run waits. The live tip is not (it grafted main to 2
            # commits and left HEAD off its first-parent line once main had moved 2+ squashes).
            case "${GITHUB_REF:-}" in
                refs/tags/*) # PIN-BUILD-BASE-TAG-ARM
                    # #5172: a push that CREATES a ref carries before=0000..., and a release tag push
                    # always does. Its base is the tagged commit's first parent, never `before`. The
                    # old pin took the tip here and never refused; this pins HEAD^1, a base that names
                    # the tagged commit's own change, so it is the same or stricter and never red on the zero.
                    first_parent "$dir" "push of tag ${GITHUB_REF#refs/tags/}" || return 1
                    how="tag push: first parent of the tagged commit"
                    ;;
                *)
                    is_sha "${PUSH_BEFORE_SHA:-}" || refuse "push: no usable event.before (PUSH_BEFORE_SHA='${PUSH_BEFORE_SHA:-}')" || return 1
                    base="$PUSH_BEFORE_SHA"; how="push event.before"; deepen=1
                    if [ "${GITHUB_REF:-}" = refs/heads/main ]; then
                        how="the last green push run"
                        base=$(push_base "${GITHUB_REPOSITORY:-}" "$(git -C "$dir" rev-parse HEAD)") \
                            || refuse "push to main: NOT MEASURED, nothing is left to compare with" || return 1
                    fi
                    ;;
            esac
            ;;
        *)
            case "$ev:${GITHUB_REF:-}" in
                schedule:refs/heads/main | workflow_dispatch:refs/heads/main | workflow_dispatch:refs/heads/release/*) # PIN-BUILD-BASE-RUN-ON-MAIN-ARM
                    first_parent "$dir" "$ev on ${GITHUB_REF#refs/heads/}" || return 1
                    how="full run: first parent of HEAD"
                    ;;
                *)
                    fetch "$dir" -q --no-tags --depth=1 origin +refs/heads/main:refs/remotes/origin/main || return 1
                    printf 'comparand: %s pinned as origin/main (the tip; event %s)\n' "$(git -C "$dir" rev-parse 'origin/main^{commit}')" "${ev:-none}"
                    return 0
                    ;;
            esac
            ;;
    esac
    fetch "$dir" -q --no-tags --depth=1 origin "$base" || refuse "cannot fetch the build base $base" || return 1
    git -C "$dir" update-ref refs/remotes/origin/main "$base"
    [ "$(git -C "$dir" rev-parse 'origin/main^{commit}')" = "$base" ] || refuse "origin/main does not read back as $base" || return 1
    if [ "$deepen" = 1 ]; then
        # Section clones are depth 1: HEAD has no parent link, so merge-base(before, HEAD) cannot
        # resolve for a push of N commits (resolve_base then names no base). Deepen HEAD in bounded
        # steps (16 x 64 commits: the last green run can be days back) until the base is reached; else refuse.
        for i in {1..16}; do
            git -C "$dir" merge-base "$base" HEAD >/dev/null 2>&1 && break
            fetch "$dir" -q --no-tags --deepen=64 origin "$(git -C "$dir" rev-parse HEAD)" || return 1
        done
        git -C "$dir" merge-base "$base" HEAD >/dev/null 2>&1 \
            || refuse "push: no merge base of event.before (on main: the last green run) $base and HEAD within 1024 commits" || return 1
    fi
    printf 'comparand: %s pinned as origin/main (%s; event %s)\n' "$base" "$how" "$ev"
}

# ---------------------------------------------------------------------------
# The case table. Scratch origin + depth-1 clones, the shape actions/checkout leaves. The #4813
# rows run the REAL scripts/lib_baseline_ratchet.sh: the old tip comparand is RED on a PR that
# never touched the baseline, the build base is GREEN, and a PR that grows it is still RED.
self_test() {
    local here; here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
    local lib="$here/scripts/lib_baseline_ratchet.sh"
    [ -f "$lib" ] || { printf 'FAIL  self-test: %s is missing\n' "$lib"; return 1; }
    TD=$(mktemp -d); trap 'rm -rf "${TD:?}"' EXIT
    # #4936: the table runs in TD, and git finds no repository above it. A fetch that lost its -C (a
    # mutant, a slip) then reads "not a git repository" here, never the caller's checkout.
    # The ceiling is TD's parent: git never stops at the directory it starts in.
    cd -- "$TD" || return 1
    export GIT_CEILING_DIRECTORIES="${TD%/*}"
    local o="$TD/origin.git" w="$TD/w" u="file://$TD/origin.git"
    local c0 prh m c2 grh m2 ok=0 bad=0
    g() { git -C "$w" -c user.name=st -c user.email=st@example.invalid -c commit.gpgsign=false "$@"; }
    git init -q --template= --bare -b main "$o"
    git -C "$o" config uploadpack.allowReachableSHA1InWant true
    git init -q --template= -b main "$w"
    printf '# count\n62\n' > "$w/r_baseline.txt"; g add -A; g commit -q -m c0; c0=$(g rev-parse HEAD)
    g push -q "$u" main
    # The PR: off c0, and it never touches the baseline. GitHub's merge commit: c0 first, PR head second.
    g checkout -q -b pr; printf 'pr\n' > "$w/pr.txt"; g add -A; g commit -q -m pr; prh=$(g rev-parse HEAD)
    g checkout -q --detach "$c0"; g merge -q --no-ff --no-edit pr; m=$(g rev-parse HEAD)
    g push -q "$u" "$m:refs/pull/1/merge"
    # main moves on AFTER that build: it shrinks the baseline 62 -> 60 (#4813).
    g checkout -q main; printf '# count\n60\n' > "$w/r_baseline.txt"; g add -A; g commit -q -m c2; c2=$(g rev-parse HEAD)
    g push -q "$u" main
    # A PR built on c2 that GROWS the baseline 60 -> 61.
    g checkout -q -b grow; printf '# count\n61\n' > "$w/r_baseline.txt"; g add -A; g commit -q -m grow; grh=$(g rev-parse HEAD)
    g checkout -q --detach "$c2"; g merge -q --no-ff --no-edit grow; m2=$(g rev-parse HEAD)
    g push -q "$u" "$m2:refs/pull/2/merge"


    clone_at() { # clone_at <name> <sha>: a depth-1 clone checked out at <sha>, the shape actions/checkout leaves
        local d="$TD/$1"
        [ ! -e "$d" ] || { printf 'FAIL  self-test: clone %s reused; a row would judge another row'"'"'s pin\n' "$1" >&2; return 1; }
        git init -q --template= "$d" && git -C "$d" remote add origin "$u" \
            && git -C "$d" fetch -q --no-tags --depth=1 origin "$2" && git -C "$d" checkout -q --detach FETCH_HEAD \
            || { printf 'FAIL  self-test: cannot build clone %s at %s\n' "$1" "$2" >&2; return 1; }
        printf '%s' "$d"
    }
    run_pin() { # run_pin <dir> <event> <pr head> <mg base> -> pin's rc; PINNED = origin/main after, or "unset"
        local rc=0
        ( GITHUB_EVENT_NAME="$2" PR_HEAD_SHA="$3" MG_BASE_SHA="$4" PUSH_BEFORE_SHA="${PBS:-}" GITHUB_REF="${REF:-}" pin "$1" ) > "$TD/last.log" 2>&1 || rc=$?
        PINNED=$(git -C "$1" rev-parse -q --verify 'refs/remotes/origin/main^{commit}' 2>/dev/null) || PINNED=unset
        return "$rc"
    }
    ratchet() { # ratchet <dir> [VAR=value ...] -> the real library's verdict on r_baseline.txt: "<rc> <GREW|ok|other>"
        # The runner's own GITHUB_EVENT_NAME/GITHUB_SHA never leak in: a row names the event it judges.
        local dir="$1" rc=0 says=other; shift
        ( unset BASELINE_RATCHET_BASE_REF GITHUB_EVENT_NAME GITHUB_SHA; [ "$#" -eq 0 ] || export "$@"
          . "$lib" || exit 2; baseline_ratchet_check "$dir" r_baseline.txt count ) \
            > "$TD/last.log" 2>&1 || rc=$?
        if grep -q 'GREW' "$TD/last.log"; then says="GREW:$(sed -nE 's/.*count rose ([0-9]+ -> [0-9]+).*/\1/p' "$TD/last.log" | tr ' ' _)"
        elif grep -q '^ok    ratchet' "$TD/last.log"; then says=ok; fi
        printf '%s %s' "$rc" "$says"
    }
    row() { # row LABEL GOT WANT
        if [ "$2" = "$3" ]; then ok=$((ok + 1)); printf 'ok    %s\n' "$1"
        else bad=$((bad + 1)); printf 'FAIL  %s: got <%s>, want <%s>\n' "$1" "$2" "$3"; sed 's/^/        /' "$TD/last.log"; fi
    }
    said() { # said <text>: did the last run name its cause? A refusal is an andon, and an andon names why
        if grep -qF -- "$1" "$TD/last.log"; then printf 'says-cause'; else printf 'cause-missing'; fi
    }
    local d rc bogus PINNED nbad=0

    d=$(clone_at pr1 "$m"); rc=0; run_pin "$d" pull_request "$prh" "" || rc=$?
    row "pull_request pins the merge commit's first parent" "$rc $PINNED" "0 $c0"
    row "#4813 shape, build base: the PR never touched the baseline, ratchet GREEN" "$(ratchet "$d")" "0 ok"
    row "the library's own first-parent path (#4983) gives the pin's verdict" \
        "$(ratchet "$d" GITHUB_EVENT_NAME=pull_request "GITHUB_SHA=$m") $(said "first parent of this pull request's merge commit, $c0")" "0 ok says-cause"
    d=$(clone_at tip1 "$m"); rc=0; run_pin "$d" workflow_dispatch "" "" || rc=$?
    row "#4813 shape, the old tip comparand: the same PR is RED, 62 vs main's 60" "$rc $PINNED $(ratchet "$d")" "0 $c2 1 GREW:60_->_62"

    d=$(clone_at pr2 "$m2"); rc=0; run_pin "$d" pull_request "$grh" "" || rc=$?
    row "pull_request on a PR built on c2 pins c2" "$rc $PINNED" "0 $c2"
    row "a PR that grows the baseline is still RED against its build base" "$(ratchet "$d")" "1 GREW:60_->_61"
    row "... and still RED on the library's first-parent path" \
        "$(ratchet "$d" GITHUB_EVENT_NAME=pull_request "GITHUB_SHA=$m2")" "1 GREW:60_->_61"

    d=$(clone_at single "$prh"); rc=0; run_pin "$d" pull_request "$prh" "" || rc=$?
    row "pull_request on a single-parent HEAD (checkout of the PR head) refuses and pins nothing" \
        "$rc $PINNED $(said 'HEAD has 1 parent(s), not 2')" "1 unset says-cause"
    d=$(clone_at wronghead "$m"); rc=0; run_pin "$d" pull_request "$c2" "" || rc=$?
    row "pull_request whose second parent is not the PR head refuses" \
        "$rc $PINNED $(said 'is not the PR head')" "1 unset says-cause"
    d=$(clone_at swapped "$m"); rc=0; run_pin "$d" pull_request "$c0" "" || rc=$?
    row "pull_request naming the FIRST parent as the PR head refuses" \
        "$rc $PINNED $(said 'is not the PR head')" "1 unset says-cause"
    d=$(clone_at nohead "$m"); rc=0; run_pin "$d" pull_request "" "" || rc=$?
    row "pull_request with no PR head sha refuses" "$rc $PINNED $(said 'no PR head sha')" "1 unset says-cause"

    d=$(clone_at mg "$m2"); rc=0; run_pin "$d" merge_group "" "$c2" || rc=$?
    row "merge_group pins base_sha" "$rc $PINNED" "0 $c2"
    for bogus in "" "$ZERO" main "${c2:0:39}" "${c2^^}"; do
        nbad=$((nbad + 1)); d=$(clone_at "mgbad$nbad" "$m2"); rc=0; run_pin "$d" merge_group "" "$bogus" || rc=$?
        row "merge_group with base_sha <${bogus:0:12}> refuses" "$rc $PINNED $(said 'merge_group: no base_sha')" "1 unset says-cause"
    done
    d=$(clone_at mgmissing "$m2"); rc=0; run_pin "$d" merge_group "" "$(printf '%040d' 7)" || rc=$?
    row "merge_group whose base_sha origin does not have refuses" \
        "$rc $PINNED $(said 'cannot fetch the build base')" "1 unset says-cause"

    # push: HEAD is c2 (main's tip at this point), the event's before is c0. Must stay green.
    d=$(clone_at push "$c2"); rc=0; PBS=$c0 run_pin "$d" push "" "" || rc=$?
    row "push, main did not move, pins the event's before (HEAD's first parent)" "$rc $PINNED" "0 $c0"
    d=$(clone_at wd "$m"); rc=0; run_pin "$d" workflow_dispatch "" "" || rc=$?
    row "workflow_dispatch pins the tip" "$rc $PINNED" "0 $c2"
    rc=0; run_pin "$TD/pr1" pull_request "$prh" "" || rc=$?
    row "pinning twice is idempotent" "$rc $PINNED" "0 $c0"

    # #4936 P6: a planted git counts every fetch read and answers each read whose number is in
    # SHIM_DIE ("1 3": the first and the third) as a stalled read (curl 92); a planted sleep skips the back-off. The real git does the rest.
    local shim="$TD/shim" real_git READS
    real_git=$(command -v git)
    mkdir -p "$shim"
    printf '%s\n' '#!/usr/bin/env bash' \
        'case " $* " in *" fetch "*)' \
        '    echo fetch >> "$SHIM_LOG"' \
        '    case " $SHIM_DIE " in *" $(wc -l < "$SHIM_LOG" | tr -d " ") "*)' \
        "        printf '%s\\n' 'error: RPC failed; curl 92 HTTP/2 stream 5 was not closed cleanly: CANCEL (err 8)' 'fatal: early EOF' >&2; exit 128" \
        '    esac ;;' \
        'esac' \
        'exec "$SHIM_REAL" "$@"' > "$shim/git"
    printf '%s\n' '#!/usr/bin/env bash' 'exit 0' > "$shim/sleep"
    chmod +x "$shim/git" "$shim/sleep"
    run_pin_p6() { # run_pin_p6 "<dead read numbers>" <dir> <event> <pr head> <mg base> -> as run_pin; READS = fetch reads git saw
        local dies="$1" rc=0; shift
        : > "$TD/reads.log"
        PATH="$shim:$PATH" SHIM_REAL="$real_git" SHIM_LOG="$TD/reads.log" SHIM_DIE="$dies" run_pin "$@" || rc=$?
        READS=$(wc -l < "$TD/reads.log" | tr -d ' ')
        return "$rc"
    }
    d=$(clone_at p6mg "$m2"); rc=0; run_pin_p6 1 "$d" merge_group "" "$c2" || rc=$?
    row "P6: merge_group's base fetch, first read dead (curl 92), is read again and pins" \
        "$rc $PINNED $READS $(said 'read 1/3 did not answer')" "0 $c2 2 says-cause"
    d=$(clone_at p6pr "$m"); rc=0; run_pin_p6 "1 2" "$d" pull_request "$prh" "" || rc=$?
    row "P6: pull_request's base fetch, two reads dead, pins on the third" "$rc $PINNED $READS" "0 $c0 3"
    d=$(clone_at p6push "$c2"); rc=0; PBS=$c0 run_pin_p6 1 "$d" push "" "" || rc=$?
    row "P6: push's before fetch, first read dead, is read again and pins (2 reads, plus 1 deepen read)" "$rc $PINNED $READS" "0 $c0 3"
    d=$(clone_at p6cap "$m2"); rc=0; run_pin_p6 "1 2 3" "$d" merge_group "" "$c2" || rc=$?
    row "P6: three dead reads are the cap, and the pin refuses" \
        "$rc $PINNED $READS $(said 'no answer under P6') $(said 'cannot fetch the build base')" "1 unset 3 says-cause says-cause"
    d=$(clone_at p6answer "$m2"); rc=0; run_pin_p6 "" "$d" merge_group "" "$(printf '%040d' 7)" || rc=$?
    row "P6: a read that answered (origin has no such base) is read once, never again" \
        "$rc $PINNED $READS $(said 'cannot fetch the build base')" "1 unset 1 says-cause"

    # The push-run base race. A push run for HEAD=c2 (before=c0) starts after main moved TWO commits
    # on: origin's main is now c4. The old pin took that live tip and grafted it to 2 commits.
    local c3 c4 r2 hc
    g checkout -q main; printf 'm3\n' > "$w/m3.txt"; g add -A; g commit -q -m c3; c3=$(g rev-parse HEAD)
    printf 'm4\n' > "$w/m4.txt"; g add -A; g commit -q -m c4; c4=$(g rev-parse HEAD)
    g push -q "$u" main
    d=$(clone_at r1 "$c2"); rc=0; PBS=$c0 run_pin "$d" push "" "" || rc=$?
    row "R1 push, main advanced 2 past HEAD: pins the event's before, not the moved tip" "$rc $PINNED" "0 $c0"
    # R2 judges with the REAL resolve_base in a DEPTH-1 clone, the shape the sections run in (the
    # old pin's deepen-by-one resolved a one-commit push; a push of N commits needs the deepen here).
    r2_row() { # r2_row <label> <name> <head> <before> <want base>
        local dd rr=0 hh=0
        dd=$(clone_at "$2" "$3"); PBS=$4 run_pin "$dd" push "" "" || rr=$?
        ( unset BASELINE_RATCHET_BASE_REF GITHUB_EVENT_NAME; REPO_ROOT="$dd"; PROG=pin_build_base_st
          . "$here/scripts/lib/resolve_base.sh" || exit 2
          resolve_base HEAD && printf '%s' "$BASE_REF" ) > "$TD/last.log" 2>&1 || hh=$?
        row "$1" "$rr $PINNED $hh $(cat "$TD/last.log")" "0 $4 0 $5"
    }
    r2_row "R2a depth-1 clone, one-commit push, main advanced 2 past: resolve_base names the before, rc 0" r2a "$c2" "$c0" "$c0"
    r2_row "R2b depth-1 clone, three-commit push (c2 c3 c4), main at HEAD: resolve_base names the before, rc 0" r2b "$c4" "$c0" "$c0"
    g checkout -q --orphan orph; g rm -rq --cached . 2>/dev/null || true; printf 'o\n' > "$w/o.txt"; g add o.txt; g commit -q -m orph
    local orph; orph=$(g rev-parse HEAD); g push -q "$u" "orph:refs/heads/orph"; g checkout -q -f main
    d=$(clone_at r2c "$c4"); rc=0; PBS=$orph run_pin "$d" push "" "" || rc=$?
    row "R2c push whose before shares no history with HEAD: refuses after the bounded deepen, nothing judged" \
        "$rc $(said 'no merge base of event.before')" "1 says-cause"
    d=$(clone_at r3 "$c2"); rc=0; PBS=$c0 run_pin_p6 "1 2 3" "$d" push "" "" || rc=$?
    row "R3 push, every read of before dead: refuses, nothing pinned (fail-closed)" \
        "$rc $PINNED $READS $(said 'cannot fetch the build base')" "1 unset 3 says-cause"
    nbad=0
    for bogus in "" "$ZERO" main "${c0:0:39}" "${c0^^}" "$c0 $c0"; do
        nbad=$((nbad + 1)); d=$(clone_at "r4_$nbad" "$c2"); rc=0; PBS=$bogus run_pin "$d" push "" "" || rc=$?
        row "R4 push with event.before <${bogus:0:12}> refuses" "$rc $PINNED $(said 'push: no usable event.before')" "1 unset says-cause"
    done
    d=$(clone_at r4_missing "$c2"); rc=0; PBS=$(printf '%040d' 7) run_pin "$d" push "" "" || rc=$?
    row "R4 push with an event.before origin does not have refuses" "$rc $PINNED $(said 'cannot fetch the build base')" "1 unset says-cause"
    # B1 (#5172): a tag push has before=ZERO. The old pin took the tip and never refused; the pin now takes HEAD^1.
    d=$(clone_at t1 "$c2"); rc=0; REF=refs/tags/v1.0.0 PBS=$ZERO run_pin "$d" push "" "" || rc=$?
    row "T1 tag push (before all zeros) pins HEAD^1 in a depth-1 clone" "$rc $PINNED" "0 $c0"
    d=$(clone_at t2 "$c4"); rc=0; REF=refs/tags/v1.0.0 PBS=$c3 run_pin "$d" push "" "" || rc=$?
    row "T2 tag push ignores a before that is not HEAD^1 (a moved tag): still HEAD^1" "$rc $PINNED" "0 $c3"
    d=$(clone_at t3 "$c2"); rc=0; REF=refs/heads/main PBS=$ZERO run_pin "$d" push "" "" || rc=$?
    row "T3 branch push with a zero before still refuses" "$rc $PINNED $(said 'push: no usable event.before')" "1 unset says-cause"
    d=$(clone_at t4 "$c0"); rc=0; REF=refs/tags/v0.0.1 PBS=$ZERO run_pin "$d" push "" "" || rc=$?
    row "T4 tag push on a root commit (no first parent) refuses" "$rc $PINNED $(said 'has no first parent')" "1 unset says-cause"
    d=$(clone_at wd2 "$c4"); rc=0; PBS=$c3 run_pin "$d" workflow_dispatch "" "" || rc=$?
    row "workflow_dispatch still pins the live tip, ignoring any before" "$rc $PINNED" "0 $c4"

    # A run on main started by hand or by the clock. HEAD is main itself, so the tip is HEAD: the diff
    # guards then have only HEAD as a base and refuse (run 51236890816, and every nightly of 19-22 Dec).
    local mev
    for mev in schedule workflow_dispatch; do
        d=$(clone_at "m1_$mev" "$c4"); rc=0; REF=refs/heads/main run_pin "$d" "$mev" "" "" || rc=$?
        row "M1 $mev on main, HEAD is the tip: pins HEAD^1, never HEAD itself" "$rc $PINNED" "0 $c3"
        d=$(clone_at "m2_$mev" "$c2"); rc=0; REF=refs/heads/main PBS=$c4 run_pin "$d" "$mev" "" "" || rc=$?
        row "M2 $mev on main, main moved 2 past HEAD: still HEAD^1, not the moved tip" "$rc $PINNED" "0 $c0"
        d=$(clone_at "m3_$mev" "$c0"); rc=0; REF=refs/heads/main run_pin "$d" "$mev" "" "" || rc=$?
        row "M3 $mev on main, HEAD is a root commit: refuses" "$rc $PINNED $(said 'has no first parent')" "1 unset says-cause"
        d=$(clone_at "m4_$mev" "$m"); rc=0; REF=refs/heads/feature run_pin "$d" "$mev" "" "" || rc=$?
        row "M4 $mev on another branch still pins the live tip" "$rc $PINNED" "0 $c4"
        d=$(clone_at "m7_$mev" "$c4"); rc=0; REF=refs/heads/release/1.0.0 run_pin "$d" "$mev" "" "" || rc=$?
        [ "$mev" != workflow_dispatch ] || row "M7 a hand start on a release branch pins HEAD^1, not the tip" "$rc $PINNED" "0 $c3"
    done
    d=$(clone_at m5 "$c4"); rc=0; REF=refs/heads/main run_pin_p6 "1 2 3" "$d" schedule "" "" || rc=$?
    row "M5 schedule on main, every read of HEAD's parent dead: refuses, nothing pinned" "$rc $PINNED $READS" "1 unset 3"
    d=$(clone_at m6 "$c4"); rc=0; REF=refs/heads/main run_pin "$d" workflow_dispatch "" "" || rc=$?
    ( unset BASELINE_RATCHET_BASE_REF GITHUB_EVENT_NAME; REPO_ROOT="$d"; PROG=pin_build_base_st
      . "$here/scripts/lib/resolve_base.sh" || exit 2
      resolve_base HEAD && printf '%s' "$BASE_REF" ) > "$TD/last.log" 2>&1 || rc=$?
    row "M6 workflow_dispatch on main: the real resolve_base names HEAD^1 in the depth-1 clone" "$rc $(cat "$TD/last.log")" "0 $c3"

    # The base of a push to main is the newest commit before it whose push run ended GREEN. Here main is c0, c2, c3, c4.
    local nb=0 gh_reads dies
    printf '%s\n' '#!/usr/bin/env bash' 'echo "$2" >> "$GH_LOG"' '[ "${GH_DOWN:-}" != 1 ] || exit 1' \
        'case "$2" in */runs\?*) exec jq -r "$4" "$GH_RUNS" ;; *) r=${2##*/compare/}; r=${r%\?*} ;; esac' \
        'git -C "$FAKE_REPO" merge-base --is-ancestor "${r%...*}" "${r#*...}" && echo ahead || echo diverged' > "$TD/gh"
    chmod +x "$TD/gh"
    export GH="$TD/gh" GH_LOG="$TD/gh.log" GH_RUNS="$TD/runs.json" FAKE_REPO="$w"
    export GH_TOKEN=st GITHUB_REPOSITORY=o/r PUSH_BASE_PAUSE=0
    base_row() { # base_row <label> <want rc and origin/main> <want text> <sha=conclusion>...
        local label="$1" want="$2" text="$3" dd rr=0 r runs=""; shift 3
        for r in "$@"; do runs+="${runs:+,}{\"event\":\"push\",\"head_sha\":\"${r%=*}\",\"conclusion\":\"${r#*=}\"}"; done
        printf '{"workflow_runs":[%s]}' "$runs" > "$GH_RUNS"; : > "$GH_LOG"
        nb=$((nb + 1)); dd=$(clone_at "base$nb" "$c4"); git -C "$dd" update-ref refs/remotes/origin/main "$c4" # as a push checkout leaves it
        REF=refs/heads/main PBS=$c3 run_pin "$dd" push "" "" || rr=$?
        row "$label" "$rr $PINNED $(said "$text")" "$want says-cause"
    }
    base_row "B1 the run before gave way, and a green run off this line is passed by" "0 $c2" 'push run' "$m=success" "$c3=cancelled" "$c2=success"
    base_row "B2 a red or skipped run is no base: it may have ended before its tests" "0 $c0" 'push run' "$c3=failure" "$c2=skipped" "$c0=success"
    base_row "B4 no green run on this line: NOT MEASURED, and no origin/main is left" "1 unset" 'NOT MEASURED' "$m=success" "$c3=cancelled"
    row "B4 ... and a ratchet there is red, never green against its own commit" "$(ratchet "$TD/base$nb")" "1 other"
    GH_DOWN=1 base_row "B5 GitHub does not answer: NOT MEASURED, never the commit before" "1 unset" 'NOT MEASURED' "$c2=success"
    gh_reads=$(wc -l < "$GH_LOG" | tr -d ' ')
    row "B5 ... after three reads" "$gh_reads" 3
    printf '{"workflow_runs":[{"event":"push","head_sha":"%s","conclusion":"success"},{"event":"push","head_sha":"%s","conclusion":"success"}]}' "$c4" "$c2" > "$GH_RUNS"
    rc=0; d=$(GITHUB_SHA=$c4 bash "$here/scripts/ci/pin_build_base.sh" --push-base 2>"$TD/last.log") || rc=$?
    row "B6 --push-base prints the base alone, never the head itself" "$rc $d" "0 $c2"
    rc=0; d=$(GITHUB_SHA=$c4 GH_TOKEN='' GITHUB_TOKEN='' bash "$here/scripts/ci/pin_build_base.sh" --push-base 2>"$TD/last.log") || rc=$?
    row "B7 --push-base without a token prints no base" "$rc <$d> $(said 'NOT MEASURED')" "1 <> says-cause"
    for dies in "1 2 3" "2 3 4"; do # proven base, dead fetch: the base's own, the deepening one
        d=$(clone_at "dead${dies%% *}" "$c4"); git -C "$d" update-ref refs/remotes/origin/main "$c4"; rc=0
        REF=refs/heads/main PBS=$c3 run_pin_p6 "$dies" "$d" push "" "" || rc=$?
        row "B8 proven base, fetches $dies dead: no origin/main is left, a ratchet is red" "$rc $PINNED $(ratchet "$d")" "1 unset 1 other"
    done

    row "the table runs in a cwd that is no repository, so a fetch without -C reaches no checkout" \
        "$(if git rev-parse --git-dir >/dev/null 2>&1; then printf repo; else printf none; fi)" none
    row "git looks no higher than TD, even if TD sits inside a checkout" \
        "${GIT_CEILING_DIRECTORIES:-unset}" "${TD%/*}"

    printf 'pin_build_base self-test: %s ok, %s bad\n' "$ok" "$bad"
    [ "$bad" -eq 0 ] && [ "$ok" -ge 30 ]
}

case "${1:-}" in
    --self-test) self_test ;;
    --push-base) push_base "${GITHUB_REPOSITORY:-}" "${GITHUB_SHA:-}" ;;
    "") pin "$(git rev-parse --show-toplevel)" ;;
    *) printf 'usage: %s [--self-test|--push-base]\n' "$0" >&2; exit 64 ;;
esac
