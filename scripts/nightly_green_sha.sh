#!/usr/bin/env bash
# nightly_green_sha.sh -- the commit the nightly builds: the newest commit of main with a green FULL run of ci.yml.
# It replaces the rule of #7462 (green "ci / gate"), which no workflow called.
# A push to main runs only the quick checks (#7073), so main's head is not that commit. The judge of "green full run"
# is scripts/release/sha_checks.sh --full; this file only chooses which commits to ask it about.
#   pick PREV-MANIFEST   in a full clone of main. Prints "<what> <sha>":
#       gate <sha>    <sha> is a green full run: ask nightly_manifest.py gate about it. It is never older than the last
#                     build, and the last build's commit again is "reused" there: nothing new, not a rebuild
#       reused <sha>  main has not moved since the last build
#       red-ci <sha>  no commit from main's head down to the last build has a green full run: nothing is built
#   --self-test
# EXIT 0 · 1 not measured (GitHub did not answer, or the manifest or the history cannot be read) · 2 usage
set -euo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/${BASH_SOURCE[0]##*/}"
GH="${GH:-gh}"
JUDGE="${NIGHTLY_JUDGE:-${SELF%/*}/release/sha_checks.sh}"
REPO="${GITHUB_REPOSITORY:-paiml/aprender}"
MAX_ASKED=20

say() { echo "$1" >&2; [ -z "${GITHUB_STEP_SUMMARY:-}" ] || echo "$1" >>"$GITHUB_STEP_SUMMARY"; }
die() { echo "::error::nightly_green_sha: not measured: $*" >&2; exit 1; }

pick() { # pick <previous manifest, empty on the first night>
    local head hist last="" ran="" ev out rc c found="" asked="" n=0
    head=$(git rev-parse HEAD) || die "no HEAD"
    [ "$(git rev-parse --is-shallow-repository)" = false ] || die "the clone is shallow"
    hist=$(git rev-list --first-parent HEAD) || die "cannot read the history"
    if [ -s "$1" ]; then
        last=$(jq -r '.targets[] | (.green_sha // empty), (.red // empty | select(.reason != "red-ci") | .sha)' "$1") || die "cannot read $1"
    fi
    [ -z "$last" ] || grep -qxF -- "$last" <<<"$hist" || die "no commit of the last build is in main's history"
    for ev in schedule workflow_dispatch; do
        out=$("$GH" api "repos/$REPO/actions/workflows/ci.yml/runs?branch=main&event=$ev&status=completed&per_page=100" \
            --jq '.workflow_runs[].head_sha') || die "cannot list the $ev runs of ci.yml"
        ran+="$out"$'\n'
    done
    while read -r c; do
        if grep -qxF -- "$c" <<<"$ran"; then
            rc=0; out=$(bash "$JUDGE" --full "$c" </dev/null) || rc=$?
            case "$rc" in
                0) found=$c; say "night commit $c: $out"; break ;;
                1) say "::error::the full run of ${c:0:9} is RED: $out"; asked+=" ${c:0:9}=red" ;;
                3) asked+=" ${c:0:9}=unfinished" ;;
                *) die "$out" ;;
            esac
            n=$((n + 1)); [ "$n" -lt "$MAX_ASKED" ] || break
        fi
        ! grep -qxF -- "$c" <<<"$last" || break # never older than the last build
    done <<<"$hist"
    if [ -n "$found" ]; then
        say "main is $(git rev-list --count "$found..HEAD") commit(s) ahead of the night commit ${found:0:9}"
        echo "gate $found"
    elif grep -qxF -- "$head" <<<"$last"; then
        say "main has not moved since the last build (${head:0:9}): nothing new"
        echo "reused $head"
    else
        say "::error::no commit of main since the last build has a green full run; looked at:${asked:- no commit with a finished full run}"
        echo "red-ci $head"
    fi
}

self_test() {
    local pass=0 fail=0 c1 c2 c3 t # d is global: the EXIT trap runs after this function
    d=$(mktemp -d); trap 'rm -rf -- "${d:?}"' EXIT
    git init -q "$d/r"
    t=$(git -C "$d/r" mktree </dev/null)
    mk() { GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t git -C "$d/r" commit-tree "$t" -m "$@"; }
    c1=$(mk 1); c2=$(mk 2 -p "$c1"); c3=$(mk 3 -p "$c2")
    git -C "$d/r" update-ref HEAD "$c3"
    # shellcheck disable=SC2016
    printf '%s\n' '#!/usr/bin/env bash' '[ -z "${GH_FAIL:-}" ] || exit 1' 'case "$*" in *event=schedule*) tr " " "\n" <"$D/ran" ;; esac' >"$d/gh"
    # shellcheck disable=SC2016
    printf '%s\n' '#!/usr/bin/env bash' 'rc=$(sed -n "s/^$2 //p" "$D/verdicts"); echo "verdict ${rc:-3}"; exit "${rc:-3}"' >"$d/judge"
    chmod +x "$d/gh" "$d/judge"
    run() { # run <script>: "<rc> <stdout>"; stderr in $d/err
        local out rc=0
        out=$(cd "$d/r" && env D="$d" GH="$d/gh" NIGHTLY_JUDGE="$d/judge" GITHUB_STEP_SUMMARY= bash "$1" pick "$d/m.json" 2>"$d/err") || rc=$?
        echo "$rc $out"
    }
    row() { # row NAME "<rc> <stdout>" STDERR-NEEDLE "RAN" "SHA RC,SHA RC" LAST PLANTED-FAULT(sed; "" = none)
        local got
        printf '%s\n' "$4" >"$d/ran"; tr ',' '\n' <<<"$5" >"$d/verdicts"
        : >"$d/m.json"; [ -z "$6" ] || printf '{"targets":{"a":{"green_sha":"%s"}}}\n' "$6" >"$d/m.json"
        got=$(run "$SELF")
        if [ "$got" = "$2" ] && grep -qF -- "$3" "$d/err"; then pass=$((pass + 1)); echo "ok    $1"
        else fail=$((fail + 1)); echo "FAIL  $1: got '$got' want '$2' with '$3'"; fi
        [ -n "$7" ] || return 0
        sed "$7" "$SELF" >"$d/mutant.sh"
        if cmp -s "$SELF" "$d/mutant.sh"; then fail=$((fail + 1)); echo "FAIL  $1: the planted fault did not apply"
        elif [ "$(run "$d/mutant.sh")" = "$2" ]; then fail=$((fail + 1)); echo "FAIL  $1: the planted fault is not seen"
        else pass=$((pass + 1)); echo "ok    $1, red with its planted fault"; fi
    }
    row older_green_than_head_is_taken "0 gate $c2" "1 commit(s) ahead" "$c2" "$c2 0" "$c1" 's/echo "gate \$found"$/echo "gate $head"/'
    row head_green_is_head "0 gate $c3" "0 commit(s) ahead" "$c3 $c2" "$c3 0,$c2 0" "$c1" 's/done <<<"\$hist"$/done <<<"$(tac <<<"$hist")"/'
    row push_green_and_no_full_run_is_refused "0 red-ci $c3" "no commit with a finished full run" "" "" "$c1" 's/echo "red-ci \$head"$/echo "gate $head"/'
    row newest_red_older_green_takes_the_older "0 gate $c2" "of ${c3:0:9} is RED" "$c3 $c2" "$c3 1,$c2 0" "$c1" 's/^                0) found=/                0|1) found=/'
    row never_older_than_the_last_build "0 red-ci $c3" "looked at:" "$c1" "$c1 0" "$c2" '/# never older than the last build$/d'
    row main_not_moved_is_nothing_new "0 reused $c3" "nothing new" "" "" "$c3" 's/echo "reused \$head"$/echo "red-ci $head"/'
    row an_unanswered_commit_is_not_measured "1 " "not measured" "$c3" "$c3 4" "$c3" 's/^                \*) die "\$out" ;;/                *) ;;/'
    GH_FAIL=1 row an_unread_run_list_is_not_measured "1 " "cannot list" "$c3" "$c3 0" "$c3" ""
    echo "nightly_green_sha self-test: $pass ok, $fail failed"
    [ "$fail" = 0 ]
}

case "${1:-}" in
    pick) [ $# -eq 2 ] || { echo "usage: nightly_green_sha.sh pick PREV-MANIFEST | --self-test" >&2; exit 2; }; pick "$2" ;;
    --self-test) self_test ;;
    *) echo "usage: nightly_green_sha.sh pick PREV-MANIFEST | --self-test" >&2; exit 2 ;;
esac
