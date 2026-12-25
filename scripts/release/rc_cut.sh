#!/usr/bin/env bash
# rc_cut.sh -- cut vX.Y.Z-rc.N when CI goes green on the tip of release/X.Y.Z (#4285,
# RC-DOGFOOD-001 §4.1, paiml/infra#1030).
#
# WHY THIS EXISTS
# ---------------
# Before this, every rc was cut by hand. v0.69.3-rc.1, the only -rc tag in the repo's
# history, was tagged at 10:25:19Z on 2026-09-24. Its prerelease was published by
# hand 23 minutes later (10:48:32Z), and binary-release.yml then attached 16 assets
# in 8 minutes. This script removes the 23 manual minutes. CI cuts the tag and the
# prerelease. It never publishes a crate (RP-001).
#
# WHERE "GREEN" COMES FROM
# ------------------------
# ci.yml does not run on a push to release/**. A release branch is gated by CI on
# its release PR (release/X.Y.Z -> main, e.g. #4224). Every push to the branch
# re-runs that PR's CI with head_sha = the new branch tip. rc-cut.yml fires on the
# completion of any CI run whose head branch is release/**, and this script decides:
#   - the run's head repository is THIS repository. A fork can name its branch
#     release/9.9.9, so this check is required.
#   - the branch is exactly release/X.Y.Z.
#   - both required checks, `ci / gate` and `workspace-test`, concluded success on
#     THIS run. The run's overall conclusion is not read: it also covers jobs that
#     branch protection does not require.
#   - head_sha is still the branch tip. A run for a superseded push cuts nothing,
#     because the newer push has its own run.
#   - no vX.Y.Z-rc.* tag already points at head_sha. A re-run cuts nothing.
#   - head_sha has a green FULL run of ci.yml (sha_checks.sh --full), or the cut is refused. ci.yml runs its heavy
#     jobs only on main, so a release branch tip that is not a commit of main has none.
# Then N = 1 + the highest existing rc number for X.Y.Z. The spec says "1 + the
# count". The two agree while the rc numbers are contiguous. Max+1 also stays
# collision-free if an rc tag is ever deleted, where count+1 would reuse a live name.
#
# A release created with GITHUB_TOKEN does NOT fire `release: published` in another
# workflow (GitHub suppresses recursive triggers). So the script dispatches
# binary-release.yml itself with inputs.tag, the path that workflow already takes
# for backfills. Without that dispatch the prerelease would carry zero assets.
#
#   rc_cut.sh --run-id <CI run id>      decide, then cut (needs GH_TOKEN, GITHUB_REPOSITORY)
#   rc_cut.sh --run-id <id> --dry-run   decide and print; write nothing
#   rc_cut.sh --self-test               case table for the decision, no network
#
# EXIT CODES
#   0  cut, or a deliberate skip. The result is written to $GITHUB_OUTPUT as
#      result=cut|skip|dry-run. A red CI run cutting nothing is correct, not an error.
#   1  a write failed (the tag already exists from a race, the release could not be
#      created, or the dispatch was refused).
#   2  ENV/usage: the run or the refs could not be read. This is never a skip.
set -uo pipefail
PROG=rc_cut
REQUIRED_CHECKS=("ci / gate" "workspace-test")
PER_PAGE=100   # the jobs API's maximum page size

# rc_version_of_branch BRANCH -> prints X.Y.Z; returns 1 if BRANCH is not release/X.Y.Z.
rc_version_of_branch() {
    [[ "$1" =~ ^release/([0-9]+\.[0-9]+\.[0-9]+)$ ]] || return 1
    printf '%s\n' "${BASH_REMATCH[1]}"
}

# tag_names_of_refs -- a git/matching-refs JSON body on stdin -> one tag name per line; [] -> nothing.
tag_names_of_refs() { { grep -oE '"ref": *"refs/tags/[^"]+"' || true; } | sed -E 's#.*"refs/tags/([^"]+)"#\1#'; }

# rc_decide -- the whole decision, pure. Inputs are named variables so the case table
# can vary exactly one at a time:
#   D_REPO D_HEAD_REPO D_BRANCH D_HEAD_SHA D_TIP_SHA
#   D_JOBS  lines "<job name>\t<conclusion>"
#   D_TAGS  lines "<tag name>\t<commit sha>" for existing tags matching v<X.Y.Z>-rc.*
#   D_FINALS lines "<tag name>" for existing tags matching v<X.Y.Z>* (the final tag, if any, is one)
# Prints "cut <tag>" or "skip <reason>". Returns 0 for both.
rc_decide() {
    local v name c n max=0 have
    if [ "${D_HEAD_REPO:-}" != "${D_REPO:-}" ]; then
        printf 'skip head repository %s is not %s\n' "${D_HEAD_REPO:-?}" "${D_REPO:-?}"; return 0
    fi
    if ! v=$(rc_version_of_branch "${D_BRANCH:-}"); then
        printf 'skip branch %s is not release/X.Y.Z\n' "${D_BRANCH:-?}"; return 0
    fi
    # A release branch whose FINAL tag exists is released: an rc cut after it is a misfire (GitHub 422s it).
    if grep -qxF "v$v" <<< "${D_FINALS:-}"; then printf 'skip final tag v%s already exists: release/%s is released\n' "$v" "$v"; return 0; fi
    for name in "${REQUIRED_CHECKS[@]}"; do
        # Every job with this name must be success, and at least one must exist:
        # a missing required check is not a green one.
        have=$(printf '%s\n' "${D_JOBS:-}" | awk -F'\t' -v n="$name" '$1==n {print $2}')
        if [ -z "$have" ]; then printf 'skip required check "%s" is absent from the run\n' "$name"; return 0; fi
        if [ -n "$(printf '%s\n' "$have" | grep -v '^success$')" ]; then
            printf 'skip required check "%s" concluded %s\n' "$name" "$(printf '%s' "$have" | paste -sd, -)"; return 0
        fi
    done
    if [ -z "${D_HEAD_SHA:-}" ] || [ "${D_HEAD_SHA:-}" != "${D_TIP_SHA:-}" ]; then
        printf 'skip %s is no longer the tip of %s (tip %s)\n' "${D_HEAD_SHA:-?}" "$D_BRANCH" "${D_TIP_SHA:-?}"; return 0
    fi
    while IFS=$'\t' read -r name c; do
        [ -n "$name" ] || continue
        [[ "$name" =~ ^v${v//./\\.}-rc\.([0-9]+)$ ]] || continue
        n=$((10#${BASH_REMATCH[1]}))
        if [ "$c" = "$D_HEAD_SHA" ]; then printf 'skip %s already points at %s\n' "$name" "$D_HEAD_SHA"; return 0; fi
        [ "$n" -gt "$max" ] && max=$n
    done <<< "${D_TAGS:-}"
    printf 'cut v%s-rc.%d\n' "$v" "$((max + 1))"
}

self_test() {
    local fail=0 got mut loop_head
    local J_OK=$'ci / gate\tsuccess\nworkspace-test\tsuccess\nlint\tfailure'
    local A=aaaaaaaa B=bbbbbbbb
    expect() {  # expect <want> <label> -- rc_decide under the current D_* vs the full line
        got=$(rc_decide)
        if [ "$got" = "$1" ]; then printf '  ok   %s\n' "$2"; else printf '  FAIL %s\n       want: %s\n       got:  %s\n' "$2" "$1" "$got"; fail=1; fi
    }
    base() { D_REPO=paiml/aprender D_HEAD_REPO=paiml/aprender D_BRANCH=release/0.70.0 D_HEAD_SHA=$A D_TIP_SHA=$A D_JOBS=$J_OK D_TAGS='' D_FINALS=''; }
    echo "$PROG self-test: rc_decide case table"
    base; expect 'cut v0.70.0-rc.1' 'first green run on a fresh release branch -> rc.1 (a red non-required job does not block)'
    base; D_TAGS=$'v0.70.0-rc.1\t'$B; expect 'cut v0.70.0-rc.2' 'rc.1 exists on an older commit -> rc.2'
    base; D_TAGS=$'v0.70.0-rc.1\tc1\nv0.70.0-rc.3\tc3'; expect 'cut v0.70.0-rc.4' 'gap in numbering -> max+1, never reuse a name'
    base; D_TAGS=$'v0.70.0-rc.1\tc1\nv0.70.0-rc.10\tc10\nv0.70.0-rc.9\tc9'; expect 'cut v0.70.0-rc.11' 'numeric max over the API'"'"'s LEXICAL order (rc.10 sorts before rc.9)'
    base; D_TAGS=$'v0.69.3-rc.7\tc7\nv0.70.0\tcf\nv0.70.00-rc.5\tcx\nv0x70x0-rc.6\tcy'; expect 'cut v0.70.0-rc.1' 'other versions, the final tag and near-miss names (dots are literal) do not count'
    base; D_TAGS=$'v0.70.0-rc.2\t'$A; expect "skip v0.70.0-rc.2 already points at $A" 're-run on an already-cut commit cuts nothing'
    base; D_BRANCH=main; expect 'skip branch main is not release/X.Y.Z' 'main is not a release branch'
    base; D_BRANCH=release/0.69.1-batch-2; expect 'skip branch release/0.69.1-batch-2 is not release/X.Y.Z' 'suffixed release branch refused'
    base; D_BRANCH=release/0.70; expect 'skip branch release/0.70 is not release/X.Y.Z' 'two-part version refused'
    base; D_HEAD_REPO=someone/aprender; expect 'skip head repository someone/aprender is not paiml/aprender' 'fork PR with a release/X.Y.Z head refused'
    base; D_JOBS=$'ci / gate\tfailure\nworkspace-test\tsuccess'; expect 'skip required check "ci / gate" concluded failure' 'red ci / gate cuts nothing'
    base; D_JOBS=$'ci / gate\tsuccess\nworkspace-test\tcancelled'; expect 'skip required check "workspace-test" concluded cancelled' 'cancelled workspace-test cuts nothing'
    base; D_JOBS=$'ci / gate\tsuccess'; expect 'skip required check "workspace-test" is absent from the run' 'a missing required check is not green'
    base; D_JOBS=$'ci / gate\tsuccess\nci / gate\tfailure\nworkspace-test\tsuccess'; expect 'skip required check "ci / gate" concluded success,failure' 'every job of the name must pass'
    base; D_JOBS=$'ci / gate\tskipped\nworkspace-test\tsuccess'; expect 'skip required check "ci / gate" concluded skipped' 'skipped is not success'
    base; D_TIP_SHA=$B; expect "skip $A is no longer the tip of release/0.70.0 (tip $B)" 'superseded push cuts nothing'
    base; D_HEAD_SHA=''; D_TIP_SHA=''; expect 'skip ? is no longer the tip of release/0.70.0 (tip ?)' 'empty head sha never cuts'
    base; D_FINALS=$'v0.70.0-rc.1\nv0.70.0'; D_TAGS=$'v0.70.0-rc.1\t'$B; expect 'skip final tag v0.70.0 already exists: release/0.70.0 is released' 'green run on a released branch cuts nothing (0.70.3-rc.1 misfire, 422)'
    base; D_FINALS=$'v0.70.0-rc.1\nv0.70.00\nv0.70.0x\nv0.70.01'; expect 'cut v0.70.0-rc.1' 'near-miss names are not the final tag'
    # The listing run_cut reads, end to end: an API body through tag_names_of_refs into rc_decide.
    base; D_FINALS=$(printf '%s' '[{"ref":"refs/tags/v0.70.0","node_id":"x","object":{"sha":"c","type":"commit"}},{"ref":"refs/tags/v0.70.0-rc.1"}]' | tag_names_of_refs)
    expect 'skip final tag v0.70.0 already exists: release/0.70.0 is released' 'compact matching-refs body naming the final tag -> skip'
    base; D_FINALS=$(printf '[\n  {\n    "ref": "refs/tags/v0.70.0-rc.2",\n    "object": {}\n  },\n  {\n    "ref": "refs/tags/v0.70.0",\n    "object": {}\n  }\n]\n' | tag_names_of_refs)
    expect 'skip final tag v0.70.0 already exists: release/0.70.0 is released' 'pretty-printed body, final tag listed last -> skip'
    base; D_FINALS=$(printf '[]' | tag_names_of_refs); expect 'cut v0.70.0-rc.1' 'empty listing ([]) -> no final tag'
    base; D_FINALS=$(printf '%s' '[{"ref":"refs/tags/v0.70.00"},{"ref":"refs/tags/v0.70.0-rc.3"}]' | tag_names_of_refs); expect 'cut v0.70.0-rc.1' 'listing with near-miss names only -> no final tag'
    # run_cut must fill D_FINALS from the listing through tag_names_of_refs, once.
    if [ "$(grep -cxF '        D_FINALS=$(printf '"'"'%s'"'"' "$body" | tag_names_of_refs)' "${BASH_SOURCE[0]}")" = 1 ]; then echo "  ok   run_cut fills D_FINALS from the v<X.Y.Z> listing via tag_names_of_refs"
    else echo "  FAIL run_cut no longer fills D_FINALS from the listing via tag_names_of_refs"; fail=1; fi
    # MUTANT: with the final-tag check deleted, the released-branch row must cut again.
    mut=$(mktemp) || return 2
    grep -vF 'grep -qxF "v$v"' "${BASH_SOURCE[0]}" > "$mut"
    got=$(D_REPO=paiml/aprender D_HEAD_REPO=paiml/aprender D_BRANCH=release/0.70.0 D_HEAD_SHA=$A D_TIP_SHA=$A \
          D_JOBS="$J_OK" D_TAGS='' D_FINALS='v0.70.0' bash -c ". '$mut' --source-only; rc_decide")
    if [ "$got" = 'cut v0.70.0-rc.1' ]; then echo "  ok   mutant (final-tag check deleted) cuts on a released branch: the released-branch row can see that defect"
    else printf '  FAIL final-tag mutant did not behave as a mutant: %s\n' "$got"; fail=1; fi
    rm -f -- "${mut:?}"
    # MUTANT: a decider with the required-check loop deleted must turn the red-gate row
    # the other way. Build it from THIS file, so the mutant tracks the shipped code.
    mut=$(mktemp) || return 2
    sed '/for name in "\${REQUIRED_CHECKS\[@\]}"; do/,/^    done$/d' "${BASH_SOURCE[0]}" > "$mut"
    # the mutant must hold FEWER uses of REQUIRED_CHECKS than this file (the loop is gone)
    loop_head='REQUIRED_CHECKS[@]'
    if [ "$(grep -cF "$loop_head" "$mut")" -ge "$(grep -cF "$loop_head" "${BASH_SOURCE[0]}")" ]; then echo "  FAIL mutant was not built (the check loop is still present)"; fail=1
    else
        got=$(D_REPO=paiml/aprender D_HEAD_REPO=paiml/aprender D_BRANCH=release/0.70.0 D_HEAD_SHA=$A D_TIP_SHA=$A \
              D_JOBS=$'ci / gate\tfailure\nworkspace-test\tsuccess' D_TAGS='' bash -c ". '$mut' --source-only; rc_decide")
        if [ "$got" = 'cut v0.70.0-rc.1' ]; then echo "  ok   mutant (check loop deleted) cuts on a red gate: the red-gate row can see that defect"
        else printf '  FAIL mutant did not behave as a mutant: %s\n' "$got"; fail=1; fi
    fi
    rm -f -- "$mut"
    full_run_rows || fail=1
    if [ "$fail" = 0 ]; then echo "$PROG self-test: PASS"; else echo "$PROG self-test: FAIL"; fi
    return "$fail"
}

# full_run_rows -- run_cut itself on a green release tip, GitHub stubbed; the real sha_checks.sh reads the stand-in
# gh. A row counts the writes made: the tag, the draft prerelease and the asset dispatch are three.
full_run_rows() {
    local d here fail=0 c=0123456789abcdef0123456789abcdef01234567
    here=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) && d=$(mktemp -d) || return 2
    cp -- "${BASH_SOURCE[0]}" "$d/rc_cut.sh" && cp -- "$here/sha_checks.sh" "$d/" && echo 'exit 0' > "$d/fleet_cells_gate.sh" || return 2
    # the mutant: the question is not asked
    sed 's|bash "$(dirname -- "${BASH_SOURCE\[0\]}")/sha_checks.sh" --full "$D_HEAD_SHA"|true|' "$d/rc_cut.sh" > "$d/mutant.sh"
    ! cmp -s "$d/rc_cut.sh" "$d/mutant.sh" || { echo "  FAIL the full-run mutant was not built"; fail=1; }
    stubbed_cut() (  # stubbed_cut <script> <FAKE_FULL_RUN> <dry 0|1>
        # shellcheck disable=SC1090
        . "$1" --source-only
        api_get() {
            case "$1" in
                actions/runs/1) printf '{"head_repository":{"full_name":"o/r"},"head_branch":"release/1.2.3","head_sha":"%s"}' "$c" ;;
                actions/runs/1/jobs*) printf '{"jobs":[{"name":"ci / gate","conclusion":"success"},{"name":"workspace-test","conclusion":"success"}]}' ;;
                git/ref/heads/*) printf '{"object":{"sha":"%s"}}' "$c" ;;
                git/matching-refs/*) printf '[]' ;;
                *) return 2 ;;
            esac
        }
        api_post() { echo "$1" >> "$d/writes"; case "$1" in actions/*) echo 204 ;; *) echo 201 ;; esac; }
        : "${GH_TOKEN:=none}" # run_cut demands one; the stubs above send it nowhere
        FAKE_FULL_RUN="@sha=$c;$2" GH="$here/fake_gh_full_run.sh" GITHUB_REPOSITORY=o/r \
            GITHUB_OUTPUT="$d/output" GITHUB_STEP_SUMMARY="$d/summary" run_cut 1 "$3"
    )
    row() {  # row <want rc> <want writes> <label> <script> <FAKE_FULL_RUN> <dry 0|1>
        local rc=0 n
        : > "$d/writes"
        stubbed_cut "$d/$4" "$5" "$6" > "$d/log" 2>&1 || rc=$?
        n=$(wc -l < "$d/writes")
        if [ "$rc" = "$1" ] && [ "$n" -eq "$2" ]; then printf '  ok   %s\n' "$3"
        else printf '  FAIL %s: rc %s, %s writes: %s\n' "$3" "$rc" "$n" "$(tail -n 1 "$d/log")"; fail=1; fi
    }
    row 0 3 'a green full run on the tip: tag, draft and dispatch are written' rc_cut.sh schedule 0
    row 1 0 'only the quick push run on the tip: nothing is written' rc_cut.sh push 0
    row 1 0 'only the quick push run: the dry run refuses too' rc_cut.sh push 1
    # #7073: only a run from main is counted. The planted judge counts release branches too.
    mkdir "$d/judge" && cp -- "$d/rc_cut.sh" "$d/fleet_cells_gate.sh" "$d/judge/" || return 2
    sed 's|if ($10 != "main") off|if ($10 != "main" \&\& $10 !~ /^release\\//) off|' "$d/sha_checks.sh" > "$d/judge/sha_checks.sh"
    ! cmp -s "$d/sha_checks.sh" "$d/judge/sha_checks.sh" || { echo "  FAIL the release-branch judge mutant was not built"; fail=1; }
    row 1 0 'a green full hand run from a release branch is not counted: nothing is written' rc_cut.sh 'workflow_dispatch branch=release/1.2.3' 0
    row 0 3 'mutant (the judge counts release branches) cuts on that run: the row above can see it' judge/rc_cut.sh 'workflow_dispatch branch=release/1.2.3' 0
    row 1 0 'a red full run: nothing is written' rc_cut.sh 'schedule concl=FAILURE gate=FAILURE' 0
    row 0 3 'mutant (the question deleted) cuts on the quick run alone: the rows above can see that' mutant.sh push 0
    FAKE_WANT_TOKEN=another row 1 0 'the full run cannot be read: nothing is written' rc_cut.sh schedule 0
    if grep -qF -- 'REFUSED to cut v1.2.3-rc.1 -- the full run of its commit could not be read' "$d/log"; then echo '  ok   a failed read is said to be one'
    else echo "  FAIL a failed read is not said to be one: $(tail -n 1 "$d/log")"; fail=1; fi
    rm -rf -- "${d:?}"
    return "$fail"
}

# ---- I/O: GitHub REST via curl + python3 (the fleet boxes carry no gh) ------------
api_get() {  # api_get PATH -> body on stdout; returns 2 on any failure
    curl -sSf -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/$GITHUB_REPOSITORY${1:+/$1}" || return 2
}
api_post() {  # api_post PATH JSON -> line 1 is the HTTP code, the rest is the body
    local out code
    out=$(mktemp) || return 2
    code=$(curl -sS -o "$out" -w '%{http_code}' -X POST -H "Authorization: Bearer $GH_TOKEN" \
        -H "Accept: application/vnd.github+json" "https://api.github.com/repos/$GITHUB_REPOSITORY/$1" -d "$2") || { rm -f -- "$out"; return 2; }
    printf '%s\n' "$code"; cat "$out"; rm -f -- "$out"
}
json() { python3 -c "import json,sys; d=json.load(sys.stdin); $1"; }
emit() { if [ -n "${GITHUB_OUTPUT:-}" ]; then printf '%s=%s\n' "$1" "$2" >> "$GITHUB_OUTPUT"; fi; }
summary() { if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then printf '%s\n' "$@" >> "$GITHUB_STEP_SUMMARY"; fi; printf '%s\n' "$@"; }
post_ok() {  # post_ok <want code> <what> <api_post output>
    local code; code=$(printf '%s\n' "$3" | head -1)
    [ "$code" = "$1" ] && return 0
    printf '%s: %s returned HTTP %s: %s\n' "$PROG" "$2" "$code" "$(printf '%s\n' "$3" | tail -n +2 | head -c 400)" >&2
    return 1
}

run_cut() {
    local run_id=$1 dry=$2 run v page body n decision tag out merged_at notes ref rc
    : "${GH_TOKEN:?GH_TOKEN is required}" "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
    run=$(api_get "actions/runs/$run_id") || { echo "$PROG: cannot read run $run_id" >&2; return 2; }
    D_REPO=$GITHUB_REPOSITORY
    D_HEAD_REPO=$(printf '%s' "$run" | json 'print((d.get("head_repository") or {}).get("full_name",""))') || return 2
    D_BRANCH=$(printf '%s' "$run" | json 'print(d.get("head_branch") or "")') || return 2
    D_HEAD_SHA=$(printf '%s' "$run" | json 'print(d.get("head_sha") or "")') || return 2
    D_JOBS='' D_TAGS='' D_TIP_SHA='' D_FINALS=''
    # Read the jobs, tip and tags only for a candidate; rc_decide still judges every field.
    if v=$(rc_version_of_branch "$D_BRANCH") && [ "$D_HEAD_REPO" = "$D_REPO" ]; then
        page=1
        while :; do  # CI can exceed one page of jobs once shards and matrices are counted: paginate
            body=$(api_get "actions/runs/$run_id/jobs?filter=latest&per_page=$PER_PAGE&page=$page") || { echo "$PROG: cannot read the jobs of run $run_id" >&2; return 2; }
            D_JOBS+=$(printf '%s' "$body" | json 'print("\n".join(j["name"]+"\t"+str(j.get("conclusion")) for j in d["jobs"]))')$'\n' || return 2
            n=$(printf '%s' "$body" | json 'print(len(d["jobs"]))') || return 2
            [ "$n" -lt "$PER_PAGE" ] && break
            page=$((page + 1))
        done
        body=$(api_get "git/ref/heads/release/$v") || { echo "$PROG: cannot read the tip of release/$v" >&2; return 2; }
        D_TIP_SHA=$(printf '%s' "$body" | json 'print(d["object"]["sha"])') || return 2
        # Every tag named v<X.Y.Z>*: the final tag, if it exists, is one of them (exact-name match in rc_decide).
        body=$(api_get "git/matching-refs/tags/v$v") || { echo "$PROG: cannot list the v$v* tags" >&2; return 2; }
        D_FINALS=$(printf '%s' "$body" | tag_names_of_refs)
        # matching-refs returns [] when nothing matches; an annotated tag is dereferenced to its commit.
        body=$(api_get "git/matching-refs/tags/v$v-rc.") || { echo "$PROG: cannot list the v$v-rc.* tags" >&2; return 2; }
        D_TAGS=$(printf '%s' "$body" | python3 -c '
import json, os, sys, urllib.request
def get(url):
    r = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"], "Accept": "application/vnd.github+json"})
    return json.load(urllib.request.urlopen(r))
for ref in json.load(sys.stdin):
    o = ref["object"]
    sha = o["sha"] if o["type"] == "commit" else get(o["url"])["object"]["sha"]
    print(ref["ref"][len("refs/tags/"):] + "\t" + sha)
') || { echo "$PROG: cannot resolve the v$v-rc.* tags" >&2; return 2; }
    fi
    decision=$(rc_decide)
    summary "### rc-cut: CI run $run_id on ${D_BRANCH:-?} @ ${D_HEAD_SHA:0:9}" "" "$decision"
    case "$decision" in
        skip*) emit result skip; return 0 ;;
        "cut "*) tag=${decision#cut } ;;
        *) echo "$PROG: rc_decide printed '$decision'" >&2; return 2 ;;
    esac
    emit tag "$tag"
    emit sha "$D_HEAD_SHA"   # rc-cut.yml gates exactly this commit before the real cut (#4287)

    # 0. The fleet (#4328 C4): no rc is cut while a fleet cell is RED, unless a dated waiver
    #    in scripts/release/fleet-waivers.tsv names it. The cells are infra-64's andon output
    #    (C3) on the fleet-state branch; missing or stale cells refuse too.
    local cells gate
    cells=$(mktemp) || return 2
    api_get "contents/fleet/cells.tsv?ref=fleet-state" 2>/dev/null \
        | json 'import base64; sys.stdout.write(base64.b64decode(d["content"]).decode())' > "$cells" 2>/dev/null || : > "$cells"
    gate=$(bash "$(dirname -- "${BASH_SOURCE[0]}")/fleet_cells_gate.sh" --cells "$cells" \
        --waivers "$(dirname -- "${BASH_SOURCE[0]}")/fleet-waivers.tsv"); rc=$?
    rm -f -- "$cells"
    summary "fleet cells: $gate"
    [ "$rc" = 0 ] || { echo "$PROG: REFUSED to cut $tag -- $gate (#4328 C4)" >&2; emit result fleet-red; return 1; }
    # 0b. The jobs read above are a quick run's. A tag also needs a green FULL run of ci.yml on exactly this commit.
    #     Asked before a dry run answers, and so again by the real cut.
    local full frc=0 why="no green full CI run on its commit, and only a commit of main can get one (gh workflow run ci.yml --ref main)"
    full=$(bash "$(dirname -- "${BASH_SOURCE[0]}")/sha_checks.sh" --full "$D_HEAD_SHA" 2>&1) || frc=$?
    [ "$frc" != 4 ] || why="the full run of its commit could not be read, so nothing is known about it"
    [ "$frc" = 0 ] || {
        summary "full run: $full"
        echo "$PROG: REFUSED to cut $tag -- $why" >&2
        emit result no-full-run; return 1; }
    if [ "$dry" = 1 ]; then summary "(dry run: no tag, release or dispatch written)"; emit result dry-run; return 0; fi

    # 1. The tag. Creating the ref first makes the name the lock: a concurrent cut of
    #    the same N gets 422 here and writes nothing else.
    out=$(api_post git/refs "{\"ref\":\"refs/tags/$tag\",\"sha\":\"$D_HEAD_SHA\"}") || return 1
    post_ok 201 "creating tag $tag" "$out" || return 1

    # 2. The prerelease, never latest, created as a DRAFT (#4327). Operator, 2026-09-24:
    #    "THE INSTANT we do a release candidate it needs to be on all hardware either before
    #    or same time". A draft is invisible to install.sh and the fleet poller; it becomes
    #    visible only when rc_fleet_stage.sh has installed and verified it on every
    #    reachable fleet host. The notes carry the provenance the fleet pins by (commit and
    #    gating run) and the merge time the <=45 min target is measured from.
    merged_at=$(api_get "commits/$D_HEAD_SHA" | json 'print(d["commit"]["committer"]["date"])') || merged_at=unknown
    cut_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)  # bashrs disable-line=DET002
    notes="Release candidate of ${v}, cut by CI (#4285). Not on crates.io.

Commit \`$D_HEAD_SHA\` on \`release/$v\`, merged $merged_at.
Gated by CI run https://github.com/$GITHUB_REPOSITORY/actions/runs/$run_id (\`ci / gate\` and \`workspace-test\` green).
Cut at $cut_at. binary-release.yml attaches the apr and pv assets to this DRAFT;
scripts/release/rc_fleet_stage.sh publishes it only after every reachable fleet host runs it (#4327).

Install: \`install.sh --version $tag\`, or \`install.sh --channel rc\` for the newest rc."
    body=$(TAG=$tag NOTES=$notes python3 -c 'import json,os; print(json.dumps({"tag_name":os.environ["TAG"],"name":os.environ["TAG"],"body":os.environ["NOTES"],"prerelease":True,"draft":True,"make_latest":"false"}))') || return 1
    out=$(api_post releases "$body") || return 1
    post_ok 201 "creating prerelease $tag (the tag exists; create the release and dispatch binary-release.yml by hand)" "$out" || return 1

    # 3. The assets. A GITHUB_TOKEN-created release does not fire `release: published`.
    ref=$(api_get "" | json 'print(d["default_branch"])') || ref=main
    out=$(api_post actions/workflows/binary-release.yml/dispatches "{\"ref\":\"$ref\",\"inputs\":{\"tag\":\"$tag\"}}") || return 1
    post_ok 204 "dispatching binary-release.yml for $tag" "$out" || return 1
    summary "Cut $tag at ${D_HEAD_SHA:0:9} as a DRAFT prerelease and dispatched binary-release.yml on $ref. Next: rc_fleet_stage.sh $tag --publish (#4327)."
    emit result cut
}

main() {
    local run_id='' dry=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --self-test) self_test; return $? ;;
            --source-only) return 0 ;;
            --run-id) run_id=${2:-}; shift 2 || return 2 ;;
            --dry-run) dry=1; shift ;;
            -h|--help) sed -n '2,48p' "${BASH_SOURCE[0]}"; return 0 ;;
            *) echo "$PROG: unknown argument $1" >&2; return 2 ;;
        esac
    done
    [[ "$run_id" =~ ^[0-9]+$ ]] || { echo "$PROG: --run-id <numeric CI run id> is required" >&2; return 2; }
    run_cut "$run_id" "$dry"
}

# Sourced with --source-only (the self-test's mutant): define the functions, run nothing.
if [ "${1:-}" = --source-only ]; then return 0 2>/dev/null || exit 0; fi
main "$@"
