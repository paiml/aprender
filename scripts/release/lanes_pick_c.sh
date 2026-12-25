#!/usr/bin/env bash
# lanes_pick_c.sh — C, the commit release-lanes-nightly measures (#5082 hit 5)
#
#   bash scripts/release/lanes_pick_c.sh c REPO REF EVENT SHA   # C on stdout
#   bash scripts/release/lanes_pick_c.sh --self-test | --mutants
#
# THE DEFECT (#5082). A scheduled release-lanes run measured `github.sha`, main's head when GitHub created the run.
# The train judges the commit tonight's scheduled nightly.yml measured, and GitHub creates the two runs minutes to
# hours late and not in cron order, so on 2026-10-07 the lanes measured 4098007133 while the train's night measured
# a719e1aa28: green lanes for a commit nobody shipped.
#
# THE PICK. REF set (a caller passed C) -> REF. EVENT schedule or workflow_dispatch (a night: "\"tonight\" is a
# concept we control", operator, relayed verbatim 2026-10-11) -> the head sha of the newest nightly.yml run on main
# whose event is schedule or workflow_dispatch, if GitHub created it in the last MAX_AGE_H hours (tonight's, not last
# night's). Any other event -> SHA. A night with no such run, or a failed read, prints not_measured and exits 2: the
# night path never falls back to SHA. Bounded API calls (no poll): run list plus /jobs per skipped candidate.
# Only tonight's scheduled gate names a night commit, in its succeeded step `night commit <sha>` (#7073).
#
# EXIT  c: 0 C printed · 2 not_measured · 3 a caller error · 4 (LANES_NIGHT_ONLY=1 only) read cleanly, no gate of tonight
#       named a commit. --self-test / --mutants: 0 green, 1 red.
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$HERE/$(basename -- "${BASH_SOURCE[0]}")"
export LP_WORKFLOW="${LP_WORKFLOW:-$(dirname "$SCRIPT_PATH")/../../.github/workflows/nightly.yml}" # --mutants runs a copy elsewhere
MAX_AGE_H=12            # the crons are 17 min apart and nightly.yml runs every 24 h: 12 h tells tonight from last night

caller_error() { printf 'lanes_pick_c: %s\n' "$1" >&2; exit 3; }
not_measured() { printf 'not_measured: %s\n' "$1" >&2; return 2; }
none_named() { [ -n "${LANES_NIGHT_ONLY:-}" ] || { not_measured "$1"; return; }; printf 'no_night_commit: %s\n' "$1" >&2; return 4; }

# NIGHT_JQ: the run list -> "sha epoch id [hand]" per candidate run whose event is a night's (schedule or workflow_dispatch) and
# whose branch is main, newest first; nothing when there is none. GitHub lists runs newest first.
NIGHT_JQ='[.workflow_runs[] | select((.event == "schedule" or .event == "workflow_dispatch") and .head_branch == "main")][] | "\(.head_sha) \(.created_at | fromdateiso8601) \(.id // "")\(if .event == "workflow_dispatch" then " hand" else "" end)"'

# JOBS_JQ: a run's /jobs JSON -> "ok" when at least one non-skipped, non-queued real night producer job ran (not
# release-rehearsal `pick` and not release-lanes consumers), "skip" on non-producer/queued runs, or "bad"/"cut"/"empty";
# "gate <name|nothing>" for a run whose gate job is not skipped: only its `night commit` step names a commit.
JOBS_JQ='if (.jobs | type) != "array" or (.total_count | type) != "number" then "bad"
elif .total_count > (.jobs | length) then "cut"
elif (.jobs | length) == 0 then "empty"
elif any(.jobs[]; .name == "pick" and .conclusion != "skipped") then "skip"
elif any(.jobs[]; .name == "gate" and .conclusion != "skipped") then "gate " + (([.jobs[] | select(.name == "gate") | .steps[]? | select(.conclusion == "success") | (.name // "") | capture("^night commit (?<s>[0-9a-f]{40})$").s] | .[0]) // "")
elif any(.jobs[]; (.status == "in_progress" or (.status == "completed" and .conclusion != "skipped")) and (.name | test("^(gate|deep-doctests|deep-nodefault|deep-bins-smoke|examples|models|readiness|milestone|preflight|crate-contents|reconcile)$"))) then "ok"
else "skip" end'

# tonight REPO -> C, rc 0; else 2 or 4. Only a scheduled run's gate names one; with no gate tonight, the newest lane run's head.
tonight() {
    local row sha created id hand now age jobs_ok head="" old="" saw=0
    row="$(gh api "repos/$1/actions/workflows/nightly.yml/runs?branch=main&per_page=30" \
        --jq "$NIGHT_JQ" 2>/dev/null)" \
        || { not_measured "the nightly.yml run list could not be read"; return; }
    [ -n "$row" ] || { none_named "nightly.yml has no scheduled or dispatched run on main"; return; }
    now="${LANES_NOW:-$EPOCHSECONDS}"   # bash 5; created_at is parsed by gh's jq: no date call (bashrs DET002)
    while IFS=' ' read -r sha created id hand; do
        if [ -n "${GITHUB_RUN_ID:-}" ] && [ "$id" = "$GITHUB_RUN_ID" ]; then continue; fi
        saw=1
        [[ $sha =~ ^[0-9a-f]{40}$ ]] || { not_measured "nightly.yml's newest run names no full sha: ${sha:0:60}"; return; }
        [[ $created =~ ^[0-9]+$ ]] || { not_measured "nightly.yml's newest run has no readable created_at"; return; }
        [[ $id =~ ^[0-9]+$ ]] || { not_measured "nightly.yml's newest run has no readable id"; return; }
        age=$((now - created))
        [ "$age" -ge 0 ] || { not_measured "nightly.yml's newest night run is not tonight's (created ${age}s ago, $sha)"; return; }
        [ "$age" -le $((MAX_AGE_H * 3600)) ] || { old="created ${age}s ago, $sha"; break; }
        jobs_ok="$(gh api "repos/$1/actions/runs/$id/jobs?per_page=100" \
            --jq "$JOBS_JQ" 2>/dev/null)" \
            || { not_measured "the jobs of nightly.yml run $id could not be read"; return; }
        case "$jobs_ok" in
            "gate "*) [ -z "$hand" ] || continue # a hand start names nothing for the night
                [ "$jobs_ok" = "gate " ] || { printf '%s\n' "${jobs_ok#gate }"; return 0; }
                none_named "tonight's 20:00 gate, run $id, has named no commit"; return ;;
            ok) [ -n "$head" ] || head=$sha ;;
            skip) ;;
            *) not_measured "the jobs of nightly.yml run $id could not be read (${jobs_ok:-empty})"; return ;;
        esac
    done <<< "$row"
    if [ -n "$head" ]; then # no gate run tonight, only lane runs
        [ -z "${LANES_NIGHT_ONLY:-}" ] || { none_named "no gate run of tonight: it names no night commit"; return; }
        printf '%s\n' "$head"; return 0
    fi
    [ -z "$old" ] || { none_named "nightly.yml's newest night run is not tonight's ($old)"; return; }
    if [ "$saw" -eq 0 ]; then none_named "nightly.yml has no scheduled or dispatched run on main"
    else none_named "nightly.yml has no scheduled or dispatched run on main with lane jobs"
    fi
}

# pick_c REPO REF EVENT SHA -> C on stdout
pick_c() {
    local repo=$1 ref=$2 event=$3 sha=$4
    if [ -n "$ref" ]; then
        [[ $ref =~ ^[0-9a-f]{40}$ ]] || caller_error "REF is not a 40-hex sha: ${ref:0:60}"
        printf '%s\n' "$ref"; return 0
    fi
    if [ "$event" = schedule ] || [ "$event" = workflow_dispatch ]; then tonight "$repo"; return; fi
    [[ $sha =~ ^[0-9a-f]{40}$ ]] || caller_error "SHA is not a 40-hex sha: ${sha:0:60}"
    printf '%s\n' "$sha"
}

# ---------------------------------------------------------------- the case table ---------------------------------
self_test() {
    local tmp pass=0 fail=0 now=2000000000 head night old
    tmp="$(mktemp -d)" || return 1
    head=$(printf 'a%.0s' {1..40}); night=$(printf 'b%.0s' {1..40}); old=$(printf 'c%.0s' {1..40})
    mkdir -p "$tmp/bin"
    # the fixture gh: routes runs list and per-run jobs queries (FX_RC / FX_JOBS_RC simulate read failures)
    cat > "$tmp/bin/gh" <<'GH'
#!/usr/bin/env bash
case "$*" in
  */actions/workflows/nightly.yml/runs*)
    [ -z "${FX_ROW:-}" ] || printf '%s\n' "$FX_ROW"
    exit "${FX_RC:-0}" ;;
  */actions/runs/*/jobs*)
    set -euo pipefail
    if [ -n "${FX_JOBS_RC:-}" ]; then exit "$FX_JOBS_RC"; fi
    id="${2##*runs/}"; id="${id%%/*}"
    if [ -n "${FX_JOBS_FAIL_ID:-}" ] && [ "$id" = "$FX_JOBS_FAIL_ID" ]; then exit 1; fi
    if [ -n "${FX_JOBS_MAP:-}" ]; then
      jq -c --arg id "$id" '.[$id] // error("missing run")' "$FX_JOBS_MAP" | jq -r "${4:-.}"
    else
      printf '%s\n' "${FX_JOBS:-ok}"
    fi ;;
  *) exit 1 ;;
esac
GH
    chmod +x "$tmp/bin/gh"
    at() { printf '%s' "$1"; }   # created_at as gh's jq prints it: epoch seconds (fromdateiso8601)
    # case_ NAME WANT_RC WANT_STDOUT WANT_STDERR ROW FX_RC REF EVENT SHA : WANT_STDERR is a substring ("" = any)
    case_() {
        local name=$1 want_rc=$2 want=$3 err=$4 o rc=0
        o="$(PATH="$tmp/bin:$PATH" GITHUB_RUN_ID="${FX_SELF_ID:-}" FX_ROW="$5" FX_RC="$6" FX_JOBS_MAP="${FX_JOBS_MAP:-}" FX_JOBS_RC="${FX_JOBS_RC:-}" FX_JOBS_FAIL_ID="${FX_JOBS_FAIL_ID:-}" LANES_NOW=$now bash "$SCRIPT_PATH" c paiml/aprender "$7" "$8" "$9" 2> "$tmp/err")" || rc=$?
        if [ "$rc" = "$want_rc" ] && [ "$o" = "$want" ] && { [ -z "$err" ] || grep -qF -- "$err" "$tmp/err"; }; then printf '  ok    %s\n' "$name"; pass=$((pass + 1))
        else printf '  BROKE %-46s rc %s stdout [%s] stderr [%s], wanted rc %s [%s] [%s]\n' "$name" "$rc" "$o" "$(head -c 120 "$tmp/err")" "$want_rc" "$want" "$err"; fail=$((fail + 1)); fi
    }
    # late start: main moved after nightly.yml was created, so github.sha is a later head; C is the train's commit
    case_ late_start_measures_the_nightlys_commit 0 "$night" "" "$night $(at $((now - 7 * 3600))) 101" "" "" schedule "$head"
    case_ an_on_time_night_measures_the_nightlys_commit 0 "$night" "" "$night $(at $((now - 600))) 101" "" "" schedule "$head"
    case_ lanes_created_before_nightly_is_not_measured 2 "" "is not tonight's" "$old $(at $((now - 24 * 3600))) 101" "" "" schedule "$head"
    case_ no_scheduled_nightly_is_not_measured 2 "" "has no scheduled or dispatched run" "" "" "" schedule "$head"
    case_ a_failed_read_is_not_measured 2 "" "could not be read" "$night $(at $((now - 600))) 101" 1 "" schedule "$head"
    case_ a_short_sha_is_not_measured 2 "" "names no full sha" "${night:0:10} $(at $((now - 600))) 101" "" "" schedule "$head"
    case_ a_run_dated_after_now_is_not_measured 2 "" "is not tonight's" "$night $(at $((now + 600))) 101" "" "" schedule "$head"
    case_ an_unreadable_date_is_not_measured 2 "" "no readable created_at" "$night yesterday-ish 101" "" "" schedule "$head"
    case_ a_missing_id_is_not_measured 2 "" "no readable id" "$night $(at $((now - 600)))" "" "" schedule "$head"
    case_ a_callers_ref_is_c 0 "$old" "" "$night $(at $((now - 600))) 101" "" "$old" schedule "$head"
    case_ a_short_ref_is_a_caller_error 3 "" "REF is not" "" "" "${old:0:10}" schedule "$head"
    # a dispatch is a night: it measures tonight's nightly.yml commit, as a schedule does, and never falls back to SHA
    case_ a_dispatch_measures_the_nightlys_commit 0 "$night" "" "$night $(at $((now - 600))) 101" "" "" workflow_dispatch "$head"
    case_ a_dispatch_with_no_night_is_not_measured 2 "" "has no scheduled or dispatched run" "" "" "" workflow_dispatch "$head"
    case_ another_event_measures_its_sha 0 "$head" "" "" "" "" push "$head"
    case_ another_event_with_no_sha_is_a_caller_error 3 "" "SHA is not" "" "" "" push ""
    # #8388: filter by real producer lane jobs (reject preflight, rehearsal, assets, train, evidence-only, release-lanes, queued, 0-job)
    cat > "$tmp/jobs.json" <<'JOBS'
{
  "900": {"total_count": 2, "jobs": [{"name": "deep-doctests", "status": "completed", "conclusion": "success"}, {"name": "gate", "status": "completed", "conclusion": "skipped"}]},
  "901": {"total_count": 3, "jobs": [{"name": "preflight-scope", "status": "completed", "conclusion": "success"}, {"name": "nightly-preflight", "status": "completed", "conclusion": "success"}, {"name": "gate", "status": "completed", "conclusion": "skipped"}]},
  "902": {"total_count": 2, "jobs": [{"name": "pick", "status": "completed", "conclusion": "success"}, {"name": "models", "status": "completed", "conclusion": "success"}]},
  "903": {"total_count": 2, "jobs": [{"name": "Rehearsal tag, and the rehearsal is still the release's build", "status": "completed", "conclusion": "success"}, {"name": "pv x86_64-unknown-linux-gnu on yoga", "status": "completed", "conclusion": "success"}]},
  "904": {"total_count": 2, "jobs": [{"name": "train", "status": "completed", "conclusion": "success"}, {"name": "andon", "status": "completed", "conclusion": "success"}]},
  "905": {"total_count": 4, "jobs": [{"name": "models-evidence", "status": "completed", "conclusion": "success"}, {"name": "readiness-inputs", "status": "completed", "conclusion": "success"}, {"name": "models", "status": "completed", "conclusion": "skipped"}, {"name": "readiness", "status": "completed", "conclusion": "skipped"}]},
  "906": {"total_count": 2, "jobs": [{"name": "deep-doctests", "status": "in_progress", "conclusion": null}, {"name": "gate", "status": "completed", "conclusion": "skipped"}]},
  "907": {"total_count": 44, "jobs": [{"name": "deep-doctests", "status": "completed", "conclusion": "success"}]},
  "908": {"total_count": 4, "jobs": [{"name": "pick C", "status": "completed", "conclusion": "success"}, {"name": "cleanroom-gpu", "status": "completed", "conclusion": "success"}, {"name": "cleanroom-cpu", "status": "completed", "conclusion": "success"}, {"name": "publish-dryrun", "status": "completed", "conclusion": "success"}]},
  "909": {"total_count": 3, "jobs": [{"name": "models-evidence", "status": "in_progress", "conclusion": null}, {"name": "models", "status": "queued", "conclusion": null}, {"name": "readiness", "status": "queued", "conclusion": null}]},
  "910": {"total_count": 0, "jobs": []},
  "911": {"total_count": 1, "jobs": [{"name": "gate", "status": "completed", "conclusion": "success", "steps": [{"name": "night commit cccccccccccccccccccccccccccccccccccccccc", "conclusion": "success"}]}]},
  "912": {"total_count": 1, "jobs": [{"name": "gate", "status": "completed", "conclusion": "success", "steps": [{"name": "night commit cccccccccccccccccccccccccccccccccccccccc", "conclusion": "skipped"}]}]},
  "913": {"total_count": 1, "jobs": [{"name": "gate", "status": "in_progress", "conclusion": null, "steps": []}]},
  "914": {"total_count": 1, "jobs": [{"name": "deep-doctests", "status": "in_progress", "conclusion": null, "steps": [{"name": "night commit cccccccccccccccccccccccccccccccccccccccc", "conclusion": "success"}]}]},
  "915": {"total_count": 1, "jobs": [{"name": "gate", "status": "in_progress", "conclusion": null, "steps": [{"name": "night commit bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "conclusion": "success"}]}]}
}
JOBS
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_skips_preflight_only_run_and_picks_lane_run 0 "$night" "" "$(printf '%s %s 901\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 7200)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_returns_not_measured_when_only_preflight_runs_exist 2 "" "with lane jobs" "$head $(at $((now - 600))) 901" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_skips_rehearsal_assets_and_train_runs 0 "$night" "" "$(printf '%s %s 903\n%s %s 902\n%s %s 904\n%s %s 900' "$head" "$(at $((now - 300)))" "$head" "$(at $((now - 600)))" "$head" "$(at $((now - 900)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_skips_models_evidence_only_run 0 "$night" "" "$(printf '%s %s 905\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_skips_release_lanes_consumer_run 0 "$night" "" "$(printf '%s %s 908\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_skips_queued_gated_lane_jobs 0 "$night" "" "$(printf '%s %s 909\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_fails_closed_on_zero_job_run 2 "" "could not be read" "$(printf '%s %s 910\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_accepts_in_progress_lane_run 0 "$night" "" "$night $(at $((now - 600))) 906" "" "" schedule "$head"
    FX_JOBS_RC=1 case_ tonight_fails_closed_when_jobs_unreadable 2 "" "could not be read" "$night $(at $((now - 600))) 900" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" FX_JOBS_FAIL_ID=908 case_ tonight_fails_closed_on_candidate_jobs_error 2 "" "could not be read" "$(printf '%s %s 908\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_fails_closed_when_jobs_truncated 2 "" "could not be read" "$night $(at $((now - 600))) 907" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_does_not_pick_past_max_age_after_preflight 2 "" "is not tonight's" "$(printf '%s %s 901\n%s %s 900' "$head" "$(at $((now - 600)))" "$old" "$(at $((now - 24 * 3600)))")" "" "" schedule "$head"
    FX_SELF_ID=906 FX_JOBS_MAP="$tmp/jobs.json" case_ tonight_excludes_self_run_id 0 "$night" "" "$(printf '%s %s 906\n%s %s 900' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ the_night_commit_is_read_from_its_step 0 "$old" "" "$night $(at $((now - 600))) 911" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ a_skipped_night_commit_step_is_not_read 2 "" "named no commit" "$night $(at $((now - 600))) 912" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 case_ night_only_no_run_names_one_is_4 4 "" "names no night commit" "$night $(at $((now - 600))) 101" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 case_ night_only_no_night_run_is_4 4 "" "has no scheduled or dispatched run" "" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 case_ night_only_only_last_nights_run_is_4 4 "" "is not tonight's" "$old $(at $((now - 24 * 3600))) 101" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 case_ night_only_a_failed_list_read_is_2 2 "" "could not be read" "$night $(at $((now - 600))) 101" 1 "" schedule "$head"
    LANES_NIGHT_ONLY=1 FX_JOBS_MAP="$tmp/jobs.json" case_ night_only_a_cut_jobs_list_is_2 2 "" "could not be read" "$night $(at $((now - 600))) 907" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 case_ night_only_an_unreadable_date_is_2 2 "" "no readable created_at" "$night yesterday-ish 101" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 FX_JOBS_MAP="$tmp/jobs.json" case_ night_only_looks_past_a_run_that_names_none 0 "$old" "" "$(printf '%s %s 900\n%s %s 911' "$head" "$(at $((now - 600)))" "$night" "$(at $((now - 3600)))")" "" "" schedule "$head"
    LANES_NIGHT_ONLY=1 FX_JOBS_MAP="$tmp/jobs.json" case_ a_gate_that_named_none_yet_stops_the_search 4 "" "named no commit" "$(printf '%s %s 913\n%s %s 911 hand' "$head" "$(at $((now - 1800)))" "$head" "$(at $((now - 23400)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ a_hand_start_after_the_gate_names_nothing 0 "$night" "" "$(printf '%s %s 911 hand\n%s %s 915' "$head" "$(at $((now - 600)))" "$head" "$(at $((now - 2400)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ the_gates_name_outranks_a_copied_one 0 "$night" "" "$(printf '%s %s 914\n%s %s 915' "$head" "$(at $((now - 600)))" "$head" "$(at $((now - 2400)))")" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ the_release_pick_stops_when_the_gate_named_none 2 "" "named no commit" "$head $(at $((now - 1800))) 913" "" "" schedule "$head"
    FX_JOBS_MAP="$tmp/jobs.json" case_ the_release_pick_takes_the_newest_lane_runs_head 0 "$night" "" "$(printf '%s %s 906\n%s %s 900' "$night" "$(at $((now - 600)))" "$old" "$(at $((now - 3600)))")" "" "" schedule "$head"
    # NIGHT_JQ over a run list (newest first): jcase NAME WANT RUN... with RUN = "event branch sha id"
    jcase() {
        local name=$1 want=$2 o r ev br sh id js="" ; shift 2
        for r in "$@"; do read -r ev br sh id <<< "$r"; js="$js${js:+,}{\"id\":$id,\"event\":\"$ev\",\"head_branch\":\"$br\",\"head_sha\":\"$sh\",\"created_at\":\"2026-10-11T04:00:00Z\"}"; done
        o="$(printf '{"workflow_runs":[%s]}' "$js" | jq -r "$NIGHT_JQ" 2>&1)"
        if [ "$o" = "$want" ]; then printf '  ok    %s\n' "$name"; pass=$((pass + 1))
        else printf '  BROKE %-46s got [%s], wanted [%s]\n' "$name" "$o" "$want"; fail=$((fail + 1)); fi
    }
    local ts=1791691200
    jcase the_list_read_takes_a_scheduled_run "$(printf '%s %s 11\n%s %s 10' "$night" "$ts" "$old" "$ts")" "schedule main $night 11" "schedule main $old 10"
    jcase the_list_read_marks_a_hand_start "$(printf '%s %s 12 hand\n%s %s 10' "$night" "$ts" "$old" "$ts")" "workflow_dispatch main $night 12" "schedule main $old 10"
    jcase the_list_read_skips_a_push "$night $ts 13" "push main $head 14" "schedule main $night 13"
    jcase the_list_read_skips_another_branch "$night $ts 15 hand" "workflow_dispatch feature $head 16" "workflow_dispatch main $night 15"
    jcase the_list_read_of_no_night_is_empty "" "push main $head 17"
    # the night-c job's own step, with this picker stubbed: an unread GitHub warns, "no commit yet" does not, both stay green
    mkdir -p "$tmp/step/scripts/release"
    # shellcheck disable=SC2016
    printf '%s\n' '[ "$PICK_RC" != 0 ] || echo 0123' 'exit "$PICK_RC"' > "$tmp/step/scripts/release/lanes_pick_c.sh"
    night_c() { # night_c NAME PICKER-RC WANT
        local run out rc=0
        run=$(awk '/^  night-c:$/ { j = 1; next } j && /^  [^ ]/ { exit } r && !/^          / { exit } r { sub(/^          /, ""); print } j && /^      - id: c$/ { s = 1 } s && /^        run: [|]$/ { r = 1 }' "$LP_WORKFLOW")
        : > "$tmp/step/out"
        out=$(cd "$tmp/step" && PICK_RC=$2 GITHUB_OUTPUT=out GITHUB_REPOSITORY=o/r GITHUB_SHA=$head bash -e -c "${run:-exit 9}" 2>&1) || rc=$?
        out="rc=$rc $(cat "$tmp/step/out") warnings=$(grep -c '^::warning::' <<<"$out")"
        if [ "$out" = "$3" ]; then printf '  ok    %s\n' "$1"; pass=$((pass + 1))
        else printf '  BROKE %-46s got [%s], wanted [%s]\n' "$1" "$out" "$3"; fail=$((fail + 1)); fi
    }
    night_c night_c_step_names_the_commit 0 "rc=0 c=0123 warnings=0"
    night_c night_c_step_is_quiet_before_a_night_commit_is_named 4 "rc=0 c= warnings=0"
    night_c night_c_step_warns_when_github_was_not_read 2 "rc=0 c= warnings=1"
    rm -rf -- "${tmp:?}"
    printf -- '--- %s/%s rows ---\n' "$pass" "$((pass + fail))"
    [ "$fail" -eq 0 ]
}

# each row: NAME SED-EXPR applied to this script; the case table must go red
LP_MUTANTS='m1_schedule_falls_back_to_the_head s/then tonight "\$repo"; return; fi/then tonight "$repo" || printf "%s\\n" "$sha"; return 0; fi/
m2_schedule_takes_the_head s/^    if \[ "\$event" = schedule \] || .*; then tonight "\$repo"; return; fi$/:/
m3_last_nights_run_accepted s/\[ "\$age" -le \$((MAX_AGE_H \* 3600)) \]/true/
m4_future_run_accepted s/^        \[ "\$age" -ge 0 \] || { not_measured .*$/        :/
m5_short_sha_accepted s/{40}\$ \]\] || { not_measured "nightly/{1,40}$ ]] || { not_measured "nightly/
m6_failed_read_ignored s/2>\/dev\/null)" \\$/2>\/dev\/null || true)" \\/
m7_ref_ignored s/^    if \[ -n "\$ref" \]; then$/    if false; then/
m8_empty_run_list_passes s/\[ -n "\$row" \] || { none_named/true || { none_named/
m9_dispatch_is_not_a_night s/ || \[ "\$event" = workflow_dispatch \]//
m10_list_drops_dispatch s/ or .event == "workflow_dispatch"//
m11_list_takes_any_event s/(.event == "schedule" or .event == "workflow_dispatch") and //
m12_list_takes_any_branch s/ and .head_branch == "main"//
m13_preflight_only_run_accepted s/elif any(.jobs\[\]; (.status == "in_progress".*then "ok"/elif true then "ok"/
m14_rehearsal_pick_accepted s/\.name == "pick" and \.conclusion != "skipped"/false/
m15_skipped_lane_job_counts s/\.status == "completed" and \.conclusion != "skipped"/.status == "completed"/
m40_night_commit_step_ignored s/then "gate " + .*$/then "ok"/
m41_skipped_night_step_read s/select(\.conclusion == "success") | (\.name/select(true) | (.name/
m42_night_only_ignored s/^        \[ -z "\${LANES_NIGHT_ONLY:-}" \] || { none_named "no gate.*$/        :/
m43_a_hand_start_names_the_night s/\[ -z "\$hand" \] || continue/:/
m46_an_unnamed_gate_does_not_stop s/none_named "tonight.s 20:00 gate, run \$id, has named no commit"; return/:/
m47_the_oldest_lane_head_is_picked s/ok) \[ -n "\$head" \] || head=\$sha ;;/ok) head=$sha ;;/
m44_no_name_read_is_2 s/return 4; }$/return 2; }/
m45_failed_list_read_is_4 s/|| { not_measured "the nightly\.yml run list could not be read"/|| { none_named "the nightly.yml run list could not be read"/
m16_queued_lane_job_counts s/\.status == "in_progress"/.status == "in_progress" or .status == "queued"/
m17_zero_job_run_skipped s/then "empty"/then "skip"/
m18_failed_jobs_read_ignored s/not_measured "the jobs of nightly\.yml run \$id could not be read"; return/jobs_ok=ok/
m19_truncated_jobs_accepted s/elif \.total_count > (\.jobs | length) then "cut"/elif false then "cut"/
m20_missing_id_accepted s/has no readable id"; return; }/has no readable id"; :; }/
m21_self_run_not_excluded s/^        if \[ -n "\${GITHUB_RUN_ID:-}" \] && \[ "\$id" = "\$GITHUB_RUN_ID" \]; then continue; fi$/        :/
m22_release_lanes_job_counts s/|reconcile)/|reconcile|cleanroom-gpu)/'

mutants() {
    local tmp pass=0 fail=0 name expr o rc m
    tmp="$(mktemp -d)" || return 1
    m="$tmp/lanes_pick_c.sh"
    cp "$SCRIPT_PATH" "$m"
    if ! bash "$m" --self-test > /dev/null 2>&1; then printf '  BROKE %-46s the unmutated script is not green in the mutant dir\n' baseline; rm -rf -- "${tmp:?}"; return 1; fi
    while read -r name expr; do
        [ -n "$name" ] || continue
        sed -e "$expr" "$SCRIPT_PATH" > "$m"
        if cmp -s "$SCRIPT_PATH" "$m"; then printf '  BROKE %-46s changed nothing: its pattern no longer matches\n' "$name"; fail=$((fail + 1)); continue; fi
        if ! bash -n "$m" 2>/dev/null; then printf '  BROKE %-46s does not parse\n' "$name"; fail=$((fail + 1)); continue; fi
        o="$(bash "$m" --self-test 2>&1)"; rc=$?
        case "$rc:$o" in
            0:*) printf '  BROKE %-46s SURVIVED: the case table stayed green\n' "$name"; fail=$((fail + 1)) ;;
            *"  BROKE "*) printf '  ok    %-46s killed\n' "$name"; pass=$((pass + 1)) ;;
            *) printf '  BROKE %-46s exit %s with no broken row: not a kill\n' "$name" "$rc"; fail=$((fail + 1)) ;;
        esac
    done < <(printf '%s\n' "$LP_MUTANTS")
    printf -- '--- %s/%s mutants killed ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}

case "${1:-}" in
    --self-test) self_test; exit $? ;;
    --mutants) mutants; exit $? ;;
    c) [ $# -eq 5 ] || caller_error "usage: c REPO REF EVENT SHA"; pick_c "$2" "$3" "$4" "$5"; exit $? ;;
    *) caller_error "usage: c REPO REF EVENT SHA | --self-test | --mutants" ;;
esac
