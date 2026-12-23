#!/usr/bin/env bash
# Every silicon axis we claim to cover must have been EXERCISED — and every axis
# we have DEFERRED must still be deferred for a reason.
#
# WHY THIS EXISTS (paiml/infra#361).
#
# aprender's correctness is silicon-dependent: SIMD paths, CUDA kernels, arch
# intrinsics, float behaviour. Today two axes are exercised nightly — x86_64-CPU
# and aarch64+Blackwell — and the gap widened on purpose: paiml/aprender#2740
# makes cuda-nightly gx10-only because its x86_64 GPU leg ran on lambda-labs,
# which must never be a CI host (paiml/infra#359). sm_89 was the STABLE reference
# and sm_121 the higher-risk target with a history of JIT bugs. We now gate only
# the risky one.
#
# That is a defensible trade, but an UNRECORDED one decays into "we test on
# whatever is plugged in". So the axes live in .github/silicon-coverage.txt and
# this asks GitHub what actually ran on them.
#
# COVERAGE IS A RUN, NOT A RUNNER (R-5, docs/specifications/yoga-nightly-job.md
# §9.2 — the recommendation this guard's own output produced).
#
# Until 2026-09-09 the question was "could some online runner serve this
# selector?" and the answer was called coverage. It is not coverage, and the
# fleet proved it the same week: paiml/infra#486 registered `yoga-gpu` with
# labels gpu,yoga,cuda,ada, and this guard immediately reported
#
#     PROMOTE   x86_64-cuda-sm89   marked pending:361, but yoga-gpu can serve it NOW
#
# on a fleet where NOT ONE JOB had ever carried that selector. Promoting the
# ledger line on that evidence is exactly the blanket exemption the ledger
# exists to prevent — the axis would have read `required … ok` for ever while
# nothing executed on the box. So the question is now:
#
#     did a job CARRYING this selector CONCLUDE inside its cadence window?
#
# and a runner that can serve an axis nothing has run is `ready`, which is a
# different and much weaker claim than `covered`.
#
# TWO DIRECTIONS, and the second is the one that keeps the ledger honest:
#
#   required   -> FAIL if nothing has run. A lane that silently stops covering
#                 an architecture looks exactly like one that never covered it.
#   pending:N  -> FAIL if something HAS run. At that moment the only thing
#                 between us and the coverage is a line in a policy file, and a
#                 "pending" that survives its own blocker is how a debt ledger
#                 becomes a blanket exemption.
#
# SELECTOR SEMANTICS, because getting this backwards is the fleet's recorded
# mistake (paiml/infra#352): a `runs-on` list matches a runner when EVERY named
# label is present on that runner. Extra runner labels never exclude. So "can
# this axis run?" is "does some online runner's label set CONTAIN all of ours?",
# and "did it run?" is the same containment against the labels a JOB asked for.
#
# INSTRUMENT PROBES, all three mandatory:
#   1. --self-test runs committed fixtures through the matcher and demands each
#      verdict. A matcher that cannot tell a subset from a superset exits 2.
#   2. POSITIVE CONTROLS on the live API: the runner listing AND the concluded-job
#      ledger must both be non-empty. Zero looks identical whether the fleet is
#      down or the token lost its scope, and blind is a NO-GO. "0 violations over
#      0 files" is this fleet's signature defect.
#   3. --fixture <dir> runs the whole classification against a committed
#      runner-listing + job-ledger pair with no network at all. That is what
#      scripts/test_silicon_coverage_run_probe.sh drives, in both polarities and
#      under a mutation that removes the run probe.
#   4. --self-test ALSO runs this script END TO END against a PATH-shimmed `gh`
#      serving canned API pages (PMAT-3337). Every unmodelled call exits 97 and
#      is logged, so a row can never pass on a call the table did not model.
#
# AUTH: the runner's ambient org-scoped gh auth. GPU runners are REPO-scoped and
# invisible in the org listing, so BOTH lists are read and merged — that
# invisibility is exactly why yoga-gpu's absence went unnoticed for months.
#
# EVIDENCE IS READ PER AXIS-CARRYING WORKFLOW (PMAT-3337, paiml/aprender#3337).
#
# Until 2026-09-16 the ledger came from the repo-wide `actions/runs?event=…`
# listings of EVERY workflow, sorted newest-first and truncated at a global
# RUN_CAP of 60. Measured in CI on 2026-09-15, same script, same policy:
#
#     16:27Z #3320  200 listed (within 30d: 25 scanned, 175 older, 0 over the cap)  -> NO-GO
#     19:23Z #3114  200 listed (within 30d: 60 scanned, 75 older, 65 over the cap)  -> UNCOVERED sm89
#     19:31Z local  same listing shape                                              -> GO
#
# The cap made coverage a function of how many OTHER workflows had run since
# the carrying one, and an event page with nothing recent failed every PR's
# guard-tree on a view of the API. Both are the Probe-2b shape: an absence this
# guard never looked for, scored as evidence of absence.
#
# So each axis's workflow(s) are DERIVED from the tree — the policy names a job,
# `.github/workflows/*.yml` says which file declares a job with that id or
# `name:` — and each is asked for exactly its own runs inside the lookback
# (`actions/workflows/<file>/runs?event=<e>&created=>=<date>`), paginated under
# a bounded page cap. Deriving is fail-safe in the same direction as the 4th
# column: rename the job and no workflow is read, so the axis goes red.
#
# A page cap that is reached before the listing is exhausted is NOT a negative.
# An axis not found in a truncated read scores TRUNCATED (unknown, exit 2) with
# the counts it did read — never UNCOVERED, STALE or MISSING.
#
# AN API READ THAT FAILS IS NOT_MEASURED, AND GH'S OWN WORDS ARE KEPT (#5031).
# On merge-queue run 38024320873 (2026-10-10 04:56Z) one run's jobs page could
# not be read. The guard went NO-GO, scored two deferred axes TRUNCATED, and
# explained it as a page cap or an inconsistent listing — neither had happened.
# gh's stderr went to /dev/null, so nothing said why the read failed; the same
# page read cleanly afterwards. Now every gh read keeps its stderr: a failed
# read prints a `... FAILED` line carrying gh's message, and an axis whose
# only hole is an unread jobs page scores NOT_MEASURED (unknown, exit 2). That
# is still a refusal: a failed read is no evidence either way, so it is never
# a coverage gap and never a pass.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
POLICY="${SILICON_POLICY:-$REPO_ROOT/.github/silicon-coverage.txt}"
WORKFLOWS_DIR="${SILICON_WORKFLOWS_DIR:-$REPO_ROOT/.github/workflows}"
ORG="${ORG:-paiml}"
REPO="${GITHUB_REPOSITORY:-paiml/aprender}"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}"

# CADENCE, mirrored from machines/clean-room/lane-liveness.sh in paiml/infra: an
# axis is late when its newest run is older than max(STALE_DAYS, 2 x its own
# observed interval). Two sources, the WIDER wins, so neither can tighten the
# other.
#
# WHY THE FLOOR AND NOT ONLY THE OBSERVED GAPS. lane-liveness measured what
# happens without one: a new weekly lane with two runs was reported DEAD on days
# 4-7 of every week for its first three weeks, because a gap estimator needs
# samples it does not have yet. The floor is what makes a BRAND NEW axis
# judgeable at all, and D-2 (operator, 2026-09-09: "yoga should test nightly")
# makes 3 days the right one for every axis here.
STALE_DAYS="${SILICON_STALE_DAYS:-3}"
LOOKBACK_DAYS="${SILICON_LOOKBACK_DAYS:-30}"
# Pagination of ONE workflow's ONE event listing. There is deliberately no
# repo-wide run cap: a cap shared across workflows is what let other lanes push
# an axis's carrying run out of the read (PMAT-3337).
PAGE_SIZE="${SILICON_PAGE_SIZE:-100}"
PAGE_CAP="${SILICON_PAGE_CAP:-10}"
TAB="$(printf '\t')"
api_calls=0
probe_calls=0
reread_calls=0
retry_calls=0
# A 5xx read is retried up to this many reads in all, this many seconds apart (#5212).
GH_READ_TRIES="${SILICON_GH_TRIES:-3}"
GH_RETRY_SLEEP="${SILICON_GH_RETRY_SLEEP:-5}"
EMPTY_REREAD_SLEEP="${SILICON_EMPTY_REREAD_SLEEP:-20}"

# labels_contain <runner-label-csv> <required-label-csv>
# 0 when every required label is present in the runner's set. Case-insensitive:
# GitHub's built-in labels are `Linux`/`X64`/`ARM64` and a selector may spell
# them either way.
# All locals are `_lc_`-prefixed. The first version used `_have`/`_want`, which
# are also the loop variables in selftest() — POSIX sh has no function scope, so
# the call CLOBBERED the caller's expectation and every case compared a verdict
# against a label string. The self-test caught it on the first run, which is the
# only reason to have one.
# _lc_lower <text>: the text in _lc_out, ASCII letters lower-cased as `tr 'A-Z' 'a-z'` did. Printable
# ASCII is lowered in-shell (no fork: this runs thousands of times per run); anything else (control
# characters, non-ASCII) still goes through tr, so the bytes are the same either way.
_lc_lower() {
    case "$1" in
        *[!\ -~]*) _lc_out="$(printf '%s' "$1" | tr 'A-Z' 'a-z')" ;;
        *) _lc_out="${1,,}" ;;
    esac
}
labels_contain() {
    _lc_lower "$1"; _lc_have=",$_lc_out,"
    _lc_lower "$2"; _lc_want="$_lc_out"
    _lc_ifs="$IFS"; IFS=','
    for _lc_l in $_lc_want; do
        [ -n "$_lc_l" ] || continue
        case "$_lc_have" in
            *",$_lc_l,"*) ;;
            *) IFS="$_lc_ifs"; return 1 ;;
        esac
    done
    IFS="$_lc_ifs"
    return 0
}

selftest() {
    _broken=0
    # runner labels                    | selector                | want (0=serves)
    for _case in \
        "self-hosted,linux,x64,clean-room,intel|self-hosted,clean-room,intel|0" \
        "self-hosted,linux,arm64,gpu,gx10,cuda,blackwell,gb10|self-hosted,gpu,gx10,cuda,blackwell|0" \
        "self-hosted,linux,x64,clean-room,intel|self-hosted,gpu,gx10|1" \
        "self-hosted,linux,arm64,gpu,gx10,cuda|self-hosted,gpu,gx10,cuda,blackwell|1" \
        "self-hosted,Linux,ARM64,gpu,gx10,cuda,blackwell|self-hosted,gpu,gx10,cuda,blackwell|0" \
        "self-hosted,linux,x64,cuda,gpu,lambda-4090|self-hosted,gpu,yoga,cuda,ada|1" \
        ; do
        _have="${_case%%|*}"; _rest="${_case#*|}"
        _want_sel="${_rest%%|*}"; _want="${_rest#*|}"
        if labels_contain "$_have" "$_want_sel"; then _got=0; else _got=1; fi
        if [ "$_got" != "$_want" ]; then
            printf '  [%s] vs [%s]: expected %s (0=serves), got %s\n' \
                "$_have" "$_want_sel" "$_want" "$_got"
            _broken=$((_broken + 1))
        fi
    done
    if [ "$_broken" -gt 0 ]; then
        printf 'INSTRUMENT BROKEN — the label matcher cannot classify its own cases.\n'
        printf 'Refusing to report on the fleet with a matcher that failed its own tests.\n'
        return 2
    fi
    printf 'self-test: 6 label cases, matcher classifies all of them as specified\n'
    return 0
}

# iso_epoch <ISO-8601 Z> -> seconds since epoch, or nothing (rc 1) if unparseable.
# Parses a timestamp the API GAVE us; the only wall clock read is `now` below.
iso_epoch() {
    [ -n "${1:-}" ] || return 1
    # Deterministic: the instant comes from $1, an API timestamp, not the clock.
    date -u -d "$1" +%s 2>/dev/null  # bashrs disable-line=DET002
}

# epoch_day <epoch> -> YYYY-MM-DD (UTC) of that instant. Deterministic: $1.
epoch_day() {
    date -u -d "@$1" +%Y-%m-%d 2>/dev/null  # bashrs disable-line=DET002
}

# gh_err <stderr file> -> what a failed gh call printed on stderr, as one line
# (lines joined by " | ", at most 300 bytes). A failed read's own message is the
# only record of WHY it failed; run 38024320873 threw it away (#5031).
gh_err() {
    awk 'NF { sub(/[[:space:]]+$/, ""); s = s (s == "" ? "" : " | ") $0 }
         END { if (s == "") s = "(gh printed nothing on stderr)"; print substr(s, 1, 300) }' "$1" 2>/dev/null \
        || printf '(stderr of the failed call could not be read)\n'
}

# gh_read <stderr file> <gh args>... -> one API read, retried while gh says the
# SERVER failed (HTTP 5xx) or the TRANSPORT dropped it (HTTP/2 stream CANCEL,
# reset, EOF, timeout: run 39081569168, L23), at most GH_READ_TRIES reads in all (#5212). One
# [run] is ~75 reads, and a single 502 on any of them turned x86-main red on
# runs 38222226230, 38241398316 and 38246271098. A retried read that answers is
# a measured read. One that is still failing after the last try fails exactly as
# before: rc 1, gh's words from the last try in <stderr file>, plus the number of
# reads made. A 4xx is never retried, because asking again gets the same answer.
# stdout comes only from the read that succeeded. On an error, gh writes the
# error body to stdout too, and a failed try must not leave it in the output.
# Callers run this in the guard's own shell, never in $( ), so the counters hold.
gh_read() {
    _gr_ef="$1"; shift
    _gr_n=1
    _gr_of="$(mktemp)" || return 1
    while :; do
        if gh "$@" > "$_gr_of" 2> "$_gr_ef"; then
            cat "$_gr_of"; rm -f "${_gr_of:?}"; return 0
        fi
        if [ "$_gr_n" -ge "$GH_READ_TRIES" ] || ! grep -Eq 'HTTP 5[0-9][0-9]|stream error|CANCEL; received from peer|connection reset|unexpected EOF|i/o timeout|TLS handshake timeout' "$_gr_ef"; then
            [ "$_gr_n" -gt 1 ] && printf '(failed on all %s reads)\n' "$_gr_n" >> "$_gr_ef"
            rm -f "${_gr_of:?}"; return 1
        fi
        _gr_n=$((_gr_n + 1))
        api_calls=$((api_calls + 1)); retry_calls=$((retry_calls + 1))
        sleep "$GH_RETRY_SLEEP"
    done
}
# ── THE RUN PROBE ───────────────────────────────────────────────────────────
# axis_evidence <jobs-tsv> <selector> <job-name glob>
#
# Every concluded job that CARRIED this selector AND answers to this name,
# newest first, one per line:
#
#     <completed_at>\t<conclusion>\t<workflow>\t<job>
#
# and nothing at all when none did. ISO-8601 Z is fixed width, so a lexical
# reverse sort IS a chronological one — no date arithmetic needed to order them
# (the same trick lane-liveness.sh uses to pick a newest run).
#
# The ledger's third column is a job's `labels`, which the API defines as the
# `runs-on` list the job ASKED FOR — not the label set of the runner that
# happened to take it. That is the same containment question the policy declares,
# asked of a job instead of a machine.
#
# WHY THE NAME AND NOT ONLY THE LABELS. Measured on the first live run of this
# rewrite, 2026-09-09:
#
#     ok  x86_64-cpu  failure 2026-09-09T09:00:26Z 0d ago — Silicon Nightly / summary
#
# `summary` is silicon-nightly's needs-aggregator. It runs `runs-on:
# [self-hosted, clean-room, intel]` and no tests at all, so it carries the axis's
# selector perfectly — as does every other job in the repo that lands on the
# intel pool, of which there were 100+ in the same window. A pool label set does
# not name an axis, and scoring coverage off one means `x86_64-cpu` reads green
# for as long as ANY job touches intel. That is the same shape as the defect R-5
# fixes, one level down: a probe answering a question adjacent to the one asked.
#
# So the policy's 4th column NAMES the job, and the link is fail-safe: rename the
# job and the axis goes UNCOVERED (red), never silently green. An axis with no
# 4th column still matches on labels alone and SAYS SO in its verdict line.
#
# MUTATION SEAM (§9.2). scripts/test_silicon_coverage_run_probe.sh replaces this
# function's body with a fixed fresh positive and REQUIRES the UNCOVERED fixture
# to go green. If it stays red the probe is not what produces the verdict, and
# the whole R-5 change is decoration. Keep the BEGIN/END markers and the closing
# brace in column 0; the mutator finds the body by them.
# MUTATION-SEAM-BEGIN axis_evidence
axis_evidence() {
    _ax_jobs="$1"; _ax_sel="$2"; _ax_glob="${3:-*}"
    while IFS="$TAB" read -r _ax_ts _ax_concl _ax_labels _ax_job _ax_wf _ax_rid; do
        [ -n "$_ax_ts" ] || continue
        labels_contain "$_ax_labels" "$_ax_sel" || continue
        # Unquoted on purpose: the 4th policy column is a GLOB, matched against
        # the job name the API reports (a matrix leg appends " (params)").
        # shellcheck disable=SC2254
        case "$_ax_job" in $_ax_glob) ;; *) continue ;; esac
        printf '%s\t%s\t%s\t%s\n' "$_ax_ts" "$_ax_concl" "${_ax_wf:-?}" "${_ax_job:-?}"
    done < "$_ax_jobs" | sort -r
}
# MUTATION-SEAM-END axis_evidence

# ── WHICH WORKFLOW CARRIES AN AXIS ──────────────────────────────────────────
# workflow_jobs <workflows dir> -> "<file>\t<job id>\t<job name>" per job.
#
# NOT A YAML PARSER, same posture as check_silicon_cuda.sh: a job is a 2-space
# key under the top-level `jobs:`, and its name is the 4-space `name:` under it
# (step names sit deeper, under `- name:`). The API reports a job by `name:`
# when one is set and by its id otherwise, so both are emitted and either may
# match the policy's glob. A templated name is matched by its id only.
workflow_jobs() {
    for _wj_f in "$1"/*.yml "$1"/*.yaml; do
        [ -f "$_wj_f" ] || continue
        awk -v f="${_wj_f##*/}" -v q="'" '
            function emit() { printf "%s\t%s\t%s\n", f, id, name; id = "" }
            /^jobs:[[:space:]]*(#.*)?$/ { injobs = 1; next }
            /^[^[:space:]#]/ { if (id != "") emit(); injobs = 0; next }
            injobs && /^  [A-Za-z0-9_-]+:[[:space:]]*(#.*)?$/ {
                if (id != "") emit()
                id = $1; sub(/:$/, "", id); name = ""; next
            }
            injobs && id != "" && name == "" && /^    name:/ {
                n = $0
                sub(/^    name:[[:space:]]*/, "", n)
                sub(/[[:space:]]+#.*$/, "", n)
                gsub("^[\"" q "]|[\"" q "]$", "", n)
                name = n; next
            }
            END { if (id != "") emit() }
        ' "$_wj_f"
    done
}

# axis_workflows <workflows dir> <job glob> -> workflow file names, one per line.
axis_workflows() {
    _aw_glob="$2"
    workflow_jobs "$1" | while IFS="$TAB" read -r _aw_f _aw_id _aw_name; do
        [ -n "$_aw_f" ] || continue
        # shellcheck disable=SC2254
        case "$_aw_id" in $_aw_glob) printf '%s\n' "$_aw_f"; continue ;; esac
        [ -n "$_aw_name" ] || continue
        case "$_aw_name" in *'${{'*) continue ;; esac
        # shellcheck disable=SC2254
        case "$_aw_name" in $_aw_glob) printf '%s\n' "$_aw_f" ;; esac
    done | sort -u
}

# Folded workflow predecessors (DEVOPS-001, paiml/aprender#8065):
# silicon-nightly.yml and cuda-nightly.yml were folded into nightly-gpu.yml.
# Before nightly-gpu.yml lands on the default branch, GitHub returns HTTP 404
# for its workflow runs endpoint; and right after merge, recent runs inside
# the lookback window still live under the predecessor filenames. Predecessors
# are consulted ONLY for this explicit mapping; an unmapped 404 remains a hard
# NO-GO, and once nightly-gpu.yml has its own runs predecessors are not read.
workflow_predecessors() {
    case "$1" in
        nightly-gpu.yml) printf '%s\n' silicon-nightly.yml cuda-nightly.yml ;;
    esac
}

# list_window <workflow file> <event> <out-tsv> [allow404: 0|1]
# One created>=lookback listing of one workflow x event, every page up to the
# cap, into <out-tsv> as "<run id>\t<created_at>\t<name>" (replacing it). Sets
# _bj_read, _bj_total and _bj_state (ok|truncated). rc 4 on HTTP 404 at page 1
# when allow404=1; rc 1 on any other API error or a page without total_count.
list_window() {
    _lw_wf="$1"; _lw_ev="$2"; _lw_out="$3"; _lw_allow404="${4:-0}"
    : > "$_lw_out"
    _bj_page=1; _bj_read=0; _bj_total=0; _bj_state=ok
    while :; do
        if [ "$_bj_page" -gt "$PAGE_CAP" ]; then
            [ "$_bj_read" -lt "$_bj_total" ] && _bj_state=truncated
            break
        fi
        _lw_pf="$(mktemp)" || return 1
        _lw_ef="$(mktemp)" || { rm -f "${_lw_pf:?}"; return 1; }
        api_calls=$((api_calls + 1))
        if ! gh_read "$_lw_ef" api "repos/$REPO/actions/workflows/${_lw_wf}/runs?event=${_lw_ev}&created=%3E%3D${_bj_since}&per_page=${PAGE_SIZE}&page=${_bj_page}" \
            --jq '"#total\t\(.total_count)", (.workflow_runs[] | [(.id|tostring), .created_at, .name] | @tsv)' \
            > "$_lw_pf"; then
            _lw_err="$(gh_err "$_lw_ef")"
            rm -f "${_lw_pf:?}" "${_lw_ef:?}"
            if [ "$_lw_allow404" = 1 ] && [ "$_bj_page" -eq 1 ]; then
                case "$_lw_err" in
                    *'HTTP 404'*) return 4 ;;
                esac
            fi
            printf 'listing FAILED: %s %s page %s: %s\n' "$_lw_wf" "$_lw_ev" "$_bj_page" "$_lw_err"
            return 1
        fi
        rm -f "${_lw_ef:?}"
        _bj_total="$(awk -F'\t' '$1 == "#total" { print $2; exit }' "$_lw_pf")"
        case "$_bj_total" in ''|*[!0-9]*)
            printf 'listing UNREADABLE: %s %s page %s has no total_count\n' "$_lw_wf" "$_lw_ev" "$_bj_page"
            rm -f "${_lw_pf:?}"
            return 1 ;;
        esac
        _lw_n="$(awk -F'\t' '$1 != "#total" && NF >= 2' "$_lw_pf" | tee -a "$_lw_out" | grep -c . || true)"
        rm -f "${_lw_pf:?}"
        _bj_read=$((_bj_read + ${_lw_n:-0}))
        if [ "${_lw_n:-0}" -lt "$PAGE_SIZE" ] || [ "$_bj_read" -ge "$_bj_total" ]; then break; fi
        _bj_page=$((_bj_page + 1))
    done
    return 0
}

# read_ids <label> <workflow> <event>
# One line with the response headers of a SEPARATE request for the same first
# created>= page, issued right after the listing read. Its request id names that
# neighbouring request, not the empty listing response itself: it is a lead for
# GitHub support, not proof of which request lied (PMAT-5974 B). Never fatal,
# never scored: a failed header read prints "unread".
read_ids() {
    api_calls=$((api_calls + 1)); probe_calls=$((probe_calls + 1))
    _ri_h="$(gh api -i "repos/$REPO/actions/workflows/${2}/runs?event=${3}&created=%3E%3D${_bj_since}&per_page=${PAGE_SIZE}&page=1" 2>/dev/null \
        | tr -d '\r' | awk -F': ' 'tolower($1) ~ /^(x-github-request-id|x-ratelimit-remaining|x-ratelimit-resource|date)$/ { printf "%s=%s ", tolower($1), $2 }')" || _ri_h=""
    printf 'empty-read ids (%s) %s %s: %s\n' "$1" "$2" "$3" "${_ri_h:-unread}"
}

# listing_is_short <listing tsv> <unfiltered newest created_at> <cut epoch>
# rc 0 when the unfiltered newest run is inside the lookback AND newer than
# every run the filtered listing held (an empty listing holds none). ISO-8601 Z
# is fixed width, so the lexical max IS the newest. No unfiltered run, or one
# older than the cut: rc 1, a true negative.
listing_is_short() {
    [ -n "${2:-}" ] || return 1
    _ls_pe=$(iso_epoch "$2") || return 1
    [ "$_ls_pe" -ge "$3" ] || return 1
    _ls_newest="$(cut -f2 "$1" | sort | tail -n 1)"
    [ -z "$_ls_newest" ] && return 0
    [[ "$2" > "$_ls_newest" ]]
}

# build_jobs <out-tsv> <listings-tsv> <workflow file>...
# The concluded-job ledger for the AXIS-CARRYING workflows, over the lookback:
#
#     <completed_at>\t<conclusion>\t<runs-on csv>\t<job>\t<workflow>\t<run id>\t<runner, or ->
#
# and, per workflow x event, what the listing held:
#
#     <workflow file>\t<event>\t<runs read>\t<total_count>\t<ok|truncated|unread>
#
# ASK THE API FOR WHAT YOU MEAN, NEVER FILTER A MIXED PAGE. `runs?per_page=100`
# is the newest 100 runs of ALL events; on a repo this busy that is a few hours
# of pull_request traffic. paiml/infra's dead-man's switch reported a weekly
# lane DEAD off exactly that page. The repo-wide `runs?event=schedule` page this
# replaced was the same defect one filter in: its composition depended on every
# other workflow (PMAT-3337). So the listing names the WORKFLOW, the EVENT and
# the WINDOW, and nothing on the page needs discarding except the sub-day part
# of `created>=<date>`.
#
# `success` and `failure` both count as EXERCISED: a red nightly ran the silicon
# and is reported red by its own lane. `cancelled`, `skipped` and a null
# conclusion do not — nothing executed, which is the state this guard exists to
# make visible. A queued job on a purged runner registration is `null` for ever,
# and that is the ~14-day failure this whole lane is built around.
#
# A LISTING THAT ERRORS IS NOT AN EMPTY LISTING: rc 1, and the caller refuses.
# list_workflow_events <workflow file> <runs-tsv> <listings-tsv> [allow404: 0|1]
# Reads both schedule and workflow_dispatch listings (with unfiltered cross-check,
# event-less third read, and empty-read recovery) for one workflow file. Sets
# _lwe_found (total runs listed) and _lwe_inconsistent (1 if any listing lied).
# Returns 4 if page 1 returned HTTP 404 with allow404=1; 1 on any hard error.
list_workflow_events() {
    _lwe_wf="$1"; _lwe_runs="$2"; _lwe_lst="$3"; _lwe_allow404="${4:-0}"
    _lwe_found=0; _lwe_inconsistent=0; _lwe_ev_a404="$_lwe_allow404"
    for _bj_ev in schedule workflow_dispatch; do
        _bj_one="$(mktemp)" || return 1
        _lwe_rc=0
        list_window "$_lwe_wf" "$_bj_ev" "$_bj_one" "$_lwe_ev_a404" || _lwe_rc=$?
        _lwe_ev_a404=0
        if [ "$_lwe_rc" -ne 0 ]; then
            rm -f "${_bj_one:?}"
            return "$_lwe_rc"
        fi
        # CROSS-CHECK EVERY LISTING (PMAT-3337 §8, widened). The API can hand
        # back a bad page that is internally consistent: on 2026-09-28 11:25Z
        # (run 36410817478) the created>= listing of silicon-nightly.yml said
        # "21 of 21" and was missing its newest 9 runs, so two green axes
        # scored STALE 9d. An EMPTY page is the same defect with every run
        # missing. So ask once WITHOUT the created filter: if its newest run
        # is inside the lookback and newer than anything the filtered listing
        # held, re-read the listing once; still short, neither is evidence.
        _bj_ptotal="-"; _bj_pnewest="-"
        if [ "$_bj_state" = ok ]; then
            api_calls=$((api_calls + 1)); probe_calls=$((probe_calls + 1))
            _bj_pef="$(mktemp)" || { rm -f "${_bj_one:?}"; return 1; }
            _bj_pof="$(mktemp)" || { rm -f "${_bj_one:?}" "${_bj_pef:?}"; return 1; }
            if ! gh_read "$_bj_pef" api "repos/$REPO/actions/workflows/${_lwe_wf}/runs?event=${_bj_ev}&per_page=1" \
                --jq '"\(.total_count)\t\(.workflow_runs[0].created_at // "")"' > "$_bj_pof"; then
                printf 'listing FAILED: %s %s unfiltered cross-check: %s\n' "$_lwe_wf" "$_bj_ev" "$(gh_err "$_bj_pef")"
                rm -f "${_bj_one:?}" "${_bj_pef:?}" "${_bj_pof:?}"
                return 1
            fi
            _bj_probe="$(cat "$_bj_pof")"
            rm -f "${_bj_pef:?}" "${_bj_pof:?}"
            _bj_ptotal="${_bj_probe%%"$TAB"*}"; _bj_pnewest="${_bj_probe#*"$TAB"}"
            if listing_is_short "$_bj_one" "$_bj_pnewest" "$_bj_cut"; then
                reread_calls=$((reread_calls + 1))
                list_window "$_lwe_wf" "$_bj_ev" "$_bj_one" || { rm -f "${_bj_one:?}"; return 1; }
                if [ "$_bj_state" = ok ] && listing_is_short "$_bj_one" "$_bj_pnewest" "$_bj_cut"; then
                    _bj_state=inconsistent
                fi
            fi
            # THIRD READ (PMAT-5974). The 2026-10-22 queue run read 0 of 0 on the
            # filtered listing AND on the event probe while 31 in-window runs
            # existed: two empty reads agree, so neither is evidence. Read the
            # workflow's newest run with no event filter; when it is this event
            # and inside the lookback, both empties lied: inconsistent (NO-GO).
            if [ "$_bj_state" = ok ] && [ "${_bj_read:-0}" = 0 ] && [ -z "$_bj_pnewest" ]; then
                api_calls=$((api_calls + 1)); probe_calls=$((probe_calls + 1))
                _bj_tef="$(mktemp)" || { rm -f "${_bj_one:?}"; return 1; }
                _bj_tof="$(mktemp)" || { rm -f "${_bj_one:?}" "${_bj_tef:?}"; return 1; }
                if ! gh_read "$_bj_tef" api "repos/$REPO/actions/workflows/${_lwe_wf}/runs?per_page=1" \
                    --jq '"\(.workflow_runs[0].created_at // "")\t\(.workflow_runs[0].event // "")"' > "$_bj_tof"; then
                    printf 'listing FAILED: %s %s event-less cross-check: %s\n' "$_lwe_wf" "$_bj_ev" "$(gh_err "$_bj_tef")"
                    rm -f "${_bj_one:?}" "${_bj_tef:?}" "${_bj_tof:?}"
                    return 1
                fi
                _bj_third="$(cat "$_bj_tof")"; rm -f "${_bj_tef:?}" "${_bj_tof:?}"
                if [ "${_bj_third#*"$TAB"}" = "$_bj_ev" ] && listing_is_short "$_bj_one" "${_bj_third%%"$TAB"*}" "$_bj_cut"; then
                    _bj_state=inconsistent; _bj_pnewest="${_bj_third%%"$TAB"*}"
                fi
            fi
            # EMPTY LISTING, EVERY READ AGREES, THIRD READ INCLUDED (PMAT-5978): print the request ids, wait, read once more: a second
            # empty is the verdict, a second non-empty is the proof it lied.
            if [ "$_bj_state" = ok ] && [ "$_bj_read" = 0 ]; then
                read_ids first "$_lwe_wf" "$_bj_ev"
                sleep "$EMPTY_REREAD_SLEEP"
                reread_calls=$((reread_calls + 1))
                list_window "$_lwe_wf" "$_bj_ev" "$_bj_one" || { rm -f "${_bj_one:?}"; return 1; }
                read_ids second "$_lwe_wf" "$_bj_ev"
                [ "$_bj_read" = 0 ] || printf 'empty-read RECOVERED: %s %s read 0 first, %s on the re-read\n' "$_lwe_wf" "$_bj_ev" "$_bj_read"
            fi
            [ -n "$_bj_pnewest" ] || _bj_pnewest="none"
        fi
        [ "$_bj_state" = inconsistent ] && _lwe_inconsistent=1
        _lwe_found=$((_lwe_found + ${_bj_read:-0}))
        cat "$_bj_one" >> "$_lwe_runs"; rm -f "${_bj_one:?}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$_lwe_wf" "$_bj_ev" "$_bj_read" "$_bj_total" "$_bj_state" \
            "$_bj_ptotal" "$_bj_pnewest" >> "$_lwe_lst"
    done
    return 0
}

build_jobs() {
    _bj_out="$1"; _bj_lst="$2"; shift 2
    : > "$_bj_out"; : > "$_bj_lst"
    _bj_cut=$(( now - LOOKBACK_DAYS * 86400 ))
    _bj_since="$(epoch_day "$_bj_cut")" || return 1
    _bj_runs="$(mktemp)" || return 1
    for _bj_wf in "$@"; do
        _bj_preds="$(workflow_predecessors "$_bj_wf")"
        _bj_allow404=0
        [ -n "$_bj_preds" ] && _bj_allow404=1
        _bj_rc=0
        list_workflow_events "$_bj_wf" "$_bj_runs" "$_bj_lst" "$_bj_allow404" || _bj_rc=$?
        if [ "$_bj_rc" -eq 4 ]; then
            printf 'note: %s not yet on default branch (HTTP 404); reading folded predecessor(s): %s\n' \
                "$_bj_wf" "$(printf '%s' "$_bj_preds" | tr '\n' ' ' | sed 's/ $//')"
            for _bj_pwf in $_bj_preds; do
                list_workflow_events "$_bj_pwf" "$_bj_runs" "$_bj_lst" 0 || { rm -f "${_bj_runs:?}"; return 1; }
            done
        elif [ "$_bj_rc" -ne 0 ]; then
            rm -f "${_bj_runs:?}"
            return 1
        elif [ -n "$_bj_preds" ] && [ "${_lwe_inconsistent:-0}" -eq 0 ] && [ "${_lwe_found:-0}" -eq 0 ]; then
            printf 'note: %s has 0 in-window runs yet; reading folded predecessor(s): %s\n' \
                "$_bj_wf" "$(printf '%s' "$_bj_preds" | tr '\n' ' ' | sed 's/ $//')"
            for _bj_pwf in $_bj_preds; do
                list_workflow_events "$_bj_pwf" "$_bj_runs" "$_bj_lst" 0 || { rm -f "${_bj_runs:?}"; return 1; }
            done
        fi
    done
    # One newest-first list across the axis workflows, deduplicated by run id.
    sort -t"$TAB" -u -k1,1 "$_bj_runs" | sort -t"$TAB" -k2,2r > "${_bj_runs}.s" && mv "${_bj_runs}.s" "$_bj_runs"
    runs_seen=0; runs_scanned=0; runs_old=0
    while IFS="$TAB" read -r _bj_id _bj_created _bj_name; do
        [ -n "$_bj_id" ] || continue
        runs_seen=$((runs_seen + 1))
        _bj_ts=$(iso_epoch "$_bj_created") || continue
        if [ "$_bj_ts" -lt "$_bj_cut" ]; then runs_old=$((runs_old + 1)); continue; fi
        runs_scanned=$((runs_scanned + 1))
        _bj_jf="$(mktemp)" || return 1
        _bj_ef="$(mktemp)" || { rm -f "${_bj_jf:?}"; return 1; }
        api_calls=$((api_calls + 1))
        if gh_read "$_bj_ef" api "repos/$REPO/actions/runs/${_bj_id}/jobs?per_page=100" \
            --jq '.jobs[] | select(.conclusion=="success" or .conclusion=="failure")
                          | [.completed_at, .conclusion, ([.labels[]] | join(",")), .name, .runner_name] | @tsv' \
            > "$_bj_jf"; then
            awk -v wf="$_bj_name" -v rid="$_bj_id" -F'\t' -v OFS='\t' \
                'NF >= 4 { print $1, $2, $3, $4, wf, rid, ($5 == "" ? "-" : $5) }' \
                "$_bj_jf" >> "$_bj_out"
        else
            # An unread run is a hole in the window, not a run without the job:
            # not_measured, and gh's message says why (#5031).
            printf 'jobs read FAILED (not_measured): run %s (%s): %s\n' \
                "$_bj_id" "$_bj_name" "$(gh_err "$_bj_ef")"
            printf '%s\tjobs\t%s\t0\tunread\n' "$_bj_name" "$_bj_id" >> "$_bj_lst"
        fi
        rm -f "$_bj_jf" "$_bj_ef"
    done < "$_bj_runs"
    rm -f "$_bj_runs"
    return 0
}

# window_holes <listings-tsv> <workflow file>... -> one line naming every read of
# these workflows that did not reach the lookback edge, or nothing.
# window_contradictions <listings-tsv> <workflow file>... -> one line naming every
# filtered listing that, read twice, still lacked the unfiltered newest run
# although that run is inside the lookback (an empty listing is the extreme).
window_contradictions() {
    _wc_lst="$1"; shift
    for _wc_wf in "$@"; do
        for _wc_w in "$_wc_wf" $(workflow_predecessors "$_wc_wf"); do
            awk -F'\t' -v wf="$_wc_w" -v lb="$LOOKBACK_DAYS" '
                $1 == wf && $5 == "inconsistent" { printf "%s %s: created>=lookback listed %s of %s, but the unfiltered listing (total %s) has its newest run at %s, inside the %sd lookback; ", $1, $2, $3, $4, $6, $7, lb }
            ' "$_wc_lst"
        done
    done
}

window_holes() {
    _wh_lst="$1"; shift
    for _wh_wf in "$@"; do
        for _wh_w in "$_wh_wf" $(workflow_predecessors "$_wh_wf"); do
            awk -F'\t' -v wf="$_wh_w" -v cap="$PAGE_CAP" -v sz="$PAGE_SIZE" '
                $1 == wf && $5 == "truncated" { printf "%s %s: read %s of %s in-window runs (page cap %sx%s); ", $1, $2, $3, $4, cap, sz }
            ' "$_wh_lst"
        done
    done
}

# window_unread <listings-tsv> -> one line counting the runs whose jobs page
# could not be read, or nothing. Unread job pages are keyed by the workflow's
# display name; the listing does not map file -> name, so any unread page is a
# hole for every axis. A failed read is NOT_MEASURED, not a page cap (#5031).
window_unread() {
    awk -F'\t' '$5 == "unread" { n++ } END { if (n) printf "%s run(s) whose jobs page could not be read (API read failed; gh error on the jobs read FAILED line above)", n }' "$1"
}

# ── SELF-TEST ROWS: the whole script against a PATH-shimmed gh ──────────────
# Hermetic: no network. The shim applies the script's own --jq to canned API
# JSON, so the pages are API-shaped and the filters are exercised. Fixture
# instants are offsets from ST_NOW, a FIXED epoch injected into the subject as
# SILICON_NOW, so no row changes its verdict with the calendar.
# SILICON_SELFTEST_SUBJECT runs the same rows against another copy of this
# guard (e.g. origin/main's); SILICON_SELFTEST_NOW re-anchors the fixture for a
# subject that reads the wall clock instead of SILICON_NOW.
ST=""
ST_NOW="${SILICON_SELFTEST_NOW:-1788998400}"   # 2026-09-10T00:00:00Z
ST_REPO="shim/repo"

st_write_shim() {
    mkdir -p "$ST/bin" || return 1
    cat > "$ST/bin/gh" <<'SHIM'
#!/usr/bin/env bash
# gh shim for check_silicon_coverage.sh --self-test. Unmodelled = exit 97, loud.
set -u
d="${SHIM_DIR:?SHIM_DIR unset}"
printf '%s\n' "$*" >> "$d/calls.log"
unmodelled() {
    printf 'gh-shim: UNMODELLED %s\n' "$*" >> "$d/unmodelled.log"
    printf 'gh-shim: UNMODELLED %s\n' "$*" >&2
    exit 97
}
[ "${1:-}" = api ] || unmodelled "$@"
shift
path=""; expr="."; inc=0
while [ $# -gt 0 ]; do
    case "$1" in
        --paginate) ;;
        -i|--include) inc=1 ;;
        --jq) [ $# -ge 2 ] || unmodelled "--jq without an expression"; expr="$2"; shift ;;
        -*) unmodelled "flag $1" ;;
        *) [ -z "$path" ] || unmodelled "second path $1"; path="$1" ;;
    esac
    shift
done
f="$(awk -F'\t' -v p="$path" '$1 == p { print $2; exit }' "$d/routes.tsv")"
[ -n "$f" ] || unmodelled "route $path"
case "$f" in @SEQ:*)
    # One page per call to this path, the last one repeating.
    k="$d/seq-$(printf '%s' "$path" | cksum | cut -d' ' -f1)"
    n=$(( $(cat "$k" 2>/dev/null || echo 0) + 1 )); printf '%s' "$n" > "$k"
    seq="${f#@SEQ:}"
    f="$(printf '%s' "$seq" | tr ',' '\n' | sed -n "${n}p")"
    [ -n "$f" ] || f="$(printf '%s' "$seq" | tr ',' '\n' | tail -n 1)"
    ;;
esac
if [ "$f" = "@ERROR" ]; then
    printf 'gh: Server Error (HTTP 502)\n' >&2
    exit 1
fi
if [ "$f" = "@CANCEL" ]; then
    printf 'stream error: stream ID 1; CANCEL; received from peer\n' >&2
    exit 1
fi
if [ "$f" = "@E403" ]; then
    printf '{"message":"Resource not accessible by integration","status":"403"}'
    printf 'gh: Resource not accessible by integration (HTTP 403)\n' >&2
    exit 1
fi
if [ "$f" = "@E403RATE" ]; then
    printf 'gh: API rate limit exceeded for installation ID 1. (HTTP 403)\n' >&2
    exit 1
fi
if [ "$f" = "@E404" ]; then
    printf '{"message":"Not Found","status":"404"}'
    printf 'gh: Not Found (HTTP 404)\n' >&2
    exit 1
fi
if [ "$inc" = 1 ]; then
    printf "HTTP/2.0 200 OK\r\nx-github-request-id: SHIM-REQ-ID\r\nx-ratelimit-remaining: 4999\r\n\r\n"; cat "$d/$f"; exit 0
fi
jq -r "$expr" "$d/$f"
SHIM
    chmod +x "$ST/bin/gh"
}

st_iso() { date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ; }  # bashrs disable-line=DET002
st_route() { printf '%s\t%s\n' "$1" "$2" >> "$ST/u/routes.tsv"; }
# st_fail_route <route key>: that call answers with a gh error (HTTP 502).
st_fail_route() {
    awk -F'\t' -v OFS='\t' -v p="$1" '$1 == p { $2 = "@ERROR" } { print }' \
        "$ST/u/routes.tsv" > "$ST/u/routes.new" && mv "$ST/u/routes.new" "$ST/u/routes.tsv"
}
# st_deny_runners: both runner listings answer 403 with gh's error body on
# stdout, exactly as the job token's do on a pull_request run (#5213).
st_deny_runners() { st_route_runners "@E403" "${1:-}"; }  # optional: only the listings under this path
st_route_runners() { # st_route_runners <answer> [path prefix]
    awk -F'\t' -v OFS='\t' -v a="$1" -v p="${2:-}" \
        '$1 ~ /actions[/]runners[?]/ && (p == "" || index($1, p) == 1) { $2 = a } { print }' \
        "$ST/u/routes.tsv" > "$ST/u/routes.new" && mv "$ST/u/routes.new" "$ST/u/routes.tsv"
}
st_cancel_route() {
    awk -F'\t' -v OFS='\t' -v p="$1" '$1 == p { $2 = "@CANCEL" } { print }' \
        "$ST/u/routes.tsv" > "$ST/u/routes.new" && mv "$ST/u/routes.new" "$ST/u/routes.tsv"
}
# st_404_workflow <wf>: every runs route for <wf> answers HTTP 404.
st_404_workflow() {
    awk -F'\t' -v OFS='\t' -v w="workflows/$1/runs" 'index($1, w) > 0 { $2 = "@E404" } { print }' \
        "$ST/u/routes.tsv" > "$ST/u/routes.new" && mv "$ST/u/routes.new" "$ST/u/routes.tsv"
}
# st_fail_jobs <run id>: that run's jobs page answers with a gh error.
st_fail_jobs() { st_fail_route "repos/$ST_REPO/actions/runs/$1/jobs?per_page=100"; }
# st_flaky_route <route ERE> <first answer>: the FIRST route matching the ERE gives
# <first answer> (@ERROR = a 502, @E403 = a 403) on its first call, then its page.
st_flaky_route() {
    awk -F'\t' -v OFS='\t' -v re="$1" -v a="$2" '!d && $1 ~ re { $2 = "@SEQ:" a "," $2; d = 1 } { print }' \
        "$ST/u/routes.tsv" > "$ST/u/routes.new" && mv "$ST/u/routes.new" "$ST/u/routes.tsv"
}
# st_calls <route ERE>: how many times the shim was asked for a matching path.
st_calls() { grep -Ec -- "$1" "$ST/u/calls.log" || true; }

st_reset() {
    rm -rf "${ST:?}/u"
    mkdir -p "$ST/u/pages" "$ST/u/workflows" || return 1
    : > "$ST/u/routes.tsv"; : > "$ST/u/runs.tsv"; : > "$ST/u/calls.log"
    ST_PAGE_SIZE=100; ST_PAGE_CAP=10; ST_RUN_CAP=60; ST_ERROR=0; ST_HIDE_FILTERED=""; ST_HIDE_PROBE=""; ST_HIDE_THIRD=""; ST_EMPTY_ONCE=""; ST_REREAD_ERROR=""
    ST_SHORT_WF=""; ST_SHORT_N=0; ST_SHORT_READS=0
    printf '%s\n' \
        '# self-test policy' \
        'cpu-axis   required  self-hosted,shimcpu  job:cpu-leg' \
        'gpu-axis   required  self-hosted,shimgpu  job:gpu-leg*' > "$ST/u/policy.txt"
    printf '%s\n' 'name: Sil' 'on:' '  schedule:' "    - cron: '0 0 * * *'" 'jobs:' \
        '  cpu-leg:' '    runs-on: [self-hosted, shimcpu]' '    steps:' \
        '      - name: gpu-leg a step name is not a job name' '        run: true' \
        > "$ST/u/workflows/sil.yml"
    printf '%s\n' 'name: Gpu' 'on:' '  workflow_dispatch:' 'jobs:' '  gpu:' \
        '    name: gpu-leg (x86, shim)' '    runs-on: [self-hosted, shimgpu]' \
        '    steps:' '      - run: true' > "$ST/u/workflows/gpu.yml"
    printf '%s\n' 'name: Noise' 'on:' '  pull_request:' 'jobs:' '  lint:' \
        '    runs-on: [self-hosted, shimcpu]' '    steps:' '      - run: true' \
        > "$ST/u/workflows/noise.yml"
    printf '%s' '{"runners":[{"name":"shim-runner-cpu","status":"online","labels":[{"name":"self-hosted"},{"name":"shimcpu"}]},{"name":"shim-runner-gpu","status":"online","labels":[{"name":"self-hosted"},{"name":"shimgpu"}]},{"name":"shim-offline","status":"offline","labels":[{"name":"x"}]}]}' \
        > "$ST/u/pages/org-runners.json"
    printf '%s' '{"runners":[]}' > "$ST/u/pages/repo-runners.json"
    st_route "orgs/shimorg/actions/runners?per_page=100" pages/org-runners.json
    st_route "repos/$ST_REPO/actions/runners?per_page=100" pages/repo-runners.json
}

# st_run <id> <workflow file> <event> <hours before ST_NOW> <on the repo-wide
#        event page: 1|0> <job "name|conclusion|labels csv">...
st_run() {
    _sr_id="$1"; _sr_wf="$2"; _sr_ev="$3"; _sr_h="$4"; _sr_g="$5"; shift 5
    _sr_epoch=$(( ST_NOW - _sr_h * 3600 ))
    case "$_sr_wf" in
        sil.yml) _sr_name="Sil" ;; gpu.yml) _sr_name="Gpu" ;;
        nightly-gpu.yml) _sr_name="Nightly GPU" ;;
        silicon-nightly.yml) _sr_name="Silicon Nightly" ;;
        cuda-nightly.yml) _sr_name="CUDA Nightly" ;;
        *) _sr_name="Noise" ;;
    esac
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$_sr_id" "$_sr_wf" "$_sr_ev" "$_sr_name" "$_sr_epoch" "$_sr_g" \
        >> "$ST/u/runs.tsv"
    _sr_done="$(st_iso $(( _sr_epoch + 1800 )))"
    {
        printf '{"jobs":['
        _sr_sep=""
        for _sr_j in "$@"; do
            _sr_jn="${_sr_j%%|*}"; _sr_r="${_sr_j#*|}"
            _sr_c="${_sr_r%%|*}"; _sr_l="${_sr_r#*|}"
            _sr_rn="\"shim-runner\""  # optional 4th field: the runner that took the job; empty = the API named none
            case "$_sr_l" in *"|"*) _sr_rn="\"${_sr_l#*|}\""; _sr_l="${_sr_l%%|*}" ;; esac
            [ "$_sr_rn" != "\"\"" ] || _sr_rn=null
            [ "$_sr_c" = null ] || _sr_c="\"$_sr_c\""
            _sr_lj="$(printf '%s' "$_sr_l" | sed 's/[^,][^,]*/"&"/g')"
            printf '%s{"name":"%s","conclusion":%s,"completed_at":"%s","labels":[%s],"runner_name":%s}' \
                "$_sr_sep" "$_sr_jn" "$_sr_c" "$_sr_done" "$_sr_lj" "$_sr_rn"
            _sr_sep=","
        done
        printf ']}\n'
    } > "$ST/u/pages/jobs-$_sr_id.json"
    st_route "repos/$ST_REPO/actions/runs/$_sr_id/jobs?per_page=100" "pages/jobs-$_sr_id.json"
}

# st_page <runs subset tsv> <total> <out json>
st_page() {
    {
        printf '{"total_count":%s,"workflow_runs":[' "$2"
        _sp_sep=""
        while IFS="$TAB" read -r _sp_id _sp_wf _sp_ev _sp_name _sp_epoch _; do
            [ -n "$_sp_id" ] || continue
            printf '%s{"id":%s,"created_at":"%s","name":"%s","event":"%s"}' \
                "$_sp_sep" "$_sp_id" "$(st_iso "$_sp_epoch")" "$_sp_name" "$_sp_ev"
            _sp_sep=","
        done < "$1"
        printf ']}\n'
    } > "$3"
}

# st_finish: serve every listing either guard generation asks for.
st_finish() {
    _sf_since="$(epoch_day $(( ST_NOW - 30 * 86400 )))"
    _sf_since_e="$(date -u -d "$_sf_since" +%s)"  # bashrs disable-line=DET002
    for _sf_ev in schedule workflow_dispatch; do
        _sf_key="repos/$ST_REPO/actions/runs?event=${_sf_ev}&per_page=100"
        if [ "$ST_ERROR" = 1 ]; then st_route "$_sf_key" @ERROR; continue; fi
        awk -F'\t' -v ev="$_sf_ev" '$3 == ev && $6 == 1' "$ST/u/runs.tsv" \
            | sort -t"$TAB" -k5,5nr > "$ST/u/l.tsv"
        st_page "$ST/u/l.tsv" "$(grep -c . "$ST/u/l.tsv")" "$ST/u/pages/global-$_sf_ev.json"
        st_route "$_sf_key" "pages/global-$_sf_ev.json"
    done
    for _sf_wf in sil.yml gpu.yml noise.yml nightly-gpu.yml silicon-nightly.yml cuda-nightly.yml; do
        # The event-less newest run (the third read): any event, newest first.
        awk -F'\t' -v wf="$_sf_wf" '$2 == wf' "$ST/u/runs.tsv" | sort -t"$TAB" -k5,5nr > "$ST/u/any.tsv"
        [ "$_sf_wf" = "$ST_HIDE_THIRD" ] && : > "$ST/u/any.tsv"
        head -n 1 "$ST/u/any.tsv" > "$ST/u/p.tsv"
        st_page "$ST/u/p.tsv" "$(grep -c . "$ST/u/any.tsv")" "$ST/u/pages/wfany-$_sf_wf.json"
        _sf_tkey="repos/$ST_REPO/actions/workflows/${_sf_wf}/runs?per_page=1"
        if [ "$ST_ERROR" = 1 ]; then st_route "$_sf_tkey" @ERROR; else st_route "$_sf_tkey" "pages/wfany-$_sf_wf.json"; fi
        for _sf_ev in schedule workflow_dispatch; do
            awk -F'\t' -v wf="$_sf_wf" -v ev="$_sf_ev" -v s="$_sf_since_e" \
                '$2 == wf && $3 == ev && $5 >= s' "$ST/u/runs.tsv" \
                | sort -t"$TAB" -k5,5nr > "$ST/u/l.tsv"
            # The unfiltered newest run: what the empty-listing cross-check reads.
            awk -F'\t' -v wf="$_sf_wf" -v ev="$_sf_ev" '$2 == wf && $3 == ev' "$ST/u/runs.tsv" \
                | sort -t"$TAB" -k5,5nr > "$ST/u/all.tsv"
            # A bad EMPTY probe (the 2026-10-22 shape): the event probe lies too.
            [ "$_sf_wf" = "$ST_HIDE_PROBE" ] && : > "$ST/u/all.tsv"
            head -n 1 "$ST/u/all.tsv" > "$ST/u/p.tsv"
            st_page "$ST/u/p.tsv" "$(grep -c . "$ST/u/all.tsv")" "$ST/u/pages/wfall-$_sf_wf-$_sf_ev.json"
            _sf_pkey="repos/$ST_REPO/actions/workflows/${_sf_wf}/runs?event=${_sf_ev}&per_page=1"
            if [ "$ST_ERROR" = 1 ]; then st_route "$_sf_pkey" @ERROR
            else st_route "$_sf_pkey" "pages/wfall-$_sf_wf-$_sf_ev.json"; fi
            # A bad EMPTY page: the created-filtered listing of this workflow lies.
            [ "$_sf_wf" = "$ST_HIDE_FILTERED" ] && : > "$ST/u/l.tsv"
            # A bad SHORT page that agrees with itself (the 2026-09-28 11:25Z
            # shape): the newest ST_SHORT_N runs are missing and total_count
            # counts only what is left. ST_SHORT_READS reads are short, then
            # the listing is whole (0 = short on every read).
            _sf_total="$(grep -c . "$ST/u/l.tsv")"
            _sf_short=0
            if [ "$_sf_wf" = "$ST_SHORT_WF" ] && [ "$ST_SHORT_N" -gt 0 ]; then
                _sf_short=1
                tail -n +"$(( ST_SHORT_N + 1 ))" "$ST/u/l.tsv" > "$ST/u/ls.tsv"
                _sf_stotal=$(( _sf_total > ST_SHORT_N ? _sf_total - ST_SHORT_N : 0 ))
            fi
            _sf_p=1
            while :; do
                _sf_key="repos/$ST_REPO/actions/workflows/${_sf_wf}/runs?event=${_sf_ev}&created=%3E%3D${_sf_since}&per_page=${ST_PAGE_SIZE}&page=${_sf_p}"
                if [ "$ST_ERROR" = 1 ]; then
                    st_route "$_sf_key" @ERROR
                else
                    _sf_from=$(( (_sf_p - 1) * ST_PAGE_SIZE + 1 )); _sf_to=$(( _sf_p * ST_PAGE_SIZE ))
                    sed -n "${_sf_from},${_sf_to}p" "$ST/u/l.tsv" > "$ST/u/p.tsv"
                    _sf_pg="pages/wf-$_sf_wf-$_sf_ev-$_sf_p.json"
                    st_page "$ST/u/p.tsv" "$_sf_total" "$ST/u/$_sf_pg"
                    if [ "$_sf_short" = 1 ]; then
                        sed -n "${_sf_from},${_sf_to}p" "$ST/u/ls.tsv" > "$ST/u/p.tsv"
                        st_page "$ST/u/p.tsv" "$_sf_stotal" "$ST/u/short-$_sf_p.json"
                        _sf_seq="@SEQ:pages/short-$_sf_wf-$_sf_ev-$_sf_p.json"
                        mv "$ST/u/short-$_sf_p.json" "$ST/u/pages/short-$_sf_wf-$_sf_ev-$_sf_p.json"
                        if [ "$ST_SHORT_READS" -gt 0 ]; then
                            _sf_i=1
                            while [ "$_sf_i" -lt "$ST_SHORT_READS" ]; do
                                _sf_seq="$_sf_seq,pages/short-$_sf_wf-$_sf_ev-$_sf_p.json"
                                _sf_i=$((_sf_i + 1))
                            done
                            _sf_seq="$_sf_seq,$_sf_pg"
                        fi
                        _sf_pg="$_sf_seq"
                    fi
                    # Two empty answers (the listing, its header read), then the real page.
                    if [ "$_sf_wf" = "$ST_EMPTY_ONCE" ] && [ "$_sf_p" = 1 ]; then
                        : > "$ST/u/e.tsv"; st_page "$ST/u/e.tsv" 0 "$ST/u/pages/empty-$_sf_wf-$_sf_ev.json"
                        _sf_pg="@SEQ:pages/empty-$_sf_wf-$_sf_ev.json,pages/empty-$_sf_wf-$_sf_ev.json,$_sf_pg"
                        [ -z "$ST_REREAD_ERROR" ] || _sf_pg="@SEQ:pages/empty-$_sf_wf-$_sf_ev.json,pages/empty-$_sf_wf-$_sf_ev.json,@ERROR"
                    fi
                    st_route "$_sf_key" "$_sf_pg"
                fi
                [ $(( _sf_p * ST_PAGE_SIZE )) -ge "$_sf_total" ] && break
                _sf_p=$((_sf_p + 1))
            done
        done
    done
}

# st_check <row> <want rc> <want output line, ERE>
st_check() {
    _sc_row="$1"; _sc_rc="$2"; _sc_re="$3"
    _sc_out="$ST/$_sc_row.out"
    env PATH="$ST/bin:$PATH" SHIM_DIR="$ST/u" ORG=shimorg GITHUB_REPOSITORY="$ST_REPO" \
        GITHUB_STEP_SUMMARY=/dev/null SILICON_POLICY="$ST/u/policy.txt" \
        SILICON_WORKFLOWS_DIR="$ST/u/workflows" SILICON_NOW="$ST_NOW" \
        SILICON_LOOKBACK_DAYS=30 SILICON_STALE_DAYS=3 \
        SILICON_PAGE_SIZE="$ST_PAGE_SIZE" SILICON_PAGE_CAP="$ST_PAGE_CAP" \
        SILICON_RUN_CAP="$ST_RUN_CAP" SILICON_GH_RETRY_SLEEP=0 SILICON_EMPTY_REREAD_SLEEP=0 \
        GITHUB_EVENT_NAME="${ST_EVENT:-schedule}" GH_TOKEN="${ST_AUTH:-}" \
        bash "$ST_SUBJECT" > "$_sc_out" 2>&1
    _sc_got=$?
    _sc_why=""
    [ "$_sc_got" = "$_sc_rc" ] || _sc_why="rc=$_sc_got want $_sc_rc; "
    grep -Eq -- "$_sc_re" "$_sc_out" || _sc_why="${_sc_why}no line /$_sc_re/; "
    [ -s "$ST/u/calls.log" ] || _sc_why="${_sc_why}the gh shim was never called; "
    if [ -s "$ST/u/unmodelled.log" ]; then _sc_why="${_sc_why}UNMODELLED gh call(s); "; fi
    if [ -n "$_sc_why" ]; then
        printf '  FAIL %-14s %s\n' "$_sc_row" "$_sc_why"
        sed 's/^/       | /' "$_sc_out"
        [ -s "$ST/u/unmodelled.log" ] && sed 's/^/       ! /' "$ST/u/unmodelled.log"
        return 1
    fi
    printf '  ok   %-14s rc=%s  %s\n' "$_sc_row" "$_sc_got" \
        "$(grep -Em1 -- "$_sc_re" "$_sc_out" | sed 's/^  *//')"
    return 0
}

# st_real: the REAL policy lines for the two silicon axes and the REAL
# nightly-gpu.yml (folded from silicon-nightly.yml in DEVOPS-001), so these rows
# move with the policy they judge.
st_real() {
    _rl_root="$(cd "$(dirname "$SELF")/.." && pwd)"
    grep -E '^(x86_64-cpu|aarch64-cuda-sm121)[[:space:]]' "$_rl_root/.github/silicon-coverage.txt" \
        > "$ST/u/policy.txt" || return 1
    rm -f "${ST:?}"/u/workflows/*.yml
    cp "$_rl_root/.github/workflows/nightly-gpu.yml" "$ST/u/workflows/" || return 1
}

# st_real_nightlies <newest age h> <count> [workflow file]: one Nightly GPU run
# a day, newest first. The newest is run 36364433328 with its four jobs as the
# API returned them (2026-09-28): names, conclusions and runs-on labels verbatim.
st_real_nightlies() {
    _rn_h="$1"; _rn_wf="${3:-nightly-gpu.yml}"; _rn_i=0
    while [ "$_rn_i" -lt "$2" ]; do
        _rn_id=$(( 36364433328 - _rn_i ))
        st_run "$_rn_id" "$_rn_wf" schedule $(( _rn_h + 24 * _rn_i )) 1 \
            "x86_64-cpu|success|self-hosted,clean-room,intel" \
            "coverage|success|self-hosted,clean-room,intel" \
            "aarch64-cuda-sm121|success|self-hosted,gpu,gx10,cuda,blackwell" \
            "summary|success|self-hosted,clean-room,intel"
        _rn_i=$((_rn_i + 1))
    done
}

CPU_JOB="cpu-leg|success|self-hosted,shimcpu"
GPU_JOB="gpu-leg (x86, shim)|success|self-hosted,shimgpu"
NOISE_JOB="lint|success|self-hosted,shimcpu"

selftest_rows() {
    command -v jq >/dev/null 2>&1 || {
        printf 'INSTRUMENT BROKEN — the gh shim needs jq to apply the guard-s --jq filters.\n'
        return 2
    }
    ST_SUBJECT="${SILICON_SELFTEST_SUBJECT:-$SELF}"
    ST="$(mktemp -d)" || return 2
    st_write_shim || { rm -rf "${ST:?}"; return 2; }
    printf 'gh-shim rows: subject %s, fixture now %s\n' "$ST_SUBJECT" "$(st_iso "$ST_NOW")"
    _rows=0; _rows_bad=0

    # shim: the canned fleet is what the guard saw (2 online, 1 offline ignored).
    st_reset; st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"; st_finish
    _rows=$((_rows + 1))
    st_check shim 0 '^online runners visible \(org \+ this repo\): 2$' || _rows_bad=$((_rows_bad + 1))

    # derive: gpu-axis is carried by gpu.yml through its `name:`, not its id,
    # and a STEP named gpu-leg in sil.yml does not make sil.yml a carrier.
    _rows=$((_rows + 1))
    st_check derive 0 '^  gpu-axis +gpu\.yml$' || _rows_bad=$((_rows_bad + 1))

    # (a) more in-window runs than a global cap, carrying run beyond it.
    st_reset; ST_RUN_CAP=3
    for _h in 2 4 6 8; do st_run "900$_h" sil.yml schedule "$_h" 1 "$CPU_JOB"; done
    st_run 9201 noise.yml schedule 1 1 "$NOISE_JOB"; st_run 9203 noise.yml schedule 3 1 "$NOISE_JOB"
    st_run 9101 gpu.yml schedule 36 1 "$GPU_JOB"; st_finish
    _rows=$((_rows + 1))
    st_check a-beyond-cap 0 '^  ok +gpu-axis ' || _rows_bad=$((_rows_bad + 1))

    # (b) repo-wide schedule page holds nothing recent; the workflow listing does.
    st_reset
    st_run 9001 sil.yml schedule 12 0 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 0 "$GPU_JOB"
    st_run 9301 sil.yml schedule 960 1 "$CPU_JOB"
    st_run 9401 noise.yml workflow_dispatch 5 1 "$NOISE_JOB"; st_finish
    _rows=$((_rows + 1))
    st_check b-empty-event 0 '^  ok +gpu-axis ' || _rows_bad=$((_rows_bad + 1))

    # (c) the axis workflow truly has no in-window run: a true negative.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9201 noise.yml schedule 2 1 "$NOISE_JOB"
    st_run 9102 gpu.yml schedule 960 1 "$GPU_JOB"; st_finish
    _rows=$((_rows + 1))
    st_check c-true-negative 1 '^  UNCOVERED +gpu-axis .*shim-runner-gpu CAN serve' \
        || _rows_bad=$((_rows_bad + 1))

    # (d) page cap reached before the lookback edge; not found in what was read.
    st_reset; ST_PAGE_SIZE=2; ST_PAGE_CAP=1
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    for _h in 6 30 54; do
        st_run "91$_h" gpu.yml schedule "$_h" 1 "gpu-leg (x86, shim)|cancelled|self-hosted,shimgpu"
    done
    st_finish
    _rows=$((_rows + 1))
    st_check d-truncated 2 '^  TRUNCATED +gpu-axis .*read 2 of 3' || _rows_bad=$((_rows_bad + 1))

    # (f) the filtered listing comes back EMPTY while the unfiltered newest run
    # is inside the window: contradictory listings are NO-GO, never UNCOVERED.
    st_reset; ST_HIDE_FILTERED=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f-inconsistent 2 '^  NO-GO +gpu-axis +REQUIRED: inconsistent listing .*listed 0 of 0.*total 1' \
        || _rows_bad=$((_rows_bad + 1))

    # (f2) PMAT-5974: the filtered listing AND the event probe both come back
    # EMPTY (0 of 0, the 2026-10-22 queue shape) while runs exist: the event-less
    # third read exposes it. NO-GO (rc 2), never MISSING.
    # (f5..f7) PMAT-5978: the third read is empty too (ST_HIDE_THIRD), so the only evidence is the listing itself.
    st_reset; ST_HIDE_FILTERED=gpu.yml; ST_HIDE_PROBE=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f2-double-empty 2 '^  NO-GO +gpu-axis +REQUIRED: inconsistent listing .*listed 0 of 0' \
        || _rows_bad=$((_rows_bad + 1))

    # (f3) other polarity: every read agrees there is nothing (the third read is
    # empty too): that is a real hole, UNCOVERED (rc 1), not NO-GO.
    st_reset; ST_HIDE_FILTERED=gpu.yml; ST_HIDE_PROBE=gpu.yml; ST_HIDE_THIRD=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f3-agreeing-empty 1 '^  UNCOVERED +gpu-axis' || _rows_bad=$((_rows_bad + 1))

    # (f5) PMAT-5978: listing, probe AND third read empty; the guard prints both reads' request ids, waits, reads again; still empty = UNCOVERED.
    st_reset; ST_HIDE_FILTERED=gpu.yml; ST_HIDE_PROBE=gpu.yml; ST_HIDE_THIRD=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f5-empty-twice 1 '^empty-read ids \(second\) gpu.yml schedule: .*x-github-request-id=SHIM-REQ-ID' \
        || _rows_bad=$((_rows_bad + 1))

    # (f6) the first read lies, the re-read tells the truth: RECOVERED, axis green.
    st_reset; ST_EMPTY_ONCE=gpu.yml; ST_HIDE_PROBE=gpu.yml; ST_HIDE_THIRD=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f6-empty-once 0 '^empty-read RECOVERED: gpu.yml schedule read 0 first, 1 on the re-read' \
        || _rows_bad=$((_rows_bad + 1))

    # (f7) the first read is empty and the RE-READ fails: not a pass and not a verdict, rc 2.
    st_reset; ST_EMPTY_ONCE=gpu.yml; ST_REREAD_ERROR=1; ST_HIDE_PROBE=gpu.yml; ST_HIDE_THIRD=gpu.yml
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check f7-reread-error 2 '^listing FAILED: gpu.yml schedule page 1: .*HTTP 502' \
        || _rows_bad=$((_rows_bad + 1))

    # (g) run 36364433328's real jobs, fresh: both silicon axes GREEN.
    st_reset; st_real || return 2; st_real_nightlies 10 13; st_finish
    _rows=$((_rows + 1))
    st_check g-real-green 0 '^  ok +aarch64-cuda-sm121 +success .*Nightly GPU / aarch64-cuda-sm121' \
        || _rows_bad=$((_rows_bad + 1))

    # (h) the same jobs, but the newest nightly is 9 days old and the listing is
    # whole: stale evidence is RED. This is the verdict the fix must not lose.
    st_reset; st_real || return 2; st_real_nightlies $(( 9 * 24 + 10 )) 4; st_finish
    _rows=$((_rows + 1))
    st_check h-real-stale 1 '^  STALE +x86_64-cpu +REQUIRED: last carried 9d ago' \
        || _rows_bad=$((_rows_bad + 1))

    # (i) the 2026-09-28 11:25Z listing: "N of N" with the newest 9 runs
    # missing, on the FIRST read only. The re-read is whole: GREEN, not STALE.
    st_reset; st_real || return 2; st_real_nightlies 10 13
    ST_SHORT_WF=nightly-gpu.yml; ST_SHORT_N=9; ST_SHORT_READS=1; st_finish
    _rows=$((_rows + 1))
    st_check i-short-once 0 '^  ok +x86_64-cpu +success ' || _rows_bad=$((_rows_bad + 1))

    # (j) the same short listing on every read: the unfiltered newest run says
    # it is short, so it is NO-GO (unknown), never STALE.
    st_reset; st_real || return 2; st_real_nightlies 10 13
    ST_SHORT_WF=nightly-gpu.yml; ST_SHORT_N=9; ST_SHORT_READS=0; st_finish
    _rows=$((_rows + 1))
    st_check j-short-always 2 '^  NO-GO +x86_64-cpu +REQUIRED: inconsistent listing .*listed 4 of 4.*total 13' \
        || _rows_bad=$((_rows_bad + 1))

    # (p) DEVOPS-001 folded-workflow cutover: nightly-gpu.yml returns HTTP 404
    # before merging to default branch, so explicit predecessors supply real runs.
    st_reset; st_real || return 2; st_real_nightlies 10 4 silicon-nightly.yml
    st_finish; st_404_workflow nightly-gpu.yml
    _rows=$((_rows + 1))
    st_check p-folded-404 0 '^  ok +aarch64-cuda-sm121 +success .*Silicon Nightly / aarch64-cuda-sm121' \
        || _rows_bad=$((_rows_bad + 1))

    # (p2) negative polarity: predecessor fallback NEVER weakens staleness detection.
    st_reset; st_real || return 2; st_real_nightlies $(( 9 * 24 + 10 )) 4 silicon-nightly.yml
    st_finish; st_404_workflow nightly-gpu.yml
    _rows=$((_rows + 1))
    st_check p2-folded-stale 1 '^  STALE +x86_64-cpu +REQUIRED: last carried 9d ago' \
        || _rows_bad=$((_rows_bad + 1))

    # (p3) negative polarity: an UNMAPPED workflow returning HTTP 404 stays NO-GO.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_404_workflow gpu.yml
    _rows=$((_rows + 1))
    st_check p3-unmapped-404 2 '^listing FAILED: gpu.yml schedule page 1: .*HTTP 404' \
        || _rows_bad=$((_rows_bad + 1))

    # (k) merge-queue run 38024320873: the listing reads, one run's jobs page
    # does not. That is NOT_MEASURED (rc 2), never TRUNCATED and never UNCOVERED.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_fail_jobs 9101
    _rows=$((_rows + 1))
    st_check k-jobs-unread 2 '^  NOT_MEASURED +gpu-axis +REQUIRED: .*1 run\(s\) whose jobs page could not be read' \
        || _rows_bad=$((_rows_bad + 1))

    # (k2) the same read keeps gh's own words: the failed call's stderr is in
    # the output, next to the run id.
    _rows=$((_rows + 1))
    st_check k2-jobs-stderr 2 '^jobs read FAILED \(not_measured\): run 9101 .*HTTP 502' \
        || _rows_bad=$((_rows_bad + 1))

    # (l) the control for (k): the jobs page reads, and the job did not succeed.
    # A real gap stays a real gap (rc 1), not NOT_MEASURED.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    st_run 9101 gpu.yml schedule 20 1 "gpu-leg (x86, shim)|cancelled|self-hosted,shimgpu"
    st_finish
    _rows=$((_rows + 1))
    st_check l-real-gap 1 '^  (UNCOVERED|STALE) +gpu-axis ' || _rows_bad=$((_rows_bad + 1))

    # (m) the org runner listing fails (a repo token cannot read it) and the
    # repo listing serves the same runners: the verdict stands (rc 0), and
    # gh's own words are in the output.
    st_reset
    cp "$ST/u/pages/org-runners.json" "$ST/u/pages/repo-runners.json"
    st_fail_route "orgs/shimorg/actions/runners?per_page=100"
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check m-runners-stderr 0 '^runner listing FAILED: orgs/shimorg/actions/runners: .*HTTP 502' \
        || _rows_bad=$((_rows_bad + 1))

    # (m2) #5213: both runner listings 403 with gh's error body on stdout. The
    # body is not a runner: 0 visible, and probe 2a refuses on a scheduled run.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check m2-403-body 2 '^NO-GO: zero online runners' || _rows_bad=$((_rows_bad + 1))

    # (m3) #5213: the same 403s on a pull_request run. The runner listing is
    # not read at all (0 calls), and the verdict comes from job evidence (rc 0).
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=pull_request
    if st_check m3-pr-no-runners 0 '^runners: not read on a pull_request run' \
        && [ "$(st_calls 'actions/runners')" = 0 ]; then :
    else printf '  FAIL %-14s runner listing read %s time(s), want 0\n' m3-pr-no-runners "$(st_calls 'actions/runners')"
        _rows_bad=$((_rows_bad + 1))
    fi

    # (m4) #5213: a merge_group run is the same path as a pull_request run.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=merge_group
    st_check m4-mq-no-runners 0 '^runners: not read on a merge_group run' || _rows_bad=$((_rows_bad + 1))

    # (m5) #5213: on a pull_request run a missing axis still fails; only the
    # runner probe is off the path, never the axis verdict.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=pull_request
    st_check m5-pr-missing 1 '^  MISSING +gpu-axis ' || _rows_bad=$((_rows_bad + 1))
    ST_EVENT=""

    # (m6) #5237: a push run on main reads with the same job token. Not read
    # (0 calls); the verdict comes from job evidence (rc 0).
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=push
    if st_check m6-push-no-runners 0 '^runners: not read on a push run' \
        && [ "$(st_calls 'actions/runners')" = 0 ]; then :
    else printf '  FAIL %-14s runner listing read %s time(s), want 0\n' m6-push-no-runners "$(st_calls 'actions/runners')"
        _rows_bad=$((_rows_bad + 1))
    fi

    # (m7) #5237: on a push run a missing axis still fails.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=push
    st_check m7-push-missing 1 '^  MISSING +gpu-axis ' || _rows_bad=$((_rows_bad + 1))

    # (m8) #5237: workflow_dispatch is silicon-nightly with host auth: the
    # listing is read, and both 403s with nothing visible are NO-GO.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    ST_EVENT=workflow_dispatch
    st_check m8-dispatch-403 2 '^NO-GO: zero online runners' || _rows_bad=$((_rows_bad + 1))
    ST_EVENT=""

    # (m9..m12) a run of main started by the clock or by hand from ci.yml reads with the JOB token
    # (GH_TOKEN is set), which can never list runners. They come from the ledger there: the runners
    # seen at work, each with the labels its jobs asked for. The live lists are still asked first.
    for _me in schedule workflow_dispatch; do
        st_reset; st_deny_runners
        st_run 9001 sil.yml schedule 12 1 "$CPU_JOB|box-1"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB|box-2"
        st_finish
        _rows=$((_rows + 1))
        ST_EVENT="$_me"; ST_AUTH=job
        if st_check "m9-job-token-$_me" 0 '^runners seen at work .*: 2$' \
            && [ "$(st_calls 'actions/runners')" = 2 ]; then :
        else printf '  FAIL %-14s runner listing read %s time(s), want 2\n' "m9-$_me" "$(st_calls 'actions/runners')"
            _rows_bad=$((_rows_bad + 1))
        fi
    done

    # (m10) blind stays NO-GO: jobs that name no runner are zero runners.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB|"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB|"
    st_finish
    _rows=$((_rows + 1))
    st_check m10-no-names 2 '^NO-GO: zero runners seen at work' || _rows_bad=$((_rows_bad + 1))

    # (m11) a missing axis still fails.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check m11-missing 1 '^  MISSING +gpu-axis ' || _rows_bad=$((_rows_bad + 1))

    # (m12) the runner's name and labels are the ledger's own: box-9 took a job on the CPU pool, but
    # not the axis's job, so the axis is UNCOVERED and box-9 is named as the runner that could serve.
    st_reset; st_deny_runners
    st_run 9001 sil.yml schedule 12 1 "$NOISE_JOB|box-9"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB|box-2"
    st_finish
    _rows=$((_rows + 1))
    st_check m12-can-serve 1 '^  UNCOVERED +cpu-axis .* box-9 CAN serve' || _rows_bad=$((_rows_bad + 1))

    # (m13) the live list is asked first, also with a job token: where it answers, it is what counts.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB|box-1"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB|box-1"
    st_finish
    _rows=$((_rows + 1))
    st_check m13-live-first 0 '^online runners visible \(org \+ this repo\): 2$' || _rows_bad=$((_rows_bad + 1))

    # (m14) only GitHub's refusal to the job token opens the ledger. A server error and a rate limit
    # (also HTTP 403) on both lists, or one list that answers with nobody online, stay NO-GO.
    for _me in @ERROR @E403RATE one-list; do
        st_reset
        case "$_me" in one-list) st_deny_runners "orgs/" ;; *) st_route_runners "$_me" ;; esac
        st_run 9001 sil.yml schedule 12 1 "$CPU_JOB|box-1"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB|box-2"
        st_finish
        _rows=$((_rows + 1))
        st_check "m14-$_me" 2 '^NO-GO: zero online runners' || _rows_bad=$((_rows_bad + 1))
    done
    ST_EVENT=""; ST_AUTH=""

    # (e2) a listing read that fails keeps gh's stderr too.
    st_reset; ST_ERROR=1
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check e2-list-stderr 2 '^listing FAILED: .*HTTP 502' || _rows_bad=$((_rows_bad + 1))

    # (e) the API errors: refuse, exactly as before.
    st_reset; ST_ERROR=1
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish
    _rows=$((_rows + 1))
    st_check e-api-error 2 '^NO-GO' || _rows_bad=$((_rows_bad + 1))

    # (n) #5212: one 502 on a jobs page, then the page. The retry gets a real
    # answer, so the run is measured (rc 0), the retry is counted, and the page
    # was asked for exactly twice.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_flaky_route 'runs/9101/jobs' @ERROR
    _rows=$((_rows + 1))
    if st_check n-5xx-once 0 '^api calls: .*5xx retries: 1\)$' \
        && [ "$(st_calls 'runs/9101/jobs')" = 2 ]; then :
    else printf '  FAIL %-14s the jobs page was read %s time(s), want 2\n' n-5xx-once "$(st_calls 'runs/9101/jobs')"
        _rows_bad=$((_rows_bad + 1)); fi

    # (n2) the same for a run LISTING page, which is a NO-GO when it stays unread.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_flaky_route 'workflows/gpu[.]yml/runs[?]event=schedule[&]created=' @ERROR
    _rows=$((_rows + 1))
    if st_check n2-list-once 0 '^api calls: .*5xx retries: 1\)$' \
        && [ "$(st_calls 'workflows/gpu[.]yml/runs[?]event=schedule[&]created=')" = 2 ]; then :
    else printf '  FAIL %-14s the listing page was read %s time(s), want 2\n' n2-list-once \
            "$(st_calls 'workflows/gpu[.]yml/runs[?]event=schedule[&]created=')"
        _rows_bad=$((_rows_bad + 1)); fi

    # (n3) a 502 on EVERY read is still a failed read: the retries stop at the
    # cap, the run is NOT_MEASURED (rc 2), and the output says how many reads.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_fail_jobs 9101
    _rows=$((_rows + 1))
    if st_check n3-5xx-always 2 '^jobs read FAILED \(not_measured\): run 9101 .*HTTP 502.*failed on all 3 reads' \
        && [ "$(st_calls 'runs/9101/jobs')" = 3 ]; then :
    else printf '  FAIL %-14s the jobs page was read %s time(s), want 3\n' n3-5xx-always "$(st_calls 'runs/9101/jobs')"
        _rows_bad=$((_rows_bad + 1)); fi

    # (n4) a 403 is never retried, even though the next read would answer:
    # asked once, NOT_MEASURED. The error body gh writes to stdout stays out.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_flaky_route 'runs/9101/jobs' @E403
    _rows=$((_rows + 1))
    if st_check n4-4xx-once 2 '^jobs read FAILED \(not_measured\): run 9101 .*HTTP 403' \
        && [ "$(st_calls 'runs/9101/jobs')" = 1 ]; then :
    else printf '  FAIL %-14s the jobs page was read %s time(s), want 1\n' n4-4xx-once "$(st_calls 'runs/9101/jobs')"
        _rows_bad=$((_rows_bad + 1)); fi

    # (n5) L23: a transient TRANSPORT fault (HTTP/2 stream CANCEL, run
    # 39081569168) is retried like a 5xx. One CANCEL then the page: measured
    # (rc 0), asked twice. A real gap behind the same fault stays a gap (l).
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_flaky_route 'runs/9101/jobs' @CANCEL
    _rows=$((_rows + 1))
    if st_check n5-cancel-once 0 '^api calls: .*5xx retries: 1\)$' \
        && [ "$(st_calls 'runs/9101/jobs')" = 2 ]; then :
    else printf '  FAIL %-14s the jobs page was read %s time(s), want 2\n' n5-cancel-once "$(st_calls 'runs/9101/jobs')"
        _rows_bad=$((_rows_bad + 1)); fi

    # (n6) a CANCEL on EVERY read is still NOT_MEASURED (rc 2): never a pass,
    # never rc 0. C324: no third state, so the rc stays the existing 2.
    st_reset
    st_run 9001 sil.yml schedule 12 1 "$CPU_JOB"; st_run 9101 gpu.yml schedule 20 1 "$GPU_JOB"
    st_finish; st_cancel_route "repos/$ST_REPO/actions/runs/9101/jobs?per_page=100"
    _rows=$((_rows + 1))
    if st_check n6-cancel-always 2 '^jobs read FAILED \(not_measured\): run 9101 .*CANCEL.*failed on all 3 reads' \
        && [ "$(st_calls 'runs/9101/jobs')" = 3 ]; then :
    else printf '  FAIL %-14s the jobs page was read %s time(s), want 3\n' n6-cancel-always "$(st_calls 'runs/9101/jobs')"
        _rows_bad=$((_rows_bad + 1)); fi

    rm -rf "${ST:?}"
    if [ "$_rows_bad" -gt 0 ]; then
        printf 'INSTRUMENT BROKEN — %s of %s gh-shim row(s) did not classify as specified.\n' \
            "$_rows_bad" "$_rows"
        return 2
    fi
    printf 'self-test: %s gh-shim rows, every verdict as specified, no unmodelled call\n' "$_rows"
    return 0
}

MODE=live
FIXTURE=""
case "${1:-}" in
    --self-test)
        printf -- '-- instrument self-test --\n'
        selftest || exit $?
        selftest_rows; exit $? ;;
    --fixture)
        FIXTURE="${2:-}"
        [ -d "$FIXTURE" ] || { printf 'usage: %s --fixture <dir>\n' "$0"; exit 2; }
        MODE=fixture ;;
    '') ;;
    *)
        printf 'usage: %s [--self-test | --fixture <dir>]\n' "$0"; exit 2 ;;
esac

printf '== silicon coverage ==\n'

RUNNERS=""; JOBS=""; LISTINGS=""; AXIS_WF=""
if [ "$MODE" = "fixture" ]; then
    POLICY="$FIXTURE/policy.txt"
    RUNNERS="$FIXTURE/runners.tsv"
    JOBS="$FIXTURE/jobs.tsv"
    printf 'MODE: fixture (%s) — no network, no live API\n' "$FIXTURE"
    for f in "$POLICY" "$RUNNERS" "$JOBS"; do
        [ -f "$f" ] || { printf 'NO-GO: fixture is missing %s\n' "$f"; exit 2; }
    done
fi
printf 'policy: %s\n\n' "$POLICY"
[ -f "$POLICY" ] || { printf 'NO-GO: %s does not exist.\n' "$POLICY"; exit 2; }

printf -- '-- instrument self-test --\n'
selftest || exit 2

# The ONLY wall-clock read in this guard; everything else is an API timestamp.
# Freshness is a distance from now, so this read is the measurement, not an
# impurity to design away. SILICON_NOW pins it for the self-test's rows.
now="${SILICON_NOW:-}"
if [ -z "$now" ]; then
    now=$(date -u +%s)  # bashrs disable-line=DET002
fi

# ── the runners: org-scoped AND repo-scoped ─────────────────────────────────
if [ "$MODE" = "live" ]; then
    RUNNERS="$(mktemp)"; JOBS="$(mktemp)"; LISTINGS="$(mktemp)"; AXIS_WF="$(mktemp)"
    RUNNERS_ERR="$(mktemp)"
    trap 'rm -f "$RUNNERS" "$JOBS" "$LISTINGS" "$AXIS_WF" "$RUNNERS_ERR"' EXIT
    RUNNERS_OUT="$(mktemp)"
    trap 'rm -f "$RUNNERS" "$JOBS" "$LISTINGS" "$AXIS_WF" "$RUNNERS_ERR" "$RUNNERS_OUT"' EXIT
    : > "$RUNNERS"
fi
# #5213: a pull_request or merge_group run reads with the job token, and that
# token can never list self-hosted runners (HTTP 403 on both scopes, every
# run). Probe 2a has never measured anything there, so on those events the
# runner listing and probe 2a are not run at all; the scheduled nightly,
# with org auth, keeps both. The axis verdict below comes from job evidence.
# #5237: a push run on main reads with the same job token. Before #5220 the
# 403 body counted as a runner, so the push run "passed" probe 2a without
# reading one. So the probe runs only where the listing has ever been
# readable: schedule and workflow_dispatch (silicon-nightly.yml, host auth)
# and a local run (no event). Every other event is the job token.
RUNNER_PROBE=1; RUNNERS_AT_WORK=0; runner_kind=online
if [ "$MODE" = "live" ]; then
    case "${GITHUB_EVENT_NAME:-}" in
        ''|schedule|workflow_dispatch) ;;
        *) RUNNER_PROBE=0 ;;
    esac
fi
if [ "$MODE" = "live" ] && [ "$RUNNER_PROBE" = 1 ]; then
    # One scope may fail while the other serves (a repo token cannot read the org
    # listing). A failed scope is not a refusal by itself (the zero-runner probe
    # below refuses when nothing is visible), but gh's own words stay in the
    # output, so a short count says why it is short. On an HTTP error gh prints
    # the error body on stdout, so a failed scope's stdout is discarded: it was
    # once counted as one online runner, and probe 2a could not fire (#5213).
    refused=0
    for src in "orgs/$ORG/actions/runners" "repos/$REPO/actions/runners"; do
        api_calls=$((api_calls + 1))
        if gh api --paginate "$src?per_page=100" \
            --jq '.runners[] | select(.status=="online") | (.name) + "\t" + ([.labels[].name] | join(","))' \
            2> "$RUNNERS_ERR" > "$RUNNERS_OUT"; then
            cat "$RUNNERS_OUT" >> "$RUNNERS"
        else
            printf 'runner listing FAILED: %s: %s\n' "$src" "$(gh_err "$RUNNERS_ERR")"
            if grep -q 'not accessible by integration' "$RUNNERS_ERR"; then refused=$((refused + 1)); fi
        fi
    done
    sort -u -o "$RUNNERS" "$RUNNERS"
    # ci.yml's full run of main (its clock, or a dispatch) arrives here with the job token (GH_TOKEN,
    # infra#721). GitHub refuses it both lists, so every full run read NO-GO (2026-12-19..23). Then, and
    # only then, the runners come from the job ledger below: the ones seen at work. Any other error, a
    # rate limit, a host login that lost its scope (no GH_TOKEN) and a list that shows nobody stay NO-GO.
    if [ -n "${GH_TOKEN:-}" ] && [ "$refused" -eq 2 ]; then RUNNERS_AT_WORK=1; runner_kind=at-work; fi
fi
n_runners="$(grep -cve '^[[:space:]]*$' "$RUNNERS" || true)"
runners_shown="${n_runners:-0}"; [ "$RUNNER_PROBE" = 1 ] || runners_shown="not read"

printf -- '\n-- runners --\n'
if [ "$RUNNERS_AT_WORK" = 1 ]; then
    printf 'runners: GitHub refuses both lists to the job token of this %s run; read from the jobs below\n' "${GITHUB_EVENT_NAME:-local}"
elif [ "$RUNNER_PROBE" = 0 ]; then
    printf 'runners: not read on a %s run (the job token cannot list runners; the scheduled nightly reads them)\n' \
        "$GITHUB_EVENT_NAME"
else
    printf 'online runners visible (org + this repo): %s\n' "${n_runners:-0}"
fi
# Probe 2a: the positive control on the runner listing.
if [ "$RUNNER_PROBE" = 1 ] && [ "$RUNNERS_AT_WORK" = 0 ] && [ "${n_runners:-0}" -eq 0 ]; then
    printf 'NO-GO: zero online runners. That looks identical whether the fleet is\n'
    printf 'down or this token lost its scope, and GPU runners are REPO-scoped and\n'
    printf 'invisible in the org listing. Blind is a NO-GO, not a pass.\n'
    exit 2
fi

# ── which workflows carry the axes (derived from the tree) ──────────────────
if [ "$MODE" = "live" ]; then
    printf -- '\n-- axis workflows (derived from %s) --\n' "$WORKFLOWS_DIR"
    : > "$AXIS_WF"
    while IFS= read -r line; do
        line="${line%%#*}"
        set -- $line
        [ $# -ge 3 ] || continue
        _pw_glob='*'
        case "${4:-}" in job:*) _pw_glob="${4#job:}" ;; '') ;; *) continue ;; esac
        _pw_wfs="$(axis_workflows "$WORKFLOWS_DIR" "$_pw_glob")"
        if [ -z "$_pw_wfs" ]; then
            printf '  %-20s (no workflow declares a job matching %s)\n' "$1" "$_pw_glob"
            continue
        fi
        printf '  %-20s %s\n' "$1" "$(printf '%s' "$_pw_wfs" | tr '\n' ' ' | sed 's/ $//')"
        printf '%s\n' "$_pw_wfs" | while IFS= read -r _pw_wf; do
            printf '%s\t%s\n' "$1" "$_pw_wf"
        done >> "$AXIS_WF"
    done < "$POLICY"
fi

# ── the runs: what actually EXECUTED ────────────────────────────────────────
runs_seen=0; runs_scanned=0; runs_old=0
if [ "$MODE" = "live" ]; then
    # Word-splitting on purpose: workflow file names carry no whitespace.
    # shellcheck disable=SC2046
    build_jobs "$JOBS" "$LISTINGS" $(cut -f2 "$AXIS_WF" | sort -u) \
        || { printf 'NO-GO: could not build the job ledger — a listing errored, and an\n'
             printf 'unread listing is not an empty one.\n'; exit 2; }
fi
n_jobs="$(grep -cve '^[[:space:]]*$' "$JOBS" || true)"

printf -- '\n-- runs --\n'
if [ "$MODE" = "live" ]; then
    while IFS="$TAB" read -r _l_wf _l_ev _l_read _l_total _l_state _; do
        [ -n "$_l_wf" ] || continue
        # An unread jobs page carries the run id in the "read" column; it is
        # one run, not a listing (run 38024320873 printed "<id> of 0").
        if [ "$_l_state" = unread ]; then
            printf 'unread  %-24s run %s: jobs page not read  not_measured\n' "$_l_wf" "$_l_read"
            continue
        fi
        printf 'listing %-24s %-18s %s of %s in-window run(s) read  %s\n' \
            "$_l_wf" "$_l_ev" "$_l_read" "$_l_total" "$_l_state"
    done < "$LISTINGS"
    printf 'axis-workflow runs listed: %s (within %sd: %s scanned, %s older); page cap %sx%s\n' \
        "$runs_seen" "$LOOKBACK_DAYS" "$runs_scanned" "$runs_old" "$PAGE_CAP" "$PAGE_SIZE"
fi
printf 'concluded jobs in the ledger: %s\n' "${n_jobs:-0}"
# Probe 2b: the positive control on the job ledger. THE DENOMINATOR AGAIN.
# "no axis has run" and "the ledger is empty because nothing was read" are the
# same output, and one of them is a fleet-wide outage while the other is a
# broken guard. Refusing is the only honest answer.
#
# (Probe 2c, "the repo-wide schedule page held nothing recent", is gone with the
# page it guarded: evidence is now one listing per axis workflow, and a listing
# that errors refuses inside build_jobs — PMAT-3337.)
if [ "${n_jobs:-0}" -eq 0 ]; then
    printf 'NO-GO: the job ledger is EMPTY. Every axis would read UNCOVERED, which is\n'
    printf 'indistinguishable from a guard that read nothing at all. Zero over zero is\n'
    printf 'this fleet-s signature defect; refusing rather than reporting an absence\n'
    printf 'this guard never actually looked for.\n'
    exit 2
fi

# Probe 2a on a run of main that reads with the job token: the runners the ledger names, each with the
# labels its jobs asked for. Zero of them is as blind as an empty listing, so it is the same NO-GO.
if [ "$RUNNERS_AT_WORK" = 1 ]; then
    awk -F'\t' -v OFS='\t' '$7 != "" && $7 != "-" { print $7, $3 }' "$JOBS" | sort -u > "$RUNNERS"
    runners_shown="$(cut -f1 "$RUNNERS" | sort -u | grep -c . || true)"
    printf 'runners seen at work in these runs: %s\n' "$runners_shown"
    if [ "$runners_shown" -eq 0 ]; then
        printf 'NO-GO: zero runners seen at work. The ledger holds jobs but names no runner,\n'
        printf 'so this run cannot see the fleet. Blind is a NO-GO, not a pass.\n'
        exit 2
    fi
fi

# ── the axes ────────────────────────────────────────────────────────────────
printf -- '\n-- axes --\n'
axes=0; required=0; covered=0; uncovered=0; stale=0; missing=0
deferred=0; promotable=0; ready=0; unknown=0; inconsistent=0; notmeasured=0
fail=0
while IFS= read -r line; do
    line="${line%%#*}"
    case "$line" in ''|[[:space:]]*[[:space:]]) ;; esac
    set -- $line
    [ $# -ge 3 ] || continue
    axis="$1"; status="$2"; selector="$3"; jobcol="${4:-}"
    axes=$((axes + 1))

    # The OPTIONAL 4th column names the job. Fail-safe by construction: a
    # renamed job stops matching and the axis goes red, never silently green.
    # Absent, the axis matches on labels alone — and its verdict line says so,
    # because "some job on this pool ran" is a much weaker claim than coverage.

    jobglob='*'; jobnote=' [labels only]'
    case "$jobcol" in
        job:*) jobglob="${jobcol#job:}"; jobnote="" ;;
        '')    ;;
        *)     printf '  BAD       %-20s 4th field is "%s"; expected job:<glob>\n' "$axis" "$jobcol"
               fail=1; continue ;;
    esac

    # (a) COULD a runner serve it? Weaker than coverage, and no longer confused
    # with it — but still the thing that separates "declared and blocked" from
    # "declared, unblocked, and still not running".
    server=""
    while IFS="$TAB" read -r rname rlabels; do
        [ -n "$rname" ] || continue
        if labels_contain "$rlabels" "$selector"; then server="$rname"; break; fi
    done < "$RUNNERS"

    # (b) DID a job carrying it conclude, and how long ago?
    evidence="$(axis_evidence "$JOBS" "$selector" "$jobglob")"
    n_runs="$(printf '%s' "$evidence" | grep -c . || true)"
    newest_iso=""; newest_concl=""; newest_wf=""; newest_job=""
    age=-1; window="$STALE_DAYS"; fresh=0
    if [ "${n_runs:-0}" -gt 0 ]; then
        IFS="$TAB" read -r newest_iso newest_concl newest_wf newest_job <<<"$evidence"
        newest_epoch=$(iso_epoch "$newest_iso") && age=$(( (now - newest_epoch) / 86400 ))
        interval=1
        if [ "$n_runs" -ge 2 ] && [ "$age" -ge 0 ]; then
            oldest_iso="$(printf '%s\n' "$evidence" | tail -1 | cut -f1)"
            if oldest_epoch=$(iso_epoch "$oldest_iso"); then
                oldest_age=$(( (now - oldest_epoch) / 86400 ))
                interval=$(( (oldest_age - age) / (n_runs - 1) ))
                [ "$interval" -lt 1 ] && interval=1
            fi
        fi
        window=$(( 2 * interval ))
        [ "$window" -lt "$STALE_DAYS" ] && window="$STALE_DAYS"
        [ "$age" -ge 0 ] && [ "$age" -le "$window" ] && fresh=1
    fi

    # (c) Was the window READ to its edge? A non-fresh axis whose workflow
    # listing stopped at the page cap is unknown, not absent.
    holes=""; contradiction=""; unread=""
    if [ "$MODE" = "live" ] && [ "$fresh" -eq 0 ]; then
        # shellcheck disable=SC2046
        holes="$(window_holes "$LISTINGS" $(awk -F'\t' -v a="$axis" '$1 == a { print $2 }' "$AXIS_WF"))"
        holes="${holes%; }"
        unread="$(window_unread "$LISTINGS")"
        # Both kinds of hole: NOT_MEASURED names the failed read and keeps the cap.
        if [ -n "$unread" ] && [ -n "$holes" ]; then unread="$unread; also $holes"; fi
        # shellcheck disable=SC2046
        contradiction="$(window_contradictions "$LISTINGS" $(awk -F'\t' -v a="$axis" '$1 == a { print $2 }' "$AXIS_WF"))"
        contradiction="${contradiction%; }"
    fi

    case "$status" in
        required)
            required=$((required + 1))
            if [ "$fresh" -eq 1 ]; then
                covered=$((covered + 1))
                printf '  ok        %-20s %s %s %sd ago — %s / %s%s\n' \
                    "$axis" "$newest_concl" "$newest_iso" "$age" "$newest_wf" "$newest_job" "$jobnote"
            elif [ -n "$contradiction" ]; then
                unknown=$((unknown + 1)); inconsistent=$((inconsistent + 1))
                printf '  NO-GO     %-20s REQUIRED: inconsistent listing — %s\n' "$axis" "$contradiction"
            elif [ -n "$unread" ]; then
                unknown=$((unknown + 1)); notmeasured=$((notmeasured + 1))
                printf '  NOT_MEASURED %-17s REQUIRED: unknown — no fresh job named %s in what was read: %s\n' \
                    "$axis" "$jobglob" "$unread"
            elif [ -n "$holes" ]; then
                unknown=$((unknown + 1))
                printf '  TRUNCATED %-20s REQUIRED: unknown — no fresh job named %s in what was read: %s\n' \
                    "$axis" "$jobglob" "$holes"
            elif [ "${n_runs:-0}" -gt 0 ]; then
                stale=$((stale + 1)); fail=1
                printf '  STALE     %-20s REQUIRED: last carried %sd ago (window %sd) — %s / %s\n' \
                    "$axis" "$age" "$window" "$newest_wf" "$newest_job"
            elif [ -n "$server" ]; then
                uncovered=$((uncovered + 1)); fail=1
                printf '  UNCOVERED %-20s REQUIRED: %s CAN serve [%s], but no job named %s has carried it\n' \
                    "$axis" "$server" "$selector" "$jobglob"
            else
                missing=$((missing + 1)); fail=1
                printf '  MISSING   %-20s REQUIRED: no %s runner carries [%s], and no job named %s has\n' \
                    "$axis" "$runner_kind" "$selector" "$jobglob"
            fi
            ;;
        pending:*)
            deferred=$((deferred + 1))
            if [ "$fresh" -eq 1 ]; then
                promotable=$((promotable + 1)); fail=1
                printf '  PROMOTE   %-20s marked %s, but a job CARRIED it %sd ago — %s / %s\n' \
                    "$axis" "$status" "$age" "$newest_wf" "$newest_job"
            elif [ -n "$contradiction" ]; then
                unknown=$((unknown + 1)); inconsistent=$((inconsistent + 1))
                printf '  NO-GO     %-20s %s: inconsistent listing — %s\n' "$axis" "$status" "$contradiction"
            elif [ -n "$unread" ]; then
                unknown=$((unknown + 1)); notmeasured=$((notmeasured + 1))
                printf '  NOT_MEASURED %-17s %s: unknown — a PROMOTE could hide in the unread part: %s\n' \
                    "$axis" "$status" "$unread"
            elif [ -n "$holes" ]; then
                unknown=$((unknown + 1))
                printf '  TRUNCATED %-20s %s: unknown — a PROMOTE could hide in the unread part: %s\n' \
                    "$axis" "$status" "$holes"
            elif [ -n "$server" ]; then
                ready=$((ready + 1))
                printf '  ready     %-20s %s — %s can serve it; nothing has run on it yet\n' \
                    "$axis" "$status" "$server"
            else
                printf '  deferred  %-20s %s — no runner, no run\n' "$axis" "$status"
            fi
            ;;
        *)
            printf '  BAD       %-20s unknown status "%s"\n' "$axis" "$status"
            fail=1
            ;;
    esac
done < "$POLICY"

printf -- '\n-- denominators --\n'
# TRUNCATED keeps its old meaning (page cap or inconsistent listing) minus the
# failed reads, which are counted on their own.
truncated=$(( unknown - notmeasured ))
printf 'axes declared: %s  (required %s: covered %s, STALE %s, UNCOVERED %s, MISSING %s, TRUNCATED %s, NOT_MEASURED %s;' \
    "$axes" "$required" "$covered" "$stale" "$uncovered" "$missing" "$truncated" "$notmeasured"
printf ' deferred %s: PROMOTABLE %s, ready %s)\n' "$deferred" "$promotable" "$ready"
printf 'evidence: %s %s runner(s), %s concluded job(s), floor %sd\n' \
    "$runners_shown" "$runner_kind" "$n_jobs" "$STALE_DAYS"
if [ "$MODE" = "live" ]; then
    printf 'api calls: %s (listing cross-checks: %s, re-reads of a short listing: %s, 5xx retries: %s)\n' \
        "$api_calls" "$probe_calls" "$reread_calls" "$retry_calls"
fi

# THE DENOMINATOR. A policy that parsed nothing must not read as clean.
if [ "$axes" -eq 0 ]; then
    printf '\nNO-GO: 0 axes parsed from %s. Nothing was measured.\n' "$POLICY"; exit 2
fi

{
    printf '\n### Silicon coverage\n\n'
    printf -- '- axes: **%s** (required %s, deferred %s)\n' "$axes" "$required" "$deferred"
    printf -- '- required covered by a RUN: **%s of %s**\n' "$covered" "$required"
    # No parentheses in this string, and an `if` rather than `[ ] &&`: bashrs
    # lexes a `(` inside a printf argument on the same line as a `[ ]` test as an
    # unescaped test paren (SC1028), and a `[ ] &&` tail returns non-zero when the
    # test is false.
    if [ "$promotable" -gt 0 ]; then
        printf -- '- **%s deferred axis/axes have RUN and must be promoted**\n' "$promotable"
    fi
    if [ "$ready" -gt 0 ]; then
        printf -- '- %s deferred axis/axes have a runner but no run yet\n' "$ready"
    fi
    if [ "$truncated" -gt 0 ]; then
        printf -- '- **%s axis/axes UNKNOWN: the page cap was reached before the lookback edge, or a listing was inconsistent**\n' "$truncated"
    fi
    if [ "$notmeasured" -gt 0 ]; then
        printf -- '- **%s axis/axes NOT_MEASURED: an API read failed, which is no evidence either way**\n' "$notmeasured"
    fi
    printf -- '- runners inspected: %s; concluded jobs inspected: %s\n' "$runners_shown" "$n_jobs"
} >> "$SUMMARY"

if [ "$fail" -ne 0 ]; then
    printf '\nFAIL: silicon coverage does not match the policy.\n'
    printf 'MISSING   — no runner and no run: the architecture stopped being tested\n'
    printf '            and nothing said so.\n'
    printf 'UNCOVERED — a runner CAN serve the axis and nothing ever has. This is the\n'
    printf '            state a runner-existence check scored as coverage, which is why\n'
    printf '            it is now its own verdict.\n'
    printf 'STALE     — it ran, then stopped, inside its own measured cadence.\n'
    printf 'PROMOTE   — a deferred axis is running: the blocker is gone and the only\n'
    printf '            thing left is the line in .github/silicon-coverage.txt.\n'
    exit 1
fi
if [ "$unknown" -gt 0 ]; then
    printf '\nNO-GO: %s axis/axes could not be judged (%s from an inconsistent listing, %s NOT_MEASURED).\n' \
        "$unknown" "$inconsistent" "$notmeasured"
    printf 'Either a workflow listing stopped at the page cap before the %sd lookback\n' "$LOOKBACK_DAYS"
    printf 'edge without the job, or an empty created>=lookback listing was contradicted\n'
    printf 'by the unfiltered one, or a jobs page could not be read: NOT_MEASURED, with\n'
    printf 'the gh error on its jobs read FAILED line above. An unread window is Unknown,\n'
    printf 'never UNCOVERED, and a failed read is never a pass.\n'
    exit 2
fi
printf '\nOK: every required axis has RUN inside its cadence window, and no deferred\n'
printf 'axis is running behind its own ledger line.\n'
