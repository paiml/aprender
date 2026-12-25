#!/usr/bin/env bash
# nightly_train.sh — is the night commit releasable, judged from the evidence the night already produced? (BLD-002 row R4)
#
# THE ROW. BLD-002 R4: "All lanes in parallel on main's head. Writes bundle(H) and prints RELEASABLE or NOT RELEASABLE
#   with the failing check and run." Planted falsifier: "Kill one lane: the result is NOT RELEASABLE naming it, never
#   silence." This is the entry point. It prints ONE line on stdout:
#     RELEASABLE H=<C>                                  every verdict lane is green on C
#     NOT RELEASABLE: <lane>, <run id|not_measured>     the first failing verdict lane, then (+N more)
#     NOT RELEASABLE: nightly-train, <step> ...         the train itself failed part-way (the EXIT trap prints it)
#   and every line ends with [C=<sha10> pin=<train>.<greens>.<redage>]: the commit judged and the shas of the three
#   scripts that judged it. H is the commit id of C: the NIGHT COMMIT that run names in a succeeded step
#   `night commit <sha>` (the gate's pick, #7073), else the head of that night's SCHEDULED nightly.yml run (B1). Main's
#   head at the moment of the read is not C. C comes from the night's run only: no option or
#   environment value sets it outside --commit. A scheduled or dispatched run on main is a night ("\"tonight\" is a
#   concept we control", operator, relayed verbatim 2026-10-11); a push or another branch never is. The newest night run on main
#   created in the 24 h before --now must be completed; none, an incomplete one, or an unreadable list fails the read
#   (every producer lane not_measured), never a fallback to main's head.
#   A lane whose runs are all on another commit than C is a setup fault: its row says "setup fault: run head is not C"
#   and carries that run's head, and the lane stays not_measured. The bundle prints the read C and the run it came from.
#
# READ, DON'T RE-RUN. Night 1 runs nothing. Each lane takes the result its existing scheduled producer (a workflow on
#   main and, optionally, a job-name pattern) recorded for C. A lane is
#     green         the newest completed run of its producer on C ran every matched job to success, at attempt 1;
#     red           a matched job ended failure, timed_out or startup_failure, or the run succeeded only at attempt 2
#                   or later (a retried green is not a green: FLOW-003 G4, CI retries 2 -> 0);
#     not_measured  no producer exists; no run on main for C (the newest is on another commit); the run is still in
#                   progress; no job matched or every matched job was skipped/cancelled; the attempt could not be
#                   read; or the read failed (rate limit, GraphQL error, network). not_measured is never a pass.
#   A run whose matched jobs were all skipped (nightly.yml's `reused` decision) measured nothing; the next older run on
#   C is taken instead.
#
# THE VERDICT covers exactly what release day enforces today: autopilot.sh steps wait..dryrun (deep build checks,
#   preflight R5 (dogfood lane retired, NIGHTLY-001), the model matrix R7, readiness R8, the milestone cut, clean-room on the tag, the release
#   assets, preflight R1-R8, the publish dry run). Lanes nobody produces nightly yet are listed, so they print
#   not_measured: the verdict is NOT RELEASABLE until a producer exists for each. The other lanes are information
#   only, coverage included (operator ruling C291.1: the coverage floor does not gate this release). LAB lanes
#   (kind lab, #5147) are the release-day checks with no last green and no measured duration: each names its one
#   ticket and owner in its check column, votes like info, and never makes a night NOT RELEASABLE. The lane table is a
#   constant in this file, never an option or an environment value: a verdict set a caller can shrink is theater.
#   --self-test pins it. Who reads it: rehearse.sh runs it as its `lanes` stage (--commit), and the release-day steps
#   that dispatch a producer read that bundle (lib_rehearsal.sh); with --exit-verdict its exit status is the verdict.
#
# OUTPUTS under --out DIR (or $OUT), per UTC date D:
#     D/line         the line;
#     D/bundle.tsv   per lane: lane, kind, state, producer, run id, run head, conclusion, attempt, started, ended,
#                    hours lost, reason; then the tree of C, the command, the pins, the 6 h budget (info only);
#     D/reds.tsv     red and not_measured lanes ranked by hours lost (red_age.sh's measure of the current stretch);
#     D/raw/         the normalized read, so `--from D/raw` replays the judgement with no network;
#     history.tsv    one row per run in nightly_greens.sh's format; greens in a row = its streak for nightly-train.
#   With --inbox FILE (or $INBOX) one line of at most 300 bytes is appended and read back.
#   Rows carry event "${GITHUB_EVENT_NAME:-timer}": a user timer's runs never count as nights.
#
# GITHUB. At most MAX_CALLS REST/GraphQL calls per run: rate_limit (free), the workflow list (ETag; a 304 is free), ONE
#   GraphQL query (every producer's recent runs with their check runs, plus main's head and its check rollup), and one
#   run read per green verdict-lane candidate for run_attempt (GraphQL has no attempt field). Core remaining under
#   min(RATE_FLOOR, limit/5) makes no further call: the read failed, every producer lane is not_measured.
# STALE PIN. A pinned run (the timer) is judged by the judge merged on main, not by whatever was pinned last. Line 1 is
#   `bundle=<dir> sums=<digest>`. Up to 6 more calls: per script the newest main commit that touched it (path=, ETag)
#   and, when that is not the pin, a compare. A pin that does not contain it makes the line
#   `NOT RELEASABLE: nightly-train, stale-pin (pin=<sha> main=<sha> <script>)`; a script not read makes it
#   `stale-pin not_measured (...)`, never green. The lanes' own line is kept in bundle.tsv as `# judged`.
# LANES RUN. A night run's head is not what its jobs checked out, so the newest night runs are read again, one call each. A
#   job counts green only through its own succeeded `Assert HEAD is <sha>` step. In a run that is on C, names C or has a job
#   that asserted C, a failed or unfinished job counts without that step: the newest run of a lane decides, no older one does.
#
# --commit C judges C (40-hex) in place of the night's scheduled run: the one GraphQL query reads C by object(oid:), and a read of any
#   other commit fails (every producer lane not_measured). The nightly rehearsal passes its pick C (B1 Q1).
# --in-run RUN (needs --commit) reads the cleanroom and publish-dryrun lanes from the rehearsal's own run RUN, whose job
#   INRUN_CALLER calls INRUN_WF at C (B1 Q3), in place of the same jobs of INRUN_WF's scheduled runs (that workflow's
#   other lanes are still read from its scheduled runs): two more calls (the run, and its attempt's job list). A called
#   job is named "<caller> / <job>"; the prefix is cut, so the lane rows are unchanged.
#   The run's head is the caller's commit, not C: a lane job is on C only when its own step `Assert HEAD is <C>`
#   succeeded. A job that asserted nothing, or another commit, votes on nothing, and its lane reads not_measured.
#   The models lane comes from the same run, from its own job INRUN_MODELS (C's models_nightly.sh --relay --measure
#   crux at C, C332 a) in place of INRUN_MODELS_WF's runs: on C only when its `Assert HEAD is <C>` step and its
#   `Relayed the models-crux bundle of <C>` step both succeeded. The relay names a bundle only for a verified green or
#   red of C, so a night with no bundle relayed votes on nothing: not_measured, never green. Same job list, no call.
#
# EXIT  0 a verdict line was printed (RELEASABLE or NOT) · 2 the train failed part-way (trap line) · 3 caller error
#   With --exit-verdict, NOT RELEASABLE exits 1 (a CI job is green only on a releasable head).
# NO TOKEN. The train refuses to start (trap line "no-token") when a registry token is reachable: CARGO_REGISTRY_TOKEN
#   or CARGO_REGISTRIES_*_TOKEN set, or credentials(.toml) or a config token line under $CARGO_HOME or ~/.cargo. The
#   installed unit runs in a user namespace (PrivateUsers=) with an empty tmpfs over ~/.cargo and an empty CARGO_HOME;
#   install proves inside that sandbox that no token is reachable (--probe-no-token), or installs nothing.
#
# USAGE
#   nightly_train.sh --out DIR [--inbox FILE] [--from RAWDIR] [--now YYYY-MM-DDTHH:MM:SSZ] [--pinned] [--exit-verdict]
#                    [--commit C [--in-run RUN]]
#   nightly_train.sh --self-test   the case table (fixtures, no network)
#   nightly_train.sh --mutants     each planted mutant must turn the case table RED
#   nightly_train.sh --producers   every registered lane names a producer workflow that is a file of the commit
#                                  checked out here (existence only; RED while any lane has none: #5080)
#   nightly_train.sh --install --home DIR --out DIR [--inbox FILE] --train SHA --greens SHA --redage SHA
#                                  pin a bundle copied out of git and install the daily user timer (04:45 UTC)
set -uo pipefail
PROG="${0##*/}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$HERE/${BASH_SOURCE[0]##*/}"
REPO="paiml/aprender"
MAX_CALLS=10
RATE_FLOOR=1000
UNIT="aprender-nightly-train"
# lane;kind;release-day check;producer workflow;event pattern;job-name pattern[;required job names, default 1]
# ('-' producer: none yet; --producers is RED while any row has one, or names a workflow not on the commit: #5080).
# A run with fewer distinct matched job names than required measures nothing, and no older run stands in for it.
LANES='ci-main;verdict;ci / gate + workspace-test after merge and of a full run (merge, autopilot wait);.github/workflows/ci.yml;^(schedule|workflow_dispatch)$;^(ci / gate|workspace-test)$;2
deep-doctests;verdict;autopilot deep: cargo test --doc --workspace;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^deep-doctests$
deep-nodefault;verdict;autopilot deep: cargo check --workspace --no-default-features;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^deep-nodefault$
deep-examples;verdict;autopilot deep: cargo build --workspace --examples;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^examples$
deep-bins-build;verdict;autopilot deep: all-bins cargo build --locked --release;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;-unknown-linux-gnu on ;2
deep-bins-smoke;lab;LAB #5148, owner aprender-cd: autopilot deep: nightly_manifest.py smoke;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^deep-bins-smoke$
models;verdict;models_t1.sh GPU-host ladder legs, preflight R7;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^models$
readiness;lab;LAB #5150, owner aprender-cd: release_readiness.sh, preflight R8;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^readiness$
milestone;verdict;check_milestone_cut.sh --must-carry;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^milestone$
cleanroom-cpu;lab;LAB #5151, owner aprender-cd: clean-room (aprender) on the tag;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^cleanroom-cpu$
cleanroom-gpu;verdict;b2-gpu.yml on the tag;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^cleanroom-gpu$
assets;lab;LAB #5152, owner aprender-cd: binary-release.yml + check_release_assets.sh;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^(Rehearsal tag, and the rehearsal is still the release.s build|The rehearsal built every asset the release owes)$;2
preflight;verdict;check_publish_preflight.sh R1-R8;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^preflight$
publish-dryrun;lab;LAB #5153, owner aprender-cd: rc_publish_gate.sh --verify + cascade-publish.sh --check;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^publish-dryrun$
edge;lab;LAB #5254, owner aprender-cd: edge-fast-verbs-nightly.yml, CRUX verbs + tok/s on the edge seat;.github/workflows/nightly-gpu.yml;^(schedule|workflow_dispatch)$;^edge$
coverage;info;tag_coverage_gate.sh (C291.1: not gating);.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;^coverage$
guards;info;guards-nightly;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
mutants;info;mutants-nightly;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
toolchain-ceiling;info;toolchain-ceiling;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
cuda;info;cuda-nightly;.github/workflows/nightly-gpu.yml;^(schedule|workflow_dispatch)$;
silicon;info;silicon-nightly;.github/workflows/nightly-gpu.yml;^(schedule|workflow_dispatch)$;
qwen-story;info;qwen-story-daily;.github/workflows/nightly-gpu.yml;^(schedule|workflow_dispatch)$;
beat-speed;info;beat-speed-nightly;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
conleche;info;conleche-nightly;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
bench;info;nightly-bench;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
book;info;book;.github/workflows/ci.yml;^(schedule|workflow_dispatch)$;
book-contracts;info;book-contracts;.github/workflows/ci.yml;^(schedule|workflow_dispatch)$;
install-script;info;install-script;.github/workflows/ci.yml;^(schedule|workflow_dispatch)$;
fleet-toolset;info;fleet-toolset;.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;
provable-ladder;info;provable-ladder full run, pv discharge run (#4578: info until green 3 nights);.github/workflows/nightly-quality.yml;^(schedule|workflow_dispatch)$;^provable-ladder-nightly$'
caller_error() { printf 'NOT RELEASABLE: nightly-train, caller error: %s\n' "$*"; exit 3; }
# ---------------------------------------------------------------- judgement (pure: files in, files out) ----------
# evaluate LANESFILE RAW MODE -> MODE=cand: run ids of green verdict candidates; MODE=final: lanes.tsv rows and
#   RAW/hist_redage.tsv. RAW holds C, read, runs.tsv, attempts.tsv.
evaluate() {
    local c rd
    c="$(cat "$2/C" 2>/dev/null)"; rd="$(cat "$2/read" 2>/dev/null)"
    [ -f "$2/attempts.tsv" ] || : > "$2/attempts.tsv"
    [ -f "$2/runs.tsv" ] || : > "$2/runs.tsv"
    [ -f "$2/wfstate.tsv" ] || : > "$2/wfstate.tsv"
    awk -F '\t' -v OFS='\t' -v C="$c" -v RD="${rd:-failed: no read status}" -v MODE="$3" -v HIST="$2/hist_redage.tsv" '
    FILENAME == ARGV[1] { split($0, a, ";"); n++; L[n] = a[1]; K[n] = a[2]; CK[n] = a[3]; WF[n] = a[4]; EV[n] = a[5]; RE[n] = a[6]; NEED[n] = (a[7] ~ /^[0-9]+$/ ? a[7] + 0 : 1); next }
    FILENAME == ARGV[2] { AT[$1] = $2; next }
    FILENAME == ARGV[3] { WS[$1] = $2; next }
    {
        # a run can carry the jobs of two producers (--in-run: the lanes and models jobs of the rehearsal); a lane reads only its own
        key = $2 SUBSEP $3 SUBSEP $10 SUBSEP $13
        if (key in seen) next
        seen[key] = 1; r = $3; RWF[r, $2] = 1
        if (!(r in RW)) { RW[r] = $2; REV[r] = $4; RBR[r] = $5; RH[r] = $6; RC[r] = $7; RST[r] = toupper($8); RCO[r] = toupper($9); nr++; RID[nr] = r }
        if ($10 != "") { nj[r]++; k = nj[r]; JN[r, k] = $10; JS[r, k] = toupper($11); JC[r, k] = toupper($12); JB[r, k] = $13; JE[r, k] = $14; JD[r, k] = $15; JW[r, k] = $2 }
    }
    # lane state of run r for lane i: green | red | pending | void; sets WHY, ST, EN, DUP
    function lst(i, r,    k, b, fb, nm, pend, bad, ok, tot, noa) {
        split("", b); split("", fb); ST = ""; EN = ""; DUP = 0; WHY = ""
        if (RST[r] != "COMPLETED") { WHY = "run " r " is " tolower(RST[r]); return "pending" }
        for (k = 1; k <= nj[r]; k++) if (JN[r, k] == "#truncated") { WHY = "run " r ": its job list was cut at the page size, so a failed job may be unseen"; return "unread" }
        for (k = 1; k <= nj[r]; k++) if (JN[r, k] == "#unread" || (JC[r, k] == "UNREAD" && JN[r, k] ~ RE[i] && JW[r, k] == WF[i])) { WHY = "run " r ": its job list could not be read, so a failed job may be unseen"; return "unread" }
        for (k = 1; k <= nj[r]; k++) if (JN[r, k] ~ RE[i] && JW[r, k] == WF[i]) {
            if (!(JN[r, k] in b) || JB[r, k] > JB[r, b[JN[r, k]]]) b[JN[r, k]] = k
            if (JD[r, k] > 1) DUP = 1
            if (JC[r, k] == "UNASSERTED") noa = noa " " JN[r, k]
            # every matched job votes, not only the newest of a name: two parallel legs that render the same name must not
            # let a later success hide an earlier failure (a re-run that hides one is attempt >= 2, red either way)
            if (JS[r, k] == "COMPLETED" && JC[r, k] ~ /^(FAILURE|TIMED_OUT|STARTUP_FAILURE)$/ && !((JN[r, k]) in fb)) { fb[JN[r, k]] = 1; bad = bad " " JN[r, k] "=" tolower(JC[r, k]) }
        }
        for (nm in b) {
            k = b[nm]; tot++
            if (ST == "" || (JB[r, k] != "" && JB[r, k] < ST)) ST = JB[r, k]
            if (JE[r, k] > EN) EN = JE[r, k]
            if (JS[r, k] != "COMPLETED") pend = pend " " nm
            else if (JC[r, k] == "SUCCESS") ok++
        }
        if (tot == 0) { WHY = "run " r ": no job matched"; return "void" }
        if (pend != "") { WHY = "run " r ": job(s) still running:" pend; return "pending" }
        if (bad != "") { WHY = "run " r ":" bad; return "red" }
        if (noa != "") { WHY = "run " r ": job(s) cancelled, or that never said they checked out the commit:" noa; return "unread" }
        if (tot < NEED[i]) { WHY = "run " r ": " tot " of " NEED[i] " required job(s) present"; return "unread" }
        if (ok == tot) return "green"
        WHY = "run " r ": matched job(s) skipped or cancelled"; return "void"
    }
    function out(i, state, r, att, why) {
        print L[i], K[i], state, (WF[i] == "-" ? "none" : WF[i] " " RE[i]), (r == "" ? "not_measured" : r), (r == "" ? OH : RH[r]), (r == "" ? "" : tolower(RCO[r])), att, ST, EN, why
    }
    END {
        if (MODE == "final") print "check", "run_id", "created_at", "branch", "event", "conclusion", "attempt" > HIST
        readok = (RD == "ok" && C ~ /^[0-9a-f]{40}$/)
        for (i = 1; i <= n; i++) {
            ST = ""; EN = ""; OH = ""
            if (WF[i] == "-") { if (MODE == "final") out(i, "not_measured", "", "", "no nightly producer on main yet"); continue }
            if (!readok) { if (MODE == "final") out(i, "not_measured", "", "", "read " RD); continue }
            # this lane'"'"'s runs on main, newest first
            m = 0; split("", S)
            for (q = 1; q <= nr; q++) { r = RID[q]; if (((r, WF[i]) in RWF) && REV[r] ~ EV[i] && RBR[r] == "main") S[++m] = r }
            for (p = 2; p <= m; p++) for (q = p; q > 1 && RC[S[q]] > RC[S[q - 1]]; q--) { t = S[q]; S[q] = S[q - 1]; S[q - 1] = t }
            pick = ""; pst = ""; pwhy = ""; other = ""
            for (q = 1; q <= m; q++) {
                r = S[q]; s = lst(i, r)
                if (MODE == "final" && s != "pending" && s != "unread") {
                    ha = (r in AT && AT[r] ~ /^[0-9]+$/) ? AT[r] : (DUP ? 2 : 1)
                    hc = (s == "green" ? "success" : (s == "red" ? "failure" : "cancelled"))
                    print L[i], r, RC[r], "main", REV[r], hc, ha > HIST
                }
                if (RH[r] != C) { if (other == "") { other = r " on " substr(RH[r], 1, 10); OH = RH[r] }; continue }
                if (pick == "" && s != "void") { pick = r; pst = s; pwhy = WHY; pS = ST; pE = EN; pD = DUP }
                else if (pick == "" && pwhy == "") pwhy = WHY
            }
            # ci-main: green needs a green full run AND the push run of C as main reads it, green at attempt 1; none with a verdict is not measured (#7073)
            pu = ""; if (L[i] == "ci-main") for (q = 1; q <= nr; q++) { r = RID[q]; if (((r, WF[i]) in RWF) && REV[r] == "push" && RBR[r] == "main" && RH[r] == C && (pu == "" || RC[r] > RC[pu]) && lst(i, r) != "void") pu = r }
            s = pu == "" ? "" : lst(i, pu); att = (pu in AT) ? AT[pu] : "?"; if (MODE == "cand" && s == "green") print pu
            if (MODE == "final" && L[i] == "ci-main" && pst != "red" && (s != "green" || att != 1)) { out(i, s == "red" || (s == "green" && att ~ /^[0-9]+$/) ? "red" : "not_measured", pu, pu == "" ? "" : att, s == "green" ? "push run " pu " passed at attempt " att ", only attempt 1 counts" : (pu == "" ? "no push run of C with a verdict" : WHY)); continue }
            if (pick == "" && pu != "" && pwhy == "") { pwhy = "quick run only: run " pu " (push) on C and no full run on C"; other = "" }
            # every run of the lane is on another commit than the read C: a setup fault (the night and the read disagree),
            #   printed as one, with the head of that run in the row; it stays not_measured, never a pass and never a third state
            if (pick == "") {
                # a producer workflow that is not active (its own 7-day LAB stop, C324 item 5) is a stop, not a setup fault
                if (MODE == "final" && WS[WF[i]] !~ /^(active)?$/) { out(i, "not_measured", "", "", "stopped, not a setup fault: producer workflow is " WS[WF[i]]); continue }
                if (MODE == "final") out(i, "not_measured", "", "", (pwhy == "" && other != "" ? (OH == "unasserted" ? "no job says it checked out " : "setup fault: run head is not C ") substr(C, 1, 10) "; " : "") (pwhy != "" ? pwhy : "no run on C") (other != "" ? "; newest run " other : (m == 0 ? "; no run on main" : "")))
                continue
            }
            ST = pS; EN = pE
            if (pst == "pending") { if (MODE == "final") out(i, "not_measured", pick, "", "in progress: " pwhy); continue }
            if (pst == "unread") { if (MODE == "final") out(i, "not_measured", pick, "", pwhy); continue }
            if (pst == "red") { if (MODE == "final") out(i, "red", pick, "", pwhy); continue }
            # green: the attempt decides
            if (K[i] == "verdict") {
                if (MODE == "cand") { print pick; continue }
                if (!(pick in AT) || AT[pick] !~ /^[0-9]+$/) { out(i, "not_measured", pick, "?", "attempt not read"); continue }
                att = AT[pick]
            } else {
                if (MODE == "cand") continue
                # no attempt is read for an info lane (the call budget): a repeated job name shows a re-run; otherwise the
                # attempt is inferred, and the bundle says so instead of claiming attempt 1
                if (pick in AT && AT[pick] ~ /^[0-9]+$/) att = AT[pick]
                else if (pD) att = 2
                else { out(i, "green", pick, "1?", "attempt inferred from the job list, not read: an info lane, it does not vote"); continue }
            }
            if (att > 1) out(i, "red", pick, att, "success only at attempt " att ": a retried green is not a green")
            else out(i, "green", pick, att, "")
        }
    }' <(printf '%s\n' "$1") "$2/attempts.tsv" "$2/wfstate.tsv" "$2/runs.tsv"
}
# hours LANESOUT REDAGE_OUTPUT_FILE -> lane<TAB>hours lost (2 decimals) for every lane red_age measured
hours() {
    awk '{
        if (match($0, /REDAGE [^ ]+ [a-z_]+: red for (at least )?[0-9]+h[0-9]+m[0-9]+s/)) {
            s = substr($0, RSTART, RLENGTH); split(s, w, " "); d = s; sub(/.*red for (at least )?/, "", d)
            split(d, t, /[hms]/); printf "%s\t%.2f\n", w[2], t[1] + t[2] / 60 + t[3] / 3600
        } else if (match($0, /REDAGE [^ ]+ ok: green/)) { s = substr($0, RSTART, RLENGTH); split(s, w, " "); printf "%s\t0.00\n", w[2] }
    }' "$1"
}
# decide LANESFILE RAW NOW -> RAW/lanes.tsv, RAW/reds.tsv, RAW/line (the verdict, without the pin suffix)
decide() {
    local raw="$2" c
    c="$(cat "$raw/C" 2>/dev/null)"
    evaluate "$1" "$raw" final > "$raw/lanes.tsv" || return 1
    : > "$raw/redage.out"
    if [ -x "$HERE/red_age.sh" ] || [ -f "$HERE/red_age.sh" ]; then
        bash "$HERE/red_age.sh" --history "$raw/hist_redage.tsv" --as-of "$3" > "$raw/redage.out" 2>&1
    fi
    hours "$raw/redage.out" > "$raw/hours.tsv"
    # reds: rank by hours lost (unknown last), verdict before info, red before not_measured, then table order
    awk -F '\t' -v OFS='\t' 'FILENAME == ARGV[1] { H[$1] = $2; next }
        { n++; if ($3 == "green") next
          h = ($1 in H) ? H[$1] : "-"
          print (h == "-" ? -1 : h), ($2 == "verdict" ? 0 : 1), ($3 == "red" ? 0 : 1), n, $1, $2, $3, h, $5, $11 }' \
        "$raw/hours.tsv" "$raw/lanes.tsv" | sort -t "$(printf '\t')" -k1,1gr -k2,2n -k3,3n -k4,4n \
        | awk -F '\t' -v OFS='\t' 'BEGIN { print "rank", "lane", "kind", "state", "hours_lost", "run_id", "reason" } { print NR, $5, $6, $7, $8, $9, $10 }' > "$raw/reds.tsv"
    # the line: the first failing verdict lane (red before not_measured, then hours lost, then table order)
    awk -F '\t' -v C="$c" 'FILENAME == ARGV[1] { H[$1] = $2; next }
        $2 == "verdict" { nv++; if ($3 == "green") next
            bad++; h = ($1 in H) ? H[$1] + 0 : -1; s = ($3 == "red" ? 1 : 0)
            if (best == "" || s > bs || (s == bs && h > bh)) { best = $1; brun = ($3 == "red" ? $5 : "not_measured"); bs = s; bh = h } }
        END {
            if (nv == 0) { print "NOT RELEASABLE: nightly-train, the lane table has no verdict lane"; exit }
            if (bad == 0 && C ~ /^[0-9a-f]{40}$/) { print "RELEASABLE H=" C; exit }
            if (bad == 0) { print "NOT RELEASABLE: nightly-train, no commit read"; exit }
            printf "NOT RELEASABLE: %s, %s%s\n", best, brun, (bad > 1 ? " (+" bad - 1 " more)" : "")
        }' "$raw/hours.tsv" "$raw/lanes.tsv" > "$raw/line"
}
# greens HISTORY DATE -> the streak of nightly-train in HISTORY by nightly_greens.sh's rules, or not_measured
greens() {
    local o s
    [ -f "$HERE/nightly_greens.sh" ] || { printf 'not_measured (nightly_greens.sh absent)\n'; return 0; }
    o="$(bash "$HERE/nightly_greens.sh" --check nightly-train --history "$1" --as-of "$2" 2>&1)"
    s="$(printf '%s\n' "$o" | awk 'match($0, /streak=[0-9]+/) { print substr($0, RSTART + 7, RLENGTH - 7); exit }')"
    if [ -n "$s" ]; then printf '%s\n' "$s"; else printf 'not_measured\n'; fi
}
# ---------------------------------------------------------------- the read (network) -------------------------------
CALLS=0
call_ok() { [ "$CALLS" -lt "$MAX_CALLS" ] || return 1; CALLS=$((CALLS + 1)); }
# normalize GQL WORKFLOWS -> runs.tsv rows on stdout
# gql_query LANES WFJSON [COMMIT] -> the one GraphQL query; empty when a producer workflow is missing from the list.
#   COMMIT (--commit) asks for that commit, by object(oid:), in place of main's head.
# jq 1.6 compatible (the timer PATH may find it first): no reserved words such as $or as variable names.
gql_query() {
    printf '%s\n' "$1" | awk -F ';' '$4 != "-" { print $4 }' | sort -u | jq -R -s --slurpfile wf "$2" -r --arg repo "$REPO" --arg commit "${3:-}" '
        split("\n") | map(select(length > 0)) as $want
        | ($wf | first | .workflows | map(select(.path as $x | $want | index($x))) ) as $hit
        | if ($hit | length) != ($want | length) then error("producer workflow missing from the list") else . end
        | ($repo | split("/")) as $own
        | "oid tree { oid } statusCheckRollup { contexts(first: 100) { pageInfo { hasNextPage } nodes { ... on CheckRun { name status conclusion startedAt completedAt checkSuite { status conclusion branch { name } workflowRun { databaseId event createdAt workflow { id } } } } } } }" as $cf
        | "query { repository(owner: \"\($own | first)\", name: \"\($own | last)\") { "
          + (if $commit == "" then "defaultBranchRef { name target { ... on Commit { \($cf) } } }" else "defaultBranchRef { name } object(oid: \"\($commit)\") { ... on Commit { \($cf) } }" end) + " } "
          + ([$hit | to_entries[] | "w\(.key): node(id: \"\(.value.node_id)\") { ... on Workflow { id runs(first: 12) { nodes { databaseId createdAt event checkSuite { status conclusion branch { name } commit { oid } checkRuns(first: 100, filterBy: {checkType: ALL}) { pageInfo { hasNextPage } nodes { name status conclusion startedAt completedAt } } } } } } }"] | join(" ")) + " }"' 2>/dev/null
}
normalize() {
    jq -r --slurpfile wf "$2" '
      ($wf | first | .workflows | map({key: .node_id, value: .path}) | from_entries) as $p
      | (.data.repository.object // .data.repository.defaultBranchRef.target) as $c
      | ( .data | to_entries[] | select(.key | test("^w[0-9]+$")) | .value as $w | ($w.runs.nodes // [])[] | . as $r
          | ($r.checkSuite.checkRuns.nodes // []) as $j
          | if ($j | length) == 0 then
              ["wf", ($p | .[$w.id]), $r.databaseId, $r.event, ($r.checkSuite.branch.name // ""), $r.checkSuite.commit.oid, $r.createdAt,
               $r.checkSuite.status, ($r.checkSuite.conclusion // ""), "", "", "", "", "", 0]
            else ($j | .[]) as $k
              | ["wf", ($p | .[$w.id]), $r.databaseId, $r.event, ($r.checkSuite.branch.name // ""), $r.checkSuite.commit.oid, $r.createdAt,
                 $r.checkSuite.status, ($r.checkSuite.conclusion // ""), $k.name, $k.status, ($k.conclusion // ""),
                 ($k.startedAt // ""), ($k.completedAt // ""), ([$j | .[] | select(.name == $k.name)] | length)]
            end,
            # a cut job list measures nothing: mark the run so the judge cannot read a partial set as green
            (if ($r.checkSuite.checkRuns.pageInfo.hasNextPage // false) then
              ["wf", ($p | .[$w.id]), $r.databaseId, $r.event, ($r.checkSuite.branch.name // ""), $r.checkSuite.commit.oid, $r.createdAt,
               $r.checkSuite.status, ($r.checkSuite.conclusion // ""), "#truncated", "COMPLETED", "TRUNCATED", "", "", 1]
             else empty end) ),
        ( ($c.statusCheckRollup.contexts.nodes // [])[] | select(.checkSuite.workflowRun != null)
          | .checkSuite.workflowRun.workflow.id as $wid | ["rollup", ($p | .[$wid]), .checkSuite.workflowRun.databaseId, .checkSuite.workflowRun.event,
             (.checkSuite.branch.name // ""), $c.oid, .checkSuite.workflowRun.createdAt, .checkSuite.status, (.checkSuite.conclusion // ""),
             .name, .status, (.conclusion // ""), (.startedAt // ""), (.completedAt // ""), 1] ),
        ( if ($c.statusCheckRollup.contexts.pageInfo.hasNextPage // false) then
            [($c.statusCheckRollup.contexts.nodes // [])[] | select(.checkSuite.workflowRun != null)] | unique_by(.checkSuite.workflowRun.databaseId) | .[]
            | .checkSuite.workflowRun.workflow.id as $wid | ["rollup", ($p | .[$wid]), .checkSuite.workflowRun.databaseId, .checkSuite.workflowRun.event,
               (.checkSuite.branch.name // ""), $c.oid, .checkSuite.workflowRun.createdAt, .checkSuite.status, (.checkSuite.conclusion // ""),
               "#truncated", "COMPLETED", "TRUNCATED", "", "", 1]
          else empty end )
      | map(tostring) | join("\t")' "$1"
}
# fetch RAW CACHE -> RAW/{C,tree,read,runs.tsv,attempts.tsv,graphql.json,workflows.json}; never fails: a failed read
#   is recorded in RAW/read and makes every producer lane not_measured
fetch() {
    local raw="$1" cache="$2" lim rem fl hdr st q a ids r want="$COMMIT"
    [ -z "$INRUN" ] || MAX_CALLS=$((MAX_CALLS + 2))   # --in-run: the run, and its attempt's job list
    [ -n "$COMMIT" ] || MAX_CALLS=$((MAX_CALLS + 1))   # no --commit: the night's scheduled nightly.yml run (B1)
    printf 'failed: not read\n' > "$raw/read"; : > "$raw/C"; : > "$raw/tree"; : > "$raw/runs.tsv"; : > "$raw/attempts.tsv"; : > "$raw/night"
    read -r lim rem <<< "$(gh api rate_limit --jq '"\(.resources.core.limit) \(.resources.core.remaining)"' 2>/dev/null)"
    case "$lim:$rem" in *[!0-9:]*|:*|*:) printf 'failed: rate_limit unreadable\n' > "$raw/read"; return 0 ;; esac
    # the floor is a fifth of the token's own hourly limit, capped at RATE_FLOOR: the fleet PAT (5000) keeps its 1000
    #   reserve, a job's github.token (1000/h, an allowance of its own) refuses under 200
    fl=$((lim / 5)); [ "$fl" -le "$RATE_FLOOR" ] || fl="$RATE_FLOOR"
    [ "$rem" -ge "$fl" ] || { printf 'failed: core remaining %s under %s\n' "$rem" "$fl" > "$raw/read"; return 0; }
    mkdir -p "$cache"
    call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 0; }
    hdr=()
    [ -s "$cache/workflows.etag" ] && [ -s "$cache/workflows.json" ] && hdr=(-H "If-None-Match: $(cat "$cache/workflows.etag")")
    gh api -i "${hdr[@]}" "repos/$REPO/actions/workflows?per_page=100" > "$raw/workflows.http" 2>/dev/null
    st="$(awk 'NR == 1 { print $2; exit }' "$raw/workflows.http")"
    if [ "$st" = "200" ]; then
        awk 'f { print } /^\r?$/ { f = 1 }' "$raw/workflows.http" > "$cache/workflows.json"
        awk 'tolower($1) == "etag:" { sub(/\r$/, ""); sub(/^[^:]*: */, ""); print; exit }' "$raw/workflows.http" > "$cache/workflows.etag"
    elif [ "$st" = "304" ]; then CALLS=$((CALLS - 1))
    else printf 'failed: workflow list HTTP %s\n' "${st:-none}" > "$raw/read"; return 0; fi
    cp "$cache/workflows.json" "$raw/workflows.json" 2>/dev/null || { printf 'failed: no workflow list\n' > "$raw/read"; return 0; }
    if [ -z "$COMMIT" ]; then night_head "$raw" || return 0; want="$(cut -f 3 "$raw/night")"; fi
    # one GraphQL query: every producer workflow's recent runs, and C (the night's, or --commit's) with its check rollup
    jq -r '.workflows[] | [.path, .state] | @tsv' "$raw/workflows.json" > "$raw/wfstate.tsv" 2>/dev/null || : > "$raw/wfstate.tsv"
    q="$(gql_query "$LANES" "$raw/workflows.json" "$want")"
    [ -n "$q" ] || { printf 'failed: a producer workflow is not in the workflow list\n' > "$raw/read"; return 0; }
    call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 0; }
    # one retry (#6126: the big query fails now and then on a runner and every lane read not_measured); the second try
    #   spends one counted call, and its stderr is kept in RAW/gql.err so a failed read says why
    gh api graphql -f query="$q" > "$raw/graphql.json" 2> "$raw/gql.err" || {
        call_ok && sleep "${GQL_RETRY_SLEEP:-20}" && gh api graphql -f query="$q" > "$raw/graphql.json" 2>> "$raw/gql.err" \
            || { printf 'failed: GraphQL call\n' > "$raw/read"; return 0; }
    }
    if jq -e '(.errors // []) | length > 0' "$raw/graphql.json" > /dev/null 2>&1; then printf 'failed: GraphQL errors\n' > "$raw/read"; return 0; fi
    jq -r '(.data.repository.object // .data.repository.defaultBranchRef.target) | .oid // empty' "$raw/graphql.json" > "$raw/C" 2>/dev/null
    jq -r '(.data.repository.object // .data.repository.defaultBranchRef.target) | .tree.oid // empty' "$raw/graphql.json" > "$raw/tree" 2>/dev/null
    grep -q -E '^[0-9a-f]{40}$' "$raw/C" || { printf 'failed: no commit %s in the response\n' "$want" > "$raw/read"; return 0; }
    commit_ok "$raw" "$want" || return 0
    normalize "$raw/graphql.json" "$raw/workflows.json" > "$raw/runs.tsv" 2>/dev/null || { printf 'failed: response did not normalize\n' > "$raw/read"; return 0; }
    if [ -n "$INRUN" ]; then inrun_read "$raw" "$INRUN" || return 0; fi
    lanes_rows "$raw" || { printf 'failed: the night runs were not read again\n' > "$raw/read"; return 0; }
    if [ -n "$INRUN" ]; then inrun_rows "$raw" || return 0; fi
    printf 'ok\n' > "$raw/read"
    # run_attempt for each green verdict candidate (GraphQL has none); an unread attempt stays unread -> not_measured
    ids="$(evaluate "$LANES" "$raw" cand | sort -u)"
    for r in $ids; do
        awk -F '\t' -v r="$r" '$1 == r { f = 1 } END { exit !f }' "$raw/attempts.tsv" && continue   # read already: the rehearsal's own run
        call_ok || break
        a="$(gh api "repos/$REPO/actions/runs/$r" --jq .run_attempt 2>/dev/null)"
        case "$a" in ''|*[!0-9]*) a="?" ;; esac
        printf '%s\t%s\n' "$r" "$a" >> "$raw/attempts.tsv"
    done
}
# fresh_read RAW CACHE PINFILE -> RAW/fresh, one row per pinned script: script, pin, main, state. main is the newest
#   commit on main that touched the script; state is fresh (the pin contains it), stale (it does not) or "unread: why".
#   Per script one commits read (path=, ETag: a 304 is free) and, when main's commit is not the pin, one compare read
#   (main...pin: ahead or identical = fresh, behind or diverged = stale). A pair's answer never changes, so it is cached.
fresh_read() {
    local raw="$1" cache="$2" pinf="$3" k s p m st c hdr lim rem fl
    : > "$raw/fresh"
    MAX_CALLS=$((MAX_CALLS + 6))
    mkdir -p "$cache"
    read -r lim rem <<< "$(gh api rate_limit --jq '"\(.resources.core.limit) \(.resources.core.remaining)"' 2>/dev/null)"
    fl=""; case "$lim:$rem" in *[!0-9:]*|:*|*:) ;; *) fl=$((lim / 5)); [ "$fl" -le "$RATE_FLOOR" ] || fl="$RATE_FLOOR" ;; esac
    for k in train:nightly_train greens:nightly_greens redage:red_age; do
        s="${k#*:}.sh"; k="${k%%:*}"; m=""; st=""
        p="$(awk -v k="$k" '$1 == k { print $2 }' "$pinf" 2>/dev/null)"
        if [ -z "$fl" ]; then st="unread: rate_limit unreadable"
        elif [ "$rem" -lt "$fl" ]; then st="unread: core remaining $rem under $fl"
        elif ! [[ "$p" =~ ^[0-9a-f]{40}$ ]]; then st="unread: the $k pin is not a sha"
        elif ! call_ok; then st="unread: call budget"
        else
            hdr=()
            [ -s "$cache/fresh-$k.etag" ] && [ -s "$cache/fresh-$k.json" ] && hdr=(-H "If-None-Match: $(cat "$cache/fresh-$k.etag")")
            gh api -i "${hdr[@]}" "repos/$REPO/commits?sha=main&path=scripts/release/$s&per_page=1" > "$raw/fresh.http" 2>/dev/null
            c="$(awk 'NR == 1 { print $2; exit }' "$raw/fresh.http")"
            if [ "$c" = "200" ]; then
                awk 'f { print } /^\r?$/ { f = 1 }' "$raw/fresh.http" > "$cache/fresh-$k.json"
                awk 'tolower($1) == "etag:" { sub(/\r$/, ""); sub(/^[^:]*: */, ""); print; exit }' "$raw/fresh.http" > "$cache/fresh-$k.etag"
            elif [ "$c" = "304" ]; then CALLS=$((CALLS - 1))
            else st="unread: commits HTTP ${c:-none}"; fi
            [ -n "$st" ] || m="$(jq -r '.[0].sha // empty' "$cache/fresh-$k.json" 2>/dev/null)"
            [ -n "$st" ] || [[ "$m" =~ ^[0-9a-f]{40}$ ]] || st="unread: no main commit touches $s"
        fi
        if [ -z "$st" ]; then
            if [ "$m" = "$p" ]; then st=fresh
            else
                c="$(cat "$cache/fresh-cmp-$m-$p" 2>/dev/null)"
                if [ -z "$c" ]; then
                    if call_ok; then c="$(gh api "repos/$REPO/compare/$m...$p" --jq .status 2>/dev/null)"; else st="unread: call budget"; fi
                fi
                case "$c" in
                    ahead|identical) st=fresh; printf '%s\n' "$c" > "$cache/fresh-cmp-$m-$p" ;;
                    behind|diverged) st=stale; printf '%s\n' "$c" > "$cache/fresh-cmp-$m-$p" ;;
                    *) [ -n "$st" ] || st="unread: compare ${c:-failed}" ;;
                esac
            fi
        fi
        printf '%s\t%s\t%s\t%s\n' "$s" "${p:-none}" "${m:-none}" "$st" >> "$raw/fresh"
    done
}
# fresh_state RAW -> nothing when all three pinned scripts are fresh; else the reason the night is not releasable:
#   a stale pin (it wins), or not_measured when any script was not read. A failed read is never fresh.
fresh_state() {
    [ -s "$1/fresh" ] || { printf 'stale-pin not_measured (no freshness read)\n'; return 0; }
    awk -F '\t' '
        $4 == "stale" && s == "" { s = "stale-pin (pin=" substr($2, 1, 10) " main=" substr($3, 1, 10) " " $1 ")" }
        $4 != "fresh" && $4 != "stale" && u == "" { u = "stale-pin not_measured (" $1 " " $4 ")" }
        $4 == "fresh" { n++ }
        END {
            if (s != "") print s; else if (u != "") print u
            else if (n < 3) print "stale-pin not_measured (" n + 0 " of 3 scripts read)"
        }' "$1/fresh"
}
# commit_ok RAW [WANT] -> 1, with RAW/read saying why, when the read is not of WANT (default --commit's C)
commit_ok() {
    local w="${2-$COMMIT}" lab="the night C"
    [ -z "$COMMIT" ] || lab="--commit"
    [ -z "$w" ] || [ "$(cat "$1/C" 2>/dev/null)" = "$w" ] \
        || { printf 'failed: the read is of %s, not of %s %s\n' "$(cat "$1/C" 2>/dev/null)" "$lab" "$w" > "$1/read"; return 1; }
}
NIGHT_WF="nightly.yml"
NIGHT_JOB_CHECKS=12
# night_job_re -> ERE matching any job of NIGHT_WF whose non-skipped run marks a producer night run (the nightly gate or any verdict lane on NIGHT_WF)
night_job_re() {
    printf '%s\n' "$LANES" | awk -F ';' -v w=".github/workflows/$NIGHT_WF" '
        $2 == "verdict" && $4 == w && $6 != "" { p = p (p ? "|" : "") "(" $6 ")" }
        END { print "(^gate$)" (p ? "|" p : "") }'
}
# night_pick RUNS.json NOW JOBS.json [JRE] -> "id<TAB>created<TAB>sha" of that night's NIGHT_WF run: the newest run on main
#   with event schedule or workflow_dispatch created at or before NOW and less than 24 h before it, whose jobs show it ran
#   required night jobs (not preflight-only, train-only, assets-only, or rehearsal-pick) and is completed; else "need<TAB>id<TAB>attempt"
#   when JOBS.json lacks the candidate's jobs, or "none<TAB>why". A push or other-branch run is never picked, and an incomplete
#   newest run whose required jobs ran (or are running) is not skipped for an older one: the night has no C yet. The reading run
#   itself ($GITHUB_RUN_ID, the nightly.yml run that judges the night) is never a candidate (#8388). Outside CI GITHUB_RUN_ID is empty.
night_pick() {
    local jmap="${3:-}" jre="${4:-$(night_job_re)}" assets_job="Rehearsal tag, and the rehearsal is still the release's build"
    [ -n "$jmap" ] || { printf 'none\tno jobs map given for %s\n' "$NIGHT_WF"; return 0; }
    jq -r --arg now "$2" --arg self "${GITHUB_RUN_ID:-}" --arg jre "$jre" --arg assets "$assets_job" --slurpfile jm "$jmap" '
        def pick_run($t; $now; $jre; $jmap; $had):
            if length == 0 then
                (if $had then "none\tno scheduled or dispatched \($ENV.NIGHT_WF) run on main with required jobs by \($now)"
                 else "none\tno scheduled or dispatched \($ENV.NIGHT_WF) run on main by \($now)" end)
            else .[0] as $r
                | if ($t - ($r.created_at | fromdateiso8601)) >= 86400 then
                    "none\tthe newest night \($ENV.NIGHT_WF) run \($r.id) (\($r.created_at)) is 24 h or more before \($now)"
                  elif ($jmap[$r.id | tostring] // null) == null then
                    "need\t\($r.id)\t\($r.run_attempt // 1)"
                  else ($jmap[$r.id | tostring]) as $j
                    | if ($j.jobs | type) != "array" or ($j.total_count | type) != "number" then
                        "none\tthe jobs of \($ENV.NIGHT_WF) run \($r.id) cannot be read"
                      elif $j.total_count > ($j.jobs | length) then
                        "none\tthe jobs of \($ENV.NIGHT_WF) run \($r.id) are cut short"
                      else ([$j.jobs[] | select(.conclusion != "skipped")]) as $ns
                        | if ($j.jobs | length) > 0 and (($ns | any(.name == "pick")) or ($ns | any(.name == $assets)) or ($r.status == "completed" and ($ns | any(.name | test($jre)) | not)) or (($ns | any(.name == "preflight-scope" or .name == "nightly-preflight" or .name == "train" or .name == "andon")) and ($ns | any(.name | test($jre)) | not))) then
                            (.[1:] | pick_run($t; $now; $jre; $jmap; true))
                          elif $r.status != "completed" then
                            "none\tthe night \($ENV.NIGHT_WF) run \($r.id) is \($r.status)"
                          elif (($r.head_sha // "") | test("^[0-9a-f]{40}$") | not) then
                            "none\tthe night \($ENV.NIGHT_WF) run \($r.id) has no head sha"
                          else "\($r.id)\t\($r.created_at)\t\(([$j.jobs[].night | strings] | first) // $r.head_sha)"
                          end
                      end
                  end
            end;
        ($now | fromdateiso8601) as $t
        | [(.workflow_runs // [])[] | select((.event == "schedule" or .event == "workflow_dispatch") and .head_branch == "main" and ((.created_at | fromdateiso8601) <= $t) and ((.id | tostring) != $self))]
        | sort_by(.created_at) | reverse
        | pick_run($t; $now; $jre; ($jm | first // {}); false)' "$1" 2>/dev/null
}
# night_head RAW -> RAW/night (id, created, sha); 1, with RAW/read saying why, on no C
night_head() {
    local raw="$1" n id att jre jraw jmap='{}' checked=0
    jre="$(night_job_re)"
    call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 1; }
    gh api "repos/$REPO/actions/workflows/$NIGHT_WF/runs?branch=main&per_page=30" > "$raw/night.json" 2>/dev/null \
        || { printf 'failed: the %s run list\n' "$NIGHT_WF" > "$raw/read"; return 1; }
    while :; do
        n="$(NIGHT_WF="$NIGHT_WF" night_pick "$raw/night.json" "${NOW:-}" <(printf '%s\n' "$jmap") "$jre")"
        case "$n" in
            need$'\t'*)
                IFS='	' read -r _ id att <<< "$n"
                case "$id:$att" in ''|*[!0-9:]*|:*|*:) printf 'failed: the %s run list did not parse\n' "$NIGHT_WF" > "$raw/read"; return 1 ;; esac
                if [ "$checked" -ge "$NIGHT_JOB_CHECKS" ]; then
                    printf 'failed: checked %s %s runs without finding a night run\n' "$checked" "$NIGHT_WF" > "$raw/read"; return 1
                fi
                checked=$((checked + 1))
                MAX_CALLS=$((MAX_CALLS + 1))
                call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 1; }
                jraw="$(gh api "repos/$REPO/actions/runs/$id/attempts/$att/jobs?per_page=100" 2>/dev/null)" \
                    || { printf 'failed: the %s run %s jobs\n' "$NIGHT_WF" "$id" > "$raw/read"; return 1; }
                jmap="$(printf '%s\n' "$jraw" | jq -c --arg id "$id" --argjson m "$jmap" '
                    if (.jobs | type) == "array" and (.total_count | type) == "number" then
                        $m + {($id): {total_count: .total_count, jobs: [.jobs[] | {name, status, conclusion,
                            night: ([(.steps // [])[] | select(.conclusion == "success") | (.name // "") | capture("^night commit (?<s>[0-9a-f]{40})$") | .s] | first)}]}}
                    else error("bad jobs") end' 2>/dev/null)" \
                    || { printf 'failed: the %s run %s jobs did not parse\n' "$NIGHT_WF" "$id" > "$raw/read"; return 1; }
                ;;
            [1-9]*) printf '%s\n' "$n" > "$raw/night"; return 0 ;;
            none*) printf 'failed: %s\n' "${n#none	}" > "$raw/read"; return 1 ;;
            *) printf 'failed: the %s run list did not parse\n' "$NIGHT_WF" > "$raw/read"; return 1 ;;
        esac
    done
}
# ---------------------------------------------------------------- the rehearsal's own lanes (--in-run) ------------
# INRUN_FROM's run calls INRUN_WF as its job INRUN_CALLER, at the pick C (B1 Q3). GitHub names each called job
#   "<caller> / <job>"; inrun_rows strips the prefix, so the lane rows match the rest unchanged.
INRUN_WF=".github/workflows/nightly.yml"
INRUN_FROM=".github/workflows/nightly.yml"
INRUN_CALLER="lanes"
# DEVOPS-001 folded release-lanes-nightly.yml inline into nightly.yml; match both
# caller-prefixed (`lanes / <job>`) and inline consolidated lane job names.
INRUN_INLINE_LANES="cleanroom-gpu|cleanroom-cpu|publish-dryrun"
# The run's own job INRUN_MODELS relays C's models-crux bundle (C332 a): it is the models lane in place of
#   INRUN_MODELS_WF's runs, so its rows carry that producer and the lane row is unchanged.
INRUN_MODELS="models"
INRUN_MODELS_WF=".github/workflows/nightly.yml"
# inrun_read RAW RUN -> RAW/inrun.run (id, event, branch, attempt, created, head, workflow path) and RAW/inrun.jobs.tsv
#   (per job of that attempt: name, status, conclusion, started, completed, the sha of its succeeded step
#   `Assert HEAD is <sha>`, and the sha of its succeeded step `Relayed the models-crux bundle of <sha>`, each else
#   empty); 1, with RAW/read saying why, on any failed read
inrun_read() {
    local raw="$1" id="$2" att
    call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 1; }
    gh api "repos/$REPO/actions/runs/$id" --jq '[.id, .event, .head_branch, .run_attempt, .created_at, .head_sha, ((.path // "") | sub("@.*$"; ""))] | map(tostring) | join("\t")' > "$raw/inrun.run" 2>/dev/null \
        || { printf 'failed: in-run run %s unread\n' "$id" > "$raw/read"; return 1; }
    att="$(awk -F '\t' 'NR == 1 { print $4 }' "$raw/inrun.run")"
    case "$att" in ''|*[!0-9]*) printf 'failed: in-run run %s has no attempt\n' "$id" > "$raw/read"; return 1 ;; esac
    call_ok || { printf 'failed: call budget\n' > "$raw/read"; return 1; }
    gh api "repos/$REPO/actions/runs/$id/attempts/$att/jobs?per_page=100" --jq '
        (.jobs // []) as $j
        | ($j[] | [.name, .status, (.conclusion // ""), (.started_at // ""), (.completed_at // ""),
             ([(.steps // [])[] | select(.conclusion == "success") | (.name // "") | capture("^Assert HEAD is (?<s>[0-9a-f]{40})$") | .s] | first // ""),
             ([(.steps // [])[] | select(.conclusion == "success") | (.name // "") | capture("^Relayed the models-crux bundle of (?<s>[0-9a-f]{40})$") | .s] | first // "")]
             | map(tostring) | join("\t")),
          (if (.total_count // 0) > ($j | length) then "#truncated\tcompleted\ttruncated\t\t\t\t" else empty end)' > "$raw/inrun.jobs.tsv" 2>/dev/null \
        || { printf 'failed: in-run run %s jobs unread\n' "$id" > "$raw/read"; return 1; }
}
# inrun_rows RAW -> RAW/runs.tsv without any row of the rehearsal's run, and without the rows of INRUN_WF's and
#   INRUN_MODELS_WF's other runs for the jobs the rehearsal's run supplies itself (a called or inline lane job; the models
#   job). nightly.yml holds every lane, so the other jobs of such a run (deep-doctests, nightly-preflight, ...) stay: only
#   that run measures them (#8388). Plus one row per lane job of the rehearsal's run; RAW/attempts.tsv gets the run's attempt. The
#   run's head is the caller's commit, not C, so a job is a row of C only when its own `Assert HEAD is <C>` step
#   succeeded: a job that asserted nothing (skipped, failed before its assert) or another commit votes on nothing, and
#   its lane reads not_measured. The models job also needs its `Relayed the models-crux bundle of <C>` step: a night
#   that relayed no bundle of C measured nothing. The run reads completed only when every lane job has. 1, with
#   RAW/read saying why, when the read is unusable.
inrun_rows() {
    local raw="$1" c id ev br att cr hd pa
    c="$(cat "$raw/C" 2>/dev/null)"
    IFS='	' read -r id ev br att cr hd pa < "$raw/inrun.run" 2>/dev/null
    case "${id:-}:${att:-}" in *[!0-9:]*|:*|*:) printf 'failed: in-run run unreadable\n' > "$raw/read"; return 1 ;; esac
    [ "$id" = "$INRUN" ] || { printf 'failed: the in-run read is of run %s, not %s\n' "$id" "$INRUN" > "$raw/read"; return 1; }
    [ "$pa" = "$INRUN_FROM" ] || { printf 'failed: run %s is a run of %s, not %s\n' "$id" "${pa:-no workflow}" "$INRUN_FROM" > "$raw/read"; return 1; }
    [ -f "$raw/inrun.jobs.tsv" ] || { printf 'failed: in-run run %s jobs unread\n' "$id" > "$raw/read"; return 1; }
    awk -F '\t' -v P="$INRUN_CALLER / " -v IL="$INRUN_INLINE_LANES" -v M="$INRUN_MODELS" -v W="$INRUN_WF" -v MW="$INRUN_MODELS_WF" -v R="$id" '
        $3 == R { next }
        $2 == W && (index($10, P) == 1 || $10 ~ "^(" IL ")$") { next }
        $2 == MW && $10 == M { next }
        { print }' "$raw/runs.tsv" > "$raw/runs.next" || return 1
    awk -F '\t' -v OFS='\t' -v P="$INRUN_CALLER / " -v IL="$INRUN_INLINE_LANES" -v M="$INRUN_MODELS" -v C="$c" -v W="$INRUN_WF" -v MW="$INRUN_MODELS_WF" -v R="$id" -v EV="$ev" -v BR="$br" -v CR="$cr" -v HD="$hd" '
        $1 == "#truncated" { cut = 1; next }
        # a called or inline consolidated lane job votes for W on its assert; the models job (by its exact name) for MW on its assert and its relay
        index($1, P) == 1 { nm = substr($1, length(P) + 1); if (nm == M) next; pw = W; on = ($6 == C) }
        index($1, P) != 1 && $1 ~ "^(" IL ")$" { nm = $1; pw = W; on = ($6 == C) }
        $1 == M { nm = M; pw = MW; on = ($6 == C && $7 == C) }
        index($1, P) != 1 && $1 !~ "^(" IL ")$" && $1 != M { next }
        { n++; N[n] = nm; PW[n] = pw; ON[n] = on; S[n] = toupper($2); K[n] = toupper($3); B[n] = $4; E[n] = $5; cnt[pw, nm]++
          if (S[n] != "COMPLETED") pend = 1
          else if (K[n] ~ /^(FAILURE|TIMED_OUT|STARTUP_FAILURE)$/) bad = 1
          else if (K[n] == "CANCELLED") can = 1 }
        END {
            rs = (pend ? "IN_PROGRESS" : "COMPLETED"); rc = (pend ? "" : (bad ? "FAILURE" : (can ? "CANCELLED" : "SUCCESS")))
            for (i = 1; i <= n; i++) if (C ~ /^[0-9a-f]{40}$/ && ON[i]) { print "wf", PW[i], R, EV, BR, C, CR, rs, rc, N[i], S[i], K[i], B[i], E[i], cnt[PW[i], N[i]]; m++; got[PW[i]] = 1 }
            h = (m > 0 ? C : HD)
            # each producer with no row of C still gets its run, so its lane says what this run did not measure
            if (!(W in got)) print "wf", W, R, EV, BR, h, CR, rs, rc, "", "", "", "", "", 0
            if (!(MW in got)) print "wf", MW, R, EV, BR, h, CR, rs, rc, "", "", "", "", "", 0
            # one cut row unreads every lane of the run: evaluate looks for it among all the rows of the run, of either producer
            if (cut) print "wf", W, R, EV, BR, h, CR, rs, rc, "#truncated", "COMPLETED", "TRUNCATED", "", "", 1
        }' "$raw/inrun.jobs.tsv" >> "$raw/runs.next" || return 1
    mv -- "$raw/runs.next" "$raw/runs.tsv" || return 1
    { awk -F '\t' -v R="$id" '$1 != R' "$raw/attempts.tsv" 2>/dev/null; printf '%s\t%s\n' "$id" "$att"; } > "$raw/attempts.next" && mv -- "$raw/attempts.next" "$raw/attempts.tsv"
}
# lanes_rows RAW -> RAW/runs.tsv with every night run (scheduled or dispatched INRUN_WF) taken off its head, and then the newest
#   NIGHT_RUNS of them (not the rehearsal's own run) read again by lanes_run: the rule under LANES RUN above. A job that
#   succeeded without asserting is UNASSERTED; the asset builds have no such step and count as they stand, in a run on C only.
#   A list not read, or empty, is not an answer: its jobs, or with none listed the whole run, hold their lanes (#7073).
NIGHT_RUNS=12 # nine night runs start between the 20:00 build and the train
lanes_rows() {
    local raw="$1" c id ids
    c="$(cat "$raw/C" 2>/dev/null)"
    ids="$(awk -F '\t' -v W="$INRUN_WF" -v R="${INRUN:-}" '$2 == W && ($4 == "schedule" || $4 == "workflow_dispatch") && $3 != R && !seen[$3]++ { print $7 "\t" $3 ":" $6 }' "$raw/runs.tsv" | sort -r | awk -F '\t' -v n="$NIGHT_RUNS" 'NR <= n { print $2 }')"
    awk -F '\t' -v OFS='\t' -v W="$INRUN_WF" '$2 == W && ($4 == "schedule" || $4 == "workflow_dispatch") { $6 = "unasserted" } { print }' "$raw/runs.tsv" > "$raw/runs.next" && mv -- "$raw/runs.next" "$raw/runs.tsv" || return 1
    for id in $ids; do lanes_run "$raw" "$c" "${id%:*}" "${id#*:}"; done
}
lanes_unread() { # lanes_unread RAW C RUN-ID: the jobs the run ran read UNREAD, on C; with no job listed at all, one #unread row
    awk -F '\t' -v OFS='\t' -v C="$2" -v R="$3" 'FNR == NR { if ($3 == R && $10 != "") { any = 1; if ($12 != "SKIPPED") f = 1 }; next }
        $3 == R && f { $6 = C; if ($10 != "" && $12 != "SKIPPED") $12 = "UNREAD" }
        $3 == R && !any && !got++ { $6 = C; $10 = "#unread" } { print }' "$1/runs.tsv" "$1/runs.tsv" > "$1/runs.next" && mv -- "$1/runs.next" "$1/runs.tsv"
}
lanes_run() { # lanes_run RAW C RUN-ID RUN-HEAD
    local raw="$1" c="$2" id="$3"
    case "$id" in ''|*[!0-9]*) return 0 ;; esac
    MAX_CALLS=$((MAX_CALLS + 1))
    call_ok || { lanes_unread "$raw" "$c" "$id"; return 0; }
    gh api "repos/$REPO/actions/runs/$id/jobs?per_page=100" --jq '
        (.jobs // []) as $j
        | ($j[] | [.name, .status, (.conclusion // ""), (.started_at // ""), (.completed_at // ""),
             ([(.steps // [])[] | select(.conclusion == "success") | (.name // "") | capture("^Assert HEAD is (?<s>[0-9a-f]{40})$") | .s] | first // ""),
             ([(.steps // [])[] | select(.conclusion == "success") | (.name // "") | capture("^night commit (?<s>[0-9a-f]{40})$") | .s] | first // "")]
             | map(tostring) | join("\t")),
          (if (.total_count // 0) > ($j | length) then "#truncated\tcompleted\ttruncated\t\t\t\t" else empty end)' > "$raw/lanes.jobs.tsv" 2>/dev/null \
        || : > "$raw/lanes.jobs.tsv"
    [ -s "$raw/lanes.jobs.tsv" ] || { lanes_unread "$raw" "$c" "$id"; return 0; }
    awk -F '\t' -v OFS='\t' -v C="$c" -v R="$id" -v HEAD="$4" '
        FILENAME == ARGV[1] { L[++m] = $0; if ($6 == C || $7 == C) forc = 1; next }
        $3 == R { if (!(R in got)) { got[R] = 1; for (i = 1; i <= 9; i++) H[i] = $i } ; old[++o] = $0; next }
        { print }
        END {
            for (k = 1; k <= m; k++) {
                split(L[k], a, "\t"); co = toupper(a[3]); if (co == "CANCELLED") co = "UNASSERTED" # cancelled or timed out: no pass, no older run
                if (a[1] != "#truncated" && a[6] != C) {
                    asset = (a[1] ~ /^(pv|all \[\[bin\]\]s|apr \((cuda|cpu)\)) /) # the asset builds have no assert step
                    if (HEAD != C && !(forc && !asset && co != "SKIPPED")) continue
                    if (!asset && toupper(a[2]) == "COMPLETED" && co !~ /^(FAILURE|TIMED_OUT|STARTUP_FAILURE|SKIPPED)$/) co = "UNASSERTED"
                }
                J[++n] = L[k]; CO[n] = co; cnt[a[1]]++
            }
            if (n == 0) { for (i = 1; i <= o; i++) print old[i]; exit }
            for (k = 1; k <= n; k++) {
                split(J[k], a, "\t")
                print H[1], H[2], H[3], H[4], H[5], C, H[7], H[8], H[9], a[1], toupper(a[2]), CO[k], a[4], a[5], cnt[a[1]]
            }
        }' "$raw/lanes.jobs.tsv" "$raw/runs.tsv" > "$raw/runs.next" && mv -- "$raw/runs.next" "$raw/runs.tsv"
}
# ---------------------------------------------------------------- the run -----------------------------------------
STEP="start"; PRINTED=""; HISTDONE=""; OUTDIR=""; INBOXF=""; DAY=""; CSHA=""; PIN=""; PINNED=""; EXIT_VERDICT=""; COMMIT=""; INRUN=""
step() { STEP="$1"; [ "${NIGHTLY_TRAIN_FAULT:-}" != "$1" ] || { STEP="$1 (planted fault)"; exit 1; }; }
# no_token -> 0 when no registry token is reachable: no CARGO_REGISTRY_TOKEN or CARGO_REGISTRIES_*_TOKEN in the
#   environment (set at all, even empty), no credentials file and no config token line under $CARGO_HOME or ~/.cargo. The train
#   runs no cargo, but the rule is structural: it must be unable to upload, so it refuses to start where a token
#   exists. A flag alone is not a guard.
no_token() {
    local d
    if ! env | awk -F '=' '$1 == "CARGO_REGISTRY_TOKEN" || $1 ~ /^CARGO_REGISTRIES_[A-Za-z0-9_]+_TOKEN$/ { f = 1 } END { exit f }'; then
        echo "no-token: a registry token variable is set" >&2; return 1
    fi
    # CARGO_HOME and the uid's own ~/.cargo: pointing CARGO_HOME elsewhere does not make a token there unreachable
    for d in "${CARGO_HOME:-$HOME/.cargo}" "$HOME/.cargo"; do
        if [ -e "$d/credentials" ] || [ -e "$d/credentials.toml" ]; then
            echo "no-token: a credentials file under $d is reachable (the unit hides ~/.cargo; a manager that cannot, refuses)" >&2; return 1
        fi
        # a legacy token = line in the config reaches cargo as well
        if grep -qsE '^[[:space:]]*token[[:space:]]*=' "$d/config" "$d/config.toml"; then
            echo "no-token: a token line in the config under $d is reachable" >&2; return 1
        fi
    done
}
# verdict_rc LINE -> 0 for RELEASABLE, 1 for anything else (--exit-verdict: a green job means a releasable head)
verdict_rc() { case "$1" in "RELEASABLE "*) return 0 ;; *) return 1 ;; esac; }
inbox_line() {   # inbox_line LINE GREENS -> append <= 300 bytes and read it back
    local l who="${NIGHTLY_TRAIN_REPORTER:-nightly-r4}"   # the reporter is a role, named by the caller, never written here
    [ -n "$INBOXF" ] || return 0
    step inbox
    case "$who" in *[!A-Za-z0-9._-]*) printf 'inbox: NIGHTLY_TRAIN_REPORTER %s is not [A-Za-z0-9._-]\n' "$who" >&2; return 1 ;; esac
    l="${NOW:11:5}Z | $who | R4 | $1 | greens in a row: $2 | C=${CSHA:0:10}"   # the clock read once, at entry
    l="$(printf '%s' "$l" | head -c 300)"
    printf '%s\n' "$l" >> "$INBOXF" 2>/dev/null \
        || printf '%s\n' "$l" | sg "$(stat -c %G -- "$INBOXF")" -c "tee -a $INBOXF > /dev/null"   # the file's own group: no name in the repo
    [ "$(tail -n 1 "$INBOXF" 2>/dev/null)" = "$l" ] || { printf 'inbox: read-back mismatch\n' >&2; return 1; }
}
on_exit() {
    local rc=$?
    # once the history row is written the run is recorded: a later failure (a closed stdout) rewrites nothing
    [ -z "$PRINTED$HISTDONE" ] || { [ -z "${DRILL:-}" ] || rm -f -- "${INBOXF:?}"; exit "$rc"; }
    local l="NOT RELEASABLE: nightly-train, $STEP failed (exit $rc) [C=${CSHA:0:10} pin=${PIN:-unpinned}]"
    printf '%s\n' "$l"
    if [ -n "$OUTDIR" ] && [ -n "$DAY" ] && mkdir -p "$OUTDIR/$DAY" 2>/dev/null; then
        printf '%s\n' "$l" > "$OUTDIR/$DAY/line"
        [ -f "$OUTDIR/history.tsv" ] || printf 'run_id\tcreated_at\tbranch\tevent\tconclusion\tattempt\n' > "$OUTDIR/history.tsv"
        printf 'nt-%s\t%s\tmain\t%s\tfailure\t%s\n' "${NOW//[-:]/}" "$NOW" "${GITHUB_EVENT_NAME:-timer}" "${GITHUB_RUN_ATTEMPT:-1}" >> "$OUTDIR/history.tsv"
    fi
    inbox_line "$l" "not_measured"
    [ -z "${DRILL:-}" ] || rm -f -- "${INBOXF:?}"
    exit 2
}
run_train() {
    local from="$1" raw line g concl budget pin_t pin_g pin_r hrow fresh=""
    trap on_exit EXIT
    DAY="${NOW%%T*}"   # before any step that can fail, so every failure leaves its line and its history row
    step no-token
    no_token || exit 1
    step pin
    # the timer passes --pinned: then PIN and SHA256SUMS must both be there, so deleting them cannot skip the check
    if [ -n "$PINNED" ] || [ -f "$HERE/PIN" ]; then
        [ -f "$HERE/PIN" ] && [ -f "$HERE/SHA256SUMS" ] || { PIN="missing"; exit 1; }
        awk '$2 == "PIN" { f = 1 } END { exit !f }' "$HERE/SHA256SUMS" || { PIN="unhashed"; exit 1; }   # SHA256SUMS must cover PIN too
        pin_t="$(awk '$1 == "train" { print substr($2, 1, 10) }' "$HERE/PIN")"
        pin_g="$(awk '$1 == "greens" { print substr($2, 1, 10) }' "$HERE/PIN")"
        pin_r="$(awk '$1 == "redage" { print substr($2, 1, 10) }' "$HERE/PIN")"
        PIN="$pin_t.$pin_g.$pin_r"
        # what runs must be what was pinned: an edited bundle refuses (the trap line names the step)
        (cd "$HERE" && sha256sum --quiet -c SHA256SUMS) > /dev/null 2>&1 || { PIN="$PIN!modified"; exit 1; }
    else PIN="unpinned"; fi
    # line 1 of a pinned run names the bundle it runs, and the digest of its sums: what ran, not what was meant to
    [ "$PIN" = unpinned ] || printf 'bundle=%s sums=%s\n' "$HERE" "$(sha256sum < "$HERE/SHA256SUMS" | cut -c 1-12)" || :
    step tools
    for t in jq awk sort date; do command -v "$t" > /dev/null || exit 1; done
    [ -n "$from" ] || command -v gh > /dev/null || exit 1
    raw="$OUTDIR/$DAY/raw"
    step outdir
    mkdir -p "$raw" || exit 1
    step read
    if [ -n "$from" ]; then
        for f in C read runs.tsv attempts.tsv wfstate.tsv tree night fresh ${INRUN:+inrun.run inrun.jobs.tsv}; do [ "$from/$f" -ef "$raw/$f" ] || cp "$from/$f" "$raw/$f" 2>/dev/null || : > "$raw/$f"; done
        # with --commit a replay judges only a read of that commit; with --in-run it re-reads the run's jobs from the copied files
        if [ "$(cat "$raw/read" 2>/dev/null)" = ok ] && commit_ok "$raw" && [ -n "$INRUN" ]; then inrun_rows "$raw" || :; fi
    else fetch "$raw" "$OUTDIR/cache"; fi
    CSHA="$(cat "$raw/C" 2>/dev/null)"
    # a pinned run is judged by the judge on main: a pin behind main on any of its three scripts is RED (stale-pin)
    if [ "$PIN" != unpinned ]; then
        step fresh
        [ -n "$from" ] || fresh_read "$raw" "$OUTDIR/cache" "$HERE/PIN"
        fresh="$(fresh_state "$raw")"
    fi
    step judge
    decide "$LANES" "$raw" "$NOW" || exit 1
    step rank
    [ -s "$raw/line" ] || exit 1
    cp "$raw/reds.tsv" "$OUTDIR/$DAY/reds.tsv" || exit 1
    step greens
    line="$(cat "$raw/line") [C=${CSHA:0:10} pin=$PIN]"
    # a stale or unread pin replaces the lanes' line, never joins it: the lanes' line stays in the bundle as "# judged"
    [ -z "$fresh" ] || line="NOT RELEASABLE: nightly-train, $fresh [C=${CSHA:0:10} pin=$PIN]"
    case "$line" in "RELEASABLE "*) concl=success ;; "NOT RELEASABLE: nightly-train, stale-pin ("*) concl=failure ;; *) if awk -F '\t' '$2 == "verdict" && $3 == "red" { f = 1 } END { exit !f }' "$raw/lanes.tsv"; then concl=failure; else concl=neutral; fi ;; esac
    # tonight's row goes into a copy first: history.tsv gets exactly one row per run, written after everything but stdout
    if [ -f "$OUTDIR/history.tsv" ]; then cp "$OUTDIR/history.tsv" "$raw/history.next" || exit 1
    else printf 'run_id\tcreated_at\tbranch\tevent\tconclusion\tattempt\n' > "$raw/history.next" || exit 1; fi
    hrow="$(printf 'nt-%s\t%s\tmain\t%s\t%s\t%s' "${NOW//[-:]/}" "$NOW" "${GITHUB_EVENT_NAME:-timer}" "$concl" "${GITHUB_RUN_ATTEMPT:-1}")"
    printf '%s\n' "$hrow" >> "$raw/history.next" || exit 1
    g="$(greens "$raw/history.next" "$DAY")"
    step bundle
    budget="$(awk -F '\t' -v C="$CSHA" '$6 == C && $9 != "" { if (s == "" || $9 < s) s = $9; if ($10 > e) e = $10 } END { print s "\t" e }' "$raw/lanes.tsv")"
    {
        printf 'lane\tkind\tstate\tproducer\trun_id\trun_head\tconclusion\tattempt\tstarted\tended\treason\thours_lost\n'
        awk -F '\t' -v OFS='\t' 'FILENAME == ARGV[1] { H[$1] = $2; next } { print $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, (($1 in H) ? H[$1] : "-") }' "$raw/hours.tsv" "$raw/lanes.tsv"
        printf '# C\t%s\n# tree\t%s\n# read\t%s\n# command\t%s\n# pin\ttrain=%s greens=%s redage=%s\n' "$CSHA" "$(cat "$raw/tree")" "$(cat "$raw/read")" "$PROG ${ARGS_SEEN:-}" "${pin_t:-unpinned}" "${pin_g:-}" "${pin_r:-}"
        printf '# budget\tfirst start %s, last end %s, %s (6 h budget; info only, not in the verdict)\n' "${budget%%	*}" "${budget##*	}" "$(span "${budget%%	*}" "${budget##*	}")"
        printf '# github calls\t%s\n# greens in a row\t%s\n# as of\t%s\n' "$CALLS" "$g" "$NOW"
        [ -z "$INRUN" ] || printf '# in-run\t%s\n' "$INRUN"
        if [ "$PIN" != unpinned ]; then
            printf '# judged\t%s\n# bundle\t%s\n' "$(cat "$raw/line")" "$HERE"
            awk -F '\t' '{ print "# fresh\t" $1 "\tpin=" $2 "\tmain=" $3 "\t" $4 }' "$raw/fresh" 2>/dev/null
        fi
        # the read C, and where it came from: the night's scheduled run (id, created, head), or --commit
        printf '# read C\t%s\t%s\n' "${CSHA:-none}" "$(if [ -n "$COMMIT" ]; then printf -- '--commit'; elif [ -s "$raw/night" ]; then printf 'night %s run %s' "$NIGHT_WF" "$(tr '\t' ' ' < "$raw/night")"; else printf 'no night read'; fi)"
    } > "$OUTDIR/$DAY/bundle.tsv" || exit 1
    step print
    printf '%s\n' "$line" > "$OUTDIR/$DAY/line" || exit 1
    step history
    [ -f "$OUTDIR/history.tsv" ] || printf 'run_id\tcreated_at\tbranch\tevent\tconclusion\tattempt\n' > "$OUTDIR/history.tsv" || exit 1
    printf '%s\n' "$hrow" >> "$OUTDIR/history.tsv" || exit 1
    HISTDONE=1
    printf '%s\n' "$line" || exit 1; PRINTED=1
    inbox_line "$line" "$g" || exit 1
    [ -z "$EXIT_VERDICT" ] || verdict_rc "$line" || exit 1
    exit 0
}
span() {   # span START END -> XhYYm, or not_measured; parsed by awk (step_table.sh secs()), no clock read
    awk -v a="$1" -v b="$2" '
        function days(y, m, d,    era, yoe, doy, doe, mp) {
            y -= (m <= 2); era = int(y / 400); yoe = y - era * 400; mp = (m + 9) % 12
            doy = int((153 * mp + 2) / 5) + d - 1; doe = yoe * 365 + int(yoe / 4) - int(yoe / 100) + doy
            return era * 146097 + doe - 719468
        }
        function secs(s) { return days(substr(s, 1, 4) + 0, substr(s, 6, 2) + 0, substr(s, 9, 2) + 0) * 86400 + substr(s, 12, 2) * 3600 + substr(s, 15, 2) * 60 + substr(s, 18, 2) }
        function ok(s) { return s ~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z$/ }
        BEGIN {
            if (!ok(a) || !ok(b)) { printf "not_measured"; exit }
            d = secs(b) - secs(a)
            printf "%dh%02dm", int(d / 3600), int((d % 3600) / 60)
        }'
}
# ---------------------------------------------------------------- install (the pinned bundle and the user timer) ----
install_timer() {
    local home="" out="" inbox="" t="" g="" r="" dir unitdir p o v sb pr
    while [ $# -gt 0 ]; do
        case "$1" in
            --home) home="${2:-}"; shift 2 ;; --out) out="${2:-}"; shift 2 ;; --inbox) inbox="${2:-}"; shift 2 ;;
            --train) t="${2:-}"; shift 2 ;; --greens) g="${2:-}"; shift 2 ;; --redage) r="${2:-}"; shift 2 ;;
            *) caller_error "--install: unknown argument $1" ;;
        esac
    done
    [ -n "$home" ] && [ -n "$out" ] && [ -n "$t" ] && [ -n "$g" ] && [ -n "$r" ] || caller_error "--install needs --home --out --train --greens --redage"
    case "$home$out$inbox" in *[[:space:]%\\\"\']*) caller_error "--install: paths may not hold spaces, quotes, % or backslashes" ;; esac
    t="$(git rev-parse --verify --quiet "$t^{commit}")" || caller_error "--train: not a commit"
    g="$(git rev-parse --verify --quiet "$g^{commit}")" || caller_error "--greens: not a commit"
    r="$(git rev-parse --verify --quiet "$r^{commit}")" || caller_error "--redage: not a commit"
    [ -n "$(git branch -r --contains "$t" 2>/dev/null)" ] || caller_error "--train $t is not on any remote branch: push it first"
    [ -n "$(git branch -r --contains "$g" 2>/dev/null)" ] || caller_error "--greens $g is not on any remote branch"
    [ -n "$(git branch -r --contains "$r" 2>/dev/null)" ] || caller_error "--redage $r is not on any remote branch"
    command -v gh > /dev/null && command -v jq > /dev/null || caller_error "gh and jq must be on PATH: the unit PATH is built from them"
    [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" = yes ] || caller_error "Linger is not yes: a user timer does not fire while logged out; nothing installed"
    dir="$(realpath -m -s -- "$home/b-${t:0:10}-${g:0:10}-${r:0:10}")" || caller_error "--home: cannot canonicalise"
    out="$(realpath -m -s -- "$out")" || caller_error "--out: cannot canonicalise"
    mkdir -p "$dir" "$dir/cargo" "$out" || caller_error "cannot create $dir or $out"   # cargo: an empty CARGO_HOME for the unit
    chmod u+w "$dir"/*.sh 2>/dev/null   # a reinstall of the same pin overwrites the read-only copies
    git show "$t:scripts/release/nightly_train.sh" > "$dir/nightly_train.sh" || caller_error "no nightly_train.sh at $t"
    git show "$g:scripts/release/nightly_greens.sh" > "$dir/nightly_greens.sh" || caller_error "no nightly_greens.sh at $g"
    git show "$r:scripts/release/red_age.sh" > "$dir/red_age.sh" || caller_error "no red_age.sh at $r"
    printf 'train %s\ngreens %s\nredage %s\n' "$t" "$g" "$r" > "$dir/PIN"
    chmod 0555 "$dir"/*.sh
    (cd "$dir" && sha256sum nightly_train.sh nightly_greens.sh red_age.sh PIN > SHA256SUMS) || caller_error "cannot write SHA256SUMS"
    # the self-test runs under the unit's own PATH: a tool the timer resolves differently (jq 1.6) must fail here
    p="$(dirname "$(command -v gh)"):$(dirname "$(command -v jq)"):/usr/local/bin:/usr/bin:/bin"
    PATH="$p" bash "$dir/nightly_train.sh" --self-test > "$dir/self-test.out" 2>&1 || { tail -n 5 "$dir/self-test.out"; caller_error "the pinned self-test is RED; nothing installed"; }
    tail -n 1 "$dir/self-test.out"
    # the unit's sandbox, one list for the unit file and the probe: a user namespace (a --user manager cannot mount
    #   without one), an empty read-only tmpfs over ~/.cargo, and an empty CARGO_HOME of its own
    sb=(PrivateUsers=yes "TemporaryFileSystem=$HOME/.cargo:ro" "Environment=CARGO_HOME=$dir/cargo")
    pr=(); for v in "${sb[@]}"; do pr+=(-p "$v"); done
    # the planted row that runs inside that sandbox: it must find no token, or nothing is installed
    o="$(systemd-run --user --wait --pipe --quiet --collect "${pr[@]}" /bin/bash "$dir/nightly_train.sh" --probe-no-token 2>&1)" \
        || caller_error "the unit sandbox does not hide every registry token ($o); nothing installed"
    printf 'sandbox probe: %s; without the sandbox: %s\n' "$o" "$(bash "$dir/nightly_train.sh" --probe-no-token 2>&1)"
    unitdir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$unitdir" || caller_error "cannot create $unitdir"
    {
        printf '[Unit]\nDescription=aprender nightly evidence train (BLD-002 R4)\n\n[Service]\nType=oneshot\nNice=10\nTimeoutStartSec=900\n'
        printf '%s\n' "${sb[@]}"
        printf 'Environment=OUT=%s\nEnvironment=INBOX=%s\nEnvironment=PATH=%s\nExecStart=/bin/bash %s/nightly_train.sh --pinned\n' "$out" "$inbox" "$p" "$dir"
    } > "$unitdir/$UNIT.service"
    printf '[Unit]\nDescription=aprender nightly evidence train, daily 04:45 UTC\n\n[Timer]\nOnCalendar=*-*-* 04:45:00 UTC\nPersistent=true\nUnit=%s.service\n\n[Install]\nWantedBy=timers.target\n' "$UNIT" > "$unitdir/$UNIT.timer"
    systemctl --user daemon-reload || caller_error "daemon-reload failed"
    systemctl --user enable --now "$UNIT.timer" > /dev/null 2>&1 || caller_error "enable --now $UNIT.timer failed"
    printf 'installed %s/%s.{service,timer} -> %s\n' "$unitdir" "$UNIT" "$dir"
    systemctl --user list-timers "$UNIT.timer" --no-pager | head -n 2
    loginctl show-user "$(id -un)" -p Linger 2>/dev/null
}
# producer_gaps LANES REPO REV -> one line per registered lane whose producer workflow is not a file of REV's tree in
#   REPO; a lane whose producer is '-' or empty names none. No line: every lane has a producer on REV (#5080).
producer_gaps() {
    local ln wf
    while IFS=';' read -r ln _ _ wf _; do
        [ -n "$ln" ] || continue
        case "$wf" in
            "" | -) printf '%s: no producer workflow\n' "$ln" ;;
            *) git -C "$2" cat-file -e "$3:$wf" 2> /dev/null || printf '%s: producer %s is not on %s\n' "$ln" "$wf" "${3:0:10}" ;;
        esac
    done < <(printf '%s\n' "$1")
}
# producers_report LANES DIR -> the producer gaps of LANES on the commit checked out at DIR (#5080): 'commit C',
#   'gaps=N', then one line per gap; rc 1 while any gap, or when DIR is in no git work tree. Existence only: a
#   workflow file on the commit, never that it ran or when. --producers runs it on the real table as its own check,
#   outside --self-test, so the fixture case table and its mutants stay green and measurable while it is red.
#   It reads the commit checked out (the job's checkout), not the night's C, on purpose: a producer that is on the
#   checkout but not on C cannot pass the lane anyway -- that lane has no run on C and the verdict reads it not_measured.
producers_report() {
    local top rev o
    top="$(git -C "$2" rev-parse --show-toplevel 2> /dev/null)" && rev="$(git -C "$top" rev-parse --verify --quiet HEAD)" \
        || { echo "not in a git work tree: no commit to read the producers from"; return 1; }
    o="$(producer_gaps "$1" "$top" "$rev")"
    printf 'commit %s\ngaps=%s\n' "$rev" "$(printf '%s\n' "$o" | awk 'NF { n++ } END { print n + 0 }')"
    [ -z "$o" ] || printf '%s\n' "$o"
    [ -z "$o" ]
}
# ---------------------------------------------------------------- the case table ----------------------------------
ST_LANES='v-a;verdict;check A;.github/workflows/a.yml;^(schedule|workflow_dispatch)$;^job-a$
v-b;verdict;check B;.github/workflows/b.yml;^(schedule|workflow_dispatch)$;
v-c;verdict;check C;.github/workflows/c.yml;^push$;^(gate|test)$;2
i-d;info;check D;.github/workflows/d.yml;^(schedule|workflow_dispatch)$;'
ST_C="$(printf 'a%.0s' $(seq 40))"
ST_X="$(printf 'b%.0s' $(seq 40))"
# fixture DIR -> every lane green on C, attempt 1
fixture() {
    mkdir -p "$1"
    printf '%s\n' "$ST_C" > "$1/C"; printf 'ok\n' > "$1/read"; printf '%s\n' "$(printf 'c%.0s' $(seq 40))" > "$1/tree"
    {
        printf 'wf\t.github/workflows/a.yml\t101\tschedule\tmain\t%s\t2026-10-04T01:00:00Z\tCOMPLETED\tSUCCESS\tjob-a\tCOMPLETED\tSUCCESS\t2026-10-04T01:01:00Z\t2026-10-04T01:30:00Z\t1\n' "$ST_C"
        printf 'wf\t.github/workflows/a.yml\t101\tschedule\tmain\t%s\t2026-10-04T01:00:00Z\tCOMPLETED\tSUCCESS\tother\tCOMPLETED\tFAILURE\t2026-10-04T01:01:00Z\t2026-10-04T01:02:00Z\t1\n' "$ST_C"
        printf 'wf\t.github/workflows/b.yml\t201\tschedule\tmain\t%s\t2026-10-04T02:00:00Z\tCOMPLETED\tSUCCESS\tx\tCOMPLETED\tSUCCESS\t2026-10-04T02:01:00Z\t2026-10-04T02:40:00Z\t1\n' "$ST_C"
        printf 'rollup\t.github/workflows/c.yml\t301\tpush\tmain\t%s\t2026-10-03T03:00:00Z\tCOMPLETED\tSUCCESS\tgate\tCOMPLETED\tSUCCESS\t2026-10-03T03:01:00Z\t2026-10-03T04:00:00Z\t1\n' "$ST_C"
        printf 'rollup\t.github/workflows/c.yml\t301\tpush\tmain\t%s\t2026-10-03T03:00:00Z\tCOMPLETED\tSUCCESS\ttest\tCOMPLETED\tSUCCESS\t2026-10-03T03:01:00Z\t2026-10-03T04:30:00Z\t1\n' "$ST_C"
        printf 'wf\t.github/workflows/d.yml\t401\tschedule\tmain\t%s\t2026-10-04T03:00:00Z\tCOMPLETED\tSUCCESS\td\tCOMPLETED\tSUCCESS\t2026-10-04T03:01:00Z\t2026-10-04T03:20:00Z\t1\n' "$ST_C"
    } > "$1/runs.tsv"
    printf '101\t1\n201\t1\n301\t1\n' > "$1/attempts.tsv"
    printf '%s\t%s\t%s\tfresh\n' nightly_train.sh "$ST_C" "$ST_C" nightly_greens.sh "$ST_C" "$ST_C" red_age.sh "$ST_C" "$ST_C" > "$1/fresh"
}
# st_decide DIR -> the line, the lanes and the reds, as one text
st_decide() { decide "$ST_LANES" "$1" 2026-10-04T06:00:00Z; cat "$1/line" "$1/lanes.tsv" "$1/reds.tsv"; }
self_test() {
    local tmp pass=0 fail=0 d o rc v
    tmp="$(mktemp -d)" || exit 3
    # the rows run an unpinned copy: --install runs this self-test from inside the bundle, where the PIN beside the
    #   script would make every unpinned row a pinned run (bundle= line, stale-pin read) and nothing would install
    mkdir -p "$tmp/self" && cp "$SCRIPT_PATH" "$tmp/self/" && SCRIPT_PATH="$tmp/self/${SCRIPT_PATH##*/}" || exit 3
    cp "$HERE/red_age.sh" "$HERE/nightly_greens.sh" "$tmp/self/" 2>/dev/null
    export INBOX="$tmp/inbox.md"   # whatever INBOX the caller set: a self-test never writes a real inbox
    # and no registry token: the rows run the train, which refuses to start where one is reachable
    export CARGO_HOME="$tmp/cargo" HOME="$tmp/home"; mkdir -p "$CARGO_HOME" "$HOME"; unset CARGO_REGISTRY_TOKEN
    while read -r v; do unset "$v"; done < <(env | awk -F "=" '$1 ~ /^CARGO_REGISTRIES_[A-Za-z0-9_]+_TOKEN$/ { print $1 }')
    # row NAME EXPECT-RC NEEDLE FORBID -- CMD...
    row() {
        local name="$1" expect="$2" needle="$3" forbid="$4"; shift 5
        # under --mutants one broken row is the kill: the rest of the table is skipped (it cannot turn the run green)
        if [ "$fail" -gt 0 ] && [ -n "${NT_MUTANT_RUN:-}" ]; then return 0; fi
        o="$("$@" 2>&1)"; rc=$?
        if [ "$rc" != "$expect" ]; then printf '  BROKE %-44s expected exit %s got %s\n%s\n' "$name" "$expect" "$rc" "$o"; fail=$((fail + 1)); return 0; fi
        case "$o" in *"$needle"*) ;; *) printf '  BROKE %-44s never said: %s\n%s\n' "$name" "$needle" "$o"; fail=$((fail + 1)); return 0 ;; esac
        if [ -n "$forbid" ]; then case "$o" in *"$forbid"*) printf '  BROKE %-44s said: %s\n' "$name" "$forbid"; fail=$((fail + 1)); return 0 ;; esac; fi
        printf '  ok    %-44s exit=%s\n' "$name" "$rc"; pass=$((pass + 1))
    }
    d="$tmp/green"; fixture "$d"
    row all_verdict_lanes_green_is_releasable 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_decide "$d"
    d="$tmp/removed"; fixture "$d"; sed -i '/\t201\t/d' "$d/runs.tsv"
    row one_lane_removed_names_it 0 "NOT RELEASABLE: v-b, not_measured" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/other"; fixture "$d"; sed -i "/\t101\t/s/$ST_C/$ST_X/" "$d/runs.tsv"
    row run_on_another_commit_is_not_measured 0 "newest run 101 on bbbbbbbbbb" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/running"; fixture "$d"; sed -i '/\t101\t/s/\tCOMPLETED\tSUCCESS\tjob-a/\tIN_PROGRESS\t\tjob-a/' "$d/runs.tsv"
    row run_in_progress_is_not_measured 0 "in progress: run 101 is in_progress" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/retry"; fixture "$d"; sed -i 's/^101\t1$/101\t2/' "$d/attempts.tsv"
    row green_at_attempt_2_is_not_green 0 "NOT RELEASABLE: v-a, 101" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/noread"; fixture "$d"; printf 'failed: core remaining 12 under 1000\n' > "$d/read"
    row failed_read_is_not_measured 0 "NOT RELEASABLE: v-a, not_measured (+2 more)" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/noatt"; fixture "$d"; sed -i 's/^201\t1$/201\t?/' "$d/attempts.tsv"
    row unread_attempt_is_not_measured 0 "attempt not read" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/info"; fixture "$d"; sed -i '/\t401\t/s/\tCOMPLETED\tSUCCESS\t2026-10-04T03:01/\tCOMPLETED\tFAILURE\t2026-10-04T03:01/' "$d/runs.tsv"
    row info_lane_red_leaves_the_verdict 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_decide "$d"
    st_cimain() { decide "$(grep '^ci-main;' <<<"$LANES")" "$1" 2026-10-04T06:00:00Z; cat "$1/line" "$1/lanes.tsv"; }
    ci_rows() { printf 'rollup\t.github/workflows/ci.yml\t%s\t%s\tmain\t%s\t2026-10-04T01:00:00Z\tCOMPLETED\tSUCCESS\t%s\tCOMPLETED\tSUCCESS\t2026-10-04T01:01:00Z\t2026-10-04T02:00:00Z\t1\n' "$1" "$2" "$ST_C" 'ci / gate' "$1" "$2" "$ST_C" workspace-test; }
    d="$tmp/quick"; fixture "$d"; ci_rows 501 push > "$d/runs.tsv"; printf '501\t1\n' > "$d/attempts.tsv"
    row ci_main_push_run_alone_is_quick_only 0 "quick run only: run 501" "RELEASABLE H=" -- st_cimain "$d"
    d="$tmp/fullrun"; fixture "$d"; { ci_rows 502 schedule; ci_rows 501 push; } > "$d/runs.tsv"; printf '502\t1\n501\t1\n' > "$d/attempts.tsv"
    row ci_main_reads_the_full_run 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_cimain "$d"
    st_push() { d="$tmp/push$1$3"; fixture "$d"; { ci_rows 502 schedule; ci_rows 501 push | sed "$2"; } > "$d/runs.tsv"; printf '502\t1\n501\t%s\n' "$1" > "$d/attempts.tsv"; st_cimain "$d"; }
    row ci_main_a_red_push_run_beside_a_green_full_run_refuses 0 "NOT RELEASABLE: ci-main, 501" "RELEASABLE H=" -- st_push 1 's/SUCCESS/FAILURE/g' red
    row ci_main_a_retried_push_run_refuses 0 "NOT RELEASABLE: ci-main, 501" "RELEASABLE H=" -- st_push 2 '' retried
    row ci_main_a_push_run_still_running_holds 0 "NOT RELEASABLE: ci-main, not_measured" "RELEASABLE H=" -- st_push 1 's/COMPLETED/IN_PROGRESS/' running
    row ci_main_asks_for_the_green_push_runs_attempt 0 "501" "" -- evaluate "$(grep '^ci-main;' <<<"$LANES")" "$tmp/push2retried" cand
    row ci_main_a_full_run_alone_is_not_measured 0 "NOT RELEASABLE: ci-main, not_measured" "RELEASABLE H=" -- st_push 1 '1,$d' alone
    row ci_main_a_push_run_with_no_job_is_not_measured 0 "NOT RELEASABLE: ci-main, not_measured" "RELEASABLE H=" -- st_push 1 '2d;s/ci \/ gate\tCOMPLETED\tSUCCESS/\t\t/' nojob
    row ci_main_a_push_run_cancelled_after_its_start_is_not_measured 0 "NOT RELEASABLE: ci-main, not_measured" "RELEASABLE H=" -- st_push 1 's/SUCCESS/CANCELLED/g' cancelled
    row ci_main_a_cancelled_push_run_with_a_failed_job_is_red 0 "NOT RELEASABLE: ci-main, 501" "RELEASABLE H=" -- st_push 1 '1s/SUCCESS/CANCELLED/g;2s/SUCCESS/CANCELLED/;2s/SUCCESS/FAILURE/' half
    d="$tmp/other"; fixture "$d"; { ci_rows 502 schedule; ci_rows 501 push | sed 's/SUCCESS/FAILURE/g'; ci_rows 503 push | sed "s/$ST_C/$ST_X/g;s/T01:00:00Z/T02:00:00Z/"; } > "$d/runs.tsv"; printf '502\t1\n501\t1\n503\t1\n' > "$d/attempts.tsv"
    row ci_main_another_commits_push_run_is_not_counted 0 "NOT RELEASABLE: ci-main, 501" "RELEASABLE H=" -- st_cimain "$d"
    d="$tmp/two"; fixture "$d"; { ci_rows 502 schedule; ci_rows 500 push | sed 's/T01:00:00Z/T00:30:00Z/'; ci_rows 501 push | sed 's/SUCCESS/FAILURE/g'; } > "$d/runs.tsv"; printf '502\t1\n500\t1\n501\t1\n' > "$d/attempts.tsv"
    row ci_main_the_newest_push_run_decides 0 "NOT RELEASABLE: ci-main, 501" "RELEASABLE H=" -- st_cimain "$d"
    row ci_main_a_cut_push_answer_is_not_measured 0 "NOT RELEASABLE: ci-main, not_measured" "RELEASABLE H=" -- st_push 1 '2s/workspace-test\tCOMPLETED\tSUCCESS/#truncated\tCOMPLETED\tTRUNCATED/' cut
    # LAB (#5147): a lane moved off the verdict votes like info -- its red is a ticket, never NOT RELEASABLE
    st_lab() { decide "${ST_LANES/i-d;info;/i-d;lab;}" "$1" 2026-10-04T06:00:00Z; cat "$1/line"; grep "^i-d" "$1/lanes.tsv" | cut -f1-3; }
    d="$tmp/lab"; fixture "$d"; sed -i '/\t401\t/s/\tCOMPLETED\tSUCCESS\t2026-10-04T03:01/\tCOMPLETED\tFAILURE\t2026-10-04T03:01/' "$d/runs.tsv"
    row lab_lane_red_leaves_the_verdict 0 "$(printf 'RELEASABLE H=%s\ni-d\tlab\tred' "$ST_C")" "NOT RELEASABLE" -- st_lab "$d"
    d="$tmp/rank"; fixture "$d"
    sed -i -e '/\t101\t/s/2026-10-04T01:00:00Z/2026-10-02T01:00:00Z/' -e '/\t101\t/s/\tSUCCESS\tjob-a\tCOMPLETED\tSUCCESS/\tFAILURE\tjob-a\tCOMPLETED\tFAILURE/' \
        -e '/\t201\t/s/\tCOMPLETED\tSUCCESS\tx\tCOMPLETED\tSUCCESS/\tCOMPLETED\tFAILURE\tx\tCOMPLETED\tFAILURE/' "$d/runs.tsv"
    printf 'wf\t.github/workflows/a.yml\t100\tschedule\tmain\t%s\t2026-10-01T01:00:00Z\tCOMPLETED\tSUCCESS\tjob-a\tCOMPLETED\tSUCCESS\t\t\t1\n' "$ST_X" >> "$d/runs.tsv"
    printf 'wf\t.github/workflows/b.yml\t200\tschedule\tmain\t%s\t2026-10-03T01:00:00Z\tCOMPLETED\tSUCCESS\tx\tCOMPLETED\tSUCCESS\t\t\t1\n' "$ST_X" >> "$d/runs.tsv"
    row reds_ranked_by_hours_lost 0 "$(printf '1\tv-a\tverdict\tred\t53.00\t101')" "" -- st_decide "$d"
    row the_line_names_the_longest_red 0 "NOT RELEASABLE: v-a, 101 (+1 more)" "" -- cat "$d/line"
    printf 'run_id\tcreated_at\tbranch\tevent\tconclusion\tattempt\n' > "$tmp/hist"
    printf 'n%s\t2026-%s\tmain\tschedule\t%s\t1\n' 1 09-30T04:45:00Z success 2 10-01T04:45:00Z failure 3 10-02T04:45:00Z success 4 10-03T04:45:00Z success >> "$tmp/hist"
    printf 't5\t2026-10-04T04:45:00Z\tmain\ttimer\tsuccess\t1\n' >> "$tmp/hist"
    st_greens_in_a_row_by_nightly_greens() { printf "greens=%s\n" "$(greens "$tmp/hist" 2026-10-04)"; }
    row greens_in_a_row_by_nightly_greens 0 "greens=2" "" -- st_greens_in_a_row_by_nightly_greens
    printf 'run_id\tcreated_at\tbranch\tevent\tconclusion\tattempt\nt1\t2026-10-03T04:45:00Z\tmain\ttimer\tsuccess\t1\n' > "$tmp/thist"
    st_timer_runs_never_count_toward_b1() { printf "greens=%s\n" "$(greens "$tmp/thist" 2026-10-04)"; }
    row timer_runs_never_count_toward_b1 0 "greens=0" "" -- st_timer_runs_never_count_toward_b1
    d="$tmp/trap"; fixture "$d"
    row failure_part_way_prints_the_trap_line 2 "NOT RELEASABLE: nightly-train, judge (planted fault) failed" "RELEASABLE H=" -- \
        env NIGHTLY_TRAIN_FAULT=judge bash "$SCRIPT_PATH" --from "$d" --out "$tmp/out" --now 2026-10-04T06:00:00Z
    row the_trap_line_is_recorded 0 "NOT RELEASABLE: nightly-train, judge" "" -- cat "$tmp/out/2026-10-04/line"
    st_verdict_lanes_are_release_day_checks() { printf "verdict=%s;lab=%s;coverage=%s\n" "$(printf "%s\n" "$LANES" | awk -F ";" "\$2 == \"verdict\" { printf \"%s%s\", s, \$1; s = \" \" }")" "$(printf "%s\n" "$LANES" | awk -F ";" "\$2 == \"lab\" { printf \"%s%s\", s, \$1; s = \" \" }")" "$(printf "%s\n" "$LANES" | awk -F ";" "\$1 == \"coverage\" { print \$2 }")"; }
    row verdict_lanes_are_release_day_checks 0 "verdict=ci-main deep-doctests deep-nodefault deep-examples deep-bins-build models milestone cleanroom-gpu preflight;lab=deep-bins-smoke readiness cleanroom-cpu assets publish-dryrun edge;coverage=info" "" -- \
        st_verdict_lanes_are_release_day_checks
    st_norm() {
        printf '{"workflows":[{"node_id":"WA","path":".github/workflows/a.yml"},{"node_id":"WC","path":".github/workflows/c.yml"}]}\n' > "$tmp/wf.json"
        printf '%s' '{"data":{"repository":{"defaultBranchRef":{"name":"main","target":{"oid":"'"$ST_C"'","tree":{"oid":"t"},"statusCheckRollup":{"contexts":{"nodes":[{},{"name":"gate","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"workflowRun":{"databaseId":301,"event":"push","createdAt":"c","workflow":{"id":"WC"}}}}]}}}}},"w0":{"id":"WA","runs":{"nodes":[{"databaseId":101,"createdAt":"c1","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"nodes":[{"name":"job-a","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s1","completedAt":"e1"},{"name":"job-a","status":"COMPLETED","conclusion":"FAILURE","startedAt":"s0","completedAt":"e0"}]}}}]}}}}' > "$tmp/gql.json"
        normalize "$tmp/gql.json" "$tmp/wf.json"
    }
    row normalize_maps_runs_jobs_and_the_rollup 0 "$(printf 'rollup\t.github/workflows/c.yml\t301\tpush\tmain\t%s\tc\tCOMPLETED\tSUCCESS\tgate' "$ST_C")" "" -- st_norm
    row normalize_counts_a_rerun_job 0 "$(printf 'job-a\tCOMPLETED\tSUCCESS\ts1\te1\t2')" "" -- st_norm
    row gql_query_names_every_producer 0 'w1: node(id: "WC")' "" -- gql_query "$(printf '%s\n' "$ST_LANES" | awk -F ';' '$4 ~ /[ac][.]yml$/')" "$tmp/wf.json"
    row gql_query_refuses_a_missing_producer 5 "" "query" -- gql_query "$ST_LANES" "$tmp/wf.json"
    d="$tmp/voidnew"; fixture "$d"
    printf 'wf\t.github/workflows/a.yml\t102\tschedule\tmain\t%s\t2026-10-04T05:00:00Z\tCOMPLETED\tCANCELLED\tjob-a\tCOMPLETED\tCANCELLED\t\t\t1\n' "$ST_C" >> "$d/runs.tsv"
    row a_void_newer_run_falls_to_the_older_green 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_decide "$d"
    d="$tmp/need"; fixture "$d"; sed -i '/\t301\t/{/\ttest\t/d}' "$d/runs.tsv"
    row a_missing_required_job_is_not_measured 0 "1 of 2 required job(s) present" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/cut"; fixture "$d"
    printf 'wf\t.github/workflows/a.yml\t101\tschedule\tmain\t%s\t2026-10-04T01:00:00Z\tCOMPLETED\tSUCCESS\t#truncated\tCOMPLETED\tTRUNCATED\t\t\t1\n' "$ST_C" >> "$d/runs.tsv"
    row a_cut_job_list_is_not_measured 0 "its job list was cut" "RELEASABLE H=" -- st_decide "$d"
    st_cut() {
        printf '%s' '{"data":{"repository":{"defaultBranchRef":{"name":"main","target":{"oid":"'"$ST_C"'","tree":{"oid":"t"},"statusCheckRollup":{"contexts":{"pageInfo":{"hasNextPage":false},"nodes":[]}}}}},"w0":{"id":"WA","runs":{"nodes":[{"databaseId":101,"createdAt":"c1","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":true},"nodes":[{"name":"job-a","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}}]}}}}' > "$tmp/cut.json"
        normalize "$tmp/cut.json" "$tmp/wf.json"
    }
    row normalize_marks_a_cut_job_list 0 "$(printf '#truncated\tCOMPLETED\tTRUNCATED')" "" -- st_cut
    # the assets row reads the rehearsal's first job too: its verify job is skipped when that job fails, and a night
    #   of only skipped jobs is void, so a failed rehearsal would fall to an older green run on C (#5080 seat 2)
    st_assets_row() {
        local w=.github/workflows/nightly.yml t="Rehearsal tag, and the rehearsal is still the release's build" v="The rehearsal built every asset the release owes"
        printf '%s\n' "$ST_C" > "$d/C"; printf 'ok\n' > "$d/read"
        {
            printf 'wf\t%s\t501\tschedule\tmain\t%s\t2026-10-04T00:37:00Z\tCOMPLETED\tSUCCESS\t%s\tCOMPLETED\tSUCCESS\t2026-10-04T00:38:00Z\t2026-10-04T00:40:00Z\t1\n' "$w" "$ST_C" "$t"
            printf 'wf\t%s\t501\tschedule\tmain\t%s\t2026-10-04T00:37:00Z\tCOMPLETED\tSUCCESS\t%s\tCOMPLETED\tSUCCESS\t2026-10-04T02:00:00Z\t2026-10-04T02:05:00Z\t1\n' "$w" "$ST_C" "$v"
            printf 'wf\t%s\t502\tschedule\tmain\t%s\t2026-10-05T00:37:00Z\tCOMPLETED\tFAILURE\t%s\tCOMPLETED\tFAILURE\t2026-10-05T00:38:00Z\t2026-10-05T00:40:00Z\t1\n' "$w" "$ST_C" "$t"
            printf 'wf\t%s\t502\tschedule\tmain\t%s\t2026-10-05T00:37:00Z\tCOMPLETED\tFAILURE\t%s\tCOMPLETED\tSKIPPED\t\t\t1\n' "$w" "$ST_C" "$v"
        } > "$d/runs.tsv"
        printf '501\t1\n502\t1\n' > "$d/attempts.tsv"
        decide "$(printf '%s\n' "$LANES" | awk -F ';' '$1 == "assets"')" "$d" 2026-10-05T06:00:00Z; cat "$d/line" "$d/lanes.tsv"
    }
    d="$tmp/assets"; mkdir -p "$d"
    row a_failed_rehearsal_tag_job_is_red_not_older_green 0 "$(printf 'assets\tlab\tred')" "RELEASABLE H=" -- st_assets_row
    d="$tmp/noprod"; fixture "$d"
    st_a_lane_without_a_producer_is_not_measured() { decide "$ST_LANES
v-e;verdict;check E;-;-;-" "$d" 2026-10-04T06:00:00Z; cat "$d/line" "$d/lanes.tsv"; }
    row a_lane_without_a_producer_is_not_measured 0 "$(printf 'v-e\tverdict\tnot_measured')" "RELEASABLE H=" -- \
        st_a_lane_without_a_producer_is_not_measured
    # a registered lane with no producer on the judged commit can never be green: the table refuses it (#5080)
    st_gaps() { local o; o="$(producer_gaps "$1" "$2" "$3")"; printf 'gaps=%s\n%s\n' "$(printf '%s\n' "$o" | awk 'NF { n++ } END { print n + 0 }')" "$o"; [ -z "$o" ]; }
    d="$tmp/prod"; git init -q "$d" && mkdir -p "$d/.github/workflows" && touch "$d/.github/workflows/"{a,b,c,d}.yml \
        && git -C "$d" add .github && v="$(git -C "$d" write-tree)" && git -C "$d" rm -q --cached .github/workflows/b.yml \
        && o="$(git -C "$d" write-tree)" || { printf '  BROKE %-44s could not build the producer fixture tree\n' producer_fixture; fail=$((fail + 1)); }
    row every_producer_on_the_commit_is_no_gap 0 "gaps=0" "" -- st_gaps "$ST_LANES" "$d" "$v"
    row a_row_with_no_producer_is_refused 1 "v-e: no producer workflow" "gaps=0" -- st_gaps "$ST_LANES
v-e;verdict;check E;-;-;-" "$d" "$v"
    row a_row_with_an_empty_producer_is_refused 1 "v-e: no producer workflow" "gaps=0" -- st_gaps "$ST_LANES
v-e;verdict;check E;;;" "$d" "$v"
    row a_producer_missing_from_the_commit_is_refused 1 "v-b: producer .github/workflows/b.yml is not on ${o:0:10}" "gaps=0" -- \
        st_gaps "$ST_LANES" "$d" "$o"
    # producers_report (--producers): a fixture commit; the real table is its own check, never a case-table row (#5080)
    d="$tmp/prodc"; git init -q "$d" && mkdir -p "$d/.github/workflows" && touch "$d/.github/workflows/"{a,c,d}.yml \
        && git -C "$d" add .github && git -C "$d" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null commit -q -m f \
        || { printf '  BROKE %-44s could not build the producer fixture commit\n' producer_commit; fail=$((fail + 1)); }
    st_lanes_acd() { printf '%s\n' "$ST_LANES" | awk -F';' '$4 != ".github/workflows/b.yml"'; }
    row producers_report_no_gap_on_the_commit 0 "gaps=0" "not on" -- producers_report "$(st_lanes_acd)" "$d/.github"
    row producers_report_refuses_a_file_not_on_the_commit 1 "v-b: producer .github/workflows/b.yml is not on" "gaps=0" -- \
        producers_report "$ST_LANES" "$d"
    row producers_report_refuses_no_producer 1 "gaps=1" "gaps=0" -- producers_report "$(st_lanes_acd)
v-e;verdict;check E;-;-;-" "$d"
    row producers_report_refuses_no_work_tree 1 "not in a git work tree" "gaps=" -- \
        env GIT_CEILING_DIRECTORIES="$tmp" bash -c 'cd "$1" && bash "$2" --producers' _ "$tmp" "$SCRIPT_PATH"
    d="$tmp/green1"; fixture "$d"
    st_stdout_is_exactly_one_line() { bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o1" --now 2026-10-04T06:00:00Z | awk "END { print \"lines=\" NR }"; }
    row stdout_is_exactly_one_line 0 "lines=1" "" -- \
        st_stdout_is_exactly_one_line
    st_a_fault_after_judging_leaves_one_history_row() { NIGHTLY_TRAIN_FAULT=history bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o3" --now 2026-10-04T06:00:00Z > /dev/null; awk -F "\t" "NR > 1 { n++; if (\$5 == \"failure\") f++ } END { print \"rows=\" n+0, \"failure=\" f+0 }" "$tmp/o3/history.tsv"; }
    row a_fault_after_judging_leaves_one_history_row 0 "rows=1 failure=1" "" -- \
        st_a_fault_after_judging_leaves_one_history_row
    st_a_fault_after_history_adds_no_second_row() { NIGHTLY_TRAIN_FAULT=inbox bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o4" --inbox "$tmp/ib4" --now 2026-10-04T06:00:00Z > /dev/null; awk -F "\t" "NR > 1 { n++; if (\$5 == \"failure\") f++ } END { print \"rows=\" n+0, \"failure=\" f+0 }" "$tmp/o4/history.tsv"; }
    row a_fault_after_history_adds_no_second_row 0 "rows=1 failure=0" "" -- \
        st_a_fault_after_history_adds_no_second_row
    st_a_closed_stdout_adds_no_second_row() { bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o5" --now 2026-10-04T06:00:00Z >&- 2> /dev/null; awk -F "\t" "NR > 1 { n++; if (\$5 == \"failure\") f++ } END { print \"rows=\" n+0, \"failure=\" f+0 }" "$tmp/o5/history.tsv"; }
    row a_closed_stdout_adds_no_second_row 0 "rows=1 failure=0" "" -- \
        st_a_closed_stdout_adds_no_second_row
    st_a_self_test_writes_only_its_own_inbox() { case "$INBOX" in "$tmp"/*) echo sandbox ;; *) echo "INBOX is $INBOX" ;; esac; }
    row a_self_test_writes_only_its_own_inbox 0 "sandbox" "" -- \
        st_a_self_test_writes_only_its_own_inbox
    st_a_planted_fault_never_writes_the_named_inbox() { INBOX="$tmp/c6.md" NIGHTLY_TRAIN_FAULT=bundle bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o6" --now 2026-10-04T06:00:00Z > /dev/null; NIGHTLY_TRAIN_FAULT=bundle bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o7" --inbox "$tmp/c7.md" --now 2026-10-04T06:00:00Z > /dev/null; printf "caller=%s lines=%s\n" "$(cat "$tmp/c6.md" "$tmp/c7.md" 2>/dev/null | wc -l)" "$(cat "$tmp/o6"/*/line "$tmp/o7"/*/line | grep -c "planted fault")"; }
    row a_planted_fault_never_writes_the_named_inbox 0 "caller=0 lines=2" "" -- \
        st_a_planted_fault_never_writes_the_named_inbox
    d="$tmp/legs"; fixture "$d"
    printf 'wf\t.github/workflows/a.yml\t101\tschedule\tmain\t%s\t2026-10-04T01:00:00Z\tCOMPLETED\tSUCCESS\tjob-a\tCOMPLETED\tFAILURE\t2026-10-04T01:00:30Z\t2026-10-04T01:20:00Z\t2\n' "$ST_C" >> "$d/runs.tsv"
    row a_failed_parallel_leg_of_the_same_name_is_red 0 "NOT RELEASABLE: v-a, 101" "RELEASABLE H=" -- st_decide "$d"
    d="$tmp/infoatt"; fixture "$d"
    row an_info_lane_attempt_is_marked_inferred 0 "$(printf 'i-d\tinfo\tgreen\t.github/workflows/d.yml \t401\t%s\tsuccess\t1?' "$ST_C")" "" -- st_decide "$d"
    st_rcut() {
        printf '%s' '{"data":{"repository":{"defaultBranchRef":{"name":"main","target":{"oid":"'"$ST_C"'","tree":{"oid":"t"},"statusCheckRollup":{"contexts":{"pageInfo":{"hasNextPage":true},"nodes":[{"name":"gate","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"workflowRun":{"databaseId":301,"event":"push","createdAt":"c","workflow":{"id":"WC"}}}}]}}}}}}}' > "$tmp/rcut.json"
        normalize "$tmp/rcut.json" "$tmp/wf.json"
    }
    row normalize_marks_a_cut_rollup 0 "$(printf 'rollup\t.github/workflows/c.yml\t301\tpush\tmain\t%s\tc\tCOMPLETED\tSUCCESS\t#truncated\tCOMPLETED\tTRUNCATED' "$ST_C")" "" -- st_rcut
    st_nr() { printf '{"id":%s,"event":"%s","head_branch":"%s","created_at":"%s","status":"%s","head_sha":"%s"}' "$@"; }
    st_night() { local f="$tmp/night-$1.json"; shift; printf '{"workflow_runs":[%s]}\n' "$(IFS=,; echo "$*")" > "$f"; }
    st_night ok "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night dispatch "$(st_nr 905 workflow_dispatch main 2026-10-04T05:00:00Z completed "$ST_X")"
    st_night push "$(st_nr 906 push main 2026-10-04T05:00:00Z completed "$ST_X")"
    st_night dbranch "$(st_nr 907 workflow_dispatch release/x 2026-10-04T05:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night running "$(st_nr 901 schedule main 2026-10-04T05:00:00Z in_progress "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night stale "$(st_nr 800 schedule main 2026-10-03T05:59:59Z completed "$ST_C")"
    st_night future "$(st_nr 902 schedule main 2026-10-04T07:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night branch "$(st_nr 903 schedule release/x 2026-10-04T05:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night nosha "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "")"
    st_night solo "$(st_nr 901 schedule main 2026-10-04T05:00:00Z in_progress "$ST_X")"
    st_night preflight "$(st_nr 901 schedule main 2026-10-04T05:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night preflight_solo "$(st_nr 901 schedule main 2026-10-04T05:00:00Z completed "$ST_X")"
    st_night rehearsal "$(st_nr 901 schedule main 2026-10-04T05:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night cutjobs "$(st_nr 901 schedule main 2026-10-04T05:00:00Z completed "$ST_X")" "$(st_nr 900 schedule main 2026-10-04T04:00:00Z completed "$ST_C")"
    st_night zero "$(st_nr 901 schedule main 2026-10-04T05:00:00Z completed "$ST_C")"
    printf '{"800":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"900":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"901":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"902":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"903":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"905":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"906":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]},"907":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]}}\n' > "$tmp/night-jobs-ok.json"
    printf '{"901":{"total_count":4,"jobs":[{"name":"preflight-scope","status":"completed","conclusion":"success"},{"name":"nightly-preflight","status":"completed","conclusion":"success"},{"name":"gate","status":"completed","conclusion":"skipped"},{"name":"deep-doctests","status":"completed","conclusion":"skipped"}]},"900":{"total_count":2,"jobs":[{"name":"gate","status":"completed","conclusion":"success"},{"name":"deep-doctests","status":"completed","conclusion":"skipped"}]}}\n' > "$tmp/night-jobs-preflight.json"
    printf '{"901":{"total_count":2,"jobs":[{"name":"preflight-scope","status":"completed","conclusion":"success"},{"name":"gate","status":"completed","conclusion":"skipped"}]},"900":{"total_count":2,"jobs":[{"name":"gate","status":"completed","conclusion":"skipped"},{"name":"deep-doctests","status":"completed","conclusion":"success"}]}}\n' > "$tmp/night-jobs-verdict.json"
    printf '{"901":{"total_count":2,"jobs":[{"name":"pick","status":"completed","conclusion":"success"},{"name":"models","status":"completed","conclusion":"success"}]},"900":{"total_count":1,"jobs":[{"name":"deep-doctests","status":"completed","conclusion":"success"}]}}\n' > "$tmp/night-jobs-rehearsal.json"
    printf '{"901":{"total_count":3,"jobs":[{"name":"Rehearsal tag, and the rehearsal is still the release'"'"'s build","status":"completed","conclusion":"success"},{"name":"pv x86_64-unknown-linux-gnu on yoga","status":"completed","conclusion":"success"},{"name":"gate","status":"completed","conclusion":"skipped"}]},"900":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]}}\n' > "$tmp/night-jobs-assets.json"
    printf '{"901":{"total_count":2,"jobs":[{"name":"models-evidence","status":"in_progress","conclusion":null},{"name":"gate","status":"completed","conclusion":"skipped"}]}}\n' > "$tmp/night-jobs-upstream.json"
    printf '{"901":{"total_count":100,"jobs":[{"name":"preflight-scope","status":"completed","conclusion":"success"}]}}\n' > "$tmp/night-jobs-cut.json"
    printf '{"901":{"total_count":0,"jobs":[]}}\n' > "$tmp/night-jobs-zero.json"
    printf 'not json\n' > "$tmp/night-garbage.json"
    # fetch against a stub gh: the refusals happen before any real call could be made
    mkdir -p "$tmp/bin"
    cat > "$tmp/bin/gh" <<'GH'
#!/bin/bash
case "$*" in
  *rate_limit*) echo "${STUB_LIM-5000} ${STUB_REM:-5000}" ;;
  *nightly.yml/runs*) cat "$STUB_NIGHT" ;;
  *actions/workflows*) printf "HTTP/2.0 200 OK\r\netag: \"e1\"\r\n\r\n"; cat "$STUB_WF" ;;
  *actions/runs/*/jobs*)
    id="${*%/*}"; id="${id##*runs/}"; id="${id%%/*}"
    if [ "${STUB_NJOBS_FAIL:-}" = "$id" ]; then exit 1; fi
    if [ -n "${STUB_NJOBS:-}" ]; then jq -c --arg id "$id" '.[$id] // {total_count:1,jobs:[{name:"gate",status:"completed",conclusion:"success"}]}' "$STUB_NJOBS"
    else echo '{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success"}]}'; fi ;;
  *graphql*) echo '{"errors":[{"message":"stub"}]}' ;;
  *) echo 1 ;;
esac
GH
    chmod +x "$tmp/bin/gh"
    printf '{"workflows":[%s]}\n' '{"node_id":"WA","path":".github/workflows/a.yml"},{"node_id":"WB","path":".github/workflows/b.yml"},{"node_id":"WC","path":".github/workflows/c.yml"},{"node_id":"WD","path":".github/workflows/d.yml"}' > "$tmp/wfall.json"
    st_fetch() {
        local f; f="$(realpath -m -s -- "$tmp/f$1")"
        mkdir -p "$f"
        PATH="$tmp/bin:$PATH" STUB_WF="$tmp/wfall.json" STUB_NIGHT="${STUB_NIGHT:-$tmp/night-ok.json}" NOW=2026-10-04T06:00:00Z LANES="${STUB_LANES:-$ST_LANES}" fetch "$f" "$f/cache"
        cat "$f/read"
    }
    st_fetch_refuses_under_the_rate_floor() { STUB_REM=999 st_fetch 1; }
    row fetch_refuses_under_the_rate_floor 0 "failed: core remaining 999 under 1000" "" -- st_fetch_refuses_under_the_rate_floor
    st_a_job_token_under_a_fifth_refuses() { STUB_LIM=1000 STUB_REM=199 st_fetch 4; }
    row a_job_token_under_a_fifth_refuses 0 "failed: core remaining 199 under 200" "" -- st_a_job_token_under_a_fifth_refuses
    st_a_job_token_at_a_fifth_reads() { CALLS=0; STUB_LIM=1000 STUB_REM=200 st_fetch 5; }
    row a_job_token_at_a_fifth_reads 0 "failed: GraphQL errors" "under" -- st_a_job_token_at_a_fifth_reads
    st_an_unreadable_limit_refuses() { STUB_LIM= STUB_REM=5000 st_fetch 6; }
    row an_unreadable_limit_refuses 0 "failed: rate_limit unreadable" "" -- st_an_unreadable_limit_refuses
    st_fetch_refuses_past_the_call_budget() { MAX_CALLS=0; st_fetch 2; }
    row fetch_refuses_past_the_call_budget 0 "failed: call budget" "" -- st_fetch_refuses_past_the_call_budget
    st_fetch_refuses_a_graphql_error() { CALLS=0; st_fetch 3; }
    row fetch_refuses_a_graphql_error 0 "failed: GraphQL errors" "" -- st_fetch_refuses_a_graphql_error
    # B1: C is the head of the night's SCHEDULED nightly.yml run, never main's head at read time
    # st_pick NAME [SELF [JOBS]] -> night_pick of fixture NAME, as run SELF (GITHUB_RUN_ID of the reading run; empty outside CI)
    st_pick() { GITHUB_RUN_ID="${2:-}" NIGHT_WF=nightly.yml night_pick "$tmp/night-$1.json" 2026-10-04T06:00:00Z "${3:-$tmp/night-jobs-ok.json}"; }
    # every lane whose producer runs at night takes its dispatched run on main too: one rule, schedule|workflow_dispatch
    st_lane_events() { printf '%s\n' "$LANES" | awk -F ';' '$5 == "^schedule$" { n++; print $1 } END { printf "schedule-only=%d\n", n }'; }
    row every_night_lane_takes_a_dispatched_run 0 "schedule-only=0" "" -- st_lane_events
    row night_pick_takes_the_scheduled_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "none" -- st_pick ok
    row night_pick_takes_a_dispatched_run 0 "$(printf '905\t2026-10-04T05:00:00Z\t%s' "$ST_X")" "none" -- st_pick dispatch
    row night_pick_never_counts_a_push 0 "none	no scheduled or dispatched nightly.yml run on main by" "$ST_X" -- st_pick push
    row night_pick_never_counts_a_dispatch_on_another_branch 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick dbranch
    row night_pick_never_skips_a_running_night 0 "none	the night nightly.yml run 901 is in_progress" "$ST_C" -- st_pick running
    # #8388: the reading run is the newest scheduled run on main and is in_progress; it must not hide the completed night before it
    row night_pick_excludes_the_reading_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "none" -- st_pick running 901
    row night_pick_with_no_older_night_is_none_when_the_reading_run_is_the_only_one 0 "none	no scheduled or dispatched nightly.yml run on main by" "$ST_X" -- st_pick solo 901
    row night_pick_refuses_a_run_24h_old 0 "is 24 h or more before" "$ST_C" -- st_pick stale
    row night_pick_ignores_a_run_after_now 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick future
    row night_pick_ignores_another_branch 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick branch
    row night_pick_refuses_a_run_without_a_sha 0 "has no head sha" "" -- st_pick nosha
    # #8388: a preflight-only completed run (and a release-rehearsal pick run) must be skipped for a run where required night jobs ran
    row night_pick_skips_preflight_only_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick preflight "" "$tmp/night-jobs-preflight.json"
    row night_pick_accepts_verdict_lane_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick preflight "" "$tmp/night-jobs-verdict.json"
    row night_pick_with_preflight_only_is_none 0 "none	no scheduled or dispatched nightly.yml run on main" "$ST_X" -- st_pick preflight_solo "" "$tmp/night-jobs-preflight.json"
    row night_pick_skips_rehearsal_pick_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick rehearsal "" "$tmp/night-jobs-rehearsal.json"
    row night_pick_skips_assets_rehearsal_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_pick preflight "" "$tmp/night-jobs-assets.json"
    row night_pick_keeps_in_progress_upstream_run 0 "none	the night nightly.yml run 901 is in_progress" "$ST_C" -- st_pick running "" "$tmp/night-jobs-upstream.json"
    row night_pick_refuses_cut_jobs_list 0 "none	the jobs of nightly.yml run 901 are cut short" "$ST_X" -- st_pick cutjobs "" "$tmp/night-jobs-cut.json"
    row night_pick_keeps_zero_job_run 0 "$(printf '901\t2026-10-04T05:00:00Z\t%s' "$ST_C")" "none" -- st_pick zero "" "$tmp/night-jobs-zero.json"
    printf '{"900":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success","night":"%s"}]}}\n' "$ST_X" > "$tmp/night-jobs-night.json"
    row night_pick_takes_the_night_commit_over_the_run_head 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_X")" "" -- st_pick ok "" "$tmp/night-jobs-night.json"
    st_fetch_night() { CALLS=0; STUB_NIGHT="$tmp/night-$1.json" st_fetch "n$1"; }
    st_fetch_pick() { CALLS=0; STUB_NIGHT="$tmp/night-$1.json" STUB_NJOBS="${2:-}" st_fetch "p$1" > /dev/null; cat "$tmp/fp$1/night"; }
    row a_push_only_night_fails_the_read 0 "failed: no scheduled or dispatched nightly.yml run on main" "GraphQL" -- st_fetch_night push
    row a_running_night_fails_the_read 0 "failed: the night nightly.yml run 901 is in_progress" "GraphQL" -- st_fetch_night running
    row an_unparsed_night_list_fails_the_read 0 "failed: the nightly.yml run list did not parse" "GraphQL" -- st_fetch_night garbage
    row an_unread_night_list_fails_the_read 0 "failed: the nightly.yml run list" "GraphQL" -- st_fetch_night absent
    row night_head_skips_preflight_only_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_fetch_pick preflight "$tmp/night-jobs-preflight.json"
    st_fetch_pick_assets() { CALLS=0; STUB_LANES="$LANES" STUB_NIGHT="$tmp/night-preflight.json" STUB_NJOBS="$tmp/night-jobs-assets.json" st_fetch "passets" > /dev/null; cat "$tmp/fpassets/night"; }
    row night_head_skips_assets_rehearsal_run 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_fetch_pick_assets
    st_fetch_njfail() { CALLS=0; STUB_NJOBS_FAIL=901 STUB_NIGHT="$tmp/night-preflight.json" st_fetch "njfail"; }
    row night_head_fails_closed_when_jobs_unread 0 "failed: the nightly.yml run 901 jobs" "$ST_C" -- st_fetch_njfail
    cp "$tmp/night-ok.json" "$tmp/night-nstep.json"; cp "$tmp/night-ok.json" "$tmp/night-nskip.json"
    st_step() { printf '{"900":{"total_count":1,"jobs":[{"name":"gate","status":"completed","conclusion":"success","steps":[{"name":"night commit %s","conclusion":"%s"}]}]}}\n' "$ST_X" "$1"; }
    st_step success > "$tmp/night-jobs-step.json"; st_step skipped > "$tmp/night-jobs-skip.json"
    row night_head_reads_the_night_commit_from_its_step 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_X")" "" -- st_fetch_pick nstep "$tmp/night-jobs-step.json"
    row night_head_ignores_a_skipped_night_commit_step 0 "$(printf '900\t2026-10-04T04:00:00Z\t%s' "$ST_C")" "$ST_X" -- st_fetch_pick nskip "$tmp/night-jobs-skip.json"
    # the late-start night: the producers ran on C1, main moved on to C2 before the read. The line judges C1, and a lane whose
    #   only run is on C2 is a setup fault, not_measured, with C2 in its row
    mkdir -p "$tmp/ls/bin"
    st_ls_commit() { printf '{"oid":"%s","tree":{"oid":"t"},"statusCheckRollup":{"contexts":{"pageInfo":{"hasNextPage":false},"nodes":[]}}}' "$1"; }
    st_ls_run() { printf '{"databaseId":%s,"createdAt":"2026-10-04T0%s:00:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"%s"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"%s","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"2026-10-04T0%s:00:30Z","completedAt":"2026-10-04T0%s:20:00Z"}]}}}' "$1" "$2" "$3" "$4" "$2" "$2"; }
    st_ls_runs='"w0":{"id":"WA","runs":{"nodes":['"$(st_ls_run 101 4 "$ST_C" job-a)"']}},"w1":{"id":"WB","runs":{"nodes":['"$(st_ls_run 201 5 "$ST_X" job-b)"']}},"w2":{"id":"WC","runs":{"nodes":[]}},"w3":{"id":"WD","runs":{"nodes":[]}}'
    printf '{"data":{"repository":{"defaultBranchRef":{"name":"main"},"object":%s},%s}}\n' "$(st_ls_commit "$ST_C")" "$st_ls_runs" > "$tmp/ls/c1.json"
    printf '{"data":{"repository":{"defaultBranchRef":{"name":"main","target":%s}},%s}}\n' "$(st_ls_commit "$ST_X")" "$st_ls_runs" > "$tmp/ls/c2.json"
    printf '%s\n' '#!/bin/bash' 'case "$*" in' \
        '  *rate_limit*) echo "5000 5000" ;;' \
        '  *nightly.yml/runs*) cat "$STUB_NIGHT" ;;' \
        '  *actions/workflows*) printf "HTTP/2.0 200 OK\r\netag: \"e1\"\r\n\r\n"; cat "$STUB_WF" ;;' \
        '  *actions/runs/*/jobs*) echo "{\"total_count\":1,\"jobs\":[{\"name\":\"gate\",\"status\":\"completed\",\"conclusion\":\"success\"}]}" ;;' \
        "  *graphql*object\\(oid:*$ST_C*) cat \"\$STUB_LS/c1.json\" ;;" \
        '  *graphql*) cat "$STUB_LS/c2.json" ;;' \
        '  *) echo 1 ;;' 'esac' > "$tmp/ls/bin/gh"; chmod +x "$tmp/ls/bin/gh"
    st_late_start() {
        local f="$tmp/fls"; mkdir -p "$f"; CALLS=0
        PATH="$tmp/ls/bin:$PATH" STUB_WF="$tmp/wfall.json" STUB_NIGHT="$tmp/night-ok.json" STUB_LS="$tmp/ls" NOW=2026-10-04T06:00:00Z LANES="$ST_LANES" fetch "$f" "$f/cache"
        printf 'read=%s C=%s\n' "$(cat "$f/read")" "$(cat "$f/C")"
        decide "$ST_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    st_late_start > "$tmp/ls.out" 2>&1
    row a_late_start_night_judges_the_night_c 0 "read=ok C=$ST_C" "C=$ST_X" -- cat "$tmp/ls.out"
    row a_late_start_night_lane_a_is_green 0 "$(printf 'v-a\tverdict\tgreen\t.github/workflows/a.yml ^job-a$\t101\t%s' "$ST_C")" "" -- cat "$tmp/ls.out"
    row a_lane_only_on_c2_prints_c2_in_its_row 0 "$(printf 'v-b\tverdict\tnot_measured\t.github/workflows/b.yml \tnot_measured\t%s\t' "$ST_X")" "$(printf 'v-b\tverdict\tgreen')" -- cat "$tmp/ls.out"
    row a_lane_only_on_c2_is_a_setup_fault 0 "$(printf '\tsetup fault: run head is not C aaaaaaaaaa; no run on C; newest run 201 on bbbbbbbbbb')" "$(printf 'v-b\tverdict\tgreen')" -- cat "$tmp/ls.out"
    # a disabled producer workflow reads as a stop, not a setup fault (#7283); the state comes from the workflow list the read already holds
    sed 's|"path":".github/workflows/b.yml"|"path":".github/workflows/b.yml","state":"disabled_manually"|' "$tmp/wfall.json" > "$tmp/wfdis.json"
    st_disabled_wf() {
        local f="$tmp/dwf"; mkdir -p "$f"; CALLS=0
        PATH="$tmp/ls/bin:$PATH" STUB_WF="$tmp/wfdis.json" STUB_NIGHT="$tmp/night-ok.json" STUB_LS="$tmp/ls" NOW=2026-10-04T06:00:00Z LANES="$ST_LANES" fetch "$f" "$f/cache"
        decide "$ST_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/lanes.tsv"
    }
    st_disabled_wf > "$tmp/dwf.out" 2>&1
    row a_disabled_producer_is_a_stop_not_a_setup_fault 0 "stopped, not a setup fault: producer workflow is disabled_manually" "setup fault: run head" -- cat "$tmp/dwf.out"
    row a_disabled_producer_row_stays_not_measured 0 "$(printf 'v-b\tverdict\tnot_measured')" "$(printf 'v-b\tverdict\tgreen')" -- cat "$tmp/dwf.out"
    st_late_start_line() {
        bash "$SCRIPT_PATH" --from "$tmp/fls" --out "$tmp/ols" --now 2026-10-04T06:00:00Z > /dev/null
        cat "$tmp/ols/2026-10-04/line"; command grep '^# read C' "$tmp/ols/2026-10-04/bundle.tsv"
    }
    st_late_start_line > "$tmp/lsl.out" 2>&1
    row a_late_start_night_prints_c1_on_the_line 0 "[C=aaaaaaaaaa pin=" "[C=bbbbbbbbbb" -- cat "$tmp/lsl.out"
    row the_receipt_prints_the_read_c_and_its_night 0 "$(printf '# read C\t%s\tnight nightly.yml run 900 2026-10-04T04:00:00Z %s' "$ST_C" "$ST_C")" "" -- cat "$tmp/lsl.out"
    row an_inbox_read_back_mismatch_exits_non_zero 1 "inbox: read-back mismatch" "" -- \
        bash "$SCRIPT_PATH" --from "$d" --out "$tmp/o9" --inbox /dev/null --now 2026-10-04T06:00:00Z
    row a_closed_stdout_keeps_the_real_verdict 0 "NOT RELEASABLE: ci-main, not_measured (+8 more) [C=aaaaaaaaaa pin=" "nightly-train" -- cat "$tmp/o5/2026-10-04/line"
    row a_registry_token_refuses_to_start 2 "NOT RELEASABLE: nightly-train, no-token failed" "RELEASABLE H=" -- \
        env CARGO_REGISTRY_TOKEN=x bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ot1" --now 2026-10-04T06:00:00Z
    row an_empty_named_registry_token_refuses 2 "NOT RELEASABLE: nightly-train, no-token failed" "RELEASABLE H=" -- \
        env CARGO_REGISTRIES_MIRROR_TOKEN= bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ot2" --now 2026-10-04T06:00:00Z
    st_a_credentials_file_refuses() { mkdir -p "$tmp/ch"; : > "$tmp/ch/credentials.toml"; CARGO_HOME="$tmp/ch" bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ot3" --now 2026-10-04T06:00:00Z; }
    row a_credentials_file_refuses 2 "NOT RELEASABLE: nightly-train, no-token failed" "RELEASABLE H=" -- \
        st_a_credentials_file_refuses
    st_exit_verdict_maps_releasable_to_0() { verdict_rc "RELEASABLE H=$ST_C"; a=$?; verdict_rc "NOT RELEASABLE: v-a, 101"; echo "rc=$a rc=$?"; }
    row exit_verdict_maps_releasable_to_0 0 "rc=0 rc=1" "" -- st_exit_verdict_maps_releasable_to_0
    row exit_verdict_not_releasable_exits_1 1 "NOT RELEASABLE: ci-main" "nightly-train" -- \
        bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ov" --exit-verdict --now 2026-10-04T06:00:00Z
    st_a_legacy_config_token_refuses() { mkdir -p "$tmp/cc"; printf "[registry]\ntoken = \"x\"\n" > "$tmp/cc/config.toml"; CARGO_HOME="$tmp/cc" bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ot4" --now 2026-10-04T06:00:00Z; }
    row a_legacy_config_token_refuses 2 "NOT RELEASABLE: nightly-train, no-token failed" "RELEASABLE H=" -- \
        st_a_legacy_config_token_refuses
    st_a_home_credentials_file_refuses_whatever_cargo_home() { mkdir -p "$tmp/hh/.cargo"; : > "$tmp/hh/.cargo/credentials"; HOME="$tmp/hh" bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ot5" --now 2026-10-04T06:00:00Z; }
    row a_home_credentials_file_refuses_whatever_cargo_home 2 "NOT RELEASABLE: nightly-train, no-token failed" "RELEASABLE H=" -- \
        st_a_home_credentials_file_refuses_whatever_cargo_home
    st_a_home_config_token_refuses_whatever_cargo_home() { mkdir -p "$tmp/hc/.cargo"; printf "token=\"x\"\n" > "$tmp/hc/.cargo/config"; HOME="$tmp/hc" bash "$SCRIPT_PATH" --probe-no-token; }
    row a_home_config_token_refuses_whatever_cargo_home 1 "no-token: a token line in the config under $tmp/hc/.cargo" "clear" -- \
        st_a_home_config_token_refuses_whatever_cargo_home
    row the_probe_is_clear_where_no_token_is_reachable 0 "no-token: clear" "" -- bash "$SCRIPT_PATH" --probe-no-token
    d="$tmp/evg"; fixture "$d"
    st_exit_verdict_releasable_run_exits_0() { (LANES="$ST_LANES"; EXIT_VERDICT=1; NOW=2026-10-04T06:00:00Z; OUTDIR="$tmp/oev"; INBOXF=""; run_train "$d"); }
    row exit_verdict_releasable_run_exits_0 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- \
        st_exit_verdict_releasable_run_exits_0
    mkdir -p "$tmp/pb" && cp "$SCRIPT_PATH" "$HERE/red_age.sh" "$HERE/nightly_greens.sh" "$tmp/pb/" 2>/dev/null; chmod u+w "$tmp/pb"/*.sh
    printf 'train %s\ngreens %s\nredage %s\n' "$ST_C" "$ST_C" "$ST_C" > "$tmp/pb/PIN"
    (cd "$tmp/pb" && sha256sum nightly_train.sh nightly_greens.sh red_age.sh PIN > SHA256SUMS) 2>/dev/null
    cp -r "$tmp/pb" "$tmp/pc"; chmod u+w "$tmp/pc"/*; rm -f -- "${tmp:?}/pc/PIN" "${tmp:?}/pc/SHA256SUMS"
    for x in pd pe pf; do cp -r "$tmp/pb" "$tmp/$x"; chmod u+w "$tmp/$x"/*; done
    printf 'train %s\n' "$ST_X" >> "$tmp/pd/PIN"
    (cd "$tmp/pf" && sha256sum nightly_train.sh nightly_greens.sh red_age.sh > SHA256SUMS) 2>/dev/null
    printf '# an edit after pinning\n' >> "$tmp/pb/nightly_train.sh"
    row an_edited_bundle_refuses 2 "NOT RELEASABLE: nightly-train, pin failed" "RELEASABLE H=" -- \
        bash "$tmp/pb/nightly_train.sh" --from "$d" --out "$tmp/o2" --now 2026-10-04T06:00:00Z
    st_an_edited_bundle_leaves_its_line_and_one_row() { awk -F "\t" "NR > 1 { n++; if (\$5 == \"failure\") f++ } END { printf \"rows=%d failure=%d \", n, f }" "$tmp/o2/history.tsv"; grep -o "pin failed" "$tmp/o2/2026-10-04/line"; }
    row an_edited_bundle_leaves_its_line_and_one_row 0 "rows=1 failure=1 pin" "" -- \
        st_an_edited_bundle_leaves_its_line_and_one_row
    row a_pinned_run_of_an_intact_bundle_judges 0 "[C=aaaaaaaaaa pin=aaaaaaaaaa.aaaaaaaaaa.aaaaaaaaaa]" "nightly-train" -- \
        bash "$tmp/pe/nightly_train.sh" --pinned --from "$d" --out "$tmp/oe" --now 2026-10-04T06:00:00Z
    row a_pinned_run_without_pin_refuses 2 "NOT RELEASABLE: nightly-train, pin failed" "RELEASABLE H=" -- \
        bash "$tmp/pc/nightly_train.sh" --pinned --from "$d" --out "$tmp/oc" --now 2026-10-04T06:00:00Z
    row an_edited_pin_refuses 2 "NOT RELEASABLE: nightly-train, pin failed" "RELEASABLE H=" -- \
        bash "$tmp/pd/nightly_train.sh" --pinned --from "$d" --out "$tmp/od" --now 2026-10-04T06:00:00Z
    row sums_that_omit_pin_refuse 2 "NOT RELEASABLE: nightly-train, pin failed" "RELEASABLE H=" -- \
        bash "$tmp/pf/nightly_train.sh" --pinned --from "$d" --out "$tmp/of" --now 2026-10-04T06:00:00Z
    # ---- stale-pin (A3 #2): a pinned run is judged by the judge on main. The replay rows read RAW/fresh; the read rows
    #      run fresh_read against a stub gh (no network).
    st_first_line() { bash "$tmp/pe/nightly_train.sh" --pinned --from "$d" --out "$tmp/og" --now 2026-10-04T06:00:00Z > "$tmp/og.out"; head -n 1 "$tmp/og.out"; }
    row a_pinned_run_names_its_bundle_on_line_1 0 "bundle=$tmp/pe sums=" "NOT RELEASABLE" -- st_first_line
    for x in stale unread empty; do cp -r "$d" "$tmp/fr-$x"; done
    printf 'nightly_train.sh\t%s\t%s\tstale\n' "$ST_C" "$ST_X" > "$tmp/fr-stale/fresh"
    sed -i "2s/\tfresh\$/\tunread: commits HTTP 502/" "$tmp/fr-unread/fresh"
    : > "$tmp/fr-empty/fresh"
    row a_pin_behind_main_is_red 0 "NOT RELEASABLE: nightly-train, stale-pin (pin=aaaaaaaaaa main=bbbbbbbbbb nightly_train.sh) [C=" "RELEASABLE H=" -- \
        bash "$tmp/pe/nightly_train.sh" --pinned --from "$tmp/fr-stale" --out "$tmp/os" --now 2026-10-04T06:00:00Z
    st_a_stale_pin_is_a_failure_and_keeps_the_judged_line() { awk -F "\t" "NR > 1 { print \"concl=\" \$5 }" "$tmp/os/history.tsv"; grep -c "^# judged	NOT RELEASABLE: ci-main, not_measured" "$tmp/os/2026-10-04/bundle.tsv"; }
    row a_stale_pin_is_a_failure_and_keeps_the_judged_line 0 "$(printf 'concl=failure\n1')" "" -- st_a_stale_pin_is_a_failure_and_keeps_the_judged_line
    row an_unread_pin_is_not_measured 0 "stale-pin not_measured (nightly_greens.sh unread: commits HTTP 502)" "RELEASABLE H=" -- \
        bash "$tmp/pe/nightly_train.sh" --pinned --from "$tmp/fr-unread" --out "$tmp/ou" --now 2026-10-04T06:00:00Z
    row no_freshness_read_is_not_measured 0 "stale-pin not_measured (no freshness read)" "RELEASABLE H=" -- \
        bash "$tmp/pe/nightly_train.sh" --pinned --from "$tmp/fr-empty" --out "$tmp/oy" --now 2026-10-04T06:00:00Z
    row an_unpinned_run_reads_no_freshness 0 "NOT RELEASABLE: ci-main, not_measured (+8 more) [C=aaaaaaaaaa pin=unpinned]" "stale-pin" -- \
        bash "$SCRIPT_PATH" --from "$tmp/fr-stale" --out "$tmp/oz" --now 2026-10-04T06:00:00Z
    mkdir -p "$tmp/fb"
    printf '%s\n' '#!/bin/bash' 'case "$*" in' \
        '  *rate_limit*) echo "5000 ${STUB_REM:-5000}" ;;' \
        '  *commits\?*) printf "HTTP/2.0 %s X\r\netag: \"f1\"\r\n\r\n" "${STUB_HTTP:-200}"; printf "[{\"sha\":\"%s\"}]\n" "$STUB_MAIN" ;;' \
        '  *compare/*) echo "$STUB_CMP"; echo "$*" >> "$STUB_LOG" ;;' \
        '  *) exit 1 ;;' 'esac' > "$tmp/fb/gh"; chmod +x "$tmp/fb/gh"
    printf 'train %s\ngreens %s\nredage %s\n' "$ST_C" "$ST_C" "$ST_C" > "$tmp/fb/PIN"
    st_fresh() {   # st_fresh NAME MAIN CMP [HTTP] -> fresh_state, the rows, and the compare count
        local f="$tmp/fq-$1"; mkdir -p "$f"; : > "$f/log"; CALLS=0; MAX_CALLS=0
        PATH="$tmp/fb:$PATH" STUB_MAIN="$2" STUB_CMP="$3" STUB_HTTP="${4:-200}" STUB_LOG="$f/log" fresh_read "$f" "$f/cache" "$tmp/fb/PIN"
        printf 'state=[%s]\n' "$(fresh_state "$f")"; cat "$f/fresh"; printf 'compares=%s calls=%s\n' "$(wc -l < "$f/log")" "$CALLS"
    }
    row fresh_read_equal_pin_is_fresh_without_a_compare 0 "$(printf 'state=[]\nnightly_train.sh\t%s\t%s\tfresh' "$ST_C" "$ST_C")" "compares=1" -- st_fresh eq "$ST_C" ""
    row fresh_read_main_behind_the_pin_is_fresh 0 "state=[]" "stale" -- st_fresh ahead "$ST_X" ahead
    row fresh_read_pin_behind_main_is_stale 0 "state=[stale-pin (pin=aaaaaaaaaa main=bbbbbbbbbb nightly_train.sh)]" "" -- st_fresh behind "$ST_X" behind
    row fresh_read_a_diverged_pin_is_stale 0 "state=[stale-pin (pin=aaaaaaaaaa" "" -- st_fresh diverged "$ST_X" diverged
    row fresh_read_a_failed_compare_is_not_measured 0 "state=[stale-pin not_measured (nightly_train.sh unread: compare failed)]" "" -- st_fresh nocmp "$ST_X" ""
    row fresh_read_a_failed_commits_read_is_not_measured 0 "state=[stale-pin not_measured (nightly_train.sh unread: commits HTTP 502)]" "" -- st_fresh http "$ST_X" behind 502
    st_fresh_floor() { STUB_REM=999 st_fresh floor "$ST_X" behind; }
    row fresh_read_under_the_rate_floor_is_not_measured 0 "unread: core remaining 999 under 1000" "fresh" -- st_fresh_floor
    st_fresh_cached() { st_fresh cached "$ST_X" behind > /dev/null; mv "$tmp/fq-cached" "$tmp/fq-c2"; mkdir -p "$tmp/fq-cached"; cp -r "$tmp/fq-c2/cache" "$tmp/fq-cached/"; st_fresh cached "$ST_X" ahead; }
    row fresh_read_a_cached_pair_reads_no_compare 0 "compares=0" "state=[]" -- st_fresh_cached
    # ---- --commit C and --in-run RUN (B1 Q1, Q3): C by oid, and the rehearsal's own lane jobs, each on C only where it
    #      asserted C. Against a stub gh (no network); the replay rows read a jobs TSV fixture.
    ST_IR_LANES='v-a;verdict;check A;.github/workflows/a.yml;^(schedule|workflow_dispatch)$;^job-a$
l-gpu;verdict;check G;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^cleanroom-gpu$
l-dry;verdict;check P;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^publish-dryrun$
l-mod;verdict;check M;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^models$'
    mkdir -p "$tmp/ir/bin"
    printf '%s\n' '#!/bin/bash' 'q=""; n=""; for a in "$@"; do [ -z "$n" ] || q="$a"; n=""; [ "$a" != --jq ] || n=1; done' 'case "$*" in' \
        '  *rate_limit*) echo "5000 5000" ;;' \
        '  *actions/workflows*) printf "HTTP/2.0 200 OK\r\netag: \"e1\"\r\n\r\n"; cat "$STUB_WF" ;;' \
        '  *graphql*) cat "$STUB_GQL" ;;' \
        '  *actions/runs/7001/attempts/*) jq -r "$q" "$STUB_JOBS" ;;' \
        '  *actions/runs/900/jobs*) [ -n "${STUB_LJOBS:-}" ] || exit 1; echo "$*" >> "$STUB_LJOBS.log"; jq -r "$q" "$STUB_LJOBS" ;;' \
        '  *actions/runs/940/jobs*) [ -n "${STUB_DJOBS:-}" ] || exit 1; jq -r "$q" "$STUB_DJOBS" ;;' \
        '  *actions/runs/901/jobs*) case "${STUB_NJOBS:-}" in "") echo 1 ;; fail) exit 1 ;; *) jq -r "$q" "$STUB_NJOBS" ;; esac ;;' \
        '  *actions/runs/950/jobs*) [ -n "${STUB_MJOBS:-}" ] || exit 1; jq -r "$q" "$STUB_MJOBS" ;;' \
        '  *"actions/runs/7001 "*) jq -r "$q" "$STUB_RUN" ;;' \
        '  *) echo 1 ;;' 'esac' > "$tmp/ir/bin/gh"; chmod +x "$tmp/ir/bin/gh"
    if [ "$INRUN_WF" = "$INRUN_MODELS_WF" ]; then
        printf '{"workflows":[{"node_id":"WA","path":".github/workflows/a.yml"},{"node_id":"WL","path":"%s"}]}\n' "$INRUN_WF" > "$tmp/ir/wf.json"
    else
        printf '{"workflows":[{"node_id":"WA","path":".github/workflows/a.yml"},{"node_id":"WL","path":"%s"},{"node_id":"WM","path":"%s"}]}\n' "$INRUN_WF" "$INRUN_MODELS_WF" > "$tmp/ir/wf.json"
    fi
    # ir_gql OID -> the GraphQL reply: OID by oid; a.yml green on C; INRUN_WF's own scheduled run 900 and INRUN_MODELS_WF's
    #   own scheduled run 950, each green on C, which --in-run must not read
    ir_gql() {
        printf '%s' '{"data":{"repository":{"defaultBranchRef":{"name":"main"},"object":{"oid":"'"$1"'","tree":{"oid":"t"},"statusCheckRollup":null}},'
        printf '%s' '"w0":{"id":"WA","runs":{"nodes":[{"databaseId":101,"createdAt":"2026-10-04T01:00:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"job-a","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}}]}},'
        if [ "$INRUN_WF" = "$INRUN_MODELS_WF" ]; then
            printf '%s\n' '"w1":{"id":"WL","runs":{"nodes":[{"databaseId":900,"createdAt":"2026-10-04T02:00:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"cleanroom-gpu","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"},{"name":"publish-dryrun","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}},{"databaseId":950,"createdAt":"2026-10-04T01:30:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"models","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}}]}}}}'
        else
            printf '%s\n' '"w1":{"id":"WL","runs":{"nodes":[{"databaseId":900,"createdAt":"2026-10-03T23:17:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"cleanroom-gpu","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"},{"name":"publish-dryrun","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}}]}},'
            printf '%s\n' '"w2":{"id":"WM","runs":{"nodes":[{"databaseId":950,"createdAt":"2026-10-04T01:30:00Z","event":"schedule","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"commit":{"oid":"'"$ST_C"'"},"checkRuns":{"pageInfo":{"hasNextPage":false},"nodes":[{"name":"models","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]}}}]}}}}'
        fi
    }
    ir_gql "$ST_C" > "$tmp/ir/gql.json"; ir_gql "$ST_X" > "$tmp/ir/gqlx.json"
    # ir_job NAME STATUS CONCLUSION-JSON [ASSERTED-SHA ASSERT-CONCLUSION [RELAYED-SHA RELAY-CONCLUSION]] -> one REST job
    ir_job() {
        local s=""; [ -z "${4:-}" ] || s="$(printf ',{"name":"Assert HEAD is %s","conclusion":"%s"}' "$4" "$5")"
        [ -z "${6:-}" ] || s="$s$(printf ',{"name":"Relayed the models-crux bundle of %s","conclusion":"%s"}' "$6" "$7")"
        printf '{"name":"%s","status":"%s","conclusion":%s,"started_at":"2026-10-04T05:30:00Z","completed_at":"2026-10-04T05:40:00Z","steps":[{"name":"Set up job","conclusion":"success"}%s]}' "$1" "$2" "$3" "$s"
    }
    # ir_case NAME EVENT ATTEMPT ID PATH TOTAL JOB... -> tmp/ir/NAME/{run,jobs}.json (the run's head is the caller's, X)
    #   TOTAL "=" is the number of JOBs given, so a fixture cannot read as a cut job list by a miscount; only the cut case names more
    ir_case() {
        local d="$tmp/ir/$1" ev="$2" at="$3" id="$4" pa="$5" tot="$6"; shift 6; mkdir -p "$d"
        [ "$tot" != "=" ] || tot=$#
        printf '{"id":%s,"event":"%s","head_branch":"main","run_attempt":%s,"created_at":"2026-10-04T05:20:00Z","head_sha":"%s","path":"%s"}\n' "$id" "$ev" "$at" "$ST_X" "$pa" > "$d/run.json"
        printf '{"total_count":%s,"jobs":[%s]}\n' "$tot" "$(IFS=,; printf '%s' "$*")" > "$d/jobs.json"
    }
    # st_ir NAME [GQL] -> fetch with --commit C --in-run 7001, then judge ST_IR_LANES: the read and the calls, the line, the lanes
    st_ir() {
        local f="$tmp/ir/$1"
        COMMIT="$ST_C"; INRUN=7001; CALLS=0
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="${2:-$tmp/ir/gql.json}" STUB_RUN="$f/run.json" STUB_JOBS="$f/jobs.json" \
            LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        printf 'read=%s calls=%s\n' "$(cat "$f/read")" "$CALLS"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    IRP="$INRUN_FROM@refs/heads/main"
    J_PICK="$(ir_job pick completed '"success"')"
    J_CASE="$(ir_job 'lanes / case table (release_lanes.sh --self-test, --mutants)' completed '"success"')"
    J_MGPU="$(ir_job 'lanes / measure: cleanroom-gpu' completed '"success"')"
    J_GPU="$(ir_job 'lanes / cleanroom-gpu' completed '"success"' "$ST_C" success)"
    J_DRY="$(ir_job 'lanes / publish-dryrun' completed '"success"' "$ST_C" success)"
    J_SELF="$(ir_job rehearse in_progress null "$ST_C" success)"
    J_MOD="$(ir_job models completed '"success"' "$ST_C" success "$ST_C" success)"
    ir_case base schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_asserted_lane_jobs_vote_on_c 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_ir base
    row inrun_a_lane_row_is_the_run_on_c 0 "$(printf 'l-gpu\tverdict\tgreen\t%s ^cleanroom-gpu$\t7001\t%s\tsuccess\t1' "$INRUN_WF" "$ST_C")" "" -- st_ir base
    row inrun_reads_the_runs_attempt_once 0 "read=ok calls=7" "" -- st_ir base
    st_ir_budget() { MAX_CALLS=4; st_ir base; }
    row inrun_adds_its_two_calls_to_the_budget 0 "RELEASABLE H=$ST_C" "attempt not read" -- st_ir_budget
    ir_case red schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$(ir_job 'lanes / cleanroom-gpu' completed '"failure"' "$ST_C" success)" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_failed_lane_job_is_red 0 "NOT RELEASABLE: l-gpu, 7001" "RELEASABLE H=" -- st_ir red
    row inrun_a_failed_lane_job_fails_the_run 0 "$(printf 'l-gpu\tverdict\tred\t%s ^cleanroom-gpu$\t7001\t%s\tfailure' "$INRUN_WF" "$ST_C")" "" -- st_ir red
    ir_case skip schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$(ir_job 'lanes / cleanroom-gpu' completed '"skipped"')" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_an_unasserted_lane_job_is_not_measured 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_ir skip
    st_ir_no900() { st_ir skip > /dev/null; awk -F '\t' -v id=900 '$3 == id { n++ } END { print "rows of " id "=" n+0 }' "$tmp/ir/skip/runs.tsv"; }
    row inrun_drops_the_lanes_scheduled_runs 0 "rows of 900=0" "" -- st_ir_no900
    ir_case failassert schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$(ir_job 'lanes / cleanroom-gpu' completed '"failure"' "$ST_C" failure)" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_failed_assert_is_not_measured 0 "NOT RELEASABLE: l-gpu, not_measured" "l-gpu, 7001" -- st_ir failassert
    ir_case otherc schedule 1 7001 "$IRP" = "$J_PICK" "$(ir_job 'lanes / cleanroom-gpu' completed '"success"' "$ST_X" success)" \
        "$(ir_job 'lanes / publish-dryrun' completed '"success"' "$ST_X" success)" "$J_SELF"
    row inrun_an_assert_of_another_commit_is_not_measured 0 "newest run 7001 on bbbbbbbbbb" "RELEASABLE H=" -- st_ir otherc
    ir_case unprefixed schedule 1 7001 "$IRP" = "$J_PICK" "$(ir_job 'lanes / cleanroom-gpu' completed '"skipped"')" \
        "$(ir_job 'other / cleanroom-gpu' completed '"success"' "$ST_C" success)" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_only_the_callers_jobs_vote 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_ir unprefixed
    ir_case inline schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" \
        "$(ir_job cleanroom-gpu completed '"success"' "$ST_C" success)" \
        "$(ir_job publish-dryrun completed '"success"' "$ST_C" success)" "$J_MOD" "$J_SELF"
    row inrun_inline_consolidated_lanes_vote 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_ir inline
    ir_case running schedule 1 7001 "$IRP" = "$J_PICK" "$J_GPU" "$(ir_job 'lanes / publish-dryrun' in_progress null)" "$J_MOD" "$J_SELF"
    row inrun_a_called_job_still_running_is_not_measured 0 "in progress: run 7001 is in_progress" "RELEASABLE H=" -- st_ir running
    ir_case retry schedule 2 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_rerun_rehearsal_is_red 0 "success only at attempt 2" "RELEASABLE H=" -- st_ir retry
    ir_case dispatch workflow_dispatch 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_dispatched_rehearsal_on_main_is_measured 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_ir dispatch
    ir_case push push 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_pushed_rehearsal_is_not_measured 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_ir push
    ir_case cut schedule 1 7001 "$IRP" 10 "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_cut_job_list_is_not_measured 0 "its job list was cut" "RELEASABLE H=" -- st_ir cut
    ir_case path schedule 1 7001 ".github/workflows/other.yml" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_run_of_another_workflow_fails_the_read 0 "read=failed: run 7001 is a run of .github/workflows/other.yml" "RELEASABLE H=" -- st_ir path
    ir_case otherrun schedule 1 7002 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_MOD" "$J_SELF"
    row inrun_a_read_of_another_run_fails 0 "read=failed: the in-run read is of run 7002, not 7001" "RELEASABLE H=" -- st_ir otherrun
    # ---- the models lane in-run (C332 a): the run's own job INRUN_MODELS, on C only where it asserted C and relayed C's
    #      bundle; INRUN_MODELS_WF's own runs are not read. A night with no bundle of C relayed is not_measured.
    # st_ir_lane NAME LANE -> that lane's row of st_ir NAME
    st_ir_lane() { st_ir "$1" > /dev/null; awk -F "\t" -v l="$2" "\$1 == l" "$tmp/ir/$1/lanes.tsv"; }
    row inrun_the_models_job_is_the_models_lane_on_c 0 "$(printf 'l-mod\tverdict\tgreen\t%s ^models$\t7001\t%s\tsuccess\t1' "$INRUN_MODELS_WF" "$ST_C")" "" -- st_ir base
    st_ir_no950() { st_ir base > /dev/null; awk -F '\t' -v id=950 '$3 == id { n++ } END { print "rows of " id "=" n+0 }' "$tmp/ir/base/runs.tsv"; }
    row inrun_drops_the_models_scheduled_runs 0 "rows of 950=0" "" -- st_ir_no950
    ir_case modred schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models completed '"failure"' "$ST_C" success "$ST_C" success)" "$J_SELF"
    row inrun_a_failed_models_job_that_relayed_c_is_red 0 "$(printf 'l-mod\tverdict\tred\t%s ^models$\t7001\t%s\tfailure' "$INRUN_MODELS_WF" "$ST_C")" "RELEASABLE H=" -- st_ir modred
    ir_case modnone schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models completed '"failure"' "$ST_C" success)" "$J_SELF"
    row inrun_no_models_bundle_is_not_measured 0 "$(printf 'l-mod\tverdict\tnot_measured\t%s ^models$\tnot_measured\t\t\t\t\t\trun 7001: no job matched' "$INRUN_MODELS_WF")" "RELEASABLE H=" -- st_ir modnone
    ir_case modother schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models completed '"success"' "$ST_C" success "$ST_X" success)" "$J_SELF"
    row inrun_a_bundle_of_another_commit_is_not_measured 0 "NOT RELEASABLE: l-mod, not_measured" "RELEASABLE H=" -- st_ir modother
    ir_case modrelayfail schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models completed '"failure"' "$ST_C" success "$ST_C" failure)" "$J_SELF"
    row inrun_a_failed_relay_step_is_not_measured 0 "NOT RELEASABLE: l-mod, not_measured" "l-mod, 7001" -- st_ir modrelayfail
    ir_case modnoassert schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models completed '"success"' "" "" "$ST_C" success)" "$J_SELF"
    row inrun_a_models_job_that_asserted_nothing_is_not_measured 0 "NOT RELEASABLE: l-mod, not_measured" "RELEASABLE H=" -- st_ir modnoassert
    ir_case modcalled schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job 'lanes / models' completed '"success"' "$ST_C" success "$ST_C" success)" "$J_SELF"
    row inrun_a_called_models_job_is_not_the_models_lane 0 "NOT RELEASABLE: l-mod, not_measured" "RELEASABLE H=" -- st_ir modcalled
    ir_case modfirst schedule 1 7001 "$IRP" = "$J_PICK" "$J_MOD" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$J_SELF"
    row inrun_each_lane_reads_its_own_producers_rows 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_ir modfirst
    ir_case modrunning schedule 1 7001 "$IRP" = "$J_PICK" "$J_CASE" "$J_MGPU" "$J_GPU" "$J_DRY" "$(ir_job models in_progress null "$ST_C" success "$ST_C" success)" "$J_SELF"
    row inrun_a_models_job_still_running_holds_the_run 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_ir modrunning
    row inrun_a_cut_job_list_leaves_the_models_lane_unmeasured 0 "run 7001: its job list was cut" "green" -- st_ir_lane cut l-mod
    row inrun_a_run_on_no_c_is_named_for_the_models_lane 0 "no run on C; newest run 7001 on bbbbbbbbbb" "" -- st_ir_lane otherc l-mod
    row inrun_a_run_on_no_c_is_named_for_a_called_lane 0 "no run on C; newest run 7001 on bbbbbbbbbb" "" -- st_ir_lane otherc l-gpu
    # ---- the other lanes of the consolidated workflow (#8388): one nightly.yml holds every lane, so a run of it that is
    #      not the rehearsal's carries another lane's job (run 940, deep-doctests). --in-run supplies only the lane jobs
    #      it runs itself; every other job of such a run is still read, and its own lane jobs still are not.
    # ir_gqld NAME OID DEEP-CONCLUSION CUT -> tmp/ir/gql-NAME.json: gql.json with run 940 on OID, the newest, whose
    #   deep-doctests is DEEP-CONCLUSION and whose cleanroom-gpu is green; CUT true is a truncated job list
    ir_gqld() {
        jq -c --arg oid "$2" --arg k "$3" --argjson cut "$4" '.data.w1.runs.nodes += [{databaseId: 940, createdAt: "2026-10-04T03:00:00Z", event: "schedule",
            checkSuite: {status: "COMPLETED", conclusion: (if $k == "FAILURE" then $k else "SUCCESS" end), branch: {name: "main"}, commit: {oid: $oid},
            checkRuns: {pageInfo: {hasNextPage: $cut}, nodes: [{name: "deep-doctests", status: "COMPLETED", conclusion: $k, startedAt: "s", completedAt: "e"},
                {name: "cleanroom-gpu", status: "COMPLETED", conclusion: "SUCCESS", startedAt: "s", completedAt: "e"}]}}}]' "$tmp/ir/gql.json" > "$tmp/ir/gql-$1.json"
    }
    ir_gqld deep "$ST_C" SUCCESS false; ir_gqld deepred "$ST_C" FAILURE false; ir_gqld deepskip "$ST_C" SKIPPED false
    ir_gqld deepx "$ST_X" SUCCESS false; ir_gqld deepcut "$ST_C" SUCCESS true
    # the job list of run 940 as the REST read gives it: its lanes too count only by their own assert step
    dj() { printf '{"total_count":%s,"jobs":[%s,%s]}\n' "$2" "$(ir_job deep-doctests completed "\"$1\"" "$3" success)" "$(ir_job cleanroom-gpu completed '"success"' "$ST_C" success)"; }
    dj success 2 "$ST_C" > "$tmp/ir/djobs-deep.json"; dj failure 2 "$ST_C" > "$tmp/ir/djobs-deepred.json"
    dj skipped 2 none > "$tmp/ir/djobs-deepskip.json"; dj success 2 "$ST_X" > "$tmp/ir/djobs-deepx.json"
    dj success 9 "$ST_C" > "$tmp/ir/djobs-deepcut.json"
    # st_ird NAME GQL -> st_ir NAME over tmp/ir/gql-GQL.json, with the lane l-deep beside the in-run lanes
    st_ird() {
        local ST_IR_LANES="$ST_IR_LANES
l-deep;verdict;check D;.github/workflows/nightly.yml;^(schedule|workflow_dispatch)$;^deep-doctests$"
        STUB_DJOBS="$tmp/ir/djobs-$2.json" st_ir "$1" "$tmp/ir/gql-$2.json"
    }
    row inrun_another_lanes_run_on_c_is_read 0 "$(printf 'l-deep\tverdict\tgreen\t%s ^deep-doctests$\t940\t%s\tsuccess\t1' "$INRUN_WF" "$ST_C")" "NOT RELEASABLE" -- st_ird base deep
    row inrun_another_lanes_failure_is_red 0 "NOT RELEASABLE: l-deep, 940" "RELEASABLE H=" -- st_ird base deepred
    row inrun_another_lanes_skip_is_not_measured 0 "NOT RELEASABLE: l-deep, not_measured" "RELEASABLE H=" -- st_ird base deepskip
    row inrun_another_lane_on_another_commit_is_not_measured 0 "NOT RELEASABLE: l-deep, not_measured" "RELEASABLE H=" -- st_ird base deepx
    row inrun_another_lanes_cut_job_list_is_not_measured 0 "run 940: its job list was cut" "RELEASABLE H=" -- st_ird base deepcut
    row inrun_another_runs_lane_job_does_not_stand_in 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_ird skip deep
    # st_lr NAME [GPU-ASSERT GPU-CONCLUSION [DRY-ASSERT]] -> (no --in-run) fetch with --commit C, where INRUN_WF's own scheduled run
    #   900 picked C but ran on X, then judge ST_IR_LANES; NAME "noread" has no job list, "onc" leaves run 900 on C
    st_lr() {
        local f="$tmp/lr/$1"; mkdir -p "$f"; : > "$f/jobs.json.log"
        if [[ $1 == onc* ]]; then cp "$tmp/ir/gql.json" "$f/gql.json"
        elif [ "$1" = tenth ]; then  # nine night runs newer than 900, as nine crons start between 20:00 and 04:30
            jq -c --argjson run 900 --arg x "$ST_X" '(.. | objects | select(.databaseId? == $run) | .checkSuite.commit.oid) |= $x | .data.w1.runs.nodes |= (. + [range(901; 910) as $i
                | (map(select(.databaseId == $run))[0] | .databaseId = $i | .createdAt = "2026-10-04T03:0\($i - 900):00Z")])' "$tmp/ir/gql.json" > "$f/gql.json"
        elif [ "$1" = disp ]; then jq -c --argjson id 900 --arg x "$ST_X" '(.. | objects | select(.databaseId? == $id)) |= (.checkSuite.commit.oid = $x | .event = "workflow_dispatch")' "$tmp/ir/gql.json" > "$f/gql.json"
        else jq -c --argjson id 900 --arg x "$ST_X" '(.. | objects | select(.databaseId? == $id) | .checkSuite.commit.oid) |= $x' "$tmp/ir/gql.json" > "$f/gql.json"; fi
        printf '{"total_count":3,"jobs":[%s,%s,%s]}\n' "$(ir_job pick completed '"success"')" \
            "$(ir_job cleanroom-gpu completed "\"${3:-success}\"" "${2:-$ST_C}" success)" "$(ir_job publish-dryrun completed '"success"' "${4:-$ST_C}" success)" > "$f/jobs.json"
        local lj="$f/jobs.json"; [[ $1 != *noread ]] || lj=""
        printf '{"total_count":1,"jobs":[%s]}\n' "$(ir_job models completed '"success"' "$ST_C" success)" > "$f/m.json"
        COMMIT="$ST_C"; INRUN=""; CALLS=0
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="$f/gql.json" STUB_LJOBS="$lj" STUB_MJOBS="$f/m.json" LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        printf 'read=%s calls=%s jobreads=%s\n' "$(cat "$f/read")" "$CALLS" "$(wc -l < "$f/jobs.json.log")"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    row lanes_a_scheduled_run_that_asserted_c_counts_for_c 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_lr base
    row lanes_a_dispatched_run_that_asserted_c_counts_for_c 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_lr disp
    row lanes_a_run_on_c_is_read_too 0 "jobreads=" "jobreads=0" -- st_lr onc
    row lanes_a_run_on_c_that_asserted_another_commit_is_not_c 0 "NOT RELEASABLE" "RELEASABLE H=" -- st_lr onc_other "$ST_X" success "$ST_X"
    row lanes_a_run_on_c_with_no_assert_step_is_not_measured 0 "NOT RELEASABLE" "RELEASABLE H=" -- st_lr onc_none none success none
    row lanes_a_run_on_c_with_an_unread_job_list_is_not_measured 0 "NOT RELEASABLE" "RELEASABLE H=" -- st_lr onc_noread
    row lanes_the_tenth_newest_night_run_is_still_read 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_lr tenth
    row lanes_a_job_that_asserted_another_commit_votes_on_nothing 0 "NOT RELEASABLE" "" -- st_lr other "$ST_X" success
    row lanes_a_red_job_that_asserted_c_is_red 0 "run 900: cleanroom-gpu=failure" "" -- st_lr red "$ST_C" failure
    row lanes_an_unread_job_list_is_named_and_not_measured 0 "run 900: its job list could not be read" "RELEASABLE H=" -- st_lr noread
    row lanes_a_run_where_no_job_asserted_c_is_on_no_commit 0 "newest run 900 on unasserted" "RELEASABLE H=" -- st_lr none "$ST_X" success "$ST_X"
    # without --in-run the models lane is INRUN_MODELS_WF's own scheduled run, as before
    st_lr2() {
        local f="$tmp/lr/two"; mkdir -p "$f"
        jq -c --argjson run 900 --argjson other 950 --arg x "$ST_X" '(.. | objects | select(.databaseId? == $run or .databaseId? == $other) | .checkSuite.commit.oid) |= $x' "$tmp/ir/gql.json" > "$f/gql.json"
        printf '{"total_count":2,"jobs":[%s,%s]}\n' "$(ir_job cleanroom-gpu completed '"success"' "$ST_C" success)" "$(ir_job publish-dryrun completed '"success"' "$ST_C" success)" > "$f/jobs.json"
        printf '{"total_count":1,"jobs":[%s]}\n' "$(ir_job models completed '"success"' "$ST_C" success)" > "$f/m.json"
        COMMIT="$ST_C"; INRUN=""; CALLS=0
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="$f/gql.json" STUB_LJOBS="$f/jobs.json" STUB_MJOBS="$f/m.json" LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    row lanes_every_night_run_off_c_is_re_read 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_lr2
    # #7073: a build leg that says nothing, and a newer run that cannot be read: no other result stands in for either
    st_q() { # st_q NAME AARCH64-ASSERT-SHA|"" NEWER-RUN-901(none|unread|quiet)
        local f="$tmp/q/$1" x=x86_64-unknown-linux-gnu a=aarch64-unknown-linux-gnu ac=success legs; [ -n "$2" ] || ac=skipped; mkdir -p "$f"; : > "$f/jobs.json.log"
        local ST_IR_LANES="$ST_IR_LANES
$(grep '^deep-bins-build;' <<<"$LANES")"
        legs="$(printf '[{"name":"%s on yoga","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"},{"name":"%s on gx10","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e"}]' "$x" "$a")"
        jq -c --argjson run 900 --argjson b "$legs" --arg x "$ST_X" --arg n "$3" '(.data.w1.runs.nodes[] | select(.databaseId == $run)) |= (.checkSuite.commit.oid = $x | .checkSuite.checkRuns.nodes += $b)
            | if $n == "none" then . else .data.w1.runs.nodes += [.data.w1.runs.nodes[] | select(.databaseId == $run) | .databaseId = 901 | .createdAt = "2026-10-04T03:30:00Z"
                | (.checkSuite.checkRuns.nodes[] | select(.name == "cleanroom-gpu") | .conclusion) = "FAILURE"] end' "$tmp/ir/gql.json" > "$f/gql.json"
        printf '{"total_count":5,"jobs":[%s,%s,%s,%s,%s]}\n' "$(ir_job pick completed '"success"')" "$(ir_job cleanroom-gpu completed '"success"' "$ST_C" success)" \
            "$(ir_job publish-dryrun completed '"success"' "$ST_C" success)" "$(ir_job "$x on yoga" completed '"success"' "$ST_C" success)" \
            "$(ir_job "$a on gx10" completed "\"$ac\"" "$2" success)" > "$f/jobs.json"
        local nj=""; [ "$3" != unread ] || nj=fail; [ "$3" != quiet ] || { nj="$f/n.json"; printf '{"total_count":2,"jobs":[%s,%s]}\n' "$(ir_job "$x on yoga" completed '"success"' "$ST_C" success)" "$(ir_job "$a on gx10" completed '"skipped"')" > "$nj"; }
        printf '{"total_count":1,"jobs":[%s]}\n' "$(ir_job models completed '"success"' "$ST_C" success)" > "$f/m.json"
        COMMIT="$ST_C"; INRUN=""; CALLS=0
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="$f/gql.json" STUB_LJOBS="$f/jobs.json" STUB_NJOBS="$nj" STUB_MJOBS="$f/m.json" LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    row lanes_both_build_legs_that_asserted_c_are_green 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_q both "$ST_C" none
    row lanes_a_quiet_build_leg_is_not_measured 0 "1 of 2 required job(s) present" "RELEASABLE H=" -- st_q quiet "" none
    row lanes_an_older_run_does_not_stand_in_for_a_quiet_leg 0 "1 of 2 required job(s) present" "RELEASABLE H=" -- st_q older "$ST_C" quiet
    row lanes_a_newer_red_run_that_cannot_be_read_stops_the_older_green 0 "run 901: its job list could not be read" "RELEASABLE H=" -- st_q unread "$ST_C" unread
    # st_new NAME HEAD JOB...: run 900 is green on C; run 901, newer and on HEAD, has these jobs (none: an empty list)
    st_new() {
        local f="$tmp/new/$1" h="$2" x=x86_64-unknown-linux-gnu a=aarch64-unknown-linux-gnu; shift 2; mkdir -p "$f"; : > "$f/jobs.json.log"
        local ST_IR_LANES="$ST_IR_LANES
$(grep '^deep-bins-build;' <<<"$LANES")"
        printf '{"total_count":4,"jobs":[%s,%s,%s,%s]}\n' "$(ir_job cleanroom-gpu completed '"success"' "$ST_C" success)" "$(ir_job publish-dryrun completed '"success"' "$ST_C" success)" \
            "$(ir_job "$x on yoga" completed '"success"' "$ST_C" success)" "$(ir_job "$a on gx10" completed '"success"' "$ST_C" success)" > "$f/jobs.json"
        printf '{"total_count":%s,"jobs":[%s]}\n' "$#" "$(IFS=,; printf '%s' "$*")" > "$f/n.json"
        jq -c --slurpfile o "$f/jobs.json" --slurpfile n "$f/n.json" --arg h "$h" '
            def seen($l): [$l[0].jobs[] | {name, status: (.status | ascii_upcase), conclusion: ((.conclusion // "") | ascii_upcase), startedAt: "s", completedAt: "e"}];
            .data.w1.runs.nodes[0].checkSuite.checkRuns.nodes = seen($o)
            | .data.w1.runs.nodes += [.data.w1.runs.nodes[0] | .databaseId = 901 | .createdAt = "2026-10-04T03:30:00Z" | .checkSuite.commit.oid = $h
                | .checkSuite.checkRuns.nodes = seen($n) | if any($n[0].jobs[]; .status != "completed") then .checkSuite.status = "IN_PROGRESS" else . end]' "$tmp/ir/gql.json" > "$f/gql.json"
        printf '{"total_count":1,"jobs":[%s]}\n' "$(ir_job models completed '"success"' "$ST_C" success)" > "$f/m.json"
        COMMIT="$ST_C"; INRUN=""; CALLS=0
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="$f/gql.json" STUB_LJOBS="$f/jobs.json" STUB_NJOBS="$f/n.json" STUB_MJOBS="$f/m.json" LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line" "$f/lanes.tsv"
    }
    local died; died="$(ir_job cleanroom-gpu completed '"failure"' "$ST_C" skipped)"
    row lanes_a_newer_run_that_died_before_its_assert_is_red 0 "NOT RELEASABLE: l-gpu, 901" "RELEASABLE H=" -- st_new died "$ST_C" "$died"
    row lanes_a_run_off_c_that_names_c_and_died_is_red 0 "NOT RELEASABLE: l-gpu, 901" "RELEASABLE H=" -- st_new named "$ST_X" "$died" '{"name":"night commit","status":"completed","conclusion":"success","steps":[{"name":"night commit '"$ST_C"'","conclusion":"success"}]}'
    row lanes_a_dead_job_beside_a_green_sibling_is_red 0 "NOT RELEASABLE: l-gpu, 901" "RELEASABLE H=" -- st_new sib "$ST_X" "$died" "$(ir_job publish-dryrun completed '"success"' "$ST_C" success)"
    row lanes_a_newer_run_still_queued_is_not_read_past 0 "in progress: run 901" "RELEASABLE H=" -- st_new queued "$ST_C" "$(ir_job cleanroom-gpu queued null)"
    row lanes_a_newer_success_that_never_asserted_is_not_measured 0 "never said they checked out the commit: cleanroom-gpu" "RELEASABLE H=" -- st_new noassert "$ST_C" "$(ir_job cleanroom-gpu completed '"success"')"
    row lanes_a_newer_empty_job_list_is_a_failed_read 0 "run 901: its job list could not be read" "RELEASABLE H=" -- st_new empty "$ST_C"
    row lanes_a_failed_asset_build_is_red 0 "NOT RELEASABLE: deep-bins-build, 901" "RELEASABLE H=" -- st_new asset "$ST_C" "$(ir_job 'all [[bin]]s x86_64-unknown-linux-gnu on yoga' completed '"failure"')" "$(ir_job 'pv aarch64-unknown-linux-gnu on gx10' completed '"success"')"
    row lanes_green_asset_builds_count_as_on_main 0 "$(printf 'green\t%s -unknown-linux-gnu on \t901' "$INRUN_WF")" "" -- st_new assets "$ST_C" "$(ir_job 'pv x86_64-unknown-linux-gnu on yoga' completed '"success"')" "$(ir_job 'pv aarch64-unknown-linux-gnu on gx10' completed '"success"')"
    row lanes_asset_builds_of_another_commit_are_not_counted 0 "RELEASABLE H=$ST_C" "NOT RELEASABLE" -- st_new foreign "$ST_X" '{"name":"night commit","status":"completed","conclusion":"success","steps":[{"name":"night commit '"$ST_C"'","conclusion":"success"}]}' "$(ir_job 'pv x86_64-unknown-linux-gnu on yoga' completed '"failure"')"
    row lanes_a_newer_job_that_timed_out_after_its_assert_is_not_measured 0 "NOT RELEASABLE: l-gpu, not_measured" "RELEASABLE H=" -- st_new timeout "$ST_C" "$(ir_job cleanroom-gpu completed '"cancelled"' "$ST_C" success)"
    st_noir() {
        local f="$tmp/ir/noir"; mkdir -p "$f"; COMMIT="$ST_C"; INRUN=""; CALLS=0
        printf '{"total_count":1,"jobs":[%s]}\n' "$(ir_job models completed '"success"' "$ST_C" success)" > "$f/m.json"
        PATH="$tmp/ir/bin:$PATH" STUB_WF="$tmp/ir/wf.json" STUB_GQL="$tmp/ir/gql.json" STUB_MJOBS="$f/m.json" LANES="$ST_IR_LANES" fetch "$f" "$f/cache"
        decide "$ST_IR_LANES" "$f" 2026-10-04T06:00:00Z; cat "$f/line"; awk -F "\t" "\$1 == \"l-mod\"" "$f/lanes.tsv"
    }
    row without_in_run_the_models_lane_is_its_own_run 0 "$(printf 'l-mod\tverdict\tgreen\t%s ^models$\t950\t%s\tsuccess\t1' "$INRUN_MODELS_WF" "$ST_C")" "" -- st_noir
    st_ir_otherc() { st_ir base "$tmp/ir/gqlx.json"; }
    row commit_a_read_of_another_commit_fails 0 "read=failed: the read is of $ST_X, not of --commit $ST_C" "RELEASABLE H=" -- st_ir_otherc
    row gql_query_reads_the_commit_by_oid 0 "object(oid: \"$ST_C\") { ... on Commit { oid tree" "target {" -- gql_query "$ST_IR_LANES" "$tmp/ir/wf.json" "$ST_C"
    row gql_query_without_commit_reads_main_head 0 "defaultBranchRef { name target { ... on Commit { oid tree" "object(oid:" -- gql_query "$ST_IR_LANES" "$tmp/ir/wf.json"
    st_norm_commit() {
        printf '%s' '{"data":{"repository":{"defaultBranchRef":{"name":"main"},"object":{"oid":"'"$ST_C"'","tree":{"oid":"t"},"statusCheckRollup":{"contexts":{"nodes":[{"name":"job-a","status":"COMPLETED","conclusion":"SUCCESS","startedAt":"s","completedAt":"e","checkSuite":{"status":"COMPLETED","conclusion":"SUCCESS","branch":{"name":"main"},"workflowRun":{"databaseId":102,"event":"schedule","createdAt":"c","workflow":{"id":"WA"}}}}]}}}}}}' > "$tmp/ir/norm.json"
        normalize "$tmp/ir/norm.json" "$tmp/ir/wf.json"
    }
    row normalize_reads_the_commit_object 0 "$(printf 'rollup\t.github/workflows/a.yml\t102\tschedule\tmain\t%s\tc\tCOMPLETED\tSUCCESS\tjob-a' "$ST_C")" "" -- st_norm_commit
    # the replay: --from a raw dir whose inrun.run and inrun.jobs.tsv are a fixture, judged by the real lane table
    d="$tmp/ir/raw"; mkdir -p "$d"
    printf '%s\n' "$ST_C" > "$d/C"; printf 'ok\n' > "$d/read"; printf 't\n' > "$d/tree"
    printf 'wf\t%s\t900\tschedule\tmain\t%s\t2026-10-03T23:17:00Z\tCOMPLETED\tSUCCESS\t%s\tCOMPLETED\tSUCCESS\t2026-10-03T23:20:00Z\t2026-10-03T23:50:00Z\t1\n' \
        "$INRUN_WF" "$ST_C" cleanroom-gpu "$INRUN_WF" "$ST_C" publish-dryrun > "$d/runs.tsv"
    printf 'wf\t%s\t950\tschedule\tmain\t%s\t2026-10-04T01:30:00Z\tCOMPLETED\tSUCCESS\tmodels\tCOMPLETED\tSUCCESS\t2026-10-04T01:31:00Z\t2026-10-04T02:10:00Z\t1\n' \
        "$INRUN_MODELS_WF" "$ST_C" >> "$d/runs.tsv"
    printf '900\t1\n950\t1\n' > "$d/attempts.tsv"
    printf '7001\tschedule\tmain\t1\t2026-10-04T05:20:00Z\t%s\t%s\n' "$ST_X" "$INRUN_FROM" > "$d/inrun.run"
    # six columns, as before the relay column: its models job asserted C and can relay nothing
    printf '%s\t%s\t%s\t2026-10-04T05:30:00Z\t2026-10-04T05:40:00Z\t%s\n' 'lanes / cleanroom-gpu' completed success "$ST_C" \
        'lanes / measure: publish-dryrun' completed success "" 'lanes / publish-dryrun' completed skipped "" models completed success "$ST_C" > "$d/inrun.jobs.tsv"
    # seven columns: the models job asserted C and relayed C's bundle
    mkdir -p "$tmp/ir/rawm"; cp "$d"/* "$tmp/ir/rawm/"
    printf '%s\t%s\t%s\t2026-10-04T05:30:00Z\t2026-10-04T05:40:00Z\t%s\t%s\n' 'lanes / cleanroom-gpu' completed success "$ST_C" "" \
        models completed success "$ST_C" "$ST_C" > "$tmp/ir/rawm/inrun.jobs.tsv"
    st_ir_replay() {
        bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ir/o$1" --commit "$2" --in-run 7001 --now 2026-10-04T06:00:00Z > /dev/null
        awk -F "\t" "\$1 == \"cleanroom-gpu\" || \$1 == \"publish-dryrun\" { printf \"%s=%s@%s \", \$1, \$3, \$5 } \$1 == \"# in-run\" || \$1 == \"# read\" { printf \"%s=%s \", substr(\$1, 3), \$2 } END { print \"\" }" \
            "$tmp/ir/o$1/2026-10-04/bundle.tsv"
    }
    row a_replay_reads_a_jobs_tsv_fixture 0 "cleanroom-gpu=green@7001 publish-dryrun=not_measured@not_measured read=ok in-run=7001" "" -- st_ir_replay 1 "$ST_C"
    row a_replay_of_another_commit_is_not_measured 0 "cleanroom-gpu=not_measured@not_measured publish-dryrun=not_measured@not_measured read=failed: the read is of $ST_C, not of --commit $ST_X" "" -- \
        st_ir_replay 2 "$ST_X"
    # st_ir_models DIR N [ARG...] -> the models lane of a replay of DIR by the real lane table: state@run
    st_ir_models() {
        local dd="$1" n="$2"; shift 2
        bash "$SCRIPT_PATH" --from "$dd" --out "$tmp/ir/om$n" --commit "$ST_C" "$@" --now 2026-10-04T06:00:00Z > /dev/null
        awk -F "\t" "\$1 == \"models\" { print \"models=\" \$3 \"@\" \$5 }" "$tmp/ir/om$n/2026-10-04/bundle.tsv"
    }
    row a_replay_reads_the_runs_models_job 0 "models=green@7001" "" -- st_ir_models "$tmp/ir/rawm" 1 --in-run 7001
    row a_six_column_replay_relays_no_models_bundle 0 "models=not_measured@not_measured" "" -- st_ir_models "$d" 2 --in-run 7001
    row a_replay_without_in_run_reads_the_models_run 0 "models=green@950" "" -- st_ir_models "$d" 3
    row in_run_needs_commit 3 "--in-run RUN needs --commit C" "" -- bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ir/oe1" --in-run 7001 --now 2026-10-04T06:00:00Z
    row commit_must_be_40_hex 3 "--commit must be a 40-hex commit id" "" -- bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ir/oe2" --commit abc --now 2026-10-04T06:00:00Z
    row an_empty_commit_is_a_caller_error 3 "--commit needs a commit id" "" -- bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ir/oe3" --commit "" --now 2026-10-04T06:00:00Z
    row in_run_must_be_a_run_id 3 "--in-run must be a run id" "" -- bash "$SCRIPT_PATH" --from "$d" --out "$tmp/ir/oe4" --commit "$ST_C" --in-run 7x --now 2026-10-04T06:00:00Z
    printf -- '--- %s/%s rows ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}
# the planted mutants: name, TAB, a sed expression applied to this file
NT_MUTANTS='m01_not_measured_counts_as_green	s/nv++; if (\$3 == "green") next/nv++; if ($3 != "red") next/
m02_run_on_any_commit	s/if (RH\[r\] != C) {/if (0) {/
m03_in_progress_run_counts	s/if (RST\[r\] != "COMPLETED") {/if (0) {/
m04_retried_green_is_green	s/if (att > 1) out/if (att > 9) out/
m05_failed_read_is_read	s/readok = (RD == "ok" \&\& /readok = (/
m06_unread_attempt_is_attempt_1	s/if (!(pick in AT) || AT\[pick\] !~ \/\^\[0-9\]+\$\/) {/if (0) {/
m07_no_trap	s/^    trap on_exit EXIT$/    :/
m08_info_lanes_vote	s/\$2 == "verdict" { nv++/{ nv++/
m09_ranked_by_fewest_hours	s/-k1,1gr/-k1,1g/
m10_greens_counts_total	s/match(\$0, \/streak=/match($0, \/total=/
m11_coverage_gates	s/^coverage;info;/coverage;verdict;/
m12_a_verdict_lane_dropped	/^milestone;verdict;/d
m13_rollup_dropped	s/select(.checkSuite.workflowRun != null)/select(false)/
m14_rerun_job_not_counted	s/(\[\$j | .\[\] | select(.name == \$k.name)\] | length)\]/1]/
m15_missing_producer_not_refused	s/if (\$hit | length) != (\$want | length) then/if false then/
m16_required_job_count_ignored	s/if (tot < NEED\[i\]) {/if (0) {/
m17_cut_job_list_is_read	s/if (JN\[r, k\] == "#truncated") {/if (0) {/
m18_void_run_is_picked	s/if (pick == "" \&\& s != "void") {/if (pick == "") {/
m19_edited_bundle_runs	s/sha256sum --quiet -c SHA256SUMS/true/
m20_producerless_lane_is_green	s/out(i, "not_measured", "", "", "no nightly producer on main yet")/out(i, "green", "", "", "x")/
m21_failure_row_after_history	s/\[ -z "\$PRINTED\$HISTDONE" \]/[ -z "$PRINTED" ]/
m22_self_test_inbox_inherited	s/^    export INBOX="\$tmp\/inbox.md"   # whatever/    : # whatever/
m23_drill_writes_named_inbox	s/then INBOXF="\$(mktemp)" || exit 3; DRILL=1;/then DRILL="";/
m24_one_leg_hides_another	/fb\[JN\[r, k\]\] = 1; bad = bad/d
m25_cut_rollup_read	s/if (\$c.statusCheckRollup.contexts.pageInfo.hasNextPage \/\/ false) then/if false then/
m26_day_set_late	/^    DAY=.*# before any step/d;s/^    step outdir$/    DAY="${NOW%%T*}"; step outdir/
m27_pinned_not_required	s/if \[ -n "\$PINNED" \] || \[ -f "\$HERE\/PIN" \]; then/if [ -f "$HERE\/PIN" ]; then/
m28_unhashed_pin_accepted	s/|| { PIN="unhashed"; exit 1; }/|| :/
m29_rate_floor_ignored	s/\[ "\$rem" -ge "\$fl" \]/[ 1 ]/
m30_call_budget_ignored	s/call_ok() { \[ "\$CALLS" -lt "\$MAX_CALLS" \] || return 1;/call_ok() {/
m31_graphql_errors_read	s/(.errors \/\/ \[\]) | length > 0/false/
m32_inbox_mismatch_exits_0	s/inbox_line "\$line" "\$g" || exit 1/inbox_line "$line" "$g"/
m33_info_attempt_claimed	s/out(i, "green", pick, "1?", /out(i, "green", pick, "1", /
m34_token_guard_dropped	s/^    no_token || exit 1$/    :/
m35_credentials_file_ignored	s/if \[ -e "\$d\/credentials" \] || \[ -e "\$d\/credentials.toml" \]; then/if false; then/
m36_named_registry_token_ignored	s/ || \$1 ~ \/\^CARGO_REGISTRIES_\[A-Za-z0-9_\]+_TOKEN\$\// /
m37_exit_verdict_ignored	s/^    \[ -z "\$EXIT_VERDICT" \] || verdict_rc "\$line" || exit 1$/    :/
m38_verdict_rc_always_red	s/"RELEASABLE "\*) return 0 ;;/"RELEASABLE "*) return 1 ;;/
m39_exit_verdict_always_red	s/^    \[ -z "\$EXIT_VERDICT" \] || verdict_rc "\$line" || exit 1$/    [ -z "$EXIT_VERDICT" ] || exit 1/
m40_config_token_ignored	s/^        if grep -qsE /        if false \&\& grep -qsE /
m41_home_cargo_unchecked	s/ "\$HOME\/.cargo"; do$/; do/
m42_floor_ignores_the_limit	s/fl=\$((lim \/ 5))/fl=$RATE_FLOOR/
m45_commit_ok_always_passes	s/^commit_ok() {$/commit_ok() { return 0/
m46_normalize_reads_the_head	s/(.data.repository.object \/\/ .data.repository.defaultBranchRef.target) as \$c/.data.repository.defaultBranchRef.target as $c/
m47_query_ignores_the_commit	s/(if \$commit == "" then/(if true then/
m48_commit_read_from_the_head	s/(.data.repository.object \/\/ .data.repository.defaultBranchRef.target) | .oid/.data.repository.defaultBranchRef.target.oid/
m49_inrun_never_read	s/^    if \[ -n "\$INRUN" \]; then inrun_read "\$raw" "\$INRUN" || return 0; fi$/    :/;s/^    if \[ -n "\$INRUN" \]; then inrun_rows "\$raw" || return 0; fi$/    :/
m50_assert_not_required	s/on = (\$6 == C) }/on = 1 }/
m51_prefix_kept	s/{ nm = substr(\$1, length(P) + 1);/{ nm = $1;/
m52_unprefixed_jobs_vote	s/^        index(\$1, P) != 1 && \$1 !~ "\^(" IL ")\$" && \$1 != M { next }$/        0 { next }/
m53_lanes_own_runs_kept	s/^        \$2 == W && (index(\$10, P) == 1 || .*{ next }$/        0 { next }/
m141_other_lanes_runs_dropped	s/^        \$2 == W && (index(\$10, P) == 1 || .*{ next }$/        $2 == W { next }/
m54_run_path_unchecked	s/^    \[ "\$pa" = "\$INRUN_FROM" \] ||/    true ||/
m55_run_id_unchecked	s/^    \[ "\$id" = "\$INRUN" \] ||/    true ||/
m56_run_status_always_completed	s/rs = (pend ? "IN_PROGRESS" : "COMPLETED")/rs = "COMPLETED"/
m57_failed_job_leaves_the_run_green	s/else if (K\[n\] ~ \/^(FAILURE|TIMED_OUT|STARTUP_FAILURE)\$\/) bad = 1/else if (0) bad = 1/
m58_inrun_attempt_not_recorded	s/; printf .%s\\t%s\\n. "\$id" "\$att"; }/; }/
m59_cut_marker_ignored	s/^        \$1 == "#truncated" { cut = 1; next }$/        $1 == "#truncated" { next }/
m60_cut_list_unmarked	s/(if (.total_count \/\/ 0) > (\$j | length) then/(if false then/
m61_inrun_without_commit	s/^\[ -z "\$INRUN" \] || \[ -n "\$COMMIT" \] || caller_error/[ -z "$INRUN" ] || true || caller_error/
m62_budget_not_raised	s/^    \[ -z "\$INRUN" \] || MAX_CALLS=\$((MAX_CALLS + 2))/    :/
m63_inrun_attempt_read_again	s/\$1 == r { f = 1 } END { exit !f }/0 { f = 1 } END { exit !f }/
m64_replay_drops_the_run_files	s/ \${INRUN:+inrun.run inrun.jobs.tsv}; do/; do/
m65_replay_skips_the_run	s/&& \[ -n "\$INRUN" \]; then inrun_rows "\$raw" || :; fi$/\&\& false; then :; fi/
m66_replay_commit_unchecked	s/= ok \] && commit_ok "\$raw" &&/= ok ] \&\&/
m67_inrun_event_assumed	s/-v EV="\$ev"/-v EV=schedule/
m68_inrun_attempt_assumed_1	s/"\$id" "\$att"; }/"$id" 1; }/
m69_bundle_hides_the_run	s/^        \[ -z "\$INRUN" \] || printf /        true || printf /
m70_commit_not_40_hex	s/^\[ -z "\$COMMIT" \] || \[\[ "\$COMMIT" .*hex commit id"$/:/
m71_run_id_not_numeric	s/^\[ -z "\$INRUN" \] || \[\[ "\$INRUN" .*must be a run id"$/:/
m72_empty_commit_accepted	s/COMMIT="\${2:-}"; \[ -n "\$COMMIT" \] || caller_error "--commit needs a commit id"; /COMMIT="${2:-}"; /
m73_failed_assert_counts	s/select(.conclusion == "success") | (.name/select(true) | (.name/
m74_models_relay_not_required	s/on = (\$6 == C && \$7 == C)/on = ($6 == C)/
m75_models_assert_not_required	s/on = (\$6 == C && \$7 == C)/on = ($7 == C)/
m76_models_own_runs_kept	s/^        \$2 == MW && \$10 == M { next }$/        0 { next }/
m77_models_job_by_pattern	s/^        \$1 == M { nm = M;/        $1 ~ M { nm = M;/
m78_lane_reads_any_producer	s/JN\[r, k\] ~ RE\[i\] && JW\[r, k\] == WF\[i\]) {/JN[r, k] ~ RE[i]) {/
m79_dedup_across_producers	s/key = \$2 SUBSEP \$3 SUBSEP/key = $3 SUBSEP/
m80_lane_runs_by_first_producer	s/if (((r, WF\[i\]) in RWF) &&/if (RW[r] == WF[i] \&\&/
m81_relay_column_unread	s/capture("^Relayed the models-crux bundle of (?<s>/capture("^Relayed nothing of (?<s>/
m82_failed_relay_counts	s/select(.conclusion == "success") | (.name \/\/ "") | capture("^Relayed/select(true) | (.name \/\/ "") | capture("^Relayed/
m83_models_unrun_row_dropped	/if (!(MW in got)) print/d
m84_lanes_unrun_row_dropped	/if (!(W in got)) print/d
m85_models_job_misnamed	s/^INRUN_MODELS="models"$/INRUN_MODELS="rehearse"/
m86_night_c_is_main_head	s/want="\$(cut -f 3 "\$raw\/night")"/want=""/
m87_any_event_is_a_night	s/select((.event == "schedule" or .event == "workflow_dispatch") and /select(/
m110_dispatched_night_dropped	s/select((.event == "schedule" or .event == "workflow_dispatch") and /select(.event == "schedule" and /
m111_lanes_schedule_only	/^deep-bins-smoke;lab;/s/;\^(schedule|workflow_dispatch)\$;/;^schedule$;/
m112_lanes_run_pick_schedule_only	s/(\$4 == "schedule" || \$4 == "workflow_dispatch") \&\& \$3 != R/$4 == "schedule" \&\& $3 != R/
m88_running_night_counts	s/elif \$r.status != "completed" then/elif false then/
m89_stale_night_counts	s/>= 86400 then/>= 864000000 then/
m90_setup_fault_unprinted	s/(pwhy == "" \&\& other != "" ? (OH ==/(0 ? (OH ==/
m140_disabled_producer_reads_as_setup_fault	s/WS\[WF\[i\]\] !~ \/^(active)?$\//0/
m91_receipt_drops_read_c	/# read C\\t%s\\t%s\\n/d
m92_after_now_night_counts	s/ and ((.created_at | fromdateiso8601) <= \$t)//
m93_other_branch_night_counts	s/ and .head_branch == "main"//
m94_setup_fault_row_drops_its_c	s/(r == "" ? OH : RH\[r\])/(r == "" ? "" : RH[r])/
m95_producer_gap_not_refused	s/^producer_gaps() {$/producer_gaps() { return 0/
m96_producer_file_unchecked	s/ git -C "\$2" cat-file -e "\$3:\$wf" 2> \/dev\/null || / true || /
m97_producers_report_never_red	s/^producers_report() {$/producers_report() { return 0/
m98_stale_pin_counts_fresh	s/behind|diverged) st=stale;/behind|diverged) st=fresh;/
m99_compare_dropped	s/if \[ "\$m" = "\$p" \]; then st=fresh/if true; then st=fresh/
m100_unread_pin_counts_fresh	s/\$4 != "fresh" \&\& \$4 != "stale" \&\& u == ""/0/
m101_stale_pin_never_replaces_the_line	s/^    \[ -z "\$fresh" \] || line=/    : || line=/
m102_bundle_line_unprinted	s/bundle=%s sums=/bundle-off=%s sums=/
m103_pinned_freshness_skipped	s/^    if \[ "\$PIN" != unpinned \]; then$/    if false; then/
m104_empty_fresh_read_is_fresh	s/^    \[ -s "\$1\/fresh" \] || {/    true || {/
m105_lanes_run_never_reread	s/^    lanes_rows "\$raw" || .*$/    :/
m106_lanes_assert_ignored	s/a\[1\] != "#truncated" \&\& a\[6\] != C/0/
m107_lanes_unread_run_dropped	s/if (n == 0) { for (i = 1; i <= o; i++) print old\[i\]; exit }/if (n == 0) exit/
m108_lanes_run_on_c_not_reread	s/do lanes_run "\$raw"/do [ "${id#*:}" = "$c" ] || lanes_run "$raw"/
m127_night_rows_keep_their_head	s/{ \$6 = "unasserted" } { print }/{ print }/
m128_only_eight_night_runs_read	s/^NIGHT_RUNS=12 .*$/NIGHT_RUNS=8/
m129_one_build_leg_is_enough	/^deep-bins-build;/s/ on ;2$/ on /
m130_a_short_run_falls_to_an_older_one	s/required job(s) present"; return "unread"/required job(s) present"; return "void"/
m131_an_unread_run_stays_off_c	s/$3 == R \&\& f { \$6 = C; /$3 == R \&\& f { /
m132_an_unread_job_is_not_seen	s/(JC\[r, k\] == "UNREAD" \&\& /(0 \&\& /
m147_asset_builds_judged_by_an_assert	s/asset = (a\[1\] ~ /asset = 0 \&\& (a[1] ~ /
m148_an_unasserted_success_counts	s/co = "UNASSERTED"/co = co/
m149_a_named_commit_is_not_read	s/|| \$7 == C) forc = 1/) forc = 1/
m150_an_empty_list_keeps_the_older	s/^    \[ -s "\$raw\/lanes\.jobs\.tsv" \] || /    true || /
m151_an_unasserted_job_votes	s/if (noa != "") {/if (0) {/
m152_a_cancelled_job_is_passed_over	s/if (co == "CANCELLED") co = "UNASSERTED"/if (0) co = ""/
m157_an_asset_build_of_another_commit_counted	s/(forc && !asset && co != "SKIPPED")/(forc && co != "SKIPPED")/
m109_self_test_runs_the_bundle	s/ \&\& SCRIPT_PATH="\$tmp\/self\/\${SCRIPT_PATH##\*\/}" || exit 3/ || exit 3/
m110_lab_lanes_vote	s/\$2 == "verdict" { nv++/($2 == "verdict" || $2 == "lab") { nv++/
m112_edge_lane_flipped_to_verdict	/^edge;lab;/s/^edge;lab;/edge;verdict;/
m113_reading_run_not_excluded	s/ and ((\.id | tostring) != \$self))\]/)]/
m114_preflight_only_run_picked	s/(\$j\.jobs | length) > 0 and ((\$ns | any(\.name == "pick")) or (\$ns | any(\.name == \$assets)) or (\$r\.status == "completed" and (\$ns | any(\.name | test(\$jre)) | not)) or ((\$ns | any(\.name == "preflight-scope" or \.name == "nightly-preflight" or \.name == "train" or \.name == "andon")) and (\$ns | any(\.name | test(\$jre)) | not)))/false/
m115_rehearsal_pick_run_picked	s/(\$ns | any(\.name == "pick")) or /false or /
m116_cut_night_jobs_skipped	s/elif \$j\.total_count > (\$j\.jobs | length) then/elif false then/
m117_unread_night_jobs_skipped	s/|| { printf .failed: the %s run %s jobs\\n. "\$NIGHT_WF" "\$id" > "\$raw\/read"; return 1; }/|| jraw="{\\"total_count\\":1,\\"jobs\\":[{\\"name\\":\\"preflight-scope\\",\\"status\\":\\"completed\\",\\"conclusion\\":\\"success\\"}]}"/
m118_empty_jobs_skipped	s/(\$j\.jobs | length) > 0 and //
m119_verdict_lanes_ignored_in_night_pick	s/\$2 == "verdict" && \$4 == w && \$6 != ""/0/
m120_assets_rehearsal_run_picked	s/(\$ns | any(\.name == \$assets)) or /false or /
m121_in_progress_upstream_skipped	s/\$r\.status == "completed" and /true and /
m122_ci_main_reads_quick_runs	/^LANES=.ci-main;/s/\^(schedule|workflow_dispatch)\$;/^push$;/
m123_quick_run_not_named	s/if (pick == "" && pu != "" && pwhy == "")/if (0)/
m153_a_push_run_never_refuses	s/L\[i\] == "ci-main" \&\& pst != "red" \&\& (s/0 \&\& (s/
m154_a_retried_push_run_passes	s/(s != "green" || att != 1)/(s != "green")/
m155_the_push_runs_attempt_not_asked	s/if (MODE == "cand" && s == "green") print pu/if (0) print pu/
m156_a_running_push_run_passes	s/(s != "green" || att != 1)/(s == "red" || att != 1)/
m158_a_commit_without_a_push_run_passes	s/L\[i\] == "ci-main" \&\& pst != "red"/pu != "" \&\& pst != "red"/
m159_another_commits_push_run_counted	s/\&\& RH\[r\] == C \&\& (pu == ""/\&\& (pu == ""/
m160_the_oldest_push_run_picked	s/RC\[r\] > RC\[pu\]/RC[r] < RC[pu]/
m161_a_cut_push_answer_passes	s/(s != "green" || att != 1)/((s != "green" \&\& s != "unread") || att != 1)/
m124_night_commit_step_ignored	s/(\[\$j\.jobs\[\]\.night | strings\] | first) \/\/ \$r\.head_sha/$r.head_sha/
m125_skipped_night_step_counted	s/select(\.conclusion == "success") | (\.name \/\/ "") | capture("\^night commit/(.name \/\/ "") | capture("^night commit/
m126_only_the_newest_run_is_re_read	s/-v n="\$NIGHT_RUNS"/-v n=1/
'
# each planted mutant must change the file, still parse, and turn at least one row RED
mutants() {
    local tmp pass=0 fail=0 name expr o rc
    tmp="$(mktemp -d)" || exit 3
    export INBOX="$tmp/inbox.md"   # the same for every mutant run
    cp "$HERE/red_age.sh" "$HERE/nightly_greens.sh" "$tmp/" 2>/dev/null
    # baseline: the unmutated copy must be green here, or every kill below proves nothing
    cp "$SCRIPT_PATH" "$tmp/nightly_train.sh"; chmod u+w "$tmp"/*.sh   # an installed bundle is 0555
    # the mutant dir is bundle-shaped, a PIN beside the script, as where --install runs the self-test
    printf 'train %s\ngreens %s\nredage %s\n' "$ST_C" "$ST_C" "$ST_C" > "$tmp/PIN"
    (cd "$tmp" && sha256sum nightly_train.sh nightly_greens.sh red_age.sh PIN > SHA256SUMS 2>/dev/null)
    if ! bash "$tmp/nightly_train.sh" --self-test > /dev/null 2>&1; then printf '  BROKE %-44s the unmutated script is not green in the mutant dir\n' baseline; rm -rf -- "${tmp:?}"; return 1; fi
    while IFS='	' read -r name expr; do
        [ -n "$name" ] || continue
        sed -e "$expr" "$SCRIPT_PATH" > "$tmp/nightly_train.sh"
        if cmp -s "$SCRIPT_PATH" "$tmp/nightly_train.sh"; then printf '  BROKE %-44s changed nothing: its pattern no longer matches\n' "$name"; fail=$((fail + 1)); continue; fi
        if ! bash -n "$tmp/nightly_train.sh" 2>/dev/null; then printf '  BROKE %-44s does not parse\n' "$name"; fail=$((fail + 1)); continue; fi
        o="$(NT_MUTANT_RUN=1 bash "$tmp/nightly_train.sh" --self-test 2>&1)"; rc=$?
        case "$rc:$o" in
            0:*) printf '  BROKE %-44s SURVIVED: the case table stayed green\n' "$name"; fail=$((fail + 1)) ;;
            *"  BROKE "*) printf '  ok    %-44s killed at %s\n' "$name" "$(printf '%s\n' "$o" | awk '/^  BROKE /{print $2; exit}')"; pass=$((pass + 1)) ;;
            *) printf '  BROKE %-44s exit %s with no broken row: not a kill\n' "$name" "$rc"; fail=$((fail + 1)) ;;
        esac
    done < <(printf '%s\n' "$NT_MUTANTS")
    printf -- '--- %s/%s mutants killed ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}
# ---------------------------------------------------------------- main ----------------------------------------------
ARGS_SEEN="$*"
case "${1:-}" in
    --self-test) self_test; exit $? ;;
    --mutants) mutants; exit $? ;;
    --producers) producers_report "$LANES" .; exit $? ;;
    --install) shift; install_timer "$@"; exit $? ;;
    --probe-no-token) no_token && echo "no-token: clear"; exit $? ;;
esac
FROM=""; NOW=""; OUTDIR="${OUT:-}"; INBOXF="${INBOX:-}"
# a planted fault is a drill: its line goes to a throwaway inbox, never the one the caller named
if [ -n "${NIGHTLY_TRAIN_FAULT:-}" ]; then INBOXF="$(mktemp)" || exit 3; DRILL=1; else DRILL=""; fi
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUTDIR="${2:-}"; shift 2 ;;
        --inbox) [ -n "$DRILL" ] || INBOXF="${2:-}"; shift 2 ;;
        --from) FROM="${2:-}"; shift 2 ;;
        --pinned) PINNED=1; shift ;;
        --exit-verdict) EXIT_VERDICT=1; shift ;;
        --now) NOW="${2:-}"; shift 2 ;;
        --commit) COMMIT="${2:-}"; [ -n "$COMMIT" ] || caller_error "--commit needs a commit id"; shift 2 ;;
        --in-run) INRUN="${2:-}"; [ -n "$INRUN" ] || caller_error "--in-run needs a run id"; shift 2 ;;
        *) caller_error "unknown argument $1" ;;
    esac
done
[ -n "$OUTDIR" ] || caller_error "--out DIR (or OUT) is required"
[ -z "$FROM" ] || [ -d "$FROM" ] || caller_error "--from $FROM is not a directory"
[ -z "$COMMIT" ] || [[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || caller_error "--commit must be a 40-hex commit id"
[ -z "$INRUN" ] || [ -n "$COMMIT" ] || caller_error "--in-run RUN needs --commit C: the run's lane jobs are read for C"
[ -z "$INRUN" ] || [[ "$INRUN" =~ ^[1-9][0-9]*$ ]] || caller_error "--in-run must be a run id"
[ -n "$NOW" ] || NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
[[ "$NOW" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] || caller_error "--now must be YYYY-MM-DDTHH:MM:SSZ"
run_train "$FROM"
