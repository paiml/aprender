# ORDER 146: judges one workflow file. Driven by check-pr-runner-labels.sh (awk -v wf=<name> -f this file <file>).
# A job runs on pull_request (or pull_request_target) unless its `if:` names push, merge_group, schedule or
# workflow_dispatch and never the pull_request event (a `github.event.pull_request.draft` read is not the event). Such a job must not land on clean-room; its PR branch must be the tier2
# side of a runs-on expression. intel-labelled jobs are host-state and exempt. A release/tag workflow keeps clean-room
# on every job. Triggers parse as block map, list, scalar and flow forms, on the `on:` line or the lines after it,
# with quoted or unquoted keys. FAIL CLOSED: a file with no parseable trigger or no parseable jobs is red.
# Split with the Rust judge (falsification_pr_spot_labels.rs): this awk refuses only a LITERAL clean-room label on a PR-path job; that a PR-path `${{ matrix.labels }}` job reaches only the tier2 pool is judged by reaches_spot there.
function trim(s) { sub(/^[ \t]+/, "", s); sub(/[ \t]+$/, "", s); return s }
function unq(s) {
    s = trim(s)
    if (s ~ /^'.*'$/ || s ~ /^".*"$/) s = substr(s, 2, length(s) - 2)
    return s
}
# Top-level key of a column-0 line: optional quotes, name, colon. Returns "" when the line is not a key.
function key_of(line,    k) {
    if (match(line, /^["']?[A-Za-z_]+["']?:/) == 0) return ""
    k = substr(line, RSTART, RLENGTH - 1)
    gsub(/["']/, "", k)
    return k
}
function add_trigger(t) { if (t ~ /^[a-z_]+$/) { triggers = triggers " " t; ntrig++ } }
# Tokens of a trigger fragment: a scalar, a list item, or a flow list/map (on the `on:` line or the next line).
function scan_triggers(s,    n, parts, i) {
    sub(/#.*$/, "", s)
    gsub(/[\[\],{}:"']/, " ", s)
    n = split(s, parts, /[ \t]+/)
    for (i = 1; i <= n; i++) add_trigger(parts[i])
}
function has_trig(t) { return index(" " triggers " ", " " t " ") > 0 }
function pr_trig() { return has_trig("pull_request") || has_trig("pull_request_target") }
function is_intel(s) { return s ~ /(^|[^a-zA-Z0-9-])intel([^a-zA-Z0-9-]|$)/ }
function pr_tier2(s) { return s ~ /event_name == 'pull_request' && (fromJSON\()?'[^']*tier2[^']*'/ }
function bad(j, why) { printf "FAIL %s: job %s: %s\n", wf, j, why; nbad++ }
function reset_job() { inmatrix = 0; jlab_ok = 0; jlab_bad = 0; runs_on = ""; with_runs_on = ""; uses = ""; if_text = ""; ifmode = 0; rmode = 0 }
function judge_job(    excl, pr, target, release) {
    release = is_release_file()
    excl = (if_text ~ /event_name == 'push'|event_name == 'merge_group'|event_name == 'schedule'|event_name == 'workflow_dispatch'/) && (if_text !~ /event_name == 'pull_request'|event_name != 'push'/)
    # a reusable workflow (workflow_call) runs on its caller's event: judge its jobs as PR-path unless the file is a release
    # callee-only reusable workflow (no schedule, push or dispatch trigger) runs on its caller's event: judge it as PR-path
    callee_only = has_trig("workflow_call") && !has_trig("schedule") && !has_trig("push") && !has_trig("workflow_dispatch") && !release
    pr = (pr_trig() || callee_only) && !excl
    target = (runs_on != "") ? runs_on : with_runs_on
    if (release && target ~ /clean-room/) seen_clean = 1
    if (target == "") {
        if (pr && uses == "") bad(job, "no runs-on and no uses, cannot judge")
        return
    }
    if (pr) npr++
    # a reusable caller with a LITERAL runs_on (no expression) on a workflow that also runs on push, tags, merge_group, schedule or dispatch: the same label runs on those events too, so push to main scans tier2 and a tag never reaches clean-room (review #7781 defect 1)
    if (with_runs_on != "" && runs_on == "" && with_runs_on !~ /[$][{][{]/ && with_runs_on !~ /clean-room/ && !is_intel(with_runs_on) && !excl && (has_trig("push") || has_trig("tags") || has_trig("merge_group") || has_trig("schedule") || has_trig("workflow_dispatch") || has_trig("release")))
        bad(job, "unconditional literal reusable runs_on on a push/tag path: " with_runs_on)
    if (pr && target ~ /clean-room/ && !is_intel(target) && !pr_tier2(target))
        bad(job, "lands on clean-room for pull_request: " target)
    # every job of a release/tag workflow, and every job NAMED release/publish/sign/tag/attest anywhere, stays on clean-room.
    # Exempt: intel host-state, macOS builds, and matrix-driven GPU release lanes (binary-release.yml runs cuda on yoga/gx10
    # through matrix.labels; ONLY the key `labels` is exempt, any other matrix key falls to the not-on-clean-room refusal). The matrix exemption is a policy question for an operator ruling, not settled here.
    # word match, so design/assign/staging/prerelease do not count as sign/tag/release
    # word-start prefix, so signing/publishing/releasing match; design/staging/prerelease do not (fail closed on -ature etc.)
    rel_job = (tolower(job) ~ /(^|[^a-z])(release|releas|publish|sign|tag|attest)[a-z]*/)
    if ((release || rel_job) && !pr && target !~ /clean-room/ && !is_intel(target) && tolower(target) !~ /macos/) {
        # matrix-driven release lane: exempt only while every labels: entry in the file names cuda or clean-room (END checks)
        # the WHOLE runs-on must be exactly ${{ fromJSON(matrix.labels) }} or ${{ matrix.labels }}: no fallback (||), no literal sibling label, no other key
        # FAIL CLOSED: the labels must be VISIBLE in this job: at least one single-line labels: entry naming cuda or clean-room
        # and none naming a burst seat or spanning lines. An indirect matrix (fromJSON(needs.*), an expression `include:`) has none: red.
        if (trim(target) ~ /^[$][{][{] *(fromJSON[(] *)?matrix[.]labels *[)]? *[}][}]$/) {
            if (jlab_ok == 0) bad(job, "release matrix labels are not visible in this file (indirect or empty matrix): refused")
            else if (jlab_bad > 0) bad(job, "release matrix has a labels: entry naming neither cuda nor clean-room, a burst seat, or spanning lines")
        } else bad(job, "release job is not on clean-room: " target)
    }
}
function is_release_file() { return (wf ~ /^(release|binary-release|rc-cut)\.ya?ml$/) || has_trig("release") || has_trig("tags") }
BEGIN { nbad = 0; npr = 0; njobs = 0; ntrig = 0; seen_clean = 0; triggers = ""; job = ""; in_on = 0; in_jobs = 0; reset_job() }
# every labels:/runner:/runs_on:/os: entry must name "cuda" or "clean-room" as an exact quoted label, and no burst-* seat
# matrix-item keys only (6+ spaces of indent; job-level runs-on at 4 is judged by the normal rules).
# Every such line, literal or ${{ }} expression, must name a quoted cuda or clean-room label and never a burst seat.
# Block form (key at line start, 6+ indent) and flow-map form (`{ labels: ... }` / `, labels: ...` anywhere on the line), quoted or bare key.
# Track the job's strategy.matrix block (key at indent 6, contents deeper): only labels lines INSIDE it count as visible matrix labels.
/^[ \t]*[^ \t#]/ { ind = match($0, /[^ ]/) - 1; if (ind <= 6) inmatrix = ($0 ~ /^ {6}["\']?matrix["\']?[ \t]*:/) }
inmatrix && (/^ {6,}(- +)?["\']?(labels|runner|runs[-_]on|os)["\']?[ \t]*:/ || /[{,] *["\']?(labels|runner|runs[-_]on|os)["\']?[ \t]*:/) {
    # value after the key: a `[` with no `]` on the line (multi-line flow sequence), or nothing / a block scalar (block sequence), cannot be read line by line
    v = $0; sub(/^[^:]*:/, "", v); v = trim(v)
    if ($0 ~ /"(cuda|clean-room)"/ && tolower($0) !~ /burst/ && v !~ /^\[[^\]]*$/ && v !~ /^([|>].*)?$/) jlab_ok++
    else jlab_bad++
}
# column-0 line that is not blank and not a comment: a top-level key
/^[^ \t#]/ {
    inmatrix = 0
    if (job != "") { judge_job(); job = "" }
    k = key_of($0)
    in_on = (k == "on")
    in_jobs = (k == "jobs")
    if (in_on) scan_triggers(substr($0, index($0, ":") + 1))
    next
}
/^[ \t]*(#.*)?$/ { next }
in_on {
    # list item, or a flow list/map on its own line
    if ($0 ~ /^[ \t]+-[ \t]/ || $0 ~ /^[ \t]+[\[{]/) { scan_triggers($0); next }
    # push: tags: is a tag-triggered release, whatever the file is called
    if ($0 ~ /^    ["']?tags["']?:/) add_trigger("tags")
    # map key at the first indent: block form, quoted or not
    if ($0 ~ /^  ["']?[A-Za-z_]+["']?:/) {
        t = $0; sub(/^  /, "", t); sub(/:.*$/, "", t); gsub(/["']/, "", t); add_trigger(t)
    }
    next
}
in_jobs && /^  ["']?[A-Za-z0-9_.-]+["']?:/ {
    if (job != "") judge_job()
    job = $0; sub(/^  /, "", job); sub(/:.*$/, "", job); gsub(/["']/, "", job)
    njobs++
    reset_job()
    next
}
job != "" {
    if (ifmode) { if ($0 ~ /^      /) { if_text = if_text " " trim($0); next } ; ifmode = 0 }
    if (rmode) { if ($0 ~ /^      - /) { t = $0; sub(/^      - /, "", t); runs_on = runs_on " " unq(t); next }; rmode = 0 }
    if ($0 ~ /^    if:/) { v = $0; sub(/^    if:/, "", v); v = trim(v); if (v ~ /^[>|]/) { ifmode = 1; v = "" }; if_text = v; next }
    if ($0 ~ /^    uses:/) { v = $0; sub(/^    uses:/, "", v); uses = trim(v); next }
    if ($0 ~ /^    runs-on:/) { v = $0; sub(/^    runs-on:/, "", v); v = trim(v); if (v == "") { rmode = 1; runs_on = "" } else runs_on = unq(v); next }
    if ($0 ~ /^      runs_on:/) { v = $0; sub(/^      runs_on:/, "", v); with_runs_on = unq(v); next }
}
END {
    if (job != "") judge_job()
    if (ntrig == 0) bad("(file)", "no parseable on: trigger (fail closed)")
    if (njobs == 0) bad("(file)", "no parseable jobs: block (fail closed)")
    if (is_release_file() && !seen_clean) bad("(file)", "release workflow has no clean-room job")
    if (nbad > 0) exit 1
}
