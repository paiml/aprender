# ORDER 146: judges one workflow file. Driven by check-pr-runner-labels.sh (awk -v wf=<name> -f this file <file>).
# A job runs on pull_request (or pull_request_target) unless its `if:` names push, merge_group, schedule or
# workflow_dispatch and never the pull_request event (a `github.event.pull_request.draft` read is not the event). Such a job must not land on clean-room; its PR branch must be the tier2
# side of a runs-on expression. intel-labelled jobs are host-state and exempt. A release/tag workflow keeps clean-room
# on every job. Triggers parse as block map, list, scalar and flow forms, on the `on:` line or the lines after it,
# with quoted or unquoted keys. FAIL CLOSED: a file with no parseable trigger or no parseable jobs is red.
# Split with the Rust judge (falsification_pr_spot_labels.rs): this awk refuses only a LITERAL clean-room label on a PR-path job; that a PR-path `${{ matrix.labels }}` job reaches only the tier2 pool is judged by reaches_spot there.
# ALLOWLIST (round 7, FAIL CLOSED). A release/tag/publish/sign/attest job passes ONLY when runs-on is exactly the clean-room
# array (the in-tree clean-room literals, plus the one macOS mini-builder release lane), or exactly ${{ fromJSON(matrix.labels) }} / ${{ matrix.labels }} with EVERY matrix labels row exactly one of the
# allowed arrays below. Arrays are compared after stripping quotes and blanks. Anything else is refused.
function allowed_row(nv) { return nv == "[self-hosted,Linux,X64,clean-room]" || nv == "[self-hosted,Linux,X64,cuda,yoga]" || nv == "[self-hosted,Linux,ARM64,cuda,gx10]" || nv == "[self-hosted,Linux,X64,cuda,yoga,ephemeral,docker]" || nv == "[self-hosted,Linux,ARM64,cuda,gx10,ephemeral,docker]" }
function stripq(s) { gsub(/["' \t]/, "", s); return s }
function is_cr(t,    n) { n = tolower(t); gsub(/["',\[\]]/, " ", n); gsub(/[ \t]+/, " ", n); n = trim(n); return n == "self-hosted linux x64 clean-room" || n == "self-hosted linux clean-room" || n == "self-hosted macos arm64 mini-builder" }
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
function reset_job() { jlab_cr = 0; inmatrix = 0; strat_open = 0; jlab_ok = 0; jlab_bad = 0; runs_on = ""; with_runs_on = ""; uses = ""; if_text = ""; ifmode = 0; rmode = 0; name_text = "" }
function judge_job(    excl, pr, target, release) {
    release = is_release_file()
    # push-only only when EVERY `||` term is itself a non-PR event test: an `|| always()` or `|| draft == false` tail lets the job run on pull_request
    excl = (if_text ~ /event_name == 'push'|event_name == 'merge_group'|event_name == 'schedule'|event_name == 'workflow_dispatch'/) && (if_text !~ /event_name == 'pull_request'|event_name != 'push'/)
    if (excl) { nt = split(if_text, terms, /\|\|/); for (ti = 1; ti <= nt; ti++) if (terms[ti] !~ /event_name == 'push'|event_name == 'merge_group'|event_name == 'schedule'|event_name == 'workflow_dispatch'/) excl = 0 }
    # a reusable workflow (workflow_call) runs on its caller's event: judge its jobs as PR-path unless the file is a release
    # callee-only reusable workflow (no schedule, push or dispatch trigger) runs on its caller's event: judge it as PR-path
    callee_only = has_trig("workflow_call") && !has_trig("schedule") && !has_trig("push") && !has_trig("workflow_dispatch") && !release
    pr = (pr_trig() || callee_only) && !excl
    target = (runs_on != "") ? runs_on : with_runs_on
    if (release && is_cr(target) && tolower(target) ~ /clean-room/) seen_clean = 1
    # fail closed: keywords match as case-insensitive SUBSTRINGS anywhere in the job id; only the exact ids in rel_exempt are not release jobs
    # exemptions (exact, never a pattern): design, assign, stage, staging, vintage (contain 'sign'/'tag' but are not release jobs)
    rel_job = (tolower(job) ~ /(release|publish|sign|tag|attest)/) && !(tolower(job) in rel_exempt)
    # the display `name:` is judged too (same keywords, exempt words removed first), so a job keyed `ship` named "Publish crate" is a release job
    nm = tolower(name_text); gsub(/design|assign|staging|stage|vintage/, " ", nm)
    if (nm ~ /(release|publish|sign|tag|attest)/) rel_job = 1
    if (target == "") {
        if (pr && uses == "") bad(job, "no runs-on and no uses, cannot judge")
        # allowlist: a release job with no runs-on (job-level uses delegating to an unjudged callee, or nothing) is refused
        if ((release || rel_job) && !(pr && uses == "")) bad(job, "release job has no runs-on (job-level uses: " uses " delegates to an unjudged callee): refused")
        return
    }
    if (pr) npr++
    # a reusable caller with a LITERAL runs_on (no expression) on a workflow that also runs on push, tags, merge_group, schedule or dispatch: the same label runs on those events too, so push to main scans tier2 and a tag never reaches clean-room (review #7781 defect 1)
    if (with_runs_on != "" && runs_on == "" && with_runs_on !~ /[$][{][{]/ && tolower(with_runs_on) !~ /clean-room/ && !is_intel(with_runs_on) && !excl && (has_trig("push") || has_trig("tags") || has_trig("merge_group") || has_trig("schedule") || has_trig("workflow_dispatch") || has_trig("release")))
        bad(job, "unconditional literal reusable runs_on on a push/tag path: " with_runs_on)
    # a PR-path job whose runs-on is a matrix expression with a clean-room row lands on clean-room for pull_request (round 12)
    if (pr && jlab_cr > 0 && target ~ /matrix[.]/ && !is_intel(target) && !pr_tier2(target))
        bad(job, "matrix row names clean-room on a pull_request job: " target)
    # a job-level `strategy:` flow map whose { is not closed on its own line hides its matrix rows on later lines: fail closed on a PR-path matrix job (round 14)
    if (pr && strat_open && target ~ /matrix[.]/)
        bad(job, "strategy flow map not closed on its own line on a pull_request matrix job (rows unreadable; use block form): " target)
    if (pr && tolower(target) ~ /clean-room/ && !is_intel(target) && !pr_tier2(target))
        bad(job, "lands on clean-room for pull_request: " target)
    # every job of a release/tag workflow, and every job NAMED release/publish/sign/tag/attest anywhere: ALLOWLIST (see top).
    # No intel/macOS exemption: a release job off the allowlist is refused. Matrix labels rows are checked as they are read
    # (jlab_bad); an indirect or empty matrix has no visible rows (jlab_ok == 0) and is refused.
    if ((release || rel_job) && !is_cr(target)) {
        if (trim(target) ~ /^[$][{][{] *(fromJSON[(] *)?matrix[.]labels *[)]? *[}][}]$/) {
            if (jlab_bad == 0 && jlab_ok == 0) bad(job, "release matrix labels are not visible in this file (indirect or empty matrix): refused")
            else if (jlab_bad > 0) bad(job, "release matrix has a row that is not exactly an allowlisted label array (or a non-labels key, flow row, multi-line value)")
        } else bad(job, "release job runs-on is not the clean-room array or matrix.labels: " target)
    }
}
# a general CI file (also on pull_request) that merely builds on a v* tag push (ci.yml coverage_on: tag) is not a release file; named/release-triggered files and tag-only files are
function is_release_file() { return (wf ~ /^(release|binary-release|rc-cut)\.ya?ml$/) || has_trig("release") || (has_trig("tags") && !pr_trig()) }
BEGIN { rel_exempt["design"]; rel_exempt["assign"]; rel_exempt["stage"]; rel_exempt["staging"]; rel_exempt["vintage"]; nbad = 0; npr = 0; njobs = 0; ntrig = 0; seen_clean = 0; triggers = ""; job = ""; in_on = 0; in_jobs = 0; reset_job() }
# every labels:/runner:/runs_on:/os: entry must name "cuda" or "clean-room" as an exact quoted label, and no burst-* seat
# matrix-item keys only (6+ spaces of indent; job-level runs-on at 4 is judged by the normal rules).
# Every such line, literal or ${{ }} expression, must name a quoted cuda or clean-room label and never a burst seat.
# Block form (key at line start, 6+ indent) and flow-map form (`{ labels: ... }` / `, labels: ...` anywhere on the line), quoted or bare key.
# Track the job's strategy.matrix block (key at indent 6, contents deeper): only labels lines INSIDE it count as visible matrix labels.
/^[ \t]*[^ \t#]/ { ind = match($0, /[^ ]/) - 1; if (ind <= 6) inmatrix = ($0 ~ /^ {6}["\']?matrix["\']?[ \t]*:/) }
inmatrix && tolower($0) ~ /clean-room/ { jlab_cr++ }
# inline flow-map strategy (`strategy: {matrix: {labels: [[..clean-room]]}}` on one line, job level indent 4): the matrix rows are on this line
/^ {4}["\']?strategy["\']?[ \t]*:.*matrix/ && tolower($0) ~ /clean-room/ { jlab_cr++ }
/^ {4}["\']?strategy["\']?[ \t]*:[ \t]*[{]/ { t = $0; o = gsub(/[{]/, "", t); c = gsub(/[}]/, "", t); if (o != c) strat_open = 1 }
inmatrix && (/^ {6,}(- +)?["\']?(labels|runner|runs[-_]on|os)["\']?[ \t]*:/ || /[{,] *["\']?(labels|runner|runs[-_]on|os)["\']?[ \t]*:/) {
    # allowlist: only a block-form `labels:` key whose whole single-line value is an allowlisted array counts; every other key, flow row, comment-bearing or multi-line value is refused
    v = $0; sub(/^[^:]*:/, "", v); sub(/[ \t]+#.*$/, "", v)
    if ($0 ~ /^ {6,}(- +)?["\']?labels["\']?[ \t]*:/ && allowed_row(stripq(v))) jlab_ok++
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
in_jobs && /^  ["']?[A-Za-z0-9_.-]+["']?[ \t]*:/ {
    if (job != "") judge_job()
    job = $0; sub(/^  /, "", job); sub(/[ \t]*:.*$/, "", job); gsub(/["']/, "", job)
    njobs++
    reset_job()
    next
}
job != "" {
    if (ifmode) { if ($0 ~ /^      /) { if_text = if_text " " trim($0); next } ; ifmode = 0 }
    if (rmode) { if ($0 ~ /^      - /) { t = $0; sub(/^      - /, "", t); runs_on = runs_on " " unq(t); next }; rmode = 0 }
    if ($0 ~ /^    if:/) { v = $0; sub(/^    if:/, "", v); v = trim(v); if (v ~ /^[>|]/) { ifmode = 1; v = "" }; if_text = v; next }
    if ($0 ~ /^    name:/) { v = $0; sub(/^    name:/, "", v); sub(/[ \t]+#.*$/, "", v); name_text = unq(v); next }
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
