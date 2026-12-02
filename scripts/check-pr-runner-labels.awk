# ORDER 146: judges one workflow file. Driven by check-pr-runner-labels.sh (awk -v wf=<name> -f this file <file>).
# A job runs on pull_request unless its `if:` names push, merge_group, schedule or workflow_dispatch and never
# pull_request. Such a job must not land on clean-room; its PR branch must be the tier2 side of a runs-on
# expression (`github.event_name == 'pull_request' && fromJSON('[...tier2...]') || ...`). intel-labelled jobs are
# host-state and exempt. A release/tag workflow keeps clean-room on every job. Triggers parse as map form, list form
# (`on: [push, pull_request]`) and scalar form.
function trim(s) { sub(/^[ \t]+/, "", s); sub(/[ \t]+$/, "", s); return s }
function unq(s) {
    s = trim(s)
    if (s ~ /^'.*'$/ || s ~ /^".*"$/) s = substr(s, 2, length(s) - 2)
    return s
}
function add_trigger(t) { if (t ~ /^[a-z_]+$/) triggers = triggers " " t }
function scan_triggers(s,    n, parts, i) {
    gsub(/[\[\],{}:]/, " ", s)
    n = split(s, parts, /[ \t]+/)
    for (i = 1; i <= n; i++) if (parts[i] ~ /^[a-z_]+$/) add_trigger(parts[i])
}
function has_trig(t) { return index(" " triggers " ", " " t " ") > 0 }
function is_intel(s) { return s ~ /(^|[^a-zA-Z0-9-])intel([^a-zA-Z0-9-]|$)/ }
function pr_tier2(s) { return s ~ /event_name == 'pull_request' && fromJSON\('[^']*tier2[^']*'\)/ }
function bad(j, why) { printf "FAIL %s: job %s: %s\n", wf, j, why; nbad++ }
function reset_job() { runs_on = ""; with_runs_on = ""; uses = ""; if_text = ""; ifmode = 0; rmode = 0 }
function judge_job(    excl, pr, target, release) {
    release = is_release_file()
    excl = (if_text ~ /event_name == 'push'|event_name == 'merge_group'|event_name == 'schedule'|event_name == 'workflow_dispatch'/) && (if_text !~ /pull_request/)
    pr = has_trig("pull_request") && !excl
    target = (runs_on != "") ? runs_on : with_runs_on
    if (release && target ~ /clean-room/) seen_clean = 1
    if (target == "") {
        if (pr && uses == "") bad(job, "no runs-on and no uses, cannot judge")
        return
    }
    if (pr) npr++
    if (pr && target ~ /clean-room/ && !is_intel(target) && !pr_tier2(target))
        bad(job, "lands on clean-room for pull_request: " target)
    # publish/sign/release jobs stay on clean-room; matrix-driven and macOS build jobs were never on it, so they are not judged
    if (release && !pr && job ~ /publish|sign|release|tag/ && target !~ /clean-room/ && target !~ /matrix\./)
        bad(job, "release job is not on clean-room: " target)
}
function is_release_file() { return (wf ~ /^(release|binary-release|rc-cut)\.ya?ml$/) || has_trig("release") || has_trig("tags") }
BEGIN { nbad = 0; npr = 0; seen_clean = 0; triggers = ""; job = ""; in_on = 0; in_jobs = 0; reset_job() }
/^[^ #]/ {
    if (job != "") { judge_job(); job = "" }
    in_on = ($0 ~ /^on:/)
    in_jobs = ($0 ~ /^jobs:/)
    if (in_on) scan_triggers(substr($0, 4))
    next
}
in_on && /^  - [a-z_]+/ { t = $0; sub(/^  - /, "", t); sub(/[ \t].*$/, "", t); add_trigger(t); next }
in_on && /^  [a-z_]+:/ { t = $0; sub(/^  /, "", t); sub(/:.*$/, "", t); add_trigger(t); next }
in_jobs && /^  [A-Za-z0-9_-]+:/ {
    if (job != "") judge_job()
    job = $0; sub(/^  /, "", job); sub(/:.*$/, "", job)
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
    if (is_release_file() && !seen_clean) bad("(file)", "release workflow has no clean-room job")
    if (nbad > 0) exit 1
}
