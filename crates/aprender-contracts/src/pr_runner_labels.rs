//! The PR runner-label judge: the single decision behind `scripts/check-pr-runner-labels.sh` (ORDER 146).
//!
//! Every `.yml` / `.yaml` under a workflows directory is parsed with serde_yaml (serde_norway), so
//! comments, quoting, block and flow forms and list shapes resolve before anything is judged. A file
//! or a shape this judge cannot model is RED (fail closed). Nothing here reads raw lines.
//!
//! Rules, per job:
//!  - a job runs on `pull_request` when the file has a pull_request / pull_request_target trigger, or
//!    the file is a callee-only reusable workflow, unless its `if:` is a push / merge_group / schedule /
//!    dispatch test in EVERY `||` term;
//!  - a PR-path job must not land on clean-room: a literal label, or a matrix row naming it. An intel
//!    host and a `tier2` label under a `pull_request` event expression are the only exemptions;
//!  - a release job (a release / tag workflow, or a job id or name naming release, publish, sign, tag
//!    or attest) runs on the exact clean-room array, or on `matrix.labels` whose every row is an
//!    allowlisted array. A release workflow has at least one clean-room job;
//!  - a reusable caller's literal `runs_on` on a push or tag path is refused.

use serde_yaml::{Mapping, Value};
use std::fs;
use std::path::Path;

const RELEASE_FILES: [&str; 3] = ["release.yml", "binary-release.yml", "rc-cut.yml"];
const RELEASE_WORDS: [&str; 5] = ["release", "publish", "sign", "tag", "attest"];
const EXEMPT_JOB_IDS: [&str; 5] = ["design", "assign", "stage", "staging", "vintage"];
const NAME_NOISE: [&str; 5] = ["design", "assign", "staging", "stage", "vintage"];
const NON_PR_EVENTS: [&str; 4] = [
    "event_name == 'push'",
    "event_name == 'merge_group'",
    "event_name == 'schedule'",
    "event_name == 'workflow_dispatch'",
];
const CLEAN_ROOM_ARRAYS: [&[&str]; 3] = [
    &["self-hosted", "linux", "x64", "clean-room"],
    &["self-hosted", "linux", "clean-room"],
    &["self-hosted", "macos", "arm64", "mini-builder"],
];
const ALLOWED_MATRIX_ROWS: [&[&str]; 5] = [
    &["self-hosted", "linux", "x64", "clean-room"],
    &["self-hosted", "linux", "x64", "cuda", "yoga"],
    &["self-hosted", "linux", "arm64", "cuda", "gx10"],
    &[
        "self-hosted",
        "linux",
        "x64",
        "cuda",
        "yoga",
        "ephemeral",
        "docker",
    ],
    &[
        "self-hosted",
        "linux",
        "arm64",
        "cuda",
        "gx10",
        "ephemeral",
        "docker",
    ],
];
const MATRIX_LABEL_KEYS: [&str; 5] = ["labels", "runner", "runs-on", "runs_on", "os"];
/// GitHub `on:` event names this judge models. An unknown name (an expression, a typo) is refused.
const KNOWN_EVENTS: [&str; 38] = [
    "push",
    "pull_request",
    "pull_request_target",
    "pull_request_review",
    "pull_request_review_comment",
    "workflow_call",
    "workflow_dispatch",
    "workflow_run",
    "schedule",
    "release",
    "tags",
    "merge_group",
    "issues",
    "issue_comment",
    "label",
    "milestone",
    "discussion",
    "discussion_comment",
    "create",
    "delete",
    "fork",
    "gollum",
    "watch",
    "repository_dispatch",
    "page_build",
    "public",
    "check_run",
    "check_suite",
    "deployment",
    "deployment_status",
    "project",
    "project_card",
    "project_column",
    "registry_package",
    "status",
    "member",
    "package",
    "branch_protection_rule",
];
const PUSH_OR_TAG_TRIGGERS: [&str; 6] = [
    "push",
    "tags",
    "merge_group",
    "schedule",
    "workflow_dispatch",
    "release",
];

/// Judges every workflow under `dir`. `Ok(n)` is the number of files judged; `Err` carries one
/// `FAIL <file>: job <id>: <reason>` line per violation, or the reason the directory cannot be judged.
pub fn judge_dir(dir: &Path) -> Result<usize, Vec<String>> {
    let entries =
        fs::read_dir(dir).map_err(|e| vec![format!("FAIL {}: unreadable: {e}", dir.display())])?;
    let mut files: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"))
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(vec![format!("FAIL no workflows under {}", dir.display())]);
    }
    let mut why = Vec::new();
    for f in &files {
        let wf = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match fs::read_to_string(f) {
            Ok(text) => why.extend(judge_text(&wf, &text)),
            Err(e) => why.push(format!("FAIL {wf}: (file): unreadable: {e}")),
        }
    }
    if why.is_empty() {
        Ok(files.len())
    } else {
        Err(why)
    }
}

/// Judges one workflow document named `wf`. Returns the `FAIL` lines; empty means the file passes.
pub fn judge_text(wf: &str, text: &str) -> Vec<String> {
    let doc: Value = match serde_yaml::from_str(text) {
        Ok(d) => d,
        Err(e) => return vec![file_fail(wf, &format!("does not parse (fail closed): {e}"))],
    };
    let Value::Mapping(top) = &doc else {
        return vec![file_fail(wf, "document is not a mapping (fail closed)")];
    };
    let triggers = match triggers(top) {
        Ok(t) => t,
        Err(why) => return vec![file_fail(wf, &why)],
    };
    let cx = file_ctx(wf, &triggers);
    let jobs = match get(top, "jobs") {
        Some(Value::Mapping(j)) if !j.is_empty() => j,
        _ => return vec![file_fail(wf, "no parseable jobs: block (fail closed)")],
    };
    let (mut out, seen_clean) = judge_jobs(&cx, jobs);
    if cx.release_file && !seen_clean {
        out.push(file_fail(wf, "release workflow has no clean-room job"));
    }
    out
}

/// The file-level facts every job is judged against, derived from the trigger names.
fn file_ctx<'a>(wf: &'a str, triggers: &'a [String]) -> FileCtx<'a> {
    let pr_trig = has(triggers, "pull_request") || has(triggers, "pull_request_target");
    let release_file = RELEASE_FILES.contains(&wf)
        || has(triggers, "release")
        || (has(triggers, "tags") && !pr_trig);
    let callee_only = has(triggers, "workflow_call")
        && !has(triggers, "schedule")
        && !has(triggers, "push")
        && !has(triggers, "workflow_dispatch")
        && !release_file;
    FileCtx {
        wf,
        triggers,
        pr_trig,
        callee_only,
        release_file,
    }
}

/// Judges every job. Returns the FAIL lines and whether any release job is on clean-room.
fn judge_jobs(cx: &FileCtx, jobs: &Mapping) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut seen_clean = false;
    for (k, v) in jobs {
        let Some(id) = k.as_str() else {
            out.push(job_fail(cx.wf, "(non-string job id)", "cannot judge"));
            continue;
        };
        let Value::Mapping(job) = v else {
            out.push(job_fail(cx.wf, id, "job is not a mapping, cannot judge"));
            continue;
        };
        match judge_job(cx, id, job) {
            Ok((fails, clean)) => {
                out.extend(fails);
                seen_clean |= clean;
            }
            Err(why) => out.push(job_fail(cx.wf, id, &why)),
        }
    }
    (out, seen_clean)
}

struct FileCtx<'a> {
    wf: &'a str,
    triggers: &'a [String],
    pr_trig: bool,
    callee_only: bool,
    release_file: bool,
}

impl FileCtx<'_> {
    fn has(&self, t: &str) -> bool {
        has(self.triggers, t)
    }
}

fn file_fail(wf: &str, why: &str) -> String {
    format!("FAIL {wf}: job (file): {why}")
}

fn job_fail(wf: &str, id: &str, why: &str) -> String {
    format!("FAIL {wf}: job {id}: {why}")
}

fn has(triggers: &[String], t: &str) -> bool {
    triggers.iter().any(|x| x == t)
}

/// The workflow's trigger names: the keys of a mapping `on:`, the items of a list or the scalar itself.
/// `push: { tags: … }` also names `tags`. Nested keys (branches, inputs, options) are not triggers.
fn triggers(top: &Mapping) -> Result<Vec<String>, String> {
    const NO_TRIGGER: &str = "no parseable on: trigger (fail closed)";
    // a trigger name must be a GitHub event this judge knows; an expression or a typo fails closed
    let known = |name: &str| -> Result<String, String> {
        if KNOWN_EVENTS.contains(&name) {
            Ok(name.to_string())
        } else {
            Err(format!("unknown on: trigger {name:?} (fail closed)"))
        }
    };
    let on = get(top, "on").ok_or_else(|| NO_TRIGGER.to_string())?;
    let mut out = Vec::new();
    match on {
        Value::String(s) => out.push(known(s)?),
        Value::Sequence(items) => {
            for i in items {
                let s = i.as_str().ok_or_else(|| NO_TRIGGER.to_string())?;
                out.push(known(s)?);
            }
        }
        Value::Mapping(m) => {
            for (k, v) in m {
                let name = k.as_str().ok_or_else(|| NO_TRIGGER.to_string())?;
                out.push(known(name)?);
                if let ("push", Value::Mapping(pm)) = (name, v) {
                    if get(pm, "tags").is_some() {
                        out.push("tags".to_string());
                    }
                }
            }
        }
        _ => return Err(NO_TRIGGER.to_string()),
    }
    if out.is_empty() {
        return Err(NO_TRIGGER.to_string());
    }
    Ok(out)
}

/// The job-level inputs `judge_job` reads, parsed once.
struct JobIn {
    if_text: String,
    name_text: String,
    uses_present: bool,
    runs_on: Option<String>,
    with_runs_on: Option<String>,
}

fn job_in(job: &Mapping) -> Result<JobIn, String> {
    let if_text = match get(job, "if") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(_) => return Err("if: is not a scalar, cannot judge".to_string()),
    };
    let name_text = get(job, "name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let uses_present = get(job, "uses").is_some();
    let runs_on = match get(job, "runs-on") {
        None => None,
        Some(v) => non_empty(runs_on_text(v)?),
    };
    let with_runs_on = match get(job, "with") {
        Some(Value::Mapping(w)) => match get(w, "runs_on") {
            None => None,
            Some(v) => non_empty(runs_on_text(v)?),
        },
        _ => None,
    };
    Ok(JobIn {
        if_text,
        name_text,
        uses_present,
        runs_on,
        with_runs_on,
    })
}

/// A job with no runs-on of its own has no literal pool to judge: a PR job must delegate with `uses:`, and a
/// release job with no runs-on is refused unless it is a PR job that delegates.
fn no_target_fails(cx: &FileCtx, id: &str, input: &JobIn, pr: bool, rel: bool) -> Vec<String> {
    let mut fails = Vec::new();
    if pr && !input.uses_present {
        fails.push(job_fail(cx.wf, id, "no runs-on and no uses, cannot judge"));
    }
    if (cx.release_file || rel) && !(pr && !input.uses_present) {
        fails.push(job_fail(
            cx.wf,
            id,
            "release job has no runs-on (job-level uses delegates to an unjudged callee): refused",
        ));
    }
    fails
}

/// A reusable caller's literal runs_on, with no job-level runs-on, lands on the same pool for every event.
fn reusable_literal_fail(cx: &FileCtx, id: &str, input: &JobIn, excl: bool) -> Option<String> {
    let (None, Some(w)) = (&input.runs_on, &input.with_runs_on) else {
        return None;
    };
    (!w.contains("${{")
        && !clean_room(w)
        && !intel(w)
        && !excl
        && PUSH_OR_TAG_TRIGGERS.iter().any(|t| cx.has(t)))
    .then(|| {
        job_fail(
            cx.wf,
            id,
            &format!("unconditional literal reusable runs_on on a push/tag path: {w}"),
        )
    })
}

/// A pull_request job that lands on clean-room: a matrix row naming clean-room, or a literal clean-room target.
fn pr_clean_room_fails(
    cx: &FileCtx,
    id: &str,
    target: &str,
    strategy_text: &str,
    pr: bool,
) -> Vec<String> {
    let mut fails = Vec::new();
    if !pr || intel(target) || pr_tier2(target) {
        return fails;
    }
    if target.to_lowercase().contains("matrix.") && strategy_text.contains("clean-room") {
        fails.push(job_fail(
            cx.wf,
            id,
            &format!("matrix row names clean-room on a pull_request job: {target}"),
        ));
    }
    if clean_room(target) {
        fails.push(job_fail(
            cx.wf,
            id,
            &format!("lands on clean-room for pull_request: {target}"),
        ));
    }
    fails
}

/// A release job runs on the exact clean-room array, or on matrix.labels with every row allowlisted.
fn release_target_fails(cx: &FileCtx, id: &str, job: &Mapping, target: &str) -> Vec<String> {
    if is_array(target, &CLEAN_ROOM_ARRAYS) {
        return Vec::new();
    }
    if !labels_expr(target) {
        return vec![job_fail(
            cx.wf,
            id,
            &format!("release job runs-on is not the clean-room array or matrix.labels: {target}"),
        )];
    }
    let (mut ok, mut rows_bad) = (0usize, 0usize);
    if let Some(Value::Mapping(st)) = get(job, "strategy") {
        if let Some(m) = get(st, "matrix") {
            matrix_rows(m, &mut ok, &mut rows_bad);
        }
    }
    if rows_bad == 0 && ok == 0 {
        vec![job_fail(
            cx.wf,
            id,
            "release matrix labels are not visible in this file (indirect or empty matrix): refused",
        )]
    } else if rows_bad > 0 {
        vec![job_fail(
            cx.wf,
            id,
            "release matrix has a row that is not exactly an allowlisted label array (or a non-labels key, flow row, multi-line value)",
        )]
    } else {
        Vec::new()
    }
}

/// The job's strategy block as lowercased text, every scalar included, for the clean-room word search.
fn strategy_text(job: &Mapping) -> String {
    get(job, "strategy")
        .map(|s| {
            let mut o = String::new();
            all_text(s, &mut o);
            o.to_lowercase()
        })
        .unwrap_or_default()
}

/// Judges one job. Returns its FAIL reasons and whether it is a release job on clean-room.
fn judge_job(cx: &FileCtx, id: &str, job: &Mapping) -> Result<(Vec<String>, bool), String> {
    let input = job_in(job)?;
    let excl = push_only(&input.if_text);
    let pr = (cx.pr_trig || cx.callee_only) && !excl;
    let rel = release_job(id, &input.name_text);
    let Some(target) = input.runs_on.clone().or_else(|| input.with_runs_on.clone()) else {
        return Ok((no_target_fails(cx, id, &input, pr, rel), false));
    };
    let clean = cx.release_file && is_array(&target, &CLEAN_ROOM_ARRAYS) && clean_room(&target);
    let mut fails: Vec<String> = reusable_literal_fail(cx, id, &input, excl)
        .into_iter()
        .collect();
    fails.extend(pr_clean_room_fails(
        cx,
        id,
        &target,
        &strategy_text(job),
        pr,
    ));
    if cx.release_file || rel {
        fails.extend(release_target_fails(cx, id, job, &target));
    }
    Ok((fails, clean))
}

/// `runs-on` as one judgeable text: a scalar as is, a list as its items joined by spaces.
/// A mapping or a non-string item is a shape this judge cannot model.
fn runs_on_text(v: &Value) -> Result<String, String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Sequence(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for i in items {
                parts.push(i.as_str().ok_or_else(|| {
                    "runs-on list holds a non-string item, cannot judge".to_string()
                })?);
            }
            Ok(parts.join(" "))
        }
        _ => Err("runs-on is not a scalar or a list, cannot judge".to_string()),
    }
}

fn non_empty(s: String) -> Option<String> {
    if s.trim().is_empty() {
        None
    } else {
        Some(s)
    }
}

/// True when every `||` term of `if:` is a non-PR event test, and the expression names no PR event.
fn push_only(if_text: &str) -> bool {
    let mentions_non_pr = NON_PR_EVENTS.iter().any(|e| if_text.contains(e));
    if !mentions_non_pr
        || if_text.contains("event_name == 'pull_request'")
        || if_text.contains("event_name != 'push'")
    {
        return false;
    }
    if_text
        .split("||")
        .all(|t| NON_PR_EVENTS.iter().any(|e| t.contains(e)))
}

/// A release job by id (a release word, outside the exempt ids) or by display name (exempt words removed first).
fn release_job(id: &str, name: &str) -> bool {
    let lid = id.to_lowercase();
    let by_id =
        RELEASE_WORDS.iter().any(|w| lid.contains(w)) && !EXEMPT_JOB_IDS.contains(&lid.as_str());
    let mut nm = name.to_lowercase();
    for noise in NAME_NOISE {
        nm = nm.replace(noise, " ");
    }
    by_id || RELEASE_WORDS.iter().any(|w| nm.contains(w))
}

/// Lowercase tokens: blanks, quotes, commas, brackets and braces separate them.
fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| {
            c.is_whitespace() || matches!(c, '\'' | '"' | ',' | '[' | ']' | '{' | '}' | '(' | ')')
        })
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// The text is exactly one of the arrays, label for label, in order, case-insensitively.
fn is_array(text: &str, arrays: &[&[&str]]) -> bool {
    let got = tokens(text);
    arrays
        .iter()
        .any(|a| got.len() == a.len() && got.iter().zip(a.iter()).all(|(g, w)| g == w))
}

/// A label equal to `label`. `${{ matrix.tier2 }}` carries the token `matrix.tier2`, not `tier2`.
fn has_label(text: &str, label: &str) -> bool {
    tokens(text).iter().any(|t| t == label)
}

fn clean_room(text: &str) -> bool {
    text.to_lowercase().contains("clean-room")
}

fn intel(text: &str) -> bool {
    has_label(text, "intel")
}

fn pr_tier2(text: &str) -> bool {
    text.to_lowercase().contains("event_name == 'pull_request'") && has_label(text, "tier2")
}

/// `${{ matrix.labels }}` or `${{ fromJSON(matrix.labels) }}`, whitespace-insensitive.
fn labels_expr(text: &str) -> bool {
    let Some(inner) = text
        .trim()
        .strip_prefix("${{")
        .and_then(|s| s.strip_suffix("}}"))
    else {
        return false;
    };
    let inner: String = inner
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase();
    inner == "matrix.labels" || inner == "fromjson(matrix.labels)"
}

/// Counts the matrix rows: a `labels` key naming an allowlisted array is ok; every other runner-keyed
/// entry (labels, runner, runs-on, runs_on, os) is bad. Keys and rows are walked at any depth.
fn matrix_rows(v: &Value, ok: &mut usize, rows_bad: &mut usize) {
    match v {
        Value::Mapping(m) => {
            for (k, val) in m {
                let kl = k.as_str().unwrap_or_default().to_lowercase();
                if MATRIX_LABEL_KEYS.contains(&kl.as_str()) {
                    if kl == "labels" && allowed_row(val) {
                        *ok += 1;
                    } else {
                        *rows_bad += 1;
                    }
                }
                matrix_rows(val, ok, rows_bad);
            }
        }
        Value::Sequence(items) => items.iter().for_each(|i| matrix_rows(i, ok, rows_bad)),
        _ => {}
    }
}

fn allowed_row(v: &Value) -> bool {
    match v {
        Value::String(s) => is_array(s, &ALLOWED_MATRIX_ROWS),
        Value::Sequence(items) => match items
            .iter()
            .map(|i| i.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
        {
            Some(parts) => is_array(&parts.join(" "), &ALLOWED_MATRIX_ROWS),
            None => false,
        },
        _ => false,
    }
}

fn all_text(v: &Value, out: &mut String) {
    match v {
        Value::String(s) => {
            out.push(' ');
            out.push_str(s);
        }
        Value::Bool(b) => out.push_str(&format!(" {b}")),
        Value::Number(n) => out.push_str(&format!(" {n}")),
        Value::Mapping(m) => {
            for (k, val) in m {
                all_text(k, out);
                all_text(val, out);
            }
        }
        Value::Sequence(items) => items.iter().for_each(|i| all_text(i, out)),
        _ => {}
    }
}

/// The value under a top-level or job-level key. `get` takes a `&str` key, so it is one lookup.
fn get<'a>(m: &'a Mapping, key: &str) -> Option<&'a Value> {
    m.get(key)
}
