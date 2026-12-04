//! The PR runner-label judge: the single parsing layer behind `scripts/check-pr-runner-labels.sh` (ORDER 146)
//! and the spot-seat judge in `tests/falsification_pr_spot_labels.rs`. Both judges import `key`,
//! `pr_matrix_clean_room`, `only_pull_request` and `triggers_pull_request` from here; there is no second copy.
//!
//! Every `.yml` / `.yaml` under a workflows directory is parsed with serde_yaml (serde_norway). Workflow
//! keys are matched case-insensitively, as Actions does. A `runs-on` is evaluated, not searched: each
//! `${{ }}` is parsed by a small grammar (`&&`, `||`, `!`, `==`/`!=` on `github.event_name`, string
//! literals and `fromJSON('…')`, `matrix.K`) and evaluated per event, so the label set each path lands
//! on is what gets judged. Anything outside that grammar, text around `${{ }}`, several expressions, a
//! bracket or indirect matrix, or a dynamic `include` FAILS CLOSED on pull_request and release jobs.
//!
//! Rules, per job:
//!  - a job runs on `pull_request` when the file has a pull_request / pull_request_target trigger, or
//!    the file is a callee-only reusable workflow, unless its `if:` is false for the pull_request event;
//!  - a PR-path job must not land on clean-room on any path (an intel host is host state and exempt);
//!  - a release job (a release / tag workflow, or a job id or name naming release, publish, sign, tag
//!    or attest) lands on the exact clean-room array, or on matrix rows that are allowlisted arrays. A
//!    release job that delegates with `uses:` must decode `with.runs_on` to clean-room. A release
//!    workflow has at least one clean-room job;
//!  - a reusable caller's literal `runs_on` on a push or tag path is refused.

use serde_yaml::{Mapping, Value};
use std::fs;
use std::path::Path;

const RELEASE_FILES: [&str; 3] = ["release.yml", "binary-release.yml", "rc-cut.yml"];
const RELEASE_WORDS: [&str; 5] = ["release", "publish", "sign", "tag", "attest"];
const EXEMPT_JOB_IDS: [&str; 5] = ["design", "assign", "stage", "staging", "vintage"];
const NAME_NOISE: [&str; 5] = ["design", "assign", "staging", "stage", "vintage"];
const CLEAN_ROOM_ARRAYS: [&[&str]; 3] = [
    &["self-hosted", "linux", "x64", "clean-room"],
    &["self-hosted", "linux", "clean-room"],
    &["self-hosted", "macos", "arm64", "mini-builder"],
];
/// Labels a direct release job may land on (ruling 2, RUNNER-LABELS-PLAN step 3, #7832): the clean-room release pool,
/// with or without `x64`, with or without the `release` label. A release job's label set must contain `self-hosted`
/// and `clean-room`, and every label must come from this list. Any other label (tier2, burst-*, spot-*, pr-only, an
/// unknown) is refused, and so is an empty set.
const RELEASE_LABELS: [&str; 5] = ["self-hosted", "linux", "x64", "clean-room", "release"];

/// True when a decoded release label set is the clean-room release pool: it names `self-hosted` and `clean-room`,
/// and every label is in [`RELEASE_LABELS`]. Labels are compared lowercased (they are lowercased upstream).
fn release_set_ok(o: &Labels) -> bool {
    o.iter().any(|l| l == "self-hosted")
        && o.iter().any(|l| l == "clean-room")
        && o.iter().all(|l| RELEASE_LABELS.contains(&l.as_str()))
}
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
const PR_EVENTS: [&str; 2] = ["pull_request", "pull_request_target"];
/// Unknown inputs in one expression are enumerated (2^n paths). Past this the expression fails closed.
const MAX_ATOMS: usize = 8;
/// Label sets a single runs-on may expand to. Past this the runs-on fails closed.
const MAX_OUTCOMES: usize = 256;

/// One runner label set, lowercased tokens in order.
pub type Labels = Vec<String>;
/// The job's strategy.matrix as modelled, or why it cannot be (`Ok(None)`: the job has no matrix).
pub type Mx = Result<Option<Matrix>, String>;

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

/// Workflow keys are matched case-insensitively (`Strategy:` is `strategy:`). Returns a clone.
pub fn key(m: &Mapping, k: &str) -> Option<Value> {
    get(m, k).cloned()
}

fn get<'a>(m: &'a Mapping, k: &str) -> Option<&'a Value> {
    m.iter()
        .find(|(n, _)| n.as_str().is_some_and(|n| n.eq_ignore_ascii_case(k)))
        .map(|(_, v)| v)
}

/// True when the workflow's only trigger is `pull_request` (scalar, list or mapping form).
pub fn only_pull_request(top: &Mapping) -> bool {
    triggers(top).is_ok_and(|t| !t.is_empty() && t.iter().all(|x| x == "pull_request"))
}

/// True when the workflow triggers on a pull_request or pull_request_target event, in any `on:` form.
pub fn triggers_pull_request(top: &Mapping) -> bool {
    triggers(top).is_ok_and(|t| t.iter().any(|x| PR_EVENTS.contains(&x.as_str())))
}

/// The job's `pull_request` outcome for `if:`: true when the job cannot run on a pull_request event.
/// An `if:` this judge cannot evaluate is not push-only (fail closed: the job is judged as a PR job).
pub fn push_only(if_text: &str) -> bool {
    let t = if_text.trim();
    if t.is_empty() {
        return false;
    }
    let src = match single_expr(t) {
        Some(inner) => inner,
        None if t.contains("${{") || t.contains("}}") => return false,
        None => t,
    };
    let Ok((ast, n)) = parse(src) else {
        return false;
    };
    picks(n)
        .iter()
        .all(|p| matches!(eval(&ast, "pull_request", p), Ok(v) if !truthy(&v)))
}

/// The job-level pull_request judgement for the spot judge: a job that runs on pull_request and whose
/// runs-on lands on clean-room (any path, any matrix row) is named. `None` when it does not.
pub fn pr_matrix_clean_room(j: &Mapping, on_pr: bool) -> Option<String> {
    let if_text = match key(j, "if") {
        Some(Value::String(s)) => s,
        Some(Value::Bool(b)) => b.to_string(),
        _ => String::new(),
    };
    if !on_pr || push_only(&if_text) {
        return None;
    }
    let ro = key(j, "runs-on")?;
    pr_clean_room_reason(&ro, &matrix_model(j), &["pull_request"])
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

    /// The events a release job runs on: the file's triggers (not the `tags` filter), or push when none.
    fn release_events(&self) -> Vec<String> {
        let mut ev: Vec<String> = self
            .triggers
            .iter()
            .filter(|t| t.as_str() != "tags")
            .cloned()
            .collect();
        if ev.is_empty() {
            ev.push("push".to_string());
        }
        ev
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

/// The workflow's trigger names, lowercased: the keys of a mapping `on:`, the items of a list or the scalar
/// itself. `push: { tags: … }` also names `tags`. Nested keys (branches, inputs, options) are not triggers.
fn triggers(top: &Mapping) -> Result<Vec<String>, String> {
    const NO_TRIGGER: &str = "no parseable on: trigger (fail closed)";
    // a trigger name must be a GitHub event this judge knows; an expression or a typo fails closed
    let known = |name: &str| -> Result<String, String> {
        let l = name.to_lowercase();
        if KNOWN_EVENTS.contains(&l.as_str()) {
            Ok(l)
        } else {
            Err(format!("unknown on: trigger {name:?} (fail closed)"))
        }
    };
    let on = top
        .iter()
        .find(|(k, _)| {
            k.as_bool() == Some(true) || k.as_str().is_some_and(|k| k.eq_ignore_ascii_case("on"))
        })
        .map(|(_, v)| v)
        .ok_or_else(|| NO_TRIGGER.to_string())?;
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
                if let (true, Value::Mapping(pm)) = (name.eq_ignore_ascii_case("push"), v) {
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
    runs_on: Option<Value>,
    with_runs_on: Option<Value>,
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
    let runs_on = present(get(job, "runs-on"))?;
    let with_runs_on = match get(job, "with") {
        Some(Value::Mapping(w)) => present(get(w, "runs_on"))?,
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

/// A runs-on value that names something: a non-empty scalar or list. Shapes this judge cannot read are refused.
fn present(v: Option<&Value>) -> Result<Option<Value>, String> {
    match v {
        None => Ok(None),
        Some(v) => {
            runs_on_text(v)?;
            Ok(match v {
                Value::String(s) if s.trim().is_empty() => None,
                _ => Some(v.clone()),
            })
        }
    }
}

/// A job with no runs-on of its own and no `with.runs_on` has no pool to judge: a PR job must delegate with
/// `uses:`, and a release job with no runs-on is refused unless it is a PR job that delegates.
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
    let text = runs_on_text(w).ok()?;
    (!text.contains("${{")
        && !clean_room(&text)
        && !intel(&text)
        && !excl
        && PUSH_OR_TAG_TRIGGERS.iter().any(|t| cx.has(t)))
    .then(|| {
        job_fail(
            cx.wf,
            id,
            &format!("unconditional literal reusable runs_on on a push/tag path: {text}"),
        )
    })
}

/// Judges one job. Returns its FAIL reasons and whether it is a release job on clean-room.
fn judge_job(cx: &FileCtx, id: &str, job: &Mapping) -> Result<(Vec<String>, bool), String> {
    let input = job_in(job)?;
    let excl = push_only(&input.if_text);
    let pr = (cx.pr_trig || cx.callee_only) && !excl;
    let rel = release_job(id, &input.name_text);
    let delegated = input.runs_on.is_none();
    let Some(ro) = input.runs_on.clone().or_else(|| input.with_runs_on.clone()) else {
        return Ok((no_target_fails(cx, id, &input, pr, rel), false));
    };
    let mut fails: Vec<String> = reusable_literal_fail(cx, id, &input, excl)
        .into_iter()
        .collect();
    if pr {
        // only the PR events this file actually triggers on: a pull_request_target arm is not a pull_request path
        let pr_events: Vec<&str> = PR_EVENTS.iter().copied().filter(|e| cx.has(e)).collect();
        let events = if pr_events.is_empty() {
            vec!["pull_request"]
        } else {
            pr_events
        };
        if let Some(why) = pr_clean_room_reason(&ro, &matrix_model(job), &events) {
            fails.push(job_fail(cx.wf, id, &why));
        }
    }
    let mut clean = false;
    if cx.release_file || rel {
        let (f, all_clean) = release_fails(cx, id, &ro, &matrix_model(job), delegated);
        fails.extend(f);
        clean = all_clean && cx.release_file;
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
fn tokens(text: &str) -> Labels {
    text.to_lowercase()
        .split(|c: char| {
            c.is_whitespace() || matches!(c, '\'' | '"' | ',' | '[' | ']' | '{' | '}' | '(' | ')')
        })
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// The label set is exactly one of the arrays, label for label, in order.
fn labels_eq(got: &Labels, want: &[&str]) -> bool {
    got.len() == want.len() && got.iter().zip(want.iter()).all(|(g, w)| g == w)
}

fn clean_room(text: &str) -> bool {
    text.to_lowercase().contains("clean-room")
}

fn intel(text: &str) -> bool {
    tokens(text).iter().any(|t| t == "intel")
}

/// Lands on clean-room on a pull_request run: the first path that names clean-room without intel, or a path
/// this judge cannot evaluate (fail closed). `None` when every path is clear.
fn pr_clean_room_reason(ro: &Value, mx: &Mx, events: &[&str]) -> Option<String> {
    let from_matrix = runs_on_text(ro).is_ok_and(|t| t.to_lowercase().contains("matrix."));
    let subject = if from_matrix {
        "matrix row names clean-room"
    } else {
        "runs-on names clean-room"
    };
    for ev in events {
        match runs_on_outcomes(ro, ev, mx) {
            Err(why) => {
                return Some(format!(
                    "pull_request runs-on cannot be judged, refused: {why}"
                ))
            }
            Ok(outs) => {
                if let Some(o) = outs.iter().find(|o| {
                    o.iter().any(|t| t == "clean-room") && !o.iter().any(|t| t == "intel")
                }) {
                    return Some(format!("{subject} for pull_request: {}", o.join(" ")));
                }
            }
        }
    }
    None
}

/// A release job runs on an exact clean-room array on every path, or on matrix rows that are allowlisted arrays.
/// A delegating job (`uses:`, with `with.runs_on`) must decode to the exact clean-room array. Returns the
/// FAIL reasons and whether every path is clean-room.
fn release_fails(
    cx: &FileCtx,
    id: &str,
    ro: &Value,
    mx: &Mx,
    delegated: bool,
) -> (Vec<String>, bool) {
    let mut fails = Vec::new();
    let mut all_clean = true;
    let from_matrix = runs_on_text(ro).is_ok_and(|t| t.to_lowercase().contains("matrix."));
    for ev in cx.release_events() {
        match runs_on_outcomes(ro, &ev, mx) {
            Err(why) => {
                all_clean = false;
                fails.push(job_fail(
                    cx.wf,
                    id,
                    &format!("release job runs-on cannot be judged, refused: {why}"),
                ));
            }
            Ok(outs) => {
                for o in outs {
                    let exact = CLEAN_ROOM_ARRAYS.iter().any(|a| labels_eq(&o, a));
                    all_clean &= exact || release_set_ok(&o);
                    fails.extend(release_outcome_fail(
                        cx.wf,
                        id,
                        &o,
                        exact,
                        from_matrix,
                        delegated,
                    ));
                }
            }
        }
    }
    (fails, all_clean)
}

/// The refusal for one release label set, or `None` when it is judged clean. A delegating job must land on the
/// exact clean-room array; a direct job may also land on an allowlisted matrix row when runs-on is a matrix reference.
fn release_outcome_fail(
    wf: &str,
    id: &str,
    o: &Labels,
    exact: bool,
    from_matrix: bool,
    delegated: bool,
) -> Option<String> {
    if delegated {
        return (!exact).then(|| {
            job_fail(
                wf,
                id,
                &format!(
                    "release job delegates with uses: but with.runs_on is not clean-room: {}",
                    o.join(" ")
                ),
            )
        });
    }
    let allowed =
        release_set_ok(o) || (from_matrix && ALLOWED_MATRIX_ROWS.iter().any(|a| labels_eq(o, a)));
    (!(exact || allowed)).then(|| {
        job_fail(
            wf,
            id,
            &format!(
                "release job runs-on is not the clean-room array or an allowlisted matrix row: {}",
                o.join(" ")
            ),
        )
    })
}

// ---------------------------------------------------------------------------------------------------------
// The runs-on evaluator: a small grammar over `${{ }}`, enumerated per event and per unknown input.

#[derive(Debug, Clone)]
enum Ex {
    /// A string literal, or `fromJSON('…')` of one. Decoded to a label list at evaluation.
    Lit(String),
    Bool(bool),
    /// `github.event_name`
    Event,
    /// `matrix.K`, or `fromJSON(matrix.K)`. Valid only as the whole runs-on expression.
    Matrix(String),
    /// An input the judge cannot read (`vars.*`, `needs.*`, `github.event.*`, a comparison with one of them).
    /// Enumerated: each occurrence is true on some paths and false on others.
    Unknown(usize),
    Not(Box<Ex>),
    And(Box<Ex>, Box<Ex>),
    Or(Box<Ex>, Box<Ex>),
    Eq(Box<Ex>, Box<Ex>, bool),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Str(String),
    Ident(String),
    Op(&'static str),
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let cs: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '\'' {
            let (tok, next) = quoted(&cs, i)?;
            out.push(tok);
            i = next;
        } else if let Some((op, width)) = op_at(&cs, i) {
            out.push(Tok::Op(op));
            i += width;
        } else if c.is_ascii_alphabetic() || c == '_' {
            let end = ident_end(&cs, i);
            out.push(Tok::Ident(cs[i..end].iter().collect()));
            i = end;
        } else {
            return Err(format!(
                "unsupported token {c:?} in expression (fail closed)"
            ));
        }
    }
    Ok(out)
}

/// A single-quoted string starting at `i`: its token and the index just past the closing quote.
fn quoted(cs: &[char], i: usize) -> Result<(Tok, usize), String> {
    let start = i + 1;
    let mut j = start;
    while j < cs.len() && cs[j] != '\'' {
        j += 1;
    }
    if j >= cs.len() {
        return Err("unterminated string in expression (fail closed)".to_string());
    }
    if cs.get(j + 1) == Some(&'\'') {
        return Err("escaped quote in expression (fail closed)".to_string());
    }
    Ok((Tok::Str(cs[start..j].iter().collect()), j + 1))
}

/// The operator starting at `i` and its width: `&&` `||` `==` `!=` (two characters), `(` `)` `!` (one).
fn op_at(cs: &[char], i: usize) -> Option<(&'static str, usize)> {
    let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
    let two_op = match two.as_str() {
        "&&" => Some("&&"),
        "||" => Some("||"),
        "==" => Some("=="),
        "!=" => Some("!="),
        _ => None,
    };
    if let Some(op) = two_op {
        return Some((op, 2));
    }
    match cs[i] {
        '(' => Some(("(", 1)),
        ')' => Some((")", 1)),
        '!' => Some(("!", 1)),
        _ => None,
    }
}

/// The index just past the identifier starting at `i` (letters, digits, `_`, `.`, `-`).
fn ident_end(cs: &[char], mut i: usize) -> usize {
    while i < cs.len() && (cs[i].is_ascii_alphanumeric() || matches!(cs[i], '_' | '.' | '-')) {
        i += 1;
    }
    i
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    atoms: usize,
}

impl Parser {
    fn peek_op(&self, op: &str) -> bool {
        matches!(self.toks.get(self.pos), Some(Tok::Op(o)) if *o == op)
    }

    fn fresh(&mut self) -> Ex {
        let id = self.atoms;
        self.atoms += 1;
        Ex::Unknown(id)
    }

    fn or(&mut self) -> Result<Ex, String> {
        let mut e = self.and()?;
        while self.peek_op("||") {
            self.pos += 1;
            let r = self.and()?;
            e = Ex::Or(Box::new(e), Box::new(r));
        }
        Ok(e)
    }

    fn and(&mut self) -> Result<Ex, String> {
        let mut e = self.not()?;
        while self.peek_op("&&") {
            self.pos += 1;
            let r = self.not()?;
            e = Ex::And(Box::new(e), Box::new(r));
        }
        Ok(e)
    }

    fn not(&mut self) -> Result<Ex, String> {
        if self.peek_op("!") {
            self.pos += 1;
            return Ok(Ex::Not(Box::new(self.not()?)));
        }
        self.cmp()
    }

    fn cmp(&mut self) -> Result<Ex, String> {
        let l = self.prim()?;
        let eq = if self.peek_op("==") {
            true
        } else if self.peek_op("!=") {
            false
        } else {
            return Ok(l);
        };
        self.pos += 1;
        let r = self.prim()?;
        if matches!(l, Ex::Unknown(_)) || matches!(r, Ex::Unknown(_)) {
            return Ok(self.fresh());
        }
        Ok(Ex::Eq(Box::new(l), Box::new(r), eq))
    }

    fn prim(&mut self) -> Result<Ex, String> {
        let t = self
            .toks
            .get(self.pos)
            .cloned()
            .ok_or_else(|| "expression ends early (fail closed)".to_string())?;
        self.pos += 1;
        match t {
            Tok::Op("(") => {
                let e = self.or()?;
                if !self.peek_op(")") {
                    return Err("unbalanced parentheses (fail closed)".to_string());
                }
                self.pos += 1;
                Ok(e)
            }
            Tok::Str(s) => Ok(Ex::Lit(s)),
            Tok::Ident(name) => {
                let l = name.to_lowercase();
                if l == "fromjson" {
                    return self.from_json();
                }
                // a niladic status function is a boolean this judge cannot read: enumerated like any unknown input
                if niladic_status(&l) && self.consume_empty_call() {
                    return Ok(self.fresh());
                }
                Ok(self.named(&l))
            }
            _ => Err("unexpected token in expression (fail closed)".to_string()),
        }
    }

    /// `fromJSON(arg)`: a literal or a matrix reference is decoded; any other argument fails closed.
    fn from_json(&mut self) -> Result<Ex, String> {
        if !self.peek_op("(") {
            return Err("fromJSON without arguments (fail closed)".to_string());
        }
        self.pos += 1;
        let arg = self.prim()?;
        if !self.peek_op(")") {
            return Err("fromJSON argument is not closed (fail closed)".to_string());
        }
        self.pos += 1;
        match arg {
            Ex::Lit(s) => Ok(Ex::Lit(s)),
            Ex::Matrix(k) => Ok(Ex::Matrix(k)),
            _ => Err("fromJSON of an unmodelled input (fail closed)".to_string()),
        }
    }

    /// Consumes an empty `()` call that follows a niladic function name. `false` leaves the position unchanged.
    fn consume_empty_call(&mut self) -> bool {
        if self.peek_op("(") && matches!(self.toks.get(self.pos + 1), Some(Tok::Op(")"))) {
            self.pos += 2;
            return true;
        }
        false
    }

    /// A bare identifier: a boolean literal, `github.event_name`, a `matrix.K`, or an input the judge cannot read.
    fn named(&mut self, l: &str) -> Ex {
        match l {
            "true" => Ex::Bool(true),
            "false" => Ex::Bool(false),
            "github.event_name" => Ex::Event,
            _ => match l.strip_prefix("matrix.") {
                Some(k) if !k.is_empty() => Ex::Matrix(k.to_string()),
                _ => self.fresh(),
            },
        }
    }
}

/// `always`, `cancelled`, `success`, `failure`: the status functions a runs-on or `if:` may call with no argument.
fn niladic_status(l: &str) -> bool {
    matches!(l, "always" | "cancelled" | "success" | "failure")
}

/// Parses one expression body. Returns the tree and how many unknown inputs it has.
fn parse(src: &str) -> Result<(Ex, usize), String> {
    let toks = lex(src)?;
    if toks.is_empty() {
        return Err("empty expression (fail closed)".to_string());
    }
    let mut p = Parser {
        toks,
        pos: 0,
        atoms: 0,
    };
    let e = p.or()?;
    if p.pos != p.toks.len() {
        return Err("trailing text in expression (fail closed)".to_string());
    }
    if p.atoms > MAX_ATOMS {
        return Err("too many unknown inputs in one expression (fail closed)".to_string());
    }
    check_matrix(&e, true)?;
    Ok((e, p.atoms))
}

/// A matrix reference is valid only as the whole expression: never inside a condition or a comparison.
fn check_matrix(e: &Ex, root: bool) -> Result<(), String> {
    match e {
        Ex::Matrix(_) if root => Ok(()),
        Ex::Matrix(_) => Err("matrix reference in a condition (fail closed)".to_string()),
        Ex::Not(a) => check_matrix(a, false),
        Ex::And(a, b) | Ex::Or(a, b) | Ex::Eq(a, b, _) => {
            check_matrix(a, false)?;
            check_matrix(b, false)
        }
        _ => Ok(()),
    }
}

#[derive(Debug, Clone)]
enum V {
    B(bool),
    S(String),
}

fn truthy(v: &V) -> bool {
    match v {
        V::B(b) => *b,
        V::S(s) => !s.is_empty(),
    }
}

fn text_of(v: &V) -> String {
    match v {
        V::B(b) => b.to_string(),
        V::S(s) => s.clone(),
    }
}

/// A literal that starts with `[` is a JSON label array (`fromJSON` input); anything else is the label text.
fn decode(s: &str) -> Result<String, String> {
    let t = s.trim();
    if t.starts_with('[') {
        let v: Vec<String> = serde_json::from_str(t)
            .map_err(|e| format!("fromJSON literal is not a string array (fail closed): {e}"))?;
        return Ok(v.join(" "));
    }
    Ok(s.to_string())
}

/// Evaluates with GitHub's `&&` / `||` value rules: `a && b` is `b` when `a` is truthy, else `a`.
fn eval(e: &Ex, event: &str, pick: &[bool]) -> Result<V, String> {
    Ok(match e {
        Ex::Lit(s) => V::S(decode(s)?),
        Ex::Bool(b) => V::B(*b),
        Ex::Event => V::S(event.to_string()),
        Ex::Unknown(i) => V::B(pick[*i]),
        Ex::Matrix(_) => {
            return Err("matrix reference outside a runs-on value (fail closed)".to_string())
        }
        Ex::Not(a) => V::B(!truthy(&eval(a, event, pick)?)),
        Ex::And(a, b) => {
            let va = eval(a, event, pick)?;
            if truthy(&va) {
                eval(b, event, pick)?
            } else {
                va
            }
        }
        Ex::Or(a, b) => {
            let va = eval(a, event, pick)?;
            if truthy(&va) {
                va
            } else {
                eval(b, event, pick)?
            }
        }
        Ex::Eq(a, b, eq) => {
            let x = text_of(&eval(a, event, pick)?);
            let y = text_of(&eval(b, event, pick)?);
            V::B(x.eq_ignore_ascii_case(&y) == *eq)
        }
    })
}

/// Every assignment of the unknown inputs: 2^n paths.
fn picks(n: usize) -> Vec<Vec<bool>> {
    (0..(1usize << n))
        .map(|m| (0..n).map(|b| ((m >> b) & 1) == 1).collect())
        .collect()
}

/// `${{ inner }}` with nothing before, after, or a second expression inside. The inner text, trimmed.
fn single_expr(t: &str) -> Option<&str> {
    let inner = t.strip_prefix("${{")?.strip_suffix("}}")?.trim();
    (!inner.is_empty() && !inner.contains("${{") && !inner.contains("}}")).then_some(inner)
}

/// The label sets one runs-on element lands on for `event`. A literal element is one set; an expression is
/// every path of its `&&`/`||` tree. Text around `${{ }}`, several expressions and unmodelled inputs fail closed.
fn element_outcomes(text: &str, event: &str, mx: &Mx) -> Result<Vec<Labels>, String> {
    let t = text.trim();
    if !t.contains("${{") {
        if t.contains("}}") {
            return Err(format!("stray }} in runs-on (fail closed): {t}"));
        }
        return Ok(vec![tokens(t)]);
    }
    let inner = single_expr(t).ok_or_else(|| {
        format!("runs-on has text around ${{{{ }}}} or several expressions (fail closed): {t}")
    })?;
    let (ast, n) = parse(inner)?;
    if let Ex::Matrix(k) = &ast {
        return match mx {
            Ok(Some(m)) => m.rows_of(k),
            Ok(None) => Err(format!(
                "runs-on names matrix.{k} but the job has no strategy.matrix (fail closed)"
            )),
            Err(e) => Err(e.clone()),
        };
    }
    let mut out: Vec<Labels> = Vec::new();
    for pick in picks(n) {
        match eval(&ast, event, &pick)? {
            V::S(s) if !s.trim().is_empty() => {
                let l = tokens(&s);
                if !out.contains(&l) {
                    out.push(l);
                }
            }
            _ => {
                return Err(format!(
                    "an expression path names no runner label (fail closed): {t}"
                ))
            }
        }
    }
    Ok(out)
}

/// Every label set a whole runs-on lands on for `event`. A list runs-on is the cartesian product of its
/// elements' outcomes, so a clean-room value in any element (any matrix row) is seen.
fn runs_on_outcomes(v: &Value, event: &str, mx: &Mx) -> Result<Vec<Labels>, String> {
    match v {
        Value::String(s) => element_outcomes(s, event, mx),
        Value::Sequence(items) => {
            let mut acc: Vec<Labels> = vec![Vec::new()];
            for it in items {
                let Value::String(s) = it else {
                    return Err("runs-on list holds a non-string item (fail closed)".to_string());
                };
                let opts = element_outcomes(s, event, mx)?;
                let mut next = Vec::new();
                for a in &acc {
                    for o in &opts {
                        let mut c = a.clone();
                        c.extend(o.iter().cloned());
                        next.push(c);
                    }
                }
                if next.len() > MAX_OUTCOMES {
                    return Err("runs-on expands to too many label sets (fail closed)".to_string());
                }
                acc = next;
            }
            Ok(acc)
        }
        _ => Err("runs-on is not a scalar or a list (fail closed)".to_string()),
    }
}

/// The modelled `strategy.matrix`: each dimension's rows and each literal `include` row, keyed by lowercase name.
/// A row that is not a literal (an expression, a mapping) is `None` and fails closed where it is used.
#[derive(Debug, Default)]
pub struct Matrix {
    rows: Vec<(String, Option<Labels>)>,
}

impl Matrix {
    /// Every row value of key `k`. An unknown key, or a row this judge cannot model, fails closed.
    fn rows_of(&self, k: &str) -> Result<Vec<Labels>, String> {
        let k = k.to_lowercase();
        let mut out = Vec::new();
        for (_, row) in self.rows.iter().filter(|(n, _)| n == &k) {
            match row {
                Some(l) => out.push(l.clone()),
                None => {
                    return Err(format!(
                        "matrix.{k} has a row this judge cannot model (fail closed)"
                    ))
                }
            }
        }
        if out.is_empty() {
            return Err(format!(
                "matrix.{k} is not a modelled matrix key (fail closed)"
            ));
        }
        Ok(out)
    }
}

/// A literal row value: a scalar or a list of scalars, with no expression.
fn scalar_labels(v: &Value) -> Result<Labels, String> {
    let text = match v {
        Value::String(s) if s.contains("${{") => {
            return Err(format!("matrix row is an expression (fail closed): {s}"))
        }
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Sequence(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for i in items {
                match i {
                    Value::String(s) if !s.contains("${{") => parts.push(s.clone()),
                    _ => {
                        return Err("matrix row holds a non-literal item (fail closed)".to_string())
                    }
                }
            }
            parts.join(" ")
        }
        _ => return Err("matrix row is not a literal (fail closed)".to_string()),
    };
    Ok(tokens(&text))
}

/// Models `strategy.matrix`. A literal mapping of dimension lists plus literal `include` rows is modelled.
/// `exclude` only removes combinations, so keeping every value is the conservative superset. A string
/// matrix (`fromJSON(needs…)`), a non-literal include, or an indirect strategy fails closed.
pub fn matrix_model(job: &Mapping) -> Mx {
    let Some(st) = get(job, "strategy") else {
        return Ok(None);
    };
    let Value::Mapping(st) = st else {
        return Err("strategy is not a literal mapping (fail closed)".to_string());
    };
    let Some(m) = get(st, "matrix") else {
        return Ok(None);
    };
    let Value::Mapping(m) = m else {
        return Err(
            "strategy.matrix is not a literal mapping (dynamic or indirect, fail closed)"
                .to_string(),
        );
    };
    let mut mx = Matrix::default();
    for (k, v) in m {
        let name = k
            .as_str()
            .ok_or_else(|| "matrix key is not a string (fail closed)".to_string())?
            .to_lowercase();
        match name.as_str() {
            "include" => {
                let Value::Sequence(rows) = v else {
                    return Err(
                        "matrix include is not a literal sequence (fail closed)".to_string()
                    );
                };
                for row in rows {
                    let Value::Mapping(rm) = row else {
                        return Err("matrix include row is not a mapping (fail closed)".to_string());
                    };
                    for (rk, rv) in rm {
                        let rn = rk
                            .as_str()
                            .ok_or_else(|| "include key is not a string (fail closed)".to_string())?
                            .to_lowercase();
                        mx.rows.push((rn, Some(scalar_labels(rv)?)));
                    }
                }
            }
            "exclude" => {}
            _ => {
                let Value::Sequence(items) = v else {
                    return Err(format!("matrix.{name} is not a literal list (fail closed)"));
                };
                for item in items {
                    mx.rows.push((name.clone(), scalar_labels(item).ok()));
                }
            }
        }
    }
    Ok(Some(mx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ro` is the runs-on text as written (the `${{ }}` expression or a literal), taken as a YAML string value.
    fn outs(ro: &str, ev: &str) -> Result<Vec<Labels>, String> {
        runs_on_outcomes(&Value::String(ro.to_string()), ev, &Ok(None))
    }

    #[test]
    fn ternary_routes_pull_request_to_tier2() {
        let ro = "${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}";
        let pr = outs(ro, "pull_request").expect("judged");
        assert!(pr.iter().all(|o| !o.iter().any(|t| t == "clean-room")));
    }

    #[test]
    fn inverted_ternary_is_seen_on_pull_request() {
        let ro = "${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}";
        let pr = outs(ro, "pull_request").expect("judged");
        assert!(pr.iter().any(|o| o.iter().any(|t| t == "clean-room")));
    }

    #[test]
    fn text_around_expression_fails_closed() {
        assert!(outs("'self-hosted-${{ matrix.pool }}'", "pull_request").is_err());
    }

    #[test]
    fn key_is_case_insensitive() {
        let m: Mapping = serde_yaml::from_str("Strategy: {}\n").expect("yaml");
        assert!(key(&m, "strategy").is_some());
    }

    #[test]
    fn push_only_reads_the_if_expression() {
        assert!(push_only(
            "github.event_name == 'push' || github.event_name == 'schedule'"
        ));
        assert!(!push_only("!(github.event_name == 'push')"));
        assert!(!push_only("github.event_name == 'push' || always()"));
    }
}
