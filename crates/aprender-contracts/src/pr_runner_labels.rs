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
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The one workflow whose `probe` job is a measurement leg per ci.yml job (see `release_name`;
/// `mini-probe.yml` folded into `ops-maintenance.yml` under DEVOPS-001).
const MINI_PROBE: &str = "ops-maintenance.yml";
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
pub const KNOWN_EVENTS: [&str; 37] = [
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
const PR_EVENTS: [&str; 2] = ["pull_request", "pull_request_target"];
/// Unknown inputs in one expression are enumerated (2^n paths). Past this the expression fails closed.
const MAX_ATOMS: usize = 8;
/// Label sets a single runs-on may expand to. Past this the runs-on fails closed.
const MAX_OUTCOMES: usize = 256;
/// Stands for every GitHub event no listed (`KNOWN_EVENTS`) name is. A comparison of `github.event_name` with a
/// literal no listed event carries is undecided on it (`eval`), so no literal can make it match this sentinel.
pub const ANY_OTHER_EVENT: &str = "unlisted-event";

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
    let mut texts: Vec<(String, String)> = Vec::new();
    for f in &files {
        let wf = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match fs::read_to_string(f) {
            Ok(text) => texts.push((wf, text)),
            Err(e) => why.push(format!("FAIL {wf}: (file): unreadable: {e}")),
        }
    }
    // A callee is judged under every PR event a caller in this directory reaches it with: the judge sees all of it.
    let reach = PrReach::of(&texts);
    for (wf, text) in &texts {
        why.extend(judge_text_reached(wf, text, &reach));
    }
    if why.is_empty() {
        Ok(files.len())
    } else {
        Err(why)
    }
}

/// How a `uses:` names a local reusable workflow. Only the exact form `./.github/workflows/<name>.yml|.yaml` is local,
/// with `<name>` made of `[A-Za-z0-9._-]` and not `.` or `..`. Any other `./` form (a dot segment, `//`, whitespace,
/// `..`) is `Refused`: the judge cannot prove which file runs, so it fails closed.
#[derive(Debug, PartialEq, Eq)]
pub enum LocalUse {
    External,
    Plain(String),
    Refused,
}

/// Classifies one `uses:` text. See [`LocalUse`].
pub fn local_use(u: &str) -> LocalUse {
    let Some(rest) = u.strip_prefix("./") else {
        return LocalUse::External;
    };
    let Some(name) = rest.strip_prefix(".github/workflows/") else {
        return LocalUse::Refused;
    };
    let chars_ok = !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    let yml = name.ends_with(".yml") || name.ends_with(".yaml");
    if chars_ok && yml {
        LocalUse::Plain(name.to_string())
    } else {
        LocalUse::Refused
    }
}

/// The local reusable-workflow file names a document's jobs call (exact form only; see [`local_use`]).
fn local_callees(top: &Mapping) -> Vec<String> {
    let Some(Value::Mapping(jobs)) = key(top, "jobs") else {
        return Vec::new();
    };
    jobs.values()
        .filter_map(|j| match j {
            Value::Mapping(m) => match key(m, "uses") {
                Some(Value::String(u)) => match local_use(&u) {
                    LocalUse::Plain(name) => Some(name),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// Each job's `uses:` that names a local workflow in a form [`local_use`] refuses: `(job id, the text)`.
fn refused_local_uses(top: &Mapping) -> Vec<(String, String)> {
    let Some(Value::Mapping(jobs)) = key(top, "jobs") else {
        return Vec::new();
    };
    jobs.iter()
        .filter_map(|(k, v)| {
            let (Some(id), Value::Mapping(m)) = (k.as_str(), v) else {
                return None;
            };
            match key(m, "uses") {
                Some(Value::String(u)) if local_use(&u) == LocalUse::Refused => {
                    Some((id.to_string(), u))
                }
                _ => None,
            }
        })
        .collect()
}

/// The PR events each workflow file of a directory is judged under, computed to a fixed point over the
/// `uses: ./.github/workflows/<file>` graph. One type feeds both judges (this one and the spot judge).
#[derive(Default)]
pub struct PrReach {
    /// every parsed file -> the PR events it is judged under
    events: std::collections::BTreeMap<String, std::collections::BTreeSet<&'static str>>,
    /// the callee files a release file reaches, transitively: judged as release jobs. Includes the uncalled
    /// workflow_call files and everything they reach (ORDER 146 r17).
    release: std::collections::BTreeSet<String>,
    /// every file some caller in the directory names with `uses:`
    called: std::collections::BTreeSet<String>,
}

/// One parsed workflow of a directory, as the reach computation reads it.
struct ReachNode {
    wf: String,
    own_pr: Vec<&'static str>,
    static_release: bool,
    /// a trigger other than workflow_call: the file is a caller in its own right (ORDER 146 r18)
    grounded: bool,
    workflow_call: bool,
    /// every local callee of the file (release and plain)
    callees: Vec<String>,
    /// callees named by a release job: a release-named job, or any job of a release file (ORDER 146 r16)
    release_callees: Vec<String>,
    /// callees named by a job that is not a release job
    plain_callees: Vec<String>,
}

/// A job's local callee `uses:` (`./.github/workflows/<name>`) split by whether the job is a release job.
/// Release is per job: a release-named job of any file, and every job of a release file, is a release source.
fn split_callees(wf: &str, top: &Mapping, static_release: bool) -> (Vec<String>, Vec<String>) {
    let Some(Value::Mapping(jobs)) = key(top, "jobs") else {
        return (Vec::new(), Vec::new());
    };
    let (mut release, mut plain) = (Vec::new(), Vec::new());
    for (id, j) in &jobs {
        let (Some(id), Value::Mapping(m)) = (id.as_str(), j) else {
            continue;
        };
        let Some(Value::String(u)) = key(m, "uses") else {
            continue;
        };
        let LocalUse::Plain(name) = local_use(&u) else {
            continue;
        };
        let name_text = key(m, "name")
            .and_then(|n| n.as_str().map(str::to_string))
            .unwrap_or_default();
        let rel = static_release || release_job(id, &release_name(wf, id, &name_text, m));
        if rel {
            release.push(name);
        } else {
            plain.push(name);
        }
    }
    (release, plain)
}

/// A file a release trigger or a release file name makes a release file. Unreadable triggers fail closed.
fn file_is_release(wf: &str, top: &Mapping) -> bool {
    match triggers(top) {
        Ok(t) => {
            let pr = has(&t, "pull_request") || has(&t, "pull_request_target");
            RELEASE_FILES.contains(&wf) || has(&t, "release") || (has(&t, "tags") && !pr)
        }
        Err(_) => true,
    }
}

/// A file's PR events: its own PR triggers, the events its callers run it under, and every PR event when it is
/// an uncalled workflow_call file (see `PrReach::of`).
fn node_events(
    n: &ReachNode,
    inbound: &std::collections::BTreeMap<String, std::collections::BTreeSet<&'static str>>,
    uncalled: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<&'static str> {
    let mut ev: std::collections::BTreeSet<&'static str> = n.own_pr.iter().copied().collect();
    if let Some(i) = inbound.get(&n.wf) {
        ev.extend(i.iter().copied());
    }
    if uncalled.contains(&n.wf) {
        ev.extend(PR_EVENTS);
    }
    ev
}

/// The parsed nodes of a directory's workflows; a file that does not parse is left out here.
fn reach_nodes(texts: &[(String, String)]) -> Vec<ReachNode> {
    texts
        .iter()
        .filter_map(|(wf, text)| {
            let Ok(Value::Mapping(top)) = serde_yaml::from_str::<Value>(text) else {
                return None;
            };
            let static_release = file_is_release(wf, &top);
            let (release_callees, plain_callees) = split_callees(wf, &top, static_release);
            Some(ReachNode {
                wf: wf.clone(),
                own_pr: pr_events_of(&top),
                static_release,
                grounded: triggers(&top).is_ok_and(|t| t.iter().any(|x| x != "workflow_call")),
                workflow_call: triggers(&top).is_ok_and(|t| has(&t, "workflow_call")),
                callees: local_callees(&top),
                release_callees,
                plain_callees,
            })
        })
        .collect()
}

/// The files release reaches through `uses:` edges from `seed` and from the release jobs, to a fixed point (release
/// only grows). A release job's callee is release-reached; a release-reached file's every callee is release-reached
/// (its jobs are release jobs).
fn release_reach(
    nodes: &[ReachNode],
    seed: std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    let mut release = seed;
    loop {
        let mut changed = false;
        for n in nodes {
            for c in &n.release_callees {
                changed |= release.insert(c.clone());
            }
            if release.contains(&n.wf) {
                for c in &n.callees {
                    changed |= release.insert(c.clone());
                }
            }
        }
        if !changed {
            return release;
        }
    }
}

/// The files a grounded caller reaches through plain `uses:` edges (ORDER 146 r18). Roots are the grounded files outside
/// release reach: a file with a trigger other than workflow_call. A release caller does not count: a file only release
/// calls is still judged under every PR event (ORDER 146 r15). A workflow_call file named only by itself, or by a cycle
/// of workflow_call-only files, is never reached from a root.
fn plain_reached(
    nodes: &[ReachNode],
    release: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    let by_wf: std::collections::BTreeMap<&str, &ReachNode> =
        nodes.iter().map(|n| (n.wf.as_str(), n)).collect();
    let mut frontier: Vec<&str> = nodes
        .iter()
        .filter(|n| n.grounded && !(n.static_release || release.contains(&n.wf)))
        .flat_map(|n| n.plain_callees.iter().map(String::as_str))
        .collect();
    let mut reached = std::collections::BTreeSet::new();
    while let Some(c) = frontier.pop() {
        if reached.insert(c.to_string()) {
            if let Some(n) = by_wf.get(c) {
                frontier.extend(n.plain_callees.iter().map(String::as_str));
            }
        }
    }
    reached
}

/// The uncalled workflow_call files: those `plain_reached` from no grounded caller (ORDER 146 r18).
fn uncalled_set(
    nodes: &[ReachNode],
    release: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    let reached = plain_reached(nodes, release);
    nodes
        .iter()
        .filter(|n| n.workflow_call && !reached.contains(&n.wf))
        .map(|n| n.wf.clone())
        .collect()
}

/// The PR events each callee receives from its callers, to a fixed point (events only grow).
fn inbound_events(
    nodes: &[ReachNode],
    uncalled: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeMap<String, std::collections::BTreeSet<&'static str>> {
    let mut inbound: std::collections::BTreeMap<String, std::collections::BTreeSet<&'static str>> =
        std::collections::BTreeMap::new();
    loop {
        let mut changed = false;
        for n in nodes {
            let ev = node_events(n, &inbound, uncalled);
            for c in &n.callees {
                let slot = inbound.entry(c.clone()).or_default();
                for e in &ev {
                    changed |= slot.insert(*e);
                }
            }
        }
        if !changed {
            return inbound;
        }
    }
}

/// The release files and the uncalled workflow_call files of a directory, to a fixed point (ORDER 146 r17). An uncalled
/// workflow_call file is release-judged, and so is every callee release reaches from it. Both sets only grow as the
/// release set grows, so the loop ends.
fn release_and_uncalled(
    nodes: &[ReachNode],
) -> (
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<String>,
) {
    let mut release = release_reach(nodes, std::collections::BTreeSet::new());
    loop {
        let uncalled = uncalled_set(nodes, &release);
        let next = release_reach(nodes, uncalled.clone());
        if next == release {
            return (release, uncalled);
        }
        release = next;
    }
}

impl PrReach {
    /// The reach of every workflow in `texts` (file name, text). A file that does not parse calls nothing here;
    /// it is refused by its own judge.
    pub fn of(texts: &[(String, String)]) -> Self {
        let nodes = reach_nodes(texts);
        let (release, uncalled) = release_and_uncalled(&nodes);
        let inbound = inbound_events(&nodes, &uncalled);
        let events = nodes
            .iter()
            .map(|n| (n.wf.clone(), node_events(n, &inbound, &uncalled)))
            .collect();
        let called = nodes
            .iter()
            .flat_map(|n| n.callees.iter().cloned())
            .collect();
        Self {
            events,
            release,
            called,
        }
    }

    /// The PR events the file `wf` (parsed as `top`) is judged under, in `PR_EVENTS` order. Empty: not PR-judged.
    pub fn events_for(&self, wf: &str, top: &Mapping) -> Vec<&'static str> {
        let ev: std::collections::BTreeSet<&'static str> = match self.events.get(wf) {
            Some(e) => e.clone(),
            // a workflow_call file no caller in this reach names is judged under every PR event (ORDER 146 r16)
            None if triggers(top).is_ok_and(|t| has(&t, "workflow_call")) => {
                PR_EVENTS.iter().copied().collect()
            }
            None => pr_events_of(top).into_iter().collect(),
        };
        PR_EVENTS
            .iter()
            .copied()
            .filter(|e| ev.contains(e))
            .collect()
    }

    /// Whether a release file reaches `wf` through `uses:` edges: its jobs are judged as release jobs.
    pub fn is_release(&self, wf: &str) -> bool {
        self.release.contains(wf)
    }

    /// Whether some caller in this reach names `wf` with `uses:`. A directory's reach always knows every file it
    /// holds, so only a caller's name decides this; a file judged alone is named by no caller.
    pub fn is_called(&self, wf: &str) -> bool {
        self.called.contains(wf)
    }
}

/// Judges one workflow document named `wf`. Returns the `FAIL` lines; empty means the file passes.
/// Judged alone: no caller is known, so a workflow_call file is judged under every PR event.
pub fn judge_text(wf: &str, text: &str) -> Vec<String> {
    judge_text_reached(wf, text, &PrReach::default())
}

/// Judges one workflow document; `reach` is the PR reach of its directory.
fn judge_text_reached(wf: &str, text: &str, reach: &PrReach) -> Vec<String> {
    let doc: Value = match serde_yaml::from_str(text) {
        Ok(d) => d,
        Err(e) => return vec![file_fail(wf, &format!("does not parse (fail closed): {e}"))],
    };
    if let Some(k) = case_variant_key(&doc) {
        return vec![file_fail(
            wf,
            &format!("case-variant duplicate key {k:?} (fail closed)"),
        )];
    }
    let Value::Mapping(top) = &doc else {
        return vec![file_fail(wf, "document is not a mapping (fail closed)")];
    };
    let triggers = match triggers(top) {
        Ok(t) => t,
        Err(why) => return vec![file_fail(wf, &why)],
    };
    let mut cx = file_ctx(wf, &triggers, reach.events_for(wf, top));
    // A file a release file reaches through uses: is judged as a release job (ORDER 146 r15). A workflow_call file
    // no caller names is release-judged too (ORDER 146 r16, r17): nothing proves it is not a release job. A directory's
    // uncalled files are already in its release set; this clause decides a file judged alone, where no caller is known.
    cx.release_file |=
        reach.is_release(wf) || (!reach.is_called(wf) && has(&triggers, "workflow_call"));
    cx.choices = dispatch_choices(top);
    let jobs = match get(top, "jobs") {
        Some(Value::Mapping(j)) if !j.is_empty() => j,
        _ => return vec![file_fail(wf, "no parseable jobs: block (fail closed)")],
    };
    let mut out: Vec<String> = runs_on_shape_refusals(top)
        .into_iter()
        .map(|(job, why)| file_fail(wf, &format!("job {job}: runs-on shape refused: {why}")))
        .collect();
    out.extend(refused_local_uses(top).into_iter().map(|(job, u)| {
        job_fail(
            wf,
            &job,
            &format!("local uses {u:?} refused, cannot judge: only ./.github/workflows/<name>.yml|.yaml (fail closed)"),
        )
    }));
    let (judged, seen_clean) = judge_jobs(&cx, jobs);
    out.extend(judged);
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
    // The job skips every PR event only when the expression is falsy for every assignment of its outside atoms.
    // One that does not parse proves nothing: the job is judged as a PR job (fail closed).
    match parse(src) {
        Ok((ast, n)) => falsy_on_every_pr_event(&ast, n),
        Err(_) => false,
    }
}

/// True when the expression is falsy for every assignment of its unknown inputs, on every PR event.
fn falsy_on_every_pr_event(ast: &Ex, n: usize) -> bool {
    PR_EVENTS.iter().all(|ev| {
        picks(n)
            .iter()
            .all(|p| matches!(eval(ast, ev, p), Ok(v) if !truthy(&v)))
    })
}

/// The job-level pull_request judgement for the spot judge: a job that runs on pull_request and whose
/// runs-on lands on clean-room (any path, any matrix row) is named. `None` when it does not.
pub fn pr_matrix_clean_room(j: &Mapping, pr_events: &[&str]) -> Option<String> {
    let if_text = match key(j, "if") {
        Some(Value::String(s)) => s,
        Some(Value::Bool(b)) => b.to_string(),
        _ => String::new(),
    };
    if pr_events.is_empty() || push_only(&if_text) {
        return None;
    }
    let ro = key(j, "runs-on")?;
    pr_clean_room_reason(&ro, &matrix_model(j), pr_events)
}

/// The PR events the workflow triggers on (`pull_request`, `pull_request_target`); empty when none.
pub fn pr_events_of(top: &Mapping) -> Vec<&'static str> {
    // an `on:` this judge cannot read may carry any PR event: every PR event is judged (fail closed)
    match triggers(top) {
        Ok(t) => PR_EVENTS.iter().copied().filter(|e| has(&t, e)).collect(),
        Err(_) => PR_EVENTS.to_vec(),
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

/// The file-level facts every job is judged against, derived from the trigger names.
fn file_ctx<'a>(wf: &'a str, triggers: &'a [String], pr_events: Vec<&'static str>) -> FileCtx<'a> {
    let pr_trig = has(triggers, "pull_request") || has(triggers, "pull_request_target");
    let release_file = RELEASE_FILES.contains(&wf)
        || has(triggers, "release")
        || (has(triggers, "tags") && !pr_trig);
    FileCtx {
        wf,
        triggers,
        pr_events,
        release_file,
        choices: BTreeMap::new(),
    }
}

struct FileCtx<'a> {
    wf: &'a str,
    triggers: &'a [String],
    /// the PR events this file is judged under (its own triggers, the events its callers reach it with, or
    /// every PR event for an uncalled workflow_call file). Empty: the file is not PR-judged.
    pr_events: Vec<&'static str>,
    release_file: bool,
    /// the workflow_dispatch choice inputs of this file: name -> its options and default (ORDER 146 r16, r17)
    choices: BTreeMap<String, DispatchChoice>,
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

/// The events a release job is judged on. A workflow_call callee runs under its caller's event, which may be any
/// known event, the unlisted default, or any event the callee compares by name: all of them are judged.
fn release_events_of(cx: &FileCtx, if_text: &str, ro: &Value) -> Result<Vec<String>, String> {
    if !cx.has("workflow_call") {
        return Ok(cx.release_events());
    }
    compared_events(if_text, ro)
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
        // ASCII fold only: a non-ASCII name is never a known event (`ascii_key` is `None`, so it is unknown)
        let l = ascii_key(name).unwrap_or_default();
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
                    // `tags-ignore` never removes the tag trigger: a tag push still fires the workflow
                    if get(pm, "tags").is_some() || get(pm, "tags-ignore").is_some() {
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
    if (cx.release_file || rel) && (!pr || input.uses_present) {
        fails.push(job_fail(
            cx.wf,
            id,
            "release job has no runs-on (job-level uses delegates to an unjudged callee): refused",
        ));
    }
    fails
}

/// A reusable caller's literal runs_on, with no job-level runs-on, lands on the same pool for every event.
/// A reusable call's `with.runs_on` that lands outside clean-room on a push or tag event the job can run on.
/// Judged by the evaluator, so a `${{ }}` expression is decoded too. A job that cannot run on a push or tag
/// event is not judged here; the PR path judges it.
fn reusable_literal_fail(cx: &FileCtx, id: &str, input: &JobIn) -> Option<String> {
    let (None, Some(w)) = (&input.runs_on, &input.with_runs_on) else {
        return None;
    };
    // the one event list (`compared_events`): every event the callee's runs_on names. A workflow_call callee runs
    // under any caller event; any other file is judged on the events it can fire, its own triggers.
    let evs = match compared_events(&input.if_text, w) {
        Ok(evs) => evs,
        Err(why) => {
            return Some(job_fail(
                cx.wf,
                id,
                &format!("reusable runs_on cannot be judged, refused: {why}"),
            ))
        }
    };
    for ev in evs
        .iter()
        .filter(|ev| !PR_EVENTS.contains(&ev.as_str()))
        .filter(|ev| cx.has("workflow_call") || cx.has(ev))
    {
        if !can_run_on(&input.if_text, ev) {
            continue;
        }
        match runs_on_outcomes(w, ev, &Ok(None)) {
            Err(why) => {
                return Some(job_fail(
                    cx.wf,
                    id,
                    &format!("reusable runs_on cannot be judged, refused: {why}"),
                ))
            }
            Ok(outs) => {
                if let Some(o) = outs.iter().find(|o| {
                    !o.iter().any(|t| t == "clean-room") && !o.iter().any(|t| t == "intel")
                }) {
                    return Some(job_fail(
                        cx.wf,
                        id,
                        &format!(
                            "unconditional literal reusable runs_on on a push/tag path: {}",
                            o.join(" ")
                        ),
                    ));
                }
            }
        }
    }
    None
}

/// Judges one job. Returns its FAIL reasons and whether it is a release job on clean-room.
fn judge_job(cx: &FileCtx, id: &str, job: &Mapping) -> Result<(Vec<String>, bool), String> {
    let input = job_in(job)?;
    let excl = push_only(&input.if_text);
    let pr = !cx.pr_events.is_empty() && !excl;
    let rel = release_job(id, &release_name(cx.wf, id, &input.name_text, job));
    let delegated = input.runs_on.is_none();
    let Some(ro) = input.runs_on.clone().or_else(|| input.with_runs_on.clone()) else {
        return Ok((no_target_fails(cx, id, &input, pr, rel), false));
    };
    let mut fails: Vec<String> = reusable_literal_fail(cx, id, &input).into_iter().collect();
    // a delegating job's with.runs_on is discriminated like any runs-on (ORDER 146 r16)
    fails.extend(discrim_fails(
        cx,
        id,
        &input.if_text,
        &ro,
        &matrix_model(job),
    ));
    if pr {
        // the PR events this job is judged under: its file's own triggers plus every event a caller reaches it with
        let events: Vec<&str> = cx.pr_events.clone();
        if let Some(why) = pr_clean_room_reason(&ro, &matrix_model(job), &events) {
            fails.push(job_fail(cx.wf, id, &why));
        }
    }
    let mut clean = false;
    if cx.release_file || rel {
        let (f, all_clean) =
            release_fails(cx, id, &input.if_text, &ro, &matrix_model(job), delegated);
        fails.extend(f);
        // a delegating job is never clean proof on its own: its with.runs_on is not its callee's runner (ORDER 146 r16);
        // the callee is judged as its own file
        clean = all_clean && cx.release_file && !delegated;
    }
    Ok((fails, clean))
}

/// `runs-on` as one judgeable text: a scalar as is, a list as its items joined by spaces.
/// A mapping or a non-string item is a shape this judge cannot model.
/// Whether a runs-on reads a matrix row, decided on the parsed AST. A text match would see `matrix.` inside a
/// quoted label; an expression that does not parse reads no matrix row (the stricter reading, since a matrix row
/// is the only thing that widens what a release accepts).
fn reads_matrix(ro: &Value) -> bool {
    let texts: Vec<&str> = match ro {
        Value::String(s) => vec![s.as_str()],
        Value::Sequence(items) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    texts.into_iter().any(|t| {
        single_expr(t.trim())
            .and_then(|src| parse(src).ok())
            .is_some_and(|(ast, _)| has_matrix(&ast))
    })
}

/// Whether a `matrix.K` or `fromJSON(matrix.K)` operand sits anywhere under `e`.
fn has_matrix(e: &Ex) -> bool {
    match e {
        Ex::Matrix(_) | Ex::MatrixJson(_) => true,
        Ex::Not(a) => has_matrix(a),
        Ex::Call(_, args) => args.iter().any(has_matrix),
        Ex::And(a, b) | Ex::Or(a, b) | Ex::Eq(a, b, _) => has_matrix(a) || has_matrix(b),
        _ => false,
    }
}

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

/// Replaces each `${{ matrix.K }}` in a job name by every row value of K (joined), so a probe leg named
/// from a literal matrix is read, not refused. An unmodelled key leaves the `${{` in place (fail closed).
fn expand_matrix_name(name: &str, job: &Mapping) -> String {
    if !name.contains("${{") {
        return name.to_string();
    }
    let Ok(Some(mx)) = matrix_model(job) else {
        return name.to_string();
    };
    let mut out = String::new();
    let mut rest = name;
    while let Some(i) = rest.find("${{") {
        let Some(j) = rest[i..].find("}}") else { break };
        let expr = rest[i + 3..i + j].trim();
        out.push_str(&rest[..i]);
        match expr.strip_prefix("matrix.").map(|k| mx.rows_of(k)) {
            Some(Ok(rows)) => out.push_str(&rows.concat().join(" ")),
            _ => out.push_str(&rest[i..i + j + 2]),
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    out
}

/// The name judged for release words. The `probe` measurement job (only in `ops-maintenance.yml`, folded from
/// `mini-probe.yml`) names one leg per ci.yml job (`probe / ${{ matrix.job }}`, row `pr-review-sign`): its legs only
/// measure, so its rows are not read as release words; its static name text still is. Every other job has its matrix
/// rows expanded and read (fail closed).
fn release_name(wf: &str, id: &str, name: &str, job: &Mapping) -> String {
    // only the exact name the real probe job in ops-maintenance.yml uses is exempt; any other text after the expression is read
    if wf == MINI_PROBE && id == "probe" && name.trim() == "probe / ${{ matrix.job }}" {
        return "probe".to_string();
    }
    expand_matrix_name(name, job)
}

/// A release job by id (a release word, outside the exempt ids) or by display name (exempt words removed first).
fn release_job(id: &str, name: &str) -> bool {
    // a non-ASCII id or name is not a key this judge can read: it is release-judged (fail closed)
    let (Some(lid), Some(mut nm)) = (ascii_key(id), ascii_key(name)) else {
        return true;
    };
    let by_id =
        RELEASE_WORDS.iter().any(|w| lid.contains(w)) && !EXEMPT_JOB_IDS.contains(&lid.as_str());
    for noise in NAME_NOISE {
        nm = nm.replace(noise, " ");
    }
    // a name built from an expression cannot be read: fail closed, treat it as a release job
    let unresolvable = name.contains("${{");
    by_id || unresolvable || RELEASE_WORDS.iter().any(|w| nm.contains(w))
}

/// The labels a string names. A JSON array is what `fromJSON` decodes, so it is decoded strictly (`\uXXXX`
/// escapes become the label they spell, and a non-array or an empty label fails closed). A JSON string or any
/// other non-array scalar is exactly one label (`one_label`): whitespace, quotes, commas or brackets fail closed.
fn string_labels(s: &str) -> Result<Labels, String> {
    ascii_label(s)?;
    let t = s.trim();
    if t.starts_with('"') {
        // A JSON string scalar: the callee's fromJSON decodes it, so the escapes must decode too.
        let one: String = serde_json::from_str(t)
            .map_err(|e| format!("label string is not a JSON string (fail closed): {e}"))?;
        // The decoded label is judged too: a `\u` escape can spell whitespace, a quote or a non-ASCII char.
        return one_label(&one).map(|l| vec![l]);
    }
    // an empty scalar names no label (as it always has); it is not a label, so it is not refused as one
    if t.is_empty() {
        return Ok(Vec::new());
    }
    if !t.starts_with('[') {
        return one_label(s).map(|l| vec![l]);
    }
    let items: Vec<String> = serde_json::from_str(t)
        .map_err(|e| format!("label array is not a JSON string array (fail closed): {e}"))?;
    if items.is_empty() {
        return Err("label array is empty (fail closed)".to_string());
    }
    items
        .iter()
        .map(|i| {
            if i.trim().is_empty() {
                Err("label array holds an empty label (fail closed)".to_string())
            } else {
                one_label(i)
            }
        })
        .collect()
}

/// The label set is exactly one of the arrays, label for label, in order.
fn labels_eq(got: &Labels, want: &[&str]) -> bool {
    got.len() == want.len() && got.iter().zip(want.iter()).all(|(g, w)| g == w)
}

/// Labels that discriminate a self-hosted runner from the bare default pool (aprender#2269). GitHub adds
/// self-hosted, Linux, X64, ARM64 and macOS to every runner, so a job naming only those lands on any of them.
const DISCRIM: [&str; 19] = [
    "clean-room",
    "cuda",
    "gpu",
    "rtx4090",
    "ada",
    "blackwell",
    "gb10",
    "gx10",
    "apple-silicon",
    "m4",
    "perf-solo",
    "mini-builder",
    "review-light",
    "kfocus",
    "mq",
    "tier2",
    "ci",
    "pr-x64",
    "burst-x64",
];

/// One workflow_dispatch choice input. `options` are ASCII-folded (`ascii_key`); a non-ASCII option folds to "" so it
/// never names a discriminating label. `default` is the ASCII-folded default, `None` when absent; a present default
/// that is not an ASCII string is `Some("")`, which names no label.
struct DispatchChoice {
    options: Vec<String>,
    required: bool,
    default: Option<String>,
}

/// The workflow_dispatch choice inputs of a file: input name -> its choice. Only `type: choice` inputs with a literal
/// options list are listed; any other input is not a choice.
fn dispatch_choices(top: &Mapping) -> BTreeMap<String, DispatchChoice> {
    let mut out = BTreeMap::new();
    let on = top
        .iter()
        .find(|(k, _)| {
            k.as_bool() == Some(true) || k.as_str().is_some_and(|k| k.eq_ignore_ascii_case("on"))
        })
        .map(|(_, v)| v);
    let Some(Value::Mapping(on)) = on else {
        return out;
    };
    let Some(Value::Mapping(wd)) = get(on, "workflow_dispatch") else {
        return out;
    };
    let Some(Value::Mapping(inputs)) = get(wd, "inputs") else {
        return out;
    };
    for (k, v) in inputs {
        let (Some(name), Value::Mapping(im)) = (k.as_str(), v) else {
            continue;
        };
        if get(im, "type").and_then(Value::as_str) != Some("choice") {
            continue;
        }
        if let Some(Value::Sequence(opts)) = get(im, "options") {
            let options: Vec<String> = opts
                .iter()
                .map(|o| o.as_str().and_then(ascii_key).unwrap_or_default())
                .collect();
            let required = get(im, "required").and_then(Value::as_bool) == Some(true);
            // a present default that is not an ASCII string folds to "": never a discriminating option (fail closed)
            let default =
                get(im, "default").map(|d| d.as_str().and_then(ascii_key).unwrap_or_default());
            out.insert(
                name.to_string(),
                DispatchChoice {
                    options,
                    required,
                    default,
                },
            );
        }
    }
    out
}

impl FileCtx<'_> {
    /// Whether `${{ inputs.K }}` is a workflow_dispatch choice that always names a discriminating label. Every option
    /// must be one (a non-ASCII option never is). The input is set when it is required; an unset one takes its
    /// default, which must be one of the options.
    fn choice_discrim(&self, k: &str) -> bool {
        self.choices.get(k).is_some_and(|c| {
            let all =
                !c.options.is_empty() && c.options.iter().all(|o| DISCRIM.contains(&o.as_str()));
            // a default, when given, must itself be a discriminating option, required or not (ORDER 146 r18)
            let default_ok = match &c.default {
                None => true,
                Some(d) => c.options.contains(d) && DISCRIM.contains(&d.as_str()),
            };
            all && default_ok && (c.required || c.default.is_some())
        })
    }
}

/// The K of a runs-on item that is exactly `${{ inputs.K }}`; `None` for any other expression that reads an input.
fn operator_input(item: &str) -> Option<String> {
    let k = item.trim().strip_prefix("${{")?.strip_suffix("}}")?.trim();
    let k = k.strip_prefix("inputs.")?;
    (!k.is_empty()
        && k.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'))
    .then(|| k.to_string())
}

/// `None` when no item is an operator input. Otherwise the failures: none when a static item already discriminates
/// (a runs-on list is an AND of its labels), else one per operator input that is not a discriminating choice.
fn operator_discrim_fails(cx: &FileCtx, id: &str, items: &[&str]) -> Option<Vec<String>> {
    // only an item that is exactly `${{ inputs.K }}` is an operator input; any other expression is evaluated (ORDER 146 r17)
    let operator: Vec<&str> = items
        .iter()
        .copied()
        .filter(|s| operator_input(s).is_some())
        .collect();
    if operator.is_empty() {
        return None;
    }
    let static_discrim = items
        .iter()
        .any(|s| ascii_key(s).is_some_and(|k| DISCRIM.contains(&k.as_str())));
    if static_discrim {
        return Some(Vec::new());
    }
    Some(
        operator
            .iter()
            .filter(|s| !operator_input(s).is_some_and(|k| cx.choice_discrim(&k)))
            .map(|s| {
                job_fail(
                    cx.wf,
                    id,
                    &format!("operator input runs-on {s:?} is not a workflow_dispatch choice whose every option is a discriminating label"),
                )
            })
            .collect(),
    )
}

/// The light seat pair names no label of `DISCRIM`. It passes for the two ci.yml jobs that only add up results
/// (`ci-gate`, `gate`), on a pull_request, with exactly these labels, and for nothing else.
fn light_seat(wf: &str, id: &str, labels: &str) -> bool {
    wf == "ci.yml" && matches!(id, "ci-gate" | "gate") && labels == "self-hosted gate-light"
}

/// The refusal for one label set of one event: self-hosted, no discriminating label, and not the light seat.
fn label_fail(wf: &str, id: &str, ev: &str, o: &[String]) -> Option<String> {
    let self_hosted = o.iter().any(|l| l == "self-hosted");
    let discrim = o.iter().any(|l| DISCRIM.contains(&l.as_str()));
    let labels = o.join(" ");
    let light = ev == "pull_request" && light_seat(wf, id, &labels);
    if !self_hosted || discrim || light {
        return None;
    }
    let why = format!("self-hosted runs-on names no discriminating label on {ev}: {labels}");
    Some(job_fail(wf, id, &why))
}

/// Every self-hosted runs-on names a discriminating label on every path of every event it is judged on. An
/// unjudgeable runs-on is refused here too (fail closed). An operator input satisfies discrimination only as a
/// workflow_dispatch choice whose every option is a discriminating label (ORDER 146 r16); any other one is refused.
fn discrim_fails(cx: &FileCtx, id: &str, if_text: &str, ro: &Value, mx: &Mx) -> Vec<String> {
    let items: Vec<&str> = match ro {
        Value::String(s) => vec![s.as_str()],
        Value::Sequence(v) => v.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if let Some(fails) = operator_discrim_fails(cx, id, &items) {
        return fails;
    }
    let events = match compared_events(if_text, ro) {
        Ok(evs) => evs,
        Err(why) => return vec![job_fail(cx.wf, id, &why)],
    };
    let mut out = Vec::new();
    for ev in &events {
        match runs_on_outcomes(ro, ev, mx) {
            Err(why) => out.push(job_fail(
                cx.wf,
                id,
                &format!("runs-on cannot be judged on {ev}: {why}"),
            )),
            Ok(outs) => out.extend(outs.iter().filter_map(|o| label_fail(cx.wf, id, ev, o))),
        }
    }
    out
}

/// Lands on clean-room on a pull_request run: the first path that names clean-room without intel, or a path
/// this judge cannot evaluate (fail closed). `None` when every path is clear.
fn pr_clean_room_reason(ro: &Value, mx: &Mx, events: &[&str]) -> Option<String> {
    let from_matrix = reads_matrix(ro);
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
    if_text: &str,
    ro: &Value,
    mx: &Mx,
    delegated: bool,
) -> (Vec<String>, bool) {
    let mut fails = Vec::new();
    let mut all_clean = true;
    let mut any_outcome = false;
    let from_matrix = reads_matrix(ro);
    let events = match release_events_of(cx, if_text, ro) {
        Ok(ev) => ev,
        Err(why) => {
            let msg = format!("release job runs-on cannot be judged, refused: {why}");
            return (vec![job_fail(cx.wf, id, &msg)], false);
        }
    };
    for ev in events {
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
                any_outcome |= !outs.is_empty();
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
    // a runs-on that is falsy on every release event names no runner: the job never runs, so it is no clean-room proof
    if !any_outcome && fails.is_empty() {
        all_clean = false;
        fails.push(job_fail(
            cx.wf,
            id,
            "release job runs-on names no runner on any release event (fail closed)",
        ));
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

/// A parsed expression. Literals are values; `fromJSON('…')` is decoded when the expression is parsed.
#[derive(Debug, Clone)]
enum Ex {
    /// A single-quoted string literal.
    Str(String),
    /// `fromJSON('…')` of a literal: the decoded JSON value.
    Json(serde_json::Value),
    Bool(bool),
    /// `github.event_name`
    Event,
    /// `github.ref`, `github.ref_type`, `github.base_ref`, `github.head_ref`: an allowlisted string operand whose
    /// value is unknown at judge time. Only a comparison or call with a string literal is decided (as an atom).
    Ref,
    /// `matrix.K`, or `fromJSON(matrix.K)`. Valid only as the whole runs-on expression.
    Matrix(String),
    /// `fromJSON(matrix.K)`: each row is decoded as JSON, then read as labels. Valid only as the whole runs-on.
    MatrixJson(String),
    /// A runtime status function (`always()`, `success()`, ...): in the allowlist, value unknown at judge time.
    /// Enumerated: each occurrence is true on some paths and false on others.
    Unknown(usize),
    /// An operand outside the allowlist (a number, `vars.*`/`needs.*`/`inputs.*`, `github.event.*`, a comparison
    /// that is not event-or-string against event-or-string, an unknown function). It is ONE atom, enumerated like
    /// `Unknown`: true on some paths and false on others. Only the atoms the grammar decides fix a value.
    Opaque(usize),
    /// `contains`, `startsWith`, `endsWith` over two arguments.
    Call(&'static str, Vec<Ex>),
    Not(Box<Ex>),
    And(Box<Ex>, Box<Ex>),
    Or(Box<Ex>, Box<Ex>),
    Eq(Box<Ex>, Box<Ex>, bool),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Str(String),
    Num(f64),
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
        } else if c.is_ascii_digit() {
            let mut j = i;
            while j < cs.len() && (cs[j].is_ascii_digit() || cs[j] == '.') {
                j += 1;
            }
            let text: String = cs[i..j].iter().collect();
            let n: f64 = text
                .parse()
                .map_err(|_| format!("number {text} in expression (fail closed)"))?;
            out.push(Tok::Num(n));
            i = j;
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

/// The operator starting at `i` and its width: `&&` `||` `==` `!=` (two characters), `( ) ! ,` (one).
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
        ',' => Some((",", 1)),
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

/// GitHub Actions precedence, loosest first: `||`, `&&`, `== !=`, then unary `!`, then `( )` and atoms.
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

    fn opaque(&mut self) -> Ex {
        let id = self.atoms;
        self.atoms += 1;
        Ex::Opaque(id)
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
        let first = self.cmp()?;
        let mut e = self.boolean(first);
        while self.peek_op("&&") {
            self.pos += 1;
            let r = self.cmp()?;
            let r = self.boolean(r);
            e = Ex::And(Box::new(e), Box::new(r));
        }
        Ok(e)
    }

    /// A bare ref read as a boolean (no comparison consumed it): one enumerated atom, like any outside input.
    fn boolean(&mut self, e: Ex) -> Ex {
        if matches!(e, Ex::Ref) {
            self.fresh()
        } else {
            e
        }
    }

    fn cmp(&mut self) -> Result<Ex, String> {
        let mut l = self.not()?;
        loop {
            let eq = if self.peek_op("==") {
                true
            } else if self.peek_op("!=") {
                false
            } else {
                return Ok(l);
            };
            self.pos += 1;
            let r = self.not()?;
            // the allowlist compares `github.event_name` (or a string literal) with a string literal, and nothing
            // else: any other operand (a number, `0x0`, `true`, a comparison, an input) is an opaque atom
            l = if is_string_operand(&l) && is_string_operand(&r) {
                // GitHub folds Unicode case here and this judge folds ASCII only: a non-ASCII operand is one undecided
                // atom, enumerated both ways, never a decided equality
                if non_ascii_operand(&l) || non_ascii_operand(&r) {
                    self.fresh()
                } else {
                    Ex::Eq(Box::new(l), Box::new(r), eq)
                }
            } else if ref_literal_pair(&l, &r) {
                // a ref against a literal is decided by the event and the other terms; its truth is an atom
                self.fresh()
            } else if let Some(atom) = bare_atom(&l).or_else(|| bare_atom(&r)) {
                // the bare operand atom is consumed by this comparison (it occurs nowhere else): reuse it, so one
                // comparison is one atom
                atom
            } else {
                self.opaque()
            };
        }
    }

    /// Unary `!` binds tighter than `==` and `!=`: `!a == b` is `(!a) == b`.
    fn not(&mut self) -> Result<Ex, String> {
        if self.peek_op("!") {
            self.pos += 1;
            let inner = self.not()?;
            let inner = self.boolean(inner);
            return Ok(Ex::Not(Box::new(inner)));
        }
        self.prim()
    }

    fn prim(&mut self) -> Result<Ex, String> {
        let t = self
            .toks
            .get(self.pos)
            .cloned()
            .ok_or_else(|| "expression ends early (fail closed)".to_string())?;
        self.pos += 1;
        match t {
            Tok::Op("(") => self.group(),
            Tok::Str(s) => Ok(Ex::Str(s)),
            // a number is outside the allowlist: its value is not read (no numeric coercion on the decision path)
            Tok::Num(_) => Ok(self.opaque()),
            Tok::Ident(name) => self.ident_atom(&name.to_lowercase()),
            _ => Err("unexpected token in expression (fail closed)".to_string()),
        }
    }

    /// The inside of `( ... )`, after the `(`; the `)` must follow.
    fn group(&mut self) -> Result<Ex, String> {
        let e = self.or()?;
        if !self.peek_op(")") {
            return Err("unbalanced parentheses (fail closed)".to_string());
        }
        self.pos += 1;
        Ok(e)
    }

    /// A bare word (already lower-cased): a function, a niladic status, or a named value.
    fn ident_atom(&mut self, l: &str) -> Result<Ex, String> {
        match l {
            "fromjson" => self.fromjson_call(),
            "contains" => self.call("contains"),
            "startswith" => self.call("startsWith"),
            "endswith" => self.call("endsWith"),
            // a niladic status function is a boolean this judge cannot read: enumerated like any unknown input
            _ if niladic_status(l) && self.consume_empty_call() => Ok(self.fresh()),
            // any other function is outside the allowlist: its arguments are read, and the call is one atom
            _ if self.peek_op("(") => self.unknown_call(),
            _ => self.named(l),
        }
    }

    /// `fromJSON(arg)`: a string literal is decoded as JSON now (invalid JSON fails closed); a matrix
    /// reference is kept; any other argument fails closed.
    fn fromjson_call(&mut self) -> Result<Ex, String> {
        if !self.peek_op("(") {
            return Err("fromJSON without arguments (fail closed)".to_string());
        }
        self.pos += 1;
        let arg = self.cmp()?;
        if !self.peek_op(")") {
            return Err("fromJSON argument is not closed (fail closed)".to_string());
        }
        self.pos += 1;
        match arg {
            Ex::Str(s) => {
                let v: serde_json::Value = serde_json::from_str(&s)
                    .map_err(|e| format!("fromJSON literal is not JSON (fail closed): {e}"))?;
                // a number or null is an operand outside the allowlist: undecided, never coerced
                if matches!(v, serde_json::Value::Number(_) | serde_json::Value::Null) {
                    return Ok(self.opaque());
                }
                Ok(Ex::Json(v))
            }
            Ex::Matrix(k) => Ok(Ex::MatrixJson(k)),
            // the decoded value IS a runner label set: an outside argument names labels the judge cannot read, so
            // it stays fail closed (a whole-expression refusal). Per-atom enumeration covers conditions, not labels.
            _ => Err("fromJSON of an unmodelled input (fail closed)".to_string()),
        }
    }

    /// `contains(a, b)`, `startsWith(a, b)`, `endsWith(a, b)`. Any other arity fails closed.
    fn call(&mut self, name: &'static str) -> Result<Ex, String> {
        if !self.peek_op("(") {
            return Err(format!("{name} without arguments (fail closed)"));
        }
        self.pos += 1;
        let mut args = vec![self.cmp()?];
        while self.peek_op(",") {
            self.pos += 1;
            args.push(self.cmp()?);
        }
        if !self.peek_op(")") {
            return Err(format!("{name} is not closed (fail closed)"));
        }
        self.pos += 1;
        if args.len() != 2 {
            return Err(format!("{name} takes two arguments (fail closed)"));
        }
        if ref_literal_pair(&args[0], &args[1]) {
            return Ok(self.fresh());
        }
        if !args.iter().all(is_string_operand) {
            return Ok(self.opaque());
        }
        // GitHub's contains/startsWith/endsWith fold Unicode case; this judge folds ASCII only: one undecided atom
        if args.iter().any(non_ascii_operand) {
            return Ok(self.fresh());
        }
        // over `github.event_name` the call is not decided by the grammar: one undecided atom, so every path it
        // can take is enumerated (the event literal is not compared, so no event is excluded by it)
        if args.iter().any(|a| matches!(a, Ex::Event)) {
            return Ok(self.fresh());
        }
        Ok(Ex::Call(name, args))
    }

    /// An unknown function call, after its name: the arguments must parse, and the whole call is one atom.
    fn unknown_call(&mut self) -> Result<Ex, String> {
        self.pos += 1;
        if !self.peek_op(")") {
            self.cmp()?;
            while self.peek_op(",") {
                self.pos += 1;
                self.cmp()?;
            }
        }
        if !self.peek_op(")") {
            return Err("function call is not closed (fail closed)".to_string());
        }
        self.pos += 1;
        Ok(self.opaque())
    }

    /// Consumes an empty `()` call that follows a niladic function name. `false` leaves the position unchanged.
    fn consume_empty_call(&mut self) -> bool {
        if self.peek_op("(") && matches!(self.toks.get(self.pos + 1), Some(Tok::Op(")"))) {
            self.pos += 2;
            return true;
        }
        false
    }

    /// A bare identifier: a literal word, `github.event_name`, a ref, a `matrix.K`, or any other property
    /// (`vars.*`, `needs.*`, `github.event.*`, ...). Every property outside the allowlist is one atom.
    fn named(&mut self, l: &str) -> Result<Ex, String> {
        Ok(match l {
            "true" => Ex::Bool(true),
            "false" => Ex::Bool(false),
            "github.event_name" => Ex::Event,
            "github.ref" | "github.ref_type" | "github.base_ref" | "github.head_ref" => Ex::Ref,
            _ => match l.strip_prefix("matrix.").filter(|k| !k.is_empty()) {
                Some(k) => Ex::Matrix(k.to_string()),
                // `null`, a number-valued input, and every other property: outside the allowlist, one atom
                None => self.opaque(),
            },
        })
    }
}

/// An operand the allowlist can compare or pass to a call: `github.event_name` or a string literal.
fn is_string_operand(e: &Ex) -> bool {
    matches!(e, Ex::Event | Ex::Str(_))
}

/// A string literal holding a non-ASCII char. GitHub folds Unicode case in comparisons and string functions; this
/// judge folds ASCII only, so such an operand is never read as a decided value (see `Parser::cmp`, `Parser::call`).
fn non_ascii_operand(e: &Ex) -> bool {
    matches!(e, Ex::Str(s) if !s.is_ascii())
}

/// The one comparison key for a runner label, job name or `uses:` text: trimmed and ASCII-lowercased. `None` for a
/// non-ASCII string: GitHub folds Unicode case (U+212A KELVIN SIGN lower-cases to 'k'), this judge folds ASCII only,
/// so the caller must treat `None` as unknown and fail closed.
pub fn ascii_key(s: &str) -> Option<String> {
    s.is_ascii().then(|| s.trim().to_ascii_lowercase())
}

/// A runner label with a non-ASCII char is refused where it is read: GitHub matches labels with Unicode case folding,
/// which this judge does not model, so no such label is taken as a runner.
fn ascii_label(s: &str) -> Result<(), String> {
    if s.is_ascii() {
        Ok(())
    } else {
        Err(format!(
            "runner label holds a non-ASCII char (fail closed): {s}"
        ))
    }
}

/// An operand that is itself one unknown atom (a bare `needs.x.result` or a status function), with no structure.
fn bare_atom(e: &Ex) -> Option<Ex> {
    matches!(e, Ex::Opaque(_) | Ex::Unknown(_)).then(|| e.clone())
}

/// A ref operand (`github.ref` and kin) with a string literal, on either side: the allowlist's only ref form.
fn ref_literal_pair(l: &Ex, r: &Ex) -> bool {
    matches!((l, r), (Ex::Ref, Ex::Str(_)) | (Ex::Str(_), Ex::Ref))
}

/// Whether an operand outside the allowlist sits anywhere under `e`. Used by the tests: the judge itself enumerates
/// each such atom and never reads the whole expression as undecided.
#[cfg(test)]
fn has_opaque(e: &Ex) -> bool {
    match e {
        // a bare ref that no comparison consumed is a value the judge cannot read: undecided
        Ex::Opaque(_) | Ex::Ref => true,
        Ex::Not(a) => has_opaque(a),
        Ex::Call(_, args) => args.iter().any(has_opaque),
        Ex::And(a, b) | Ex::Or(a, b) | Ex::Eq(a, b, _) => has_opaque(a) || has_opaque(b),
        _ => false,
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

/// A matrix reference is valid only as the whole expression: never inside a condition, a comparison or a call.
fn check_matrix(e: &Ex, root: bool) -> Result<(), String> {
    match e {
        Ex::Matrix(_) | Ex::MatrixJson(_) if root => Ok(()),
        Ex::Matrix(_) | Ex::MatrixJson(_) => {
            Err("matrix reference in a condition (fail closed)".to_string())
        }
        Ex::Not(a) => check_matrix(a, false),
        Ex::Call(_, args) => args.iter().try_for_each(|a| check_matrix(a, false)),
        Ex::And(a, b) | Ex::Or(a, b) | Ex::Eq(a, b, _) => {
            check_matrix(a, false)?;
            check_matrix(b, false)
        }
        _ => Ok(()),
    }
}

/// A runtime value, with GitHub Actions' types. `J` is an array or object from `fromJSON`.
#[derive(Debug, Clone, PartialEq)]
enum V {
    B(bool),
    S(String),
    J(serde_json::Value),
}

/// A `fromJSON` value as a runtime value: a string is a string, a boolean is a boolean, an array or object is `J`.
/// A `null` or a number is not modelled here (fails closed): no label set or truthiness is read from it.
fn from_json_value(j: &serde_json::Value) -> Result<V, String> {
    match j {
        serde_json::Value::Bool(b) => Ok(V::B(*b)),
        serde_json::Value::String(s) => Ok(V::S(s.clone())),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => Ok(V::J(j.clone())),
        _ => Err("fromJSON null or number is not modelled (fail closed)".to_string()),
    }
}

/// GitHub truthiness: `false`, `''` are falsy; every other value is truthy.
fn truthy(v: &V) -> bool {
    match v {
        V::B(b) => *b,
        V::S(s) => !s.is_empty(),
        V::J(_) => true,
    }
}

/// Equality of the two operands the allowlist admits: both strings, compared case-insensitively. Any other
/// pair fails closed. No numeric coercion: `'0x0' == 0` is not read here (its `0` is an opaque atom).
fn loose_eq(a: &V, b: &V) -> Result<bool, String> {
    match (a, b) {
        // ASCII folding only: a non-ASCII string operand is refused at the parser, so it never reaches this comparison
        (V::S(x), V::S(y)) => Ok(x.eq_ignore_ascii_case(y)),
        _ => Err("comparison of a non-string operand (fail closed)".to_string()),
    }
}

/// The label set a runs-on value names: a string is split like a literal; a JSON array is one label per item.
fn labels_of(v: &V) -> Result<Labels, String> {
    match v {
        V::S(s) if !s.trim().is_empty() => string_labels(s),
        V::J(serde_json::Value::Array(items)) if !items.is_empty() => items
            .iter()
            .map(|i| match i {
                serde_json::Value::String(s) if !s.trim().is_empty() => {
                    ascii_label(s).map(|()| ascii_key(s).unwrap_or_default())
                }
                _ => Err("runs-on array holds a non-label item (fail closed)".to_string()),
            })
            .collect(),
        _ => Err("an expression path names no runner label (fail closed)".to_string()),
    }
}

/// Evaluates with GitHub's rules: `&&` and `||` return an operand value, `!` is boolean, comparisons use
/// loose equality. An unmodelled input fails closed (`Err`).
fn eval(e: &Ex, event: &str, pick: &[bool]) -> Result<V, String> {
    Ok(match e {
        Ex::Str(s) => V::S(s.clone()),
        Ex::Json(j) => from_json_value(j)?,
        Ex::Bool(b) => V::B(*b),
        Ex::Event => V::S(event.to_string()),
        Ex::Unknown(i) | Ex::Opaque(i) => V::B(pick[*i]),
        Ex::Ref => return Err("github.ref used as a value (fail closed)".to_string()),
        Ex::Matrix(_) | Ex::MatrixJson(_) => {
            return Err("matrix reference outside a runs-on value (fail closed)".to_string())
        }
        Ex::Call(name, args) => eval_call(name, args, event, pick)?,
        Ex::Not(a) => V::B(!truthy(&eval(a, event, pick)?)),
        Ex::And(a, b) => eval_short(a, b, event, pick, false)?,
        Ex::Or(a, b) => eval_short(a, b, event, pick, true)?,
        Ex::Eq(a, b, eq) => {
            // the unlisted sentinel stands for every event no listed name is: a literal no listed name carries is
            // undecided for it, never a match, so no literal can route it
            if event == ANY_OTHER_EVENT && compares_unlisted_literal(a, b) {
                return Err(
                    "github.event_name compared with a name no listed event carries (undecided, fail closed)"
                        .to_string(),
                );
            }
            let x = eval(a, event, pick)?;
            let y = eval(b, event, pick)?;
            V::B(loose_eq(&x, &y)? == *eq)
        }
    })
}

/// `contains`, `startsWith`, `endsWith` on two strings, ASCII case-insensitively (a non-ASCII operand never reaches here).
fn eval_call(name: &str, args: &[Ex], event: &str, pick: &[bool]) -> Result<V, String> {
    let mut strs = Vec::with_capacity(args.len());
    for a in args {
        match eval(a, event, pick)? {
            V::S(s) => strs.push(s.to_ascii_lowercase()),
            _ => return Err(format!("{name} argument is not a string (fail closed)")),
        }
    }
    let (Some(hay), Some(needle)) = (strs.first(), strs.get(1)) else {
        return Err(format!("{name} takes two arguments (fail closed)"));
    };
    Ok(V::B(match name {
        "contains" => hay.contains(needle.as_str()),
        "startsWith" => hay.starts_with(needle.as_str()),
        _ => hay.ends_with(needle.as_str()),
    }))
}

/// `&&` (`stop_on_truthy == false`) or `||` (`true`): returns the operand value that decides it, as GitHub does.
fn eval_short(
    a: &Ex,
    b: &Ex,
    event: &str,
    pick: &[bool],
    stop_on_truthy: bool,
) -> Result<V, String> {
    let va = eval(a, event, pick)?;
    if truthy(&va) == stop_on_truthy {
        Ok(va)
    } else {
        eval(b, event, pick)
    }
}

/// Whether a job's `if:` can be true on `event`. An `if:` this judge cannot evaluate can run (fail closed).
pub fn can_run_on(if_text: &str, event: &str) -> bool {
    let t = if_text.trim();
    if t.is_empty() {
        return true;
    }
    let src = match single_expr(t) {
        Some(inner) => inner,
        None if t.contains("${{") || t.contains("}}") => return true,
        None => t,
    };
    // An `if:` that does not parse is undecided: it can run on every event. Otherwise every outside-the-allowlist
    // atom is enumerated, so an event is ruled out only when the expression is falsy for every assignment of them.
    let Ok((ast, n)) = parse(src) else {
        return true;
    };
    picks(n)
        .iter()
        .any(|p| !matches!(eval(&ast, event, p), Ok(v) if !truthy(&v)))
}

/// The events the judge walks for an `if:` and the runs-on expressions in `runs_on`: every event the lib models
/// (`KNOWN_EVENTS`), every event name the parsed expressions compare `github.event_name` with, and
/// `ANY_OTHER_EVENT`, which stands for every event no literal names. Fails only when a `${{ }}` text is not a
/// single expression; an expression that does not parse is undecided and is judged on every event.
pub fn compared_events(if_text: &str, runs_on: &Value) -> Result<Vec<String>, String> {
    // the `if:` is an expression; a runs-on text is one only when it carries `${{ }}` (a plain label is not read)
    let mut texts: Vec<&str> = Vec::new();
    if !if_text.trim().is_empty() {
        texts.push(if_text);
    }
    match runs_on {
        Value::String(s) if s.contains("${{") => texts.push(s),
        Value::Sequence(items) => texts.extend(
            items
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| s.contains("${{")),
        ),
        _ => {}
    }
    let mut out: Vec<String> = KNOWN_EVENTS.iter().map(|e| (*e).to_string()).collect();
    for t in texts {
        let t = t.trim();
        let src = if t.contains("${{") {
            single_expr(t).ok_or_else(|| format!("cannot list the events of {t} (fail closed)"))?
        } else {
            t
        };
        // an expression outside the grammar is undecided: `can_run_on` takes it on every event, `ANY_OTHER_EVENT`
        // included, so the literals it might name add no judgement and are not listed
        let Ok((ast, _)) = parse(src) else {
            continue;
        };
        for lit in event_literals_of(&ast) {
            if !out.contains(&lit) {
                out.push(lit);
            }
        }
    }
    out.push(ANY_OTHER_EVENT.to_string());
    Ok(out)
}

/// The string literals an `github.event_name` comparison names, in the parsed expression.
fn event_literals_of(e: &Ex) -> Vec<String> {
    match e {
        Ex::Eq(a, b, _) => match (a.as_ref(), b.as_ref()) {
            (Ex::Event, Ex::Str(s)) | (Ex::Str(s), Ex::Event) => vec![s.to_lowercase()],
            _ => Vec::new(),
        },
        Ex::Not(a) => event_literals_of(a),
        Ex::And(a, b) | Ex::Or(a, b) => {
            let mut v = event_literals_of(a);
            v.extend(event_literals_of(b));
            v
        }
        _ => Vec::new(),
    }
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
        return Ok(vec![string_labels(t)?]);
    }
    let inner = single_expr(t).ok_or_else(|| {
        format!("runs-on has text around ${{{{ }}}} or several expressions (fail closed): {t}")
    })?;
    let (ast, n) = parse(inner)?;
    if let Some(rows) = matrix_outcomes(&ast, mx) {
        return rows;
    }
    expr_outcomes(&ast, n, event, t)
}

/// The rows a whole-expression `matrix.K` / `fromJSON(matrix.K)` names; `None` for any other expression.
fn matrix_outcomes(ast: &Ex, mx: &Mx) -> Option<Result<Vec<Labels>, String>> {
    let (k, json) = match ast {
        Ex::Matrix(k) => (k, false),
        Ex::MatrixJson(k) => (k, true),
        _ => return None,
    };
    Some(match mx {
        Ok(Some(m)) if json => m.json_rows_of(k),
        Ok(Some(m)) => m.rows_of(k),
        Ok(None) => Err(format!(
            "runs-on names matrix.{k} but the job has no strategy.matrix (fail closed)"
        )),
        Err(e) => Err(e.clone()),
    })
}

/// Every label set an expression lands on across the assignments of its outside-the-allowlist atoms. The grammar's
/// own atoms are fixed by the event, so a falsy outcome that every assignment shares names no runner: the job is
/// not run on this event, and nothing is dropped from a path that is taken. A falsy outcome that one assignment
/// reaches while another reaches a label is a path with no runner label the grammar cannot rule out: fail closed.
fn expr_outcomes(ast: &Ex, n: usize, event: &str, t: &str) -> Result<Vec<Labels>, String> {
    let mut out: Vec<Labels> = Vec::new();
    let mut falsy = false;
    for pick in picks(n) {
        let v = eval(ast, event, &pick)?;
        if !truthy(&v) {
            falsy = true;
            continue;
        }
        let l = labels_of(&v).map_err(|e| format!("{e}: {t}"))?;
        if !out.contains(&l) {
            out.push(l);
        }
    }
    if falsy && !out.is_empty() {
        return Err(format!(
            "a path with no runner label is reachable and cannot be proven not taken (fail closed): {t}"
        ));
    }
    Ok(out)
}

/// Every label set a whole runs-on lands on for `event`. A list runs-on is the cartesian product of its
/// elements' outcomes, so a clean-room value in any element (any matrix row) is seen.
pub fn runs_on_outcomes(v: &Value, event: &str, mx: &Mx) -> Result<Vec<Labels>, String> {
    match v {
        Value::String(s) => {
            let outs = element_outcomes(s, event, mx)?;
            if outs.is_empty() {
                return Err(format!(
                    "runs-on names no runner on any path (a judge passes only on positive evidence, fail closed): {s}"
                ));
            }
            Ok(outs)
        }
        Value::Sequence(items) => sequence_outcomes(items, event, mx),
        _ => Err("runs-on is not a scalar or a list (fail closed)".to_string()),
    }
}

/// The cartesian product of a runs-on list's elements' outcomes on `event`. A falsy element adds no label set.
fn sequence_outcomes(items: &[Value], event: &str, mx: &Mx) -> Result<Vec<Labels>, String> {
    let mut acc: Vec<Labels> = vec![Vec::new()];
    let mut named = false;
    for it in items {
        let Value::String(s) = it else {
            return Err("runs-on list holds a non-string item (fail closed)".to_string());
        };
        let opts = element_outcomes(s, event, mx)?;
        // a falsy element on this event adds no label set: the job runs on the labels that remain
        if opts.is_empty() {
            continue;
        }
        named = true;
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
    if !named || acc.is_empty() {
        return Err("runs-on names no runner on any path (fail closed)".to_string());
    }
    Ok(acc)
}

/// The modelled `strategy.matrix`: each dimension's rows and each literal `include` row, keyed by lowercase name.
/// A row that is not a literal (an expression, a mapping) is `None` and fails closed where it is used.
#[derive(Debug, Default)]
pub struct Matrix {
    rows: Vec<(String, Option<Labels>, Option<serde_json::Value>)>,
}

impl Matrix {
    /// Every row of key `k` as `fromJSON(matrix.K)` reads it: a JSON string is decoded, then read as labels;
    /// a string array is its labels; anything else, or a row this judge cannot model, fails closed.
    fn json_rows_of(&self, k: &str) -> Result<Vec<Labels>, String> {
        let k = k.to_lowercase();
        let mut out = Vec::new();
        for (_, _, row) in self.rows.iter().filter(|(n, _, _)| n == &k) {
            let Some(v) = row else {
                return Err(format!(
                    "matrix.{k} has a row this judge cannot model (fail closed)"
                ));
            };
            out.push(json_labels(v)?);
        }
        if out.is_empty() {
            return Err(format!(
                "matrix.{k} is not a modelled matrix key (fail closed)"
            ));
        }
        Ok(out)
    }

    /// Every row value of key `k`. An unknown key, or a row this judge cannot model, fails closed.
    fn rows_of(&self, k: &str) -> Result<Vec<Labels>, String> {
        let k = k.to_lowercase();
        let mut out = Vec::new();
        for (_, row, _) in self.rows.iter().filter(|(n, _, _)| n == &k) {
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

/// The labels `fromJSON` yields for one matrix row: a JSON string is decoded then tokenized, a string array is
/// one label per item, anything else fails closed.
fn json_labels(v: &serde_json::Value) -> Result<Labels, String> {
    match v {
        serde_json::Value::String(s) => {
            let decoded: serde_json::Value = serde_json::from_str(s).map_err(|e| {
                format!("fromJSON of a matrix row that is not JSON (fail closed): {e}")
            })?;
            match decoded {
                serde_json::Value::String(d) if !d.trim().is_empty() => {
                    one_label(&d).map(|l| vec![l])
                }
                serde_json::Value::Array(_) => json_labels(&decoded),
                _ => {
                    Err("fromJSON of a matrix row names no runner label (fail closed)".to_string())
                }
            }
        }
        serde_json::Value::Array(items) if !items.is_empty() => items
            .iter()
            .map(|i| match i {
                serde_json::Value::String(s) if !s.trim().is_empty() => one_label(s),
                _ => Err("matrix row array holds a non-label item (fail closed)".to_string()),
            })
            .collect(),
        _ => Err("fromJSON of a matrix row names no runner label (fail closed)".to_string()),
    }
}

/// A literal row value: a scalar or a list of scalars, with no expression.
fn scalar_labels(v: &Value) -> Result<Labels, String> {
    match v {
        Value::String(s) if s.contains("${{") => {
            Err(format!("matrix row is an expression (fail closed): {s}"))
        }
        Value::String(s) => string_labels(s),
        Value::Number(n) => one_label(&n.to_string()).map(|l| vec![l]),
        Value::Bool(b) => one_label(&b.to_string()).map(|l| vec![l]),
        // each list element is exactly one label: a literal element with a space is refused, never split
        Value::Sequence(items) => items
            .iter()
            .map(|i| match i {
                Value::String(s) if !s.contains("${{") => one_label(s),
                _ => Err("matrix row holds a non-literal item (fail closed)".to_string()),
            })
            .collect(),
        _ => Err("matrix row is not a literal (fail closed)".to_string()),
    }
}

/// One runner label, judged after decoding: ASCII, non-empty, and never a list. A scalar is exactly one label,
/// so whitespace, a quote, a bracket or a comma inside it fails closed instead of splitting into several labels.
fn one_label(s: &str) -> Result<String, String> {
    ascii_label(s)?;
    // ASCII-checked above, so the one key is always present
    let l = ascii_key(s).unwrap_or_default();
    if l.is_empty()
        || l.chars().any(|c| {
            c.is_whitespace() || matches!(c, '\'' | '"' | ',' | '[' | ']' | '{' | '}' | '(' | ')')
        })
    {
        return Err(format!(
            "runner label is not exactly one label (fail closed): {s}"
        ));
    }
    Ok(l)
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
                        // an unreadable value is an unreadable row (None), refused only where a runs-on reads it,
                        // as the dimension rows below do; a non-label key such as `preflight` must not refuse the matrix
                        // a row holding an expression is modelled as unreadable in both representations (ORDER 146 r16),
                        // as the dimension rows below do
                        let literal = row_is_literal(rv);
                        mx.rows.push((
                            rn,
                            literal.then(|| scalar_labels(rv).ok()).flatten(),
                            literal.then(|| serde_json::to_value(rv).ok()).flatten(),
                        ));
                    }
                }
            }
            "exclude" => {}
            _ => {
                let Value::Sequence(items) = v else {
                    return Err(format!("matrix.{name} is not a literal list (fail closed)"));
                };
                for item in items {
                    // a row holding an expression is modelled as unreadable in both representations
                    let literal = row_is_literal(item);
                    mx.rows.push((
                        name.clone(),
                        literal.then(|| scalar_labels(item).ok()).flatten(),
                        literal.then(|| serde_json::to_value(item).ok()).flatten(),
                    ));
                }
            }
        }
    }
    Ok(Some(mx))
}

/// The runs-on ALLOWLIST (ORDER 146, aprender#7781). A runs-on, and a reusable call's `with.runs_on`, is judged only
/// when its shape is one of these; every other shape is refused by name, fail closed. Both judges call this.
///   A  a literal label, or a non-empty list of literal labels;
///   B  `${{ matrix.K }}` or `${{ fromJSON(matrix.K) }}` where every row of K, and every include/exclude entry, is
///      literal;
///   C  a selector `${{ c1 && fromJSON(L1) || ... || fromJSON(Ln) }}` whose every value is a literal label list, its
///      last alternative unguarded so it cannot be falsy; a list element `${{ inputs.K }}` only in a workflow whose
///      sole trigger is workflow_dispatch.
/// Returns `(job id, why)` for each refused job. A trigger this judge cannot read is refused by `judge_text`.
pub fn runs_on_shape_refusals(top: &Mapping) -> Vec<(String, String)> {
    let names = match triggers(top) {
        Ok(n) => n,
        Err(why) => return vec![("on".to_string(), why)],
    };
    let dispatch_only = names.len() == 1 && names[0] == "workflow_dispatch";
    let Some(Value::Mapping(jobs)) = get(top, "jobs") else {
        return Vec::new();
    };
    jobs.iter()
        .filter_map(|(k, v)| {
            let (Some(id), Value::Mapping(job)) = (k.as_str(), v) else {
                return None;
            };
            job_shape(job, dispatch_only)
                .err()
                .map(|why| (id.to_string(), why))
        })
        .collect()
}

fn job_shape(job: &Mapping, dispatch_only: bool) -> Result<(), String> {
    if let Some(Value::Mapping(with)) = key(job, "with") {
        match key(&with, "runs_on") {
            None => {}
            Some(Value::Sequence(q)) if q.is_empty() => {
                return Err("with.runs_on is an empty list (fail closed)".into())
            }
            Some(Value::Sequence(q)) => {
                q.iter()
                    .try_for_each(|x| element_shape(x, dispatch_only))
                    .map_err(|e| format!("with.runs_on: {e}"))?;
            }
            Some(Value::String(s)) if s.trim().is_empty() => {
                return Err("with.runs_on is blank (fail closed)".into())
            }
            Some(Value::String(s)) => {
                if s.contains("${{") {
                    expr_shape(&s, job)?;
                } else if s.trim_start().starts_with(['[', '"']) {
                    // A literal JSON label list or string, decoded by the callee's fromJSON.
                    let v: serde_json::Value = serde_json::from_str(s.trim())
                        .map_err(|_| "a with.runs_on JSON text that does not decode".to_string())?;
                    literal_labels(&v).map_err(|e| format!("with.runs_on: {e}"))?;
                }
            }
            // a number, null, bool or map is not a runner label set the judge can read (fail closed)
            Some(_) => {
                return Err("with.runs_on is neither a string nor a sequence (fail closed)".into())
            }
        }
    }
    match key(job, "runs-on") {
        None => Ok(()),
        Some(ro) => runs_on_shape(&ro, job, dispatch_only),
    }
}

fn runs_on_shape(ro: &Value, job: &Mapping, dispatch_only: bool) -> Result<(), String> {
    match ro {
        Value::String(s) if !s.contains("${{") => {
            if s.trim().is_empty() {
                Err("an empty runs-on".into())
            } else {
                Ok(())
            }
        }
        Value::String(s) => expr_shape(s, job),
        Value::Sequence(q) if q.is_empty() => Err("an empty runs-on list".into()),
        Value::Sequence(q) => q.iter().try_for_each(|x| element_shape(x, dispatch_only)),
        // the mapping form (`group:` / `labels:`) is read by the spot judge, which refuses any key it does not model
        Value::Mapping(_) => Ok(()),
        _ => Err("a runs-on that is neither a label, a list, nor an allowlisted expression".into()),
    }
}

/// One element of a runs-on list: a literal label, or the operator input of a workflow_dispatch-only file.
fn element_shape(x: &Value, dispatch_only: bool) -> Result<(), String> {
    let Value::String(s) = x else {
        return Err("a runs-on list element that is not a string".into());
    };
    if !s.contains("${{") {
        // a literal list element is exactly one runner label (one_label fails closed on whitespace and brackets)
        return one_label(s)
            .map(|_| ())
            .map_err(|e| format!("a runs-on list element: {e}"));
    }
    let input = s
        .trim()
        .strip_prefix("${{")
        .and_then(|r| r.strip_suffix("}}"))
        .map(str::trim)
        .and_then(|r| r.strip_prefix("inputs."))
        .filter(|k| ident_name(k));
    match input {
        Some(_) if dispatch_only => Ok(()),
        Some(_) => Err(format!(
            "an operator input {s} outside a workflow_dispatch-only workflow"
        )),
        None => Err(format!("a runs-on list element that is an expression: {s}")),
    }
}

fn expr_shape(s: &str, job: &Mapping) -> Result<(), String> {
    let inner = single_expr(s.trim())
        .ok_or_else(|| format!("text around or beside more than one expression in runs-on: {s}"))?;
    let (ex, _) =
        parse(inner).map_err(|e| format!("expression is not allowlisted ({e}): {inner}"))?;
    match ex {
        Ex::Matrix(k) | Ex::MatrixJson(k) => matrix_rows_literal(job, &k),
        other => selector(&other).map_err(|e| format!("{e}: {inner}")),
    }
}

/// A selector: an `||` chain whose LAST alternative is an unguarded value (so it cannot be falsy); every earlier
/// alternative is a guarded value (`cond && value`) or a value.
fn selector(ex: &Ex) -> Result<(), String> {
    match ex {
        Ex::And(..) => Err("a guarded value with no fallback, which can be falsy".into()),
        Ex::Or(l, r) => {
            middle(l)?;
            value(r)
        }
        other => value(other),
    }
}

fn middle(ex: &Ex) -> Result<(), String> {
    match ex {
        Ex::Or(l, r) => {
            middle(l)?;
            middle(r)
        }
        Ex::And(_, v) => value(v),
        other => value(other),
    }
}

fn value(ex: &Ex) -> Result<(), String> {
    match ex {
        Ex::Json(v) => literal_labels(v),
        Ex::Str(s) => {
            let v: serde_json::Value = serde_json::from_str(s)
                .map_err(|_| "a string value that is not a JSON label list".to_string())?;
            literal_labels(&v)
        }
        _ => Err("a selector value that is not a literal label list".into()),
    }
}

fn literal_labels(v: &serde_json::Value) -> Result<(), String> {
    // A runs-on label is exactly one label: whitespace, a quote, a bracket or a comma inside it fails closed.
    let one = |s: &str| -> Result<(), String> { one_label(s).map(|_| ()) };
    match v {
        // A JSON-looking row is the list or string it spells: judge what it decodes to, label for label.
        serde_json::Value::String(s)
            if matches!(s.trim_start().chars().next(), Some('[' | '"')) =>
        {
            let decoded: serde_json::Value = serde_json::from_str(s.trim())
                .map_err(|e| format!("a label list that is not JSON (fail closed): {e}"))?;
            literal_labels(&decoded)
        }
        serde_json::Value::String(s) => one(s),
        serde_json::Value::Array(items) if !items.is_empty() => {
            items.iter().try_for_each(|i| match i {
                serde_json::Value::String(s) => one(s),
                _ => Err("a label list holding a non-string".into()),
            })
        }
        _ => Err("a value that is not a literal label list".into()),
    }
}

/// `${{ matrix.K }}`: every row of K, and every include/exclude entry, must be literal, with at least one row.
fn matrix_rows_literal(job: &Mapping, k: &str) -> Result<(), String> {
    let matrix = literal_matrix(job)?;
    let rows = dimension_rows(&matrix, k)? + include_rows(&matrix, k)?;
    if rows == 0 {
        return Err(format!("matrix.{k} has no literal rows"));
    }
    Ok(())
}

fn literal_matrix(job: &Mapping) -> Result<Mapping, String> {
    let Some(Value::Mapping(strategy)) = key(job, "strategy") else {
        return Err("matrix reference without a literal strategy mapping".into());
    };
    match key(&strategy, "matrix") {
        Some(Value::Mapping(matrix)) => Ok(matrix),
        _ => Err("strategy.matrix is not a literal mapping".into()),
    }
}

/// The literal rows of the dimension `k` itself.
fn dimension_rows(matrix: &Mapping, k: &str) -> Result<usize, String> {
    match key(matrix, k) {
        None => Ok(0),
        Some(Value::Sequence(v)) => {
            v.iter().try_for_each(literal_row)?;
            Ok(v.len())
        }
        Some(_) => Err(format!("matrix.{k} is not a literal list")),
    }
}

/// The rows `k` takes from `include` (counted) and `exclude` (checked for literals only).
fn include_rows(matrix: &Mapping, k: &str) -> Result<usize, String> {
    Ok(entries(matrix, "include", k, true)? + entries(matrix, "exclude", k, false)?)
}

fn entries(matrix: &Mapping, field: &str, k: &str, counts: bool) -> Result<usize, String> {
    let items = match key(matrix, field) {
        None => return Ok(0),
        Some(Value::Sequence(items)) => items,
        Some(_) => return Err(format!("matrix {field} is not a literal list")),
    };
    let mut rows = 0;
    for it in &items {
        if yaml_text(it).contains("${{") {
            return Err(format!("a matrix {field} entry holds an expression"));
        }
        if let (true, Value::Mapping(m)) = (counts, it) {
            if let Some(r) = key(m, k) {
                literal_row(&r)?;
                rows += 1;
            }
        }
    }
    Ok(rows)
}

fn literal_row(r: &Value) -> Result<(), String> {
    if yaml_text(r).contains("${{") {
        return Err("a matrix row holds an expression".into());
    }
    let v = match r {
        Value::String(s) if s.trim_start().starts_with(['[', '"']) => {
            serde_json::from_str(s.trim())
                .map_err(|_| "a matrix row is not JSON label text".to_string())?
        }
        Value::String(s) => serde_json::Value::String(s.clone()),
        Value::Sequence(_) => serde_json::to_value(r).map_err(|e| e.to_string())?,
        _ => return Err("a matrix row that is not a label list".into()),
    };
    literal_labels(&v)
}

fn yaml_text(v: &Value) -> String {
    serde_yaml::to_string(v).unwrap_or_default()
}

/// The one rule for a literal matrix row, read by every judge: no `${{ }}` in any key or value of it. GitHub
/// evaluates such a row, so its written text is not its value and no reader takes it as one.
pub fn row_is_literal(v: &Value) -> bool {
    !yaml_text(v).contains("${{")
}

/// The first mapping key that repeats in another case (`labels` and `Labels` in one map), anywhere in the document.
/// Two readings of one key are not a reading this judge takes, so the whole document is refused.
pub fn case_variant_key(v: &Value) -> Option<String> {
    match v {
        Value::Mapping(m) => {
            let mut seen: Vec<String> = Vec::new();
            for (k, child) in m.iter() {
                if let Some(s) = k.as_str() {
                    // a detection scan over keys, not a label: the wider fold flags more, the fail-closed direction
                    let l = s.to_lowercase();
                    if seen.contains(&l) {
                        return Some(s.to_string());
                    }
                    seen.push(l);
                }
                if let Some(bad) = case_variant_key(child) {
                    return Some(bad);
                }
            }
            None
        }
        Value::Sequence(items) => items.iter().find_map(case_variant_key),
        _ => None,
    }
}

/// True when `github.event_name` is compared with a literal that no listed (`KNOWN_EVENTS`) event carries.
fn compares_unlisted_literal(a: &Ex, b: &Ex) -> bool {
    match (a, b) {
        (Ex::Event, Ex::Str(s)) | (Ex::Str(s), Ex::Event) => {
            !KNOWN_EVENTS.iter().any(|k| k.eq_ignore_ascii_case(s))
        }
        _ => false,
    }
}

fn ident_name(k: &str) -> bool {
    !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ro` is the runs-on text as written (the `${{ }}` expression or a literal), taken as a YAML string value.
    fn outs(ro: &str, ev: &str) -> Result<Vec<Labels>, String> {
        runs_on_outcomes(&Value::String(ro.to_string()), ev, &Ok(None))
    }

    #[test]
    fn probe_leg_row_is_not_a_release_word_but_other_jobs_rows_are() {
        let j: Mapping =
            serde_yaml::from_str("strategy:\n  matrix:\n    job: [guard-tree, pr-review-sign]\n")
                .expect("yaml");
        let n = "probe / ${{ matrix.job }}";
        assert!(!release_job(
            "probe",
            &release_name(MINI_PROBE, "probe", n, &j)
        ));
        // mutation: drop the id check in release_name and the first assert goes red; the second pins fail-closed
        assert!(release_job(
            "legs",
            &release_name(MINI_PROBE, "legs", n, &j)
        ));
    }

    #[test]
    fn probe_exemption_is_scoped_to_mini_probe_yml() {
        let wf = "on:\n  pull_request:\n  push:\n    tags: ['v*']\njobs:\n  probe:\n    name: probe / ${{ matrix.job }}\n    strategy:\n      matrix:\n        job: [publish-crate]\n    runs-on: [self-hosted, Linux, X64, tier2]\n    steps:\n      - run: echo\n";
        // mutation: drop the `wf == MINI_PROBE` scope in release_name and this goes red (the row escapes judgement)
        assert!(!judge_text("other.yml", wf).is_empty());
    }

    #[test]
    fn light_seat_is_for_the_two_result_jobs_on_a_pull_request_only() {
        let refused = |wf: &str, job: &str, ev: &str, set: &str| {
            let text = format!(
                "on: [pull_request, push]\njobs:\n  {job}:\n    runs-on: ${{{{ github.event_name == '{ev}' && fromJSON('{set}') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}}}\n    steps: []\n"
            );
            judge_text(wf, &text)
                .iter()
                .any(|l| l.contains("names no discriminating label"))
        };
        let light = r#"["self-hosted","gate-light"]"#;
        for job in ["ci-gate", "gate"] {
            assert!(!refused("ci.yml", job, "pull_request", light), "{job}");
            assert!(refused("ci.yml", job, "push", light), "{job} on push");
        }
        assert!(refused("ci.yml", "other", "pull_request", light));
        assert!(refused("other.yml", "gate", "pull_request", light));
        let wider = r#"["self-hosted","Linux","gate-light"]"#;
        assert!(refused("ci.yml", "gate", "pull_request", wider));
    }

    #[test]
    fn expression_job_name_is_a_release_job() {
        assert!(release_job("build", "${{ matrix.x }}"));
        assert!(!release_job("build", "plain build"));
    }

    #[test]
    fn tag_push_publish_with_expression_name_on_tier2_fails() {
        let wf = "on:\n  pull_request:\n  push:\n    tags: ['v*']\njobs:\n  ship:\n    name: ${{ matrix.x }}\n    runs-on: [self-hosted, Linux, X64, tier2]\n    steps:\n      - run: echo hi\n";
        let out = judge_text("ci.yml", wf);
        assert!(out.iter().any(|l| l.contains("ship")), "{out:?}");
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

    fn all_paths(src: &str, event: &str) -> Result<Vec<V>, String> {
        let (ast, n) = parse(src)?;
        picks(n).iter().map(|p| eval(&ast, event, p)).collect()
    }

    fn label_sets(ro: &str, ev: &str) -> Vec<Labels> {
        outs(ro, ev).expect("judged")
    }

    // agy-0 item 3 / agy-1 item 1: unary `!` binds tighter than == and != (GitHub: (!'pull_request') != 'push')
    #[test]
    fn not_binds_tighter_than_equality() {
        assert!(!push_only("!github.event_name != 'push'"));
        // `!'a'` is a non-literal operand of `==`: outside the allowlist, so undecided (never coerced)
        assert!(undecided("!'a' == 'b'"));
    }

    /// The expression lies partly outside the allowlist, so no event is ruled out and no path is dropped.
    fn undecided(src: &str) -> bool {
        has_opaque(&parse(src).expect("parses").0)
    }

    #[test]
    fn release_not_precedence_routes_to_tier2() {
        let ro = "${{ !github.event_name != 'push' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}";
        let rel = label_sets(ro, "release");
        assert!(
            rel.iter().any(|o| o.iter().any(|t| t == "tier2")),
            "{rel:?}"
        );
    }

    // agy8: no coercion. A boolean compared with a string is outside the allowlist: undecided, not `0 == 0`
    #[test]
    fn boolean_equals_empty_string_is_undecided() {
        assert!(!push_only("(github.event_name == 'push') == ''"));
        assert!(undecided("false == ''"));
    }

    #[test]
    fn null_equals_zero_and_empty_string_are_undecided() {
        assert!(undecided("null == 0"));
        assert!(undecided("null == ''"));
    }

    #[test]
    fn numbers_and_bools_are_undecided() {
        assert!(undecided("1 == true"));
        assert!(undecided("'true' == true"));
    }

    #[test]
    fn string_equality_ignores_case() {
        let all = all_paths("'ABC' == 'abc'", "push").expect("parses");
        assert!(all.iter().all(truthy), "{all:?}");
    }

    // agy-0 item 3: fromJSON of a falsy scalar is falsy; fromJSON('[]') is an array, which is truthy
    #[test]
    fn fromjson_falsy_scalars_are_falsy() {
        for src in ["fromJSON('false')", "fromJSON('\"\"')"] {
            let all = all_paths(src, "push").expect("parses");
            assert!(all.iter().all(|v| !truthy(v)), "{src}: {all:?}");
        }
        // a number or null decoded from fromJSON is outside the allowlist: undecided, never a falsy value
        for src in ["fromJSON('0')", "fromJSON('null')"] {
            assert!(undecided(src), "{src}");
        }
        let all = all_paths("fromJSON('[]')", "push").expect("parses");
        assert!(all.iter().all(truthy), "{all:?}");
    }

    #[test]
    fn fromjson_null_in_a_runs_on_ternary_fails_closed() {
        // `fromJSON('null')` is undecided, so the ternary can yield a boolean: no label set, the runs-on is refused
        let ro = "${{ fromJSON('null') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}";
        assert!(outs(ro, "pull_request").is_err());
    }

    // agy8 item 1: the events the judge walks come from the parsed AST, on either side of the comparison
    #[test]
    fn compared_events_read_the_parsed_ast_on_both_sides() {
        let evs = compared_events(
            "${{ 'quirky-event'==github.event_name || github.event_name != 'other-event' }}",
            &serde_yaml::Value::Null,
        )
        .expect("lists");
        assert!(evs.iter().any(|e| e == "quirky-event"), "{evs:?}");
        assert!(evs.iter().any(|e| e == "other-event"), "{evs:?}");
        assert!(evs.iter().any(|e| e == ANY_OTHER_EVENT), "{evs:?}");
    }

    // agy8 item 2: a path not taken is dropped only when the grammar proves it; an empty-label path is a FAIL
    #[test]
    fn decided_falsy_path_is_dropped_and_an_undecided_one_fails() {
        let decided = "${{ github.event_name == 'push' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}";
        assert!(
            outs(decided, "pull_request").is_err(),
            "no runner on any path"
        );
        assert!(
            outs(decided, "push").is_ok(),
            "the taken path keeps its labels"
        );
        let undecided =
            "${{ vars.X == 'a' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}";
        assert!(
            outs(undecided, "pull_request").is_err(),
            "a falsy path the grammar cannot prove not taken is a FAIL"
        );
    }

    // GitHub: && and || return an operand value, not a boolean
    #[test]
    fn and_or_return_operand_values() {
        let v = all_paths("'a' && 'b'", "push").expect("parses");
        assert!(matches!(&v[0], V::S(s) if s == "b"), "{v:?}");
        let v = all_paths("'' && 'b'", "push").expect("parses");
        assert!(matches!(&v[0], V::S(s) if s.is_empty()), "{v:?}");
        let v = all_paths("'' || 'x'", "push").expect("parses");
        assert!(matches!(&v[0], V::S(s) if s == "x"), "{v:?}");
    }

    // GitHub: the event name compares case-insensitively
    #[test]
    fn event_name_equality_ignores_case() {
        let ro = "${{ github.event_name == 'PULL_REQUEST' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}";
        let sets = label_sets(ro, "pull_request");
        assert!(
            sets.iter().any(|o| o.iter().any(|t| t == "clean-room")),
            "{sets:?}"
        );
    }

    // agy-0 item 2 / agy-1 item 2: the PR event set is one set; pull_request_target is a PR event
    #[test]
    fn push_only_reads_every_pr_event() {
        assert!(!push_only("github.event_name == 'pull_request_target'"));
        assert!(!push_only("github.event_name == 'pull_request'"));
        assert!(push_only("github.event_name == 'push'"));
    }

    #[test]
    fn pr_matrix_clean_room_sees_pull_request_target() {
        let j: Mapping = serde_yaml::from_str(
            r#"runs-on: '${{ github.event_name == ''pull_request_target'' && fromJSON(''["self-hosted","Linux","X64","clean-room"]'') || fromJSON(''["self-hosted","Linux","X64","tier2"]'') }}'
"#,
        )
        .expect("yaml");
        assert!(pr_matrix_clean_room(&j, &["pull_request_target"]).is_some());
        assert!(pr_matrix_clean_room(&j, &[]).is_none());
    }

    // agy-0 item 1: the reusable literal guard had an inverted excl polarity
    fn reusable(cond: &str, with_ro: &str) -> String {
        format!(
            "on: [push, pull_request]\njobs:\n  c:\n    if: {cond}\n    uses: paiml/.github/.github/workflows/pr-gate.yml@8289382dfd2852714a7fa14868a7545c91cd98e6\n    with:\n      runs_on: {with_ro}\n"
        )
    }

    #[test]
    fn push_only_reusable_literal_tier2_is_red() {
        let t = reusable(
            "github.event_name == 'push'",
            "'[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]'",
        );
        assert!(
            judge_text("ci.yml", &t)
                .iter()
                .any(|l| l.contains("unconditional literal reusable runs_on")),
            "{t}"
        );
    }

    #[test]
    fn pr_only_reusable_literal_tier2_is_not_flagged_on_push() {
        let t = reusable(
            "github.event_name == 'pull_request'",
            "'[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]'",
        );
        assert!(
            !judge_text("ci.yml", &t)
                .iter()
                .any(|l| l.contains("unconditional literal")),
            "{t}"
        );
    }

    // agy-1 item 3: an expression in a reusable runs_on is evaluated, not waved through
    #[test]
    fn reusable_expression_literal_tier2_is_red() {
        let t = reusable("true", "\"${{ '[\\\"self-hosted\\\",\\\"tier2\\\"]' }}\"");
        assert!(
            judge_text("ci.yml", &t)
                .iter()
                .any(|l| l.contains("unconditional literal reusable runs_on")),
            "{t}"
        );
    }

    // agy-1 item 4 / agy-0 item 3: the evaluator's constructs and the fail-closed boundary
    #[test]
    fn outside_property_is_one_atom() {
        // agy8 refinement: a property outside the allowlist is ONE enumerated atom, never a parse failure
        assert!(parse("github.event.pull_request.draft").is_ok());
        assert!(undecided("github.event.pull_request.draft != true"));
        assert!(parse("vars.PR_SPOT_OPTIN == '1'").is_ok());
        // the ref family is in the allowlist: a comparison with a literal is an in-grammar atom, not an outside one
        assert!(!undecided("github.ref == 'refs/heads/main'"));
        assert!(!undecided("startsWith(github.ref, 'refs/tags/')"));
    }

    // agy8 refinement: per-atom, not per-expression. A falsy grammar atom makes the `&&` falsy whatever the outside atom.
    #[test]
    fn falsy_grammar_conjunct_rules_out_an_event_despite_an_outside_atom() {
        assert!(push_only(
            "github.event_name == 'push' && needs.x.outputs.y != '1'"
        ));
        assert!(push_only(
            "github.event_name == 'push' && github.event.pull_request.draft != true"
        ));
        assert!(!can_run_on(
            "github.event_name == 'push' && needs.x.result == 'success'",
            "pull_request"
        ));
        assert!(can_run_on(
            "github.event_name == 'push' && needs.x.result == 'success'",
            "push"
        ));
    }

    // agy8 refinement: a comparison over a number or a hex string is one outside atom, never coerced
    #[test]
    fn number_comparison_is_one_undecided_atom() {
        assert!(undecided("'0x0' == 0"));
        assert!(!push_only("'0x0' == 0"));
        assert!(can_run_on(
            "'0x1' == 1 || github.event_name == 'push'",
            "pull_request"
        ));
    }

    // agy8 refinement: an unknown function is one atom, and its arguments must still parse
    #[test]
    fn unknown_function_is_one_atom() {
        assert!(undecided("hashFiles('a') == 'x'"));
        assert!(!push_only("hashFiles('a') == 'x'"));
        assert!(parse("hashFiles('a' || 'b') == 'x'").is_err());
    }

    #[test]
    fn unparseable_if_is_decided_by_its_leading_and() {
        // `github.ref` fails closed, but `event_name == 'push'` is false on every PR event, so the `&&` is falsy
        assert!(push_only(
            "github.event_name == 'push' && github.ref == 'refs/heads/main'"
        ));
        // a top-level `||` can rescue the right side, so the leading conjunct decides nothing
        assert!(!push_only(
            "github.event_name == 'push' && github.ref == 'x' || github.ref == 'y'"
        ));
        // a leading conjunct that is true on a PR event does not make the job push-only
        assert!(!push_only(
            "github.event_name == 'pull_request' && github.ref == 'refs/heads/main'"
        ));
    }

    #[test]
    fn string_functions_are_modelled() {
        // literal-only calls are decided
        let all = all_paths("contains('Pull_Request', 'request')", "push").expect("parses");
        assert!(all.iter().all(truthy), "{all:?}");
        // over github.event_name the call is one undecided atom (agy9): both truth values are enumerated, so no
        // event can be excluded by a string function the judge does not model
        for (src, ev) in [
            ("startsWith(github.event_name, 'PUSH')", "push"),
            ("endsWith('release', github.event_name)", "release"),
        ] {
            let all = all_paths(src, ev).expect("parses");
            assert!(
                all.iter().any(truthy) && all.iter().any(|v| !truthy(v)),
                "{src}: {all:?}"
            );
        }
    }
}

#[cfg(test)]
mod agy_round5_tests {
    use super::*;

    fn outs_of(ro: &str, ev: &str) -> Vec<Labels> {
        runs_on_outcomes(&Value::String(ro.to_string()), ev, &Ok(None)).expect("evaluates")
    }

    fn any_has(outs: &[Labels], label: &str) -> bool {
        outs.iter().any(|o| o.iter().any(|t| t == label))
    }

    // class 1: a comparison over an unknown input under `||` is unknown, so both branches are enumerated
    #[test]
    fn unknown_under_or_in_compare_reaches_spot_branch_on_release() {
        let ro = r#"${{ (vars.X || '') == 'a' && fromJSON('["self-hosted","Linux","X64","burst-x64"]') || fromJSON('["self-hosted","Linux","X64","clean-room"]') }}"#;
        let outs = outs_of(ro, "push");
        assert!(any_has(&outs, "burst-x64"), "{outs:?}");
    }

    #[test]
    fn unknown_under_or_in_compare_reaches_clean_room_branch_on_pull_request() {
        let ro = r#"${{ (vars.X || '') == 'a' && fromJSON('["self-hosted","Linux","X64","clean-room"]') || fromJSON('["self-hosted","Linux","X64","tier2"]') }}"#;
        let outs = outs_of(ro, "pull_request");
        assert!(any_has(&outs, "clean-room"), "{outs:?}");
    }

    #[test]
    fn if_comparing_an_unknown_under_or_is_not_push_only() {
        assert!(!push_only("(vars.X || '') == 'a'"));
    }

    #[test]
    fn if_with_unknown_compare_under_or_can_run_on_push() {
        assert!(can_run_on(
            "github.event_name == 'pull_request' || (vars.X || '') == 'a'",
            "push"
        ));
    }

    // class 2: fromJSON(matrix.K) and a literal runs-on decode the JSON string, so `\uXXXX` is the label it spells
    #[test]
    fn matrix_row_unicode_escape_decodes_to_clean_room() {
        let job: Mapping = serde_yaml::from_str(
            "strategy:\n  matrix:\n    labels:\n      - '[\"self-hosted\",\"Linux\",\"X64\",\"\\u0063lean-room\"]'\n",
        )
        .expect("yaml");
        let outs = runs_on_outcomes(
            &Value::String("${{ fromJSON(matrix.labels) }}".to_string()),
            "pull_request",
            &matrix_model(&job),
        )
        .expect("evaluates");
        assert!(any_has(&outs, "clean-room"), "{outs:?}");
    }

    #[test]
    fn matrix_row_unicode_escape_decodes_to_burst_label() {
        let job: Mapping = serde_yaml::from_str(
            "strategy:\n  matrix:\n    labels:\n      - '[\"self-hosted\",\"Linux\",\"X64\",\"tier2\",\"\\u0062urst-x64\"]'\n",
        )
        .expect("yaml");
        let outs = runs_on_outcomes(
            &Value::String("${{ fromJSON(matrix.labels) }}".to_string()),
            "pull_request",
            &matrix_model(&job),
        )
        .expect("evaluates");
        assert!(any_has(&outs, "burst-x64"), "{outs:?}");
    }

    #[test]
    fn literal_runs_on_unicode_escape_decodes_to_clean_room() {
        let outs = outs_of(
            r#"["self-hosted","Linux","X64","\u0063lean-room"]"#,
            "pull_request",
        );
        assert!(any_has(&outs, "clean-room"), "{outs:?}");
    }

    // class 4: a tag push is a `push` event; there is no separate `tags` event to evaluate
    #[test]
    fn reusable_literal_checks_no_synthetic_tags_event() {
        let ro = Value::String("${{ github.event_name == 'push' }}".to_string());
        let evs = compared_events("", &ro).expect("expression parses");
        assert!(!evs.iter().any(|e| e == "tags"), "{evs:?}");
    }
}

/// ORDER 146 round 7 (aprender#7781): every lane example, verbatim, red first. Each must be refused.
#[cfg(test)]
mod agy7_tests {
    use super::judge_text;

    fn red(wf: &str, text: &str) -> Vec<String> {
        let lines = judge_text(wf, text);
        assert!(!lines.is_empty(), "expected RED, judged PASS:\n{text}");
        lines
    }

    #[test]
    fn agy7_pr_sequence_falsy_clean_room_branch_is_red() {
        red(
            "ci.yml",
            r#"on: pull_request
jobs:
  t:
    runs-on: [self-hosted, Linux, X64, clean-room, "${{ vars.OPT && 'intel' }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_push_sequence_falsy_clean_room_branch_is_red() {
        red(
            "ci.yml",
            r#"on: push
jobs:
  t:
    runs-on: [self-hosted, burst-x64, burst-public, "${{ vars.OPT && 'clean-room' }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_release_sequence_falsy_clean_room_branch_is_red() {
        red(
            "release.yml",
            r#"on: release
jobs:
  publish:
    runs-on: [self-hosted, Linux, X64, "${{ vars.OPT && 'clean-room' }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_release_empty_string_branch_is_red() {
        red(
            "release.yml",
            r#"on: release
jobs:
  publish:
    runs-on: [self-hosted, Linux, X64, "${{ vars.USE_CLEAN == '1' && 'clean-room' || '' }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_pr_intel_exemption_from_empty_branch_is_red() {
        red(
            "ci.yml",
            r#"on: pull_request
jobs:
  t:
    runs-on: [self-hosted, Linux, X64, clean-room, "${{ vars.X == '1' && 'intel' || '' }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_pr_matrix_row_with_expression_is_red() {
        red(
            "ci.yml",
            r#"on: pull_request
jobs:
  t:
    strategy:
      matrix:
        labels:
          - '["self-hosted", "Linux", "X64", "${{ ''clean-room'' }}"]'
    runs-on: ${{ fromJSON(matrix.labels) }}
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_push_matrix_row_with_expression_is_red() {
        red(
            "ci.yml",
            r#"on: push
jobs:
  t:
    strategy:
      matrix:
        labels:
          - '["self-hosted", "${{ ''burst-x64'' }}"]'
    runs-on: [self-hosted, "${{ fromJSON(matrix.labels) }}"]
    steps: []
"#,
        );
    }

    #[test]
    fn agy7_pr_empty_runs_on_list_is_red() {
        red(
            "ci.yml",
            "on: pull_request\njobs:\n  t:\n    runs-on: []\n    steps: []\n",
        );
    }

    #[test]
    fn agy7_pr_reusable_json_string_clean_room_is_red() {
        red(
            "ci.yml",
            r#"on: pull_request
jobs:
  t:
    uses: ./.github/workflows/callee.yml
    with:
      runs_on: '"\u0063lean-room"'
"#,
        );
    }

    #[test]
    fn agy7_list_with_opaque_expression_element_is_red() {
        red(
            "ci.yml",
            r#"on: [push, pull_request, merge_group]
jobs:
  t:
    runs-on: [self-hosted, Linux, X64, tier2, "${{ github.event_name == 'pull_request' && 'tier2' || '' && 'matrix.' }}"]
    steps: []
"#,
        );
    }
}

#[cfg(test)]
mod agy9_tests {
    use super::*;

    #[test]
    fn comparing_an_opaque_operand_takes_one_atom() {
        // each `needs.x.result == 'success'` is one undecided atom; a second, discarded atom doubled the count
        let src = "needs.a.result == 'success' && needs.b.result == 'success' && needs.c.result == 'success' \
                   && needs.d.result == 'success' && needs.e.result == 'success'";
        let (_, n) = parse(src).expect("five opaque comparisons parse within MAX_ATOMS");
        assert_eq!(n, 5);
    }
}

/// ORDER 146 round 11 (aprender#7781): a tag push is a `push` event. `tags` is a `push:` filter, never an event.
#[cfg(test)]
mod agy11_tests {
    use super::{compared_events, judge_text};

    const TAG_PUSH_EXPR: &str = "${{ github.event_name == 'push' && '[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]' || '[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]' }}";

    #[test]
    fn tag_push_expression_is_judged_on_push_and_passes_on_clean_room() {
        let wf = format!(
            "on:\n  push:\n    tags: ['v*']\njobs:\n  publish:\n    runs-on: {TAG_PUSH_EXPR}\n    steps:\n      - run: echo hi\n"
        );
        let lines = judge_text("publish.yml", &wf);
        assert!(lines.is_empty(), "expected PASS, judged: {lines:?}");
    }

    #[test]
    fn tag_push_expression_lists_no_tags_event() {
        let ro = serde_yaml::Value::String(TAG_PUSH_EXPR.to_string());
        let evs = compared_events("", &ro).expect("expression parses");
        assert!(!evs.iter().any(|e| e == "tags"), "{evs:?}");
        assert!(evs.iter().any(|e| e == "push"), "{evs:?}");
    }
}

/// ORDER 146 round 12 (aprender#7781), lane 1: GitHub compares and searches strings with OrdinalIgnoreCase, which
/// folds Unicode; this judge folds ASCII only. A comparison or a contains/startsWith/endsWith over a non-ASCII
/// operand is one undecided atom, enumerated both ways, and a runner label holding a non-ASCII char is refused.
/// Each example is a lane example verbatim.
#[cfg(test)]
mod agy12_tests {
    use super::*;

    // lane example A: `'é' == 'É'` routes a release job to a burst label when GitHub folds it equal
    const RELEASE_EQ: &str = "on: release\njobs:\n  publish:\n    runs-on: ${{ 'é' == 'É' && fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n";

    // lane example B: `if: "'é' == 'É'"` on a PR job skipped the clean-room check (push_only read it as true)
    const PR_IF_EQ: &str = "on: pull_request\njobs:\n  t:\n    if: \"'é' == 'É'\"\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";

    // lane example C: `startsWith('İ', 'i')` is true to this judge, false to GitHub
    const RELEASE_STARTS: &str = "on: release\njobs:\n  publish:\n    runs-on: ${{ startsWith('İ', 'i') && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') || fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') }}\n    steps: []\n";

    // lane example D: `if: "!startsWith('İ', 'i')"` on a PR job
    const PR_IF_STARTS: &str = "on: pull_request\njobs:\n  t:\n    if: \"!startsWith('İ', 'i')\"\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";

    #[test]
    fn lane_a_release_non_ascii_equality_is_not_a_decided_clean_room_route() {
        assert!(
            !judge_text("release.yml", RELEASE_EQ).is_empty(),
            "judged PASS"
        );
    }

    #[test]
    fn lane_b_pr_non_ascii_equality_if_is_not_push_only() {
        assert!(!push_only("'é' == 'É'"), "read as push-only");
        assert!(can_run_on("'é' == 'É'", "pull_request"));
    }

    #[test]
    fn lane_b_pr_non_ascii_equality_if_is_judged_on_a_pr_runner() {
        assert!(!judge_text("ci.yml", PR_IF_EQ).is_empty(), "judged PASS");
    }

    #[test]
    fn lane_c_release_non_ascii_starts_with_is_not_a_decided_clean_room_route() {
        assert!(
            !judge_text("release.yml", RELEASE_STARTS).is_empty(),
            "judged PASS"
        );
    }

    #[test]
    fn lane_d_pr_non_ascii_starts_with_if_is_not_push_only() {
        assert!(!push_only("!startsWith('İ', 'i')"), "read as push-only");
        assert!(can_run_on("!startsWith('İ', 'i')", "pull_request"));
        assert!(
            !judge_text("ci.yml", PR_IF_STARTS).is_empty(),
            "judged PASS"
        );
    }

    // a non-ASCII label is refused where it is read: a literal, a JSON array item, a bare text, a matrix row
    #[test]
    fn non_ascii_runner_label_literal_is_refused() {
        assert!(
            string_labels("[\"clean-room\", \"tier2é\"]").is_err(),
            "array item"
        );
        assert!(string_labels("tier2é clean-room").is_err(), "bare text");
        assert!(string_labels("\"clean-róom\"").is_err(), "JSON string");
    }

    #[test]
    fn non_ascii_runner_label_from_fromjson_is_refused() {
        let arr = V::J(serde_json::json!(["self-hosted", "clean-room", "tier2é"]));
        assert!(labels_of(&arr).is_err(), "fromJSON array item");
        assert!(
            labels_of(&V::S("tier2é".to_string())).is_err(),
            "fromJSON string"
        );
        assert!(
            json_labels(&serde_json::json!(["clean-room", "tier2é"])).is_err(),
            "matrix row"
        );
        assert!(
            literal_labels(&serde_json::json!("tier2é")).is_err(),
            "selector value"
        );
    }

    #[test]
    fn ascii_folding_still_decides_equality_and_calls() {
        assert!(
            push_only("'ABC' == 'abc' && github.event_name == 'push'"),
            "ASCII folding must still decide"
        );
        let all = all_paths("contains('Pull_Request', 'request')", "push").expect("parses");
        assert!(all.iter().all(truthy), "{all:?}");
    }

    #[test]
    fn ci_capability_label_is_discriminating_on_pull_request() {
        let cx = FileCtx {
            wf: "ci.yml",
            triggers: &[],
            pr_events: vec!["pull_request"],
            release_file: false,
            choices: BTreeMap::new(),
        };
        let ro: Value = serde_yaml::from_str("[self-hosted, ci]").expect("yaml");
        let fails = discrim_fails(&cx, "pr-fast", "", &ro, &Ok(None));
        assert!(
            fails.is_empty(),
            "removing \"ci\" from DISCRIM must fail this test: {fails:?}"
        );
    }

    fn all_paths(src: &str, event: &str) -> Result<Vec<V>, String> {
        let (ast, n) = parse(src)?;
        picks(n).iter().map(|p| eval(&ast, event, p)).collect()
    }
}
