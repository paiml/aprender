//! Spot (burst) pool routing, judged on the PARSED workflow documents, never on raw lines.
//!
//! Every `.yml` and `.yaml` under `.github/workflows/` is parsed with the workspace's own YAML
//! crate (`serde_yaml`, which rejects duplicate keys), so quoted keys, escapes, flow style and
//! anchors resolve before anything is judged. Rules, for EVERY job of EVERY workflow, whatever
//! its trigger:
//!  (a) GitHub routes a job to a seat when the job's labels are a SUBSET of the seat's labels, so
//!      a job's resolved `runs-on` must hold a label no spot seat carries (or a runner group on the
//!      committed non-spot list). `[self-hosted]`, `[self-hosted, Linux]`, `[self-hosted, Linux,
//!      pool2, ffmpeg]`, `{labels: [...]}` and matrix options are all judged by that rule.
//!  (b) the only jobs that may route to the spot pool are the three ci.yml aggregators, and only
//!      with their one canonical expression. They must have permissions exactly `contents: read`,
//!      no scalar naming secrets, a token or id-token, and no checkout, cache or artifact step that
//!      is not skipped on `pull_request`.
//!  (c) a `cond && fromJSON('A') || fromJSON('B')` expression is judged on BOTH branches; any other
//!      expression, and any reusable call this file cannot read or does not allowlist, is red.
//!  (d) ci.yml's top-level `permissions` may be at most `contents: read`, and it names no secrets.
//!  (e) cannot judge = red: parse failure, a duplicate key, a merge key or tag, a second document,
//!      a non-mapping document or `jobs`, a job with neither `runs-on` nor `uses`, an unmodelled
//!      `runs-on` shape, an empty or missing directory.
//!  (f) the guard is wired, unmasked, into `mg-reuse-self-test`, the ci.yml job that runs on
//!      pull_request, merge_group AND push, and that job is a need of `gate`.

use provable_contracts::pr_runner_labels::{
    ascii_key, can_run_on, case_variant_key, compared_events, judge_text, key, local_use,
    matrix_model, only_pull_request, pr_matrix_clean_room, row_is_literal, runs_on_outcomes,
    runs_on_shape_refusals, LocalUse, Mx, PrReach, KNOWN_EVENTS,
};
use serde_yaml::{Mapping, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const SPOT: &str = r#"["self-hosted","X64","burst-x64","burst-public"]"#;
const WT: &str = r#"["self-hosted","Linux","clean-room"]"#;
const X64: &str = r#"["self-hosted","Linux","X64","clean-room"]"#;
// ORDER 146: a pull_request run without the spot opt-in lands on tier2; push and merge_group keep clean-room.
const WT_TIER2: &str = r#"["self-hosted","Linux","tier2"]"#;
const X64_TIER2: &str = r#"["self-hosted","Linux","X64","tier2"]"#;
/// ORDER 146 / ORDER 154 item 1 (usf-cop ruling): ordinary PR checks run on the general pool `[self-hosted, tier2]`,
/// spot or local, so this pool label is allowed on a non-canonical job. Release, publish, sign, tag and attest
/// jobs are never exempt: they stay on clean-room (pr_runner_labels judges the PR event side).
const PR_POOL_LABEL: &str = "tier2";

/// A label that only a spot seat can carry, so a PR-routed job naming it reaches spot. Compared lower-case.
fn spot_only_label(l: &str) -> bool {
    // fail closed: a non-ASCII label reads as a spot label (ORDER 146 r16 item A)
    let Some(l) = ascii_key(l) else { return true };
    l.starts_with("burst")
        || (SPOT_SEAT_LABELS.contains(&l.as_str())
            && !["self-hosted", "linux", "x64"].contains(&l.as_str()))
}

/// `pr_only`: the workflow's `on:` names only pull_request, so neither a push nor a merge_group run can reach a plain
/// tier2 list (merge_group stays on clean-room, ORDER 146).
/// A release job by id: release, publish, sign, tag or attest in the id, except the exact ids that contain
/// 'sign'/'tag' but are not release jobs. Release-named jobs are never exempt from the clean-room rule.
fn release_named(job: &str) -> bool {
    // fail closed: a non-ASCII job name is release-named (ORDER 146 r16 item A)
    let Some(name) = ascii_key(job) else {
        return true;
    };
    let exempt = ["design", "assign", "stage", "staging", "vintage"].contains(&name.as_str());
    !exempt
        && ["release", "publish", "sign", "tag", "attest"]
            .iter()
            .any(|w| name.contains(w))
}

/// The events a GitHub workflow can be triggered by, as this judge models them. Pull-request events first.
const PR_EVENT_NAMES: [&str; 2] = ["pull_request", "pull_request_target"];
/// The PR-pool exemption, decided on the DECODED runs-on for every event the job can run on (the lib's evaluator
/// decides which: an `if:` it cannot evaluate can run on all of them, fail closed). On a PR event the job must
/// name the pool in every label set and no spot-only label; on any other event it must land on clean-room, which
/// is the release pool (`smells_pr_expr_ok`'s rule). A `${{ }}` element, a `fromJSON` escape or a matrix row is
/// decoded by the lib first, so none of them can hide a spot label. A PR-only workflow judges only pull_request.
fn on_pr_pool_mx(job: &str, mx: &Mx, ro: &Value, if_text: &str, pr_only: bool) -> bool {
    pool_verdict(job, mx, ro, if_text, pr_only).unwrap_or(false)
}

/// `Some(true)`: a runnable event lands on the PR pool. `Some(false)`: every runnable event's outcome is decided
/// and none is the PR pool (a clean-room seat, say). `None`: an outcome the judge cannot decide.
fn pool_verdict(job: &str, mx: &Mx, ro: &Value, if_text: &str, pr_only: bool) -> Option<bool> {
    if release_named(job) {
        return None;
    }
    let mut names_pool = false;
    let mut decided = false;
    // an events list the lib cannot give (an `if:` or runs-on it does not parse) decides nothing: undecided
    let evs = judged_for(if_text, ro).ok()?;
    for ev in evs
        .iter()
        .map(String::as_str)
        .filter(|ev| runnable(ev, if_text, pr_only))
    {
        let outs = event_outcomes(ro, ev, mx)?;
        // an event with no runner names nothing; the verdict stands on the events that do (positive evidence)
        decided |= !outs.is_empty();
        names_pool = event_pool(&outs, ev, names_pool)?;
    }
    decided.then_some(names_pool)
}

/// Whether `ev` can run the job. The lib's evaluator decides whether the `if:` can be true on this event (an `if:` it
/// cannot read can be). `${{ cond && fromJSON(A) }}` has no runs-on on an event where `cond` is false: the lib skips it.
fn runnable(ev: &str, if_text: &str, pr_only: bool) -> bool {
    !(pr_only && ev != "pull_request" || !can_run_on(if_text, ev))
}

/// Folds the outcomes of one runnable event into `names_pool`; `None` when one is undecided.
fn event_pool(outs: &[Vec<String>], ev: &str, names_pool: bool) -> Option<bool> {
    let pr = PR_EVENT_NAMES.contains(&ev);
    let mut acc = names_pool;
    for o in outs {
        acc = fold_outcome(&o, pr, ev, acc)?;
    }
    Some(acc)
}

/// One outcome's verdict folded into `names_pool`. The pool label on a run that is not the PR-pool route (a
/// pull_request_target gate) is still a spot landing: undecided, so the caller's reaches_spot fallback judges it.
fn fold_outcome(o: &[String], pr: bool, ev: &str, names_pool: bool) -> Option<bool> {
    let pool = outcome_verdict(o, pr, ev)?;
    // the outcome's OWN verdict: another event's pool credit never excuses this one
    if !pool && o.iter().any(|t| t == PR_POOL_LABEL) {
        return None;
    }
    Some(names_pool || pool)
}

/// The runs-on label sets `ro` can take on `ev`, from the lib's evaluator. An error is refused by the caller: there is
/// no fallback that reads the expression again, because a second reader can disagree with the evaluator.
fn event_outcomes(ro: &Value, ev: &str, mx: &Mx) -> Option<Vec<Vec<String>>> {
    match runs_on_outcomes(ro, ev, mx) {
        Ok(o) => Some(o),
        // the lib refuses an empty outcome set; for the pool verdict it is an event the job names no runner on.
        // The file-level allowlist refuses a guarded value with no fallback, so a real workflow never reaches this.
        Err(e) if e.starts_with("runs-on names no runner on any path") => Some(Vec::new()),
        Err(_) => None,
    }
}

/// Every event the spot judges walk for this job. The lib reads the events from the parsed `if:` and runs-on
/// expressions: the modelled events, each event name they compare `github.event_name` with, and `ANY_OTHER_EVENT`.
/// An expression the lib does not parse gives an error, which the caller refuses (fail closed).
fn judged_for(if_text: &str, ro: &Value) -> Result<Vec<String>, String> {
    compared_events(if_text, ro)
}

/// One outcome's verdict: `None` refuses it; `Some(names_pool)` accepts it, where `names_pool` says it
/// credits the PR pool (only on a `pull_request` run).
fn outcome_verdict(o: &[String], pr: bool, ev: &str) -> Option<bool> {
    let pool = o.iter().any(|t| t == PR_POOL_LABEL);
    // an expression the lib left unevaluated, a spot-only label, or a label set every spot seat carries
    // without the pool label (a spot seat can take it) is refused
    if o.iter().any(|t| spot_only_label(t) || t.contains("${{"))
        || !pool && o.iter().all(|t| seat_carried(t))
    {
        return None;
    }
    let clean = o.iter().any(|t| t == "clean-room");
    if pr {
        // only a pull_request run names the pool: a pull_request_target gate is not the PR-pool route
        Some(pool && ev == "pull_request")
    } else if !clean || pool {
        None
    } else {
        Some(false)
    }
}

/// The `on_pr_pool_mx` rule for a job with no modelled matrix (the unit-test shape).
fn on_pr_pool(job: &str, ro: &Value, if_text: &str, pr_only: bool) -> bool {
    on_pr_pool_mx(job, &Ok(None), ro, if_text, pr_only)
}

fn canonical(job: &str) -> Option<String> {
    let (clean, tier2) = match job {
        "workspace-test" => (WT, WT_TIER2),
        "ci-gate" | "gate" => (X64, X64_TIER2),
        _ => return None,
    };
    Some(format!(
        "${{{{ (github.event_name == 'pull_request' && vars.PR_SPOT_OPTIN == '1') && fromJSON('{SPOT}') || github.event_name == 'pull_request' && fromJSON('{tier2}') || fromJSON('{clean}') }}}}"
    ))
}

/// Labels a spot seat carries, as a committed dated snapshot (2026-11-19), not a live read: re-measure
/// before trusting it for a new seat family. `x64` and `burst-public` are added on purpose (an arch
/// label may appear on a seat, and `burst-public` is the PR-only spot label; `spot` is added per review of #7883,
/// not from a live read: no spot seat was online when this was written). Compared lower-case.
/// Any label of the generic pool-class form (letters then digits, e.g. `pool2`) also counts as seat-carried, so a
/// class label never makes a job look safe.
const SPOT_SEAT_LABELS: [&str; 7] = [
    "self-hosted",
    "linux",
    "x64",
    "ffmpeg",
    "burst-x64",
    "burst-public",
    "spot",
];

fn seat_carried(l: &str) -> bool {
    // fail closed: a non-ASCII label is carried by a seat (ORDER 146 r16 item A)
    let Some(l) = ascii_key(l) else { return true };
    let digits = l.trim_start_matches(|c: char| c.is_ascii_lowercase());
    let class_label =
        digits.len() < l.len() && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit());
    class_label || SPOT_SEAT_LABELS.contains(&l.as_str())
}

/// Runner groups known to hold no spot seat (same dated snapshot). Any other group is red (cannot judge).
const NON_SPOT_GROUPS: [&str; 1] = ["Default"];

/// EXTERNAL reusable calls this repo makes: the exact `uses` string. Anything else is red.
const EXTERNAL_CALLS: [&str; 3] = [
    "paiml/.github/.github/workflows/runner-smells.yml@d768b8ac5abfa7d0038470fd38023a15323ac0aa",
    "paiml/.github/.github/workflows/pr-gate.yml@8289382dfd2852714a7fa14868a7545c91cd98e6",
    "paiml/.github/.github/workflows/fork-pr-closer.yml@830147e62523b292823e3134943de10265c4569e",
];
/// The one `with.runs_on` an external call may pass is the PR-only expression (`smells_pr_expr_ok`); a bare
/// unconditional tier2 literal is refused, it would scan tier2 on push.

/// Every scalar (keys and values) under `v`; a merge key or a tag cannot be judged.
fn scalars(v: &Value, out: &mut Vec<String>, why: &mut Vec<String>) {
    match v {
        Value::String(s) => out.push(s.clone()),
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Null => {}
        Value::Sequence(s) => s.iter().for_each(|x| scalars(x, out, why)),
        Value::Mapping(m) => {
            for (k, x) in m {
                if k.as_str() == Some("<<") {
                    why.push("merge key `<<` is not modeled".into());
                }
                scalars(k, out, why);
                scalars(x, out, why);
            }
        }
        Value::Tagged(_) => why.push("tagged value is not modeled".into()),
    }
}

fn all_scalars(v: &Value, why: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    scalars(v, &mut out, why);
    out
}

/// Ok when this label list holds one literal label no spot seat carries (a job runs only on a seat
/// whose labels include ALL of the job's labels). An unresolved `${{` element proves nothing.
fn leaves_spot(v: &Value) -> Result<(), String> {
    let ls: Vec<String> = match v {
        Value::String(s) => vec![s.clone()],
        Value::Sequence(q) => q
            .iter()
            .map(|x| x.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or("a label is not a plain string")?,
        _ => return Err("runs-on shape is not modeled".into()),
    };
    if ls.is_empty() {
        return Err("empty label list".into());
    }
    let outside = ls.iter().any(|l| !l.contains("${{") && !seat_carried(l));
    if outside {
        Ok(())
    } else {
        Err(format!(
            "labels {ls:?} are a subset of the spot seat labels, or unresolved"
        ))
    }
}

/// A JSON-looking string is the list or map it spells, decoded after trimming (a leading tab is whitespace, not a
/// shape change). A JSON-looking string that does not decode fails closed: it is never kept as a raw label.
fn as_json(v: &Value) -> Result<Value, String> {
    match v {
        Value::String(s) if matches!(s.trim_start().chars().next(), Some('[' | '{' | '"')) => {
            serde_yaml::from_str(s.trim())
                .map_err(|e| format!("label list does not decode (fail closed): {e}"))
        }
        other => Ok(other.clone()),
    }
}

fn matrix_options(j: &Mapping, k: &str) -> Result<Vec<Value>, String> {
    let Some(Value::Mapping(strategy)) = key(j, "strategy") else {
        return Err("matrix reference without a literal strategy".into());
    };
    let Some(Value::Mapping(matrix)) = key(&strategy, "matrix") else {
        return Err("strategy.matrix is not a literal mapping".into());
    };
    let mut out = Vec::new();
    match key(&matrix, k) {
        None => {}
        Some(Value::Sequence(v)) => out.extend(v),
        Some(_) => return Err(format!("matrix.{k} is not a literal list")),
    }
    match key(&matrix, "include") {
        None => {}
        Some(Value::Sequence(items)) => {
            for it in items {
                match it {
                    Value::Mapping(m) => out.extend(key(&m, k)),
                    _ => return Err("matrix include entry is not a mapping".into()),
                }
            }
        }
        Some(_) => return Err("matrix include is not a literal list".into()),
    }
    if out.is_empty() {
        return Err(format!("matrix.{k} has no literal options"));
    }
    // the lib's one row rule: an option holding an expression is never read as its written text
    if let Some(bad) = out.iter().find(|o| !row_is_literal(o)) {
        return Err(format!(
            "matrix.{k} row holds an expression (fail closed): {bad:?}"
        ));
    }
    Ok(out)
}

fn ident(k: &str) -> bool {
    !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn resolve_expr(j: &Mapping, s: &str, if_text: &str, pr_only: bool) -> Result<(), String> {
    let inner = s
        .trim()
        .strip_prefix("${{")
        .and_then(|r| r.strip_suffix("}}"))
        .map(str::trim)
        .ok_or_else(|| format!("runs-on expression cannot be resolved: {s}"))?;
    let m = inner
        .strip_prefix("fromJSON(matrix.")
        .and_then(|r| r.strip_suffix(')'))
        .or_else(|| inner.strip_prefix("matrix."))
        .filter(|k| ident(k));
    if let Some(k) = m {
        return matrix_options(j, k)?
            .iter()
            .try_for_each(|o| leaves_spot(&as_json(o)?));
    }
    // only a `fromJSON(` routing expression is read; any other (`'a' || 'b'`, `vars.X`) stays unresolved
    // a detection scan over expression text, not a label: the wider fold is the fail-closed direction
    if !inner.to_lowercase().contains("fromjson(") {
        return Err(format!("runs-on expression cannot be resolved: {s}"));
    }
    // decoded by the lib's evaluator on every event the job can run on
    decoded_reach(
        j,
        &Value::Sequence(vec![Value::String(s.to_string())]),
        if_text,
        pr_only,
    )
    .map_err(|e| {
        if e.contains("cannot be decoded") {
            format!("runs-on expression cannot be resolved: {s}: {e}")
        } else {
            e
        }
    })
}

/// Ok when this job can NOT land on a spot seat.
fn reaches_spot(j: &Mapping, ro: &Value, if_text: &str, pr_only: bool) -> Result<(), String> {
    match ro {
        Value::Mapping(m) => {
            if let Some(k) = m
                .keys()
                .find(|k| !matches!(k.as_str(), Some("group" | "labels")))
            {
                return Err(format!("runs-on key {k:?} is not modeled"));
            }
            match (key(m, "group"), key(m, "labels")) {
                (Some(Value::String(g)), _) if NON_SPOT_GROUPS.contains(&g.as_str()) => Ok(()),
                (Some(g), _) => Err(format!("runner group {g:?} is not on the non-spot list")),
                (None, Some(l)) => leaves_spot(&as_json(&l)?),
                (None, None) => Err("empty runs-on mapping".into()),
            }
        }
        Value::String(s) if s.contains("${{") && !s.trim().starts_with('[') => {
            resolve_expr(j, s, if_text, pr_only)
        }
        Value::Sequence(q)
            if q.iter()
                .any(|x| x.as_str().is_some_and(|s| s.contains("${{"))) =>
        {
            decoded_reach(j, ro, if_text, pr_only)
        }
        other => leaves_spot(other),
    }
}

/// A list runs-on with `${{ }}` elements, decoded by the lib on every event: a label set that is a subset of the
/// spot seat labels (a spot-only label, or only labels a spot seat carries, tier2 included) can route to a spot seat.
fn decoded_reach(j: &Mapping, ro: &Value, if_text: &str, pr_only: bool) -> Result<(), String> {
    // an operator input (`${{ inputs.NAME }}`) only ADDS a label to the job's set, so the job can reach a seat only if its
    // other labels already fit one: those elements are dropped before the subset check, and a list of only inputs is red.
    let Value::Sequence(q) = ro else {
        return Err("runs-on is not a list".into());
    };
    let fixed: Vec<Value> = q
        .iter()
        .filter(|x| {
            !x.as_str()
                .map(str::trim)
                .and_then(|s| s.strip_prefix("${{ inputs.")?.strip_suffix(" }}"))
                .is_some_and(ident)
        })
        .cloned()
        .collect();
    if fixed.is_empty() {
        return Err("runs-on names no label but an operator input".into());
    }
    let ro = &Value::Sequence(fixed);
    let mx = matrix_model(j);
    let evs = judged_for(if_text, ro)?;
    let mut decided = false;
    for ev in evs
        .iter()
        .map(String::as_str)
        .filter(|ev| runnable(ev, if_text, pr_only))
    {
        decided = true;
        let outs = runs_on_outcomes(ro, ev, &mx)
            .map_err(|e| format!("runs-on cannot be decoded on {ev}: {e}"))?;
        if let Some(o) = outs
            .iter()
            .find(|o| o.iter().all(|l| seat_carried(l) || l == PR_POOL_LABEL))
        {
            return Err(format!(
                "labels {o:?} are a subset of the spot seat labels, or unresolved"
            ));
        }
    }
    // zero runnable events is no positive evidence that the job avoids a spot seat (fail closed)
    if !decided {
        return Err("runs-on is on no event the job can run on (fail closed)".into());
    }
    Ok(())
}

fn is_inherit(j: &Mapping) -> bool {
    matches!(key(j, "secrets"), Some(Value::String(s)) if s.trim().eq_ignore_ascii_case("inherit"))
}

/// The PR-only routing expression the smells call may pass:
/// `github.event_name == 'pull_request' && '<pool>' || '<else>'`. The PR branch must name tier2 and use only
/// general-pool labels; the non-PR (else) branch must be clean-room (the release pool). Any other else branch is refused.
fn smells_pr_expr_ok(x: &str) -> bool {
    let labels_of = |s: &str| -> Vec<String> {
        s.trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .map(|l| l.trim().trim_matches('"').to_string())
            .collect()
    };
    let pool_ok = |s: &str, must: &str| {
        let ls = labels_of(s);
        ls.iter().any(|l| l == must)
            && ls
                .iter()
                .all(|l| ["self-hosted", "Linux", "X64", must].contains(&l.as_str()))
    };
    let Some(inner) = x
        .trim()
        .strip_prefix("${{")
        .and_then(|r| r.strip_suffix("}}"))
    else {
        return false;
    };
    let Some((left, b)) = inner.trim().rsplit_once(" || '") else {
        return false;
    };
    let Some((cond, a)) = left.rsplit_once(" && '") else {
        return false;
    };
    let (Some(b), Some(a)) = (b.strip_suffix('\''), a.strip_suffix('\'')) else {
        return false;
    };
    cond.trim() == "github.event_name == 'pull_request'"
        && pool_ok(a, "tier2")
        && pool_ok(b, "clean-room")
}

fn judge_external(ctx: &str, u: &str, j: &Mapping, why: &mut Vec<String>) {
    let bare = u.split(" #").next().unwrap_or(u).trim();
    if !EXTERNAL_CALLS.contains(&bare) {
        return why.push(format!(
            "{ctx}: external or unresolvable reusable call is not on the allowlist: {u}"
        ));
    }
    if key(j, "secrets").is_some() {
        why.push(format!("{ctx}: passes secrets to an external call: {u}"));
    }
    if let Some(Value::Mapping(w)) = key(j, "with") {
        for (k, x) in &w {
            let k = k.as_str().unwrap_or("");
            // a non-ASCII `with` key is refused, never folded (ORDER 146 r16 item A)
            let Some(l) = ascii_key(k) else {
                why.push(format!("{ctx}: non-ASCII `with` key refused: {k:?}"));
                continue;
            };
            let routing = ["runs", "label", "runner", "group", "pool"]
                .iter()
                .any(|n| l.contains(n));
            let exact = bare == EXTERNAL_CALLS[0]
                && l == "runs_on"
                && x.as_str().is_some_and(smells_pr_expr_ok);
            if routing && !exact {
                why.push(format!(
                    "{ctx}: reusable call passes a runs-on or pool value: {k}"
                ));
            }
        }
    }
}

/// Judges a plain local callee `name` (`.github/workflows/<name>`), already classified by `local_use`.
fn judge_local(
    ctx: &str,
    dir: &Path,
    name: &str,
    j: &Mapping,
    depth: usize,
    reach: &PrReach,
    why: &mut Vec<String>,
) {
    let ctx = format!("{ctx} via local call ./.github/workflows/{name}");
    if is_inherit(j) {
        why.push(format!(
            "{ctx}: secrets: inherit to a call not on an allowlist"
        ));
    }
    if depth >= 3 {
        return why.push(format!("{ctx}: nested too deep, cannot judge"));
    }
    let mut inner = Vec::new();
    let top = parse_file(&dir.join(name), name, &mut inner);
    why.extend(inner.into_iter().map(|w| format!("{ctx}: {w}")));
    let Some(Value::Mapping(top)) = top else {
        return why.push(format!(
            "{ctx}: callee is missing or not a mapping, cannot judge"
        ));
    };
    let Some(Value::Mapping(jobs)) = key(&top, "jobs") else {
        return why.push(format!("{ctx}: callee jobs missing, cannot judge"));
    };
    // the PR events this callee runs under: its own triggers plus every event a caller in this directory reaches it with
    let pr_events = reach.events_for(name, &top);
    let with = match key(j, "with") {
        Some(Value::Mapping(w)) => w,
        _ => Mapping::new(),
    };
    for (n, cj) in &jobs {
        let cctx = format!("{ctx}: job {}", n.as_str().unwrap_or("?"));
        // release reach and release labels are the lib's (`judge` reports its verdict): not re-judged here (ORDER 146 r16)
        judge_callee_job(&cctx, dir, cj, &with, depth, &pr_events, reach, why);
    }
}

/// Judges one job of a local callee: a reusable call recurses, a runs-on is resolved through the caller's `with`.
/// A job the callee's PR events reach is judged on those events too: a clean-room runs-on on any of them is red.
#[allow(clippy::too_many_arguments)]
fn judge_callee_job(
    cctx: &str,
    dir: &Path,
    cj: &Value,
    with: &Mapping,
    depth: usize,
    pr_events: &[&str],
    reach: &PrReach,
    why: &mut Vec<String>,
) {
    let Value::Mapping(cm) = cj else {
        why.push(format!("{cctx} is not a mapping, cannot judge"));
        return;
    };
    let Some(ro) = key(cm, "runs-on") else {
        if key(cm, "uses").is_some() {
            judge_call(cctx, dir, cm, depth + 1, reach, why);
        } else {
            why.push(format!("{cctx}: no runs-on and no uses, cannot judge"));
        }
        return;
    };
    match resolve_callee_runs_on(with, &ro) {
        Ok(resolved) => {
            if let Err(e) = reaches_spot(cm, &resolved, "", false) {
                why.push(format!("{cctx}: can land on a spot seat: {e}"));
            }
            // judged with the caller's resolved runs-on, so `${{ inputs.K }}` is read as the caller passes it
            let mut judged = cm.clone();
            judged.retain(|k, _| {
                !k.as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("runs-on"))
            });
            judged.insert(Value::String("runs-on".into()), resolved);
            if let Some(w) = pr_matrix_clean_room(&judged, pr_events) {
                why.push(format!("{cctx}: {w}"));
            }
        }
        Err(e) => why.push(format!("{cctx}: {e}")),
    }
}

/// A `${{ inputs.K }}` runs-on resolves to the caller's `with: K` (decoded); any other runs-on stays as written.
fn resolve_callee_runs_on(with: &Mapping, ro: &Value) -> Result<Value, String> {
    let input = ro.as_str().and_then(|s| {
        s.trim()
            .strip_prefix("${{ inputs.")
            .and_then(|r| r.strip_suffix(" }}"))
    });
    let Some(k) = input else {
        return Ok(ro.clone());
    };
    match key(with, k) {
        None => Ok(Value::String(format!("${{{{ inputs.{k} }}}}"))),
        Some(v) => as_json(&v),
    }
}

fn judge_call(
    ctx: &str,
    dir: &Path,
    j: &Mapping,
    depth: usize,
    reach: &PrReach,
    why: &mut Vec<String>,
) {
    let Some(uses) = key(j, "uses") else { return };
    match uses.as_str() {
        None => why.push(format!("{ctx}: `uses` is not a string, cannot judge")),
        Some(u) => match local_use(u) {
            LocalUse::Plain(name) => judge_local(ctx, dir, &name, j, depth, reach, why),
            LocalUse::Refused => why.push(format!(
                "{ctx}: local uses {u:?} refused, cannot judge: only ./.github/workflows/<name>.yml|.yaml (fail closed)"
            )),
            LocalUse::External => judge_external(ctx, u, j, why),
        },
    }
}

/// A step that touches the repo, a cache or an artifact needs a token: on a moved job it must be
/// skipped on `pull_request`.
fn step_needs_pr_skip(step: &Mapping) -> bool {
    // a non-ASCII `uses:` is treated as a repo-touching step (fail closed, ORDER 146 r16 item A)
    let raw = key(step, "uses").and_then(|u| u.as_str().map(str::to_owned));
    let Some(uses) = raw.as_deref().map_or(Some(String::new()), ascii_key) else {
        return true;
    };
    [
        "actions/checkout",
        "actions/cache",
        "actions/download-artifact",
        "actions/upload-artifact",
    ]
    .iter()
    .any(|p| uses.starts_with(p))
}

fn check_moved(ctx: &str, j: &Mapping, canon: &str, all: &[String], why: &mut Vec<String>) {
    match key(j, "runs-on") {
        Some(Value::String(s)) if s == canon => {}
        other => why.push(format!(
            "{ctx}: runs-on is not its one canonical value: {other:?}"
        )),
    }
    let want: Value = serde_yaml::from_str("contents: read").expect("fixture YAML parses");
    if key(j, "permissions").as_ref() != Some(&want) {
        why.push(format!("{ctx}: permissions are not exactly contents: read"));
    }
    for s in all {
        // a detection scan over free text, not a label, job name or uses: it keeps the Unicode fold, because folding
        // more (KELVIN SIGN reads as 'k' in "token") flags more, the fail-closed direction. Refusing every non-ASCII
        // run script instead turns the real tree red (ci.yml has a Σ in its run text). (ORDER 146 r16 item A)
        let l = s.to_lowercase();
        if ["secrets", "id-token", "token", "write"]
            .iter()
            .any(|n| l.contains(n))
        {
            why.push(format!(
                "{ctx}: names secrets, a token, id-token or write: {s}"
            ));
        }
    }
    let steps = match key(j, "steps") {
        Some(Value::Sequence(s)) => s,
        _ => return why.push(format!("{ctx}: steps are not a literal list, cannot judge")),
    };
    for st in steps {
        let Value::Mapping(st) = st else {
            why.push(format!("{ctx}: a step is not a mapping, cannot judge"));
            continue;
        };
        if step_needs_pr_skip(&st) {
            let cond = key(&st, "if")
                .and_then(|c| c.as_str().map(str::to_string))
                .unwrap_or_default();
            if !cond.contains("github.event_name != 'pull_request'") || cond.contains("||") {
                why.push(format!(
                    "{ctx}: a checkout, cache or artifact step runs on pull_request"
                ));
            }
        }
    }
}

fn judge_job(
    file: &str,
    dir: &Path,
    name: &str,
    job: &Value,
    is_ci: bool,
    pr_only: bool,
    reach: &PrReach,
    why: &mut Vec<String>,
) {
    let ctx = format!("{file}: job {name}");
    let Value::Mapping(j) = job else {
        return why.push(format!("{ctx} is not a mapping, cannot judge"));
    };
    let canon = if is_ci { canonical(name) } else { None };
    let all = all_scalars(job, why);
    for s in &all {
        if s.contains("PR_SPOT_OPTIN") && canon.as_deref() != Some(s.as_str()) {
            why.push(format!(
                "{ctx}: opt-in variable outside its canonical runs-on: {s}"
            ));
        }
    }
    let uses = key(j, "uses").is_some();
    let if_text = key(j, "if")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    match (&canon, key(j, "runs-on")) {
        (Some(c), _) => check_moved(&ctx, j, c, &all, why),
        (None, Some(ro)) if on_pr_pool_mx(name, &matrix_model(j), &ro, &if_text, pr_only) => {}
        // a plain list naming the PR pool that on_pr_pool refused (push-capable workflow, no PR-only `if:`) gets its
        // own message here; `reaches_spot` would refuse it too (letters-then-digits rule in `seat_carried`).
        (None, Some(Value::Sequence(q)))
            if q.iter().any(|x| x.as_str() == Some(PR_POOL_LABEL))
                && !q.iter().any(|x| x.as_str().is_some_and(spot_only_label))
                && !q
                    .iter()
                    .any(|x| x.as_str().is_some_and(|s| s.contains("${{"))) =>
        {
            why.push(format!(
                "{ctx}: plain tier2 list on a push-capable workflow without a PR-only `if:`"
            ));
        }
        (None, Some(ro)) => {
            if let Err(e) = reaches_spot(j, &ro, &if_text, pr_only) {
                why.push(format!("{ctx}: can land on a spot seat: {e}"));
            }
        }
        (None, None) if !uses => why.push(format!("{ctx}: no runs-on and no uses, cannot judge")),
        (None, None) => {}
    }
    if uses {
        judge_call(&ctx, dir, j, 0, reach, why);
    }
}

fn permissions_ok(v: &Value) -> bool {
    match v {
        Value::Mapping(m) => m.iter().all(|(pk, pv)| {
            let pv = pv.as_str().unwrap_or("");
            pv == "none" || (pk.as_str() == Some("contents") && pv == "read")
        }),
        _ => false,
    }
}

fn check_workflow_level(base: &str, top: &Mapping, why: &mut Vec<String>) {
    for (k, v) in top {
        let ks = k.as_str().unwrap_or("");
        if ks.eq_ignore_ascii_case("jobs") {
            continue;
        }
        let mut names = all_scalars(v, &mut Vec::new());
        names.push(ks.to_string());
        // a detection scan over free text, not a label, job name or uses: the wider fold is the fail-closed direction
        for s in names
            .iter()
            .filter(|s| s.to_lowercase().contains("secrets"))
        {
            why.push(format!("{base}: workflow level names secrets: {s}"));
        }
        if ks.eq_ignore_ascii_case("permissions") && !permissions_ok(v) {
            why.push(format!(
                "{base}: workflow permissions wider than contents: read"
            ));
        }
    }
}

/// The only keys the guard step may carry. Any other (`shell`, `if`, `continue-on-error`, `uses`, `with`, `env`,
/// in any case) can skip or mask it.
const GUARD_STEP_KEYS: [&str; 3] = ["name", "run", "timeout-minutes"];

/// What a `run` script is judged on. Unlike bash, this reader cannot see two things, so a run block that has either is
/// refused outright (no row can match it): a `${{ }}` expression (GitHub expands it BEFORE bash runs, so even inside a
/// `#` comment it can inject lines), and a line ending in a backslash (bash joins it with no space and keeps the next
/// line's indent; a comment line is never joined, and heredocs and quotes are not modeled).
const UNJUDGEABLE_RUN: &str = "<run text this guard cannot judge: `${{` or a trailing backslash>";

fn run_text_judgeable(run: &str) -> bool {
    // Bash's blanks are ASCII space and tab only. Rust's `trim` also strips U+00A0, U+3000, \x0b, \x0c and \r, which bash
    // reads as word characters, so a line this reader drops as a `#` comment could be live bash. So the run text may hold
    // printable ASCII, newline and tab and nothing else, and only space and tab are ever trimmed.
    run.chars()
        .all(|c| c == '\n' || c == '\t' || c == ' ' || c.is_ascii_graphic())
        && !run.contains("${{")
        && !run.lines().any(|l| blank_trim_end(l).ends_with('\\'))
}

fn is_blank(c: char) -> bool {
    c == ' ' || c == '\t'
}

fn blank_trim_end(l: &str) -> &str {
    l.trim_end_matches(is_blank)
}

/// A `run` script as lines: blank and `#` comment lines dropped, each line trimmed.
fn logical_lines(run: &str) -> Vec<String> {
    if !run_text_judgeable(run) {
        return vec![UNJUDGEABLE_RUN.to_string()];
    }
    run.lines()
        .map(|l| l.trim_matches(is_blank))
        .filter(|t| !t.is_empty() && !t.starts_with('#'))
        .map(str::to_string)
        .collect()
}

fn run_lines(s: &Mapping) -> Vec<String> {
    key(s, "run")
        .and_then(|r| r.as_str().map(logical_lines))
        .unwrap_or_default()
}

/// The guard step's script is an ALLOWLIST: after `set -euo pipefail` only these lines and the one docker command.
/// Any other line (a wrapper, a function, a `set +`, an `exit`, a redefined `reap`) is red.
const GUARD_LINES: [&str; 6] = [
    "cname=\"spot-labels-${GITHUB_RUN_ID}\"",
    "reap() { if docker rm -f \"$cname\" >/dev/null 2>&1; then :; fi; }",
    "reap",
    "trap reap EXIT INT TERM",
    "base=\"/mnt/nvme-raid0/targets/aprender-ci/spot-labels/run-${GITHUB_RUN_ID}\"",
    "mkdir -p \"$base/registry\" \"$base/target\"",
];
/// The one docker command, EXACT up to the image digest: every option, mount and env var is fixed text, so a
/// second image, `-d`, `--entrypoint` (quoted or not), a cargo runner variable or any other extra word is red.
/// Only the 64-hex digest may change (a pin bump). Nothing may follow the test name.
const GUARD_CMD_PREFIX: &str = concat!(
    "timeout --foreground -k 30 900 docker run --rm --init --name \"$cname\" ",
    "--cpus 4 --memory 8g --memory-swap 8g --pids-limit 2048 ",
    "-v \"$GITHUB_WORKSPACE:/w:ro\" -v \"$base/registry:/usr/local/cargo/registry\" -v \"$base/target:/t\" ",
    "-e CARGO_TARGET_DIR=/t -e CARGO_BUILD_JOBS=\"${RUNNER_THREAD_CAP:-4}\" ",
    "-e RUST_TEST_THREADS=\"${RUNNER_THREAD_CAP:-4}\" -e CARGO_INCREMENTAL=0 ",
    "-e CARGO_PROFILE_DEV_DEBUG=0 -e CARGO_PROFILE_TEST_DEBUG=0 -w /w ",
    "localhost:5000/sovereign-ci:stable@sha256:"
);
const GUARD_CMD_TAIL: &str =
    " cargo test --locked -p aprender-contracts --test falsification_pr_spot_labels";

fn guard_cmd_ok(l: &str) -> bool {
    l.strip_prefix(GUARD_CMD_PREFIX).is_some_and(|rest| {
        rest.len() == 64 + GUARD_CMD_TAIL.len()
            && rest
                .get(..64)
                .is_some_and(|d| d.chars().all(|c| c.is_ascii_hexdigit()))
            && rest.get(64..) == Some(GUARD_CMD_TAIL)
    })
}

fn guard_step_ok(s: &Mapping) -> bool {
    let keys_ok = s.iter().all(|(k, _)| {
        k.as_str()
            .is_some_and(|k| GUARD_STEP_KEYS.iter().any(|a| a.eq_ignore_ascii_case(k)))
    });
    let lines = run_lines(s);
    keys_ok
        && lines.first().map(String::as_str) == Some("set -euo pipefail")
        && lines.iter().filter(|l| guard_cmd_ok(l)).count() == 1
        && lines
            .iter()
            .skip(1)
            .all(|l| GUARD_LINES.contains(&l.as_str()) || guard_cmd_ok(l))
}

/// An `env` that can change how bash runs a step (`SHELLOPTS`, `BASH_ENV`, an exported function) is red.
fn env_masks(m: &Mapping) -> bool {
    key(m, "env")
        .and_then(|e| e.as_mapping().cloned())
        .is_some_and(|e| {
            e.iter().any(|(k, _)| {
                k.as_str().is_some_and(|k| {
                    let k = k.to_ascii_uppercase();
                    ["SHELLOPTS", "BASHOPTS", "BASH_ENV", "ENV", "PS4"].contains(&k.as_str())
                        || k.starts_with("BASH_FUNC")
                })
            })
        })
}

/// The `gate` line that fails on a red `mg-reuse-self-test`, whole (so `exit 1` cannot be dropped).
const MST_LINE: &str =
    "[ \"$MST\" = success ] || { echo \"mg-reuse-self-test failed: $MST\"; exit 1; }";

/// The only lines that may run in `gate`'s step before the MST line (comments dropped). An allowlist, so no
/// wrapper, `trap`, `declare`/`export`/`readonly MST=`, `exec`, shadowing function or early `exit` can precede it.
const GATE_PRE_MST_LINES: [&str; 4] = [
    "set -euo pipefail",
    "[ \"${DRAFT:-}\" != true ] || { echo \"gate: draft PR, full CI is not owed until ready_for_review\"; exit 0; }",
    "res() { printf '%s' \"${1:-null}\" | SEC=\"$2\" jq -r '(. // {})[env.SEC].result // \"missing\"'; }",
    "[ \"${EVT:-}\" = pull_request ] || [ \"$WT\" = success ] || { echo \"workspace-test failed: $WT\"; exit 1; }",
];
/// `gate`'s step env, EXACT: these names bound to exactly these expressions, nothing else (a different `DRAFT`, an
/// extra `PATH`, a constant `MST` are all red).
const GATE_STEP_ENV: [(&str, &str); 15] = [
    ("X86", "${{ needs.x86-main.outputs.results }}"),
    ("GRD", "${{ needs.guards.outputs.results }}"),
    ("GRDR", "${{ needs.guards.result }}"),
    ("DET", "${{ needs.determinism.outputs.results }}"),
    ("WT", "${{ needs.workspace-test.result }}"),
    ("EVT", "${{ github.event_name }}"),
    ("MG", "${{ needs.mg-reuse.result }}"),
    ("MG_X86", "${{ needs.mg-reuse.outputs.x86 }}"),
    ("MG_DET", "${{ needs.mg-reuse.outputs.det }}"),
    ("MG_CITE", "${{ needs.mg-reuse.outputs.cite }}"),
    ("ADV", "${{ needs.x86-main-advisories.result }}"),
    ("MST", "${{ needs.mg-reuse-self-test.result }}"),
    ("PRL", "${{ needs.pr-light.result }}"),
    ("PRF", "${{ needs.pr-fast.result }}"),
    ("DRAFT", "${{ github.event.pull_request.draft }}"),
];
const GATE_STEP_KEYS: [&str; 4] = ["name", "env", "run", "timeout-minutes"];
const GATE_JOB_KEYS: [&str; 6] = [
    "runs-on",
    "permissions",
    "timeout-minutes",
    "needs",
    "if",
    "steps",
];

/// `gate` runs even when a need failed (`if: always()`), has no key outside the job allowlist, and its FIRST step
/// (nothing runs before it) has only allowlisted keys and env names, runs exactly the allowlisted lines and then the
/// whole MST line, and binds `MST` to the job's result.
fn gate_enforces_mst(gate: &Mapping) -> bool {
    let job_ok = gate
        .iter()
        .all(|(k, _)| k.as_str().is_some_and(|k| GATE_JOB_KEYS.contains(&k)))
        && key(gate, "if").as_ref().and_then(Value::as_str) == Some("always()");
    let Some(Value::Sequence(steps)) = key(gate, "steps") else {
        return false;
    };
    let Some(Value::Mapping(s)) = steps.first() else {
        return false;
    };
    let lines = run_lines(s);
    let env = key(s, "env").and_then(|e| e.as_mapping().cloned());
    let env_ok = env.as_ref().is_some_and(|e| {
        e.len() == GATE_STEP_ENV.len()
            && GATE_STEP_ENV
                .iter()
                .all(|(k, v)| e.get(*k).and_then(Value::as_str) == Some(*v))
    });
    let keys_ok = s
        .iter()
        .all(|(k, _)| k.as_str().is_some_and(|k| GATE_STEP_KEYS.contains(&k)));
    let at = lines.iter().position(|l| l == MST_LINE);
    job_ok
        && env_ok
        && keys_ok
        && at == Some(GATE_PRE_MST_LINES.len())
        && lines
            .iter()
            .zip(GATE_PRE_MST_LINES)
            .all(|(l, want)| l == want)
}

/// Steps that may run before the guard step in `mg-reuse-self-test`: checkout, and the two scripts' exact `run` text.
const EARLIER_RUNS: [&str; 3] = [
    "bash scripts/ci_mg_reuse.sh --self-test",
    "setsid --wait bash scripts/check_ci_wait_cancel.sh --self-test",
    "setsid --wait bash scripts/check_ci_wait_cancel.sh",
];
const GUARD_JOB_KEYS: [&str; 5] = ["if", "runs-on", "timeout-minutes", "permissions", "steps"];

fn earlier_step_ok(s: &Mapping) -> bool {
    let keys_ok = s.iter().all(|(k, _)| {
        k.as_str()
            .is_some_and(|k| ["name", "uses", "run"].contains(&k))
    });
    let uses = key(s, "uses");
    let run = key(s, "run");
    keys_ok
        && match (uses, run) {
            (Some(Value::String(u)), None) => u == "actions/checkout@v7",
            (None, Some(Value::String(_))) => {
                let l = run_lines(s);
                !l.is_empty() && l.iter().all(|x| EARLIER_RUNS.contains(&x.as_str()))
            }
            _ => false,
        }
}

fn on_block(top: &Mapping) -> Option<Mapping> {
    top.iter()
        .find(|(k, _)| {
            k.as_bool() == Some(true) || k.as_str().is_some_and(|k| k.eq_ignore_ascii_case("on"))
        })
        .and_then(|(_, v)| v.as_mapping().cloned())
}

/// The whole `on:` block, pinned. The guard job only runs when the workflow does, so any filter (branches, tags, paths,
/// ignore lists), a narrowed `types` (which replaces GitHub's default opened/synchronize/reopened), a `merge_group` with
/// a body, or another trigger changes when the guard runs. The block is compared, normalised (maps and lists sorted, so
/// order and flow-versus-block style do not matter), against one expected value.
const EXPECTED_ON: &str = "push:
  branches: [main, master]
  tags: ['v*']
pull_request:
  branches: [main, master]
  types: [opened, synchronize, reopened, ready_for_review]
merge_group:
schedule:
  - cron: '17 3 * * *'
workflow_dispatch:
";

fn norm(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => format!("b:{b}"),
        Value::Number(n) => format!("n:{n}"),
        Value::String(s) => format!("s:{s:?}"),
        Value::Sequence(s) => {
            let mut x: Vec<String> = s.iter().map(norm).collect();
            x.sort();
            format!("[{}]", x.join(","))
        }
        Value::Mapping(m) => {
            let mut x: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{}=>{}", norm(k), norm(v)))
                .collect();
            x.sort();
            format!("{{{}}}", x.join(","))
        }
        Value::Tagged(_) => "<tagged>".into(),
    }
}

fn check_triggers(top: &Mapping, why: &mut Vec<String>) {
    let Some(on) = on_block(top) else {
        return why.push("wiring: `on` is missing or not a mapping".into());
    };
    let want: Value = serde_yaml::from_str(EXPECTED_ON).expect("expected on block parses");
    if norm(&Value::Mapping(on)) != norm(&want) {
        why.push(
            "wiring: `on` lacks the exact pinned trigger block (push main/master + v* tags, pull_request main/master with opened/synchronize/reopened/ready_for_review, merge_group, workflow_dispatch; no filter, no other trigger)".into(),
        );
    }
}

/// Part (f): the guard test runs, unmasked, in the job every event runs, and `gate` needs it AND enforces its result.
fn check_wiring(top: &Mapping, why: &mut Vec<String>) {
    const JOB: &str = "mg-reuse-self-test";
    const IF: &str =
        "${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}";
    let Some(Value::Mapping(jobs)) = key(top, "jobs") else {
        return;
    };
    let Some(Value::Mapping(job)) = jobs.get(JOB).cloned() else {
        return why.push(format!("wiring: job {JOB} is missing"));
    };
    // Workflow-level env is inherited by both jobs (`PATH`, `LD_PRELOAD`, `DRAFT`...), so any of it is red.
    if key(top, "defaults").is_some() || key(top, "env").is_some() || env_masks(top) {
        why.push("wiring: workflow level sets defaults or an env".into());
    }
    check_triggers(top, why);
    if key(&job, "if").as_ref().and_then(Value::as_str) != Some(IF) {
        why.push(format!(
            "wiring: {JOB} `if` is not the all-events condition"
        ));
    }
    if key(&job, "continue-on-error").is_some() {
        why.push(format!("wiring: {JOB} has continue-on-error"));
    }
    if key(&job, "defaults").is_some() || key(&job, "env").is_some() {
        why.push(format!(
            "wiring: {JOB} sets defaults or env (a shell default or env can mask)"
        ));
    }
    let steps = match key(&job, "steps") {
        Some(Value::Sequence(s)) => s,
        _ => return why.push(format!("wiring: {JOB} steps are not a list")),
    };
    let wired = steps
        .iter()
        .any(|s| matches!(s, Value::Mapping(s) if guard_step_ok(s)));
    // Anything that runs before the guard step can poison its environment (`>> "$GITHUB_ENV"`, `>> "$GITHUB_PATH"`, an
    // action's `core.exportVariable`). So every earlier step is an exact allowlisted one, and the job has no other key.
    let guard_at = steps
        .iter()
        .position(|s| matches!(s, Value::Mapping(s) if guard_step_ok(s)))
        .unwrap_or(0);
    if !steps[..guard_at]
        .iter()
        .all(|s| s.as_mapping().is_some_and(earlier_step_ok))
    {
        why.push(format!(
            "wiring: {JOB} has an earlier step outside the allowlist (it could write GITHUB_ENV or GITHUB_PATH)"
        ));
    }
    // The guard must test the checked-out tree of the run: `actions/checkout@v7` (no `with`, which earlier_step_ok
    // enforces) has to come before the guard step in this same job, or a stale warm clone is what gets tested.
    if !steps[..guard_at].iter().any(
        |s| matches!(s, Value::Mapping(m) if key(m, "uses").as_ref().and_then(Value::as_str) == Some("actions/checkout@v7")),
    ) {
        why.push(format!(
            "wiring: {JOB} has no actions/checkout@v7 step before the guard step (it would test a stale workspace)"
        ));
    }
    if !job
        .iter()
        .all(|(k, _)| k.as_str().is_some_and(|k| GUARD_JOB_KEYS.contains(&k)))
    {
        why.push(format!("wiring: {JOB} has a key outside the allowlist"));
    }
    if !wired {
        why.push(format!(
            "wiring: {JOB} has no unmasked step running this test"
        ));
    }
    let gate = jobs.get("gate").and_then(Value::as_mapping);
    let needs = gate
        .and_then(|g| key(g, "needs"))
        .map(|n| all_scalars(&n, &mut Vec::new()))
        .unwrap_or_default();
    if !needs.iter().any(|n| n == JOB) {
        why.push(format!("wiring: `gate` does not need {JOB}"));
    }
    // Needing the job is not enough: `gate` must also fail on its result.
    if !gate.is_some_and(gate_enforces_mst)
        || gate.is_some_and(|g| {
            key(g, "continue-on-error").is_some() || key(g, "defaults").is_some() || env_masks(g)
        })
    {
        why.push(format!(
            "wiring: `gate` does not enforce {JOB}'s result ($MST)"
        ));
    }
}

fn parse_file(path: &Path, base: &str, why: &mut Vec<String>) -> Option<Value> {
    let text = fs::read_to_string(path)
        .map_err(|e| why.push(format!("{base}: unreadable: {e}")))
        .ok()?;
    let doc: Value = serde_yaml::from_str(&text)
        .map_err(|e| why.push(format!("{base}: does not parse (cannot judge): {e}")))
        .ok()?;
    if let Some(k) = case_variant_key(&doc) {
        why.push(format!(
            "{base}: case-variant duplicate key {k:?} (fail closed)"
        ));
        return None;
    }
    let mut unmodeled = Vec::new();
    all_scalars(&doc, &mut unmodeled);
    unmodeled
        .iter()
        .for_each(|w| why.push(format!("{base}: {w}")));
    Some(doc)
}

fn judge_file(path: &Path, reach: &PrReach, why: &mut Vec<String>) {
    let base = path.file_name().unwrap().to_string_lossy().to_string();
    let Some(doc) = parse_file(path, &base, why) else {
        return;
    };
    let Value::Mapping(top) = &doc else {
        return why.push(format!("{base}: document is not a mapping, cannot judge"));
    };
    for (job, w) in runs_on_shape_refusals(top) {
        why.push(format!("{base}: job {job}: runs-on shape refused: {w}"));
    }
    let Some(Value::Mapping(jobs)) = key(top, "jobs") else {
        return why.push(format!(
            "{base}: jobs is missing or not a mapping, cannot judge"
        ));
    };
    let is_ci = base == "ci.yml";
    let pr_only = only_pull_request(top);
    let dir = path.parent().unwrap_or(Path::new("."));
    // the PR events this file's jobs run under: its own triggers plus every event a caller in the directory reaches it with
    let on_pr = reach.events_for(&base, top);
    for (n, j) in &jobs {
        if let Value::Mapping(jm) = j {
            if let Some(w) = pr_matrix_clean_room(jm, &on_pr) {
                why.push(format!("{base}: job {}: {w}", n.as_str().unwrap_or("?")));
            }
        }
        match n.as_str() {
            Some(n) => judge_job(&base, dir, n, j, is_ci, pr_only, reach, why),
            None => why.push(format!("{base}: non-string job id, cannot judge")),
        }
    }
    if is_ci {
        check_workflow_level(&base, top, why);
        check_wiring(top, why);
    }
}

/// Ok(files judged) when the directory passes; Err carries every reason it does not. `dir` is
/// opened as given, so `.github/workflows/` and `.github/workflows` are the same directory.
fn judge(dir: &Path) -> Result<usize, Vec<String>> {
    let mut files: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"))
            })
            .collect(),
        Err(e) => return Err(vec![format!("{}: unreadable: {e}", dir.display())]),
    };
    files.sort();
    if files.is_empty() {
        return Err(vec![format!(
            "no workflow files in {}, nothing was measured",
            dir.display()
        )]);
    }
    // every file's text, so one reach over the directory decides which events each callee runs under
    let texts: Vec<(String, String)> = files
        .iter()
        .filter_map(|f| {
            let name = f.file_name()?.to_string_lossy().to_string();
            Some((name, fs::read_to_string(f).ok()?))
        })
        .collect();
    let reach = PrReach::of(&texts);
    let mut why = Vec::new();
    files.iter().for_each(|f| judge_file(f, &reach, &mut why));
    // the lib's verdict on the same directory is part of this judge (ORDER 146 r16): release reach and release
    // labels are judged once, there
    if let Err(lib) = provable_contracts::pr_runner_labels::judge_dir(dir) {
        why.extend(lib);
    }
    if why.is_empty() {
        Ok(files.len())
    } else {
        Err(why)
    }
}

// ---------------------------------------------------------------------------------------------
// tests

#[test]
fn only_ascii_printable_newline_and_tab_are_judgeable() {
    for bad in [
        "\u{a0}#x",
        "\u{3000}#x",
        "\u{b}#x",
        "\u{c}#x",
        "a\r\nb",
        "\u{1}",
        "caf\u{e9}",
    ] {
        assert_eq!(
            logical_lines(bad),
            vec![UNJUDGEABLE_RUN.to_string()],
            "{bad:?}"
        );
    }
    assert_eq!(
        logical_lines("\t # c\n  a b\t\n\n"),
        vec!["a b".to_string()]
    );
}

#[test]
fn trigger_order_and_style_do_not_matter() {
    let ci = real_mut(
        "branches: [main, master]\n    # Drafts",
        "branches: [master, main]\n    # Drafts",
    );
    let d = dir_with(&[("ci.yml", &ci)]);
    if let Err(w) = judge(d.path()) {
        assert!(!w.iter().any(|x| x.contains("`on` lacks")), "{w:?}");
    }
}

fn ci_text() -> String {
    fs::read_to_string(repo().join(".github/workflows/ci.yml")).unwrap()
}

fn dir_with(files: &[(&str, &str)]) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    for (n, t) in files {
        fs::write(d.path().join(n), t).unwrap();
    }
    d
}

/// Red for the NAMED reason, so a mutant cannot pass by tripping some other rule.
fn red_in(d: &tempfile::TempDir, name: &str, needle: &str) {
    match judge(d.path()) {
        Ok(_) => panic!("mutant {name} was accepted"),
        Err(w) => assert!(
            w.iter().any(|x| x.contains(needle)),
            "mutant {name} refused for the wrong reason (want `{needle}`): {w:?}"
        ),
    }
}

fn red(name: &str, ci: &str, needle: &str) {
    red_in(&dir_with(&[("ci.yml", ci)]), name, needle);
}

/// Replace the first `from` inside job `job` of the real ci.yml; the mutation must apply.
fn job_mut(job: &str, from: &str, to: &str) -> String {
    let ci = ci_text();
    let at = ci.find(&format!("\n  {job}:\n")).expect("job present");
    let (a, b) = ci.split_at(at);
    let m = b.replacen(from, to, 1);
    assert_ne!(b, m, "mutation must apply in {job}: {from}");
    format!("{a}{m}")
}

fn real_mut(from: &str, to: &str) -> String {
    let ci = ci_text();
    let m = ci.replacen(from, to, 1);
    assert_ne!(ci, m, "mutation must apply: {from}");
    m
}

fn wf(runs_on: &str) -> String {
    format!("on: push\njobs:\n  t:\n    runs-on: {runs_on}\n    steps: []\n")
}

#[test]
fn real_tree_passes() {
    let n = judge(&repo().join(".github/workflows")).unwrap_or_else(|w| panic!("{w:#?}"));
    // DEVOPS-001 consolidated the workflow directory from 48 to 8 files; keep anti-vacuity at >= 8.
    assert!(n >= 8, "guard measured only {n} workflow files");
}

#[test]
fn trailing_slash_is_the_same_directory() {
    let p = format!("{}/", repo().join(".github/workflows").display());
    let verdict = judge(Path::new(&p));
    assert!(
        verdict.is_ok(),
        "trailing slash changed the verdict: {verdict:#?}"
    );
    let d = dir_with(&[(
        "ci.yml",
        &real_mut(
            "runs-on: [self-hosted, Linux, X64, clean-room]",
            "runs-on: [self-hosted]",
        ),
    )]);
    let slashed = format!("{}/", d.path().display());
    assert!(
        judge(Path::new(&slashed)).is_err(),
        "a mutant passed with a trailing slash"
    );
}

#[test]
fn empty_and_missing_dir_fail() {
    let d = tempfile::tempdir().unwrap();
    assert!(judge(d.path()).is_err());
    assert!(judge(&d.path().join("absent")).is_err());
}

// ORDER 238 + Noah 12:36Z: pr-x64 is for pull_request only, never merge_group, push or release. mg-reuse-self-test and
// nightly-preflight's `preflight` also run on merge_group (and push), so each runs-on is an event split: pull_request goes to the
// spot pr-x64 seats (no intel label), every other event stays on the intel clean-room seats. pr-x64 is NOT added to
// SPOT_SEAT_LABELS: rule (a) would then turn pr-light's `[..., pr-x64]` branch red (it carries no label past pr-x64).
const PR_BRANCH: [&str; 5] = ["self-hosted", "Linux", "X64", "pr-x64", "aprender"];
const OTHER_BRANCH: [&str; 5] = ["self-hosted", "Linux", "X64", "clean-room", "intel"];

/// Decoded by the lib's evaluator on every event the judge walks: `pull_request` must land on exactly PR_BRANCH
/// and every other event (listed or not) on exactly OTHER_BRANCH (so no intel on the pr-x64 branch, no pr-x64 on
/// any other event).
fn event_split(ro: &Value) -> Result<(), String> {
    ro.as_str().ok_or("runs-on is not an expression string")?;
    let lower = |b: &[&str]| b.iter().map(|l| l.to_ascii_lowercase()).collect::<Vec<_>>();
    let (pr, other) = (lower(&PR_BRANCH), lower(&OTHER_BRANCH));
    // the one event list the lib gives: the known events, the unlisted default, and every event the expression
    // compares by name (an arm for `github.event_name == 'sponsorship'` is judged too)
    for ev in judged_for("", ro)? {
        let outs = runs_on_outcomes(ro, &ev, &Ok(None))
            .map_err(|e| format!("runs-on cannot be decoded on {ev}: {e}"))?;
        let (want, name) = if ev == "pull_request" {
            (&pr, "pull_request branch")
        } else {
            (&other, "non-pull_request branch")
        };
        if outs.len() != 1 || &outs[0] != want {
            return Err(format!("{name} on {ev} is not {want:?}: {outs:?}"));
        }
    }
    Ok(())
}

fn real_runs_on(file: &str, job: &str) -> Value {
    let text = fs::read_to_string(repo().join(".github/workflows").join(file)).unwrap();
    let doc: Value = serde_yaml::from_str(&text).expect("fixture YAML parses");
    doc["jobs"][job]["runs-on"].clone()
}

#[test]
fn pr_x64_jobs_are_split_by_event() {
    for (f, j) in [
        ("ci.yml", "mg-reuse-self-test"),
        ("nightly.yml", "nightly-preflight"),
    ] {
        let ro = real_runs_on(f, j);
        assert_eq!(event_split(&ro), Ok(()), "{f} job {j}: {ro:?}");
    }
}

// Each row turns the real guard red. Mutations: intel on the pr-x64 branch; pr-x64 on the merge_group branch; a plain label list
// (no split, so pr-x64 serves merge_group); the wrong condition; the branches swapped.
#[test]
fn event_split_must_fail_rows() {
    let good = real_runs_on("ci.yml", "mg-reuse-self-test");
    let g = good.as_str().unwrap().to_string();
    let rows = [
        (
            "intel-on-pr-branch",
            g.replace("\"aprender\"", "\"aprender\",\"intel\""),
        ),
        (
            "pr-x64-on-merge-group",
            g.replace("\"clean-room\",\"intel\"", "\"pr-x64\",\"aprender\""),
        ),
        (
            "wrong-condition",
            g.replace("== 'pull_request'", "!= 'merge_group'"),
        ),
        (
            "always-pr-x64",
            "[self-hosted, Linux, X64, pr-x64, aprender]".to_string(),
        ),
        (
            "always-intel",
            "[self-hosted, Linux, X64, clean-room, intel]".to_string(),
        ),
    ];
    for (name, ro) in rows {
        assert_ne!(ro, g, "row {name} changed nothing");
        assert!(
            event_split(&Value::String(ro)).is_err(),
            "row {name} stayed green"
        );
    }
    let swapped = format!(
        "${{{{ github.event_name == 'pull_request' && fromJSON('{}') || fromJSON('{}') }}}}",
        serde_json_labels(&OTHER_BRANCH),
        serde_json_labels(&PR_BRANCH)
    );
    assert!(
        event_split(&Value::String(swapped)).is_err(),
        "swapped branches stayed green"
    );
}

fn serde_json_labels(l: &[&str]) -> String {
    format!(
        "[{}]",
        l.iter()
            .map(|x| format!("\"{x}\""))
            .collect::<Vec<_>>()
            .join(",")
    )
}

// label SUBSET routing, on the real x86-main job and on scratch workflows
#[test]
fn subset_label_lists_are_red() {
    let real = "runs-on: [self-hosted, Linux, X64, clean-room]";
    for (i, ro) in [
        "[self-hosted]",
        "[self-hosted, Linux]",
        "[self-hosted, Linux, X64]",
        "[self-hosted, Linux, pool2, ffmpeg]",
        "[self-hosted, Linux, burst-x64]",
        "[SELF-HOSTED, linux]",
        "self-hosted",
        "{labels: [self-hosted, Linux]}",
        "{group: spot-pool}",
        "{group: pool2, labels: [self-hosted]}",
        "[]",
    ]
    .iter()
    .enumerate()
    {
        let m = job_mut("x86-main", real, &format!("runs-on: {ro}"));
        red(
            &format!("x86-main-subset-{i}"),
            &m,
            "can land on a spot seat",
        );
        red(
            &format!("scratch-subset-{i}"),
            &wf(ro),
            "can land on a spot seat",
        );
    }
    // a group on the non-spot list, and a label no seat carries, are fine
    // a group with no labels is unreadable for labels: the lib refuses it (fail closed), and this judge reports that
    red_in(
        &dir_with(&[("a.yml", &wf("{group: Default}"))]),
        "group-only-unjudgeable",
        "is not a scalar or a list",
    );
    // a self-hosted list with no discriminating label is refused by the lib on a PR path (ORDER 146 r16)
    assert!(
        judge(dir_with(&[("a.yml", &wf("[self-hosted, other-pool]"))]).path()).is_err(),
        "self-hosted list without a discriminating label must be refused"
    );
    for ok in ["[self-hosted, Linux, clean-room]"] {
        assert!(
            judge(dir_with(&[("a.yml", &wf(ok))]).path()).is_ok(),
            "false red: {ok}"
        );
    }
}

#[test]
fn pr_light_pool_expression_is_judged_on_both_branches() {
    let m = job_mut(
        "pr-light",
        r#"fromJSON('["self-hosted","Linux","X64","pr-x64"]')"#,
        r#"fromJSON('["self-hosted","Linux"]')"#,
    );
    red("pr-light-branch", &m, "can land on a spot seat");
    // the same expression copied onto a release job with a subset branch
    let rel = "on: push\njobs:\n  release:\n    permissions:\n      id-token: write\n    runs-on: ${{ vars.PR_LIGHT_POOL == 'pr-x64' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n";
    red("release-pool-copy", rel, "can land on a spot seat");
}

#[test]
fn unresolvable_expressions_are_red() {
    for (i, ro) in [
        "${{ vars.POOL }}",
        "${{ fromJSON(vars.LABELS) }}",
        "${{ github.event_name == 'push' && 'a' || 'b' }}",
        "[self-hosted, \"${{ vars.POOL }}\"]",
        "${{ matrix.missing }}",
    ]
    .iter()
    .enumerate()
    {
        let d = dir_with(&[(
            "a.yml",
            &wf(&format!("'{}'", ro.replace('\'', "''")))
                .replace("'[", "[")
                .replace("]'", "]"),
        )]);
        red_in(&d, &format!("unresolved-{i}"), "spot seat");
    }
    // the macOS list: a literal label no seat carries beside one operator input is fine, on the dispatch-only
    // trigger that gives the input meaning (mini-probe.yml). The same element on push is refused by the allowlist.
    let mac = "on: workflow_dispatch\njobs:\n  t:\n    runs-on: [self-hosted, macOS, ARM64, apple-silicon, \"${{ inputs.runner_label }}\"]\n    steps: []\n";
    let push_input =
        wf("[self-hosted, macOS, ARM64, apple-silicon, \"${{ inputs.runner_label }}\"]");
    assert!(judge(dir_with(&[("a.yml", &push_input)]).path()).is_err());
    assert!(judge(dir_with(&[("a.yml", &mac)]).path()).is_ok());
}

#[test]
fn matrix_labels_are_judged_per_option() {
    let m = |labels: &str| {
        format!(
            "on: push\njobs:\n  t:\n    runs-on: ${{{{ fromJSON(matrix.labels) }}}}\n    strategy:\n      matrix:\n        include:\n          - labels: '{labels}'\n          - labels: '[\"self-hosted\",\"Linux\",\"clean-room\"]'\n    steps: []\n"
        )
    };
    assert!(
        judge(dir_with(&[("a.yml", &m(r#"["self-hosted","Linux","ARM64","cuda"]"#))]).path())
            .is_ok()
    );
    for (i, l) in [
        r#"["self-hosted","Linux","X64"]"#,
        r#"["self-hosted"]"#,
        r#"${{ vars.X }}"#,
    ]
    .iter()
    .enumerate()
    {
        red_in(
            &dir_with(&[("a.yml", &m(l))]),
            &format!("matrix-{i}"),
            "spot seat",
        );
    }
    let no_strategy =
        "on: push\njobs:\n  t:\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    steps: []\n";
    red("matrix-no-strategy", no_strategy, "literal strategy");
}

// non-PR triggers carry the same rule
#[test]
fn every_trigger_is_judged() {
    for trig in [
        "push",
        "schedule:\n    - cron: '0 0 * * *'",
        "workflow_dispatch",
        "issue_comment",
        "release",
    ] {
        let w = format!("on:\n  {trig}\njobs:\n  rel:\n    permissions:\n      contents: write\n      id-token: write\n    runs-on: [self-hosted, Linux, pool2, ffmpeg]\n    steps:\n      - run: echo ${{{{ secrets.CARGO_REGISTRY_TOKEN }}}}\n");
        red(&format!("trigger-{trig}"), &w, "can land on a spot seat");
    }
}

// duplicate keys, case variants, tabs, escapes are all resolved by the parser
#[test]
fn parser_level_bypasses_are_red() {
    let sh = "[self-hosted, Linux, X64, clean-room]";
    let cases: Vec<(&str, String, &str)> = vec![
        ("dup-runs-on", format!("on: push\njobs:\n  t:\n    runs-on: [self-hosted, burst-x64]\n    runs-on: {sh}\n    steps: []\n"), "does not parse"),
        ("dup-jobs", format!("on: push\njobs:\n  a:\n    runs-on: [self-hosted]\n    steps: []\njobs:\n  b:\n    runs-on: {sh}\n    steps: []\n"), "does not parse"),
        ("dup-permissions", real_mut("  gate:\n", "  gate:\n    permissions:\n      contents: read\n"), "does not parse"),
        ("case-variant-key", "on: push\njobs:\n  t:\n    Runs-On: ${{ vars.POOL }}\n    steps: []\n".to_string(), "runs-on expression cannot be resolved"),
        ("tab-job-name", "on: push\njobs:\n  \"a\tb\tc\":\n    runs-on: [self-hosted, Linux]\n    steps: []\n".to_string(), "spot seat"),
        ("tab-in-label", "on: push\njobs:\n  t:\n    runs-on: \"a\tb\t${{ vars.POOL }}\"\n    steps: []\n".to_string(), "spot seat"),
        ("escape-key", "on: push\njobs:\n  t:\n    \"runs\\x2Don\": [self-hosted]\n    steps: []\n".to_string(), "spot seat"),
        ("merge-key", format!("on: push\nx: &a\n  runs-on: {sh}\njobs:\n  t:\n    <<: *a\n    steps: []\n"), "merge key"),
        ("tag", "on: push\njobs:\n  t:\n    runs-on: !custom [self-hosted]\n    steps: []\n".to_string(), "tagged"),
        ("two-documents", format!("on: push\njobs: {{}}\n---\non: push\njobs:\n  t:\n    runs-on: {sh}\n    steps: []\n"), "does not parse"),
        ("not-a-map", "- a\n- b\n".to_string(), "not a mapping"),
        ("jobs-not-a-map", "on: push\njobs: [a]\n".to_string(), "jobs is missing or not a mapping"),
        ("job-not-a-map", "on: push\njobs:\n  t: nope\n".to_string(), "not a mapping"),
        ("no-runs-on-no-uses", "on: push\njobs:\n  t:\n    steps: []\n".to_string(), "no runs-on and no uses"),
        ("unparseable", "on: [\n".to_string(), "does not parse"),
    ];
    for (n, text, needle) in cases {
        red(n, &text, needle);
    }
}

// reusable calls are judged, not trusted
#[test]
fn reusable_calls_are_judged() {
    let call = |body: &str| format!("on: push\njobs:\n  c:\n{body}");
    let cases = [
        ("unlisted-external", call("    uses: o/r/.github/workflows/x.yml@v1\n"), "not on the allowlist"),
        ("unpinned-lookalike", call("    uses: paiml/.github/.github/workflows/pr-gate.yml@v1\n"), "not on the allowlist"),
        ("external-with-runs-on-hyphen", call("    uses: paiml/.github/.github/workflows/pr-gate.yml@8289382dfd2852714a7fa14868a7545c91cd98e6\n    with:\n      runs-on: '${{ vars.POOL }}'\n"), "passes a runs-on"),
        ("external-with-runner-label", call("    uses: paiml/.github/.github/workflows/pr-gate.yml@8289382dfd2852714a7fa14868a7545c91cd98e6\n    with:\n      runner_label: x\n"), "passes a runs-on"),
        ("external-secrets", call("    uses: paiml/.github/.github/workflows/pr-gate.yml@8289382dfd2852714a7fa14868a7545c91cd98e6\n    secrets: inherit\n"), "passes secrets"),
        ("external-smells-wrong-runs-on", call("    uses: paiml/.github/.github/workflows/runner-smells.yml@d768b8ac5abfa7d0038470fd38023a15323ac0aa\n    with:\n      runs_on: '[\"self-hosted\",\"Linux\"]'\n"), "passes a runs-on"),
        ("external-smells-expr-else-not-clean-room", call("    uses: paiml/.github/.github/workflows/runner-smells.yml@d768b8ac5abfa7d0038470fd38023a15323ac0aa\n    with:\n      runs_on: '${{ github.event_name == ''pull_request'' && ''[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]'' || ''[\"self-hosted\",\"Linux\",\"X64\"]'' }}'\n"), "passes a runs-on"),
        ("local-missing", call("    uses: ./.github/workflows/absent.yml\n"), "unreadable"),
        ("local-escape", call("    uses: ./.github/workflows/../../x.yml\n"), "cannot judge"),
        ("local-inherit", call("    uses: ./.github/workflows/callee.yml\n    secrets: inherit\n"), "secrets: inherit"),
        ("local-not-string", call("    uses: [a]\n"), "not a string"),
    ];
    let callee =
        "on: workflow_call\njobs:\n  j:\n    runs-on: [self-hosted, Linux]\n    steps: []\n";
    for (n, text, needle) in cases {
        red_in(
            &dir_with(&[("a.yml", &text), ("callee.yml", callee)]),
            n,
            needle,
        );
    }
    // a local callee whose runs-on comes from `with` is judged with that input resolved
    let by_input = "on: workflow_call\njobs:\n  j:\n    runs-on: ${{ inputs.ro }}\n    steps: []\n";
    let bad = call("    uses: ./.github/workflows/callee.yml\n    with:\n      ro: '[\"self-hosted\",\"Linux\"]'\n");
    red_in(
        &dir_with(&[("a.yml", &bad), ("callee.yml", by_input)]),
        "local-input-subset",
        "can land on a spot seat",
    );
    let unset = call("    uses: ./.github/workflows/callee.yml\n");
    red_in(
        &dir_with(&[("a.yml", &unset), ("callee.yml", by_input)]),
        "local-input-unset",
        "can land on a spot seat",
    );
    let ok = call("    uses: ./.github/workflows/callee.yml\n    with:\n      ro: '[\"self-hosted\",\"Linux\",\"clean-room\"]'\n");
    let w = judge(dir_with(&[("a.yml", &ok), ("callee.yml", by_input)]).path()).unwrap_err();
    assert!(
        w.iter()
            .all(|x| x.trim_start_matches("FAIL ").starts_with("callee.yml")),
        "{w:?}"
    );
}

// review of #7883 (noahgift, ef8ce69830): `spot` was not a seat label, so leaves_spot read a spot runs-on as a
// label no seat carries and the spot guard passed vacuously. A runs-on that names spot must be judged as spot.
#[test]
fn spot_label_is_a_spot_seat_label() {
    assert!(
        seat_carried("spot"),
        "spot must be a spot seat label, or the guard cannot see a spot route"
    );
    let v: Value = serde_yaml::from_str("[self-hosted, Linux, X64, spot]").unwrap();
    assert!(
        leaves_spot(&v).is_err(),
        "a runs-on naming spot can land on a spot seat"
    );
}

// the three moved jobs: canonical expression only, and nowhere else
#[test]
fn only_the_three_aggregators_may_take_the_spot_expression() {
    let canon = canonical("gate").unwrap();
    let on_x86 = job_mut(
        "x86-main",
        "runs-on: [self-hosted, Linux, X64, clean-room]",
        &format!("runs-on: {canon}"),
    );
    red("canonical-on-x86-main", &on_x86, "opt-in variable outside");
    // `gate` carrying workspace-test's expression is not its one canonical value
    let swapped = job_mut("gate", &canon, &canonical("workspace-test").unwrap());
    red(
        "gate-with-workspace-test-expr",
        &swapped,
        "not its one canonical value",
    );
    // an unconditional spot route
    let spot = job_mut("gate", &canon, "[self-hosted, burst-x64, burst-public]");
    red(
        "gate-unconditional-spot",
        &spot,
        "not its one canonical value",
    );
    let var = job_mut("gate", "PR_SPOT_OPTIN == '1'", "PR_SPOT_OPTIN != '0'");
    red(
        "gate-changed-condition",
        &var,
        "not its one canonical value",
    );
}

#[test]
fn moved_jobs_carry_no_checkout_cache_secret_or_write() {
    // workspace-test's checkout is skipped on a pull_request; drop that skip
    let no_skip = job_mut(
        "workspace-test",
        "github.event.pull_request.draft != true && github.event_name != 'pull_request' }}",
        "github.event.pull_request.draft != true }}",
    );
    red(
        "workspace-test-checkout-on-pr",
        &no_skip,
        "runs on pull_request",
    );
    let or_skip = job_mut(
        "workspace-test",
        "github.event.pull_request.draft != true && github.event_name != 'pull_request' }}",
        "github.event_name != 'pull_request' || true }}",
    );
    red("workspace-test-or-true", &or_skip, "runs on pull_request");
    for job in ["ci-gate", "gate"] {
        for (n, step) in [
            ("checkout", "      - uses: actions/checkout@v7\n"),
            ("cache", "      - uses: actions/cache@v4\n"),
            ("download", "      - uses: actions/download-artifact@v4\n"),
        ] {
            let m = job_mut(job, "    steps:\n", &format!("    steps:\n{step}"));
            red(&format!("{job}-{n}"), &m, "runs on pull_request");
        }
        let sec = job_mut(
            job,
            "    steps:\n",
            "    env:\n      T: ${{ secrets.PR_REVIEW_SIGNING_KEY_B64 }}\n    steps:\n",
        );
        red(&format!("{job}-secret"), &sec, "names secrets");
        let tok = job_mut(
            job,
            "    steps:\n",
            "    env:\n      T: ${{ github.token }}\n    steps:\n",
        );
        red(&format!("{job}-token"), &tok, "token");
        let wide = job_mut(job, "      contents: read\n", "      contents: write\n");
        red(
            &format!("{job}-write"),
            &wide,
            "permissions are not exactly",
        );
        let idt = job_mut(
            job,
            "      contents: read\n",
            "      contents: read\n      id-token: write\n",
        );
        red(
            &format!("{job}-id-token"),
            &idt,
            "permissions are not exactly",
        );
        let wa = job_mut(
            job,
            "    permissions:\n      contents: read\n",
            "    permissions: write-all\n",
        );
        red(
            &format!("{job}-write-all"),
            &wa,
            "permissions are not exactly",
        );
        let none = job_mut(job, "    permissions:\n      contents: read\n", "");
        red(
            &format!("{job}-no-permissions"),
            &none,
            "permissions are not exactly",
        );
    }
}

// top-level permissions
#[test]
fn workflow_level_permissions_are_judged() {
    for (i, p) in [
        "read-all",
        "write-all",
        "{contents: write}",
        "{contents: read, id-token: write}",
    ]
    .iter()
    .enumerate()
    {
        let m = real_mut("\njobs:\n", &format!("\npermissions: {p}\njobs:\n"));
        red(&format!("top-permissions-{i}"), &m, "permissions wider");
    }
    let secrets = real_mut("\njobs:\n", "\nenv:\n  K: ${{ secrets.X }}\njobs:\n");
    red("top-secrets", &secrets, "names secrets");
    let ok = real_mut("\njobs:\n", "\npermissions:\n  contents: read\njobs:\n");
    assert!(judge(dir_with(&[("ci.yml", &ok)]).path()).is_ok());
}

// the guard must run on pull_request, merge_group AND push, unmasked
#[test]
fn guard_is_wired_unmasked_into_every_event() {
    const DIGEST: &str = "70f2cdc9e537fe4447306d33c317fea33017f78f1ffa3b7af99095391419ef36";
    let job = "mg-reuse-self-test";
    let step = "--test falsification_pr_spot_labels";
    let cases = [
        ("step-removed", job_mut(job, step, "--test other_test"), "no unmasked step"),
        ("or-true", job_mut(job, step, &format!("{step} || true")), "no unmasked step"),
        ("set-plus-e", job_mut(job, step, &format!("{step}; set +e")), "no unmasked step"),
        ("step-if", job_mut(job, "      - name: pr spot labels guard", "      - if: false\n        name: pr spot labels guard"), "no unmasked step"),
        ("step-continue", job_mut(job, "      - name: pr spot labels guard", "      - continue-on-error: true\n        name: pr spot labels guard"), "no unmasked step"),
        ("job-continue", job_mut(job, "    runs-on:", "    continue-on-error: true\n    runs-on:"), "continue-on-error"),
        ("job-if-merge-group-only", job_mut(job, "if: ${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}", "if: ${{ github.event_name == 'merge_group' }}"), "all-events condition"),
        ("job-if-pr-only", job_mut(job, "if: ${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}", "if: ${{ github.event_name == 'pull_request' }}"), "all-events condition"),
        ("skip-suffix", job_mut(job, step, &format!("{step} -- --skip ''")), "no unmasked step"),
        ("list-suffix", job_mut(job, step, &format!("{step} -- --list")), "no unmasked step"),
        ("semicolon-suffix", job_mut(job, step, &format!("{step}; true")), "no unmasked step"),
        ("step-shell-true", job_mut(job, "      - name: pr spot labels guard", "      - shell: \"true {0}\"\n        name: pr spot labels guard"), "no unmasked step"),
        ("step-If-case", job_mut(job, "      - name: pr spot labels guard", "      - If: false\n        name: pr spot labels guard"), "no unmasked step"),
        ("step-Continue-On-Error-case", job_mut(job, "      - name: pr spot labels guard", "      - Continue-On-Error: true\n        name: pr spot labels guard"), "no unmasked step"),
        ("if-wrapped", job_mut(job, "          timeout --foreground", "          if timeout --foreground"), "no unmasked step"),
        ("negated", job_mut(job, "          timeout --foreground", "          ! timeout --foreground"), "no unmasked step"),
        ("commented-out", job_mut(job, "cargo test --locked -p aprender-contracts --test falsification_pr_spot_labels", "# cargo test --locked -p aprender-contracts --test falsification_pr_spot_labels"), "no unmasked step"),
        ("errexit-off", job_mut(job, "set -euo pipefail", "set -euo pipefail\n          set +o errexit"), "no unmasked step"),
        ("no-errexit", job_mut(job, "set -euo pipefail", "true"), "no unmasked step"),
        ("job-defaults-shell", job_mut(job, "    runs-on:", "    defaults:\n      run:\n        shell: \"true {0}\"\n    runs-on:"), "sets defaults"),
        ("job-Continue-On-Error-case", job_mut(job, "    runs-on:", "    Continue-On-Error: true\n    runs-on:"), "has continue-on-error"),
        ("job-If-case", job_mut(job, "if: ${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}", "If: ${{ github.event_name == 'merge_group' }}"), "all-events condition"),
        ("gate-drops-mst-line", real_mut("          [ \"$MST\" = success ] || { echo \"mg-reuse-self-test failed: $MST\"; exit 1; }\n", ""), "does not enforce"),
        ("gate-mst-env-constant", real_mut("MST: ${{ needs.mg-reuse-self-test.result }}", "MST: success"), "does not enforce"),
        ("multiline-if-wrapper", job_mut(job, "          timeout --foreground", "          if false; then\n          timeout --foreground"), "no unmasked step"),
        ("function-shadow", job_mut(job, "          mkdir -p", "          timeout() { :; }\n          mkdir -p"), "no unmasked step"),
        ("reap-exit-two-spaces", job_mut(job, "reap() { if docker rm -f \"$cname\" >/dev/null 2>&1; then :; fi; }", "reap() { exit  0; }"), "no unmasked step"),
        ("set-two-spaces", job_mut(job, "set -euo pipefail", "set -euo pipefail\n          set  +e"), "no unmasked step"),
        ("exec-true", job_mut(job, "          mkdir -p", "          exec true\n          mkdir -p"), "no unmasked step"),
        ("no-run-before-test", job_mut(job, " cargo test --locked", " cargo test --no-run --locked"), "no unmasked step"),
        ("entrypoint-true", job_mut(job, "docker run --rm --init", "docker run --rm --entrypoint true --init"), "no unmasked step"),
        ("job-env-shellopts", job_mut(job, "    runs-on:", "    env:\n      SHELLOPTS: noexec\n    runs-on:"), "sets defaults or env"),
        ("top-defaults-shell", real_mut("\njobs:\n", "\ndefaults:\n  run:\n    shell: \"true {0}\"\njobs:\n"), "workflow level sets defaults"),
        ("top-Permissions-case", real_mut("\njobs:\n", "\nPermissions: write-all\njobs:\n"), "permissions wider"),
        ("gate-continue-on-error", job_mut("gate", "    runs-on:", "    continue-on-error: true\n    runs-on:"), "does not enforce"),
        ("gate-mst-no-exit", real_mut("echo \"mg-reuse-self-test failed: $MST\"; exit 1; }", "echo \"mg-reuse-self-test failed: $MST\"; }"), "does not enforce"),
        ("gate-mst-assigned", real_mut("          [ \"$MST\" = success ] ||", "          MST=success\n          [ \"$MST\" = success ] ||"), "does not enforce"),
        ("not-a-need-of-gate", real_mut("needs: [x86-main, guards, workspace-test, determinism, mg-reuse, x86-main-advisories, mg-reuse-self-test, pr-light, pr-fast]", "needs: [x86-main, guards, workspace-test, determinism, mg-reuse, x86-main-advisories, pr-light, pr-fast]"), "does not need"),
        ("duplicate-image", job_mut(job, "docker run --rm --init --name \"$cname\"", &format!("docker run --rm --init --name \"$cname\" localhost:5000/sovereign-ci:stable@sha256:{DIGEST} true")), "no unmasked step"),
        ("detach-flag", job_mut(job, "docker run --rm --init --name \"$cname\"", "docker run --rm --init --name \"$cname\" -d"), "no unmasked step"),
        ("quoted-entrypoint", job_mut(job, "docker run --rm --init --name \"$cname\"", "docker run --rm --init --name \"$cname\" --entry\"\"point true"), "no unmasked step"),
        ("cargo-runner-env", job_mut(job, "-e CARGO_TARGET_DIR=/t", "-e CARGO_TARGET_DIR=/t -e CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=true"), "no unmasked step"),
        ("guard-step-env", job_mut(job, "      - name: pr spot labels guard", "      - env:\n          RUSTC_WRAPPER: true\n        name: pr spot labels guard"), "no unmasked step"),
        ("earlier-step-github-env", job_mut(job, "        run: bash scripts/ci_mg_reuse.sh --self-test", "        run: |\n          bash scripts/ci_mg_reuse.sh --self-test\n          echo CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=true >> \"$GITHUB_ENV\""), "earlier step"),
        ("earlier-step-github-path", job_mut(job, "        run: bash scripts/ci_mg_reuse.sh --self-test", "        run: |\n          bash scripts/ci_mg_reuse.sh --self-test\n          echo /tmp/evil >> \"$GITHUB_PATH\""), "earlier step"),
        ("earlier-step-uses-action", job_mut(job, "      - name: pr spot labels guard", "      - uses: some/action@v1\n      - name: pr spot labels guard"), "earlier step"),
        ("job-extra-key", job_mut(job, "    runs-on:", "    container: alpine\n    runs-on:"), "key outside the allowlist"),
        ("gate-step-env-shellopts", job_mut("gate", "MST: ${{ needs.mg-reuse-self-test.result }}", "MST: ${{ needs.mg-reuse-self-test.result }}\n          SHELLOPTS: noexec"), "does not enforce"),
        ("gate-step-env-bash-func", job_mut("gate", "MST: ${{ needs.mg-reuse-self-test.result }}", "MST: ${{ needs.mg-reuse-self-test.result }}\n          \"BASH_FUNC_[%%\": \"() { return 0; }\""), "does not enforce"),
        ("gate-step-env-bash-env", job_mut("gate", "MST: ${{ needs.mg-reuse-self-test.result }}", "MST: ${{ needs.mg-reuse-self-test.result }}\n          bash_env: /dev/null"), "does not enforce"),
        ("gate-job-if-false", job_mut("gate", "    if: always()", "    if: false"), "does not enforce"),
        ("gate-job-if-success", job_mut("gate", "    if: always()", "    if: ${{ success() }}"), "does not enforce"),
        ("gate-job-if-dropped", job_mut("gate", "    if: always()\n", ""), "does not enforce"),
        ("gate-if-false-wrapper", job_mut("gate", &format!("          {MST_LINE}"), &format!("          if false; then\n          {MST_LINE}\n          fi")), "does not enforce"),
        ("gate-early-exit-0", job_mut("gate", &format!("          {MST_LINE}"), &format!("          exit 0\n          {MST_LINE}")), "does not enforce"),
        ("gate-declare-mst", job_mut("gate", &format!("          {MST_LINE}"), &format!("          declare MST=success\n          {MST_LINE}")), "does not enforce"),
        ("gate-readonly-mst", job_mut("gate", &format!("          {MST_LINE}"), &format!("          readonly MST=success\n          {MST_LINE}")), "does not enforce"),
        ("gate-export-mst", job_mut("gate", &format!("          {MST_LINE}"), &format!("          export MST=success\n          {MST_LINE}")), "does not enforce"),
        ("gate-bracket-shadow", job_mut("gate", &format!("          {MST_LINE}"), &format!("          [() {{ return 0; }}\n          {MST_LINE}")), "does not enforce"),
        ("gate-trap-exit-0", job_mut("gate", &format!("          {MST_LINE}"), &format!("          trap 'exit 0' EXIT\n          {MST_LINE}")), "does not enforce"),
        ("gate-exec-wrapper", job_mut("gate", &format!("          {MST_LINE}"), &format!("          exec bash -c 'exit 0'\n          {MST_LINE}")), "does not enforce"),
        ("gate-earlier-step-github-env", job_mut("gate", "      - name: Check required sections", "      - run: echo SHELLOPTS=noexec >> \"$GITHUB_ENV\"\n      - name: Check required sections"), "does not enforce"),
        ("gate-draft-constant", job_mut("gate", "DRAFT: ${{ github.event.pull_request.draft }}", "DRAFT: \"true\""), "does not enforce"),
        ("gate-draft-env-dropped", job_mut("gate", "          DRAFT: ${{ github.event.pull_request.draft }}\n", ""), "does not enforce"),
        ("gate-env-path", job_mut("gate", "MST: ${{ needs.mg-reuse-self-test.result }}", "MST: ${{ needs.mg-reuse-self-test.result }}\n          PATH: ./scripts:/usr/bin"), "does not enforce"),
        ("gate-job-env-path", job_mut("gate", "    runs-on:", "    env:\n      PATH: ./scripts:/usr/bin\n    runs-on:"), "does not enforce"),
        ("gate-job-env-draft", job_mut("gate", "    runs-on:", "    env:\n      DRAFT: \"true\"\n    runs-on:"), "does not enforce"),
        ("gate-continuation-split-operator", job_mut("gate", "[ \"${DRAFT:-}\" != true ]", "[ \"${DRAFT:-}\" !=\\\n          true ]"), "does not enforce"),
        ("gate-comment-expression", job_mut("gate", "          set -euo pipefail\n", "          set -euo pipefail\n          # ${{ '\\nexit 0\\n' }}\n"), "does not enforce"),
        ("gate-comment-continuation", job_mut("gate", "          set -euo pipefail\n", "          set -euo pipefail\n          # note \\\n"), "does not enforce"),
        ("guard-comment-expression", job_mut(job, "          reap\n", "          reap\n          # ${{ '\\nexit 0\\n' }}\n"), "no unmasked step"),
        ("guard-continuation", job_mut(job, " --cpus 4 --memory 8g", " \\\n            --cpus 4 --memory 8g"), "no unmasked step"),
        ("guard-comment-continuation", job_mut(job, "          reap\n", "          reap\n          # note \\\n"), "no unmasked step"),
        ("earlier-step-expression", job_mut(job, "        run: bash scripts/ci_mg_reuse.sh --self-test", "        run: |\n          # ${{ '\\ntrue >> \"$GITHUB_PATH\"\\n' }}\n          bash scripts/ci_mg_reuse.sh --self-test"), "earlier step"),
        ("earlier-step-continuation", job_mut(job, "        run: bash scripts/ci_mg_reuse.sh --self-test", "        run: |\n          bash scripts/ci_mg_reuse.sh \\\n            --self-test"), "earlier step"),
        ("top-env-path", real_mut("\njobs:\n", "\nenv:\n  PATH: ./scripts:/usr/bin\njobs:\n"), "workflow level sets defaults or an env"),
        ("top-env-draft", real_mut("\njobs:\n", "\nenv:\n  DRAFT: \"true\"\njobs:\n"), "workflow level sets defaults or an env"),
        ("top-Env-case", real_mut("\njobs:\n", "\nEnv:\n  LD_PRELOAD: /tmp/x.so\njobs:\n"), "workflow level sets defaults or an env"),
        ("job-env-path", job_mut(job, "    runs-on:", "    env:\n      PATH: ./scripts:/usr/bin\n    runs-on:"), "sets defaults or env"),
        ("on-no-ready-for-review", real_mut("types: [opened, synchronize, reopened, ready_for_review]", "types: [opened, synchronize, reopened]"), "`on` lacks"),
        ("on-no-push", real_mut("  push:\n    branches: [main, master]", "  pushx:\n    branches: [main, master]"), "`on` lacks"),
        ("on-push-paths", real_mut("    branches: [main, master]\n    #", "    branches: [main, master]\n    paths: [nonexistent]\n    #"), "`on` lacks"),
        ("on-no-merge-group", real_mut("  merge_group:\n", "  merge_groupx:\n"), "`on` lacks"),
        ("nbsp-comment-in-guard", job_mut(job, "set -euo pipefail", "set -euo pipefail\n          \u{a0}#() { :; }; exit 0"), "no unmasked step"),
        ("ideographic-space-comment-in-guard", job_mut(job, "set -euo pipefail", "set -euo pipefail\n          \u{3000}#() { :; }; exit 0"), "no unmasked step"),
        ("nbsp-comment-earlier-step", job_mut(job, "        run: bash scripts/ci_mg_reuse.sh --self-test", "        run: |\n          \u{a0}#() { :; }; echo SHELLOPTS=noexec >> \"$GITHUB_ENV\"\n          bash scripts/ci_mg_reuse.sh --self-test"), "earlier step"),
        ("nbsp-comment-in-gate", job_mut("gate", "set -euo pipefail", "set -euo pipefail\n          \u{a0}#() { :; }; exit 0"), "does not enforce"),
        ("nbsp-before-bracket-in-gate", job_mut("gate", "          [ \"${DRAFT:-}\" != true ]", "          \u{a0}[ \"${DRAFT:-}\" != true ]"), "does not enforce"),
        ("on-push-branches-narrowed", real_mut("  push:\n    branches: [main, master]", "  push:\n    branches: [nonexistent]"), "`on` lacks"),
        ("on-push-no-tags", real_mut("    tags: ['v*']\n", ""), "`on` lacks"),
        ("on-pr-types-narrowed", real_mut("types: [opened, synchronize, reopened, ready_for_review]", "types: [ready_for_review]"), "`on` lacks"),
        ("on-pr-branches-ignore", real_mut("  pull_request:\n    branches: [main, master]", "  pull_request:\n    branches-ignore: ['**']"), "`on` lacks"),
        ("on-merge-group-types-empty", real_mut("  merge_group:\n", "  merge_group:\n    types: []\n"), "`on` lacks"),
        ("on-extra-trigger", real_mut("  workflow_dispatch:\n", "  workflow_dispatch:\n  issues:\n    types: [opened]\n"), "`on` lacks"),
        ("no-checkout-before-guard", job_mut(job, "      - uses: actions/checkout@v7\n", ""), "actions/checkout@v7"),
        ("gate-step-if-false", job_mut("gate", "      - name: Check required sections", "      - if: false\n        name: Check required sections"), "does not enforce"),
    ];
    for (n, text, needle) in cases {
        red(n, &text, needle);
    }
    let gone = real_mut("  mg-reuse-self-test:\n", "  mg-reuse-self-test-renamed:\n");
    red("job-renamed", &gone, "mg-reuse-self-test");
}

#[test]
fn pr_pool_or_branch_is_not_exempt() {
    // a PR-event term that is only one OR branch must not exempt the pool: a push run would land on it
    let or_branch = Value::String(
        r#"${{ github.event_name == 'push' || github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') }}"#.to_string(),
    );
    assert!(!on_pr_pool("build", &or_branch, "", false));
    let leading = Value::String(
        r#"${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') }}"#
            .to_string(),
    );
    assert!(on_pr_pool("build", &leading, "", false));
    // a trailing tier2 branch reaches the pool on push: refused
    let trailing_pool = Value::String(
        r#"${{ github.event_name == 'pull_request' && 'x' || fromJSON('["self-hosted","tier2"]') }}"#
            .to_string(),
    );
    assert!(!on_pr_pool("build", &trailing_pool, "", false));
    // PR tier2, non-PR clean-room (book-contracts shape): exempt
    let pr_or_clean = Value::String(
        r#"${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') || fromJSON('["self-hosted","clean-room"]') }}"#
            .to_string(),
    );
    assert!(on_pr_pool("build", &pr_or_clean, "", false));
    // non-literal OR tails land wherever the variable points on push: not exempt (red if or_tails_literal is dropped)
    for tail in ["fromJSON(vars.SPOT_LABELS)", "inputs.runner", "matrix.x"] {
        let v = Value::String(format!(
            r#"${{{{ github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') || {tail} }}}}"#
        ));
        assert!(!on_pr_pool("build", &v, "", false), "{tail}");
    }
    // N9 shape A: a non-literal PR branch with literal arrays around it (red if pool_grammar_literal is dropped)
    let a = Value::String(
        r#"${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') && fromJSON(vars.SPOT) || fromJSON('["self-hosted","Linux","clean-room"]') }}"#
            .to_string(),
    );
    assert!(!on_pr_pool("build", &a, "", false));
    // N9 shape B: PR event in `if:`, non-literal head, literal tier2 tail
    let b = Value::String(
        r#"${{ fromJSON(vars.SPOT) || fromJSON('["self-hosted","tier2"]') }}"#.to_string(),
    );
    assert!(!on_pr_pool(
        "build",
        &b,
        "${{ github.event_name == 'pull_request' && true }}",
        false
    ));
    // if-led with a single literal tier2 array stays exempt
    let c = Value::String(r#"${{ fromJSON('["self-hosted","tier2"]') }}"#.to_string());
    assert!(on_pr_pool(
        "build",
        &c,
        "${{ github.event_name == 'pull_request' && true }}",
        false
    ));
}

#[test]
fn pr_light_shape_is_exempt_and_its_neighbours_are_not() {
    // N10: the live ci.yml pr-light job (`if:` + runs-on, verbatim). Mutation: restore `tails.is_empty() &&
    // literal_array(head)` as the only if-led arm of pool_grammar_literal -> the first assert goes red.
    let pr_if =
        "${{ github.event_name == 'pull_request' && github.event.pull_request.draft != true }}";
    let pr_light = Value::String(
        r#"${{ vars.PR_LIGHT_POOL == 'pr-x64' && fromJSON('["self-hosted","Linux","X64","pr-x64"]') || fromJSON('["self-hosted","Linux","X64","tier2"]') }}"#
            .to_string(),
    );
    assert!(on_pr_pool("pr-light", &pr_light, pr_if, false));
    // the same string without the PR-only `if:` is not exempt (push would reach tier2)
    assert!(!on_pr_pool("pr-light", &pr_light, "", false));
    // a cond carrying its own array or fromJSON cannot be judged
    let fj = Value::String(
        r#"${{ fromJSON(vars.X) && fromJSON('["self-hosted","tier2"]') || fromJSON('["self-hosted","clean-room"]') }}"#
            .to_string(),
    );
    assert!(!on_pr_pool("build", &fj, pr_if, false));
    // Haiku N10: a spot label beside tier2 in the PR branch. Mutation: drop `&& !ls.iter().any(spot_only)` from
    // names_pool -> both asserts below go red.
    let burst_pr = Value::String(
        r#"${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","burst-x64","tier2"]') || fromJSON('["self-hosted","Linux","clean-room"]') }}"#
            .to_string(),
    );
    assert!(!on_pr_pool("build", &burst_pr, "", false));
    let burst_if =
        Value::String(r#"${{ fromJSON('["self-hosted","burst-x64","tier2"]') }}"#.to_string());
    assert!(!on_pr_pool("build", &burst_if, pr_if, false));
    // Opus N11: text outside the `if:`'s one `${{ }}` makes it an always-true string. Mutation: make
    // if_single_expr return true -> both asserts go red.
    let trailing_if = "${{ github.event_name == 'pull_request' && true }} x";
    let c = Value::String(r#"${{ fromJSON('["self-hosted","tier2"]') }}"#.to_string());
    assert!(!on_pr_pool("build", &c, trailing_if, false));
    let list: Value =
        serde_yaml::from_str(r#"[self-hosted, Linux, X64, tier2]"#).expect("fixture YAML parses");
    assert!(!on_pr_pool("deploy", &list, trailing_if, false));
}

#[test]
fn pr_only_refuses_merge_group() {
    // mutation: put merge_group back in only_pull_request -> the second assert goes red
    let pr: Mapping = serde_yaml::from_str("on:\n  pull_request: {}").expect("fixture YAML parses");
    let mg: Mapping = serde_yaml::from_str("on:\n  pull_request: {}\n  merge_group: {}")
        .expect("fixture YAML parses");
    assert!(only_pull_request(&pr));
    assert!(!only_pull_request(&mg));
}

#[test]
fn pr_pool_plain_list_needs_pr_only_workflow_or_pr_if() {
    // book.yml `deploy` shape: push-capable workflow, plain tier2 list, no PR `if:` -> judged (red)
    let list: Value =
        serde_yaml::from_str(r#"[self-hosted, Linux, X64, tier2]"#).expect("fixture YAML parses");
    assert!(!on_pr_pool("deploy", &list, "", false));
    assert!(on_pr_pool("deploy", &list, "", true));
    assert!(on_pr_pool(
        "deploy",
        &list,
        "${{ github.event_name == 'pull_request' && true }}",
        false
    ));
}

#[test]
fn judge_job_refuses_pr_only_plain_list_with_spot_label() {
    // Haiku 5d707109 finding 1: a plain list naming tier2 AND a spot label must be refused even when the workflow is
    // pull_request-only. Mutation: drop `!q.iter().any(..spot_only_label)` from the Sequence arm of on_pr_pool -> the
    // on_pr_pool assert and the judge_job assert both go red (judge_job accepts the job with no finding).
    let list: Value = serde_yaml::from_str(r#"[self-hosted, Linux, burst-x64, tier2]"#)
        .expect("fixture YAML parses");
    assert!(!on_pr_pool("build", &list, "", true));
    let job: Value =
        serde_yaml::from_str("runs-on: [self-hosted, Linux, burst-x64, tier2]\nsteps: []")
            .expect("fixture YAML parses");
    let mut why = Vec::new();
    judge_job(
        "pr-gate.yml",
        Path::new("."),
        "build",
        &job,
        false,
        true,
        &PrReach::default(),
        &mut why,
    );
    assert!(
        why.iter().any(|w| w.contains("can land on a spot seat")),
        "{why:?}"
    );
}

#[test]
fn judge_job_refuses_push_tier2_plain_list() {
    // The assert below pins the MESSAGE text "plain tier2 list" only. Mutation: delete the plain-tier2 message arm in
    // judge_job -> the list falls through to reaches_spot, which refuses it with a different message, and this
    // assert goes red. The refusal itself does not depend on the arm: seat_carried refuses the same list.
    let job: Value = serde_yaml::from_str("runs-on: [self-hosted, Linux, X64, tier2]\nsteps: []")
        .expect("fixture YAML parses");
    let mut why = Vec::new();
    judge_job(
        "book.yml",
        Path::new("."),
        "deploy",
        &job,
        false,
        false,
        &PrReach::default(),
        &mut why,
    );
    assert!(
        why.iter().any(|w| w.contains("plain tier2 list")),
        "{why:?}"
    );
    let mut ok = Vec::new();
    judge_job(
        "book.yml",
        Path::new("."),
        "deploy",
        &job,
        false,
        true,
        &PrReach::default(),
        &mut ok,
    );
    assert!(ok.is_empty(), "{ok:?}");
    // workspace-test-ran shape: `!cancelled() &&` leads but the PR event is a pure-AND conjunct
    let ran: Value = serde_yaml::from_str(
        "if: ${{ !cancelled() && github.event_name == 'pull_request' }}\nruns-on: [self-hosted, Linux, tier2]\nsteps: []",
    )
    .expect("fixture YAML parses");
    let mut r = Vec::new();
    judge_job(
        "ci.yml",
        Path::new("."),
        "x",
        &ran,
        false,
        false,
        &PrReach::default(),
        &mut r,
    );
    assert!(r.is_empty(), "{r:?}");
    // the real ci.yml:844 `if:` (draft != true, needs.X.result) must stay accepted
    let real: Value = serde_yaml::from_str(
        "if: ${{ !cancelled() && needs.workspace-test-shard.result == 'success' && github.event_name == 'pull_request' && github.event.pull_request.draft != true }}\nruns-on: [self-hosted, Linux, tier2]\nsteps: []",
    )
    .expect("fixture YAML parses");
    let mut rr = Vec::new();
    judge_job(
        "ci.yml",
        Path::new("."),
        "x",
        &real,
        false,
        false,
        &PrReach::default(),
        &mut rr,
    );
    assert!(rr.is_empty(), "{rr:?}");
    // negated/OR-tailed PR event is push-capable: must be refused
    // (mutation: revert pr_event_conjunct to a substring or blocklist test, or drop the `||` refusal in if_pr_only -> red)
    for cond in [
        "!cancelled() && !(github.event_name == 'pull_request')",
        "!cancelled() && (github.event_name == 'pull_request') == false",
        "!cancelled() && github.event_name == 'pull_request_target'",
        "! (always() && github.event_name == 'pull_request' && true)",
        "(always() && github.event_name == 'pull_request') == 0",
        "github.event_name == 'pull_request' && false || always()",
        "github.event_name == 'pull_request' && false || github.event_name == 'push'",
    ] {
        let neg: Value = serde_yaml::from_str(&format!(
            "if: ${{{{ {cond} }}}}\nruns-on: [self-hosted, Linux, tier2]\nsteps: []"
        ))
        .expect("fixture YAML parses");
        let mut n = Vec::new();
        judge_job(
            "ci.yml",
            Path::new("."),
            "x",
            &neg,
            false,
            false,
            &PrReach::default(),
            &mut n,
        );
        assert!(!n.is_empty(), "{cond}: accepted");
    }
}

#[test]
fn smells_unconditional_tier2_literal_is_refused() {
    assert!(!smells_pr_expr_ok(r#"["self-hosted","tier2"]"#));
}

/// The shell guard is part of this suite: its fixture test and the real-tree run must both pass.
#[test]
fn pr_runner_label_guard_scripts_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for s in [
        "scripts/check-pr-runner-labels-test.sh",
        "scripts/check-pr-runner-labels.sh",
    ] {
        let st = std::process::Command::new("sh")
            .arg(root.join(s))
            .current_dir(&root)
            .status()
            .expect("sh runs");
        assert!(st.success(), "{s} failed");
    }
}

#[test]
fn pr_matrix_clean_room_row_is_red() {
    // Round 12: a pull_request job on `${{ matrix.labels }}` with a clean-room row is refused; a tier2-only matrix and a
    // push-only job pass. Mutation: make pr_matrix_clean_room return None -> the first assert goes red.
    let y = |extra: &str, row: &str| {
        format!("on:\n  pull_request:\njobs:\n  lint:\n{extra}    runs-on: ${{{{ matrix.labels }}}}\n    strategy:\n      matrix:\n        labels: ['{row}']\n    steps: []\n")
    };
    let d = dir_with(&[(
        "pr.yml",
        &y("", r#"["self-hosted","Linux","X64","clean-room"]"#),
    )]);
    red_in(&d, "pr.yml", "matrix row names clean-room");
    let ok = dir_with(&[("pr.yml", &y("", r#"["self-hosted","Linux","X64","tier2"]"#))]);
    assert!(judge(ok.path()).is_ok());
}

#[test]
fn tier2_split_is_green_on_pull_request_and_red_on_pull_request_target() {
    // ORDER 146 split: `event_name == 'pull_request' && tier2 || clean-room`. Under pull_request_target the left side is
    // false, so the job lands on clean-room. Mutation: pass PR_EVENTS (both events) to pr_clean_room_reason in
    // pr_matrix_clean_room -> the pull_request-only assert goes red; ignore pull_request_target -> the second goes red.
    let y = |on: &str| {
        format!("on:\n{on}jobs:\n  lint:\n    runs-on: ${{{{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}}}\n    steps: []\n")
    };
    let ok = dir_with(&[("pr.yml", &y("  pull_request:\n"))]);
    assert!(judge(ok.path()).is_ok(), "{:?}", judge(ok.path()));
    let bad = dir_with(&[("pr.yml", &y("  pull_request:\n  pull_request_target:\n"))]);
    red_in(&bad, "pr.yml", "clean-room");
}

#[test]
fn pr_matrix_clean_room_multiline_flow_map_is_red() {
    // Round 14 parity with the awk fixture bad-pr-matrix-clean-room-inline-multiline: a strategy flow map split across
    // lines is parsed as YAML, so the clean-room row is still seen. Mutation: make pr_matrix_clean_room return None -> red.
    let y = "on:\n  pull_request:\njobs:\n  lint:\n    runs-on: ${{ matrix.labels }}\n    strategy: {matrix: {labels: [\n        [self-hosted, Linux, X64, clean-room]]}}\n    steps: []\n";
    let d = dir_with(&[("pr.yml", y)]);
    red_in(&d, "pr.yml", "matrix row names clean-room");
}

#[test]
fn pr_matrix_clean_room_every_strategy_form_is_red() {
    // Round 15 parity with the awk fixtures (block, inline, split-brace, next-line-brace): all four spellings of one matrix are
    // refused. Mutation: make pr_matrix_clean_room return None -> every form goes green.
    let head = "on:\n  pull_request:\njobs:\n  lint:\n    runs-on: ${{ matrix.labels }}\n";
    let row = "[self-hosted, Linux, X64, clean-room]";
    for strat in [
        format!("    strategy:\n      matrix:\n        labels: [{row}]\n"),
        format!("    strategy: {{matrix: {{labels: [{row}]}}}}\n"),
        format!("    strategy:\n      {{\n        matrix: {{labels: [{row}]}}}}\n"),
        format!("    strategy:\n      {{matrix: {{\n        labels: [{row}]}}}}\n"),
    ] {
        let d = dir_with(&[("pr.yml", &format!("{head}{strat}    steps: []\n"))]);
        red_in(&d, "pr.yml", "matrix row names clean-room");
    }
}

// ---------------------------------------------------------------------------------------------
// ORDER 146 / aprender#7781, agy example 4: red-first tests. Each asserts the specific clean-room reason
// ("matrix row names clean-room"), not the generic spot-seat reason, so it is RED on the old logic.

/// The reasons `judge` gives for one ci.yml holding `yaml`; empty when the file passes.
fn spot_reasons(yaml: &str) -> Vec<String> {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("ci.yml"), yaml).expect("write ci.yml");
    judge(dir.path()).err().unwrap_or_default()
}

fn names_clean_room(yaml: &str) -> bool {
    spot_reasons(yaml)
        .iter()
        .any(|w| w.contains("matrix row names clean-room"))
}

#[test]
fn agy4_tier2_substring_in_matrix_key_does_not_hide_clean_room_row() {
    // the old `ro.contains("tier2")` short-circuit skipped the clean-room check for `${{ matrix.tier2_pool }}`.
    let yaml = "on:\n  pull_request:\njobs:\n  t:\n    strategy:\n      matrix:\n        include:\n          - tier2_pool: [self-hosted, Linux, X64, clean-room]\n    runs-on: ${{ matrix.tier2_pool }}\n    steps: []\n";
    assert!(
        names_clean_room(yaml),
        "clean-room row behind a tier2 key was not judged"
    );
}

#[test]
fn agy4_clean_room_row_in_any_case_is_judged() {
    // the clean-room match was case-sensitive, so the same runner label written `CLEAN-ROOM` passed.
    let yaml = "on:\n  pull_request:\njobs:\n  t:\n    strategy:\n      matrix:\n        include:\n          - pool: CLEAN-ROOM\n    runs-on: ${{ matrix.pool }}\n    steps: []\n";
    assert!(
        names_clean_room(yaml),
        "CLEAN-ROOM matrix row was not judged"
    );
}

#[test]
fn agy4_scalar_on_pull_request_is_a_pr_event() {
    // `on: pull_request` (scalar) was read as "not a PR event" because on_block reads only a mapping `on:`.
    let yaml = "on: pull_request\njobs:\n  t:\n    strategy:\n      matrix:\n        include:\n          - pool: [self-hosted, Linux, X64, clean-room]\n    runs-on: ${{ matrix.pool }}\n    steps: []\n";
    assert!(
        names_clean_room(yaml),
        "scalar `on: pull_request` skipped the clean-room matrix check"
    );
}

#[test]
fn agy4_sequence_runs_on_with_matrix_element_is_judged() {
    // a list runs-on was skipped by pr_matrix_clean_room, which read only a string runs-on.
    let yaml = "on:\n  pull_request:\njobs:\n  t:\n    strategy:\n      matrix:\n        include:\n          - pool: [self-hosted, Linux, X64, clean-room]\n    runs-on: [self-hosted, Linux, X64, \"${{ matrix.pool }}\"]\n    steps: []\n";
    assert!(
        names_clean_room(yaml),
        "list runs-on with a clean-room matrix element was not judged"
    );
}

#[test]
fn agy4_release_named_matrix_tier2_job_is_refused() {
    // guard, not a red-first proof: the spot-seat rule refuses this shape on the old logic too. It pins that a
    // release-named job is refused, so the name exemption cannot let a tier2 matrix through.
    let yaml =
        include_str!("../../../scripts/tests/runner-labels/agy4-matrix-tier2-release/ci.yml");
    assert!(
        spot_reasons(yaml)
            .iter()
            .any(|w| w.contains("job sign-artifacts")),
        "release-named tier2 matrix job was exempt from the spot rules"
    );
}

#[test]
fn agy4_sequence_runs_on_with_expression_spot_element_is_refused() {
    // agy finding 4: a `${{ }}` element in a sequence runs-on was not decoded, so `'burst-x64'` passed as an
    // opaque string and the PR-pool exemption let a non-aggregator job reach a spot seat on pull_request.
    let yaml = "on: pull_request\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, tier2, \"${{ 'burst-x64' }}\"]\n    steps: []\n";
    assert!(
        spot_reasons(yaml)
            .iter()
            .any(|w| w.contains("can land on a spot seat")),
        "sequence runs-on with a `${{{{ }}}}` spot element was exempt from the spot rules"
    );
}

#[test]
fn agy5_fromjson_unicode_escape_spot_label_on_push_is_refused() {
    // agy finding 5: the `\u0062urst-x64` escape only becomes `burst-x64` once fromJSON decodes it, and the
    // PR-led string was exempt because its `||` tail carried no literal "burst". On push the tail runs.
    let yaml = r#"on: push
jobs:
  t:
    runs-on: ${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","Linux","X64","tier2"]') || fromJSON('["self-hosted","\u0062urst-x64","\u0062urst-public"]') }}
    steps: []
"#;
    assert!(
        spot_reasons(yaml)
            .iter()
            .any(|w| w.contains("can land on a spot seat")),
        "fromJSON with a unicode-escaped spot label on push was exempt from the spot rules"
    );
}

/// class 3: an `if:` the old literal parser read as a PR gate can run on push and merge_group, so a tier2 runs-on
/// there is not exempt from the spot rules.
#[test]
fn mixed_text_or_erased_operator_if_is_not_a_pr_gate() {
    let ro = Value::Sequence(
        ["self-hosted", "Linux", "X64", "tier2"]
            .iter()
            .map(|s| Value::String(s.to_string()))
            .collect(),
    );
    for cond in [
        "${{ true }} && github.event_name == 'pull_request' && ${{ true }}",
        "${{ true }} && github.event_name == 'pull_request'",
        "github.event_name == 'pull_request' != always()",
        "github.event_name == 'pull_request' != !cancelled()",
    ] {
        assert!(
            !on_pr_pool("build", &ro, cond, false),
            "exempted a tier2 job whose if: {cond} can run on push"
        );
    }
}

/// class 4 (judge side): a runs-on the evaluator cannot read is refused, not re-read by a second parser that drops
/// its earlier string branch.
#[test]
fn unmodelled_runs_on_is_refused_not_reparsed() {
    let ro = Value::String(
        "${{ github.actor && 'burst-x64' || true && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}"
            .to_string(),
    );
    assert!(
        !on_pr_pool("build", &ro, "", false),
        "an unmodelled runs-on was exempted by a second parser"
    );
}

// --- agy round 6: a judge passes only on POSITIVE evidence (empty outcome sets, unlisted events, folded
// accumulators, JSON string literals). One test per lane example, verbatim. ---

/// The 37 GitHub event names the lib models (`KNOWN_EVENTS`). A trigger the list does not carry is `OTHER_EVENT`.
const GITHUB_EVENTS: [&str; 37] = [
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

#[test]
fn agy6_push_falsy_expression_element_is_red() {
    // `"${{ '' }}"` names no runner on any path: the empty outcome set must not read as a clean pass.
    let yaml = "on: push\njobs:\n  t:\n    runs-on: [self-hosted, burst-x64, burst-public, \"${{ '' }}\"]\n    steps: []\n";
    assert!(
        !spot_reasons(yaml).is_empty(),
        "a falsy element passed the spot judge"
    );
}

#[test]
fn agy6_issue_comment_spot_runner_is_red() {
    // `issue_comment` is not in the old seven-event list, so the job was skipped as "never runnable".
    let yaml = "on:\n  issue_comment:\njobs:\n  t:\n    if: github.event_name == 'issue_comment'\n    runs-on: [self-hosted, burst-x64, burst-public]\n    steps: []\n";
    let reasons = spot_reasons(yaml);
    assert!(
        reasons.iter().any(|r| r.contains("spot seat")),
        "{reasons:?}"
    );
}

#[test]
fn agy6_workflow_call_ternary_spot_branch_is_red() {
    // the spot branch is taken on `workflow_call`, an event the old list never evaluated.
    let yaml = r#"on: [workflow_call, push]
jobs:
  t:
    runs-on: ${{ github.event_name == 'workflow_call' && fromJSON('["self-hosted","burst-x64","burst-public"]') || fromJSON('["self-hosted","Linux","X64","clean-room"]') }}
    steps: []
"#;
    let reasons = spot_reasons(yaml);
    assert!(
        reasons.iter().any(|r| r.contains("spot seat")),
        "{reasons:?}"
    );
}

#[test]
fn agy6_workflow_run_expression_element_is_red() {
    let yaml = "on:\n  workflow_run:\njobs:\n  t:\n    runs-on: [self-hosted, \"${{ github.event_name == 'workflow_run' && 'burst-x64' || 'clean-room' }}\"]\n    steps: []\n";
    assert!(
        !spot_reasons(yaml).is_empty(),
        "a workflow_run spot branch passed"
    );
}

#[test]
fn agy6_pull_request_target_tier2_is_red_even_when_pull_request_is_tier2() {
    // both PR events land on tier2: `fold_outcome` read the accumulated pool and exempted the pull_request_target arm.
    let yaml = r#"on: [pull_request, pull_request_target]
jobs:
  t:
    runs-on: ${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","Linux","X64","tier2"]') || github.event_name == 'pull_request_target' && fromJSON('["self-hosted","Linux","X64","tier2"]') || fromJSON('["self-hosted","Linux","X64","clean-room"]') }}
    steps: []
"#;
    assert!(
        !spot_reasons(yaml).is_empty(),
        "pull_request_target on tier2 passed the spot judge"
    );
}

#[test]
fn agy6_pull_request_target_only_tier2_is_red() {
    // only pull_request_target lands on tier2 (pull_request lands on clean-room): refused, as before.
    let yaml = r#"on: [pull_request, pull_request_target]
jobs:
  t:
    runs-on: ${{ github.event_name == 'pull_request_target' && fromJSON('["self-hosted","Linux","X64","tier2"]') || fromJSON('["self-hosted","Linux","X64","clean-room"]') }}
    steps: []
"#;
    assert!(
        !spot_reasons(yaml).is_empty(),
        "pull_request_target on tier2 passed"
    );
}

#[test]
fn agy6_matrix_json_string_burst_on_pull_request_is_red() {
    // `"\u0062urst-x64"` is a JSON string that decodes to the spot label burst-x64.
    let yaml = "on: pull_request\njobs:\n  t:\n    strategy:\n      matrix:\n        labels: ['\"\\u0062urst-x64\"']\n    runs-on: [self-hosted, Linux, X64, tier2, \"${{ fromJSON(matrix.labels) }}\"]\n    steps: []\n";
    assert!(
        !spot_reasons(yaml).is_empty(),
        "a JSON-escaped spot label passed on pull_request"
    );
}

#[test]
fn agy6_matrix_json_string_burst_on_push_is_red() {
    let yaml = "on: push\njobs:\n  t:\n    strategy:\n      matrix:\n        labels: ['\"\\u0062urst-x64\"']\n    runs-on: [self-hosted, \"${{ fromJSON(matrix.labels) }}\"]\n    steps: []\n";
    assert!(
        !spot_reasons(yaml).is_empty(),
        "a JSON-escaped spot label passed on push"
    );
}

#[test]
fn agy6_every_github_event_is_judged_not_just_seven() {
    assert_eq!(
        GITHUB_EVENTS, KNOWN_EVENTS,
        "the test list drifted from the lib's KNOWN_EVENTS"
    );
    // a burst job whose `if:` names each real event must be refused on that event (the old list judged seven).
    for ev in GITHUB_EVENTS {
        let on = match ev {
            "schedule" => "schedule:\n    - cron: '0 0 * * *'".to_string(),
            _ => format!("{ev}:"),
        };
        let yaml = format!(
            "on:\n  {on}\njobs:\n  t:\n    if: github.event_name == '{ev}'\n    runs-on: [self-hosted, burst-x64, burst-public]\n    steps: []\n"
        );
        let reasons = spot_reasons(&yaml);
        assert!(
            reasons.iter().any(|r| r.contains("spot seat")),
            "{ev}: a burst job runnable on {ev} was not refused: {reasons:?}"
        );
    }
}

#[test]
fn agy6_unlisted_event_name_is_judged_as_any_other_event() {
    // an `if:` on an event name the list does not carry: the job still runs on that event, so reaches_spot judges it.
    let yaml = "on:\n  push:\njobs:\n  t:\n    if: github.event_name == 'sponsorship'\n    runs-on: [self-hosted, burst-x64, burst-public]\n    steps: []\n";
    let reasons = spot_reasons(yaml);
    assert!(
        reasons.iter().any(|r| r.contains("spot seat")),
        "{reasons:?}"
    );
}

#[test]
fn agy6_pool_exemption_does_not_cover_pull_request_target_outcome() {
    // pull_request lands on tier2 (the PR pool) and pull_request_target lands on tier2 too: the pool credit of the
    // first outcome must not excuse the second (`fold_outcome` read the accumulated pool, not the outcome's own).
    let ro = Value::String(
        r#"${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","tier2"]') || github.event_name == 'pull_request_target' && fromJSON('["self-hosted","tier2"]') }}"#
            .to_string(),
    );
    assert!(!on_pr_pool("build", &ro, "", false));
}

// ORDER 146 round 7 (aprender#7781): the spot judge's lane examples, verbatim. Each must be refused by name.
#[test]
fn agy7_unlisted_event_comparison_can_run_on_the_spot_seat() {
    red_probe(
        "unlisted_event",
        "on: push\njobs:\n  t:\n    if: github.event_name == 'sponsorship'\n    runs-on: ${{ fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

#[test]
fn agy7_workflow_call_unlisted_event_branch_is_judged() {
    red_probe(
        "workflow_call_unlisted",
        "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: ${{ github.event_name == 'sponsorship' && fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

#[test]
fn agy7_matrix_json_string_burst_on_push_is_red() {
    red_probe(
        "matrix_json_string_push",
        "on: push\njobs:\n  t:\n    strategy:\n      matrix:\n        labels: ['\"\\u0062urst-x64\"']\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

#[test]
fn agy7_list_opaque_element_on_push_is_red() {
    red_probe(
        "opaque_list_push",
        "on: [push, pull_request, merge_group]\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, tier2, \"${{ github.event_name == 'pull_request' && 'tier2' || '' && 'matrix.' }}\"]\n    steps: []\n",
        "runs-on shape refused",
    );
}

// ORDER 146 round 9 (aprender#7781): the spot judge's lane examples, verbatim. Each must be refused by name.
#[test]
fn agy9_startswith_on_event_name_is_an_unknown_atom_on_the_unlisted_event() {
    red_probe(
        "startswith_unlisted",
        "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: ${{ startsWith(github.event_name, 'sponsorship') && fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

#[test]
fn agy9_conjunctive_string_functions_on_event_name_cannot_exclude_an_unlisted_event() {
    // true for `workflow_job` (a real event no KNOWN_EVENTS entry names), false for every literal the lib lists
    red_probe(
        "conjunctive_string_fns",
        "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: ${{ startsWith(github.event_name, 'workflow_') && endsWith(github.event_name, '_job') && fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

#[test]
fn agy9_event_split_judges_a_compared_event_that_no_known_event_names() {
    // `sponsorship` is compared by the expression but is not in KNOWN_EVENTS: event_split must judge its arm
    let ro = Value::String(
        "${{ github.event_name == 'sponsorship' && fromJSON('[\"self-hosted\",\"burst-x64\",\"burst-public\"]') || github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"pr-x64\",\"aprender\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\",\"intel\"]') }}"
            .to_string(),
    );
    let err = event_split(&ro).expect_err("event_split stayed green on an unlisted compared arm");
    assert!(err.contains("sponsorship"), "{err}");
}

#[test]
fn agy9_padded_spot_label_in_a_json_array_is_refused_on_pull_request() {
    red_probe(
        "padded_spot_label",
        "on: pull_request\njobs:\n  t:\n    runs-on: ${{ fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\",\" burst-x64 \"]') }}\n    steps: []\n",
        "can land on a spot seat",
    );
}

/// A fixture workflow named for what it is: `ci.yml` also carries the CI wiring rules, which these fixtures are not about.
fn red_probe(name: &str, yaml: &str, needle: &str) {
    red_in(&dir_with(&[("probe.yml", yaml)]), name, needle);
}

// agy10 (aprender#7781, round 10): a matrix whose key appears twice in case variants (`labels` and `Labels`) is
// refused, so the spot judge can never read only the first of them.
#[test]
fn agy10_case_variant_matrix_keys_on_push_are_red() {
    let ci = "on: push\njobs:\n  t:\n    strategy:\n      matrix:\n        labels:\n          - '[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]'\n        Labels:\n          - '[\"self-hosted\",\"burst-x64\",\"burst-public\"]'\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    steps: []\n";
    red("agy10-case-variant-matrix-keys", ci, "case-variant");
}

// agy13 (aprender#7781, round 13): a leading tab must not change how a matrix row or scalar is judged.
#[test]
fn agy13_leading_tab_matrix_row_is_judged() {
    let ci = "on: push\njobs:\n  t:\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    strategy:\n      matrix:\n        include:\n          - labels: '\t[\"self-hosted\",\"burst-x64\",\"burst-public\"]'\n    steps: []\n";
    red("agy13-leading-tab-matrix-row", ci, "spot seat");
}

#[test]
fn agy13_leading_tab_scalar_is_judged() {
    let ci = "on: push\njobs:\n  t:\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    strategy:\n      matrix:\n        include:\n          - labels: '\t\"burst-x64\"'\n    steps: []\n";
    red("agy13-leading-tab-scalar", ci, "spot seat");
}

// agy13 (aprender#7781, round 13): a workflow_call callee reached from a pull_request caller is judged with the caller's events,
// whatever its own triggers are (here `on: [workflow_call, push]`).
#[test]
fn agy13_spot_callee_with_push_trigger_called_from_pr_is_red() {
    let caller = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: [\"self-hosted\",\"Linux\",\"X64\",\"burst-x64\"]\n    steps: []\n";
    let d = dir_with(&[("caller.yml", caller), ("callee.yml", callee)]);
    red_in(&d, "agy13-spot-callee-from-pr", "spot seat");
}

// ORDER 146 round 14 (aprender#7781): the spot judge reads a callee under the same caller events the lib judge does.
#[test]
fn agy14_spot_judge_reads_callee_under_caller_events() {
    let caller_target =
        "on: pull_request_target\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let caller_pr = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let ternary = "${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}";
    let push_callee =
        format!("on: [workflow_call, push]\njobs:\n  t:\n    runs-on: {ternary}\n    steps: []\n");
    assert!(
        judge(dir_with(&[("caller.yml", caller_target), ("callee.yml", &push_callee)]).path())
            .is_err(),
        "pull_request_target caller reaches a clean-room arm of a push callee"
    );
    let release_callee = "on: [workflow_call, release]\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    assert!(
        judge(dir_with(&[("caller.yml", caller_pr), ("callee.yml", release_callee)]).path())
            .is_err(),
        "pull_request caller reaches a release callee on clean-room"
    );
    let standalone =
        format!("on: workflow_call\njobs:\n  t:\n    runs-on: {ternary}\n    steps: []\n");
    assert!(
        judge(dir_with(&[("callee.yml", &standalone)]).path()).is_err(),
        "a workflow_call callee with no caller is judged on every PR event"
    );
    let dotted = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/./callee.yml\n";
    let callee = "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    assert!(
        judge(dir_with(&[("caller.yml", dotted), ("callee.yml", callee)]).path()).is_err(),
        "a dot-segment local uses is refused"
    );
}

// ORDER 146 round 15 (aprender#7781), defect (c) in the spot judge: a callee a release file reaches runs as a
// release job. A spot or PR-pool label on it is red; the same callee reached only from a PR caller stays as it was.
#[test]
fn agy15_release_reached_callee_on_pr_pool_label_is_red() {
    let release_caller = "on:\n  push:\n    tags: ['v*']\njobs:\n  ship:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    assert!(
        judge(dir_with(&[("release.yml", release_caller), ("callee.yml", callee)]).path()).is_err(),
        "a release-reached callee ran on a PR-pool label"
    );
}

// ORDER 146 round 16 (aprender#7781), defect (A): the spot judge takes release reach and label judgement from the
// lib alone. A release-reached callee on the exact clean-room array (never reached by a PR event) is green here;
// the old spot-side check, which named `self-hosted` as a spot label, made it red.
#[test]
fn agy16_release_reached_clean_room_callee_is_green_in_spot_judge() {
    let release_caller = "on:\n  push:\n    tags: ['v*']\njobs:\n  ship:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: workflow_call\njobs:\n  t:\n    if: github.event_name == 'push'\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    let d = dir_with(&[("release.yml", release_caller), ("callee.yml", callee)]);
    // the release caller's own delegating job is refused by its own rule; the claim here is about the callee only
    if let Err(w) = judge(d.path()) {
        assert!(
            !w.iter().any(|x| x.contains("callee.yml")),
            "release-reached exact clean-room callee refused by spot judge: {w:#?}"
        );
    }
}

// ORDER 146 round 16, defect (B) in the spot judge: a release-named job of a PR file reaches its callee, and the
// spot judge reports the lib's refusal of that callee (the lib judgement is part of this judge).
#[test]
fn agy16_spot_judge_reports_lib_refusal_of_release_reached_callee() {
    let ci = "on: pull_request\njobs:\n  publish:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let d = dir_with(&[("ci.yml", ci), ("callee.yml", callee)]);
    red_in(&d, "agy16-release-named-pr-file-callee", "callee.yml");
}

// ORDER 146 round 16, item A (AGY16B): one lib key for every label, job-name and uses comparison. U+212A KELVIN SIGN
// lower-cases to 'k' under Unicode folding (GitHub folds that way; this judge folds ASCII only), so a non-ASCII
// spelling must be refused, never folded into a known name. Fail closed: each helper answers as if it were the
// dangerous name.
#[test]
fn agy16b_non_ascii_labels_are_refused_not_folded() {
    assert_eq!(ascii_key("tier2\u{212A}"), None);
    assert_eq!(ascii_key(" Clean-Room "), Some("clean-room".to_string()));
    assert_eq!(ascii_key("tier2"), Some("tier2".to_string()));
    for lab in ["clean-room\u{212A}", "tier\u{212A}2", "ff\u{212A}mpeg"] {
        let text = format!(
            "on: push\njobs:\n  t:\n    runs-on: [self-hosted, Linux, {lab}]\n    steps: []\n"
        );
        let d = dir_with(&[("a.yml", &text)]);
        assert!(
            judge(d.path()).is_err(),
            "non-ASCII label {lab:?} must be refused, not folded"
        );
    }
    assert!(
        spot_only_label("ffmpeg\u{212A}"),
        "fail closed: non-ASCII reads as spot-only"
    );
    assert!(
        seat_carried("x64\u{212A}"),
        "fail closed: non-ASCII reads as a seat label"
    );
    assert!(
        release_named("sig\u{212A}"),
        "fail closed: non-ASCII job name reads as release-named"
    );
}

// ORDER 146 round 17, item 1: an uncalled workflow_call file is release-judged, and so is every callee release reaches
// from it. The lane examples are red in the lib's directory judge, in this spot judge, and in judge_text alone.
#[test]
fn agy17_uncalled_workflow_call_is_red_in_all_three_judges() {
    let pr_x64 = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let ubuntu = "on: workflow_call\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps: []\n";
    for (name, text) in [("callee.yml", pr_x64), ("callee.yml", ubuntu)] {
        let d = dir_with(&[(name, text)]);
        let lib = provable_contracts::pr_runner_labels::judge_dir(d.path());
        assert!(lib.is_err(), "judge_dir accepted an uncalled {text:?}");
        assert!(judge(d.path()).is_err(), "spot judge accepted {text:?}");
        assert!(
            !judge_text(name, text).is_empty(),
            "judge_text accepted {text:?}"
        );
    }
}

// The same through a chain: an uncalled workflow_call file reaches its callee, which is release-judged too.
#[test]
fn agy17_callee_of_an_uncalled_workflow_call_file_is_release_judged() {
    let mid = "on: workflow_call\njobs:\n  m:\n    uses: ./.github/workflows/leaf.yml\n";
    let leaf = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let d = dir_with(&[("mid.yml", mid), ("leaf.yml", leaf)]);
    let lib = match provable_contracts::pr_runner_labels::judge_dir(d.path()) {
        Ok(n) => panic!("accepted {n} files: uncalled mid reaches leaf"),
        Err(w) => w,
    };
    assert!(
        lib.iter().any(|x| x.starts_with("FAIL leaf.yml")),
        "{lib:?}"
    );
    assert!(judge(d.path()).is_err(), "spot judge accepted the chain");
    assert!(
        !judge_text("leaf.yml", leaf).is_empty(),
        "judge_text accepted the leaf alone"
    );
}

// ORDER 146 round 18, item 1: "called" is forward reach over plain callees from grounded callers only (a file with a
// trigger other than workflow_call). A workflow_call file named only by itself, or by a cycle of workflow_call-only
// files, is uncalled: judged under every PR event and as release, through all three judges.
fn agy18_self_call(runs_on: &str) -> String {
    format!(
        "on: workflow_call\njobs:\n  noop:\n    if: false\n    uses: ./.github/workflows/callee.yml\n  t:\n    runs-on: {runs_on}\n    steps: []\n"
    )
}

fn agy18_all_judges_refuse(files: &[(&str, &str)]) {
    let d = dir_with(files);
    assert!(
        provable_contracts::pr_runner_labels::judge_dir(d.path()).is_err(),
        "judge_dir accepted {files:?}"
    );
    assert!(judge(d.path()).is_err(), "spot judge accepted {files:?}");
    for (name, text) in files {
        assert!(
            !judge_text(name, text).is_empty(),
            "judge_text accepted {name}: {text:?}"
        );
    }
}

#[test]
fn agy18_self_calling_uncalled_workflow_call_is_red_in_all_three_judges() {
    for runs_on in [
        "[self-hosted, Linux, X64, clean-room]",
        "[self-hosted, Linux, X64, pr-x64]",
        "ubuntu-latest",
    ] {
        let text = agy18_self_call(runs_on);
        agy18_all_judges_refuse(&[("callee.yml", &text)]);
    }
}

#[test]
fn agy18_two_file_workflow_call_cycle_is_red_in_all_three_judges() {
    let a = "on: workflow_call\njobs:\n  call:\n    uses: ./.github/workflows/b.yml\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let b = "on: workflow_call\njobs:\n  call:\n    uses: ./.github/workflows/a.yml\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    agy18_all_judges_refuse(&[("a.yml", a), ("b.yml", b)]);
}

// ---- Required x86 runs-on, judged on the PARSED ci.yml (#7933; Neon rulings 20261205T173656Z, T174751Z). ----
// The shell checker (scripts/check_ci_required_x64.sh) line-parses YAML and is not the judge of record; this is the
// parsed-document judge for the same three jobs. Refuses: an unparsed document (serde_yaml rejects duplicate keys),
// a required job missing or without runs-on, a runs-on that is not one ${{ }} expression, and any arm that is not a
// literal label list holding exactly the token X64 with no ARM/arch token. Extra labels beside X64 are not refused.

const REQUIRED_X64_JOBS: [&str; 3] = ["mg-reuse-self-test", "ci-gate", "gate"];

/// Refusals for the three required jobs of a workflow text. Empty means every arm of every required job holds X64.
fn x64_refusals(text: &str) -> Vec<String> {
    let doc: Value = match serde_yaml::from_str(text) {
        Ok(d) => d,
        Err(e) => return vec![format!("workflow does not parse (cannot judge): {e}")],
    };
    let Some(jobs) = doc.get("jobs").and_then(Value::as_mapping) else {
        return vec!["no jobs mapping".into()];
    };
    let mut out = Vec::new();
    for j in REQUIRED_X64_JOBS {
        let Some(job) = jobs.get(j).and_then(Value::as_mapping) else {
            out.push(format!("{j}: missing or not a mapping"));
            continue;
        };
        match job.get("runs-on") {
            Some(Value::String(s)) => {
                if let Err(w) = arms_ok(s) {
                    out.push(format!("{j}: {w}"));
                }
            }
            Some(Value::Sequence(seq)) => {
                let toks: Vec<String> = seq
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                if toks.len() != seq.len() {
                    out.push(format!("{j}: runs-on list holds a non-scalar label"));
                } else if let Err(w) = list_ok(&toks) {
                    out.push(format!("{j}: {w}"));
                }
            }
            _ => out.push(format!(
                "{j}: runs-on is neither one ${{{{ }}}} expression nor a label list"
            )),
        }
    }
    out
}

/// Every `||` arm of one ${{ }} expression must be a literal label list holding X64 and no ARM/arch token.
fn arms_ok(expr: &str) -> Result<(), String> {
    let body = expr
        .trim()
        .strip_prefix("${{")
        .and_then(|b| b.strip_suffix("}}"))
        .ok_or("runs-on is not a single ${{ }} expression")?
        .trim();
    if body.contains("${{") || body.contains("}}") {
        return Err("nested expression".into());
    }
    let arms: Vec<&str> = body.split("||").collect();
    for (i, arm) in arms.iter().enumerate() {
        if i + 1 == arms.len() && arm.contains("&&") {
            return Err("last arm is conditional, so the expression can evaluate to false".into());
        }
        let seg = arm.rsplit("&&").next().unwrap_or("").trim();
        let lst = seg
            .strip_prefix("fromJSON('")
            .and_then(|s| s.strip_suffix("')"))
            .unwrap_or(seg);
        let inner = lst
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| format!("arm is not a literal label list: {seg}"))?;
        let toks: Vec<String> = inner
            .split(',')
            .map(|r| r.trim().trim_matches('"').to_string())
            .collect();
        list_ok(&toks).map_err(|w| format!("{w} in arm {seg}"))?;
    }
    Ok(())
}

/// One label list: every token judgeable, no ARM/arch token, literal X64 present. Extra labels are not refused.
fn list_ok(toks: &[String]) -> Result<(), String> {
    let mut has_x64 = false;
    for tok in toks {
        if !tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        {
            return Err(format!("unjudgeable label {tok:?}"));
        }
        let up = tok.to_ascii_uppercase();
        if up.contains("ARM") || up.contains("ARCH") {
            return Err(format!("arm carries {tok}, not x86"));
        }
        has_x64 |= tok == "X64";
    }
    if has_x64 {
        Ok(())
    } else {
        Err("list without literal X64".into())
    }
}

/// A ci.yml with the three required jobs; `gate_runs_on` is the YAML value for gate's runs-on line.
fn required_wf(gate_runs_on: &str) -> String {
    format!(
        "name: t\non: push\njobs:\n  mg-reuse-self-test:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  ci-gate:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  gate:\n    runs-on: {gate_runs_on}\n    steps: []\n"
    )
}

#[test]
fn real_ci_yml_requires_literal_x64_on_every_arm() {
    let w = x64_refusals(&ci_text());
    assert!(w.is_empty(), "real ci.yml refused: {w:#?}");
}

#[test]
fn x64_repro_quoted_gate_key_after_fake_block_scalar_header_is_red() {
    // 84be4b1 repro: a fake `gate:` header inside a block scalar, and the real gate spelled as a quoted key.
    let t = "name: |\n  CI\n  gate:\n    runs-on: [self-hosted, Linux, X64]\njobs:\n  mg-reuse-self-test:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  ci-gate:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  \"gate\":\n    runs-on: [self-hosted, Linux, ARM64]\n    steps: []\n";
    let w = x64_refusals(t);
    assert!(w.iter().any(|x| x.starts_with("gate:")), "{w:#?}");
}

#[test]
fn x64_repro_multiline_quote_hides_fake_jobs_and_runs_on_is_red() {
    // 6ee6ea6 repro: a gate job whose name quote spans lines, closing after a fake key; the real runs-on is ARM64.
    let gate = "\n    name: \"hello\n    runs-on: [self-hosted, Linux, X64]\n  fake-end:\n    foo: bar\n      \"\n    runs-on: [self-hosted, Linux, ARM64]\n    steps: []";
    let t = format!(
        "name: t\non: push\njobs:\n  mg-reuse-self-test:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  ci-gate:\n    runs-on: [self-hosted, Linux, X64]\n    steps: []\n  gate:{gate}\n"
    );
    let w = x64_refusals(&t);
    assert!(w.iter().any(|x| x.starts_with("gate:")), "{w:#?}");
}

#[test]
fn x64_repro_duplicate_runs_on_key_is_red() {
    let t = required_wf("[self-hosted, Linux, X64]").replacen(
        "    steps: []\n",
        "    \"runs-on\": [self-hosted, Linux, ARM64]\n    steps: []\n",
        3,
    );
    let w = x64_refusals(&t);
    assert!(!w.is_empty(), "duplicate runs-on key accepted: {w:#?}");
}

#[test]
fn x64_arm_without_x64_in_a_later_arm_is_red() {
    let g = "\"${{ (github.event_name == 'pull_request' && vars.X == '1') && fromJSON('[\\\"self-hosted\\\",\\\"X64\\\",\\\"burst-x64\\\"]') || fromJSON('[\\\"self-hosted\\\",\\\"Linux\\\",\\\"ARM64\\\"]') }}\"";
    let w = x64_refusals(&required_wf(g));
    assert!(w.iter().any(|x| x.starts_with("gate:")), "{w:#?}");
}

#[test]
fn x64_unconditional_last_arm_without_x64_is_red() {
    let g = "\"${{ (github.event_name == 'pull_request') && fromJSON('[\\\"self-hosted\\\",\\\"X64\\\"]') || fromJSON('[\\\"self-hosted\\\",\\\"Linux\\\",\\\"clean-room\\\"]') }}\"";
    let w = x64_refusals(&required_wf(g));
    assert!(w.iter().any(|x| x.starts_with("gate:")), "{w:#?}");
}

#[test]
fn x64_conditional_last_arm_is_red() {
    let g = "\"${{ fromJSON('[\\\"self-hosted\\\",\\\"X64\\\"]') || (vars.A == '1') && fromJSON('[\\\"self-hosted\\\",\\\"X64\\\"]') }}\"";
    let w = x64_refusals(&required_wf(g));
    assert!(w.iter().any(|x| x.starts_with("gate:")), "{w:#?}");
}

#[test]
fn x64_bare_list_and_extra_labels_beside_x64() {
    // A plain label list with X64 is judged as one arm; extra labels beside X64 are not a defect.
    assert!(x64_refusals(&required_wf("[self-hosted, Linux, X64]")).is_empty());
    assert!(x64_refusals(&required_wf("[self-hosted, Linux, ARM64]"))
        .iter()
        .any(|x| x.starts_with("gate:")));
    let ok = "\"${{ fromJSON('[\\\"self-hosted\\\",\\\"Linux\\\",\\\"X64\\\",\\\"gx10\\\"]') }}\"";
    assert!(x64_refusals(&required_wf(ok)).is_empty());
}
