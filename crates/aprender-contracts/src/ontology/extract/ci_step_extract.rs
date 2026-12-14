//! CI workflows and Makefile recipes RDF extractor (`ci:Step`, #8380).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::{fmt::Display, fs, path::Path};
type Map<'a> = BTreeMap<&'a str, (Vec<&'a str>, Vec<&'a str>)>;
/// A `ci:*` vocabulary term under `https://ont.paiml.dev/v1alpha1/ci/`.
pub fn ci(name: &str) -> String {
    ont(&format!("ci/{name}"))
}
fn err(ctx: &str, m: impl Display) -> String {
    format!("UNMEASURED: {ctx}: {m}")
}
/// Extract `.github/workflows/*.{yml,yaml}` and `Makefile` recipes into deterministic RDF.
/// # Errors
/// Returns `Err` containing `"UNMEASURED"` on mismatch, invalid YAML, or bad/missing `Makefile`.
pub fn extract(root: &Path, expected: Option<&[String]>) -> Result<Graph, String> {
    let (mut all, mut hit) = (BTreeSet::new(), BTreeSet::new());
    for e in fs::read_dir(root.join(".github/workflows")).map_err(|e| err("workflows", e))? {
        let e = e.map_err(|e| err("workflows", e))?;
        match e.file_type().map_err(|e| err("workflows", e))? {
            t if t.is_dir() => continue,
            t if !t.is_file() => return Err(err("workflows", format_args!("{:?}", e.path()))),
            _ => {}
        }
        let os = e.file_name();
        let nm = os.to_str().ok_or_else(|| format!("UNMEASURED: {os:?}"))?;
        let rel = format!(".github/workflows/{nm}");
        all.insert(rel.clone());
        (nm.ends_with(".yml") || nm.ends_with(".yaml")).then(|| hit.insert(rel));
    }
    let want = expected.map_or(all, |xs| xs.iter().map(|s| s.replace('\\', "/")).collect());
    if expected.is_some_and(|xs| xs.len() != want.len()) || hit != want || hit.is_empty() {
        let d: Vec<_> = want.symmetric_difference(&hit).collect();
        return Err(err("workflows", format_args!("mismatch {d:?}")));
    }
    let (mut mk, mut g) = (String::new(), Graph::new());
    let ts = read_makefile(root, &mut mk)?;
    hit.iter()
        .try_for_each(|wf| extract_wf(root, wf, &ts, &mut g))?;
    Ok(g)
}
fn read_makefile<'a>(root: &Path, buf: &'a mut String) -> Result<Map<'a>, String> {
    let p = root.join("Makefile");
    if !p.exists() {
        return Ok(Map::new());
    }
    let raw = fs::read_to_string(&p).map_err(|e| err("Makefile", e))?;
    *buf = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let (mut ts, mut cur) = (Map::new(), Vec::new());
    for (i, l) in buf.lines().enumerate() {
        mk_ln(i + 1, l, &mut cur, &mut ts)?;
    }
    Ok(ts)
}
fn mk_ln<'a>(i: usize, l: &'a str, c: &mut Vec<&'a str>, m: &mut Map<'a>) -> Result<(), String> {
    let t = l.trim();
    if t.is_empty() || t.starts_with('#') {
        return Ok(());
    }
    let kws = "ifeq ifneq ifdef ifndef else endif include -include export define endef override";
    let kw = t.split([' ', '\t', '(']).next().unwrap_or("");
    let eq = t.split(':').next().is_some_and(|a| a.contains('=')) || t.contains(":=");
    if l.starts_with('\t') && !c.is_empty() {
        let r = t.trim_start_matches(['@', '-', '+', ' ', '\t']);
        c.iter().for_each(|n| m.entry(n).or_default().1.push(r));
    } else if l.starts_with(['\t', ' ']) {
        return Err(err("Makefile", format_args!("line {i}: `{t}`")));
    } else if kws.split(' ').any(|k| k == kw) || eq {
        c.clear();
    } else {
        let (lhs, rhs) = t.split_once(':').ok_or_else(|| err("Makefile", i))?;
        *c = lhs.split_whitespace().collect();
        (!c.is_empty())
            .then_some(())
            .ok_or_else(|| err("Makefile", i))?;
        let ds = rhs.trim_start_matches(':').split_whitespace();
        c.iter()
            .for_each(|n| m.entry(n).or_default().0.extend(ds.clone()));
    }
    Ok(())
}
fn resolve(wf: &str, n: &str, ts: &Map<'_>, out: &mut Vec<String>) -> Result<(), String> {
    let (mut seen, mut stack) = (BTreeSet::new(), vec![n]);
    while let Some(k) = stack.pop() {
        let Some((deps, cmds)) = ts.get(k) else {
            return Err(err("Makefile", format_args!("{wf}: `{k}`")));
        };
        if seen.insert(k) {
            stack.extend(deps.iter().filter(|d| ts.contains_key(**d)).copied());
            cmds.iter().for_each(|c| out.extend(split_cmds(c)));
        }
    }
    Ok(())
}
fn extract_wf(root: &Path, wf: &str, ts: &Map<'_>, g: &mut Graph) -> Result<(), String> {
    let raw = fs::read_to_string(root.join(wf)).map_err(|e| err(wf, e))?;
    let doc: Value = serde_yaml::from_str(&raw).map_err(|e| err(wf, e))?;
    for (jk, jv) in doc["jobs"].as_mapping().ok_or_else(|| err(wf, "no jobs"))? {
        let job = jk.as_str().ok_or_else(|| err(wf, "job id"))?;
        let jm = jv.as_mapping().ok_or_else(|| err(wf, job))?;
        match jm.get("steps") {
            None if jm.contains_key("uses") => continue,
            Some(Value::Sequence(xs)) => {
                (0..xs.len()).try_for_each(|i| step(wf, job, i, &xs[i], ts, g))?
            }
            _ => return Err(err(wf, job)),
        }
    }
    Ok(())
}
fn ys<'a>(m: &'a serde_yaml::Mapping, k: &str, wf: &str) -> Result<Option<&'a str>, String> {
    m.get(k)
        .map_or(Ok(None), |x| x.as_str().map(Some).ok_or_else(|| err(wf, k)))
}
fn step(wf: &str, j: &str, i: usize, v: &Value, m: &Map<'_>, g: &mut Graph) -> Result<(), String> {
    let sm = v.as_mapping().ok_or_else(|| err(wf, j))?;
    let sid = ys(sm, "id", wf)?.map_or_else(|| format!("step-{i}"), str::to_string);
    let subj = iri_path("ci-step", &[wf, j, &sid]);
    if j.trim().is_empty() || sid.trim().is_empty() || !g.objects(&subj, RDF_TYPE).is_empty() {
        return Err(err(wf, format_args!("bad id `{j}/{sid}`")));
    }
    g.insert(subj.clone(), RDF_TYPE, Term::iri(ci("Step")));
    let mut add = |p, v: Option<&str>| v.map(|x| g.insert(subj.clone(), ci(p), Term::string(x)));
    let _ = [("workflow", wf), ("job", j), ("stepId", &sid)].map(|(p, v)| add(p, Some(v)));
    add("name", ys(sm, "name", wf)?);
    let (uses, mut cmds) = (ys(sm, "uses", wf)?, Vec::new());
    add("calls", uses);
    for cmd in ys(sm, "run", wf)?.map(split_cmds).unwrap_or_default() {
        let Some(xs) = args(&cmd, "make") else {
            add("calls", Some(&cmd));
            cmds.push(cmd);
            continue;
        };
        for t in if xs.is_empty() { vec!["all"] } else { xs } {
            resolve(wf, t, m, &mut cmds)?;
            add("calls", Some(&format!("make:{t}")));
        }
    }
    let fjs: Vec<_> = cmds.iter().flat_map(|c| args(c, "forjar")).collect();
    let fj = |s| fjs.iter().any(|a| a.first() == Some(&s));
    let tc = |c: &String| {
        let r = c.split("rustup toolchain install ").nth(1);
        c.split(' ')
            .any(|x| x.ends_with("install_pinned_toolchain.sh"))
            || r.is_some_and(|v| v.as_bytes().first().is_some_and(u8::is_ascii_digit))
    };
    let allow = "actions/checkout actions/cache actions/cache/restore actions/cache/save swatinem/rust-cache actions/upload-artifact actions/download-artifact";
    let ok_u = uses.and_then(|u| u.split_once('@')).is_some_and(|(a, r)| {
        let (al, r) = (a.to_ascii_lowercase(), r.trim());
        let w = sm.get("with").and_then(|x| x["toolchain"].as_str());
        let pin = !matches!(r, "master" | "main" | "HEAD") || w.is_some_and(|t| !t.is_empty());
        let itc = al == "dtolnay/rust-toolchain" || al == "actions-rs/toolchain";
        !r.is_empty() && (allow.split(' ').any(|x| x == al) || (itc && pin))
    });
    let cls = match (fj("gate"), fj("action"), uses) {
        (true, _, _) => "forjar_gate",
        (_, true, _) => "forjar_action",
        (_, _, Some(_)) if ok_u => "allowlisted_setup",
        (_, _, None) if !cmds.is_empty() && cmds.iter().all(tc) => "allowlisted_setup",
        _ => "none",
    };
    add("stepClass", Some(cls));
    Ok(())
}
fn args<'a>(cmd: &'a str, bin: &str) -> Option<Vec<&'a str>> {
    let vf = "-c --config -f --file -C -I -o -W --directory";
    let pre = |t: &&str| matches!(*t, "setsid" | "--wait" | "-w" | "env") || t.contains('=');
    let mut it = cmd.split_whitespace().skip_while(pre);
    let f = it.next()?;
    (f.rsplit('/').next() == Some(bin)).then_some(())?;
    let (mut out, mut skip) = (Vec::new(), false);
    for t in it {
        let was = skip;
        skip = !was && vf.split(' ').any(|x| x == t);
        (!was && !skip && !t.starts_with('-') && !t.contains('=')).then(|| out.push(t));
    }
    Some(out)
}
fn split_cmds(run: &str) -> Vec<String> {
    let mut out = Vec::new();
    for l in super::claims::normalise(run) {
        let s = l.replace("||", "&&").replace(';', "&&");
        let xs = s.split("&&").map(str::trim).filter(|x| !x.is_empty());
        out.extend(xs.map(str::to_string));
    }
    out
}
