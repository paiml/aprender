//! CI workflows RDF extractor (`ci:Step`, #8380, Slice 3a).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::{collections::BTreeSet, fmt::Display, fs, mem::take, path::Path};
type Res<T = ()> = Result<T, String>;
/// A `ci:*` vocabulary term under `https://ont.paiml.dev/v1alpha1/ci/`.
pub fn ci(name: &str) -> String {
    ont(&format!("ci/{name}"))
}
fn err(ctx: &str, m: impl Display) -> String {
    format!("UNMEASURED: {ctx}: {m}")
}
fn is_ver(s: &str) -> bool {
    s.trim().as_bytes().first().is_some_and(u8::is_ascii_digit)
}
fn has(l: &str, t: &str) -> bool {
    l.split(' ').any(|x| x == t)
}
/// Extract `.github/workflows/*.{yml,yaml}` steps (`Err("UNMEASURED...")` on fault).
pub fn extract(root: &Path, exp: Option<&[String]>) -> Res<Graph> {
    let wfd = root.join(".github/workflows");
    if !fs::symlink_metadata(&wfd).is_ok_and(|m| m.file_type().is_dir()) {
        return Err(err("workflows", wfd.display()));
    }
    let (mut all, mut hit) = (BTreeSet::new(), BTreeSet::new());
    for e in fs::read_dir(&wfd).map_err(|e| err("workflows", e))? {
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
    let n = all.len();
    let w = exp.map_or(all, |xs| xs.iter().map(|s| s.replace('\\', "/")).collect());
    if exp.is_some_and(|x| x.len() != w.len()) || hit != w || hit.len() != n || hit.is_empty() {
        let d: Vec<_> = w.symmetric_difference(&hit).collect();
        return Err(err("workflows", format_args!("mismatch {d:?}")));
    }
    let mut g = Graph::new();
    hit.iter().try_for_each(|w| wf(root, w, &mut g))?;
    Ok(g)
}
fn wf(root: &Path, wf: &str, g: &mut Graph) -> Res {
    let raw = fs::read_to_string(root.join(wf)).map_err(|e| err(wf, e))?;
    let doc: Value = serde_yaml::from_str(&raw).map_err(|e| err(wf, e))?;
    let jobs = doc["jobs"].as_mapping().filter(|m| !m.is_empty());
    for (jk, jv) in jobs.ok_or_else(|| err(wf, "no jobs"))? {
        let job = jk.as_str().ok_or_else(|| err(wf, "job id"))?;
        let jm = jv.as_mapping().ok_or_else(|| err(wf, job))?;
        let xs = match jm.get("steps") {
            None if jm.contains_key("uses") => continue,
            Some(Value::Sequence(xs)) if !xs.is_empty() => xs,
            _ => return Err(err(wf, job)),
        };
        (0..xs.len()).try_for_each(|i| step(wf, job, i, &xs[i], g))?;
    }
    Ok(())
}
fn ys<'a>(m: &'a serde_yaml::Mapping, k: &str, wf: &str) -> Res<Option<&'a str>> {
    m.get(k)
        .map_or(Ok(None), |x| x.as_str().map(Some).ok_or_else(|| err(wf, k)))
}
fn tc(c: &str) -> bool {
    let r = |a: &[String]| matches!(a, [x, y, v, ..] if x == "toolchain" && y == "install" && is_ver(v));
    let s = |x: &str| x.rsplit('/').next() == Some("install_pinned_toolchain.sh");
    let no_c = !sh(c, false)
        .iter()
        .any(|t| !t.starts_with("--") && t.starts_with('-') && t.contains('c'));
    let sc = |b| no_c && args(c, b).is_some_and(|a| a.first().is_some_and(|x| s(x)));
    !c.contains("://")
        && !c.contains('|')
        && (args(c, "rustup").is_some_and(|a| r(&a))
            || args(c, "install_pinned_toolchain.sh").is_some()
            || sc("sh")
            || sc("bash"))
}
fn step(wf: &str, j: &str, i: usize, v: &Value, g: &mut Graph) -> Res {
    let sm = v.as_mapping().ok_or_else(|| err(wf, j))?;
    let sid = ys(sm, "id", wf)?.map_or_else(|| format!("step-{i}"), str::to_string);
    let subj = iri_path("ci-step", &[wf, j, &sid]);
    if j.trim().is_empty() || sid.trim().is_empty() || !g.objects(&subj, RDF_TYPE).is_empty() {
        return Err(err(wf, format_args!("bad id `{j}/{sid}`")));
    }
    g.insert(subj.clone(), RDF_TYPE, Term::iri(ci("Step")));
    let mut add = |p, v: Option<&str>| v.map(|x| g.insert(subj.clone(), ci(p), Term::string(x)));
    let _ = [("workflow", wf), ("job", j), ("stepId", &sid)].map(|(p, v)| add(p, Some(v)));
    let uses = ys(sm, "uses", wf)?;
    let _ = [("name", ys(sm, "name", wf)?), ("calls", uses)].map(|(p, v)| add(p, v));
    let xs = ys(sm, "run", wf)?
        .map(super::claims::normalise)
        .unwrap_or_default();
    let cmds: Vec<String> = xs
        .iter()
        .flat_map(|l| sh(l, true))
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().into())
        .collect();
    cmds.iter().for_each(|c| _ = add("calls", Some(c)));
    let fjs: Vec<_> = cmds.iter().filter_map(|c| args(c, "forjar")).collect();
    let fj = |s: &str| fjs.iter().any(|a| a.first().is_some_and(|x| x == s));
    let allow = "actions/checkout actions/cache actions/cache/restore actions/cache/save swatinem/rust-cache actions/upload-artifact actions/download-artifact";
    let ok_u = uses.and_then(|u| u.split_once('@')).is_some_and(|(a, r)| {
        let (al, w) = (a.to_ascii_lowercase(), &v["with"]["toolchain"]);
        let p = w.is_number() || w.as_str().is_some_and(is_ver);
        !r.trim().is_empty()
            && (has(allow, &al) || (p && has("dtolnay/rust-toolchain actions-rs/toolchain", &al)))
    });
    let cls = match (fj("gate"), fj("action"), uses) {
        (true, _, _) => "forjar_gate",
        (_, true, _) => "forjar_action",
        (_, _, Some(_)) if ok_u => "allowlisted_setup",
        (_, _, None) if !cmds.is_empty() && cmds.iter().all(|c| tc(c)) => "allowlisted_setup",
        _ => "none",
    };
    add("stepClass", Some(cls));
    Ok(())
}
fn qstep(q: &mut Option<char>, e: &mut bool, c: char) -> (bool, bool) {
    let (we, oq) = (take(e), *q);
    match (we, oq, c) {
        (false, Some(k), _) if k == c => *q = None,
        (false, None | Some('"'), '\\') => *e = true,
        (false, None, '\'' | '"') => *q = Some(c),
        _ => {}
    }
    (*q != oq || *e, !we && *q == oq && !*e && q.is_none())
}
fn sh(s: &str, ops: bool) -> Vec<String> {
    let (mut out, mut cur, mut q, mut e, mut has) = (Vec::new(), String::new(), None, false, false);
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        let (mk, pl) = qstep(&mut q, &mut e, c);
        let op = match (mk, pl, ops, c) {
            (true, _, _, _) => u8::from(ops),
            (_, true, true, ';') => 2,
            (_, true, true, '|') => {
                it.next_if_eq(&'|');
                2
            }
            (_, true, true, '&') if it.next_if_eq(&'&').is_some() => 2,
            (_, true, false, '<' | '>') => {
                has &= !cur.bytes().all(|b| b.is_ascii_digit());
                break;
            }
            (_, true, false, _) if c.is_whitespace() => 2,
            _ => 1,
        };
        if op == 1 {
            cur.push(c);
        }
        if op < 2 {
            has = true;
        } else if take(&mut has) {
            out.push(take(&mut cur));
        }
    }
    if has {
        out.push(cur);
    }
    out
}
fn find_bin(cmd: &str, bin: &str) -> Option<std::vec::IntoIter<String>> {
    let mut it = sh(cmd, false).into_iter();
    while let Some(t) = it.next() {
        if has("-u --unset -C --chdir -S --split-string", &t) {
            let _ = it.next();
        } else if !t.is_empty() && !has("setsid --wait -w env -i -0 --null", &t) && !t.contains('=')
        {
            return (t.rsplit('/').next() == Some(bin)).then_some(it);
        }
    }
    None
}
fn args(cmd: &str, bin: &str) -> Option<Vec<String>> {
    let vf = "-c --config -f --file --makefile -C --directory -I --include-dir -o --old-file --output -W --what-if -p --profile --format --env -t --target --component --eval -E";
    let (mut out, mut skip, mut num) = (Vec::new(), false, false);
    for t in find_bin(cmd, bin)? {
        if t.is_empty() || take(&mut skip) || (take(&mut num) && is_ver(&t)) {
            continue;
        }
        if has(vf, &t) {
            skip = true;
        } else if has("-j --jobs -l --load-average", &t) {
            num = true;
        } else if !t.starts_with('-') && !t.contains('=') {
            out.push(t);
        }
    }
    Some(out)
}
