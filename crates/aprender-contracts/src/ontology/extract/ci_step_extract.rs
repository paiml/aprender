//! CI workflows and Makefile recipes RDF extractor (`ci:Step`, #8380).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::{fmt::Display, fs, mem::take, path::Path};
type Map<'a> = BTreeMap<&'a str, (Vec<&'a str>, Vec<&'a str>)>;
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
/// Extract `.github/workflows/*.{yml,yaml}` and `Makefile` recipes (`Err("UNMEASURED...")` on fault).
pub fn extract(root: &Path, exp: Option<&[String]>) -> Res<Graph> {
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
    let n = all.len();
    let w = exp.map_or(all, |xs| xs.iter().map(|s| s.replace('\\', "/")).collect());
    if exp.is_some_and(|x| x.len() != w.len()) || hit != w || hit.len() != n || hit.is_empty() {
        let d: Vec<_> = w.symmetric_difference(&hit).collect();
        return Err(err("workflows", format_args!("mismatch {d:?}")));
    }
    let (mut mk, mut g) = (String::new(), Graph::new());
    let ts = read_makefile(root, &mut mk)?;
    hit.iter().try_for_each(|w| wf(root, w, &ts, &mut g))?;
    Ok(g)
}
fn read_makefile<'a>(root: &Path, buf: &'a mut String) -> Res<Map<'a>> {
    let (p, mut ts, mut cur, mut def) = (root.join("Makefile"), Map::new(), Vec::new(), false);
    if p.exists() {
        let raw = fs::read_to_string(&p).map_err(|e| err("Makefile", e))?;
        let k = |l: &&str| l.starts_with('\t') || !l.trim_start().starts_with('#');
        let xs: Vec<_> = raw.lines().filter(k).collect();
        *buf = xs.join("\n").replace("\\\n", " ");
        buf.lines()
            .enumerate()
            .try_for_each(|(i, l)| mk_ln(i + 1, l, &mut cur, &mut def, &mut ts))?;
    }
    Ok(ts)
}
fn mk_ln<'a>(i: usize, l: &'a str, c: &mut Vec<&'a str>, d: &mut bool, m: &mut Map<'a>) -> Res {
    let t = l.trim();
    let kw = t.split([' ', '\t', '(']).next().unwrap_or("");
    let eq = l.split(':').next().is_some_and(|a| a.contains('=')) || l.contains(":=");
    let dirs = "include -include sinclude export unexport override vpath undefine";
    match (l.starts_with('\t'), *d, l.starts_with(' ')) {
        (_, true, _) => *d = kw != "endef",
        (false, _, _) if kw == "define" || t.starts_with("override define") => *d = true,
        _ if t.is_empty() || has("ifeq ifneq ifdef ifndef else endif", kw) => {}
        (true, _, _) if !c.is_empty() => c.iter().for_each(|n| m.entry(*n).or_default().1.push(t)),
        (false, _, _) if has(dirs, kw) || eq => c.clear(),
        (false, false, false) => {
            let (lhs, rest) = t.split_once(':').ok_or_else(|| err("Makefile", i))?;
            *c = lhs.split_whitespace().collect();
            c.first().ok_or_else(|| err("Makefile", i))?;
            let (rhs, inl) = rest.split_once(';').unwrap_or((rest, ""));
            let ds = rhs.trim_start_matches(':').split_whitespace();
            let r = Some(inl.trim()).filter(|s| !s.is_empty());
            c.iter()
                .for_each(|n| m.entry(*n).or_default().0.extend(ds.clone()));
            c.iter().for_each(|n| m.entry(*n).or_default().1.extend(r));
        }
        _ => return Err(err("Makefile", i)),
    }
    Ok(())
}
fn resolve(cmd: &str, ts: &Map<'_>, out: &mut Vec<String>) -> Res<Vec<String>> {
    let Some(xs) = args(cmd, "make") else {
        out.push(cmd.into());
        return Ok(vec![cmd.into()]);
    };
    let mut stack = if xs.is_empty() { vec!["all"] } else { xs };
    let calls: Vec<_> = stack.iter().map(|t| format!("make:{t}")).collect();
    let mut seen = BTreeSet::new();
    while let Some(k) = stack.pop() {
        let (deps, cmds) = ts.get(k).ok_or_else(|| err("Makefile", k))?;
        if seen.insert(k) {
            stack.extend(deps.iter().filter(|d| ts.contains_key(**d)).copied());
            cmds.iter().for_each(|c| out.extend(split_cmds(c)));
        }
    }
    Ok(calls)
}
fn wf(root: &Path, wf: &str, ts: &Map<'_>, g: &mut Graph) -> Res {
    let raw = fs::read_to_string(root.join(wf)).map_err(|e| err(wf, e))?;
    let doc: Value = serde_yaml::from_str(&raw).map_err(|e| err(wf, e))?;
    for (jk, jv) in doc["jobs"].as_mapping().ok_or_else(|| err(wf, "no jobs"))? {
        let job = jk.as_str().ok_or_else(|| err(wf, "job id"))?;
        let jm = jv.as_mapping().ok_or_else(|| err(wf, job))?;
        let xs = match jm.get("steps") {
            None if jm.contains_key("uses") => continue,
            Some(Value::Sequence(xs)) => xs,
            _ => return Err(err(wf, job)),
        };
        (0..xs.len()).try_for_each(|i| step(wf, job, i, &xs[i], ts, g))?;
    }
    Ok(())
}
fn ys<'a>(m: &'a serde_yaml::Mapping, k: &str, wf: &str) -> Res<Option<&'a str>> {
    m.get(k)
        .map_or(Ok(None), |x| x.as_str().map(Some).ok_or_else(|| err(wf, k)))
}
fn tc(c: &str) -> bool {
    let r = |a: &[&str]| matches!(a, ["toolchain", "install", v, ..] if is_ver(v));
    let s = |x: &str| x.rsplit('/').next() == Some("install_pinned_toolchain.sh");
    let ok = args(c, "rustup").is_some_and(|a| r(&a)) || c.split_whitespace().any(s);
    !c.contains("://") && !c.contains('|') && ok
}
fn step(wf: &str, j: &str, i: usize, v: &Value, m: &Map<'_>, g: &mut Graph) -> Res {
    let sm = v.as_mapping().ok_or_else(|| err(wf, j))?;
    let sid = ys(sm, "id", wf)?.map_or_else(|| format!("step-{i}"), str::to_string);
    let subj = iri_path("ci-step", &[wf, j, &sid]);
    if j.trim().is_empty() || sid.trim().is_empty() || !g.objects(&subj, RDF_TYPE).is_empty() {
        return Err(err(wf, format_args!("bad id `{j}/{sid}`")));
    }
    g.insert(subj.clone(), RDF_TYPE, Term::iri(ci("Step")));
    let mut add = |p, v: Option<&str>| v.map(|x| g.insert(subj.clone(), ci(p), Term::string(x)));
    let _ = [("workflow", wf), ("job", j), ("stepId", &sid)].map(|(p, v)| add(p, Some(v)));
    let (uses, mut cmds) = (ys(sm, "uses", wf)?, Vec::new());
    let _ = [("name", ys(sm, "name", wf)?), ("calls", uses)].map(|(p, v)| add(p, v));
    for cmd in ys(sm, "run", wf)?.map(split_cmds).unwrap_or_default() {
        let rs = resolve(&cmd, m, &mut cmds)?;
        rs.iter().for_each(|c| _ = add("calls", Some(c)));
    }
    let fjs: Vec<_> = cmds.iter().flat_map(|c| args(c, "forjar")).collect();
    let fj = |s| fjs.iter().any(|a| a.first() == Some(&s));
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
fn args<'a>(cmd: &'a str, bin: &str) -> Option<Vec<&'a str>> {
    let vf = "-c --config -f --file --makefile -C --directory -I --include-dir -o --old-file --output -W --what-if -p --profile --format --env -t --target --component --eval -E";
    let (mut out, mut hit, mut skip, mut num) = (Vec::new(), false, false, false);
    for t in cmd.split_whitespace() {
        match (take(&mut skip) || (take(&mut num) && is_ver(t)), hit) {
            (false, false) if has("-u --unset -C --chdir -S --split-string", t) => skip = true,
            (false, false) if has("setsid --wait -w env -i -0 --null", t) || t.contains('=') => {}
            (false, false) => (t.rsplit('/').next() == Some(bin)).then(|| hit = true)?,
            (false, true) if has(vf, t) => skip = true,
            (false, true) if has("-j --jobs -l --load-average", t) => num = true,
            (false, true) if !t.starts_with('-') && !t.contains('=') => out.push(t),
            _ => {}
        }
    }
    hit.then_some(out)
}
fn split_cmds(run: &str) -> Vec<String> {
    let mut out = Vec::new();
    let p = ['@', '-', '+', ' ', '\t'];
    for l in super::claims::normalise(run) {
        let s = l.replace("||", ";").replace("&&", ";");
        let xs = s.split(';').map(|x| x.trim_start_matches(p).trim());
        out.extend(xs.filter(|x| !x.is_empty()).map(String::from));
    }
    out
}
