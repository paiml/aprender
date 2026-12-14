//! CI workflows and Makefile recipes RDF extractor (`ci:Step`, #8380, Slice 3b).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::{fmt::Display, fs, io::ErrorKind, mem::take, path::Path};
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
    let (mut mk, mut g) = (String::new(), Graph::new());
    let ts = read_makefile(root, &mut mk)?;
    hit.iter().try_for_each(|w| wf(root, w, &ts, &mut g))?;
    Ok(g)
}
fn read_makefile<'a>(root: &Path, buf: &'a mut String) -> Res<Map<'a>> {
    let (p, mut ts, mut cur, mut def) = (root.join("Makefile"), Map::new(), Vec::new(), false);
    let raw = match fs::symlink_metadata(&p) {
        Ok(m) if !m.file_type().is_file() => return Err(err("Makefile", p.display())),
        Ok(_) => fs::read_to_string(&p).map_err(|e| err("Makefile", e))?,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(ts),
        Err(e) => return Err(err("Makefile", e)),
    };
    let k = |l: &&str| l.starts_with('\t') || !l.trim_start().starts_with('#');
    let xs: Vec<_> = raw.lines().filter(k).collect();
    *buf = xs.join("\n").replace("\\\n", " ");
    for (i, l) in buf.lines().enumerate() {
        mk_ln(i + 1, l, &mut cur, &mut def, &mut ts)?;
    }
    if def {
        return Err(err("Makefile", "unclosed define"));
    }
    Ok(ts)
}
fn mk_ln<'a>(i: usize, l: &'a str, c: &mut Vec<&'a str>, d: &mut bool, m: &mut Map<'a>) -> Res {
    let t = l.trim();
    let kw = t.split([' ', '\t', '(', '#']).next().unwrap_or("");
    let hd = l.split(';').next().unwrap_or(l);
    let eq = hd.split(':').next().is_some_and(|a| a.contains('=')) || hd.contains(":=");
    let dirs = "include -include sinclude export unexport override vpath undefine";
    match (l.starts_with('\t'), *d, l.starts_with(' ')) {
        (_, true, _) => *d = kw != "endef",
        (false, _, _)
            if kw == "define"
                || t.starts_with("override define")
                || t.starts_with("export define") =>
        {
            *d = true;
        }
        _ if t.is_empty() => {}
        (false, _, _) if has("ifeq ifneq ifdef ifndef else endif", kw) => {}
        (true, _, _) if !c.is_empty() => c.iter().for_each(|n| m.entry(*n).or_default().1.push(t)),
        (false, _, _) if has(dirs, kw) || eq => c.clear(),
        (false, false, false) => {
            let (lhs, rest) = t.split_once(':').ok_or_else(|| err("Makefile", i))?;
            *c = lhs.split_whitespace().collect();
            c.first().ok_or_else(|| err("Makefile", i))?;
            let (rhs, inl) = match rest.split_once('#') {
                Some((before, _)) if !before.contains(';') => (before, ""),
                _ => rest.split_once(';').unwrap_or((rest, "")),
            };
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
fn split_cmds(s: &str, mk: bool) -> Vec<String> {
    let p: &[char] = if mk {
        &['@', '-', '+', ' ', '\t']
    } else {
        &[' ', '\t']
    };
    super::claims::normalise(s)
        .iter()
        .flat_map(|l| sh(l, true))
        .map(|c| c.trim_start_matches(p).trim().to_string())
        .filter(|c| !c.is_empty() && (!mk || !c.starts_with('#')))
        .collect()
}
fn resolve(cmd: &str, ts: &Map<'_>, out: &mut Vec<String>) -> Res<Vec<String>> {
    let Some(mut st) = args(cmd, "make") else {
        out.push(cmd.into());
        return Ok(vec![cmd.into()]);
    };
    st.is_empty().then(|| st.push("all".into()));
    let calls: Vec<_> = st.iter().map(|t| format!("make:{t}")).collect();
    let mut seen = BTreeSet::new();
    while let Some(k) = st.pop() {
        let (deps, cmds) = ts.get(k.as_str()).ok_or_else(|| err("Makefile", &k))?;
        if seen.insert(k) {
            deps.iter()
                .filter(|d| ts.contains_key(**d))
                .for_each(|d| st.push((*d).into()));
            cmds.iter().for_each(|c| out.extend(split_cmds(c, true)));
        }
    }
    Ok(calls)
}
fn wf(root: &Path, wf: &str, ts: &Map<'_>, g: &mut Graph) -> Res {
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
        (0..xs.len()).try_for_each(|i| step(wf, job, i, &xs[i], ts, g))?;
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
fn step(wf: &str, j: &str, i: usize, v: &Value, ts: &Map<'_>, g: &mut Graph) -> Res {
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
    for cmd in ys(sm, "run", wf)?
        .map(|r| split_cmds(r, false))
        .unwrap_or_default()
    {
        resolve(&cmd, ts, &mut cmds)?
            .iter()
            .for_each(|c| _ = add("calls", Some(c)));
    }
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
