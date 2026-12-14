//! CI workflows and Makefile recipes RDF extractor (`ci:Step`, #8380, Slice 3b).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::{fmt::Display, fs, io::ErrorKind, mem::take};
type Map = BTreeMap<String, (Vec<String>, Vec<String>)>;
type Cache = BTreeMap<PathBuf, Map>;
type Args = (Vec<String>, Vec<String>, Vec<String>);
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
    let (mut mk, mut g) = (Cache::new(), Graph::new());
    mk.insert("Makefile".into(), read_mk(&root.join("Makefile"), false)?);
    hit.iter().try_for_each(|w| wf(root, w, &mut mk, &mut g))?;
    Ok(g)
}
fn read_mk(p: &Path, req: bool) -> Res<Map> {
    let mut ts = Map::new();
    let raw = match fs::symlink_metadata(p) {
        Ok(m) if !m.file_type().is_file() => return Err(err("Makefile", p.display())),
        Ok(_) => fs::read_to_string(p).map_err(|e| err("Makefile", e))?,
        Err(e) if !req && e.kind() == ErrorKind::NotFound => return Ok(ts),
        Err(_) => return Err(err("Makefile", p.display())),
    };
    let k = |l: &&str| l.starts_with('\t') || !l.trim_start().starts_with('#');
    let xs: Vec<_> = raw.lines().filter(k).collect();
    let buf = xs.join("\n").replace("\\\n", " ");
    let (mut cur, mut def) = (Vec::new(), false);
    for (i, l) in buf.lines().enumerate() {
        mk_ln(i + 1, l, &mut cur, &mut def, &mut ts)?;
    }
    (!def)
        .then_some(ts)
        .ok_or_else(|| err("Makefile", "unclosed define"))
}
fn strip_mk_comment(l: &str) -> &str {
    let (mut q, mut e) = (None, false);
    for (i, c) in l.char_indices() {
        if qstep(&mut q, &mut e, c).1 && (c == ';' || c == '#') {
            return if c == '#' { &l[..i] } else { l };
        }
    }
    l
}
fn mk_ln(i: usize, l: &str, c: &mut Vec<String>, d: &mut bool, m: &mut Map) -> Res {
    let l = if !l.starts_with('\t') && !*d {
        strip_mk_comment(l)
    } else {
        l
    };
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
        (true, _, _) if !c.is_empty() => {
            c.iter()
                .for_each(|n| m.entry(n.clone()).or_default().1.push(t.into()));
        }
        (false, _, _) if has(dirs, kw) || eq => c.clear(),
        (false, false, false) => {
            let (lhs, rest) = t.split_once(':').ok_or_else(|| err("Makefile", i))?;
            *c = lhs.split_whitespace().map(str::to_string).collect();
            c.first().ok_or_else(|| err("Makefile", i))?;
            let (rhs, inl) = rest.split_once(';').unwrap_or((rest, ""));
            let ds = rhs
                .trim_start_matches(':')
                .split_whitespace()
                .map(str::to_string);
            let r = Some(inl.trim().to_string()).filter(|s| !s.is_empty());
            for n in c.iter() {
                let e = m.entry(n.clone()).or_default();
                e.0.extend(ds.clone());
                e.1.extend(r.clone());
            }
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
    let s = if mk { s.trim_start_matches(p) } else { s };
    super::claims::normalise(s)
        .iter()
        .flat_map(|l| sh(l, true))
        .map(|c| c.trim_start_matches(p).trim().to_string())
        .filter(|c| !c.is_empty() && (!mk || !c.starts_with('#')))
        .collect()
}
fn step_rel(root: &Path, cur: &Path, arg: &str, must_dir: bool) -> Res<PathBuf> {
    let mut out = (!arg.is_empty())
        .then(|| cur.to_path_buf())
        .ok_or_else(|| err("Makefile", "empty path"))?;
    let cs: Vec<_> = Path::new(arg).components().collect();
    for (i, c) in cs.iter().enumerate() {
        match c {
            Component::CurDir => continue,
            Component::ParentDir if out.pop() => continue,
            Component::Normal(s) => out.push(s),
            _ => return Err(err("Makefile", arg)),
        }
        let p = root.join(&out);
        if (must_dir || i + 1 < cs.len())
            && !fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_dir())
        {
            return Err(err("Makefile", p.display()));
        }
    }
    Ok(out)
}
fn resolve(
    root: &Path,
    cur: &Path,
    cmd: &str,
    mk: &mut Cache,
    vis: &mut BTreeSet<(PathBuf, String)>,
    out: &mut Vec<String>,
) -> Res<Vec<String>> {
    let Some((dirs, files, mut st)) = parse_args(cmd, "make")? else {
        out.push(cmd.into());
        return Ok(vec![cmd.into()]);
    };
    st.is_empty().then(|| st.push("all".into()));
    let dir = dirs
        .iter()
        .try_fold(cur.to_path_buf(), |d, x| step_rel(root, &d, x, true))?;
    let rel = files
        .iter()
        .try_fold(dir.join("Makefile"), |_, f| step_rel(root, &dir, f, false))?;
    if !mk.contains_key(&rel) {
        mk.insert(rel.clone(), read_mk(&root.join(&rel), true)?);
    }
    let calls: Vec<_> = st.iter().map(|t| format!("make:{t}")).collect();
    while let Some(k) = st.pop() {
        let (deps, cmds) = mk[&rel]
            .get(&k)
            .cloned()
            .ok_or_else(|| err(&rel.display().to_string(), &k))?;
        if vis.insert((rel.clone(), k)) {
            deps.iter()
                .filter(|d| mk[&rel].contains_key(*d))
                .for_each(|d| st.push(d.clone()));
            for c in cmds {
                split_cmds(&c, true)
                    .iter()
                    .try_for_each(|s| resolve(root, &dir, s, mk, vis, out).map(|_| ()))?;
            }
        }
    }
    Ok(calls)
}
fn wf(root: &Path, wf: &str, mk: &mut Cache, g: &mut Graph) -> Res {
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
        (0..xs.len()).try_for_each(|i| step(root, wf, job, i, &xs[i], mk, g))?;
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
fn step(root: &Path, wf: &str, j: &str, i: usize, v: &Value, mk: &mut Cache, g: &mut Graph) -> Res {
    let sm = v.as_mapping().ok_or_else(|| err(wf, j))?;
    let sid = ys(sm, "id", wf)?.map_or_else(|| format!("step-{i}"), str::to_string);
    let subj = iri_path("ci-step", &[wf, j, &sid]);
    if j.trim().is_empty() || sid.trim().is_empty() || !g.objects(&subj, RDF_TYPE).is_empty() {
        return Err(err(wf, format_args!("bad id `{j}/{sid}`")));
    }
    g.insert(subj.clone(), RDF_TYPE, Term::iri(ci("Step")));
    let mut add = |p, v: Option<&str>| v.map(|x| g.insert(subj.clone(), ci(p), Term::string(x)));
    let _ = [("workflow", wf), ("job", j), ("stepId", &sid)].map(|(p, v)| add(p, Some(v)));
    let (uses, mut cmds, mut vis) = (ys(sm, "uses", wf)?, Vec::new(), BTreeSet::new());
    let _ = [("name", ys(sm, "name", wf)?), ("calls", uses)].map(|(p, v)| add(p, v));
    for cmd in ys(sm, "run", wf)?
        .map(|r| split_cmds(r, false))
        .unwrap_or_default()
    {
        resolve(root, Path::new(""), &cmd, mk, &mut vis, &mut cmds)?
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
            let hit = t.rsplit('/').next() == Some(bin)
                || (bin == "make" && (t == "$(MAKE)" || t == "${MAKE}"));
            return hit.then_some(it);
        }
    }
    None
}
fn mk_opt(
    bin: &str,
    t: &str,
    it: &mut impl Iterator<Item = String>,
    dirs: &mut Vec<String>,
    files: &mut Vec<String>,
) -> Res<bool> {
    if bin != "make" {
        return Ok(false);
    }
    for (pfx, out) in [
        (&["--directory=", "-C"][..], dirs),
        (&["--file=", "--makefile=", "-f"][..], files),
    ] {
        if let Some(r) = pfx.iter().find_map(|p| {
            t.strip_prefix(p)
                .filter(|_| p.ends_with('=') || t.len() > p.len())
                .map(|v| Ok(v.into()))
                .or_else(|| {
                    (t == p.trim_end_matches('='))
                        .then(|| it.next().ok_or_else(|| err("Makefile", t)))
                })
        }) {
            out.push(r?);
            return Ok(true);
        }
    }
    Ok(false)
}
fn parse_args(cmd: &str, bin: &str) -> Res<Option<Args>> {
    let Some(mut it) = find_bin(cmd, bin) else {
        return Ok(None);
    };
    let vf = "-c --config -f --file --makefile -C --directory -I --include-dir -o --old-file --assume-old -W --what-if --new-file --assume-new -p --profile --format --env -t --target --component --eval -E";
    let (mut dirs, mut files, mut ts, mut num) = (Vec::new(), Vec::new(), Vec::new(), false);
    while let Some(t) = it.next() {
        let n = take(&mut num);
        if t.is_empty() || (n && is_ver(&t)) || mk_opt(bin, &t, &mut it, &mut dirs, &mut files)? {
            continue;
        }
        if has(vf, &t) {
            let _ = it.next();
        } else if has("-j --jobs -l --load-average", &t) {
            num = true;
        } else if !t.starts_with('-') && !t.contains('=') {
            ts.push(t);
        }
    }
    Ok(Some((dirs, files, ts)))
}
fn args(cmd: &str, bin: &str) -> Option<Vec<String>> {
    parse_args(cmd, bin).ok().flatten().map(|x| x.2)
}
