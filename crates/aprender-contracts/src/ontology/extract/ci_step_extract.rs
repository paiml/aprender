//! CI workflows and Makefile recipes RDF extractor (`ci:Step`, #8380, Slice 3b).
use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::{fmt::Display, fs, io::ErrorKind, mem::take};
type Map = BTreeMap<String, (Vec<String>, Vec<String>)>;
type Cache = BTreeMap<PathBuf, Map>;
type Acc = (BTreeSet<(PathBuf, String)>, Vec<String>);
type Args = ([Vec<String>; 2], Vec<String>);
type It = std::vec::IntoIter<String>;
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
fn mk_cut(l: &str, raw: bool) -> (&str, bool) {
    let (mut q, mut e, mut d, mut eq) = (None, false, 0u32, false);
    for (i, c) in l.char_indices().take_while(|_| !raw) {
        match (qstep(&mut q, &mut e, c).1, c, d) {
            (true, '#', _) => return (&l[..i], eq),
            (true, ';', 0) => return (l, eq),
            (true, '(' | '{', _) => d += 1,
            (true, ')' | '}', _) => d = d.saturating_sub(1),
            (true, '=', 0) => eq = true,
            _ => {}
        }
    }
    (l, eq)
}
fn mk_ln(i: usize, l: &str, c: &mut Vec<String>, d: &mut bool, m: &mut Map) -> Res {
    let (l, eq) = mk_cut(l, *d || l.starts_with('\t'));
    let t = l.trim();
    let kw = t.split([' ', '\t', '(', '#']).next().unwrap_or("");
    let df = kw == "define" || t.starts_with("override define") || t.starts_with("export define");
    let dirs = "include -include sinclude export unexport override vpath undefine";
    match (l.starts_with('\t'), *d, l.starts_with(' ')) {
        (_, true, _) => *d = kw != "endef",
        (false, _, _) if df => *d = true,
        _ if t.is_empty() => {}
        (false, _, _) if has("ifeq ifneq ifdef ifndef else endif", kw) => {}
        (true, _, _) if !c.is_empty() => c
            .iter()
            .for_each(|n| m.entry(n.clone()).or_default().1.push(t.into())),
        (false, _, _) if has(dirs, kw) || eq => c.clear(),
        (false, false, false) => {
            let (lhs, rest) = t.split_once(':').ok_or_else(|| err("Makefile", i))?;
            *c = lhs.split_whitespace().map(str::to_string).collect();
            c.first().ok_or_else(|| err("Makefile", i))?;
            let (rhs, inl) = rest.split_once(';').unwrap_or((rest, ""));
            let ds = rhs.trim_start_matches(':');
            let r = Some(inl.trim().to_string()).filter(|s| !s.is_empty());
            for n in c.iter() {
                let e = m.entry(n.clone()).or_default();
                e.0.extend(ds.split_whitespace().map(str::to_string));
                e.1.extend(r.clone());
            }
        }
        _ => return Err(err("Makefile", i)),
    }
    Ok(())
}
fn split_cmds(s: &str, mk: bool) -> Vec<String> {
    let p = &['@', '-', '+', ' ', '\t'][if mk { 0 } else { 3 }..];
    let s = if mk { s.trim_start_matches(p) } else { s };
    super::claims::normalise(s)
        .iter()
        .flat_map(|l| sh(l, true))
        .map(|c| c.trim_start_matches(p).trim().to_string())
        .filter(|c| !c.is_empty() && (!mk || !c.starts_with('#')))
        .collect()
}
fn rel(r: &Path, cur: &Path, arg: &str, dir: bool) -> Res<PathBuf> {
    let mut out = (!arg.is_empty())
        .then(|| cur.to_path_buf())
        .ok_or_else(|| err("Makefile", "empty"))?;
    let cs: Vec<_> = Path::new(arg).components().collect();
    for (i, c) in cs.iter().enumerate() {
        match c {
            Component::CurDir => continue,
            Component::ParentDir if out.pop() => continue,
            Component::Normal(s) => out.push(s),
            _ => return Err(err("Makefile", arg)),
        }
        let p = r.join(&out);
        let ok = fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_dir());
        if (dir || i + 1 < cs.len()) && !ok {
            return Err(err("Makefile", p.display()));
        }
    }
    Ok(out)
}
fn resolve(r: &Path, c: &Path, cmd: &str, mk: &mut Cache, a: &mut Acc) -> Res<Vec<String>> {
    let Some(([dirs, files], mut st)) = parse_args(cmd, "make")? else {
        a.1.push(cmd.into());
        return Ok(vec![cmd.into()]);
    };
    st.is_empty().then(|| st.push("all".into()));
    let d0 = c.to_path_buf();
    let dir = dirs.iter().try_fold(d0, |d, x| rel(r, &d, x, true))?;
    let m0 = dir.join("Makefile");
    let mf = files.iter().try_fold(m0, |_, f| rel(r, &dir, f, false))?;
    if !mk.contains_key(&mf) {
        mk.insert(mf.clone(), read_mk(&r.join(&mf), true)?);
    }
    let calls: Vec<_> = st.iter().map(|t| format!("make:{t}")).collect();
    while let Some(k) = st.pop() {
        let Some((deps, cmds)) = mk[&mf].get(&k).cloned() else {
            return Err(err("Makefile", &k));
        };
        if a.0.insert((mf.clone(), k)) {
            deps.iter()
                .filter(|d| mk[&mf].contains_key(*d))
                .for_each(|d| st.push(d.clone()));
            for s in cmds.iter().flat_map(|l| split_cmds(l, true)) {
                resolve(r, &dir, &s, mk, a)?;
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
    let (uses, mut acc) = (ys(sm, "uses", wf)?, (BTreeSet::new(), Vec::new()));
    let _ = [("name", ys(sm, "name", wf)?), ("calls", uses)].map(|(p, v)| add(p, v));
    for cmd in ys(sm, "run", wf)?.map_or(vec![], |r| split_cmds(r, false)) {
        resolve(root, Path::new(""), &cmd, mk, &mut acc)?
            .iter()
            .for_each(|c| _ = add("calls", Some(c)));
    }
    let fjs: Vec<_> = acc.1.iter().filter_map(|c| args(c, "forjar")).collect();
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
        (_, _, None) if !acc.1.is_empty() && acc.1.iter().all(|c| tc(c)) => "allowlisted_setup",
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
fn find_bin(cmd: &str, bin: &str) -> Option<It> {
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
fn mk_val(t: &str, it: &mut It, r: Option<&str>) -> Res<String> {
    r.map(str::to_string)
        .or_else(|| it.next())
        .ok_or_else(|| err("Makefile", t))
}
fn mk_opt(t: &str, it: &mut It, out: &mut [Vec<String>; 2], num: &mut bool) -> Res<bool> {
    let Some(s) = t.strip_prefix('-') else {
        return Ok(false);
    };
    if let Some(l) = s.strip_prefix('-') {
        let (k, eq) = l.split_once('=').map_or((l, None), |(a, b)| (a, Some(b)));
        if !has("directory file makefile", k) {
            return Ok(false);
        }
        out[usize::from(k != "directory")].push(mk_val(t, it, eq)?);
    } else if let Some((i, c)) = s.char_indices().find(|&(_, c)| "CfIoWEjl".contains(c)) {
        let r = &s[i + 1..];
        match (c, r.is_empty()) {
            ('C' | 'f', e) => out[usize::from(c == 'f')].push(mk_val(t, it, (!e).then_some(r))?),
            ('I' | 'o' | 'W' | 'E', true) => _ = it.next(),
            ('j' | 'l', true) => *num = true,
            _ => {}
        }
    }
    Ok(true)
}
fn parse_args(cmd: &str, bin: &str) -> Res<Option<Args>> {
    let Some(mut it) = find_bin(cmd, bin) else {
        return Ok(None);
    };
    let m = "--include-dir --old-file --assume-old --what-if --new-file --assume-new --eval";
    let o =
        "-c --config -f --file -C --directory -p --profile --format --env -t --target --component";
    let vf = if bin == "make" { m } else { o };
    let (mut cf, mut ts, mut num, mut end) = ([Vec::new(), Vec::new()], Vec::new(), false, false);
    while let Some(t) = it.next() {
        match (t.is_empty(), take(&mut num) && is_ver(&t), end) {
            (true, _, _) | (_, true, _) => {}
            (_, _, false) if t == "--" => end = true,
            (_, _, false) if bin == "make" && mk_opt(&t, &mut it, &mut cf, &mut num)? => {}
            (_, _, false) if has(vf, &t) => _ = it.next(),
            (_, _, false) if has("--jobs --load-average", &t) => num = true,
            (_, _, e) if (e || !t.starts_with('-')) && !t.contains('=') => ts.push(t),
            _ => {}
        }
    }
    Ok(Some((cf, ts)))
}
fn args(cmd: &str, bin: &str) -> Option<Vec<String>> {
    parse_args(cmd, bin).ok().flatten().map(|x| x.1)
}
