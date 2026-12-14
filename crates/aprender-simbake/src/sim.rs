//! SIMBAKE S1 writer slice: sim skeleton, exact tier only (SIMBAKE-001 §4.1-4.3, D52).
use crate::{
    blob::sha256_hex,
    fcpxml::{read_with, write_with, Keys},
    model::*,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use std::collections::{BTreeMap, BTreeSet};
const S: &str = "org.paiml.sim";
/// Default R11 byte size cap for exact-tier sim `.fcpxml` files (4 MiB, set by S3 measurement).
pub const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;
const HDR: &str = "sim.crate sim_sha sim.model seed params_sha256 dt k time_scale units handedness up camera.projection shading aprender_simbake_version scene_ir_version bake_host";
pub(crate) const CAM: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w lens near far";
pub(crate) const ENT: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w scale.x scale.y scale.z rgba.r rgba.g rgba.b rgba.a emissive.r emissive.g emissive.b";

/// Serialization options for exact-tier sim FCPXML output (S3 / R11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
    pub max_bytes: usize,
    pub allow_const: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            allow_const: true,
        }
    }
}

/// SB-5 (lane/overflow partition) and SB-6 (byte cap) facts for a sim `.fcpxml` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct S3Facts {
    pub entities: usize,
    pub in_lanes: usize,
    pub in_overflow: usize,
    pub in_both: usize,
    pub file_bytes: usize,
    pub cap_bytes: usize,
}

impl S3Facts {
    /// SB-5: `in_both == 0` and `in_lanes + in_overflow == entities`.
    pub fn sb5_ok(&self) -> bool {
        self.in_both == 0 && self.in_lanes + self.in_overflow == self.entities
    }

    /// SB-6: `file_bytes <= cap_bytes`.
    pub fn sb6_ok(&self) -> bool {
        self.file_bytes <= self.cap_bytes
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum StateTrack {
    Numeric(Vec<f64>),
    Text(Vec<String>),
}

/// Static entity in an exact-tier S1 simulation project.
#[derive(Debug, Clone, PartialEq)]
pub struct SimEntity {
    pub id: String,
    pub kind: String,
    pub look: String,
    pub shading: String,
    pub spawn: u32,
    pub despawn: u32,
    pub channels: Vec<Vec<f64>>,
    pub pts: Option<Vec<Vec<[f64; 3]>>>,
    pub text: Option<Vec<String>>,
    pub state: BTreeMap<String, StateTrack>,
}

/// Exact-tier S1 simulation project (`lanes == 0`, one static entity).
#[derive(Debug, Clone, PartialEq)]
pub struct SimProject {
    pub base: BaseProject,
    pub lanes: u32,
    pub meta: BTreeMap<String, String>,
    pub camera: Vec<Vec<f64>>,
    pub entities: Vec<SimEntity>,
}
impl SimProject {
    /// Normative `OPSD1` bake digest (SIMBAKE-001 §8.4).
    ///
    /// # Errors
    /// Returns [`Refusal`] if validation fails or `frames` exceeds `u32`.
    pub fn bake_digest(&self) -> Result<String, Refusal> {
        crate::digest::bake_digest(self)
    }
}
macro_rules! req {
    ($ok:expr, $r:expr, $m:expr) => {
        if !$ok {
            return refuse($r, $m);
        }
    };
}

/// Validates base fields, `lanes == 0` (D52), header keys, and channels.
pub fn validate(p: &SimProject) -> Result<(), Refusal> {
    p.base.validate()?;
    req!(p.base.kind == ProjectKind::Sim, "R12", "kind");
    req!(p.lanes == 0, "D52", "lanes");
    let m = &p.meta;
    req!(HDR.split(' ').all(|k| m.contains_key(k)), "R12", "hdr");
    for (k, v) in m {
        let ok = HDR.split(' ').any(|h| h == k) || k == "tape_sha256";
        req!(ok, "R7", k);
        check_text(k, v)?;
    }
    let pos = |t: &str| m[t].parse::<f64>().is_ok_and(|v| v.is_finite() && v > 0.0);
    let kt = m["k"].parse::<u32>().is_ok_and(|k| k > 0);
    req!(pos("dt") && pos("time_scale") && kt, "R6", "dt/k");
    let tp = m.get("tape_sha256").is_none_or(|s| is_sha256_hex(s));
    let sd = m["seed"] == "none" || m["seed"].parse::<u64>().is_ok();
    let sh = is_sha256_hex(&m["sim_sha"]) && is_sha256_hex(&m["params_sha256"]);
    let ax = m["handedness"] == "right" && m["up"] == "+y";
    req!(tp && sd && sh && ax, "R12", "hdr");
    let pr = &m["camera.projection"];
    req!(pr == "perspective" || pr == "orthographic", "R7", "proj");
    let frames = u32::try_from(p.base.frames).map_err(|_| r12("frames"))? as usize;
    let cam_ok = p.camera.len() == 10 && p.camera.iter().all(|c| fin_n(c, frames));
    req!(cam_ok, "R-write", "cam");
    req!(!p.entities.is_empty(), "R12", "entities");
    let mut seen = BTreeSet::new();
    for e in &p.entities {
        val_ent(e, p.base.frames, &mut seen)?;
    }
    Ok(())
}
fn fin_n(v: &[f64], n: usize) -> bool {
    v.len() == n && v.iter().all(|x| x.is_finite())
}
fn check_strs(v: &[String], life: usize, f: &str) -> Result<(), Refusal> {
    req!(v.len() == life, "R12", f);
    v.iter().try_for_each(|s| check_text(f, s))
}
fn val_ent<'a>(e: &'a SimEntity, frames: u64, seen: &mut BTreeSet<&'a str>) -> Result<(), Refusal> {
    check_text("id", &e.id)?;
    check_text("look", &e.look)?;
    let ks = "sphere box cylinder plane polyline label";
    req!(ks.split(' ').any(|x| x == e.kind), "R7", "kind");
    req!(e.shading == "lambert-1" || e.shading == "unlit", "R7", "sh");
    let lf = e.spawn < e.despawn && u64::from(e.despawn) <= frames;
    let id_ok = !e.id.is_empty() && !e.id.contains(['.', ',']) && seen.insert(&e.id);
    req!(id_ok && lf, "R12", "ent");
    let life = (e.despawn - e.spawn) as usize;
    let ch_ok = e.channels.len() == 17 && e.channels.iter().all(|c| fin_n(c, life));
    req!(ch_ok, "R-write", "ch");
    req!(e.pts.is_some() == (e.kind == "polyline"), "R7", "opt");
    req!(e.text.is_some() == (e.kind == "label"), "R7", "opt");
    if let Some(pts) = &e.pts {
        req!(pts.len() == life, "R12", "pts");
        let f_ok = pts.iter().flatten().flatten().all(|c| c.is_finite());
        req!(f_ok, "R-write", "pts");
    }
    if let Some(txt) = &e.text {
        check_strs(txt, life, "text")?;
    }
    let is_sk = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
    for (sk, st) in &e.state {
        req!(!sk.is_empty() && sk.bytes().all(is_sk), "R7", sk);
        match st {
            StateTrack::Numeric(v) => req!(fin_n(v, life), "R-write", sk),
            StateTrack::Text(v) => check_strs(v, life, sk)?,
        }
    }
    Ok(())
}

/// Validates and serializes an exact-tier S1 [`SimProject`] as FCPXML v1.13 under [`DEFAULT_MAX_BYTES`].
pub fn write(p: &SimProject) -> Result<String, Refusal> {
    write_with_options(p, WriteOptions::default())
}

/// Validates and serializes an exact-tier [`SimProject`] with configurable R11 cap and `const-f64` mode.
pub fn write_with_options(p: &SimProject, opts: WriteOptions) -> Result<String, Refusal> {
    validate(p)?;
    let b = &p.base;
    let d = format!("{}/{}s", b.frames * u64::from(b.fps.den), b.fps.num);
    let sp = format!("          <spine>\n            <gap name=\"Gap\" offset=\"0s\" start=\"0s\" duration=\"{d}\"/>\n          </spine>\n");
    let mut kv = vec![];
    kv.extend(p.meta.iter().map(|(k, v)| (format!("{S}.{k}"), v.clone())));
    let mut ovf: Vec<_> = p.entities.iter().collect();
    ovf.sort_by_key(|e| (e.spawn, &e.id));
    let ovf_ids: Vec<_> = ovf.iter().map(|e| e.id.as_str()).collect();
    kv.push((format!("{S}.lanes"), "0".into()));
    kv.push((format!("{S}.lane_overflow"), ovf_ids.join(",")));
    push_ch(
        &mut kv,
        &format!("{S}.camera"),
        CAM,
        &p.camera,
        opts.allow_const,
    );
    for e in &p.entities {
        let ep = format!("{S}.e.{}", e.id);
        kv.push((format!("{ep}.kind"), e.kind.clone()));
        kv.push((format!("{ep}.look"), e.look.clone()));
        kv.push((format!("{ep}.shading"), e.shading.clone()));
        kv.push((format!("{ep}.spawn"), e.spawn.to_string()));
        kv.push((format!("{ep}.despawn"), e.despawn.to_string()));
        push_ch(&mut kv, &ep, ENT, &e.channels, opts.allow_const);
        if let Some(pts) = &e.pts {
            let mut raw = vec![];
            for fp in pts {
                let n = u32::try_from(fp.len()).map_err(|_| r12("pts"))?;
                raw.extend_from_slice(&n.to_le_bytes());
                fp.iter()
                    .flatten()
                    .for_each(|c| raw.extend_from_slice(&c.to_le_bytes()));
            }
            kv.push((format!("{ep}.pts"), B64.encode(&raw)));
            kv.push((format!("{ep}.pts.sha256"), sha256_hex(&raw)));
        }
        e.text
            .iter()
            .for_each(|t| push_strs(&mut kv, &format!("{ep}.text"), t));
        for (sk, st) in &e.state {
            let k = format!("{ep}.state.{sk}");
            match st {
                StateTrack::Numeric(v) => push_one(&mut kv, &k, v, opts.allow_const),
                StateTrack::Text(v) => push_strs(&mut kv, &k, v),
            }
        }
    }
    let xml = write_with(b, &sp, &kv, 100)?;
    req!(
        xml.len() <= opts.max_bytes,
        "R11",
        format!("over_cap: {} > {}", xml.len(), opts.max_bytes)
    );
    Ok(xml)
}

/// Parses and validates an exact-tier S1 FCPXML v1.13 document under [`DEFAULT_MAX_BYTES`].
pub fn parse_sim_fcpxml(xml: &str) -> Result<SimProject, Refusal> {
    parse_sim_fcpxml_with_max_bytes(xml, DEFAULT_MAX_BYTES)
}

/// Parses and validates an exact-tier FCPXML v1.13 document, refusing inputs exceeding `max_bytes` (R11 / SB-6).
pub fn parse_sim_fcpxml_with_max_bytes(xml: &str, max_bytes: usize) -> Result<SimProject, Refusal> {
    req!(
        xml.len() <= max_bytes,
        "R11",
        format!("over_cap: {} > {max_bytes}", xml.len())
    );
    let p = read_with(xml, |doc, k, b| {
        check_dtd(doc, b)?;
        let lanes: u32 = k.num(&format!("{S}.lanes"))?;
        req!(lanes == 0, "D52", "lanes");
        let ovf = k.take(&format!("{S}.lane_overflow"))?;
        let ids: Vec<String> = ovf.split(',').map(str::to_string).collect();
        let uniq: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
        let ovf_ok = !ovf.is_empty() && ids.iter().all(|s| !s.is_empty());
        req!(ovf_ok && uniq.len() == ids.len(), "R12", "entity");
        let mut meta = BTreeMap::new();
        for key in HDR.split(' ') {
            meta.insert(key.into(), k.take(&format!("{S}.{key}"))?);
        }
        if let Some(t) = k.0.remove(&format!("{S}.tape_sha256")) {
            meta.insert("tape_sha256".into(), t);
        }
        let frames = u32::try_from(b.frames)
            .ok()
            .filter(|&f| f <= 1_000_000)
            .ok_or_else(|| r12("frames"))?;
        let camera = read_ch(k, &format!("{S}.camera"), CAM, frames as usize)?;
        let mut entities = Vec::with_capacity(ids.len());
        for id in ids {
            let ep = format!("{S}.e.{id}");
            let spawn: u32 = k.num(&format!("{ep}.spawn"))?;
            let despawn: u32 = k.num(&format!("{ep}.despawn"))?;
            req!(spawn < despawn && despawn <= frames, "R12", "life");
            let life = (despawn - spawn) as usize;
            let kind = k.take(&format!("{ep}.kind"))?;
            let pts = (kind == "polyline")
                .then(|| read_pts(k, &ep, life))
                .transpose()?;
            let text = (kind == "label")
                .then(|| read_txt(k, &format!("{ep}.text")))
                .transpose()?;
            entities.push(SimEntity {
                id,
                kind,
                look: k.take(&format!("{ep}.look"))?,
                shading: k.take(&format!("{ep}.shading"))?,
                spawn,
                despawn,
                channels: read_ch(k, &ep, ENT, life)?,
                pts,
                text,
                state: read_state(k, &ep, life)?,
            });
        }
        Ok(SimProject {
            base: b.clone(),
            lanes,
            meta,
            camera,
            entities,
        })
    })?;
    validate(&p)?;
    Ok(p)
}

/// Validates SB-5 (`lanes == 0` partition) and SB-6 (`file_bytes <= cap_bytes`) and returns measured facts.
pub fn verify_s3_facts(xml: &str, cap_bytes: usize) -> Result<S3Facts, Refusal> {
    let p = parse_sim_fcpxml_with_max_bytes(xml, cap_bytes)?;
    Ok(S3Facts {
        entities: p.entities.len(),
        in_lanes: 0,
        in_overflow: p.entities.len(),
        in_both: 0,
        file_bytes: xml.len(),
        cap_bytes,
    })
}
fn r12(d: impl std::fmt::Display) -> Refusal {
    Refusal {
        rule: "R12",
        detail: d.to_string(),
    }
}
fn check_dtd(doc: &roxmltree::Document<'_>, b: &BaseProject) -> Result<(), Refusal> {
    let bad_md = doc
        .descendants()
        .filter(|n| n.has_tag_name("md"))
        .any(|n| !n.parent().is_some_and(|p| p.has_tag_name("metadata")));
    req!(!bad_md, "R12", "md placement");
    let no_kf = !doc.descendants().any(|n| n.has_tag_name("keyframe"));
    req!(no_kf, "D52", "keyframe");
    let seq = doc
        .descendants()
        .find(|n| n.has_tag_name("sequence"))
        .ok_or_else(|| r12("seq"))?;
    let dur = format!("{}/{}s", b.frames * u64::from(b.fps.den), b.fps.num);
    let ok_sd = seq.attribute("duration") == Some(dur.as_str());
    req!(ok_sd, "F-8a", "seq dur");
    let mut kids = seq.children().filter(|n| n.is_element());
    let ok_d = kids
        .by_ref()
        .map(|n| n.tag_name().name())
        .eq(["spine", "metadata"]);
    req!(ok_d, "R12", "dtd");
    let sp = seq.first_element_child().ok_or_else(|| r12("spine"))?;
    let mut sk = sp.children().filter(|n| n.is_element());
    let gap = sk
        .next()
        .filter(|n| n.has_tag_name("gap"))
        .ok_or_else(|| r12("gap"))?;
    req!(sk.next().is_none(), "D52", "lanes");
    let no_l = !gap
        .children()
        .any(|n| n.is_element() && !n.has_tag_name("marker"));
    req!(no_l, "D52", "lanes");
    let ok_gd = gap.attribute("duration") == Some(dur.as_str());
    req!(ok_gd, "F-8a", "gap dur");
    Ok(())
}
fn take2(k: &mut Keys, key: &str) -> Result<(String, String), Refusal> {
    Ok((k.take(key)?, k.take(&format!("{key}.sha256"))?))
}
pub(crate) fn is_b64_md(n: roxmltree::Node<'_, '_>) -> bool {
    let k = n.attribute("key").unwrap_or("");
    let v = n.attribute("value").unwrap_or("");
    let (s, c) = match (k.starts_with("org.paiml.sim."), v.split_once(':')) {
        (true, Some(("const-f64", x))) => (x, 1),
        (true, Some(("b64le-f64", x))) => (x, 2),
        (true, _) if k.ends_with(".pts") => (v, 0),
        _ => return false,
    };
    let l = B64.decode(s).map_or(0, |r| r.len());
    !s.is_empty() && s.len() % 4 == 0 && l > 0 && [true, s.len() == 12 && l == 8, l % 8 == 0][c]
}
fn dec_ch(raw: &str, sha: &str, len: usize) -> Result<Vec<f64>, Refusal> {
    let (p, b) = raw.split_once(':').ok_or_else(|| r12("tier"))?;
    req!(p == "const-f64" || p == "b64le-f64", "R12", "tier");
    let (c, bytes) = (p == "const-f64", B64.decode(b).map_err(r12)?);
    req!(sha256_hex(&bytes) == sha, "R12", "sha");
    let want = if c {
        8
    } else {
        len.checked_mul(8).ok_or_else(|| r12("len"))?
    };
    req!(bytes.len() == want, "R12", "len");
    let mut vals = Vec::with_capacity(bytes.len() / 8);
    for ch in bytes.chunks_exact(8) {
        let v = f64::from_le_bytes(ch.try_into().expect("8"));
        req!(v.is_finite(), "R-write", "nan");
        vals.push(v);
    }
    if !c {
        return Ok(vals);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| r12("oom"))?;
    out.resize(len, vals[0]);
    Ok(out)
}
fn read_ch(k: &mut Keys, pfx: &str, names: &str, len: usize) -> Result<Vec<Vec<f64>>, Refusal> {
    let mut out = Vec::new();
    for n in names.split(' ') {
        let (v, s) = take2(k, &format!("{pfx}.{n}"))?;
        out.push(dec_ch(&v, &s, len)?);
    }
    Ok(out)
}
fn read_pts(k: &mut Keys, ep: &str, life: usize) -> Result<Vec<Vec<[f64; 3]>>, Refusal> {
    let (v, s) = take2(k, &format!("{ep}.pts"))?;
    let raw = B64.decode(v).map_err(r12)?;
    req!(sha256_hex(&raw) == s, "R12", "sha");
    let mut out = Vec::new();
    out.try_reserve_exact(life).map_err(|_| r12("oom"))?;
    let mut o = 0usize;
    for _ in 0..life {
        let b4 = raw.get(o..o + 4).ok_or_else(|| r12("pts"))?;
        let n = u32::from_le_bytes(b4.try_into().expect("4")) as usize;
        let bytes_n = n.checked_mul(24).ok_or_else(|| r12("pts"))?;
        let end = o
            .checked_add(4)
            .and_then(|x| x.checked_add(bytes_n))
            .ok_or_else(|| r12("pts"))?;
        let sl = raw.get(o + 4..end).ok_or_else(|| r12("pts"))?;
        let mut pts = Vec::with_capacity(n);
        for c in sl.chunks_exact(24) {
            let f = |i| f64::from_le_bytes(c[i..i + 8].try_into().expect("8"));
            let p = [f(0), f(8), f(16)];
            req!(p.iter().all(|x| x.is_finite()), "R-write", "pts");
            pts.push(p);
        }
        out.push(pts);
        o = end;
    }
    req!(o == raw.len(), "R12", "pts");
    Ok(out)
}
fn read_state(k: &mut Keys, ep: &str, len: usize) -> Result<BTreeMap<String, StateTrack>, Refusal> {
    let (pfx, mut out) = (format!("{ep}.state."), BTreeMap::new());
    let keys: Vec<_> = k.0.keys().cloned().collect();
    for key in keys {
        if let Some(sk) = key.strip_prefix(&pfx).filter(|x| !x.contains('.')) {
            let (r, s) = take2(k, &key)?;
            let tr = if r.starts_with('[') {
                StateTrack::Text(dec_txt(&r, &s)?)
            } else {
                StateTrack::Numeric(dec_ch(&r, &s, len)?)
            };
            out.insert(sk.into(), tr);
        }
    }
    Ok(out)
}
fn read_txt(k: &mut Keys, key: &str) -> Result<Vec<String>, Refusal> {
    let (r, s) = take2(k, key)?;
    dec_txt(&r, &s)
}
fn dec_txt(raw: &str, sha: &str) -> Result<Vec<String>, Refusal> {
    req!(sha256_hex(raw.as_bytes()) == sha, "R12", "sha");
    serde_json::from_str(raw).map_err(|_| r12("json"))
}
fn push_one(kv: &mut Vec<(String, String)>, key: &str, vals: &[f64], allow_const: bool) {
    let c =
        allow_const && !vals.is_empty() && vals.iter().all(|v| v.to_bits() == vals[0].to_bits());
    let raw: Vec<u8> = if c {
        vals[0].to_le_bytes().into()
    } else {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let tag = if c { "const-f64:" } else { "b64le-f64:" };
    kv.push((key.into(), format!("{tag}{}", B64.encode(&raw))));
    kv.push((format!("{key}.sha256"), sha256_hex(&raw)));
}
fn push_ch(
    kv: &mut Vec<(String, String)>,
    pfx: &str,
    names: &str,
    chs: &[Vec<f64>],
    allow_const: bool,
) {
    for (n, v) in names.split(' ').zip(chs) {
        push_one(kv, &format!("{pfx}.{n}"), v, allow_const);
    }
}
fn push_strs(kv: &mut Vec<(String, String)>, key: &str, items: &[String]) {
    let enc = serde_json::to_string(items).expect("json");
    kv.push((format!("{key}.sha256"), sha256_hex(enc.as_bytes())));
    kv.push((key.into(), enc));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly_project() -> SimProject {
        let sha = "a".repeat(64);
        let meta: BTreeMap<String, String> = [
            ("sim.crate", "aprender-simbake-test"),
            ("sim_sha", &sha),
            ("sim.model", "b64-plus-slash"),
            ("seed", "1"),
            ("params_sha256", &sha),
            ("dt", "1"),
            ("k", "1"),
            ("time_scale", "24"),
            ("units", "m"),
            ("handedness", "right"),
            ("up", "+y"),
            ("camera.projection", "perspective"),
            ("shading", "{\"model\":\"lambert-1\"}"),
            ("aprender_simbake_version", "0.76.1"),
            ("scene_ir_version", "0.76.1"),
            ("bake_host", "x86_64-linux"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        let mut cam = vec![vec![0.0; 2]; 10];
        cam[7].fill(45.0);
        cam[8].fill(0.1);
        cam[9].fill(100.0);
        // Bytes [0xFB, 0xF0, 0x00] encode to "+/AA" in base64: the exact trigger for the
        // absolute-path check unless is_b64_md admits canonical b64le-f64: and .pts payloads.
        let mut ch = vec![vec![0.0; 2]; 17];
        ch[0] = vec![
            f64::from_bits(0x3FF0_0000_0000_F0FB),
            f64::from_bits(0x3FF0_0000_0000_F0FC),
        ];
        ch[6].fill(1.0);
        let pts = vec![
            vec![[f64::from_bits(0x3FF0_0000_F0FB_0000), 0.0, 0.0]],
            vec![[1.0, 0.0, 0.0]],
        ];
        SimProject {
            base: BaseProject {
                kind: ProjectKind::Sim,
                id: "plus-slash-b64".into(),
                fps: Rational { num: 24, den: 1 },
                frames: 2,
                assets: vec![],
                lanes: vec![],
                markers: vec![],
                captions: Captions::None,
            },
            lanes: 0,
            meta,
            camera: cam,
            entities: vec![SimEntity {
                id: "poly".into(),
                kind: "polyline".into(),
                look: "polyline".into(),
                shading: "unlit".into(),
                spawn: 0,
                despawn: 2,
                channels: ch,
                pts: Some(pts),
                text: None,
                state: BTreeMap::new(),
            }],
        }
    }

    #[test]
    fn b64_md_with_plus_slash_is_not_refused_as_absolute_path() {
        let xml = write(&poly_project()).expect("write");
        assert!(xml.contains("value=\"b64le-f64:+/"));
        // Exempted: the base reader gets past F-16 and refuses on R7 instead.
        let err = crate::fcpxml::read(&xml).expect_err("base reader");
        assert_eq!(err.rule, "R7");
        // The exemption admits only canonical payloads: a rooted path stays refused.
        let bad = xml.replacen(
            "org.paiml.sim.e.poly.pts\" value=\"",
            "org.paiml.sim.e.poly.pts\" value=\"/etc/passwd\" data-old=\"",
            1,
        );
        let err = crate::fcpxml::read(&bad).expect_err("rooted path");
        assert_eq!(err.rule, "F-16");
    }
}
