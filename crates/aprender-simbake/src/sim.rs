//! SIMBAKE S1 writer slice: sim skeleton, exact tier only (SIMBAKE-001 §4.1-4.3, D52).
use crate::{
    blob::sha256_hex,
    fcpxml::{read_with, write_with, Keys},
    model::*,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use std::collections::BTreeMap;
const S: &str = "org.paiml.sim";
const HDR: &str = "sim.crate sim_sha sim.model seed params_sha256 dt k time_scale units handedness up camera.projection shading aprender_simbake_version scene_ir_version bake_host";
pub(crate) const CAM: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w lens near far";
pub(crate) const ENT: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w scale.x scale.y scale.z rgba.r rgba.g rgba.b rgba.a emissive.r emissive.g emissive.b";

/// Static entity in an exact-tier S1 simulation project.
#[derive(Debug, Clone, PartialEq)]
pub struct SimEntity {
    pub id: String,
    pub kind: String,
    pub look: String,
    pub shading: String,
    pub spawn: u32,
    pub despawn: u32,
    pub channels: Vec<f64>,
}

/// Exact-tier S1 simulation project (`lanes == 0`, one static entity).
#[derive(Debug, Clone, PartialEq)]
pub struct SimProject {
    pub base: BaseProject,
    pub lanes: u32,
    pub meta: BTreeMap<String, String>,
    pub camera: Vec<f64>,
    pub entity: SimEntity,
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
    let fin = |v: &[f64], n| v.len() == n && v.iter().all(|x| x.is_finite());
    req!(fin(&p.camera, 10), "R-write", "cam");
    let e = &p.entity;
    check_text("id", &e.id)?;
    check_text("look", &e.look)?;
    let kd = "sphere box cylinder plane polyline label";
    req!(kd.split(' ').any(|x| x == e.kind), "R7", "kind");
    req!(e.shading == "lambert-1" || e.shading == "unlit", "R7", "sh");
    let lf = e.spawn < e.despawn && u64::from(e.despawn) <= p.base.frames;
    let id = !e.id.is_empty() && !e.id.contains(['.', ',']);
    req!(id && lf, "R12", "ent");
    req!(fin(&e.channels, 17), "R-write", "ch");
    Ok(())
}

/// Validates and serializes an exact-tier S1 [`SimProject`] as FCPXML v1.13.
pub fn write(p: &SimProject) -> Result<String, Refusal> {
    validate(p)?;
    let b = &p.base;
    let d = format!("{}/{}s", b.frames * u64::from(b.fps.den), b.fps.num);
    let sp = format!("          <spine>\n            <gap name=\"Gap\" offset=\"0s\" start=\"0s\" duration=\"{d}\"/>\n          </spine>\n");
    let mut kv = vec![];
    kv.extend(p.meta.iter().map(|(k, v)| (format!("{S}.{k}"), v.clone())));
    let e = &p.entity;
    kv.push((format!("{S}.lanes"), "0".into()));
    kv.push((format!("{S}.lane_overflow"), e.id.clone()));
    push_ch(&mut kv, &format!("{S}.camera"), CAM, &p.camera);
    let ep = format!("{S}.e.{}", e.id);
    kv.push((format!("{ep}.kind"), e.kind.clone()));
    kv.push((format!("{ep}.look"), e.look.clone()));
    kv.push((format!("{ep}.shading"), e.shading.clone()));
    kv.push((format!("{ep}.spawn"), e.spawn.to_string()));
    kv.push((format!("{ep}.despawn"), e.despawn.to_string()));
    push_ch(&mut kv, &ep, ENT, &e.channels);
    write_with(b, &sp, &kv, 100)
}

/// Parses and validates an exact-tier S1 FCPXML v1.13 document.
pub fn parse_sim_fcpxml(xml: &str) -> Result<SimProject, Refusal> {
    let p = read_with(xml, |doc, k, b| {
        check_dtd(doc, b)?;
        let lanes: u32 = k.num(&format!("{S}.lanes"))?;
        req!(lanes == 0, "D52", "lanes");
        let ovf = k.take(&format!("{S}.lane_overflow"))?;
        req!(!ovf.is_empty() && !ovf.contains(','), "R12", "entity");
        let mut meta = BTreeMap::new();
        for key in HDR.split(' ') {
            meta.insert(key.into(), k.take(&format!("{S}.{key}"))?);
        }
        if let Some(t) = k.0.remove(&format!("{S}.tape_sha256")) {
            meta.insert("tape_sha256".into(), t);
        }
        let camera = read_ch(k, &format!("{S}.camera"), CAM)?;
        let ep = format!("{S}.e.{ovf}");
        let entity = SimEntity {
            id: ovf,
            kind: k.take(&format!("{ep}.kind"))?,
            look: k.take(&format!("{ep}.look"))?,
            shading: k.take(&format!("{ep}.shading"))?,
            spawn: k.num(&format!("{ep}.spawn"))?,
            despawn: k.num(&format!("{ep}.despawn"))?,
            channels: read_ch(k, &ep, ENT)?,
        };
        Ok(SimProject {
            base: b.clone(),
            lanes,
            meta,
            camera,
            entity,
        })
    })?;
    validate(&p)?;
    Ok(p)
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
fn dec_ch(raw: &str, sha: &str) -> Result<f64, Refusal> {
    let b64 = raw.strip_prefix("const-f64:").ok_or_else(|| r12("tier"))?;
    let bytes = B64.decode(b64).map_err(r12)?;
    req!(sha256_hex(&bytes) == sha, "R12", "sha");
    let arr: [u8; 8] = bytes.try_into().map_err(|_| r12("len"))?;
    let v = f64::from_le_bytes(arr);
    req!(v.is_finite(), "R-write", "nan");
    Ok(v)
}
fn read_ch(k: &mut Keys, pfx: &str, names: &str) -> Result<Vec<f64>, Refusal> {
    names
        .split(' ')
        .map(|n| {
            let v = k.take(&format!("{pfx}.{n}"))?;
            let s = k.take(&format!("{pfx}.{n}.sha256"))?;
            dec_ch(&v, &s)
        })
        .collect()
}
fn push_ch(kv: &mut Vec<(String, String)>, pfx: &str, names: &str, chs: &[f64]) {
    for (n, v) in names.split(' ').zip(chs) {
        let b = v.to_le_bytes();
        kv.push((format!("{pfx}.{n}"), format!("const-f64:{}", B64.encode(b))));
        kv.push((format!("{pfx}.{n}.sha256"), sha256_hex(&b)));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const FIX: &str = include_str!("../tests/fixtures/sim-skeleton/project.fcpxml");
    fn sample_sim() -> SimProject {
        let (s, mut ch) = ("a".repeat(64), vec![0.0; 17]);
        ch[6..14].fill(1.0);
        let vs = format!("aprender-simulate|{s}|static-sphere|1|{s}|1|1|60|m|right|+y|perspective|{{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}}|0.76.1|0.76.1|x86_64-linux");
        let mut b = crate::fixture_tests::media_fixture();
        (b.kind, b.id, b.fps.num, b.frames) = (ProjectKind::Sim, "sim-skeleton".into(), 60, 60);
        (b.assets, b.lanes, b.markers, b.captions) = (vec![], vec![], vec![], Captions::None);
        let mut meta = BTreeMap::new();
        HDR.split(' ').zip(vs.split('|')).for_each(|(k, v)| {
            meta.insert(k.into(), v.into());
        });
        SimProject {
            base: b,
            lanes: 0,
            meta,
            camera: vec![0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 45.0, 0.25, 100.0],
            entity: SimEntity {
                id: "body".into(),
                kind: "sphere".into(),
                look: "sphere".into(),
                shading: "lambert-1".into(),
                spawn: 0,
                despawn: 60,
                channels: ch,
            },
        }
    }
    #[test]
    fn writer_fixture_and_refusals() {
        let mut p = sample_sim();
        let xml = write(&p).expect("ok");
        assert_eq!(xml, FIX);
        assert!(xml.find("<spine>").expect("sp") < xml.find("<metadata>").expect("md"));
        p.camera[0] = f64::NAN;
        assert_eq!(write(&p).expect_err("nan").rule, "R-write");
        p.meta.insert("bogus".into(), "1".into());
        assert_eq!(write(&p).expect_err("r7").rule, "R7");
        p.lanes = 1;
        assert_eq!(write(&p).expect_err("d52").rule, "D52");
    }
    #[test]
    fn reader_round_trip_f8a_and_refusals() {
        let parsed = parse_sim_fcpxml(FIX).expect("parse fixture");
        assert_eq!(parsed, sample_sim());
        assert_eq!(write(&parsed).expect("rewrite"), FIX);
        let mut pt = sample_sim();
        pt.meta.insert("tape_sha256".into(), "b".repeat(64));
        let xt = write(&pt).expect("write tape");
        assert_eq!(parse_sim_fcpxml(&xt).expect("read tape"), pt);
        let z0_sha = "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc";
        let rep = |bytes: &[u8]| {
            let v = format!("const-f64:{}", B64.encode(bytes));
            FIX.replacen("const-f64:AAAAAAAAAAA=", &v, 1)
                .replacen(z0_sha, &sha256_hex(bytes), 1)
        };
        let err = |x: &str| parse_sim_fcpxml(x).expect_err(x).rule;
        for (a, b, rule) in [
            ("lanes\" value=\"0", "lanes\" value=\"1", "D52"),
            ("lanes\" value=\"0", "lanes\" value=\"x", "R12"),
            ("</spine>", "<clip/></spine>", "D52"),
            ("</spine>", "<gap/></spine>", "D52"),
            ("</spine>", "<keyframe time=\"0s\"/></spine>", "D52"),
            ("</metadata>", "<keyframe time=\"0s\"/></metadata>", "D52"),
            ("<gap ", "<gap><keyframe time=\"0s\"/></gap><bad ", "D52"),
            ("<gap ", "<gap><clip/></gap><bad ", "D52"),
            ("</spine>", "<md key=\"k\" value=\"1\"/></spine>", "R12"),
            ("0s\" duration=\"60/60s", "0s\" duration=\"30/60s", "F-8a"),
            ("r1\" duration=\"60/60s", "r1\" duration=\"30/60s", "F-8a"),
            ("<gap", "<notgap", "R12"),
            ("spawn\" value=\"0", "spawn\" value=\"x", "R12"),
            ("despawn\" value=\"60", "despawn\" value=\"x", "R12"),
            ("const-f64:", "b64le-f64:", "R12"),
            ("a7ca1349", "00000000", "R12"),
            ("\"body\"", "\"\"", "R12"),
            ("\"body\"", "\"body,body\"", "R12"),
            (
                "</metadata>",
                "<md key=\"org.paiml.sim.z\" value=\"1\"/></metadata>",
                "R7",
            ),
            ("sequence", "badseq", "R12"),
            ("spine", "bad", "R12"),
        ] {
            assert_eq!(err(&FIX.replace(a, b)), rule);
        }
        for (xml, rule) in [
            (rep(&[0_u8; 4]), "R12"),
            (rep(&f64::NAN.to_le_bytes()), "R-write"),
            ("<fcpxml".into(), "R12"),
        ] {
            assert_eq!(err(&xml), rule);
        }
    }
}
