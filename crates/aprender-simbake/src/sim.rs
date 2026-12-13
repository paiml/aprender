//! SIMBAKE S1 writer slice: sim skeleton, exact tier only (SIMBAKE-001 §4.1-4.3, D52).
use crate::{blob::sha256_hex, fcpxml::write_with, model::*};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use std::collections::BTreeMap;
const S: &str = "org.paiml.sim";
const HDR: &str = "sim.crate sim_sha sim.model seed params_sha256 dt k time_scale units handedness up camera.projection shading aprender_simbake_version scene_ir_version bake_host";
const CAM: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w lens near far";
const ENT: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w scale.x scale.y scale.z rgba.r rgba.g rgba.b rgba.a emissive.r emissive.g emissive.b";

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
    #[test]
    fn writer_fixture_and_refusals() {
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
        let mut p = SimProject {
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
        };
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
}
