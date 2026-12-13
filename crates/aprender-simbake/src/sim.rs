//! SIMBAKE S1 writer slice: sim skeleton, exact tier only (SIMBAKE-001 §4.1-4.3, D52).
use crate::{blob::sha256_hex, fcpxml::write_with, model::*};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
const S: &str = "org.paiml.sim";
const HDR: &str = "sim.crate sim_sha sim.model seed params_sha256 dt k time_scale units handedness up camera.projection shading aprender_simbake_version scene_ir_version bake_host";
const CAM: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w lens near far";
const ENT: &str = "pos.x pos.y pos.z rot.x rot.y rot.z rot.w scale.x scale.y scale.z rgba.r rgba.g rgba.b rgba.a emissive.r emissive.g emissive.b";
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
#[derive(Debug, Clone, PartialEq)]
pub struct SimProject {
    pub base: BaseProject,
    pub lanes: u32,
    pub meta: std::collections::BTreeMap<String, String>,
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
    let (b, m, e) = (&p.base, &p.meta, &p.entity);
    b.validate()?;
    let bk = b.kind == ProjectKind::Sim && b.lanes.is_empty() && b.assets.is_empty();
    req!(bk, "R12", "b");
    req!(p.lanes == 0, "D52", "lanes");
    req!(HDR.split(' ').all(|k| m.contains_key(k)), "R12", "hdr");
    for (k, v) in m {
        let ok = HDR.split(' ').any(|h| h == k) || k == "tape_sha256";
        req!(ok, "R7", k);
        check_text(k, v)?;
        req!(k == "shading" || !v.is_empty(), "R12", k);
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
    let sj: Result<serde_json::Value, _> = serde_json::from_str(&m["shading"]);
    req!(sj.is_ok_and(|v| v.is_object()), "R7", "shading");
    let fin = |v: &[f64], n| v.len() == n && v.iter().all(|x| x.is_finite());
    req!(fin(&p.camera, 10), "R-write", "cam");
    check_text("id", &e.id)?;
    check_text("look", &e.look)?;
    let kd = "sphere box cylinder plane";
    req!(kd.split(' ').any(|x| x == e.kind), "R7", "kind");
    req!(e.shading == "lambert-1" || e.shading == "unlit", "R7", "sh");
    let ok_b = |x: u8| x.is_ascii_alphanumeric() || x == b'_' || x == b'-';
    let id = !e.id.is_empty() && e.id.bytes().all(ok_b);
    let lf = e.spawn < e.despawn && u64::from(e.despawn) <= b.frames;
    req!(id && !e.look.is_empty() && lf, "R12", "ent");
    req!(fin(&e.channels, 17), "R-write", "ch");
    Ok(())
}
/// Validates and serializes an exact-tier S1 [`SimProject`] as FCPXML v1.13.
pub fn write(p: &SimProject) -> Result<String, Refusal> {
    validate(p)?;
    let (b, e) = (&p.base, &p.entity);
    let d = format!("{}/{}s", b.frames * u64::from(b.fps.den), b.fps.num);
    let sp = format!("          <spine>\n            <gap name=\"Gap\" offset=\"0s\" start=\"0s\" duration=\"{d}\"/>\n          </spine>\n");
    let mut kv = vec![];
    kv.extend(p.meta.iter().map(|(k, v)| (format!("{S}.{k}"), v.clone())));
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
    #[test]
    fn writer_fixture_and_refusals() {
        let (s, mut ch) = ("a".repeat(64), vec![0.0; 17]);
        ch[6..14].fill(1.0);
        let vs = format!("aprender-simulate|{s}|static-sphere|1|{s}|1|1|60|m|right|+y|perspective|{{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}}|0.76.1|0.76.1|x86_64-linux");
        let mut b = crate::fixture_tests::media_fixture();
        (b.kind, b.id, b.fps.num, b.frames) = (ProjectKind::Sim, "sim-skeleton".into(), 60, 60);
        (b.assets, b.lanes, b.markers, b.captions) = (vec![], vec![], vec![], Captions::None);
        let mut meta = std::collections::BTreeMap::new();
        for (k, v) in HDR.split(' ').zip(vs.split('|')) {
            _ = meta.insert(k.into(), v.into());
        }
        let p = SimProject {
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
        const F: &str = include_str!("../tests/fixtures/sim-skeleton/project.fcpxml");
        assert!(xml == F && roxmltree::Document::parse(&xml).is_ok());
        assert!(xml.find("<spine>").expect("s") < xml.find("<metadata>").expect("m"));
        assert!(roxmltree::Document::parse(&write_with(&p.base, "", &[], 0).expect("n")).is_ok());
        for row in format!("OK;seed;none\nOK;camera.projection;orthographic\nOK;tape_sha256;{s}\nR6;dt;0\nR6;time_scale;inf\nR6;k;0\nR12;sim_sha;bad\nR12;params_sha256;bad\nR12;tape_sha256;bad\nR12;seed;abc\nR12;handedness;left\nR12;up;+z\nR12;sim.crate;\nR12;sim.model;\nR12;units;\nR12;aprender_simbake_version;\nR12;scene_ir_version;\nR12;bake_host;\nR7;bogus;1\nR7;camera.projection;iso\nR7;shading;\nR7;shading;{{bad\nR7;shading;[]\nR7;shading;{{\"a\":1,}}\nR7;shading;{{\"a\":1}}x\nR7;shading;{{1:2}}\nF-16;bake_host;/home/noah/x\nR12;.id;\nR12;.id;a.b\nR12;.id;a b\nR12;.id;a\tb\nR12;.id;a\"b\nR12;.id;a=b\nR12;.id;a/b\nR12;.look;\nR7;.kind;polyline\nR7;.kind;label\nR7;.sh;pbr\nF-16;.look;/home/noah/x\nF-16;.id;/home/noah/x\nR12;.clear;\nR12;.sp;\nR12;.dp;\nR12;.med;\nD52;.ln;\nR12;.bl;\nR12;.ba;\nR-write;.cl;\nR-write;.cam;nan\nR-write;.cam;inf\nR-write;.el;\nR-write;.ch;inf").lines() {
            let mut it = row.splitn(3, ';');
            let (r, k, v, mut q) = (it.next().expect("r"), it.next().expect("k"), it.next().expect("v"), p.clone());
            match k {
                ".id" => q.entity.id = v.into(), ".look" => q.entity.look = v.into(), ".kind" => q.entity.kind = v.into(), ".sh" => q.entity.shading = v.into(), ".clear" => q.meta.clear(), ".sp" => q.entity.spawn = 60, ".dp" => q.entity.despawn = 61,
                ".med" => q.base.kind = ProjectKind::Media, ".ln" => q.lanes = 1, ".cl" => q.camera.truncate(9), ".cam" => q.camera[0] = v.parse().expect("f"), ".el" => q.entity.channels.truncate(16), ".ch" => q.entity.channels[0] = v.parse().expect("f"),
                ".bl" => q.base.lanes.push(Lane { kind: LaneKind::Video, role: String::new(), clips: vec![] }), ".ba" => q.base.assets.push(Asset { sha256: s.clone(), bytes: 1, root_id: "r".into(), rel_path: "a".into() }), _ => { q.meta.insert(k.into(), v.into()); }
            }
            if r == "OK" { assert!(roxmltree::Document::parse(&write(&q).expect(row)).is_ok()); } else { assert_eq!(write(&q).expect_err(row).rule, r); }
        }
    }
}
