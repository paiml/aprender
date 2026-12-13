//! SIMBAKE S1: sim skeleton, exact tier only (SIMBAKE-001 §4.1-4.3, D52).

use std::collections::BTreeMap;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};

use crate::{
    blob::sha256_hex,
    fcpxml::{read_with, write_with, Keys},
    model::{check_text, is_sha256_hex, refuse, BaseProject, ProjectKind, Refusal},
};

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
    pub meta: BTreeMap<String, String>,
    pub camera: Vec<f64>,
    pub entities: Vec<SimEntity>,
}

fn r12(e: impl std::fmt::Display) -> Refusal {
    Refusal {
        rule: "R12",
        detail: e.to_string(),
    }
}
fn req(ok: bool, r: &'static str, m: &str) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        refuse(r, m)
    }
}
fn dur(b: &BaseProject) -> String {
    format!("{}/{}s", b.frames * u64::from(b.fps.den), b.fps.num)
}

fn dec(raw: &str, sha: &str) -> Result<f64, Refusal> {
    let b64 = raw.strip_prefix("const-f64:").ok_or_else(|| r12("ch"))?;
    let bytes = B64.decode(b64).map_err(r12)?;
    req(sha256_hex(&bytes) == sha && bytes.len() == 8, "R12", "ch")?;
    let v = f64::from_le_bytes(bytes.try_into().expect("8B"));
    req(v.is_finite(), "R-write", "nan")?;
    Ok(v)
}

fn validate_meta(m: &BTreeMap<String, String>) -> Result<(), Refusal> {
    for k in HDR.split(' ') {
        req(m.contains_key(k), "R12", k)?;
    }
    for (k, v) in m {
        let ok = HDR.split(' ').any(|h| h == k) || k == "tape_sha256";
        req(ok, "R7", k)?;
        check_text(k, v)?;
    }
    let (dt, ts): (f64, f64) = (
        m["dt"].parse().map_err(r12)?,
        m["time_scale"].parse().map_err(r12)?,
    );
    let k: u32 = m["k"].parse().map_err(r12)?;
    req(
        dt.is_finite() && dt > 0.0 && ts.is_finite() && ts > 0.0 && k > 0,
        "R6",
        "dt/k",
    )?;
    req(
        m["seed"] == "none" || m["seed"].parse::<u64>().is_ok(),
        "R12",
        "seed",
    )?;
    let tp = m.get("tape_sha256").is_none_or(|s| is_sha256_hex(s));
    req(
        is_sha256_hex(&m["sim_sha"]) && is_sha256_hex(&m["params_sha256"]) && tp,
        "R12",
        "sha",
    )?;
    req(m["handedness"] == "right" && m["up"] == "+y", "R12", "axes")?;
    let pr = &m["camera.projection"];
    req(pr == "perspective" || pr == "orthographic", "R7", "proj")
}

impl SimProject {
    pub fn validate(&self) -> Result<(), Refusal> {
        self.base.validate()?;
        req(self.base.kind == ProjectKind::Sim, "R12", "kind")?;
        req(self.lanes == 0, "D52", "lanes")?;
        validate_meta(&self.meta)?;
        let c_fin = self.camera.iter().all(|v| v.is_finite());
        req(self.camera.len() == 10 && c_fin, "R-write", "cam")?;
        for e in &self.entities {
            e.validate(self.base.frames)?;
        }
        Ok(())
    }
}

impl SimEntity {
    fn validate(&self, frames: u64) -> Result<(), Refusal> {
        check_text("id", &self.id)?;
        check_text("look", &self.look)?;
        req(
            !self.id.is_empty() && !self.id.contains(['.', ',']),
            "R12",
            "id",
        )?;
        let kd = "sphere box cylinder plane polyline label";
        req(kd.split(' ').any(|x| x == self.kind), "R7", "kind")?;
        req(
            self.shading == "lambert-1" || self.shading == "unlit",
            "R7",
            "sh",
        )?;
        let lf = self.spawn < self.despawn && u64::from(self.despawn) <= frames;
        req(lf, "R12", "life")?;
        let fin = self.channels.iter().all(|v| v.is_finite());
        req(self.channels.len() == 17 && fin, "R-write", "ch")
    }
}

pub fn write(p: &SimProject) -> Result<String, Refusal> {
    p.validate()?;
    let d = dur(&p.base);
    let spine = format!("          <spine>\n            <gap name=\"Gap\" offset=\"0s\" start=\"0s\" duration=\"{d}\"/>\n          </spine>\n");
    let mut kv: Vec<_> = p
        .meta
        .iter()
        .map(|(k, v)| (format!("{S}.{k}"), v.clone()))
        .collect();
    let ovf: Vec<_> = p.entities.iter().map(|e| e.id.as_str()).collect();
    kv.push((format!("{S}.lanes"), "0".into()));
    kv.push((format!("{S}.lane_overflow"), ovf.join(",")));
    push_ch(&mut kv, &format!("{S}.camera"), CAM, &p.camera);
    for e in &p.entities {
        let ep = format!("{S}.e.{}", e.id);
        kv.push((format!("{ep}.kind"), e.kind.clone()));
        kv.push((format!("{ep}.look"), e.look.clone()));
        kv.push((format!("{ep}.shading"), e.shading.clone()));
        kv.push((format!("{ep}.spawn"), e.spawn.to_string()));
        kv.push((format!("{ep}.despawn"), e.despawn.to_string()));
        push_ch(&mut kv, &ep, ENT, &e.channels);
    }
    write_with(&p.base, &spine, &kv, 100)
}

fn push_ch(kv: &mut Vec<(String, String)>, pfx: &str, names: &str, chs: &[f64]) {
    for (n, v) in names.split(' ').zip(chs) {
        let b = v.to_le_bytes();
        kv.push((format!("{pfx}.{n}"), format!("const-f64:{}", B64.encode(b))));
        kv.push((format!("{pfx}.{n}.sha256"), sha256_hex(&b)));
    }
}

pub fn read(xml: &str) -> Result<SimProject, Refusal> {
    let p = read_with(xml, |doc, k, b| {
        check_dtd(doc, &b)?;
        let lanes: u32 = k.num(&format!("{S}.lanes"))?;
        let ovf = k.take(&format!("{S}.lane_overflow"))?;
        let mut meta = BTreeMap::new();
        for key in HDR.split(' ') {
            meta.insert(key.into(), k.take(&format!("{S}.{key}"))?);
        }
        if let Some(t) = k.0.remove(&format!("{S}.tape_sha256")) {
            meta.insert("tape_sha256".into(), t);
        }
        let camera = read_ch(k, &format!("{S}.camera"), CAM)?;
        let mut entities = Vec::new();
        for id in ovf.split(',').filter(|s| !s.is_empty()) {
            entities.push(read_entity(k, id)?);
        }
        Ok(SimProject {
            base: b,
            lanes,
            meta,
            camera,
            entities,
        })
    })?;
    p.validate()?;
    Ok(p)
}

fn check_dtd(doc: &roxmltree::Document<'_>, b: &BaseProject) -> Result<(), Refusal> {
    let seq = doc
        .descendants()
        .find(|n| n.has_tag_name("sequence"))
        .ok_or_else(|| r12("seq"))?;
    let kids = seq.children().filter(|n| n.is_element());
    req(
        kids.map(|n| n.tag_name().name()).eq(["spine", "metadata"]),
        "R12",
        "dtd",
    )?;
    let sp = seq.first_element_child().ok_or_else(|| r12("spine"))?;
    let gap = sp
        .children()
        .find(|n| n.has_tag_name("gap"))
        .ok_or_else(|| r12("gap"))?;
    let tr = gap
        .children()
        .any(|n| n.is_element() && !n.has_tag_name("marker"));
    req(!tr, "D52", "lanes")?;
    req(
        gap.attribute("duration") == Some(dur(b).as_str()),
        "F-8a",
        "dur",
    )
}

fn read_entity(k: &mut Keys, id: &str) -> Result<SimEntity, Refusal> {
    let ep = format!("{S}.e.{id}");
    let kind = k.take(&format!("{ep}.kind"))?;
    let look = k.take(&format!("{ep}.look"))?;
    let shading = k.take(&format!("{ep}.shading"))?;
    let spawn = k.num(&format!("{ep}.spawn"))?;
    let despawn = k.num(&format!("{ep}.despawn"))?;
    let channels = read_ch(k, &ep, ENT)?;
    Ok(SimEntity {
        id: id.into(),
        kind,
        look,
        shading,
        spawn,
        despawn,
        channels,
    })
}

fn read_ch(k: &mut Keys, pfx: &str, names: &str) -> Result<Vec<f64>, Refusal> {
    let mut out = Vec::new();
    for n in names.split(' ') {
        let v = k.take(&format!("{pfx}.{n}"))?;
        let s = k.take(&format!("{pfx}.{n}.sha256"))?;
        out.push(dec(&v, &s)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Captions;
    const FIX: &str = include_str!("../tests/fixtures/sim-skeleton/project.fcpxml");
    fn err(xml: &str) -> &'static str {
        read(xml).expect_err("err").rule
    }
    fn sim() -> SimProject {
        let sha = "a".repeat(64);
        let sh = r#"{"model":"lambert-1","light_dir":[0,1,0],"light_rgb":[1,1,1],"ambient_rgb":[0.2,0.2,0.2],"shadows":false}"#;
        let vals = format!("aprender-simulate|{sha}|static-sphere|1|{sha}|1|1|60|m|right|+y|perspective|{sh}|0.76.1|0.76.1|x86_64-linux");
        let mut base = crate::fixture_tests::media_fixture();
        (base.kind, base.id, base.fps.num, base.frames) =
            (ProjectKind::Sim, "sim-skeleton".into(), 60, 60);
        (base.assets, base.lanes, base.markers, base.captions) =
            (vec![], vec![], vec![], Captions::None);
        let mut ch = vec![0.0; 17];
        ch[6..14].fill(1.0);
        let ent = SimEntity {
            id: "body".into(),
            kind: "sphere".into(),
            look: "sphere".into(),
            shading: "lambert-1".into(),
            spawn: 0,
            despawn: 60,
            channels: ch,
        };
        let meta = HDR
            .split(' ')
            .zip(vals.split('|'))
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        let camera = vec![0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 45.0, 0.25, 100.0];
        SimProject {
            base,
            lanes: 0,
            meta,
            camera,
            entities: vec![ent],
        }
    }
    #[test]
    fn round_trip_f8a_and_refusals() {
        assert_eq!(write(&sim()).expect("ok"), FIX);
        assert_eq!(read(FIX).expect("ok"), sim());
        let no_sp = FIX
            .replacen("<spine>", "<bad>", 1)
            .replacen("</spine>", "</bad>", 1);
        assert_eq!(err(&no_sp), "R12");
        assert_eq!(
            err(&FIX.replace("0s\" duration=\"60/60s", "0s\" duration=\"30/60s")),
            "F-8a"
        );
        let mut p = sim();
        p.lanes = 1;
        assert_eq!(write(&p).expect_err("d52").rule, "D52");
        assert_eq!(
            err(&FIX.replace("lanes\" value=\"0", "lanes\" value=\"1")),
            "D52"
        );
        p.lanes = 0;
        p.entities[0].channels[0] = f64::NAN;
        assert_eq!(write(&p).expect_err("nan").rule, "R-write");
        let bogus = FIX.replace(
            "<metadata>",
            "<metadata><md key=\"org.paiml.sim.z\" value=\"1\"/>",
        );
        assert_eq!(err(&bogus), "R7");
        assert_eq!(err(&FIX.replacen("a7ca1349", "00000000", 1)), "R12");
    }
}
