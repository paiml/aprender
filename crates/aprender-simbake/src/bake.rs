//! SIMBAKE `Bakeable` trait and deterministic frame-by-frame baker (§2.2, §4.5).
use crate::{model::*, sim::*};
use std::collections::BTreeMap;
pub type Body = (String, &'static str, [f64; 3], f64, [f64; 4]);
pub const MAX_BAKE_FRAMES: u64 = 1_000_000;
/// Native-only fixed-step simulation opt-in trait (SIMBAKE-001 §2.2, D6).
pub trait Bakeable {
    fn dt(&self) -> f64;
    /// Advances by one fixed `dt()` step. # Errors Returns Err on step failure.
    fn step(&mut self) -> Result<(), String>;
    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>);
    fn identity(&self) -> [String; 6];
}
fn push_ent(m: &mut BTreeMap<String, SimEntity>, b: Body, f: u32) -> Result<(), Refusal> {
    let (id, kind, p, s, c) = b;
    let e = m.entry(id.clone()).or_insert_with(|| SimEntity {
        id: id.clone(),
        kind: kind.into(),
        look: kind.into(),
        shading: "lambert-1".into(),
        spawn: f,
        despawn: f,
        channels: vec![Vec::new(); 17],
        pts: None,
        text: None,
        state: BTreeMap::new(),
    });
    if e.despawn != f || e.kind != kind {
        return refuse("SB-2", format!("continuity: {id}"));
    }
    e.despawn = f + 1;
    let r = [
        p[0], p[1], p[2], 0., 0., 0., 1., s, s, s, c[0], c[1], c[2], c[3], 0., 0., 0.,
    ];
    e.channels.iter_mut().zip(r).for_each(|(ch, v)| ch.push(v));
    Ok(())
}
fn build_hdr_meta(
    [a, b, c, d, e, u]: [String; 6],
    dt: f64,
    k: u32,
    fps: Rational,
    proj_kind: &str,
) -> Result<BTreeMap<String, String>, Refusal> {
    if proj_kind.contains(['\n', '\r']) {
        return refuse("R7", "newline in camera.projection");
    }
    if [&a, &b, &c, &d, &e, &u]
        .iter()
        .any(|s| s.contains(['\n', '\r']))
    {
        return refuse("R12", "newline in header metadata");
    }
    let t = f64::from(k) * dt * f64::from(fps.num) / f64::from(fps.den);
    let v = env!("CARGO_PKG_VERSION");
    let h = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let sh = "{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}";
    let (ds, ks, ts) = (dt.to_string(), k.to_string(), t.to_string());
    let vals: [&str; 16] = [
        &a, &b, &c, &d, &e, &ds, &ks, &ts, &u, "right", "+y", proj_kind, sh, v, v, &h,
    ];
    Ok(HDR
        .split(' ')
        .zip(vals)
        .map(|(key, val)| (key.into(), val.into()))
        .collect())
}
/// Deterministic frame-by-frame baker for any [`Bakeable`] simulation (§4.5).
pub fn bake_sim<B: Bakeable>(
    sim: &mut B,
    id: &str,
    fps: Rational,
    frames: u64,
    k: u32,
    proj: (&str, f64),
) -> Result<(SimProject, String, String), Refusal> {
    if frames > MAX_BAKE_FRAMES {
        return refuse("R12", "frames > MAX_BAKE_FRAMES");
    }
    let (nframes, dt) = (frames as u32, sim.dt());
    if nframes == 0 || k == 0 || !dt.is_finite() || dt <= 0.0 {
        return refuse("R6", "invalid frames, k, or dt");
    }
    let mut cam: [_; 10] = std::array::from_fn(|_| Vec::with_capacity(nframes as usize));
    let mut ents = BTreeMap::new();
    for f in 0..nframes {
        for _ in 0..u32::from(f > 0) * k {
            sim.step().or_else(|e| refuse("R6", e))?;
            if sim.dt().to_bits() != dt.to_bits() {
                return refuse("F-5", "adaptive dt refused");
            }
        }
        let ([x, y, z], [a, b, c, d], bs) = sim.snapshot();
        let row = [x, y, z, a, b, c, d, proj.1, 0.001, 500.0];
        cam.iter_mut().zip(row).for_each(|(ch, v)| ch.push(v));
        bs.into_iter().try_for_each(|b| push_ent(&mut ents, b, f))?;
    }
    let meta = build_hdr_meta(sim.identity(), dt, k, fps, proj.0)?;
    let project = SimProject {
        base: BaseProject {
            kind: ProjectKind::Sim,
            id: id.into(),
            fps,
            frames,
            assets: vec![],
            lanes: vec![],
            markers: vec![],
            captions: Captions::None,
        },
        lanes: 0,
        meta,
        camera: cam.into(),
        entities: ents.into_values().collect(),
    };
    let (xml, digest) = (write(&project)?, project.bake_digest()?);
    Ok((project, xml, digest))
}
