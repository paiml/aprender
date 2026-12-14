//! SIMBAKE `Bakeable` trait and deterministic frame-by-frame baker (§2.2, §4.5).
use crate::model::{refuse, BaseProject, Captions, ProjectKind, Rational, Refusal};
use crate::sim::{write, SimEntity, SimProject, HDR};
use std::collections::BTreeMap;
const SHADING: &str = "{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}";
pub type Body = (String, &'static str, [f64; 3], f64, [f64; 4]);
/// Native-only fixed-step simulation opt-in trait (SIMBAKE-001 §2.2, D6).
pub trait Bakeable {
    fn dt(&self) -> f64;
    fn step(&mut self);
    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>);
    fn identity(&self) -> [String; 6];
}
fn push_row(dst: &mut [Vec<f64>], src: &[f64]) {
    for (c, &v) in dst.iter_mut().zip(src) {
        c.push(v);
    }
}
fn push_ent(m: &mut BTreeMap<String, SimEntity>, b: Body, f: u32) -> Result<(), Refusal> {
    let (eid, kind, pos, s, c) = b;
    let e = m.entry(eid.clone()).or_insert_with(|| SimEntity {
        id: eid.clone(),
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
        return refuse("SB-2", format!("continuity: {eid}"));
    }
    e.despawn = f + 1;
    let row = [
        pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0, s, s, s, c[0], c[1], c[2], c[3], 0.0, 0.0, 0.0,
    ];
    push_row(&mut e.channels, &row);
    Ok(())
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
    let Ok(nframes) = u32::try_from(frames) else {
        return refuse("R12", "frames > u32");
    };
    let dt = sim.dt();
    if nframes == 0 || k == 0 || !dt.is_finite() || dt <= 0.0 {
        return refuse("R6", "invalid frames, k, or dt");
    }
    let mut cam: [_; 10] = std::array::from_fn(|_| Vec::with_capacity(nframes as usize));
    let mut ents = BTreeMap::<String, SimEntity>::new();
    for f in 0..nframes {
        if (0..u32::from(f > 0) * k).any(|_| {
            sim.step();
            sim.dt().to_bits() != dt.to_bits()
        }) {
            return refuse("F-5", "adaptive dt refused");
        }
        let ([x, y, z], [a, b, c, d], bodies) = sim.snapshot();
        push_row(&mut cam, &[x, y, z, a, b, c, d, proj.1, 0.001, 500.0]);
        bodies
            .into_iter()
            .try_for_each(|b| push_ent(&mut ents, b, f))?;
    }
    let [sc, ss, md, sd, ps, un] = sim.identity();
    let v = env!("CARGO_PKG_VERSION");
    let ts = f64::from(k) * dt * f64::from(fps.num) / f64::from(fps.den);
    let host = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let kv = format!("{sc}\n{ss}\n{md}\n{sd}\n{ps}\n{dt}\n{k}\n{ts}\n{un}\nright\n+y\n{}\n{SHADING}\n{v}\n{v}\n{host}", proj.0);
    let kv: Vec<_> = kv.lines().map(str::to_string).collect();
    let meta = HDR.split(' ').map(str::to_string).zip(kv).collect();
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
    let (fcpxml, digest) = (write(&project)?, project.bake_digest()?);
    Ok((project, fcpxml, digest))
}
