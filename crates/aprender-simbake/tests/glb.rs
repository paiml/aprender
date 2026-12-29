//! `glb::write` against an independent read of the container.
use aprender_simbake::{bake_sim, glb, model::Rational, runner::SeededOrbitSim, SimProject};
use serde_json::Value;

fn project(frames: u64) -> SimProject {
    let fps = Rational { num: 24, den: 1 };
    let mut sim = SeededOrbitSim::new("orbit", 42, 1.0 / 24.0);
    bake_sim(&mut sim, "orbit", fps, frames, 1, ("perspective", 45.0))
        .expect("bake")
        .0
}
fn split(b: &[u8]) -> (Value, &[u8]) {
    let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("u32")) as usize;
    assert_eq!((&b[..4], u(4), u(8)), (&b"glTF"[..], 2, b.len()));
    let n = u(12);
    assert_eq!(&b[16..20], b"JSON");
    assert_eq!(&b[24 + n..28 + n], b"BIN\0");
    assert_eq!(u(20 + n), b.len() - 28 - n);
    let doc = serde_json::from_slice(&b[20..20 + n]).expect("json");
    (doc, &b[28 + n..])
}
fn floats(doc: &Value, bin: &[u8], acc: &Value) -> Vec<f32> {
    let a = &doc["accessors"][acc.as_u64().expect("index") as usize];
    let v = &doc["bufferViews"][a["bufferView"].as_u64().expect("view") as usize];
    let at = v["byteOffset"].as_u64().expect("offset") as usize;
    let len = v["byteLength"].as_u64().expect("length") as usize;
    bin[at..at + len]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("f32")))
        .collect()
}

#[test]
fn every_baked_position_is_in_the_file_at_its_frame_time() {
    let p = project(24);
    let out = glb::write(&p).expect("glb");
    let (doc, bin) = split(&out.bytes);
    let an = &doc["animations"][0];
    let ch = an["channels"].as_array().expect("channels");
    assert_eq!(ch.len(), 1, "only the orbiter moves");
    let node = &doc["nodes"][ch[0]["target"]["node"].as_u64().expect("node") as usize];
    assert_eq!(node["name"], "orbiter");
    let e = p
        .entities
        .iter()
        .find(|e| e.id == "orbiter")
        .expect("orbiter");
    let times = floats(&doc, bin, &an["samplers"][0]["input"]);
    let pos = floats(&doc, bin, &an["samplers"][0]["output"]);
    assert_eq!((times.len(), pos.len()), (24, 72));
    for f in 0..24 {
        assert_eq!(times[f], (f as f64 / 24.0) as f32);
        for c in 0..3 {
            assert_eq!(pos[f * 3 + c], e.channels[c][f] as f32);
        }
    }
    assert_eq!(
        doc["asset"]["extras"]["bake_digest"],
        p.bake_digest().expect("d")
    );
}

#[test]
fn same_project_same_bytes_and_a_moved_body_changes_them() {
    let p = project(6);
    let a = glb::write(&p).expect("a");
    assert_eq!(a, glb::write(&p).expect("b"));
    let mut q = p;
    q.entities[0].channels[0][3] += 1e-3;
    assert_ne!(a.bytes, glb::write(&q).expect("c").bytes);
}

#[test]
fn a_still_bake_has_no_animation_and_a_late_spawn_is_hidden() {
    let (doc, _) = {
        let b = glb::write(&project(1)).expect("one").bytes;
        let (d, r) = split(&b);
        (d, r.len())
    };
    assert!(doc.get("animations").is_none());

    let mut p = project(4);
    let e = &mut p.entities[1];
    e.spawn = 2;
    e.channels.iter_mut().for_each(|c| drop(c.drain(..2)));
    let b = glb::write(&p).expect("late").bytes;
    let (doc, bin) = split(&b);
    let an = &doc["animations"][0];
    let s = an["channels"]
        .as_array()
        .expect("ch")
        .iter()
        .find(|c| c["target"]["path"] == "scale")
        .expect("scale track");
    let s = &an["samplers"][s["sampler"].as_u64().expect("i") as usize];
    assert_eq!(s["interpolation"], "STEP");
    let v = floats(&doc, bin, &s["output"]);
    assert!(v[..6].iter().all(|x| *x == 0.0) && v[6..].iter().all(|x| *x > 0.0));
}

#[test]
fn what_gltf_cannot_hold_is_refused_or_listed() {
    let mut p = project(4);
    p.entities[0].channels[10][2] = 0.5;
    let out = glb::write(&p).expect("glb");
    assert_eq!(out.lossy.len(), 1, "{:?}", out.lossy);
    p.entities[0].kind = "cylinder".into();
    assert_eq!(glb::write(&p).expect_err("no mesh").rule, "GLB");
}

#[test]
fn f32_channel_overflow_is_refused() {
    let mut p = project(2);
    p.entities[0].channels[0][0] = 1e300;
    let err = glb::write(&p).expect_err("f32 overflow must be refused");
    assert_eq!(err.rule, "GLB");
}

#[test]
fn out_of_range_color_and_emissive_are_clamped_and_recorded_lossy() {
    let mut p = project(2);
    p.entities[0].channels[10].fill(1.5);
    p.entities[0].channels[11].fill(-0.2);
    p.entities[0].channels[14].fill(2.0);
    let out = glb::write(&p).expect("clamped glb");
    assert!(
        out.lossy.iter().any(|m| m.contains("clamped")),
        "expected clamping lossy note, got {:?}",
        out.lossy
    );
    let (doc, _) = split(&out.bytes);
    let mat = &doc["materials"][0];
    let base = mat["pbrMetallicRoughness"]["baseColorFactor"]
        .as_array()
        .expect("baseColorFactor");
    assert_eq!(base[0].as_f64(), Some(1.0));
    assert_eq!(base[1].as_f64(), Some(0.0));
    let em = mat["emissiveFactor"].as_array().expect("emissiveFactor");
    assert_eq!(em[0].as_f64(), Some(1.0));
}
