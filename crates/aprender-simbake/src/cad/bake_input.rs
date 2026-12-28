//! Deterministic CAD/glTF scene baker (`MeshSceneSim` + `bake_cad_scene`).

use crate::bake::{Bakeable, Body, MAX_BAKE_FRAMES};
use crate::blob::sha256_hex;
use crate::cad::anim::{compose_world_trs, evaluate_local_trs, Trs};
use crate::cad::glb::write_scene_glb;
use crate::cad::math::{
    camera_look_at_quat, mat4_from_trs, mat4_transform_point, v3_add, v3_scale, v3_sub, Aabb,
};
use crate::cad::{AnimationClip, CanonicalScene, DeduplicatedGlb, MotionMode};
use crate::model::{refuse, Asset, BaseProject, Captions, ProjectKind, Rational, Refusal};
use crate::sim::{write as write_sim_fcpxml, SimEntity, SimProject, HDR};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

/// Configuration for baking a [`CanonicalScene`] to FCPXML + `.glb` assets.
#[derive(Debug, Clone, PartialEq)]
pub struct CadBakeOptions {
    pub fps: Rational,
    pub frames: u64,
    pub motion: MotionMode,
    pub clip: Option<String>,
    pub no_loop: bool,
    pub clip_frames: bool,
    pub root_velocity: Option<[f64; 3]>,
    pub camera_follow: bool,
    pub input_sha256: String,
    pub params_tag: String,
}

/// Complete deterministic output of baking a CAD/glTF scene.
#[derive(Debug, Clone)]
pub struct CadBakeOutput {
    pub project: SimProject,
    pub fcpxml: String,
    pub scene_sha: String,
    pub scene_glb: Vec<u8>,
    pub asset_glbs: Vec<DeduplicatedGlb>,
    pub frames: u64,
    pub clip_name: Option<String>,
    pub clip_duration_s: Option<f64>,
    pub animated_entities: usize,
    pub static_entities: usize,
}

/// Fixed-step [`Bakeable`] wrapper around a normalized [`CanonicalScene`].
#[derive(Debug, Clone)]
pub struct MeshSceneSim {
    scene: CanonicalScene,
    dt: f64,
    frame_idx: u64,
    clip_idx: Option<usize>,
    looping: bool,
    root_velocity: [f64; 3],
    center: [f64; 3],
    radius: f64,
    input_sha256: String,
}

impl MeshSceneSim {
    /// Create a fixed-step scene simulator for `scene`.
    pub fn new(
        scene: CanonicalScene,
        dt: f64,
        clip_idx: Option<usize>,
        looping: bool,
        root_velocity: [f64; 3],
        input_sha256: String,
    ) -> Self {
        let aabb = compute_scene_world_aabb(&scene, clip_idx.and_then(|i| scene.animations.get(i)));
        Self {
            scene,
            dt,
            frame_idx: 0,
            clip_idx,
            looping,
            root_velocity,
            center: aabb.center(),
            radius: aabb.radius().max(0.05),
            input_sha256,
        }
    }

    /// Evaluate current world transforms for all scene nodes.
    pub fn current_world_trs(&self) -> Vec<Trs> {
        let t = self.frame_idx as f64 * self.dt;
        let clip = self.clip_idx.and_then(|i| self.scene.animations.get(i));
        let local = evaluate_local_trs(&self.scene.instances, clip, t, self.looping);
        let offset = v3_scale(self.root_velocity, t);
        compose_world_trs(&self.scene.instances, &local, offset)
    }
}

impl Bakeable for MeshSceneSim {
    fn dt(&self) -> f64 {
        self.dt
    }

    fn step(&mut self) -> Result<(), String> {
        self.frame_idx += 1;
        Ok(())
    }

    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let world = self.current_world_trs();
        let (cam_pos, cam_rot, _) = compute_camera_pose(self.center, self.radius, 0.0, [0.0; 3]);
        let bodies = self
            .scene
            .instances
            .iter()
            .zip(world)
            .filter(|(inst, _)| inst.mesh_index.is_some())
            .map(|(inst, (pos, _, scale))| {
                let s = (scale[0].abs() + scale[1].abs() + scale[2].abs()) / 3.0;
                (inst.id.clone(), "mesh", pos, s, inst.color)
            })
            .collect();
        (cam_pos, cam_rot, bodies)
    }

    fn identity(&self) -> [String; 6] {
        let sim_sha = sha256_hex(b"aprender-simbake::MeshSceneSim::v1");
        let params_sha =
            sha256_hex(format!("input={};dt={:.17e}", self.input_sha256, self.dt).as_bytes());
        [
            "aprender-simbake".into(),
            sim_sha,
            self.scene.name.clone(),
            "none".into(),
            params_sha,
            "m".into(),
        ]
    }
}

/// Bake a finalized [`CanonicalScene`] + deduplicated `.glb` assets into FCPXML + `scene.glb`.
pub fn bake_cad_scene(
    scene: &CanonicalScene,
    asset_glbs: Vec<DeduplicatedGlb>,
    opts: &CadBakeOptions,
) -> Result<CadBakeOutput, Refusal> {
    if opts.fps.num == 0 || opts.fps.den == 0 {
        return refuse("R6", "fps numerator and denominator must be > 0");
    }

    let selected_clip = resolve_clip(scene, opts)?;
    let frames = resolve_frames(selected_clip, opts)?;
    if frames == 0 || frames > MAX_BAKE_FRAMES {
        return refuse("R6", format!("invalid frame count {frames}"));
    }

    let eff_motion = resolve_motion(opts.motion, selected_clip.is_some())?;
    let dt = f64::from(opts.fps.den) / f64::from(opts.fps.num);
    let mesh_nodes: Vec<usize> = scene
        .instances
        .iter()
        .enumerate()
        .filter_map(|(idx, inst)| inst.mesh_index.map(|_| idx))
        .collect();
    if mesh_nodes.is_empty() {
        return refuse("CAD-INVALID", "scene has no renderable mesh instances");
    }

    let aabb = compute_scene_world_aabb(scene, selected_clip);
    let sampling = FrameSamplingCtx {
        scene,
        selected_clip,
        mesh_nodes: &mesh_nodes,
        eff_motion,
        dt,
        root_vel: opts.root_velocity.unwrap_or([0.0, 0.0, 0.0]),
        looping: !opts.no_loop,
        camera_follow: opts.camera_follow,
        center: aabb.center(),
        radius: aabb.radius().max(0.05),
    };
    let (cam, ent_tracks) = sample_all_frames(&sampling, frames as usize);
    let (animated_entities, static_entities) =
        count_animated_entities(scene, selected_clip, &mesh_nodes);
    let entities = build_sim_entities(scene, &mesh_nodes, &asset_glbs, ent_tracks, frames as u32);

    let assets: Vec<Asset> = asset_glbs
        .iter()
        .map(|g| Asset {
            sha256: g.sha256.clone(),
            bytes: g.bytes.len() as u64,
            root_id: "bake".into(),
            rel_path: g.rel_path.clone(),
        })
        .collect();

    let meta = build_cad_meta(scene, dt, opts)?;
    let project = SimProject {
        base: BaseProject {
            kind: ProjectKind::Sim,
            id: sanitize_project_id(&scene.name),
            fps: opts.fps,
            frames,
            assets,
            lanes: vec![],
            markers: vec![],
            captions: Captions::None,
        },
        lanes: 0,
        meta,
        camera: cam.into(),
        entities,
    };

    let fcpxml = write_sim_fcpxml(&project)?;
    let scene_sha = project.bake_digest()?;
    let dur_s = frames as f64 * dt;
    let scene_glb = write_scene_glb(scene, opts.root_velocity, Some(dur_s))?;

    Ok(CadBakeOutput {
        project,
        fcpxml,
        scene_sha,
        scene_glb,
        asset_glbs,
        frames,
        clip_name: selected_clip.map(|c| c.name.clone()),
        clip_duration_s: selected_clip.map(|c| c.duration_s),
        animated_entities,
        static_entities,
    })
}

struct FrameSamplingCtx<'a> {
    scene: &'a CanonicalScene,
    selected_clip: Option<&'a AnimationClip>,
    mesh_nodes: &'a [usize],
    eff_motion: MotionMode,
    dt: f64,
    root_vel: [f64; 3],
    looping: bool,
    camera_follow: bool,
    center: [f64; 3],
    radius: f64,
}

fn sample_all_frames(
    ctx: &FrameSamplingCtx<'_>,
    nframes: usize,
) -> ([Vec<f64>; 10], Vec<Vec<Vec<f64>>>) {
    let rest_world = compose_world_trs(
        &ctx.scene.instances,
        &evaluate_local_trs(&ctx.scene.instances, ctx.selected_clip, 0.0, ctx.looping),
        [0.0, 0.0, 0.0],
    );
    let mut cam: [Vec<f64>; 10] = std::array::from_fn(|_| Vec::with_capacity(nframes));
    let mut ent_tracks: Vec<Vec<Vec<f64>>> = (0..ctx.mesh_nodes.len())
        .map(|_| (0..17).map(|_| Vec::with_capacity(nframes)).collect())
        .collect();

    for f in 0..nframes {
        sample_single_frame(ctx, f, nframes, &rest_world, &mut cam, &mut ent_tracks);
    }
    (cam, ent_tracks)
}

fn sample_single_frame(
    ctx: &FrameSamplingCtx<'_>,
    f: usize,
    nframes: usize,
    rest_world: &[Trs],
    cam: &mut [Vec<f64>; 10],
    ent_tracks: &mut [Vec<Vec<f64>>],
) {
    let t = f as f64 * ctx.dt;
    let frac = if nframes > 1 {
        f as f64 / nframes as f64
    } else {
        0.0
    };
    let root_off = v3_scale(ctx.root_vel, t);
    let clip_for_frame = matches!(ctx.eff_motion, MotionMode::Clip | MotionMode::ClipTurntable)
        .then_some(ctx.selected_clip)
        .flatten();
    let local = evaluate_local_trs(&ctx.scene.instances, clip_for_frame, t, ctx.looping);
    let world = compose_world_trs(&ctx.scene.instances, &local, root_off);

    let orbit_angle = match ctx.eff_motion {
        MotionMode::Turntable | MotionMode::ClipTurntable => frac * TAU,
        _ => 0.0,
    };
    let cam_off = if ctx.camera_follow {
        root_off
    } else {
        [0.0; 3]
    };
    let (cam_pos, cam_rot, (near, far)) =
        compute_camera_pose(ctx.center, ctx.radius, orbit_angle, cam_off);
    let cam_row = [
        cam_pos[0], cam_pos[1], cam_pos[2], cam_rot[0], cam_rot[1], cam_rot[2], cam_rot[3], 45.0,
        near, far,
    ];
    for (ch, v) in cam.iter_mut().zip(cam_row) {
        ch.push(v);
    }

    let explode_k = if ctx.eff_motion == MotionMode::Exploded {
        (frac * std::f64::consts::PI).sin() * 0.6
    } else {
        0.0
    };

    for (ei, &node_idx) in ctx.mesh_nodes.iter().enumerate() {
        let (mut pos, rot, scale) = world[node_idx];
        if explode_k > 0.0 {
            let dir = v3_sub(rest_world[node_idx].0, ctx.center);
            pos = v3_add(pos, v3_scale(dir, explode_k));
        }
        let c = ctx.scene.instances[node_idx].color;
        let row = [
            pos[0], pos[1], pos[2], rot[0], rot[1], rot[2], rot[3], scale[0], scale[1], scale[2],
            c[0], c[1], c[2], c[3], 0.0, 0.0, 0.0,
        ];
        for (ch, v) in ent_tracks[ei].iter_mut().zip(row) {
            ch.push(v);
        }
    }
}

fn build_sim_entities(
    scene: &CanonicalScene,
    mesh_nodes: &[usize],
    asset_glbs: &[DeduplicatedGlb],
    mut ent_tracks: Vec<Vec<Vec<f64>>>,
    despawn: u32,
) -> Vec<SimEntity> {
    mesh_nodes
        .iter()
        .enumerate()
        .map(|(ei, &node_idx)| {
            let inst = &scene.instances[node_idx];
            let mi = inst.mesh_index.expect("filtered to Some");
            SimEntity {
                id: inst.id.clone(),
                kind: "mesh".into(),
                look: format!("mesh:{}", asset_glbs[mi].sha256),
                shading: "lambert-1".into(),
                spawn: 0,
                despawn,
                channels: std::mem::take(&mut ent_tracks[ei]),
                pts: None,
                text: None,
                state: BTreeMap::new(),
            }
        })
        .collect()
}

fn resolve_clip<'a>(
    scene: &'a CanonicalScene,
    opts: &CadBakeOptions,
) -> Result<Option<&'a AnimationClip>, Refusal> {
    if let Some(wanted) = &opts.clip {
        let found = scene.animations.iter().find(|c| c.name == *wanted);
        return match found {
            Some(c) => Ok(Some(c)),
            None => refuse(
                "CAD-INVALID",
                format!("animation clip '{wanted}' not found"),
            ),
        };
    }
    Ok(scene.animations.first())
}

fn resolve_frames(clip: Option<&AnimationClip>, opts: &CadBakeOptions) -> Result<u64, Refusal> {
    if opts.clip_frames {
        let Some(c) = clip else {
            return refuse(
                "CAD-INVALID",
                "--clip-frames requires an animated input with at least one clip",
            );
        };
        if c.duration_s <= 0.0 || !c.duration_s.is_finite() {
            return refuse("CAD-INVALID", "animation clip has zero duration");
        }
        let fps_f = f64::from(opts.fps.num) / f64::from(opts.fps.den);
        let n = (c.duration_s * fps_f).round().max(1.0) as u64;
        return Ok(n);
    }
    Ok(opts.frames)
}

fn resolve_motion(motion: MotionMode, has_clip: bool) -> Result<MotionMode, Refusal> {
    match motion {
        MotionMode::Auto => Ok(if has_clip {
            MotionMode::Clip
        } else {
            MotionMode::Turntable
        }),
        MotionMode::Clip | MotionMode::ClipTurntable if !has_clip => refuse(
            "CAD-INVALID",
            "clip motion requested but input has no animation clip",
        ),
        other => Ok(other),
    }
}

fn count_animated_entities(
    scene: &CanonicalScene,
    clip: Option<&AnimationClip>,
    mesh_nodes: &[usize],
) -> (usize, usize) {
    let Some(clip) = clip else {
        return (0, mesh_nodes.len());
    };
    let anim_nodes: BTreeSet<usize> = clip.channels.iter().map(|c| c.target_node).collect();
    let mut anim_count = 0usize;
    for &ni in mesh_nodes {
        let mut cur = Some(ni);
        let mut is_anim = false;
        let mut guard = 0;
        while let Some(idx) = cur {
            if anim_nodes.contains(&idx) {
                is_anim = true;
                break;
            }
            cur = scene.instances.get(idx).and_then(|i| i.parent);
            guard += 1;
            if guard > 64 {
                break;
            }
        }
        if is_anim {
            anim_count += 1;
        }
    }
    (anim_count, mesh_nodes.len().saturating_sub(anim_count))
}

fn compute_scene_world_aabb(scene: &CanonicalScene, clip: Option<&AnimationClip>) -> Aabb {
    let local = evaluate_local_trs(&scene.instances, clip, 0.0, false);
    let world = compose_world_trs(&scene.instances, &local, [0.0, 0.0, 0.0]);
    let mut aabb = Aabb::empty();
    for (inst, (t, r, s)) in scene.instances.iter().zip(world) {
        let Some(mi) = inst.mesh_index else {
            continue;
        };
        let Some(mesh) = scene.meshes.get(mi) else {
            continue;
        };
        let m = mat4_from_trs(t, r, s);
        for &p in &mesh.positions {
            let wp = mat4_transform_point(&m, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            aabb.include(wp);
        }
    }
    aabb
}

fn compute_camera_pose(
    center: [f64; 3],
    radius: f64,
    orbit_angle: f64,
    offset: [f64; 3],
) -> ([f64; 3], [f64; 4], (f64, f64)) {
    let fov_half = (45.0_f64.to_radians()) * 0.5;
    let dist = (radius / fov_half.sin()) * 1.35;
    let az = 35.0_f64.to_radians() + orbit_angle;
    let el = 22.0_f64.to_radians();
    let eye_rel = [
        dist * el.cos() * az.sin(),
        dist * el.sin(),
        dist * el.cos() * az.cos(),
    ];
    let target = v3_add(center, offset);
    let eye = v3_add(target, eye_rel);
    let rot = camera_look_at_quat(eye, target, [0.0, 1.0, 0.0]);
    let near = (dist * 0.01).clamp(0.001, 1.0);
    let far = (dist * 10.0).max(500.0);
    (eye, rot, (near, far))
}

fn build_cad_meta(
    scene: &CanonicalScene,
    dt: f64,
    opts: &CadBakeOptions,
) -> Result<BTreeMap<String, String>, Refusal> {
    let sim_sha = sha256_hex(b"aprender-simbake::MeshSceneSim::v1");
    let params_sha = sha256_hex(
        format!(
            "input={};dt={:.17e};params={}",
            opts.input_sha256, dt, opts.params_tag
        )
        .as_bytes(),
    );
    let t_scale = dt * f64::from(opts.fps.num) / f64::from(opts.fps.den);
    let ver = env!("CARGO_PKG_VERSION");
    let host = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let sh = "{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}";
    let model_name = sanitize_project_id(&scene.name);
    let (ds, ts) = (dt.to_string(), t_scale.to_string());
    let vals: [&str; 16] = [
        "aprender-simbake",
        &sim_sha,
        &model_name,
        "none",
        &params_sha,
        &ds,
        "1",
        &ts,
        "m",
        "right",
        "+y",
        "perspective",
        sh,
        ver,
        ver,
        &host,
    ];
    Ok(HDR
        .split(' ')
        .zip(vals)
        .map(|(k, v)| (k.into(), v.into()))
        .collect())
}

fn sanitize_project_id(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "cad-scene".into()
    } else {
        trimmed
    }
}
