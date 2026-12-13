//! Comprehensive unit & falsification test suite for `aprender-scene-ir`.
//!
//! In-lib so that the `--workspace --lib` CI tier runs it.

use std::{format, vec, vec::Vec};

use crate::{
    av_sync_drift_us, bake_oklab_lut, ign_dither_f32, linear_srgb_to_oklab, linear_to_srgb_u8,
    oklab_to_linear_srgb, oklch_to_linear_srgb_gamut_mapped, over_linear, pbr_neutral_tonemap,
    quantize_srgb_dithered_u8, rational_to_pts_90k, rational_to_sample_48k, roi_ssim, sample_lut,
    shutter_180_substep_ns, srgb_u8_to_linear, worst_tile_ssim_64, AprScene, AssetPathError,
    BroadcastSafeZones, BudgetError, CameraRig, ContractStatus, CueAnchor, Easing, EventTape,
    FrameTarget, HudItem, Instance2d, Instance3d, Keyframe, KeyframeTarget, Light, LightKind,
    LightingRigId, LutId, PacketHeader, PathOp, Rational, Rect2d, ResolvedTheme, RgbaLinear,
    SafeAssetPath, SceneBudget, SceneError, SceneKind, ScenePacketArena, ScenePacketRef,
    SceneSnapshot, Shape2d, SimdSwRaster, SovereignPalette, StepOutcome, TapeEvent, TimeError,
    CIVIDIS_LUT, MAX_BODIES, MAX_COLLISIONS, MAX_DURATION_SEC, MAX_EVENTS, MAX_FPS,
    MAX_FRAMEBUFFER_BYTES, MAX_PARAMS, MAX_RESOLUTION_HEIGHT, MAX_RESOLUTION_WIDTH, MAX_YAML_BYTES,
    MIN_FPS, OKABE_ITO_LUT, RDBU_LUT, VIRIDIS_LUT,
};
use crate::{
    PacketError, PacketItem, CIVIDIS_ANCHORS_OKLAB, CIVIDIS_ANCHORS_SRGB, OKABE_ITO_ANCHORS_OKLAB,
    OKABE_ITO_ANCHORS_SRGB, RDBU_ANCHORS_OKLAB, RDBU_ANCHORS_SRGB, VIRIDIS_ANCHORS_OKLAB,
    VIRIDIS_ANCHORS_SRGB,
};

struct DemoScene {
    seed: u64,
    tick: u64,
    energy: f64,
    camera_yaw: f64,
    camera_pitch: f64,
    camera_zoom: f64,
    exposure: f64,
    unrepairable: bool,
}

impl DemoScene {
    fn new() -> Self {
        Self {
            seed: 0,
            tick: 0,
            energy: 1.0,
            camera_yaw: 0.0,
            camera_pitch: 0.0,
            camera_zoom: 1.0,
            exposure: 0.0,
            unrepairable: false,
        }
    }
}

impl AprScene for DemoScene {
    fn kind(&self) -> SceneKind {
        SceneKind::Sim
    }

    fn reset(&mut self, seed: u64) {
        self.seed = seed;
        self.tick = 0;
        self.energy = 1.0;
        self.unrepairable = false;
    }

    fn set_param_live(&mut self, param_id: u16, value: f64) -> Result<(), SceneError> {
        if !value.is_finite() {
            return Err(SceneError::NonFiniteValue);
        }
        match param_id {
            0 => {
                if !(0.0..=100.0).contains(&value) {
                    return Err(SceneError::OutOfRange);
                }
                self.energy = value;
                Ok(())
            }
            _ => Err(SceneError::UnknownParam(param_id)),
        }
    }

    fn apply_keyframe(&mut self, kf: &Keyframe) -> Result<(), SceneError> {
        kf.validate()?;
        match kf.target {
            KeyframeTarget::Param(id) => self.set_param_live(id, kf.value),
            KeyframeTarget::CameraYaw => {
                self.camera_yaw = kf.value;
                Ok(())
            }
            KeyframeTarget::CameraPitch => {
                self.camera_pitch = kf.value;
                Ok(())
            }
            KeyframeTarget::CameraZoom => {
                self.camera_zoom = kf.value;
                Ok(())
            }
            KeyframeTarget::Exposure => {
                self.exposure = kf.value;
                Ok(())
            }
        }
    }

    fn step(
        &mut self,
        frame_index: u64,
        fps: Rational,
        seed: u64,
        tape: &EventTape,
    ) -> Result<StepOutcome, SceneError> {
        fps.frame_start_sec(frame_index)?;
        self.seed = seed;
        self.tick = frame_index;
        for event in tape.events_at(frame_index) {
            if let TapeEvent::ParamSet { param_id, value } = *event {
                self.set_param_live(param_id, value)?;
            }
        }
        if frame_index >= 10 {
            Ok(StepOutcome::Completed)
        } else {
            Ok(StepOutcome::Continue)
        }
    }

    fn contract_status(&self) -> ContractStatus {
        if self.energy < 0.0 || self.unrepairable {
            ContractStatus::Falsified {
                rule_id: 7,
                residual: self.energy.abs(),
            }
        } else {
            ContractStatus::Ok
        }
    }

    fn repair(&mut self) -> Result<(), u16> {
        if self.unrepairable {
            return Err(7);
        }
        if self.energy < 0.0 {
            self.energy = 0.0;
        }
        Ok(())
    }

    fn checkpoint(&self) -> Result<SceneSnapshot, SceneError> {
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&self.energy.to_le_bytes());
        Ok(SceneSnapshot {
            version: 1,
            tick: self.tick,
            seed: self.seed,
            state_hash: self.state_hash(),
            payload,
        })
    }

    fn restore(&mut self, snap: &SceneSnapshot) -> Result<(), SceneError> {
        if snap.version != 1 {
            return Err(SceneError::SnapshotVersionMismatch);
        }
        if snap.payload.len() != 8 {
            return Err(SceneError::SnapshotCorrupt);
        }
        let bytes: [u8; 8] = snap.payload[..8]
            .try_into()
            .map_err(|_| SceneError::SnapshotCorrupt)?;
        self.tick = snap.tick;
        self.seed = snap.seed;
        self.energy = f64::from_le_bytes(bytes);
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.seed.to_le_bytes());
        out[8..16].copy_from_slice(&self.tick.to_le_bytes());
        out[16..24].copy_from_slice(&self.energy.to_le_bytes());
        out
    }

    fn extract_scene<'a>(
        &self,
        theme: &ResolvedTheme,
        arena: &'a mut ScenePacketArena,
    ) -> ScenePacketRef<'a> {
        arena.clear();
        arena.push_asset(crate::AssetKind::Mesh, 1, [0x11; 32]);
        arena.push_asset(crate::AssetKind::Material, 2, [0x22; 32]);
        arena.instances_3d.push(Instance3d {
            mesh_id: 1,
            material_id: 2,
            transform: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            base_color: theme.accent_amber,
            metallic: 0.2,
            roughness: 0.4,
        });
        arena.lights.push(Light {
            kind: LightKind::Directional,
            position: [0.0, 5.0, 5.0],
            direction: [0.0, -1.0, -1.0],
            color: RgbaLinear::new(1.0, 1.0, 1.0, 1.0),
            intensity: 3.0,
        });
        arena.instances_2d.push(Instance2d {
            rect: Rect2d::new(100.0, 100.0, 200.0, 40.0),
            shape: Shape2d::RoundedRect { radius: 8.0 },
            color: theme.surface_bg,
            z_order: 1,
        });
        arena
            .push_path_batch(
                &[
                    PathOp::MoveTo(100.0, 100.0),
                    PathOp::LineTo(200.0, 100.0),
                    PathOp::QuadTo(220.0, 120.0, 200.0, 140.0),
                    PathOp::Close,
                ],
                theme.safe_zones.min_stroke_px(),
                theme.accent_sky,
                None,
            )
            .expect("path batch index fits u32");
        let label = arena
            .push_text_run(110.0, 125.0, 22.0, theme.status_ok, true, "OK")
            .expect("text run index fits u32");
        arena.push_text_box(Rect2d::new(110.0, 125.0, 40.0, 22.0));
        arena.hud_layer.push(HudItem {
            rect: Rect2d::new(96.0, 54.0, 300.0, 60.0),
            bg_color: theme.surface_bg,
            border_color: theme.accent_amber,
            border_px: theme.safe_zones.min_stroke_px(),
            label_run: Some(label),
        });
        let header = PacketHeader {
            frame_index: self.tick,
            pts_90k: self.tick * 1500,
            width: theme.safe_zones.width(),
            height: theme.safe_zones.height(),
            kind: self.kind(),
            state_hash: self.state_hash(),
            // 60/1 fps: frame t starts at t * 90000 / 60 = t * 1500 PTS ticks, exactly.
            fps: Rational::new(60, 1).expect("60 fps is non-zero"),
            seed: self.seed,
            sim_sha: [0x5a; 32],
            scene_sha: [0xa5; 32],
            scene_ir_version: crate::version::scene_ir_version(),
        };
        arena.finish(header, CameraRig::default(), LightingRigId::THREE_POINT)
    }
}

#[test]
fn apr_scene_params_keyframes_and_steps() {
    let mut scene = DemoScene::new();
    assert_eq!(scene.kind(), SceneKind::Sim);
    scene.reset(42);
    assert!(scene.contract_status().is_ok());
    assert!(!scene.contract_status().is_falsified());

    assert_eq!(scene.set_param_live(0, 5.0), Ok(()));
    assert_eq!(
        scene.set_param_live(9, 1.0),
        Err(SceneError::UnknownParam(9))
    );
    assert_eq!(
        scene.set_param_live(0, f64::NAN),
        Err(SceneError::NonFiniteValue)
    );
    assert_eq!(scene.set_param_live(0, 200.0), Err(SceneError::OutOfRange));

    let kf = Keyframe {
        anchor: CueAnchor::Frame(1),
        target: KeyframeTarget::CameraZoom,
        value: 2.0,
        easing: Easing::Linear,
    };
    assert_eq!(scene.apply_keyframe(&kf), Ok(()));
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            target: KeyframeTarget::CameraYaw,
            value: 0.5,
            ..kf
        }),
        Ok(())
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            target: KeyframeTarget::CameraPitch,
            value: 0.2,
            ..kf
        }),
        Ok(())
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            target: KeyframeTarget::Exposure,
            value: 1.0,
            ..kf
        }),
        Ok(())
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            target: KeyframeTarget::Param(0),
            value: 10.0,
            ..kf
        }),
        Ok(())
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            value: f64::INFINITY,
            ..kf
        }),
        Err(SceneError::NonFiniteValue)
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            anchor: CueAnchor::Rational { num: 1, den: 0 },
            ..kf
        }),
        Err(SceneError::InvalidKeyframe)
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            easing: Easing::CubicBezier {
                x1: f32::NAN,
                y1: 0.0,
                x2: 1.0,
                y2: 1.0
            },
            ..kf
        }),
        Err(SceneError::InvalidKeyframe)
    );
    assert_eq!(
        scene.apply_keyframe(&Keyframe {
            target: KeyframeTarget::CameraZoom,
            value: 0.0,
            ..kf
        }),
        Err(SceneError::OutOfRange)
    );

    let fps = Rational::new(60, 1).expect("60 fps");
    let empty = EventTape::new();
    assert_eq!(scene.step(1, fps, 42, &empty), Ok(StepOutcome::Continue));
    assert_eq!(scene.step(10, fps, 42, &empty), Ok(StepOutcome::Completed));
}

#[test]
fn apr_scene_repair_checkpoint_and_error_display() {
    let mut scene = DemoScene::new();
    scene.reset(42);
    scene.energy = -3.0;
    assert!(scene.contract_status().is_falsified());
    assert_eq!(scene.repair(), Ok(()));
    assert!(scene.contract_status().is_ok());

    scene.unrepairable = true;
    assert!(scene.contract_status().is_falsified());
    assert_eq!(scene.repair(), Err(7));
    scene.unrepairable = false;

    let snap = scene.checkpoint().expect("checkpoint");
    let orig_hash = scene.state_hash();
    scene.reset(999);
    assert_ne!(scene.state_hash(), orig_hash);
    assert_eq!(scene.restore(&snap), Ok(()));
    assert_eq!(scene.state_hash(), orig_hash);

    let mut bad_ver = snap.clone();
    bad_ver.version = 2;
    assert_eq!(
        scene.restore(&bad_ver),
        Err(SceneError::SnapshotVersionMismatch)
    );
    let mut bad_len = snap;
    bad_len.payload.pop();
    assert_eq!(scene.restore(&bad_len), Err(SceneError::SnapshotCorrupt));

    let errs = [
        SceneError::UnknownParam(3),
        SceneError::NonFiniteValue,
        SceneError::OutOfRange,
        SceneError::InvalidKeyframe,
        SceneError::SnapshotCorrupt,
        SceneError::SnapshotVersionMismatch,
        SceneError::BudgetExceeded,
        SceneError::ContractUnrepairable(5),
        SceneError::Time(TimeError::Overflow),
    ];
    let expected = [
        "unknown param id 3",
        "non-finite value",
        "value out of range",
        "invalid keyframe",
        "snapshot corrupt",
        "snapshot version mismatch",
        "scene budget exceeded",
        "contract rule 5 unrepairable",
        "timeline error: Overflow",
    ];
    for (e, want) in errs.into_iter().zip(expected) {
        assert_eq!(format!("{e}"), want);
    }
}

#[test]
fn scene_packet_arena_capacity_reuse() {
    let mut scene = DemoScene::new();
    scene.reset(7);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("1080p theme");
    let mut arena = ScenePacketArena::with_capacity(8, 4, 8, 16, 64, 4);
    let pkt1 = scene.extract_scene(&theme, &mut arena);
    assert_eq!(pkt1.instances_3d.len(), 1);
    assert_eq!(pkt1.lights.len(), 1);
    assert_eq!(pkt1.instances_2d.len(), 1);
    assert_eq!(pkt1.path_batches.len(), 1);
    assert_eq!(
        pkt1.batch_ops(&pkt1.path_batches[0])
            .expect("batch 0 in range")
            .len(),
        4
    );
    assert_eq!(pkt1.text_str(&pkt1.text_runs[0]), Some("OK"));
    assert_eq!(pkt1.hud_layer.len(), 1);
    assert_eq!(pkt1.lighting_rig, LightingRigId::THREE_POINT);

    assert_eq!(pkt1.validate(&theme.safe_zones), Ok(()));
    let caps = |a: &ScenePacketArena| {
        [
            a.instances_3d.capacity(),
            a.lights.capacity(),
            a.instances_2d.capacity(),
            a.path_ops.capacity(),
            a.path_batches.capacity(),
            a.text_bytes.capacity(),
            a.text_runs.capacity(),
            a.hud_layer.capacity(),
        ]
    };
    let cap_before = caps(&arena);
    let pkt2 = scene.extract_scene(&theme, &mut arena);
    assert_eq!(pkt2.text_str(&pkt2.text_runs[0]), Some("OK"));

    let mut bad_run = pkt2.text_runs[0];
    bad_run.text_offset = 9999;
    assert_eq!(pkt2.text_str(&bad_run), None);
    let mut bad_batch = pkt2.path_batches[0];
    bad_batch.start_op = 9999;
    assert_eq!(pkt2.batch_ops(&bad_batch), None);
    // A second frame of the same size reuses every buffer: no capacity changed.
    assert_eq!(caps(&arena), cap_before);
}

#[test]
fn safe_asset_path_validation() {
    let ok = SafeAssetPath::parse("assets/meshes/cube.glb").expect("valid path");
    assert_eq!(ok.as_str(), "assets/meshes/cube.glb");

    assert_eq!(SafeAssetPath::parse(""), Err(AssetPathError::Empty));
    assert_eq!(SafeAssetPath::parse("a\0b"), Err(AssetPathError::NulByte));
    assert_eq!(
        SafeAssetPath::parse("a\\b.png"),
        Err(AssetPathError::Backslash)
    );
    assert_eq!(
        SafeAssetPath::parse("/etc/passwd"),
        Err(AssetPathError::AbsolutePath)
    );
    assert_eq!(
        SafeAssetPath::parse("C:foo.png"),
        Err(AssetPathError::AbsolutePath)
    );
    assert_eq!(
        SafeAssetPath::parse("../secret.bin"),
        Err(AssetPathError::ParentTraversal)
    );
    assert_eq!(
        SafeAssetPath::parse("a/../b.bin"),
        Err(AssetPathError::ParentTraversal)
    );
    assert_eq!(
        SafeAssetPath::parse("./local.bin"),
        Err(AssetPathError::InvalidSegment)
    );
    assert_eq!(
        SafeAssetPath::parse("a//b.bin"),
        Err(AssetPathError::InvalidSegment)
    );
}

#[test]
fn scene_budget_hard_caps() {
    assert_eq!(SceneBudget::validate_yaml_len(MAX_YAML_BYTES), Ok(()));
    assert_eq!(
        SceneBudget::validate_yaml_len(MAX_YAML_BYTES + 1),
        Err(BudgetError::YamlTooLarge)
    );
    assert_eq!(
        SceneBudget::validate_resolution(1920, 1080, 4),
        Ok(1920 * 1080 * 4)
    );
    assert_eq!(
        SceneBudget::validate_resolution(MAX_RESOLUTION_WIDTH, MAX_RESOLUTION_HEIGHT, 8),
        Ok(3840 * 2160 * 8)
    );
    assert_eq!(
        SceneBudget::validate_resolution(0, 1080, 4),
        Err(BudgetError::ZeroDimension)
    );
    assert_eq!(
        SceneBudget::validate_resolution(MAX_RESOLUTION_WIDTH + 1, 1080, 4),
        Err(BudgetError::ResolutionExceeded)
    );
    // A 4K linear `f32` RGBA frame is exactly at the cap; one more byte per pixel is over it.
    assert_eq!(
        SceneBudget::validate_resolution(MAX_RESOLUTION_WIDTH, MAX_RESOLUTION_HEIGHT, 16),
        Ok(MAX_FRAMEBUFFER_BYTES)
    );
    assert_eq!(
        SceneBudget::validate_resolution(MAX_RESOLUTION_WIDTH, MAX_RESOLUTION_HEIGHT, 17),
        Err(BudgetError::FramebufferTooLarge)
    );
    assert_eq!(SceneBudget::validate_fps(MIN_FPS), Ok(()));
    assert_eq!(SceneBudget::validate_fps(MAX_FPS), Ok(()));
    assert_eq!(SceneBudget::validate_fps(0), Err(BudgetError::InvalidFps));
    assert_eq!(
        SceneBudget::validate_fps(MAX_FPS + 1),
        Err(BudgetError::InvalidFps)
    );
    assert_eq!(SceneBudget::validate_duration_sec(MAX_DURATION_SEC), Ok(()));
    assert_eq!(
        SceneBudget::validate_duration_sec(0.0),
        Err(BudgetError::InvalidDuration)
    );
    assert_eq!(
        SceneBudget::validate_duration_sec(f64::NAN),
        Err(BudgetError::InvalidDuration)
    );
    assert_eq!(
        SceneBudget::validate_duration_sec(MAX_DURATION_SEC + 0.1),
        Err(BudgetError::InvalidDuration)
    );
    assert_eq!(SceneBudget::validate_zoom(1.0), Ok(()));
    assert_eq!(
        SceneBudget::validate_zoom(0.0),
        Err(BudgetError::InvalidZoom)
    );
    assert_eq!(
        SceneBudget::validate_zoom(f64::INFINITY),
        Err(BudgetError::InvalidZoom)
    );
    assert_eq!(
        SceneBudget::validate_cardinality(MAX_BODIES, MAX_COLLISIONS, MAX_EVENTS, MAX_PARAMS),
        Ok(())
    );
    assert_eq!(
        SceneBudget::validate_cardinality(MAX_BODIES + 1, 0, 0, 0),
        Err(BudgetError::CardinalityExceeded)
    );
}

#[test]
fn rational_time_cue_anchors_and_av_sync() {
    let f60 = CueAnchor::Frame(60);
    let pts = f60.pts_90k(60, 1, None).expect("pts");
    let smp = f60.audio_sample_48k(60, 1, None).expect("sample");
    assert_eq!(pts, 90_000);
    assert_eq!(smp, 48_000);
    assert_eq!(av_sync_drift_us(pts, smp), Ok(0));

    let r = CueAnchor::Rational { num: 3, den: 2 };
    assert_eq!(r.pts_90k(60, 1, None), Ok(135_000));
    assert_eq!(r.audio_sample_48k(60, 1, None), Ok(72_000));
    assert_eq!(
        CueAnchor::Rational { num: 1, den: 0 }.pts_90k(60, 1, None),
        Err(TimeError::ZeroDenominator)
    );

    let srt = CueAnchor::SrtCue {
        id: 1,
        offset_ms: -250,
    };
    assert_eq!(srt.pts_90k(60, 1, Some(1250)), Ok(90_000));
    assert_eq!(srt.pts_90k(60, 1, None), Err(TimeError::MissingSrtCueTime));
    assert_eq!(
        srt.pts_90k(60, 1, Some(100)),
        Err(TimeError::NegativeTimestamp)
    );
    assert_eq!(
        CueAnchor::Frame(1).pts_90k(0, 1, None),
        Err(TimeError::ZeroFps)
    );
    assert_eq!(rational_to_pts_90k(1, 0), Err(TimeError::ZeroDenominator));
    assert_eq!(
        rational_to_sample_48k(1, 0),
        Err(TimeError::ZeroDenominator)
    );
}

#[test]
fn shutter_180_substepping_and_easing() {
    assert_eq!(shutter_180_substep_ns(60, 1, 4), Ok(2_083_333));
    assert_eq!(shutter_180_substep_ns(0, 1, 4), Err(TimeError::ZeroFps));
    assert_eq!(
        shutter_180_substep_ns(60, 1, 0),
        Err(TimeError::InvalidSubsteps)
    );

    assert_eq!(Easing::Linear.eval(-0.5), 0.0);
    assert_eq!(Easing::Linear.eval(f32::NAN), 0.0);
    assert_eq!(Easing::Linear.eval(0.25), 0.25);
    assert_eq!(Easing::Linear.eval(1.5), 1.0);
    assert_eq!(Easing::Step.eval(0.5), 0.0);
    assert_eq!(Easing::Step.eval(1.0), 1.0);

    let ease = Easing::CubicBezier {
        x1: 0.42,
        y1: 0.0,
        x2: 0.58,
        y2: 1.0,
    };
    assert!((ease.eval(0.5) - 0.5).abs() < 1e-3);
    // Non-finite control points fall back to Linear instead of returning NaN.
    for bad in [f32::NAN, f32::INFINITY] {
        let e = Easing::CubicBezier {
            x1: 0.42,
            y1: bad,
            x2: 0.58,
            y2: 1.0,
        };
        assert_eq!(e.eval(0.25), 0.25);
    }
    // x1/x2 outside [0, 1] are clamped, so the curve stays monotonic in t.
    let wild = Easing::CubicBezier {
        x1: -3.0,
        y1: 0.0,
        x2: 4.0,
        y2: 1.0,
    };
    let mut prev = 0.0_f32;
    for i in 0..=100 {
        let v = wild.eval(i as f32 / 100.0);
        assert!(v.is_finite() && v >= prev - 1e-6, "i={i} v={v} prev={prev}");
        prev = v;
    }
}

#[test]
fn sovereign_palette_and_prebaked_oklab_luts() {
    let palette_pairs = [
        (
            SovereignPalette::CANVAS_BG_SRGB,
            SovereignPalette::CANVAS_BG_LINEAR,
        ),
        (
            SovereignPalette::SURFACE_BG_SRGB,
            SovereignPalette::SURFACE_BG_LINEAR,
        ),
        (
            SovereignPalette::ACCENT_AMBER_SRGB,
            SovereignPalette::ACCENT_AMBER_LINEAR,
        ),
        (
            SovereignPalette::STATUS_OK_SRGB,
            SovereignPalette::STATUS_OK_LINEAR,
        ),
        (
            SovereignPalette::STATUS_ERR_SRGB,
            SovereignPalette::STATUS_ERR_LINEAR,
        ),
        (
            SovereignPalette::ACCENT_SKY_SRGB,
            SovereignPalette::ACCENT_SKY_LINEAR,
        ),
    ];
    for (srgb, linear) in palette_pairs {
        for (ch, lin) in srgb.into_iter().zip(linear) {
            assert_eq!(linear_to_srgb_u8(srgb_u8_to_linear(ch)), ch);
            // The linear constant is the sRGB value decoded, to 6 decimals.
            assert!((lin - srgb_u8_to_linear(ch)).abs() <= 1e-6, "{ch} {lin}");
        }
    }
    assert_eq!(linear_to_srgb_u8(f32::NAN), 0);
    assert_eq!(srgb_u8_to_linear(0), 0.0);
    assert_eq!(linear_to_srgb_u8(srgb_u8_to_linear(5)), 5);

    let baked = bake_oklab_lut([[0.5, 0.0, 0.0], [0.7, 0.45, 0.45]]);
    for rgb in baked {
        for c in rgb {
            assert!(c.is_finite() && (0.0..=1.0).contains(&c));
        }
    }
    for lut in [&VIRIDIS_LUT, &CIVIDIS_LUT, &RDBU_LUT, &OKABE_ITO_LUT] {
        for rgb in lut {
            for c in rgb {
                assert!(c.is_finite() && (0.0..=1.0).contains(c));
            }
        }
    }
    for id in [LutId::Viridis, LutId::Cividis, LutId::RdBu, LutId::OkabeIto] {
        let lo = sample_lut(id, 0.0);
        let hi = sample_lut(id, 1.0);
        assert_eq!(sample_lut(id, f32::NAN), lo);
        assert_eq!(sample_lut(id, -2.0), lo);
        assert_eq!(sample_lut(id, 7.0), hi);
        assert_ne!(lo, hi);
    }

    let to_u8 = |rgb: [f32; 3]| rgb.map(linear_to_srgb_u8);
    // Every OKLab anchor converts back to its published sRGB color.
    let five: [(&[[f32; 3]; 5], &[[u8; 3]; 5], &[[f32; 3]; 256]); 3] = [
        (&VIRIDIS_ANCHORS_OKLAB, &VIRIDIS_ANCHORS_SRGB, &VIRIDIS_LUT),
        (&CIVIDIS_ANCHORS_OKLAB, &CIVIDIS_ANCHORS_SRGB, &CIVIDIS_LUT),
        (&RDBU_ANCHORS_OKLAB, &RDBU_ANCHORS_SRGB, &RDBU_LUT),
    ];
    for (lab, srgb, lut) in five {
        for (l, s) in lab.iter().zip(srgb) {
            assert_eq!(to_u8(oklab_to_linear_srgb(*l)), *s);
        }
        // Only the endpoints of a 5-anchor LUT fall exactly on an anchor.
        assert_eq!(to_u8(lut[0]), srgb[0]);
        assert_eq!(to_u8(lut[255]), srgb[4]);
    }
    for (k, (l, s)) in OKABE_ITO_ANCHORS_OKLAB
        .iter()
        .zip(&OKABE_ITO_ANCHORS_SRGB)
        .enumerate()
    {
        assert_eq!(to_u8(oklab_to_linear_srgb(*l)), *s);
        // Six anchors over 255 steps: entries 0, 51, ..., 255 are the Okabe-Ito colors.
        assert_eq!(to_u8(OKABE_ITO_LUT[k * 51]), *s, "okabe-ito anchor {k}");
    }
}

#[test]
fn oklch_chroma_bisection_ign_dithering_and_safe_zones() {
    let lab = linear_srgb_to_oklab(SovereignPalette::ACCENT_AMBER_LINEAR);
    let back = oklab_to_linear_srgb(lab);
    for (b, expected) in back.iter().zip(SovereignPalette::ACCENT_AMBER_LINEAR) {
        assert!((b - expected).abs() < 1e-4);
    }

    for l_i in 0..=20 {
        let l = l_i as f32 * 0.05;
        for c_i in 0..=10 {
            let c = c_i as f32 * 0.05;
            for h_i in -12..=12 {
                let h = (h_i as f32) * core::f32::consts::FRAC_PI_6 / 2.0;
                let mapped = oklch_to_linear_srgb_gamut_mapped(l, c, h);
                for ch in mapped {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch), "{l} {c} {h}");
                }
            }
        }
    }
    // An out-of-gamut request keeps its lightness after chroma reduction.
    let mapped = oklch_to_linear_srgb_gamut_mapped(0.7, 0.4, 2.0);
    assert!((linear_srgb_to_oklab(mapped)[0] - 0.7).abs() < 1e-3);
    // Huge finite chroma must not overflow f32 cube in bisection and collapse to neutral grey.
    let huge = oklch_to_linear_srgb_gamut_mapped(0.7, 1e38, 0.5);
    for ch in huge {
        assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
    }
    let huge_lab = linear_srgb_to_oklab(huge);
    assert!((huge_lab[0] - 0.7).abs() < 1e-2, "huge L={}", huge_lab[0]);
    let huge_chroma = (huge_lab[1] * huge_lab[1] + huge_lab[2] * huge_lab[2]).sqrt();
    assert!(
        huge_chroma > 0.05,
        "huge finite chroma collapsed to grey: rgb={huge:?}, lab={huge_lab:?}"
    );
    assert_eq!(
        oklch_to_linear_srgb_gamut_mapped(f32::NAN, 0.2, 0.0),
        [0.0, 0.0, 0.0]
    );
    let neg_c = oklch_to_linear_srgb_gamut_mapped(0.5, -0.1, 0.0);
    assert!((neg_c[0] - neg_c[1]).abs() < 1e-5);
    assert_eq!(
        oklch_to_linear_srgb_gamut_mapped(-0.5, 0.1, 0.0),
        [0.0, 0.0, 0.0]
    );
    let white = oklch_to_linear_srgb_gamut_mapped(1.5, 0.0, 0.0);
    for ch in white {
        assert!((ch - 1.0).abs() < 1e-5);
    }

    // Reference values computed independently from the contract formula in f64, rounded to f32.
    let reference = [
        ((0, 0), 0x0000_0000),
        ((1, 0), 0x3f0e_433b),
        ((0, 1), 0x3e9e_588a),
        ((31, 17), 0x3f04_d395),
        ((960, 540), 0x3f22_7864),
        ((1919, 1079), 0x3ed7_c16c),
        ((3839, 2159), 0x3f35_30ec),
    ];
    for ((x, y), bits) in reference {
        assert_eq!(ign_dither_f32(x, y).to_bits(), bits, "IGN({x}, {y})");
    }
    let mut sum = 0.0_f64;
    for y in 0..1080 {
        for x in 0..1920 {
            let d = ign_dither_f32(x, y);
            assert!((0.0..1.0).contains(&d), "IGN({x}, {y}) = {d}");
            sum += f64::from(d);
        }
    }
    let mean = sum / (1920.0 * 1080.0);
    assert!((mean - 0.5).abs() < 0.01, "IGN mean {mean}");

    assert_eq!(quantize_srgb_dithered_u8(f32::NAN, 1, 2), 0);
    for (x, y) in [(0, 0), (1, 0), (31, 17), (1919, 1079)] {
        assert_eq!(quantize_srgb_dithered_u8(0.0, x, y), 0);
        assert_eq!(quantize_srgb_dithered_u8(1.0, x, y), 255);
        // 1 LSB peak-to-peak: the output is one of the two codes around the exact value.
        for lin in [0.001_f32, 0.18, 0.5, 0.73] {
            let exact = f32::from(linear_to_srgb_u8(lin));
            let q = f32::from(quantize_srgb_dithered_u8(lin, x, y));
            assert!(
                (q - exact).abs() <= 1.0,
                "{lin} at ({x}, {y}): {q} vs {exact}"
            );
        }
    }

    let z1080 = BroadcastSafeZones::for_resolution(1920, 1080).expect("1080p");
    assert_eq!(z1080.min_stroke_px(), 2.0);
    assert!(z1080.validate_stroke_px(2.0));
    assert!(!z1080.validate_stroke_px(1.5));
    assert!(!z1080.validate_stroke_px(f32::NAN));
    assert!(z1080.contains_action(Rect2d::new(68.0, 38.0, 1784.0, 1004.0)));
    assert!(z1080.contains_title(Rect2d::new(96.0, 54.0, 1728.0, 972.0)));
    assert!(!z1080.contains_title(Rect2d::new(10.0, 10.0, 100.0, 100.0)));
    assert!(z1080.respects_bottom_reserve(Rect2d::new(100.0, 800.0, 200.0, 150.0)));
    assert!(!z1080.respects_bottom_reserve(Rect2d::new(100.0, 800.0, 200.0, 160.0)));

    let z4k = BroadcastSafeZones::for_resolution(3840, 2160).expect("4K");
    assert_eq!(z4k.min_stroke_px(), 3.0);
    assert!(z4k.validate_stroke_px(3.0));
    assert!(!z4k.validate_stroke_px(2.5));
}

#[test]
fn simd_sw_raster_stage_c_post_tone_map() {
    let mut small = [RgbaLinear::default(); 2];
    assert!(FrameTarget::new(0, 4, &mut small).is_none());
    assert!(FrameTarget::new(4, 4, &mut small).is_none());

    // `FrameTarget::new` enforces the schema caps even when the buffer is large enough.
    let uhd_w = MAX_RESOLUTION_WIDTH as usize;
    let uhd_h = MAX_RESOLUTION_HEIGHT as usize;
    let mut big = vec![RgbaLinear::default(); uhd_w * uhd_h];
    assert!(FrameTarget::new(MAX_RESOLUTION_WIDTH, MAX_RESOLUTION_HEIGHT, &mut big).is_some());
    assert!(FrameTarget::new(MAX_RESOLUTION_WIDTH + 1, 1, &mut big).is_none());
    assert!(FrameTarget::new(1, MAX_RESOLUTION_HEIGHT + 1, &mut big).is_none());

    let mut hdr_buf = vec![RgbaLinear::default(); 64 * 64];
    let mut target = FrameTarget::new(64, 64, &mut hdr_buf).expect("64x64");
    assert_eq!(target.width(), 64);
    assert_eq!(target.height(), 64);

    SimdSwRaster::clear(&mut target, RgbaLinear::new(4.0, 2.0, 1.0, 1.0));
    assert_eq!(SimdSwRaster::check_finite_hdr(&target), Ok(()));
    SimdSwRaster::apply_pbr_neutral_stage_b(&mut target);

    let amber = RgbaLinear::opaque(SovereignPalette::ACCENT_AMBER_LINEAR);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(8.0, 8.0, 32.0, 32.0), amber);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(f32::NAN, 0.0, 10.0, 10.0), amber);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(0.0, 0.0, 0.0, 10.0), amber);

    let mut rgba = vec![0u8; 64 * 64 * 4];
    assert!(!SimdSwRaster::resolve_to_rgba_u8(&target, &mut [0u8; 4]));
    assert!(SimdSwRaster::resolve_to_rgba_u8(&target, &mut rgba));

    let o = (16 * 64 + 16) * 4;
    assert!((i16::from(rgba[o]) - 0xf5).abs() <= 1);
    assert!((i16::from(rgba[o + 1]) - 0x9e).abs() <= 1);
    assert!((i16::from(rgba[o + 2]) - 0x0b).abs() <= 1);
    assert_eq!(rgba[o + 3], 255);

    // FALSIFY-VTH-001 control: the same amber composited BEFORE the tone map is visibly distorted.
    SimdSwRaster::clear(&mut target, amber);
    SimdSwRaster::apply_pbr_neutral_stage_b(&mut target);
    let mut wrong_order = vec![0u8; 64 * 64 * 4];
    assert!(SimdSwRaster::resolve_to_rgba_u8(&target, &mut wrong_order));
    assert!((0..3).any(|c| (i16::from(wrong_order[o + c]) - i16::from(rgba[o + c])).abs() > 1));
    SimdSwRaster::clear(&mut target, RgbaLinear::default());

    // Khronos PBR Neutral Stage B edge cases: NaN and negative input are black, +inf is white,
    // and a finite HDR peak stays finite and in range.
    assert_eq!(
        pbr_neutral_tonemap([f32::NAN, -1.0, f32::NEG_INFINITY]),
        [0.0; 3]
    );
    assert_eq!(pbr_neutral_tonemap([f32::INFINITY, 0.0, 0.0]), [1.0; 3]);
    let max_mapped = pbr_neutral_tonemap([f32::MAX; 3]);
    assert!(max_mapped
        .iter()
        .all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
    // Grey ramp across the HDR range is non-decreasing (up to f32 rounding near 1.0, ~1e-6)
    // and stays in [0, 1].
    let mut prev = 0.0_f32;
    let mut x = 1e-4_f32;
    while x < 1e7 {
        let v = pbr_neutral_tonemap([x; 3])[0];
        assert!(v >= prev - 1e-6 && (0.0..=1.0).contains(&v), "x={x}");
        prev = v;
        x *= 1.01;
    }
    let comp = over_linear(
        RgbaLinear::new(0.0, 0.0, 0.0, 1.0),
        RgbaLinear::new(0.5, 0.25, 0.0, 0.5),
    );
    assert!((comp.r - 0.5).abs() < 1e-6);

    target.pixels_mut()[10].r = f32::NAN;
    assert_eq!(SimdSwRaster::check_finite_hdr(&target), Err(10));
    target.pixels_mut()[10].r = f32::INFINITY;
    assert_eq!(SimdSwRaster::check_finite_hdr(&target), Err(10));
    assert_eq!(target.pixels().len(), 64 * 64);
}

#[test]
fn roi_ssim_and_worst_tile_ssim_falsifiers() {
    let mut hdr_buf = vec![RgbaLinear::default(); 64 * 64];
    let mut target = FrameTarget::new(64, 64, &mut hdr_buf).expect("64x64");
    SimdSwRaster::clear(
        &mut target,
        RgbaLinear::opaque(SovereignPalette::SURFACE_BG_LINEAR),
    );
    SimdSwRaster::fill_rect_linear(
        &mut target,
        Rect2d::new(8.0, 8.0, 32.0, 32.0),
        RgbaLinear::opaque(SovereignPalette::ACCENT_SKY_LINEAR),
    );
    let mut rgba_a = vec![0u8; 64 * 64 * 4];
    assert!(SimdSwRaster::resolve_to_rgba_u8(&target, &mut rgba_a));

    let roi = Rect2d::new(8.0, 8.0, 32.0, 32.0);
    assert!((roi_ssim(&rgba_a, &rgba_a, 64, 64, roi) - 1.0).abs() < 1e-9);
    assert!((worst_tile_ssim_64(&rgba_a, &rgba_a, 64, 64) - 1.0).abs() < 1e-9);

    let mut rgba_b = rgba_a.clone();
    for ch in rgba_b.as_chunks_mut::<4>().0 {
        ch[0] = 255 - ch[0];
        ch[1] = 255 - ch[1];
        ch[2] = 255 - ch[2];
    }
    assert!(roi_ssim(&rgba_a, &rgba_b, 64, 64, roi) < 0.97);
    assert!(worst_tile_ssim_64(&rgba_a, &rgba_b, 64, 64) < 0.90);

    assert_eq!(roi_ssim(&[], &rgba_a, 64, 64, roi), 0.0);
    assert_eq!(
        roi_ssim(
            &rgba_a,
            &rgba_a,
            64,
            64,
            Rect2d::new(f32::NAN, 0.0, 4.0, 4.0)
        ),
        0.0
    );
    assert_eq!(
        roi_ssim(&rgba_a, &rgba_a, 64, 64, Rect2d::new(10.0, 10.0, 0.0, 4.0)),
        0.0
    );
    assert_eq!(worst_tile_ssim_64(&rgba_a, &rgba_a, 0, 64), 0.0);
    assert_eq!(worst_tile_ssim_64(&[], &[], u32::MAX, 64), 0.0);
    assert_eq!(worst_tile_ssim_64(&[], &[], u32::MAX, u32::MAX), 0.0);
}

#[test]
fn safe_zones_match_contract_tables_and_refuse_degenerate_frames() {
    let z = BroadcastSafeZones::for_resolution(1920, 1080).expect("1080p");
    // contracts/visual-theme-v1.yaml bounds_1080p: action [68,38,1852,1042],
    // title [96,54,1824,1026], bottom reserve 950.
    assert_eq!(z.action_safe(), Rect2d::new(68.0, 38.0, 1784.0, 1004.0));
    assert_eq!(z.title_safe(), Rect2d::new(96.0, 54.0, 1728.0, 972.0));
    assert_eq!(z.bottom_reserve_max_y(), 950.0);
    let z = BroadcastSafeZones::for_resolution(3840, 2160).expect("4K");
    // bounds_4k: action [135,76,3705,2084], title [192,108,3648,2052], bottom 1900.
    assert_eq!(z.action_safe(), Rect2d::new(135.0, 76.0, 3570.0, 2008.0));
    assert_eq!(z.title_safe(), Rect2d::new(192.0, 108.0, 3456.0, 1944.0));
    assert_eq!(z.bottom_reserve_max_y(), 1900.0);

    for k in 1..=240_u32 {
        let r = BroadcastSafeZones::for_resolution(16 * k, 9 * k);
        if matches!(k, 1 | 2 | 4) {
            assert_eq!(r, Err(BudgetError::SafeZoneDegenerate), "k={k}");
            continue;
        }
        let z = r.unwrap_or_else(|e| panic!("k={k}: {e:?}"));
        let (a, t) = (z.action_safe(), z.title_safe());
        assert!(a.x > 0.0 && a.y > 0.0, "k={k}");
        assert!(t.x > a.x && t.y > a.y, "k={k}");
        assert!(t.right() < a.right() && t.bottom() < a.bottom(), "k={k}");
        assert!(
            a.right() < (16 * k) as f32 && a.bottom() < (9 * k) as f32,
            "k={k}"
        );
        // bottom_reserve_max_y == floor(0.88 * H), checked in integers.
        let bottom = z.bottom_reserve_max_y() as u32;
        assert_eq!(bottom as f32, z.bottom_reserve_max_y(), "k={k}");
        assert!(
            bottom * 100 <= 88 * 9 * k && 88 * 9 * k < (bottom + 1) * 100,
            "k={k}"
        );
        assert!(z.contains_title(t) && z.contains_action(a) && z.contains_action(t));
    }
    assert_eq!(
        BroadcastSafeZones::for_resolution(1920, 1200),
        Err(BudgetError::NotSixteenByNine)
    );
    assert_eq!(
        BroadcastSafeZones::for_resolution(0, 0),
        Err(BudgetError::ZeroDimension)
    );
    assert_eq!(
        BroadcastSafeZones::for_resolution(16 * 241, 9 * 241),
        Err(BudgetError::ResolutionExceeded)
    );
    assert!(ResolvedTheme::sovereign_default(1920, 1200).is_err());

    // No tolerance: half a pixel past an edge is outside.
    let z = BroadcastSafeZones::for_resolution(1920, 1080).expect("1080p");
    assert!(z.respects_bottom_reserve(Rect2d::new(100.0, 800.0, 200.0, 150.0)));
    assert!(!z.respects_bottom_reserve(Rect2d::new(100.0, 800.0, 200.0, 150.5)));
    assert!(!z.respects_bottom_reserve(Rect2d::new(100.0, -1.0, 200.0, 10.0)));
    assert!(!z.respects_bottom_reserve(Rect2d::new(100.0, f32::NAN, 200.0, 10.0)));
    assert!(!z.contains_title(Rect2d::new(95.5, 54.0, 10.0, 10.0)));
    assert!(!z.contains_title(Rect2d::new(1814.5, 54.0, 10.0, 10.0)));
    assert!(!z.contains_title(Rect2d::new(100.0, 100.0, -5.0, 10.0)));
    assert!(!z.contains_title(Rect2d::new(100.0, 100.0, f32::INFINITY, 10.0)));
    assert!(!z.contains_action(Rect2d::new(f32::NAN, 100.0, 5.0, 10.0)));
}

#[test]
fn stroke_and_text_floors() {
    let z1080 = BroadcastSafeZones::for_resolution(1920, 1080).expect("1080p");
    let z720 = BroadcastSafeZones::for_resolution(1280, 720).expect("720p");
    let z1440 = BroadcastSafeZones::for_resolution(2560, 1440).expect("1440p");
    let z4k = BroadcastSafeZones::for_resolution(3840, 2160).expect("4K");
    for z in [z720, z1080] {
        assert_eq!(z.min_stroke_px(), 2.0);
        assert_eq!(z.min_text_px(false), 22.0);
        assert_eq!(z.min_text_px(true), 18.0);
    }
    for z in [z1440, z4k] {
        assert_eq!(z.min_stroke_px(), 3.0);
        assert_eq!(z.min_text_px(false), 44.0);
        assert_eq!(z.min_text_px(true), 36.0);
    }
    assert!(z1080.validate_text_px(22.0, false));
    assert!(!z1080.validate_text_px(21.9, false));
    assert!(z1080.validate_text_px(18.0, true));
    assert!(!z1080.validate_text_px(17.9, true));
    assert!(!z1080.validate_text_px(f32::NAN, true));
    assert!(!z4k.validate_text_px(43.9, false));
    assert!(!z4k.validate_text_px(35.9, true));
    assert!(!z4k.validate_stroke_px(2.99));
    assert!(!z4k.validate_stroke_px(f32::INFINITY));
    assert!(z4k.validate_stroke_px(3.0));
}

fn invalid(item: PacketItem, index: usize, rule: &'static str) -> Result<(), PacketError> {
    Err(PacketError::Invalid { item, index, rule })
}

#[test]
#[allow(clippy::too_many_lines)]
fn scene_packet_validate_enforces_every_written_rule() {
    let mut scene = DemoScene::new();
    scene.reset(3);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = theme.safe_zones;
    let mut arena = ScenePacketArena::new();
    let good = scene.extract_scene(&theme, &mut arena);
    assert_eq!(good.validate(&z), Ok(()));

    // Header resolution.
    let z4k = BroadcastSafeZones::for_resolution(3840, 2160).expect("4K");
    assert_eq!(
        good.validate(&z4k),
        invalid(PacketItem::Header, 0, "resolution differs from safe zones")
    );

    // Camera.
    let cams = [
        (
            CameraRig {
                eye: [f32::NAN, 0.0, 0.0],
                ..CameraRig::default()
            },
            "non-finite camera vector",
        ),
        (
            CameraRig {
                up: [0.0; 3],
                ..CameraRig::default()
            },
            "zero up vector",
        ),
        (
            CameraRig {
                eye: [0.0; 3],
                target: [0.0; 3],
                ..CameraRig::default()
            },
            "eye equals target",
        ),
        (
            CameraRig {
                fov_y_rad: 0.0,
                ..CameraRig::default()
            },
            "fov_y_rad outside (0, pi)",
        ),
        (
            CameraRig {
                fov_y_rad: core::f32::consts::PI,
                ..CameraRig::default()
            },
            "fov_y_rad outside (0, pi)",
        ),
        (
            CameraRig {
                near: 0.0,
                ..CameraRig::default()
            },
            "near/far not 0 < near < far",
        ),
        (
            CameraRig {
                far: 0.05,
                ..CameraRig::default()
            },
            "near/far not 0 < near < far",
        ),
        (
            CameraRig {
                far: f32::INFINITY,
                ..CameraRig::default()
            },
            "near/far not 0 < near < far",
        ),
        (
            CameraRig {
                zoom: 0.0,
                ..CameraRig::default()
            },
            "zoom not finite and > 0",
        ),
        (
            CameraRig {
                zoom: f32::NAN,
                ..CameraRig::default()
            },
            "zoom not finite and > 0",
        ),
    ];
    for (camera, rule) in cams {
        let p = ScenePacketRef { camera, ..good };
        assert_eq!(p.validate(&z), invalid(PacketItem::Camera, 0, rule));
    }

    // 3D instances.
    let base3 = good.instances_3d[0];
    let mut t = base3.transform;
    t[5] = f32::INFINITY;
    let bad3 = [
        (
            Instance3d {
                transform: t,
                ..base3
            },
            "non-finite transform",
        ),
        (
            Instance3d {
                base_color: RgbaLinear::new(-0.1, 0.0, 0.0, 1.0),
                ..base3
            },
            "invalid color",
        ),
        (
            Instance3d {
                base_color: RgbaLinear::new(0.1, 0.0, 0.0, 1.5),
                ..base3
            },
            "invalid color",
        ),
        (
            Instance3d {
                metallic: 1.01,
                ..base3
            },
            "metallic outside [0, 1]",
        ),
        (
            Instance3d {
                roughness: 0.03,
                ..base3
            },
            "roughness outside [0.04, 1]",
        ),
        (
            Instance3d {
                roughness: f32::NAN,
                ..base3
            },
            "roughness outside [0.04, 1]",
        ),
    ];
    for (inst, rule) in bad3 {
        let v = [base3, inst];
        let p = ScenePacketRef {
            instances_3d: &v,
            ..good
        };
        assert_eq!(p.validate(&z), invalid(PacketItem::Instance3d, 1, rule));
    }

    // Lights.
    let base_l = good.lights[0];
    let bad_l = [
        (
            Light {
                position: [0.0, f32::NAN, 0.0],
                ..base_l
            },
            "non-finite position",
        ),
        (
            Light {
                direction: [0.0; 3],
                ..base_l
            },
            "direction not finite and non-zero",
        ),
        (
            Light {
                intensity: -1.0,
                ..base_l
            },
            "intensity not finite and >= 0",
        ),
        (
            Light {
                color: RgbaLinear::new(f32::NAN, 1.0, 1.0, 1.0),
                ..base_l
            },
            "invalid color",
        ),
    ];
    for (light, rule) in bad_l {
        let v = [light];
        let p = ScenePacketRef { lights: &v, ..good };
        assert_eq!(p.validate(&z), invalid(PacketItem::Light, 0, rule));
    }
    // A non-unit direction is accepted; renderers normalize it.
    let v = [Light {
        direction: [0.0, -3.0, 0.0],
        ..base_l
    }];
    assert_eq!(ScenePacketRef { lights: &v, ..good }.validate(&z), Ok(()));

    // 2D instances.
    let base2 = good.instances_2d[0];
    let bad2 = [
        (
            Instance2d {
                rect: Rect2d::new(0.0, 0.0, -1.0, 1.0),
                ..base2
            },
            "invalid rect",
        ),
        (
            Instance2d {
                shape: Shape2d::RoundedRect { radius: -1.0 },
                ..base2
            },
            "radius not finite and >= 0",
        ),
        (
            Instance2d {
                shape: Shape2d::Line {
                    x2: f32::NAN,
                    y2: 0.0,
                    stroke_px: 2.0,
                },
                ..base2
            },
            "non-finite line end",
        ),
        (
            Instance2d {
                shape: Shape2d::Line {
                    x2: 10.0,
                    y2: 0.0,
                    stroke_px: 1.5,
                },
                ..base2
            },
            "stroke below 4:2:0 floor",
        ),
        (
            Instance2d {
                color: RgbaLinear::new(0.0, 0.0, 0.0, -0.1),
                ..base2
            },
            "invalid color",
        ),
    ];
    for (inst, rule) in bad2 {
        let v = [inst];
        let p = ScenePacketRef {
            instances_2d: &v,
            ..good
        };
        assert_eq!(p.validate(&z), invalid(PacketItem::Instance2d, 0, rule));
    }

    // Path batches.
    let base_b = good.path_batches[0];
    let bad_ops = [
        PathOp::MoveTo(0.0, 0.0),
        PathOp::QuadTo(1.0, f32::NAN, 2.0, 2.0),
    ];
    let p = ScenePacketRef {
        path_ops: &bad_ops,
        ..good
    };
    let v = [crate::PathBatch {
        start_op: 0,
        op_count: 2,
        ..base_b
    }];
    let p = ScenePacketRef {
        path_batches: &v,
        ..p
    };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::PathBatch, 0, "non-finite path coordinate")
    );
    // Every coordinate of MoveTo and LineTo is checked, not only QuadTo's.
    for (i, op) in [
        PathOp::MoveTo(f32::NAN, 0.0),
        PathOp::MoveTo(0.0, f32::INFINITY),
        PathOp::LineTo(f32::NEG_INFINITY, 1.0),
        PathOp::LineTo(1.0, f32::NAN),
    ]
    .into_iter()
    .enumerate()
    {
        let ops = [PathOp::MoveTo(0.0, 0.0), op, PathOp::Close];
        let v = [crate::PathBatch {
            start_op: 0,
            op_count: 3,
            ..base_b
        }];
        let p = ScenePacketRef {
            path_ops: &ops,
            path_batches: &v,
            ..good
        };
        assert_eq!(
            p.validate(&z),
            invalid(PacketItem::PathBatch, 0, "non-finite path coordinate"),
            "case {i}: {op:?}"
        );
        // Control: the same batch with finite coordinates passes.
        let ok_ops = [
            PathOp::MoveTo(0.0, 0.0),
            PathOp::LineTo(1.0, 1.0),
            PathOp::Close,
        ];
        let p = ScenePacketRef {
            path_ops: &ok_ops,
            ..p
        };
        assert_eq!(p.validate(&z), Ok(()), "case {i} control");
    }
    let bad_b = [
        (
            crate::PathBatch {
                op_count: 99,
                ..base_b
            },
            "op range out of bounds",
        ),
        (
            crate::PathBatch {
                stroke_px: 1.9,
                ..base_b
            },
            "stroke below 4:2:0 floor",
        ),
        (
            crate::PathBatch {
                fill_color: Some(RgbaLinear::new(0.0, 0.0, 0.0, 2.0)),
                ..base_b
            },
            "invalid color",
        ),
    ];
    for (batch, rule) in bad_b {
        let v = [batch];
        let p = ScenePacketRef {
            path_batches: &v,
            ..good
        };
        assert_eq!(p.validate(&z), invalid(PacketItem::PathBatch, 0, rule));
    }

    // Text runs.
    let base_t = good.text_runs[0];
    let bad_t = [
        (
            crate::TextRun {
                text_len: 99,
                ..base_t
            },
            "text range out of bounds or not UTF-8",
        ),
        (
            crate::TextRun {
                x: f32::INFINITY,
                ..base_t
            },
            "non-finite position",
        ),
        (
            crate::TextRun {
                size_px: 17.0,
                ..base_t
            },
            "text below size floor",
        ),
        (
            crate::TextRun {
                size_px: 20.0,
                monospace: false,
                ..base_t
            },
            "text below size floor",
        ),
    ];
    for (run, rule) in bad_t {
        let v = [run];
        let p = ScenePacketRef {
            text_runs: &v,
            ..good
        };
        assert_eq!(p.validate(&z), invalid(PacketItem::TextRun, 0, rule));
    }
    let not_utf8 = [0xff_u8, 0xfe];
    let p = ScenePacketRef {
        text_bytes: &not_utf8,
        ..good
    };
    assert_eq!(
        p.validate(&z),
        invalid(
            PacketItem::TextRun,
            0,
            "text range out of bounds or not UTF-8"
        )
    );

    // HUD items.
    let base_h = good.hud_layer[0];
    let bad_h = [
        (
            HudItem {
                rect: Rect2d::new(95.0, 54.0, 100.0, 50.0),
                ..base_h
            },
            "outside title-safe",
        ),
        (
            HudItem {
                rect: Rect2d::new(100.0, 940.0, 100.0, 20.0),
                ..base_h
            },
            "inside bottom player reserve",
        ),
        (
            HudItem {
                border_px: 1.0,
                ..base_h
            },
            "border below 4:2:0 floor",
        ),
        (
            HudItem {
                border_color: RgbaLinear::new(0.0, f32::INFINITY, 0.0, 1.0),
                ..base_h
            },
            "invalid color",
        ),
        (
            HudItem {
                label_run: Some(1),
                ..base_h
            },
            "label_run out of range",
        ),
    ];
    for (hud, rule) in bad_h {
        let v = [hud];
        let p = ScenePacketRef {
            hud_layer: &v,
            ..good
        };
        assert_eq!(p.validate(&z), invalid(PacketItem::HudItem, 0, rule));
    }
    let v = [HudItem {
        border_px: 0.0,
        label_run: None,
        ..base_h
    }];
    assert_eq!(
        ScenePacketRef {
            hud_layer: &v,
            ..good
        }
        .validate(&z),
        Ok(())
    );

    assert_eq!(
        format!(
            "{}",
            PacketError::Invalid {
                item: PacketItem::TextRun,
                index: 2,
                rule: "text below size floor"
            }
        ),
        "TextRun[2]: text below size floor"
    );
    assert_eq!(
        format!("{}", PacketError::IndexOverflow),
        "packet index exceeds u32"
    );
    assert_eq!(crate::packet::to_u32(u32::MAX as usize), Ok(u32::MAX));
    assert_eq!(
        crate::packet::to_u32(u32::MAX as usize + 1),
        Err(PacketError::IndexOverflow)
    );
}

#[test]
fn av_sync_within_contract_over_one_hour_at_every_rate() {
    // contracts/visual-theme-v1.yaml: |A/V drift| <= 15 ms over a 3600 s timeline. Checked
    // exactly in integers: each side is off by at most half a tick, so
    // |pts / 90000 - smp / 48000| <= 1/180000 + 1/96000 s, i.e.
    // |pts * 48000 - smp * 90000| <= 24000 + 45000.
    let rates: [(u64, u64); 8] = [
        (24_000, 1001),
        (24, 1),
        (25, 1),
        (30_000, 1001),
        (30, 1),
        (50, 1),
        (60_000, 1001),
        (60, 1),
    ];
    for (num, den) in rates {
        let frames = 3600 * num / den;
        for f in 0..=frames {
            let a = CueAnchor::Frame(f);
            let pts = a.pts_90k(num, den, None).expect("pts");
            let smp = a.audio_sample_48k(num, den, None).expect("smp");
            let err = (i128::from(pts) * 48_000 - i128::from(smp) * 90_000).abs();
            assert!(err <= 69_000, "{num}/{den} frame {f}: {err}");
            let drift = av_sync_drift_us(pts, smp).expect("drift fits i64");
            assert!(drift.abs() <= 15_000, "{num}/{den} frame {f}: {drift} us");
        }
    }
    assert_eq!(av_sync_drift_us(90_000, 0), Ok(1_000_000));
    assert_eq!(av_sync_drift_us(0, 48_000), Ok(-1_000_000));
}

#[test]
fn timeline_overflow_is_reported_not_wrapped() {
    assert_eq!(
        CueAnchor::Frame(u64::MAX).pts_90k(60, 2, None),
        Err(TimeError::Overflow)
    );
    assert_eq!(
        CueAnchor::Rational {
            num: u64::MAX,
            den: 1
        }
        .pts_90k(60, 1, None),
        Err(TimeError::Overflow)
    );
    assert_eq!(
        CueAnchor::Rational {
            num: u64::MAX,
            den: 1
        }
        .audio_sample_48k(60, 1, None),
        Err(TimeError::Overflow)
    );
    assert_eq!(
        CueAnchor::SrtCue {
            id: 1,
            offset_ms: 1
        }
        .pts_90k(60, 1, Some(u64::MAX)),
        Err(TimeError::Overflow)
    );
    assert_eq!(
        shutter_180_substep_ns(1, u64::MAX, 1),
        Err(TimeError::Overflow)
    );
    assert_eq!(av_sync_drift_us(u64::MAX, 0), Err(TimeError::Overflow));
    assert_eq!(av_sync_drift_us(0, u64::MAX), Err(TimeError::Overflow));
}

/// Grey test card: `v(x, y) = (4x + 3y) mod 256`, optionally with the `[20, 24)^2` block inverted.
fn ssim_card(defect: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64_u32 {
        for x in 0..64_u32 {
            let mut v = ((x * 4 + y * 3) % 256) as u8;
            if defect && (20..24).contains(&x) && (20..24).contains(&y) {
                v = 255 - v;
            }
            out.extend_from_slice(&[v, v, v, 255]);
        }
    }
    out
}

#[test]
fn roi_ssim_is_windowed() {
    let a = ssim_card(false);
    let b = ssim_card(true);
    // Reference values from an independent implementation of the documented windowing.
    // Whole frame: 225 windows. A single global window would give 0.99920, hiding the defect.
    let full = roi_ssim(&a, &b, 64, 64, Rect2d::new(0.0, 0.0, 64.0, 64.0));
    assert!((full - 0.988_025_311_460_699_4).abs() < 1e-12, "{full}");
    // 13x6 ROI around the defect: three 8x6 windows (last one edge-aligned).
    let local = roi_ssim(&a, &b, 64, 64, Rect2d::new(18.0, 18.0, 13.0, 6.0));
    assert!((local - 0.440_711_554_445_793_8).abs() < 1e-12, "{local}");
    // An ROI that misses the defect is identical.
    assert_eq!(
        roi_ssim(&a, &b, 64, 64, Rect2d::new(0.0, 0.0, 13.0, 6.0)),
        1.0
    );
    // A 1x1 ROI is one 1x1 window.
    assert_eq!(
        roi_ssim(&a, &a, 64, 64, Rect2d::new(5.0, 5.0, 1.0, 1.0)),
        1.0
    );
    // The worst 64x64 tile is the whole frame here.
    assert_eq!(worst_tile_ssim_64(&a, &b, 64, 64), full);
}

#[test]
fn raster_clips_at_frame_edges_and_tiles_partial_frames() {
    let mut buf = vec![RgbaLinear::default(); 10 * 6];
    let mut target = FrameTarget::new(10, 6, &mut buf).expect("10x6");
    let white = RgbaLinear::new(1.0, 1.0, 1.0, 1.0);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(7.5, 4.0, 100.0, 100.0), white);
    for y in 0..6 {
        for x in 0..10 {
            let hit = target.pixels()[y * 10 + x].a == 1.0;
            assert_eq!(hit, x >= 7 && y >= 4, "({x}, {y})");
        }
    }
    SimdSwRaster::clear(&mut target, RgbaLinear::default());
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(-5.0, -5.0, 6.5, 6.0), white);
    for y in 0..6 {
        for x in 0..10 {
            let hit = target.pixels()[y * 10 + x].a == 1.0;
            assert_eq!(hit, x < 1 && y < 1, "({x}, {y})");
        }
    }

    // 100x70 frame: tiles are 64x64, 36x64, 64x6 and 36x6. Damage only the 36x6 corner tile.
    let (w, h) = (100_u32, 70_u32);
    let a: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let v = ((i % w) * 2 + (i / w) * 3) as u8;
            [v, v, v, 255]
        })
        .collect();
    let mut b = a.clone();
    for y in 64..70 {
        for x in 64..100 {
            let o = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                b[o + c] = 255 - b[o + c];
            }
        }
    }
    let corner = roi_ssim(&a, &b, w, h, Rect2d::new(64.0, 64.0, 36.0, 6.0));
    assert!(corner < 0.5, "{corner}");
    assert_eq!(worst_tile_ssim_64(&a, &b, w, h), corner);
    assert_eq!(
        roi_ssim(&a, &b, w, h, Rect2d::new(0.0, 0.0, 64.0, 64.0)),
        1.0
    );
}

#[test]
fn append_span_refuses_every_u32_overflow() {
    use crate::packet::{append_span, AppendSpan};
    let max = u32::MAX as usize;
    let span = |offset, len, index| Ok(AppendSpan { offset, len, index });
    assert_eq!(append_span(3, 4, 5), span(3, 4, 5));
    // The largest accepted values: the end offset is exactly u32::MAX.
    assert_eq!(
        append_span(max - 1, 1, max),
        span(u32::MAX - 1, 1, u32::MAX)
    );
    assert_eq!(append_span(max, 0, 0), span(u32::MAX, 0, 0));
    assert_eq!(append_span(0, max, 0), span(0, u32::MAX, 0));
    // The end offset `cur + add` overflows u32 even though each part fits.
    assert_eq!(append_span(max, 1, 0), Err(PacketError::IndexOverflow));
    assert_eq!(append_span(1, max, 0), Err(PacketError::IndexOverflow));
    assert_eq!(
        append_span(max / 2 + 1, max / 2 + 1, 0),
        Err(PacketError::IndexOverflow)
    );
    // A part that does not fit u32 on its own (only representable on 64-bit targets).
    if let Ok(over) = usize::try_from(u64::from(u32::MAX) + 1) {
        assert_eq!(append_span(over, 0, 0), Err(PacketError::IndexOverflow));
        assert_eq!(append_span(0, over, 0), Err(PacketError::IndexOverflow));
        assert_eq!(append_span(0, 0, over), Err(PacketError::IndexOverflow));
    }
}

#[test]
fn arena_appends_report_index_overflow_and_leave_the_arena_unchanged() {
    let white = RgbaLinear::new(1.0, 1.0, 1.0, 1.0);
    let mut arena = ScenePacketArena::new();
    assert_eq!(
        arena.push_text_run(1.0, 2.0, 22.0, white, false, "ab"),
        Ok(0)
    );
    assert_eq!(
        arena.push_text_run(1.0, 2.0, 22.0, white, true, "cde"),
        Ok(1)
    );
    assert_eq!(
        (arena.text_runs[1].text_offset, arena.text_runs[1].text_len),
        (2, 3)
    );
    let ops = [PathOp::MoveTo(0.0, 0.0), PathOp::LineTo(4.0, 4.0)];
    assert_eq!(arena.push_path_batch(&ops, 2.0, white, None), Ok(0));
    assert_eq!(
        arena.push_path_batch(&ops[..1], 2.0, white, Some(white)),
        Ok(1)
    );
    assert_eq!(
        (
            arena.path_batches[1].start_op,
            arena.path_batches[1].op_count
        ),
        (2, 1)
    );

    let before = arena.clone();
    let run = arena.text_runs[0];
    let batch = arena.path_batches[0];
    let max = u32::MAX as usize;
    let (bytes, runs) = (arena.text_bytes.len(), arena.text_runs.len());
    let (op_len, batches) = (arena.path_ops.len(), arena.path_batches.len());

    // End offset past u32::MAX: the text bytes are not appended and no run is pushed.
    assert_eq!(
        arena.push_text_run_at(max, runs, run, "x"),
        Err(PacketError::IndexOverflow)
    );
    assert_eq!(arena, before);
    assert_eq!(
        arena.push_path_batch_at(max, batches, batch, &ops),
        Err(PacketError::IndexOverflow)
    );
    assert_eq!(arena, before);
    if let Ok(over) = usize::try_from(u64::from(u32::MAX) + 1) {
        // Run or batch index past u32::MAX.
        assert_eq!(
            arena.push_text_run_at(bytes, over, run, "x"),
            Err(PacketError::IndexOverflow)
        );
        assert_eq!(arena, before);
        assert_eq!(
            arena.push_path_batch_at(op_len, over, batch, &ops),
            Err(PacketError::IndexOverflow)
        );
        assert_eq!(arena, before);
    }

    // Control: with the arena's real lengths the seam appends exactly like the public API.
    let mut via_api = arena.clone();
    assert_eq!(
        via_api.push_text_run(1.0, 2.0, 22.0, white, false, "fg"),
        Ok(2)
    );
    assert_eq!(arena.push_text_run_at(bytes, runs, run, "fg"), Ok(2));
    assert_eq!(arena.text_runs[2].text_offset, 5);
    assert_eq!(arena.text_bytes, via_api.text_bytes);
    assert_eq!(
        arena.push_path_batch_at(op_len, batches, batch, &ops),
        Ok(2)
    );
    assert_eq!(arena.path_batches[2].start_op, 3);
    assert_eq!(arena.path_ops.len(), 5);
}

#[test]
fn linear_srgb_to_oklab_clamps_input_and_maps_nan_to_zero() {
    let base = linear_srgb_to_oklab([0.0, 0.5, 0.25]);
    // NaN converts as 0.0.
    assert_eq!(linear_srgb_to_oklab([f32::NAN, 0.5, 0.25]), base);
    assert_eq!(
        linear_srgb_to_oklab([f32::NAN; 3]),
        linear_srgb_to_oklab([0.0; 3])
    );
    // Below-range input converts as 0.0, above-range and HDR input as 1.0.
    assert_eq!(linear_srgb_to_oklab([-3.0, 0.5, 0.25]), base);
    assert_eq!(
        linear_srgb_to_oklab([7.0, 0.5, f32::INFINITY]),
        linear_srgb_to_oklab([1.0, 0.5, 1.0])
    );
    assert_eq!(linear_srgb_to_oklab([f32::NEG_INFINITY, 0.5, 0.25]), base);
    // Clamping keeps the output finite and in the OKLab range of the unit cube.
    for rgb in [[f32::NAN; 3], [1e30; 3], [-1e30; 3], [f32::INFINITY; 3]] {
        let lab = linear_srgb_to_oklab(rgb);
        assert!(lab.iter().all(|c| c.is_finite()), "{rgb:?} -> {lab:?}");
        assert!((0.0..=1.0 + 1e-6).contains(&lab[0]), "{rgb:?} -> {lab:?}");
    }
    // White: L is 1, a and b are 0.
    let white = linear_srgb_to_oklab([5.0; 3]);
    assert!((white[0] - 1.0).abs() < 1e-4 && white[1].abs() < 1e-4 && white[2].abs() < 1e-4);
}

#[test]
fn safe_zones_are_reachable_only_through_for_resolution() {
    // The theme's zones are the validated ones, and the getters expose them read-only.
    let theme = ResolvedTheme::sovereign_default(1280, 720).expect("720p");
    let z = BroadcastSafeZones::for_resolution(1280, 720).expect("720p");
    assert_eq!(theme.safe_zones, z);
    assert_eq!((z.width(), z.height()), (1280, 720));
    // 3.5% and 5% margins rounded inward: ceil(44.8) = 45, ceil(25.2) = 26, ceil(64) = 64,
    // ceil(36) = 36; right/bottom edges floor(1235.2) = 1235, floor(694.8) = 694, 1216, 684.
    assert_eq!(z.action_safe(), Rect2d::new(45.0, 26.0, 1190.0, 668.0));
    assert_eq!(z.title_safe(), Rect2d::new(64.0, 36.0, 1152.0, 648.0));
    assert_eq!(z.bottom_reserve_max_y(), 633.0);
}

#[test]
fn scene_budget_rejects_each_field_on_its_own() {
    assert_eq!(
        SceneBudget::validate_resolution(1920, 0, 4),
        Err(BudgetError::ZeroDimension)
    );
    assert_eq!(
        SceneBudget::validate_resolution(1920, 1080, 0),
        Err(BudgetError::ZeroDimension)
    );
    assert_eq!(
        SceneBudget::validate_resolution(1920, MAX_RESOLUTION_HEIGHT + 1, 4),
        Err(BudgetError::ResolutionExceeded)
    );
    assert_eq!(
        SceneBudget::validate_resolution(1920, 1080, u32::MAX),
        Err(BudgetError::FramebufferTooLarge)
    );
    for (b, c, e, p) in [
        (0, MAX_COLLISIONS + 1, 0, 0),
        (0, 0, MAX_EVENTS + 1, 0),
        (0, 0, 0, MAX_PARAMS + 1),
    ] {
        assert_eq!(
            SceneBudget::validate_cardinality(b, c, e, p),
            Err(BudgetError::CardinalityExceeded),
            "{b} {c} {e} {p}"
        );
    }
    for d in [f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert_eq!(
            SceneBudget::validate_duration_sec(d),
            Err(BudgetError::InvalidDuration),
            "{d}"
        );
    }
    assert_eq!(SceneBudget::validate_duration_sec(0.001), Ok(()));
    for z in [f64::NAN, -1.0, f64::NEG_INFINITY] {
        assert_eq!(
            SceneBudget::validate_zoom(z),
            Err(BudgetError::InvalidZoom),
            "{z}"
        );
    }
}

#[test]
fn time_conversions_reject_a_zero_frame_rate_denominator() {
    assert_eq!(
        CueAnchor::Frame(1).pts_90k(60, 0, None),
        Err(TimeError::ZeroFps)
    );
    assert_eq!(
        CueAnchor::Frame(1).audio_sample_48k(0, 1, None),
        Err(TimeError::ZeroFps)
    );
    assert_eq!(
        CueAnchor::Rational { num: 1, den: 0 }.audio_sample_48k(60, 1, None),
        Err(TimeError::ZeroDenominator)
    );
    assert_eq!(
        CueAnchor::SrtCue {
            id: 1,
            offset_ms: 0
        }
        .audio_sample_48k(60, 1, None),
        Err(TimeError::MissingSrtCueTime)
    );
    assert_eq!(shutter_180_substep_ns(60, 0, 4), Err(TimeError::ZeroFps));
    // The SRT cue id does not enter the conversion.
    assert_eq!(
        CueAnchor::SrtCue {
            id: 99,
            offset_ms: 0
        }
        .pts_90k(60, 1, Some(1000)),
        Ok(90_000)
    );
}

#[test]
fn non_finite_and_out_of_range_inputs_follow_their_documented_mapping() {
    // Easing: t is clamped to [0, 1], infinities included (+inf -> 1.0, -inf -> 0.0); NaN -> 0.0.
    let cubic = Easing::CubicBezier {
        x1: 0.42,
        y1: 0.0,
        x2: 0.58,
        y2: 1.0,
    };
    for e in [Easing::Linear, Easing::Step, cubic] {
        assert_eq!(e.eval(f32::INFINITY), 1.0, "{e:?}");
        assert_eq!(e.eval(f32::INFINITY), e.eval(7.0), "{e:?}");
        assert_eq!(e.eval(f32::NEG_INFINITY), 0.0, "{e:?}");
        assert_eq!(e.eval(f32::NAN), 0.0, "{e:?}");
        assert_eq!(e.eval(-1.0), 0.0, "{e:?}");
        assert_eq!(e.eval(2.0), 1.0, "{e:?}");
    }
    // sample_lut: t is clamped the same way (+inf -> entry 255, -inf -> entry 0); NaN -> entry 0.
    for (id, lut) in [
        (LutId::Viridis, &VIRIDIS_LUT),
        (LutId::Cividis, &CIVIDIS_LUT),
        (LutId::RdBu, &RDBU_LUT),
        (LutId::OkabeIto, &OKABE_ITO_LUT),
    ] {
        assert_eq!(sample_lut(id, f32::INFINITY), lut[255], "{id:?}");
        assert_eq!(sample_lut(id, f32::INFINITY), sample_lut(id, 7.0), "{id:?}");
        assert_ne!(sample_lut(id, f32::INFINITY), lut[0], "{id:?}");
        assert_eq!(sample_lut(id, f32::NEG_INFINITY), lut[0], "{id:?}");
        assert_eq!(sample_lut(id, f32::NAN), lut[0], "{id:?}");
    }
    // linear_to_srgb_u8 and the dithered quantizer clamp to [0, 1]; non-finite is 0.0.
    assert_eq!(linear_to_srgb_u8(2.0), 255);
    assert_eq!(linear_to_srgb_u8(-1.0), 0);
    assert_eq!(linear_to_srgb_u8(f32::INFINITY), 0);
    for (x, y) in [(0, 0), (1, 0), (31, 17), (1919, 1079)] {
        assert_eq!(quantize_srgb_dithered_u8(2.0, x, y), 255);
        assert_eq!(quantize_srgb_dithered_u8(-1.0, x, y), 0);
        assert_eq!(quantize_srgb_dithered_u8(f32::INFINITY, x, y), 0);
        assert_eq!(quantize_srgb_dithered_u8(f32::NEG_INFINITY, x, y), 0);
    }
}

#[test]
fn raster_documented_edge_behaviour() {
    // `FrameTarget::new` keeps only the first `width * height` pixels of a longer buffer.
    let mut long = vec![RgbaLinear::default(); 100];
    let target = FrameTarget::new(4, 4, &mut long).expect("4x4 fits");
    assert_eq!(target.pixels().len(), 16);

    // Non-finite or empty rectangles draw nothing.
    let mut buf = vec![RgbaLinear::default(); 8 * 8];
    let mut target = FrameTarget::new(8, 8, &mut buf).expect("8x8");
    let white = RgbaLinear::new(1.0, 1.0, 1.0, 1.0);
    for rect in [
        Rect2d::new(f32::NAN, 0.0, 4.0, 4.0),
        Rect2d::new(0.0, f32::INFINITY, 4.0, 4.0),
        Rect2d::new(0.0, 0.0, f32::NAN, 4.0),
        Rect2d::new(0.0, 0.0, 4.0, f32::INFINITY),
        Rect2d::new(0.0, 0.0, 0.0, 4.0),
        Rect2d::new(0.0, 0.0, 4.0, 0.0),
        Rect2d::new(2.0, 2.0, -1.0, 4.0),
        Rect2d::new(2.0, 2.0, 4.0, -1.0),
    ] {
        SimdSwRaster::fill_rect_linear(&mut target, rect, white);
        assert!(
            target.pixels().iter().all(|p| *p == RgbaLinear::default()),
            "{rect:?}"
        );
    }
    // A NaN or infinite alpha is a firefly too.
    target.pixels_mut()[3].a = f32::NAN;
    assert_eq!(SimdSwRaster::check_finite_hdr(&target), Err(3));
    target.pixels_mut()[3].a = 1.0;
    target.pixels_mut()[5].b = f32::NEG_INFINITY;
    assert_eq!(SimdSwRaster::check_finite_hdr(&target), Err(5));

    // worst_tile_ssim_64 returns 0.0 for an undersized buffer with valid dimensions.
    let a = vec![128_u8; 8 * 8 * 4];
    assert_eq!(worst_tile_ssim_64(&a, &a, 8, 8), 1.0);
    assert_eq!(worst_tile_ssim_64(&a[..8 * 8 * 4 - 1], &a, 8, 8), 0.0);
    assert_eq!(worst_tile_ssim_64(&a, &a[..4], 8, 8), 0.0);
    assert_eq!(
        roi_ssim(&a, &a[..4], 8, 8, Rect2d::new(0.0, 0.0, 8.0, 8.0)),
        0.0
    );
}

#[test]
fn arena_with_capacity_holds_a_frame_that_fits_without_growing() {
    let mut scene = DemoScene::new();
    scene.reset(1);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let mut arena = ScenePacketArena::with_capacity(8, 4, 8, 16, 64, 4);
    let caps = |a: &ScenePacketArena| {
        [
            a.instances_3d.capacity(),
            a.lights.capacity(),
            a.instances_2d.capacity(),
            a.path_ops.capacity(),
            a.path_batches.capacity(),
            a.text_bytes.capacity(),
            a.text_runs.capacity(),
            a.hud_layer.capacity(),
        ]
    };
    let reserved = caps(&arena);
    assert!(reserved.iter().all(|c| *c > 0), "{reserved:?}");
    let n = scene.extract_scene(&theme, &mut arena).hud_layer.len();
    assert_eq!(n, 1);
    // The very first frame already fits the reserved capacity: nothing grew.
    assert_eq!(caps(&arena), reserved);
}

#[test]
fn validate_checks_every_color_field() {
    let mut scene = DemoScene::new();
    scene.reset(5);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = theme.safe_zones;
    let mut arena = ScenePacketArena::new();
    let good = scene.extract_scene(&theme, &mut arena);
    let bad = RgbaLinear::new(0.0, 0.0, f32::NAN, 1.0);

    let v = [crate::TextRun {
        color: bad,
        ..good.text_runs[0]
    }];
    let p = ScenePacketRef {
        text_runs: &v,
        ..good
    };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::TextRun, 0, "invalid color")
    );

    let v = [crate::PathBatch {
        stroke_color: bad,
        ..good.path_batches[0]
    }];
    let p = ScenePacketRef {
        path_batches: &v,
        ..good
    };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::PathBatch, 0, "invalid color")
    );

    let v = [HudItem {
        bg_color: bad,
        ..good.hud_layer[0]
    }];
    let p = ScenePacketRef {
        hud_layer: &v,
        ..good
    };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::HudItem, 0, "invalid color")
    );

    // A NaN border is neither 0 nor at the floor.
    let v = [HudItem {
        border_px: f32::NAN,
        ..good.hud_layer[0]
    }];
    let p = ScenePacketRef {
        hud_layer: &v,
        ..good
    };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::HudItem, 0, "border below 4:2:0 floor")
    );

    // Alpha NaN is outside [0, 1].
    let v = [Light {
        color: RgbaLinear::new(1.0, 1.0, 1.0, f32::NAN),
        ..good.lights[0]
    }];
    let p = ScenePacketRef { lights: &v, ..good };
    assert_eq!(
        p.validate(&z),
        invalid(PacketItem::Light, 0, "invalid color")
    );
}

#[test]
fn resolve_un_premultiplies_to_straight_alpha_rgba8() {
    let mut buf = vec![RgbaLinear::default(); 4 * 2];
    let mut target = FrameTarget::new(4, 2, &mut buf).expect("4x2");
    // Straight linear white at 50% alpha, composited premultiplied onto transparent black.
    let half_white = RgbaLinear::new(0.5, 0.5, 0.5, 0.5);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(0.0, 0.0, 2.0, 2.0), half_white);
    // Straight linear 0.2 at 25% alpha (premultiplied 0.05).
    let quarter = RgbaLinear::new(0.05, 0.05, 0.05, 0.25);
    SimdSwRaster::fill_rect_linear(&mut target, Rect2d::new(2.0, 0.0, 1.0, 1.0), quarter);
    // An opaque pixel and a premultiplied additive pixel with zero alpha.
    target.pixels_mut()[7] = RgbaLinear::new(0.2, 0.2, 0.2, 1.0);
    target.pixels_mut()[6] = RgbaLinear::new(0.3, 0.3, 0.3, 0.0);
    let mut out = vec![0xAA_u8; 4 * 2 * 4];
    assert!(SimdSwRaster::resolve_to_rgba_u8(&target, &mut out));
    for (x, y) in [(0_u32, 0_u32), (1, 0), (0, 1), (1, 1)] {
        let o = ((y * 4 + x) * 4) as usize;
        // White stays white (255) when un-premultiplied; read as premultiplied it is ~188.
        assert_eq!(&out[o..o + 4], &[255, 255, 255, 128], "({x}, {y})");
    }
    // Pixel (2, 0): the straight value 0.2 quantizes like an opaque 0.2 at the same pixel.
    let o = 2 * 4;
    let q = quantize_srgb_dithered_u8(0.2, 2, 0);
    assert_eq!(&out[o..o + 4], &[q, q, q, 64]);
    assert!(q >= 123, "straight 0.2 encodes near 124, got {q}");
    // Opaque pixel (3, 1) is unchanged by un-premultiplication.
    let o = 7 * 4;
    let q = quantize_srgb_dithered_u8(0.2, 3, 1);
    assert_eq!(&out[o..o + 4], &[q, q, q, 255]);
    // Zero-alpha pixels resolve to transparent black, including the additive one.
    for idx in [3_usize, 6] {
        assert_eq!(&out[idx * 4..idx * 4 + 4], &[0, 0, 0, 0], "pixel {idx}");
    }
    // A non-finite alpha is a firefly: transparent black, never a garbage color.
    target.pixels_mut()[0].a = f32::NAN;
    assert!(SimdSwRaster::resolve_to_rgba_u8(&target, &mut out));
    assert_eq!(&out[0..4], &[0, 0, 0, 0]);
}

#[test]
fn validate_rejects_straight_alpha_stage_c_colors() {
    let mut scene = DemoScene::new();
    scene.reset(7);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = theme.safe_zones;
    let mut arena = ScenePacketArena::new();
    let good = scene.extract_scene(&theme, &mut arena);
    assert_eq!(good.validate(&z), Ok(()));
    // Straight white at 50% alpha: over_linear would add 1.0 on top of half the destination.
    let straight = RgbaLinear::new(1.0, 1.0, 1.0, 0.5);
    let premul = RgbaLinear::new(0.5, 0.5, 0.5, 0.5);
    let non_premul = Err(PacketError::Invalid {
        item: PacketItem::Instance2d,
        index: 0,
        rule: "non-premultiplied color",
    });

    // Instance2d: the documented premultiplied field. Only one channel over alpha suffices.
    let rect = Rect2d::new(200.0, 200.0, 40.0, 40.0);
    for color in [straight, RgbaLinear::new(0.0, 0.0, 0.51, 0.5)] {
        let v = [Instance2d {
            rect,
            shape: Shape2d::Rect,
            color,
            z_order: 0,
        }];
        let p = ScenePacketRef {
            instances_2d: &v,
            ..good
        };
        assert_eq!(p.validate(&z), non_premul, "{color:?}");
    }
    let v = [Instance2d {
        rect,
        shape: Shape2d::Rect,
        color: premul,
        z_order: 0,
    }];
    let p = ScenePacketRef {
        instances_2d: &v,
        ..good
    };
    assert_eq!(p.validate(&z), Ok(()));

    let rule = |item| invalid(item, 0, "non-premultiplied color");
    let v = [crate::TextRun {
        color: straight,
        ..good.text_runs[0]
    }];
    let p = ScenePacketRef {
        text_runs: &v,
        ..good
    };
    assert_eq!(p.validate(&z), rule(PacketItem::TextRun));

    let v = [crate::PathBatch {
        stroke_color: straight,
        ..good.path_batches[0]
    }];
    let p = ScenePacketRef {
        path_batches: &v,
        ..good
    };
    assert_eq!(p.validate(&z), rule(PacketItem::PathBatch));
    let v = [crate::PathBatch {
        fill_color: Some(straight),
        ..good.path_batches[0]
    }];
    let p = ScenePacketRef {
        path_batches: &v,
        ..good
    };
    assert_eq!(p.validate(&z), rule(PacketItem::PathBatch));

    for (bg_color, border_color) in [
        (straight, good.hud_layer[0].border_color),
        (good.hud_layer[0].bg_color, straight),
    ] {
        let v = [HudItem {
            bg_color,
            border_color,
            ..good.hud_layer[0]
        }];
        let p = ScenePacketRef {
            hud_layer: &v,
            ..good
        };
        assert_eq!(p.validate(&z), rule(PacketItem::HudItem));
    }

    // Stage A HDR colors are not premultiplied composites: channels above alpha stay legal.
    let hdr = RgbaLinear::new(4.0, 2.0, 1.5, 1.0);
    let v = [Light {
        color: hdr,
        ..good.lights[0]
    }];
    let p = ScenePacketRef { lights: &v, ..good };
    assert_eq!(p.validate(&z), Ok(()));
    let v = [Instance3d {
        base_color: RgbaLinear::new(0.8, 0.8, 0.8, 0.5),
        ..good.instances_3d[0]
    }];
    let p = ScenePacketRef {
        instances_3d: &v,
        ..good
    };
    assert_eq!(p.validate(&z), Ok(()));
}

#[test]
fn oklch_gamut_map_returns_black_for_each_non_finite_input() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Hue: the early return answers black. (Without it, cos/sin are NaN, `0 * NaN` keeps the
        // final OKLab a/b NaN and `clamp01` also lands on black, so this pins the contract.)
        // Chroma: without the early return, the bisection keeps chroma 0 and returns the
        // grey of L, not black, so this case fails if the guard is removed.
        assert_eq!(
            oklch_to_linear_srgb_gamut_mapped(0.7, 0.1, bad),
            [0.0; 3],
            "h={bad}"
        );
        assert_eq!(
            oklch_to_linear_srgb_gamut_mapped(0.7, bad, 1.0),
            [0.0; 3],
            "c={bad}"
        );
        assert_eq!(
            oklch_to_linear_srgb_gamut_mapped(bad, 0.1, 1.0),
            [0.0; 3],
            "l={bad}"
        );
    }
    // A finite input at the same L is not black, so the assertions above are not vacuous.
    let grey = oklch_to_linear_srgb_gamut_mapped(0.7, 0.0, 0.0);
    assert!(grey.iter().all(|c| *c > 0.1), "{grey:?}");
}

/// Khronos PBR Neutral (`startCompression = 0.8 - 0.04`, `desaturation = 0.15`, toe `0.04`).
/// Known values are hand-computed from the published formula; tolerance `1e-5` (f32).
mod pbr_neutral_tests {
    use crate::{pbr_neutral_tonemap, srgb_u8_to_linear};

    fn assert_close(got: [f32; 3], want: [f32; 3]) {
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() <= 1e-5,
                "channel {i}: got {got:?}, want {want:?}"
            );
        }
    }

    #[test]
    fn black_stays_black() {
        assert_eq!(pbr_neutral_tonemap([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn toe_offset_only_below_threshold() {
        // min >= 0.08: offset 0.04, peak 0.56 < 0.76, so output is input - 0.04 per channel.
        assert_close(pbr_neutral_tonemap([0.3, 0.5, 0.6]), [0.26, 0.46, 0.56]);
        // min < 0.08: offset x - 6.25 x^2 with x = 0.02 is 0.0175.
        assert_close(
            pbr_neutral_tonemap([0.02, 0.05, 0.07]),
            [0.0025, 0.0325, 0.0525],
        );
        // x = 0.04 gives offset 0.03, so the output is 0.01.
        assert_close(pbr_neutral_tonemap([0.04; 3]), [0.01; 3]);
    }

    #[test]
    fn grey_mid_value_offsets_by_toe() {
        assert_close(pbr_neutral_tonemap([0.5; 3]), [0.46; 3]);
    }

    #[test]
    fn peak_one_compresses_to_known_value() {
        // peak 0.96, d = 0.24, newPeak = 1 - 0.0576 / 0.44 = 0.8690909...
        assert_close(pbr_neutral_tonemap([1.0; 3]), [0.869_090_9; 3]);
    }

    #[test]
    fn saturated_hdr_pins_desaturation_constant() {
        // Peak 1.96 -> newPeak 0.96. Desaturation mix is 1/1.15 toward newPeak. The
        // non-peak channels move, so a changed desaturation constant changes the output.
        assert_close(
            pbr_neutral_tonemap([2.0, 0.5, 0.1]),
            [0.96, 0.321_135_8, 0.150_771_97],
        );
    }

    #[test]
    fn nan_maps_to_zero_channel() {
        // NaN clamps to 0, so the offset is 0 and the other channels pass through.
        assert_close(pbr_neutral_tonemap([f32::NAN, 0.5, 0.1]), [0.0, 0.5, 0.1]);
    }

    #[test]
    fn negative_input_is_black() {
        assert_eq!(pbr_neutral_tonemap([-1.0, -2.0, -0.5]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn positive_infinity_saturates_to_white() {
        // Limit of the curve as one channel tends to +inf is [1, 1, 1]; no NaN may leak.
        assert_eq!(
            pbr_neutral_tonemap([f32::INFINITY, 0.5, 0.1]),
            [1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn output_stays_in_unit_range_on_a_grid() {
        for ri in 0..=40u32 {
            for gi in 0..=40u32 {
                for bi in 0..=40u32 {
                    let rgb = [ri as f32 * 0.1, gi as f32 * 0.1, bi as f32 * 0.1];
                    let out = pbr_neutral_tonemap(rgb);
                    for c in out {
                        assert!(
                            c.is_finite() && (0.0..=1.0).contains(&c),
                            "{rgb:?} -> {out:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn brand_orange_is_toe_offset_only() {
        // #d97757 has min channel >= 0.08 and peak < 0.76 after the toe, so it is shifted only
        // by the toe offset. Brand hex stays bit-exact through the Stage C overlay path, not
        // through this curve.
        let lin = [
            srgb_u8_to_linear(0xd9),
            srgb_u8_to_linear(0x77),
            srgb_u8_to_linear(0x57),
        ];
        assert_close(
            pbr_neutral_tonemap(lin),
            [lin[0] - 0.04, lin[1] - 0.04, lin[2] - 0.04],
        );
    }
}

// CONTENT-SIM rev 8 §4.2 row 7: the state_hash byte stream is pinned to explicit little-endian
// bytes, so it cannot drift with target endianness or usize width (x86_64, aarch64, wasm32).
#[test]
fn state_hash_stream_is_pinned_little_endian_golden() {
    let mut s = DemoScene::new();
    s.reset(42);
    s.set_param_live(0, 5.0).expect("energy 5.0 is in range");
    let golden: [u8; 32] = [
        // seed = 42u64, little-endian
        0x2a, 0, 0, 0, 0, 0, 0, 0, //
        // tick = 0u64, little-endian
        0, 0, 0, 0, 0, 0, 0, 0, //
        // energy = 5.0f64, IEEE-754 bits 0x4014_0000_0000_0000, little-endian
        0, 0, 0, 0, 0, 0, 0x14, 0x40, //
        // unused tail
        0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(s.state_hash(), golden);
}

#[test]
fn crate_forbids_unsafe_code() {
    let lib = include_str!("lib.rs");
    assert!(
        lib.contains("#![forbid(unsafe_code)]"),
        "lib.rs must carry #![forbid(unsafe_code)]"
    );
    assert!(!lib.contains("#![deny(unsafe_code)]"));
}

// CONTENT-SIM rev 8 §4.2 row 1 (U-21): the clock is `step(frame_index, fps: Rational, seed,
// &EventTape)`. Time is exact integer rational arithmetic; a zero rate is refused by type.
#[test]
fn rational_clock_refuses_zero_numerator_or_denominator() {
    assert_eq!(Rational::new(0, 1), Err(TimeError::ZeroFps));
    assert_eq!(Rational::new(60, 0), Err(TimeError::ZeroFps));
    assert_eq!(Rational::new(0, 0), Err(TimeError::ZeroFps));
    let ntsc = Rational::new(60_000, 1001).expect("59.94 fps");
    assert_eq!((ntsc.num(), ntsc.den()), (60_000, 1001));
}

#[test]
fn rational_frame_start_is_exact_integer_time() {
    let ntsc = Rational::new(60_000, 1001).expect("59.94 fps");
    assert_eq!(ntsc.frame_start_sec(0), Ok((0, 60_000)));
    assert_eq!(ntsc.frame_start_sec(1), Ok((1001, 60_000)));
    // 60 000 frames at 60000/1001 fps start exactly at 1001 s: no rounding anywhere on the way.
    assert_eq!(ntsc.frame_start_sec(60_000), Ok((60_000 * 1001, 60_000)));
    assert_eq!(
        rational_to_pts_90k(60_000 * 1001, 60_000),
        Ok(90_000 * 1001)
    );
    assert_eq!(
        Rational::new(60, 2)
            .expect("30 fps")
            .frame_start_sec(u64::MAX),
        Err(TimeError::Overflow)
    );
}

#[test]
fn step_refuses_a_timeline_that_overflows() {
    let mut scene = DemoScene::new();
    scene.reset(1);
    let fps = Rational::new(60, 2).expect("30 fps");
    assert_eq!(
        scene.step(u64::MAX, fps, 1, &EventTape::new()),
        Err(SceneError::Time(TimeError::Overflow))
    );
}

#[test]
fn event_tape_orders_by_frame_and_caps_events_per_frame() {
    let mut tape = EventTape::new();
    assert!(tape.is_empty());
    tape.push(5, TapeEvent::ScenarioSwitch { scenario_id: 2 })
        .expect("push");
    tape.push(3, TapeEvent::PointerImpulse { x: 0.5, y: 0.25 })
        .expect("push");
    tape.push(
        5,
        TapeEvent::ParamSet {
            param_id: 0,
            value: 7.0,
        },
    )
    .expect("push");
    assert_eq!(tape.len(), 3);
    assert_eq!(tape.events_at(4).count(), 0);
    // Same-frame events keep their insertion order.
    let at5: Vec<TapeEvent> = tape.events_at(5).copied().collect();
    assert_eq!(
        at5,
        vec![
            TapeEvent::ScenarioSwitch { scenario_id: 2 },
            TapeEvent::ParamSet {
                param_id: 0,
                value: 7.0
            },
        ]
    );
    for _ in 0..MAX_EVENTS {
        tape.push(9, TapeEvent::PointerImpulse { x: 0.0, y: 0.0 })
            .expect("within the per-frame cap");
    }
    assert_eq!(
        tape.push(9, TapeEvent::PointerImpulse { x: 0.0, y: 0.0 }),
        Err(BudgetError::CardinalityExceeded)
    );
    assert_eq!(tape.events_at(9).count(), MAX_EVENTS);
}

#[test]
fn same_inputs_give_the_same_state_hash() {
    fn run(tape: &EventTape) -> [u8; 32] {
        let mut scene = DemoScene::new();
        scene.reset(42);
        let fps = Rational::new(60_000, 1001).expect("59.94 fps");
        for frame in 0..=5 {
            scene.step(frame, fps, 42, tape).expect("step");
        }
        scene.state_hash()
    }
    let mut tape = EventTape::new();
    tape.push(
        3,
        TapeEvent::ParamSet {
            param_id: 0,
            value: 9.0,
        },
    )
    .expect("push");
    assert_eq!(run(&tape), run(&tape));
    assert_ne!(run(&tape), run(&EventTape::new()));
}

#[test]
fn tape_param_set_applies_on_its_own_frame_only() {
    let mut scene = DemoScene::new();
    scene.reset(1);
    let fps = Rational::new(60, 1).expect("60 fps");
    let mut tape = EventTape::new();
    tape.push(
        3,
        TapeEvent::ParamSet {
            param_id: 0,
            value: 9.0,
        },
    )
    .expect("push");
    scene.step(2, fps, 1, &tape).expect("frame 2");
    assert_eq!(scene.energy, 1.0);
    scene.step(3, fps, 1, &tape).expect("frame 3");
    assert_eq!(scene.energy, 9.0);
    // An out-of-range value on the tape is refused with the scene's own error.
    let mut bad = EventTape::new();
    bad.push(
        4,
        TapeEvent::ParamSet {
            param_id: 0,
            value: 500.0,
        },
    )
    .expect("push");
    assert_eq!(scene.step(4, fps, 1, &bad), Err(SceneError::OutOfRange));
}

/// FALSIFY-SCENE-IR-V2-003: a header must carry set `sim_sha` and `scene_sha` digests, and its
/// `pts_90k` must follow from `frame_index` and `fps`; a broken rule is refused by `validate`.
#[test]
fn packet_header_refuses_unset_digests_and_a_pts_off_the_clock() {
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = theme.safe_zones;
    let fps = Rational::new(60_000, 1001).expect("59.94 fps");
    let header = |frame_index: u64, pts_90k: u64, fps: Rational| PacketHeader {
        frame_index,
        pts_90k,
        width: z.width(),
        height: z.height(),
        kind: SceneKind::Sim,
        state_hash: [0; 32],
        fps,
        seed: 7,
        sim_sha: [1; 32],
        scene_sha: [2; 32],
        scene_ir_version: crate::version::scene_ir_version(),
    };
    let check = |h: PacketHeader| {
        ScenePacketArena::new()
            .finish(h, CameraRig::default(), LightingRigId::FLAT_UI)
            .validate(&z)
    };

    // At 60000/1001, frame 1 starts at 1001 * 90000 / 60000 = 1501.5, which rounds half up to 1502.
    assert_eq!(check(header(1, 1502, fps)), Ok(()));
    assert_eq!(
        check(header(1, 1501, fps)),
        invalid(
            PacketItem::Header,
            0,
            "pts_90k does not follow from frame_index and fps"
        )
    );
    let unset_sim = PacketHeader {
        sim_sha: [0; 32],
        ..header(1, 1502, fps)
    };
    assert_eq!(
        check(unset_sim),
        invalid(PacketItem::Header, 0, "sim_sha not set")
    );
    let unset_scene = PacketHeader {
        scene_sha: [0; 32],
        ..header(1, 1502, fps)
    };
    assert_eq!(
        check(unset_scene),
        invalid(PacketItem::Header, 0, "scene_sha not set")
    );
    // A frame whose start cannot be scaled to u64 is refused, not wrapped or panicked on.
    let half_rate = Rational::new(1, 2).expect("1/2 fps");
    assert_eq!(
        check(header(u64::MAX, 0, half_rate)),
        invalid(PacketItem::Header, 0, "frame clock overflows u64")
    );
}

/// FALSIFY-SCENE-IR-V2-005: every TextRun needs exactly one finite, positive-size glyph box.
#[test]
fn text_manifest_needs_one_finite_positive_box_per_run() {
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = theme.safe_zones;
    let h = PacketHeader {
        frame_index: 0,
        pts_90k: 0,
        width: z.width(),
        height: z.height(),
        kind: SceneKind::Sim,
        state_hash: [0; 32],
        fps: Rational::new(60, 1).expect("60 fps"),
        seed: 7,
        sim_sha: [1; 32],
        scene_sha: [2; 32],
        scene_ir_version: crate::version::scene_ir_version(),
    };
    let finish = |arena: ScenePacketArena| {
        arena
            .finish(h, CameraRig::default(), LightingRigId::FLAT_UI)
            .validate(&z)
    };
    let add_run = |arena: &mut ScenePacketArena| {
        arena
            .push_text_run(110.0, 125.0, 22.0, theme.status_ok, true, "OK")
            .expect("text run index fits u32");
    };

    let mut boxed = ScenePacketArena::new();
    add_run(&mut boxed);
    boxed.push_text_box(Rect2d::new(110.0, 125.0, 40.0, 22.0));
    assert_eq!(finish(boxed), Ok(()));

    let mut unboxed = ScenePacketArena::new();
    add_run(&mut unboxed);
    assert_eq!(
        finish(unboxed),
        invalid(PacketItem::TextRun, 0, "no glyph box for run")
    );

    for bad in [
        Rect2d::new(110.0, 125.0, 0.0, 22.0),
        Rect2d::new(110.0, 125.0, 40.0, -1.0),
        Rect2d::new(f32::NAN, 125.0, 40.0, 22.0),
        Rect2d::new(110.0, f32::NAN, 40.0, 22.0),
        Rect2d::new(f32::INFINITY, 125.0, 40.0, 22.0),
        Rect2d::new(110.0, f32::INFINITY, 40.0, 22.0),
        Rect2d::new(110.0, 125.0, f32::INFINITY, 22.0),
        Rect2d::new(110.0, 125.0, 40.0, f32::INFINITY),
        Rect2d::new(110.0, 125.0, 40.0, 0.0),
    ] {
        let mut arena = ScenePacketArena::new();
        add_run(&mut arena);
        arena.push_text_box(bad);
        assert_eq!(
            finish(arena),
            invalid(
                PacketItem::TextRun,
                0,
                "glyph box not finite or not positive"
            )
        );
    }

    let mut orphan = ScenePacketArena::new();
    orphan.push_text_box(Rect2d::new(110.0, 125.0, 40.0, 22.0));
    assert_eq!(
        finish(orphan),
        invalid(PacketItem::TextRun, 0, "glyph box without a text run")
    );
}

/// FALSIFY-SCENE-IR-V2-006: every `Instance3d`'s `mesh_id` and `material_id` resolves in the
/// packet asset table to a unique non-zero `.glb` SHA-256 digest.
#[test]
fn asset_table_resolves_mesh_and_material_digests() {
    use crate::{packet::asset_err, AssetKind};

    let (mut scene, mut arena) = (DemoScene::new(), ScenePacketArena::new());
    scene.reset(7);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = &theme.safe_zones;
    let good = scene.extract_scene(&theme, &mut arena);
    let (hdr, cam, rig) = (good.header, good.camera, good.lighting_rig);
    let base = good.instances_3d[0];
    assert_eq!(good.resolve_mesh(1), Ok([0x11; 32]));
    assert_eq!(good.resolve_material(2), Ok([0x22; 32]));

    // Same numeric id (1) across Mesh/Material resolves independently; instancing reuses entries.
    let mut sh = arena.clone();
    sh.push_asset(AssetKind::Material, 1, [0x33; 32]);
    sh.instances_3d.push(base);
    sh.instances_3d[1].material_id = 1;
    let pkt = sh.finish(hdr, cam, rig);
    assert_eq!(pkt.validate(z), Ok(()));
    assert_eq!(pkt.resolve_material(1), Ok([0x33; 32]));

    for (mesh, kind, id, rule) in [
        (true, AssetKind::Mesh, 42, "unresolved mesh_id"),
        (false, AssetKind::Material, 99, "unresolved material_id"),
    ] {
        let mut a = arena.clone();
        a.instances_3d.push(base);
        *if mesh {
            &mut a.instances_3d[1].mesh_id
        } else {
            &mut a.instances_3d[1].material_id
        } = id;
        let p = a.finish(hdr, cam, rig);
        let err = p.validate(z).expect_err("unresolved id");
        assert_eq!(err, asset_err(kind, id, 1, rule));
        assert!(format!("{err}").contains(&format!("{id}")));
        assert_eq!(p.resolve_asset(kind, id), Err(asset_err(kind, id, 0, rule)));
    }

    for (id, sha, rule) in [
        (13, [0; 32], "glb_sha256 not set"),
        (1, [0x44; 32], "duplicate asset id"),
    ] {
        let mut a = arena.clone();
        a.push_asset(AssetKind::Mesh, id, sha);
        let p = a.finish(hdr, cam, rig);
        let err = p.validate(z).expect_err(rule);
        assert_eq!(err, asset_err(AssetKind::Mesh, id, 2, rule));
        assert!(format!("{err}").contains(&format!("{id}")));
        assert_eq!(p.resolve_mesh(id), Err(err));
    }

    let cap = arena.asset_table.capacity();
    arena.clear();
    assert!(arena.asset_table.is_empty());
    assert_eq!(arena.asset_table.capacity(), cap);
}

/// FALSIFY-SCENE-IR-V2-004: coordinates are camera-relative f32 (f64 subtract before f32 cast)
/// and any coordinate with magnitude above 65536 is refused by `validate`.
#[test]
fn camera_relative_geometry_and_bound() {
    use crate::{camera_relative_point, MAX_CAMERA_RELATIVE_COORD};

    let (eye_w, inst_x) = ([16_777_216.0_f64, 0.0, 0.0], 16_777_217.0_f64);
    assert_eq!((inst_x as f32) - (eye_w[0] as f32), 0.0_f32);
    let cam_rel = CameraRig::from_world(eye_w, [eye_w[0], 0.0, -5.0], CameraRig::default());
    assert_eq!((cam_rel.eye, cam_rel.target), ([0.0; 3], [0.0, 0.0, -5.0]));
    let pt = camera_relative_point([inst_x, 0.0, 0.0], eye_w);
    assert_eq!(pt, [1.0, 0.0, 0.0]);

    let mut world_xform = [0.0_f64; 16];
    for i in [0, 5, 10, 15] {
        world_xform[i] = 1.0;
    }
    world_xform[12] = inst_x;

    let mut scene = DemoScene::new();
    scene.reset(7);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = &theme.safe_zones;
    let mut arena = ScenePacketArena::new();
    let good = scene.extract_scene(&theme, &mut arena);

    let rel_i = [good.instances_3d[0].from_world_transform(world_xform, eye_w)];
    let rel_l = [good.lights[0].from_world_position([inst_x, 2.0, 0.0], eye_w)];
    assert_eq!(rel_i[0].transform[12], 1.0_f32);
    assert_eq!(rel_l[0].position, [1.0, 2.0, 0.0]);
    let pkt = ScenePacketRef {
        camera: cam_rel,
        instances_3d: &rel_i,
        lights: &rel_l,
        ..good
    };
    assert_eq!(pkt.validate(z), Ok(()));

    let bound = MAX_CAMERA_RELATIVE_COORD;
    let mut cam = CameraRig::default();
    (cam.eye[0], cam.target[0]) = (bound, -bound);
    let mut inst = [good.instances_3d[0]];
    inst[0].transform[12] = -bound;
    let mut light = [good.lights[0]];
    light[0].position[1] = bound;
    let ok_pkt = ScenePacketRef {
        camera: cam,
        instances_3d: &inst,
        lights: &light,
        ..good
    };
    assert_eq!(ok_pkt.validate(z), Ok(()));

    let rule = "camera-relative coordinate exceeds 65536";
    for bad in [65_537.0_f32, -65_537.0_f32] {
        inst[0].transform[12] = bad;
        light[0].position[1] = bad;
        let pi = ScenePacketRef {
            instances_3d: &inst,
            ..good
        };
        let pl = ScenePacketRef {
            lights: &light,
            ..good
        };
        assert_eq!(pi.validate(z), invalid(PacketItem::Instance3d, 0, rule));
        assert_eq!(pl.validate(z), invalid(PacketItem::Light, 0, rule));
        for idx in 0..3 {
            let mut c = CameraRig::default();
            *[&mut c.eye[0], &mut c.target[0], &mut c.up[1]][idx] = bad;
            let pc = ScenePacketRef { camera: c, ..good };
            assert_eq!(pc.validate(z), invalid(PacketItem::Camera, 0, rule));
        }
    }
}

/// FALSIFY-SCENE-IR-V2-009: a packet carries `scene_ir_version` (semver plus schema hash) and
/// `ScenePacketRef::validate` fails closed on any unknown semver or schema hash.
#[test]
fn scene_ir_version_accepts_known_and_refuses_unknown() {
    use crate::{scene_ir_version, SceneIrVersion, SCENE_IR_SCHEMA_SPEC, SCENE_IR_SEMVER};

    let mut scene = DemoScene::new();
    scene.reset(7);
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let z = &theme.safe_zones;
    let mut arena = ScenePacketArena::new();
    let good = scene.extract_scene(&theme, &mut arena);

    assert_eq!(good.header.scene_ir_version, scene_ir_version());
    assert_eq!(good.validate(z), Ok(()));

    // Mutating schema_hash while keeping semver must be refused: schema hash is the compat key.
    let mut bad_hash = good.header;
    bad_hash.scene_ir_version.schema_hash[0] ^= 0xff;
    let pkt_bad_hash = ScenePacketRef {
        header: bad_hash,
        ..good
    };
    assert_eq!(
        pkt_bad_hash.validate(z),
        invalid(PacketItem::Header, 0, "unknown scene_ir_version")
    );

    // Mutating semver while keeping schema_hash must also be refused.
    let mut bad_semver = good.header;
    bad_semver.scene_ir_version = SceneIrVersion {
        semver: "9.9.9",
        schema_hash: scene_ir_version().schema_hash,
    };
    let pkt_bad_semver = ScenePacketRef {
        header: bad_semver,
        ..good
    };
    assert_eq!(
        pkt_bad_semver.validate(z),
        invalid(PacketItem::Header, 0, "unknown scene_ir_version")
    );

    // Changing the canonical schema spec moves the schema hash.
    assert!(SCENE_IR_SCHEMA_SPEC.contains("scene_ir_version:SceneIrVersion"));
    assert_ne!(
        SceneIrVersion::compute(SCENE_IR_SEMVER, "mutated-spec").schema_hash,
        scene_ir_version().schema_hash
    );
}
