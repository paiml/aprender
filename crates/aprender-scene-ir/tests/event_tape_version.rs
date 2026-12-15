use aprender_scene_ir::{
    packet::{CameraRig, LightingRigId, PacketHeader, ScenePacketArena},
    safety::{BudgetError, MAX_EVENTS},
    scene::{AprScene, SceneKind},
    tape::{EventTape, TapeEvent},
    time::Rational,
    version::{scene_ir_version, SceneIrVersion, SCENE_IR_SCHEMA_SPEC, SCENE_IR_SEMVER},
    ResolvedTheme,
};

fn is_valid_semver(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(major) = parts.next() else {
        return false;
    };
    let Some(minor) = parts.next() else {
        return false;
    };
    let Some(patch) = parts.next() else {
        return false;
    };
    parts.next().is_none()
        && [major, minor, patch]
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

#[test]
fn scene_ir_version_has_valid_semver_and_deterministic_schema_hash() {
    let v1: SceneIrVersion = scene_ir_version();
    let v2: SceneIrVersion = scene_ir_version();
    assert_eq!(v1, v2);
    assert_eq!(v1.semver, SCENE_IR_SEMVER);
    assert!(is_valid_semver(v1.semver), "invalid semver: {}", v1.semver);
    assert_ne!(v1.schema_hash, [0u8; 32]);

    let hex = v1.schema_hash_hex();
    assert_eq!(hex.len(), 64);
    assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(format!("{v1}"), format!("{}+{hex}", v1.semver));

    // Contract metadata.version matches scene_ir_version().semver.
    let contract = include_str!("../../../contracts/visual-theme-v1.yaml");
    assert!(
        contract.contains(&format!("version: {}", v1.semver)),
        "contract version must match {}",
        v1.semver
    );

    // Schema hash changes if either semver or schema specification changes.
    assert_ne!(
        SceneIrVersion::compute(v1.semver, "mutated-schema").schema_hash,
        v1.schema_hash
    );
    assert_ne!(
        SceneIrVersion::compute("2.0.1", SCENE_IR_SCHEMA_SPEC).schema_hash,
        v1.schema_hash
    );
}

#[test]
fn event_tape_records_looks_up_and_hashes_deterministically() {
    let mut t1 = EventTape::new();
    let mut t2 = EventTape::new();
    let empty_digest = t1.digest();
    assert_ne!(empty_digest, [0u8; 32]);
    assert_eq!(empty_digest, t2.digest());

    // Different push order across distinct frames converges to the same sorted tape & digest.
    let ev_a = TapeEvent::ParamSet {
        param_id: 1,
        value: -0.0,
    };
    let ev_b = TapeEvent::PointerImpulse { x: -0.0, y: 0.25 };
    let ev_c = TapeEvent::ScenarioSwitch { scenario_id: 3 };

    t1.push(5, ev_a).expect("push");
    t1.push(2, ev_b).expect("push");
    t1.push(5, ev_c).expect("push");

    t2.push(2, ev_b).expect("push");
    t2.push(5, ev_a).expect("push");
    t2.push(5, ev_c).expect("push");

    assert_eq!(t1.len(), 3);
    assert_eq!(t1.digest(), t2.digest());
    assert_ne!(t1.digest(), empty_digest);
    assert_eq!(
        t1.iter()
            .map(|(f, e)| (f, *e))
            .collect::<Vec<(u64, TapeEvent)>>(),
        vec![(2, ev_b), (5, ev_a), (5, ev_c)]
    );

    // Same-frame insertion order is preserved and reflected in the tape digest.
    let mut t_reordered = EventTape::new();
    t_reordered.push(2, ev_b).expect("push");
    t_reordered.push(5, ev_c).expect("push");
    t_reordered.push(5, ev_a).expect("push");
    assert_ne!(t1.digest(), t_reordered.digest());

    // -0.0 canonicalizes to +0.0 while 1-ULP changes flip the digest.
    let mut t_pos_zero = EventTape::new();
    t_pos_zero
        .push(2, TapeEvent::PointerImpulse { x: 0.0, y: 0.25 })
        .expect("push");
    t_pos_zero
        .push(
            5,
            TapeEvent::ParamSet {
                param_id: 1,
                value: 0.0,
            },
        )
        .expect("push");
    t_pos_zero.push(5, ev_c).expect("push");
    assert_eq!(t1.digest(), t_pos_zero.digest());

    let mut t_ulp = EventTape::new();
    t_ulp
        .push(
            2,
            TapeEvent::PointerImpulse {
                x: 0.0,
                y: f32::from_bits(0.25_f32.to_bits() + 1),
            },
        )
        .expect("push");
    t_ulp
        .push(
            5,
            TapeEvent::ParamSet {
                param_id: 1,
                value: 0.0,
            },
        )
        .expect("push");
    t_ulp.push(5, ev_c).expect("push");
    assert_ne!(t1.digest(), t_ulp.digest());

    // Per-frame cap enforcement remains active.
    for _ in 0..MAX_EVENTS {
        t1.push(9, TapeEvent::ScenarioSwitch { scenario_id: 1 })
            .expect("within cap");
    }
    assert_eq!(
        t1.push(9, TapeEvent::ScenarioSwitch { scenario_id: 1 }),
        Err(BudgetError::CardinalityExceeded)
    );

    // Digest is non-zero and valid for PacketHeader::scene_sha validation.
    let theme = ResolvedTheme::sovereign_default(1920, 1080).expect("theme");
    let header = PacketHeader {
        frame_index: 0,
        pts_90k: 0,
        width: theme.safe_zones.width(),
        height: theme.safe_zones.height(),
        kind: SceneKind::Sim,
        state_hash: [0; 32],
        fps: Rational::new(60, 1).expect("fps"),
        seed: 7,
        sim_sha: scene_ir_version().schema_hash,
        scene_sha: t1.digest(),
        scene_ir_version: scene_ir_version(),
    };
    let arena = ScenePacketArena::new();
    let pkt = arena.finish(header, CameraRig::default(), LightingRigId::FLAT_UI);
    assert_eq!(pkt.validate(&theme.safe_zones), Ok(()));
    assert_eq!(AprScene::kind(&Dummy), SceneKind::Sim);
}

struct Dummy;
impl AprScene for Dummy {
    fn kind(&self) -> SceneKind {
        SceneKind::Sim
    }
    fn reset(&mut self, _: u64) {}
    fn set_param_live(&mut self, _: u16, _: f64) -> Result<(), aprender_scene_ir::SceneError> {
        Ok(())
    }
    fn apply_keyframe(
        &mut self,
        _: &aprender_scene_ir::Keyframe,
    ) -> Result<(), aprender_scene_ir::SceneError> {
        Ok(())
    }
    fn step(
        &mut self,
        _: u64,
        _: Rational,
        _: u64,
        _: &EventTape,
    ) -> Result<aprender_scene_ir::StepOutcome, aprender_scene_ir::SceneError> {
        Ok(aprender_scene_ir::StepOutcome::Continue)
    }
    fn contract_status(&self) -> aprender_scene_ir::ContractStatus {
        aprender_scene_ir::ContractStatus::Ok
    }
    fn repair(&mut self) -> Result<(), u16> {
        Ok(())
    }
    fn checkpoint(
        &self,
    ) -> Result<aprender_scene_ir::SceneSnapshot, aprender_scene_ir::SceneError> {
        unreachable!()
    }
    fn restore(
        &mut self,
        _: &aprender_scene_ir::SceneSnapshot,
    ) -> Result<(), aprender_scene_ir::SceneError> {
        unreachable!()
    }
    fn state_hash(&self) -> [u8; 32] {
        [0; 32]
    }
    fn extract_scene<'a>(
        &self,
        _: &ResolvedTheme,
        arena: &'a mut ScenePacketArena,
    ) -> aprender_scene_ir::ScenePacketRef<'a> {
        arena.finish(
            PacketHeader {
                frame_index: 0,
                pts_90k: 0,
                width: 1920,
                height: 1080,
                kind: SceneKind::Sim,
                state_hash: [0; 32],
                fps: Rational::new(60, 1).expect("60/1 is a valid rational"),
                seed: 0,
                sim_sha: [1; 32],
                scene_sha: [1; 32],
                scene_ir_version: scene_ir_version(),
            },
            CameraRig::default(),
            LightingRigId::FLAT_UI,
        )
    }
}
