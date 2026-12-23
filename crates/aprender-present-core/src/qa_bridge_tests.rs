use super::*;
use crate::mvu::MvuApp;
use crate::trace_monitor::{BrickTraceFrame, TraceMsg};

fn node(id: &str, role: HitRole, rect: CssRect, z: i32, enabled: bool) -> HitNode {
    HitNode {
        id: id.to_string(),
        role,
        rect,
        z,
        enabled,
    }
}

#[test]
fn css_rect_validity_contains_and_overlaps_boundaries() {
    let r = CssRect::new(10.0, 20.0, 30.0, 40.0);
    assert!(r.is_valid());
    // Half-open [x, x+w) x [y, y+h)
    assert!(r.contains(10.0, 20.0));
    assert!(r.contains(39.999, 59.999));
    assert!(!r.contains(9.999, 20.0));
    assert!(!r.contains(10.0, 19.999));
    assert!(!r.contains(40.0, 20.0));
    assert!(!r.contains(10.0, 60.0));
    assert!(!r.contains(f32::NAN, 25.0));
    assert!(!r.contains(15.0, f32::INFINITY));

    // Invalid rects (zero/negative/non-finite) must fail is_valid, contains, and overlaps.
    for bad in [
        CssRect::new(0.0, 0.0, 0.0, 10.0),
        CssRect::new(0.0, 0.0, 10.0, 0.0),
        CssRect::new(0.0, 0.0, -1.0, 10.0),
        CssRect::new(0.0, 0.0, 10.0, -1.0),
        CssRect::new(f32::NAN, 0.0, 10.0, 10.0),
        CssRect::new(0.0, f32::INFINITY, 10.0, 10.0),
        CssRect::new(0.0, 0.0, f32::INFINITY, 10.0),
        CssRect::new(0.0, 0.0, 10.0, f32::NAN),
        CssRect::new(0.0, 0.0, 10.0, f32::INFINITY),
    ] {
        assert!(!bad.is_valid());
        assert!(!bad.contains(0.5, 0.5));
        assert!(!bad.overlaps(&r));
        assert!(!r.overlaps(&bad));
    }

    // Kills removing self.is_valid() / o.is_valid() in overlaps() (raw compare gives true!).
    let neg_inside = CssRect::new(30.0, 30.0, -1.0, 10.0);
    assert!(!r.overlaps(&neg_inside));
    assert!(!neg_inside.overlaps(&r));

    // Touching edges on all 4 sides do NOT overlap; 0.5px penetration DOES overlap.
    assert!(!r.overlaps(&CssRect::new(40.0, 20.0, 10.0, 40.0)));
    assert!(!r.overlaps(&CssRect::new(0.0, 20.0, 10.0, 40.0)));
    assert!(!r.overlaps(&CssRect::new(10.0, 60.0, 30.0, 10.0)));
    assert!(!r.overlaps(&CssRect::new(10.0, 10.0, 30.0, 10.0)));
    assert!(r.overlaps(&CssRect::new(39.5, 20.0, 10.0, 40.0)));
    assert!(r.overlaps(&CssRect::new(0.5, 20.0, 10.0, 40.0)));
    assert!(r.overlaps(&CssRect::new(10.0, 59.5, 30.0, 10.0)));
    assert!(r.overlaps(&CssRect::new(10.0, 10.5, 30.0, 10.0)));
}

#[test]
fn hit_test_prefers_highest_z_breaks_ties_last_and_skips_disabled() {
    let rect = CssRect::new(0.0, 0.0, 100.0, 50.0);
    let nodes = vec![
        node("low", HitRole::Canvas, rect, 1, true),
        node("high_first", HitRole::Button, rect, 10, true),
        node("high_last", HitRole::Slider, rect, 10, true),
        node("disabled_top", HitRole::Tab, rect, 99, false),
    ];
    let hit = hit_test(&nodes, 50.0, 25.0).expect("must hit");
    assert_eq!(hit.id, "high_last");
    assert_eq!(hit.role, HitRole::Slider);

    let reordered = vec![
        node("top", HitRole::Button, rect, 10, true),
        node("bottom", HitRole::Readout, rect, 1, true),
    ];
    assert_eq!(hit_test(&reordered, 50.0, 25.0).expect("hit").id, "top");
    assert!(hit_test(&nodes, 100.0, 25.0).is_none());

    // Serde snake_case pin on HitRole + round-trip on HitNode.
    assert_eq!(
        serde_json::to_string(&HitRole::Button).unwrap(),
        "\"button\""
    );
    assert_eq!(
        serde_json::to_string(&HitRole::Readout).unwrap(),
        "\"readout\""
    );
    let rt: HitNode = serde_json::from_str(&serde_json::to_string(&nodes[0]).unwrap()).unwrap();
    assert_eq!(rt, nodes[0]);
}

#[test]
fn detect_same_z_overlaps_fails_closed_on_invalid_rects_and_ignores_disabled() {
    let nodes = vec![
        node(
            "a",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 50.0, 20.0),
            5,
            true,
        ),
        node(
            "b_overlap",
            HitRole::Button,
            CssRect::new(40.0, 10.0, 50.0, 20.0),
            5,
            true,
        ),
        node(
            "c_diff_z",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 50.0, 20.0),
            6,
            true,
        ),
        node(
            "d_disabled",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 50.0, 20.0),
            5,
            false,
        ),
        node(
            "e_touching",
            HitRole::Button,
            CssRect::new(90.0, 10.0, 20.0, 20.0),
            5,
            true,
        ),
    ];
    assert_eq!(
        detect_same_z_overlaps(&nodes).expect("valid rects"),
        vec![("a".to_string(), "b_overlap".to_string())]
    );

    // Kills removing .filter(|_| a.enabled): disabled node listed FIRST must NOT pair with enabled node.
    let disabled_first = vec![
        node(
            "x_disabled",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 50.0, 20.0),
            5,
            false,
        ),
        node(
            "y_enabled",
            HitRole::Button,
            CssRect::new(10.0, 10.0, 50.0, 20.0),
            5,
            true,
        ),
    ];
    assert!(detect_same_z_overlaps(&disabled_first)
        .expect("valid")
        .is_empty());

    // Fail-closed: NaN or zero-size enabled node must return Err instead of silently hiding collisions.
    let nan_node = vec![
        node(
            "bad_nan",
            HitRole::Button,
            CssRect::new(0.0, 0.0, f32::NAN, 10.0),
            5,
            true,
        ),
        node(
            "ok",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 10.0, 10.0),
            5,
            true,
        ),
    ];
    assert_eq!(
        detect_same_z_overlaps(&nan_node).unwrap_err(),
        "invalid rect on enabled node bad_nan"
    );
    let zero_node = vec![
        node(
            "ok",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 10.0, 10.0),
            5,
            true,
        ),
        node(
            "bad_zero",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 0.0, 10.0),
            5,
            true,
        ),
    ];
    assert_eq!(
        detect_same_z_overlaps(&zero_node).unwrap_err(),
        "invalid rect on enabled node bad_zero"
    );

    // First-match ordering: two invalid enabled nodes must report the FIRST one (kills .rev().find).
    let two_bad = vec![
        node(
            "a",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 0.0, 10.0),
            5,
            true,
        ),
        node(
            "b",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 10.0, f32::NAN),
            5,
            true,
        ),
    ];
    assert_eq!(
        detect_same_z_overlaps(&two_bad).unwrap_err(),
        "invalid rect on enabled node a"
    );

    // Disabled invalid node must NOT trigger Err (kills removing n.enabled && in find).
    let disabled_invalid = vec![
        node(
            "d",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 0.0, 10.0),
            5,
            false,
        ),
        node(
            "ok",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 10.0, 10.0),
            5,
            true,
        ),
    ];
    assert!(detect_same_z_overlaps(&disabled_invalid)
        .expect("disabled invalid must be ignored")
        .is_empty());

    // export_qa_report_json: propagates Err on invalid enabled node AND reports non-empty overlaps + exact JSON keys.
    struct StubHost(Vec<HitNode>);
    impl QaAppHost for StubHost {
        fn qa_hit_nodes(&self) -> Vec<HitNode> {
            self.0.clone()
        }
        fn qa_snapshot(&self, frame: u64) -> StateSnapshot {
            StateSnapshot::new(frame, BTreeMap::new())
        }
    }
    let err = export_qa_report_json(&StubHost(nan_node), 1, (5.0, 5.0)).unwrap_err();
    assert_eq!(err, "invalid rect on enabled node bad_nan");

    let overlap_host = StubHost(vec![
        node(
            "a",
            HitRole::Button,
            CssRect::new(0.0, 0.0, 20.0, 20.0),
            1,
            true,
        ),
        node(
            "b",
            HitRole::Button,
            CssRect::new(10.0, 10.0, 20.0, 20.0),
            1,
            true,
        ),
    ]);
    let (json, meta) = export_qa_report_json(&overlap_host, 2, (5.0, 5.0)).expect("overlap report");
    let expected_hash = StateSnapshot::new(2, BTreeMap::new()).state_hash;
    assert_eq!(meta, format!("qa_hash={expected_hash} nodes=2 overlaps=1"));
    // Full-string compare pins top-level key order AND all nested JSON field names.
    let expected_json = format!(
        r#"{{"snapshot":{{"frame":2,"readouts":{{}},"non_finite_count":0,"state_hash":"{expected_hash}"}},"hit_nodes":[{{"id":"a","role":"button","rect":{{"x":0.0,"y":0.0,"w":20.0,"h":20.0}},"z":1,"enabled":true}},{{"id":"b","role":"button","rect":{{"x":10.0,"y":10.0,"w":20.0,"h":20.0}},"z":1,"enabled":true}}],"same_z_overlaps":[["a","b"]],"first_hit_id":"a","probe":[5.0,5.0]}}"#
    );
    assert_eq!(json, expected_json);
    assert_eq!(
        export_qa_report_json(&overlap_host, 2, (f32::NAN, 5.0)).unwrap_err(),
        "non-finite probe"
    );
    assert_eq!(
        export_qa_report_json(&overlap_host, 2, (5.0, f32::INFINITY)).unwrap_err(),
        "non-finite probe"
    );
}

#[test]
fn state_snapshot_normalizes_neg_zero_counts_non_finite_and_pins_golden_blake3() {
    let mut r_pos = BTreeMap::new();
    r_pos.insert("a".to_string(), 0.0_f64);
    r_pos.insert("b".to_string(), 42.5);
    let mut r_neg = BTreeMap::new();
    r_neg.insert("b".to_string(), 42.5);
    r_neg.insert("a".to_string(), -0.0_f64);

    let s_pos = StateSnapshot::new(7, r_pos);
    let s_neg = StateSnapshot::new(7, r_neg);
    assert_eq!(s_pos.frame, 7);
    assert_eq!(s_neg.frame, 7);
    assert_eq!(s_pos.non_finite_count, 0);
    assert_eq!(s_neg.non_finite_count, 0);
    assert_eq!(s_neg.readouts["a"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_pos.state_hash, s_neg.state_hash);

    // Pin exact BLAKE3 wire encoding (kills to_le_bytes->to_be_bytes, k.len() removal, clean->raw).
    let mut expected_h = blake3::Hasher::new();
    expected_h.update(&7u64.to_le_bytes());
    expected_h.update(&1u64.to_le_bytes());
    expected_h.update(b"a");
    expected_h.update(&0.0_f64.to_bits().to_le_bytes());
    expected_h.update(&1u64.to_le_bytes());
    expected_h.update(b"b");
    expected_h.update(&42.5_f64.to_bits().to_le_bytes());
    expected_h.update(&0u64.to_le_bytes());
    assert_eq!(s_pos.state_hash, expected_h.finalize().to_hex().to_string());

    // Different frame changes hash.
    let s_frame8 = StateSnapshot::new(8, s_pos.readouts.clone());
    assert_ne!(s_pos.state_hash, s_frame8.state_hash);

    // Non-finite values increment non_finite_count, sanitize to +0.0, and match exact BLAKE3 vector.
    let mut r_bad = BTreeMap::new();
    r_bad.insert("a".to_string(), f64::NAN);
    r_bad.insert("b".to_string(), f64::INFINITY);
    r_bad.insert("c".to_string(), f64::NEG_INFINITY);
    let s_bad = StateSnapshot::new(7, r_bad);
    assert_eq!(s_bad.non_finite_count, 3);
    assert_eq!(s_bad.readouts["a"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_bad.readouts["b"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_bad.readouts["c"].to_bits(), 0.0_f64.to_bits());
    let mut bad_h = blake3::Hasher::new();
    bad_h.update(&7u64.to_le_bytes());
    for k in ["a", "b", "c"] {
        bad_h.update(&(k.len() as u64).to_le_bytes());
        bad_h.update(k.as_bytes());
        bad_h.update(&0.0_f64.to_bits().to_le_bytes());
    }
    bad_h.update(&3u64.to_le_bytes());
    assert_eq!(s_bad.state_hash, bad_h.finalize().to_hex().to_string());

    // Length prefix prevents ("a","bc") vs ("ab","c") concatenation collision.
    let mut r1 = BTreeMap::new();
    r1.insert("ab".to_string(), 1.0);
    r1.insert("c".to_string(), 2.0);
    let mut r2 = BTreeMap::new();
    r2.insert("a".to_string(), 1.0);
    r2.insert("bc".to_string(), 2.0);
    assert_ne!(
        StateSnapshot::new(1, r1).state_hash,
        StateSnapshot::new(1, r2).state_hash
    );
}

#[test]
fn trace_monitor_app_qa_host_pins_exact_geometry_z_order_and_snapshots() {
    let mut app = TraceMonitorApp::new(8);
    let empty_snap = app.qa_snapshot(0);
    assert_eq!(empty_snap.frame, 0);
    assert_eq!(empty_snap.readouts["frame_count"], 0.0);
    assert_eq!(empty_snap.readouts["paused"], 0.0);
    assert!(!empty_snap.readouts.contains_key("latest_ms"));
    assert_eq!(empty_snap.non_finite_count, 0);

    let _ = app.update(TraceMsg::Sample(BrickTraceFrame {
        brick_name: "attn".to_string(),
        brick_ms: 2.5,
        alloc_count: 1,
        h2d_count: 0,
        sync_count: 1,
        tok_s: 120.0,
    }));
    let _ = app.update(TraceMsg::Sample(BrickTraceFrame {
        brick_name: "ffn".to_string(),
        brick_ms: 1.5,
        alloc_count: 0,
        h2d_count: 0,
        sync_count: 0,
        tok_s: 135.0,
    }));
    let _ = app.update(TraceMsg::TogglePause);

    let nodes = app.qa_hit_nodes();
    assert_eq!(nodes.len(), 4);
    assert!(detect_same_z_overlaps(&nodes).expect("valid").is_empty());
    assert!(nodes.iter().all(|n| n.rect.x >= 12.0));
    // Pin exact roles, rects, and z-order directly (kills sub-0.1 & role mutants).
    assert_eq!(nodes[0].role, HitRole::Button);
    assert_eq!(nodes[1].role, HitRole::Button);
    assert_eq!(nodes[2].role, HitRole::Readout);
    assert_eq!(nodes[3].role, HitRole::Readout);
    assert_eq!(nodes[0].rect, CssRect::new(12.0, 6.0, 80.0, 24.0));
    assert_eq!(nodes[1].rect, CssRect::new(100.0, 6.0, 80.0, 24.0));
    assert_eq!(nodes[2].rect, CssRect::new(12.0, 48.0, 200.0, 14.0));
    assert_eq!(nodes[3].rect, CssRect::new(12.0, 64.0, 200.0, 14.0));
    assert_eq!(nodes[0].z, 10);
    assert_eq!(nodes[1].z, 10);
    assert_eq!(nodes[2].z, 0);
    assert_eq!(nodes[3].z, 0);
    // Pin full-precision probe serialization (kills 12.04 -> 12.0 rounding).
    let (probe_json, _) = export_qa_report_json(&app, 1, (12.04, 6.04)).expect("probe json");
    assert!(probe_json.contains(r#""probe":[12.04,6.04]"#));

    // Pin exact pause button edges (x=12, y=6, w=80, h=24 -> [12,92) x [6,30)).
    assert_eq!(hit_test(&nodes, 12.0, 12.0).expect("left").id, "qa-pause");
    assert!(hit_test(&nodes, 11.999, 12.0).is_none());
    assert_eq!(hit_test(&nodes, 20.0, 6.0).expect("top").id, "qa-pause");
    assert!(hit_test(&nodes, 20.0, 5.999).is_none());
    assert_eq!(hit_test(&nodes, 91.9, 12.0).expect("right").id, "qa-pause");
    assert!(hit_test(&nodes, 92.0, 12.0).is_none());
    assert_eq!(hit_test(&nodes, 20.0, 29.9).expect("bottom").id, "qa-pause");
    assert!(hit_test(&nodes, 20.0, 30.0).is_none());

    // Pin exact reset button edges (x=100, y=6, w=80, h=24 -> [100,180) x [6,30)).
    assert!(hit_test(&nodes, 99.9, 12.0).is_none());
    assert_eq!(
        hit_test(&nodes, 100.5, 12.0).expect("reset L").id,
        "qa-reset"
    );
    assert_eq!(
        hit_test(&nodes, 179.9, 12.0).expect("reset R").id,
        "qa-reset"
    );
    assert!(hit_test(&nodes, 180.0, 12.0).is_none());
    assert!(hit_test(&nodes, 110.0, 5.999).is_none());
    assert_eq!(
        hit_test(&nodes, 110.0, 6.0).expect("reset T").id,
        "qa-reset"
    );
    assert_eq!(
        hit_test(&nodes, 110.0, 29.9).expect("reset B").id,
        "qa-reset"
    );
    assert!(hit_test(&nodes, 110.0, 30.0).is_none());

    // Pin exact readout bar edges (x=12, y=48+16*i, w=200, h=14 -> [12,212) x [48,62) and [64,78)).
    assert_eq!(
        hit_test(&nodes, 12.0, 50.0).expect("bar0 L").id,
        "qa-brick-0-attn"
    );
    assert!(hit_test(&nodes, 11.999, 50.0).is_none());
    assert_eq!(
        hit_test(&nodes, 211.9, 50.0).expect("bar0 R").id,
        "qa-brick-0-attn"
    );
    assert!(hit_test(&nodes, 212.0, 50.0).is_none());
    assert_eq!(
        hit_test(&nodes, 20.0, 61.9).expect("bar0 B").id,
        "qa-brick-0-attn"
    );
    assert!(hit_test(&nodes, 20.0, 62.0).is_none());
    assert!(hit_test(&nodes, 20.0, 63.5).is_none());
    assert_eq!(
        hit_test(&nodes, 20.0, 64.0).expect("bar1 T").id,
        "qa-brick-1-ffn"
    );

    let snap = app.qa_snapshot(1);
    assert_eq!(snap.frame, 1);
    assert_eq!(snap.readouts["frame_count"], 2.0);
    assert_eq!(snap.readouts["paused"], 1.0);
    assert_eq!(snap.readouts["latest_ms"], 1.5);
    assert_eq!(snap.readouts["latest_tok_s"], 135.0);
    assert_eq!(snap.non_finite_count, 0);
}
