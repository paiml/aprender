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
    let r = CssRect {
        x: 10.0,
        y: 20.0,
        w: 30.0,
        h: 40.0,
    };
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
        CssRect {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 10.0,
        },
        CssRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 0.0,
        },
        CssRect {
            x: 0.0,
            y: 0.0,
            w: -1.0,
            h: 10.0,
        },
        CssRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: -1.0,
        },
        CssRect {
            x: f32::NAN,
            y: 0.0,
            w: 10.0,
            h: 10.0,
        },
        CssRect {
            x: 0.0,
            y: f32::INFINITY,
            w: 10.0,
            h: 10.0,
        },
        CssRect {
            x: 0.0,
            y: 0.0,
            w: f32::INFINITY,
            h: 10.0,
        },
        CssRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: f32::NAN,
        },
    ] {
        assert!(!bad.is_valid());
        assert!(!bad.contains(0.5, 0.5));
        assert!(!bad.overlaps(&r));
        assert!(!r.overlaps(&bad));
    }

    // Touching edges on all 4 sides do NOT overlap; 0.5px penetration DOES overlap.
    assert!(!r.overlaps(&CssRect {
        x: 40.0,
        y: 20.0,
        w: 10.0,
        h: 40.0
    }));
    assert!(!r.overlaps(&CssRect {
        x: 0.0,
        y: 20.0,
        w: 10.0,
        h: 40.0
    }));
    assert!(!r.overlaps(&CssRect {
        x: 10.0,
        y: 60.0,
        w: 30.0,
        h: 10.0
    }));
    assert!(!r.overlaps(&CssRect {
        x: 10.0,
        y: 10.0,
        w: 30.0,
        h: 10.0
    }));
    assert!(r.overlaps(&CssRect {
        x: 39.5,
        y: 20.0,
        w: 10.0,
        h: 40.0
    }));
    assert!(r.overlaps(&CssRect {
        x: 0.5,
        y: 20.0,
        w: 10.0,
        h: 40.0
    }));
    assert!(r.overlaps(&CssRect {
        x: 10.0,
        y: 59.5,
        w: 30.0,
        h: 10.0
    }));
    assert!(r.overlaps(&CssRect {
        x: 10.0,
        y: 10.5,
        w: 30.0,
        h: 10.0
    }));
}

#[test]
fn hit_test_prefers_highest_z_breaks_ties_last_and_skips_disabled() {
    let rect = CssRect {
        x: 0.0,
        y: 0.0,
        w: 100.0,
        h: 50.0,
    };
    let nodes = vec![
        node("low", HitRole::Canvas, rect, 1, true),
        node("high_first", HitRole::Button, rect, 10, true),
        node("high_last", HitRole::Slider, rect, 10, true),
        node("disabled_top", HitRole::Tab, rect, 99, false),
    ];
    let hit = hit_test(&nodes, 50.0, 25.0).expect("must hit");
    assert_eq!(hit.id, "high_last");
    assert_eq!(hit.role, HitRole::Slider);

    // Lower z listed after higher z must NOT override higher z.
    let reordered = vec![
        node("top", HitRole::Button, rect, 10, true),
        node("bottom", HitRole::Readout, rect, 1, true),
    ];
    assert_eq!(hit_test(&reordered, 50.0, 25.0).expect("hit").id, "top");

    // Outside point returns None.
    assert!(hit_test(&nodes, 100.0, 25.0).is_none());
}

#[test]
fn detect_same_z_overlaps_ignores_different_z_disabled_and_touching() {
    let nodes = vec![
        node(
            "a",
            HitRole::Button,
            CssRect {
                x: 0.0,
                y: 0.0,
                w: 50.0,
                h: 20.0,
            },
            5,
            true,
        ),
        node(
            "b_overlap",
            HitRole::Button,
            CssRect {
                x: 40.0,
                y: 10.0,
                w: 50.0,
                h: 20.0,
            },
            5,
            true,
        ),
        node(
            "c_diff_z",
            HitRole::Button,
            CssRect {
                x: 0.0,
                y: 0.0,
                w: 50.0,
                h: 20.0,
            },
            6,
            true,
        ),
        node(
            "d_disabled",
            HitRole::Button,
            CssRect {
                x: 0.0,
                y: 0.0,
                w: 50.0,
                h: 20.0,
            },
            5,
            false,
        ),
        node(
            "e_touching",
            HitRole::Button,
            CssRect {
                x: 90.0,
                y: 10.0,
                w: 20.0,
                h: 20.0,
            },
            5,
            true,
        ),
    ];
    assert_eq!(
        detect_same_z_overlaps(&nodes),
        vec![("a".to_string(), "b_overlap".to_string())]
    );
}

#[test]
fn state_snapshot_normalizes_neg_zero_counts_non_finite_and_hashes_deterministically() {
    let mut r_pos = BTreeMap::new();
    r_pos.insert("a".to_string(), 0.0_f64);
    r_pos.insert("b".to_string(), 42.5);
    let mut r_neg = BTreeMap::new();
    r_neg.insert("b".to_string(), 42.5);
    r_neg.insert("a".to_string(), -0.0_f64);

    let s_pos = StateSnapshot::new(7, r_pos);
    let s_neg = StateSnapshot::new(7, r_neg);
    assert_eq!(s_pos.non_finite_count, 0);
    assert_eq!(s_neg.non_finite_count, 0);
    assert_eq!(s_neg.readouts["a"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_pos.state_hash, s_neg.state_hash);
    assert_eq!(s_pos.state_hash.len(), 64);

    // Different frame changes hash.
    let s_frame8 = StateSnapshot::new(8, s_pos.readouts.clone());
    assert_ne!(s_pos.state_hash, s_frame8.state_hash);

    // Non-finite values increment non_finite_count, sanitize to +0.0, and change hash.
    let mut r_bad = BTreeMap::new();
    r_bad.insert("a".to_string(), f64::NAN);
    r_bad.insert("b".to_string(), f64::INFINITY);
    r_bad.insert("c".to_string(), f64::NEG_INFINITY);
    let s_bad = StateSnapshot::new(7, r_bad);
    assert_eq!(s_bad.non_finite_count, 3);
    assert_eq!(s_bad.readouts["a"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_bad.readouts["b"].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s_bad.readouts["c"].to_bits(), 0.0_f64.to_bits());

    let mut r_zero = BTreeMap::new();
    r_zero.insert("a".to_string(), 0.0);
    r_zero.insert("b".to_string(), 0.0);
    r_zero.insert("c".to_string(), 0.0);
    let s_zero = StateSnapshot::new(7, r_zero);
    assert_ne!(s_bad.state_hash, s_zero.state_hash);

    // Key boundary length prefix prevents ("ab","c") vs ("a","bc") collision.
    let mut r1 = BTreeMap::new();
    r1.insert("ab".to_string(), 1.0);
    let mut r2 = BTreeMap::new();
    r2.insert("a".to_string(), 1.0);
    assert_ne!(
        StateSnapshot::new(1, r1).state_hash,
        StateSnapshot::new(1, r2).state_hash
    );
}

#[test]
fn trace_monitor_app_qa_host_has_zero_overlaps_and_accurate_snapshots() {
    let mut app = TraceMonitorApp::new(8);
    // Empty app snapshot has frame_count=0, paused=0, no latest_ms.
    let empty_snap = app.qa_snapshot(0);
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
    assert!(detect_same_z_overlaps(&nodes).is_empty());
    // All nodes must respect >= 12px left padding (PMAT Bug #1).
    assert!(nodes.iter().all(|n| n.rect.x >= 12.0));
    assert_eq!(hit_test(&nodes, 20.0, 12.0).expect("pause").id, "qa-pause");
    assert_eq!(hit_test(&nodes, 110.0, 12.0).expect("reset").id, "qa-reset");
    assert_eq!(
        hit_test(&nodes, 20.0, 50.0).expect("bar0").id,
        "qa-brick-0-attn"
    );
    assert_eq!(
        hit_test(&nodes, 20.0, 66.0).expect("bar1").id,
        "qa-brick-1-ffn"
    );

    let snap = app.qa_snapshot(1);
    assert_eq!(snap.readouts["frame_count"], 2.0);
    assert_eq!(snap.readouts["paused"], 1.0);
    assert_eq!(snap.readouts["latest_ms"], 1.5);
    assert_eq!(snap.readouts["latest_tok_s"], 135.0);
    assert_eq!(snap.non_finite_count, 0);
}
