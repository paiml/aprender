use super::*;

fn canonical_tree() -> StateNode {
    StateNode {
        x: 0.0,
        y: 0.0,
        width: 800.0,
        height: 600.0,
        visible: true,
        dirty: false,
        label: "app-root".to_string(),
        children: vec![
            StateNode {
                x: 16.0,
                y: 24.5,
                width: 240.0,
                height: 32.0,
                visible: true,
                dirty: true,
                label: "header".to_string(),
                children: Vec::new(),
            },
            StateNode {
                x: 16.0,
                y: 72.0,
                width: 768.0,
                height: 512.0,
                visible: true,
                dirty: false,
                label: "canvas".to_string(),
                children: Vec::new(),
            },
        ],
    }
}

#[test]
fn d3_identical_state_produces_identical_digest() {
    let tree = canonical_tree();
    let first = hash_state_node(&tree).expect("valid tree hashes");
    let second = hash_state_node(&tree).expect("repeated hash succeeds");
    assert_eq!(first, second);
    assert_eq!(first.to_hex().len(), 64);
}

#[test]
fn d3_negative_zero_canonicalizes_to_positive_zero() {
    let pos = canonical_tree();
    let mut neg = canonical_tree();
    neg.x = -0.0;
    neg.y = -0.0;
    neg.children[0].x = -0.0;
    let mut pos_child = pos.clone();
    pos_child.children[0].x = 0.0;
    assert_eq!(
        hash_state_node(&pos_child).expect("pos zero"),
        hash_state_node(&neg).expect("neg zero")
    );
}

#[test]
fn d3_non_finite_floats_fail_closed() {
    for (bad_val, target, field_name, expected_path) in [
        (f32::NAN, "root_x", "x", "root"),
        (f32::NAN, "root_y", "y", "root"),
        (f32::NAN, "child0_x", "x", "root/0"),
        (f32::NAN, "child1_y", "y", "root/1"),
        (f32::INFINITY, "child0_width", "width", "root/0"),
        (f32::NEG_INFINITY, "child1_height", "height", "root/1"),
    ] {
        let mut tree = canonical_tree();
        match target {
            "root_x" => tree.x = bad_val,
            "root_y" => tree.y = bad_val,
            "child0_x" => tree.children[0].x = bad_val,
            "child1_y" => tree.children[1].y = bad_val,
            "child0_width" => tree.children[0].width = bad_val,
            _ => tree.children[1].height = bad_val,
        }
        let err = hash_state_node(&tree).expect_err("non-finite float must fail closed");
        assert!(
            matches!(err, StateHashError::NonFiniteFloat { field, ref path } if field == field_name && path == expected_path),
            "unexpected error: {err:?}"
        );
    }
}

#[test]
fn d3_golden_digest_vector_for_canonical_tree() {
    let digest = hash_state_node(&canonical_tree()).expect("canonical tree hashes");
    // Verify exact pinned BLAKE3 hex vector (endian- and pointer-width-independent).
    assert_eq!(
        digest.to_hex(),
        "1c6998fa46270cdb24b27edc308e13d7e6f242ab4bbb886b52f245176e5b8c5b"
    );
}

#[test]
fn d3_single_field_mutation_changes_digest() {
    let base_tree = canonical_tree();
    let base = hash_state_node(&base_tree).expect("base hashes");

    let mut mut_x = base_tree.clone();
    mut_x.x = 1.0;
    assert_ne!(hash_state_node(&mut_x).expect("x"), base);

    let mut mut_y = base_tree.clone();
    mut_y.y = 1.0;
    assert_ne!(hash_state_node(&mut_y).expect("y"), base);

    let mut mut_w = base_tree.clone();
    mut_w.width = 801.0;
    assert_ne!(hash_state_node(&mut_w).expect("width"), base);

    let mut mut_h = base_tree.clone();
    mut_h.height = 601.0;
    assert_ne!(hash_state_node(&mut_h).expect("height"), base);

    let mut mut_vis = base_tree.clone();
    mut_vis.visible = false;
    assert_ne!(hash_state_node(&mut_vis).expect("visible"), base);

    let mut mut_dirty = base_tree.clone();
    mut_dirty.dirty = true;
    assert_ne!(hash_state_node(&mut_dirty).expect("dirty"), base);

    let mut mut_label = base_tree.clone();
    mut_label.label.push('!');
    assert_ne!(hash_state_node(&mut_label).expect("label"), base);

    let mut mut_order = base_tree;
    mut_order.children.swap(0, 1);
    assert_ne!(hash_state_node(&mut_order).expect("child order"), base);
}
