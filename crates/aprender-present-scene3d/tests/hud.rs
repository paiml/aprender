use presentar_scene3d::{project_hud_labels, Camera3D, Node3d};

#[test]
fn rejects_invalid_viewports_zero_cap_and_blank_labels() {
    let cam = Camera3D::default();
    let nodes = [
        Node3d::new([0.0, 0.0, 0.0], 0.5, 0, 0, "   "),
        Node3d::new([0.0, 0.0, 0.0], 0.5, 0, 0, ""),
        Node3d::new([0.0, 0.0, 0.0], 0.5, 0, 0, "ok"),
    ];
    assert!(project_hud_labels(&cam, &nodes, 0.0, 200.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, 200.0, -1.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, f32::NAN, 200.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, 200.0, f32::INFINITY, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, 320.0, 200.0, 0).is_empty());

    let placed = project_hud_labels(&cam, &nodes, 320.0, 200.0, 8);
    assert_eq!(placed.len(), 1);
    assert_eq!(placed.first().map(|l| l.idx), Some(2));
}

#[test]
fn nearest_node_wins_aabb_collision_and_tie_breaks_by_index() {
    let cam = Camera3D::default();
    let eye = cam.eye();
    let (_, _, fwd) = cam.basis();
    let near_pos = [
        eye[0] + fwd[0] * 2.0,
        eye[1] + fwd[1] * 2.0,
        eye[2] + fwd[2] * 2.0,
    ];
    let far_pos = [
        eye[0] + fwd[0] * 5.0,
        eye[1] + fwd[1] * 5.0,
        eye[2] + fwd[2] * 5.0,
    ];
    // Far node is listed first; nearer node must still win the overlapping AABB.
    let nodes = [
        Node3d::new(far_pos, 0.5, 0, 0, "far"),
        Node3d::new(near_pos, 0.5, 0, 0, "near"),
    ];
    let placed = project_hud_labels(&cam, &nodes, 320.0, 200.0, 8);
    assert_eq!(placed.len(), 1);
    assert_eq!(placed.first().map(|l| l.idx), Some(1));

    // Equal depth tie-break picks lower index deterministically.
    let tied = [
        Node3d::new(near_pos, 0.5, 0, 0, "first"),
        Node3d::new(near_pos, 0.5, 0, 0, "second"),
    ];
    let placed_tied = project_hud_labels(&cam, &tied, 320.0, 200.0, 8);
    assert_eq!(placed_tied.len(), 1);
    assert_eq!(placed_tied.first().map(|l| l.idx), Some(0));
}

#[test]
fn separates_non_overlapping_nodes_respects_cap_and_culls_offscreen() {
    let cam = Camera3D::default();
    let eye = cam.eye();
    let (right, _, fwd) = cam.basis();
    let left_pos = [
        eye[0] + fwd[0] * 4.0 - right[0] * 1.2,
        eye[1] + fwd[1] * 4.0,
        eye[2] + fwd[2] * 4.0 - right[2] * 1.2,
    ];
    let center_pos = [
        eye[0] + fwd[0] * 4.0,
        eye[1] + fwd[1] * 4.0,
        eye[2] + fwd[2] * 4.0,
    ];
    let right_pos = [
        eye[0] + fwd[0] * 4.0 + right[0] * 1.2,
        eye[1] + fwd[1] * 4.0,
        eye[2] + fwd[2] * 4.0 + right[2] * 1.2,
    ];
    let behind_pos = [
        eye[0] - fwd[0] * 2.0,
        eye[1] - fwd[1] * 2.0,
        eye[2] - fwd[2] * 2.0,
    ];
    let offscreen_pos = [
        eye[0] + fwd[0] * 4.0 + right[0] * 50.0,
        eye[1] + fwd[1] * 4.0,
        eye[2] + fwd[2] * 4.0 + right[2] * 50.0,
    ];
    let nodes = [
        Node3d::new(left_pos, 0.5, 0, 0, "L"),
        Node3d::new(center_pos, 0.5, 0, 0, "C"),
        Node3d::new(right_pos, 0.5, 0, 0, "R"),
        Node3d::new(behind_pos, 0.5, 0, 0, "Behind"),
        Node3d::new(offscreen_pos, 0.5, 0, 0, "Offscreen"),
    ];
    let all = project_hud_labels(&cam, &nodes, 640.0, 400.0, 8);
    assert_eq!(all.len(), 3);
    let capped = project_hud_labels(&cam, &nodes, 640.0, 400.0, 2);
    assert_eq!(capped.len(), 2);
}
