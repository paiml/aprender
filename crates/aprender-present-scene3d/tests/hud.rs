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
    assert!(project_hud_labels(&cam, &nodes, 200.0, 0.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, -1.0, 200.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, 200.0, -1.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, f32::NAN, 200.0, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, 200.0, f32::NAN, 8).is_empty());
    assert!(project_hud_labels(&cam, &nodes, f32::INFINITY, 200.0, 8).is_empty());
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

fn world_at_exact_screen(
    cam: &Camera3D,
    target_sx: f32,
    target_sy: f32,
    w: f32,
    h: f32,
) -> [f32; 3] {
    for pz in [3.2_f32, 2.2, 1.2, 0.2] {
        let mut lo_x = -20.0_f32;
        let mut hi_x = 20.0_f32;
        for _ in 0..64 {
            let mid = 0.5 * (lo_x + hi_x);
            if cam
                .project([mid, 0.0, pz], w, h)
                .is_some_and(|[sx, _, _]| sx < target_sx)
            {
                lo_x = mid;
            } else {
                hi_x = mid;
            }
        }
        let Some(rx) = [lo_x, hi_x].into_iter().find(|&x| {
            cam.project([x, 0.0, pz], w, h)
                .is_some_and(|[sx, _, _]| sx == target_sx)
        }) else {
            continue;
        };

        let mut lo_y = -20.0_f32;
        let mut hi_y = 20.0_f32;
        for _ in 0..64 {
            let mid = 0.5 * (lo_y + hi_y);
            if cam
                .project([rx, mid, pz], w, h)
                .is_some_and(|[_, sy, _]| sy > target_sy)
            {
                lo_y = mid;
            } else {
                hi_y = mid;
            }
        }
        let Some(ry) = [lo_y, hi_y].into_iter().find(|&y| {
            cam.project([rx, y, pz], w, h)
                .is_some_and(|[_, sy, _]| sy == target_sy)
        }) else {
            continue;
        };

        let pos = [rx, ry, pz];
        let [sx, sy, _] = cam.project(pos, w, h).expect("exact screen projection");
        assert_eq!(sx, target_sx, "exact sx");
        assert_eq!(sy, target_sy, "exact sy");
        return pos;
    }
    panic!("no exact world point found for ({target_sx}, {target_sy}) on {w}x{h}");
}

#[test]
fn exact_aabb_geometry_cap_touching_edges_and_viewport_boundaries() {
    let mut cam = Camera3D::default();
    cam.orbit(-cam.yaw(), -cam.pitch());
    let (w, h) = (256.0_f32, 128.0_f32);

    // 1. Exact center projection + padded label trim: pins 7.0/8.0/16.0, offsets, and .trim().
    let center = [Node3d::new(cam.target(), 0.5, 0, 0, "  abcd  ")];
    let placed = project_hud_labels(&cam, &center, w, h, 4);
    assert_eq!(placed.len(), 1);
    let l = placed[0];
    assert_eq!(l.width, 36.0);
    assert_eq!(l.height, 16.0);
    assert_eq!(l.x, 110.0);
    assert_eq!(l.y, 56.0);
    assert_eq!(l.depth, 4.2_f32);

    // 2. >32-char label cap (min(32) -> 232.0) and non-ASCII chars().count() vs byte len().
    let long_label = "a".repeat(40);
    let long_nodes = [Node3d::new(cam.target(), 0.5, 0, 0, long_label)];
    let placed_long = project_hud_labels(&cam, &long_nodes, w, h, 4);
    assert_eq!(placed_long.len(), 1);
    assert_eq!(placed_long[0].width, 232.0);
    let utf8_nodes = [Node3d::new(cam.target(), 0.5, 0, 0, "éé")]; // 2 chars, 4 UTF-8 bytes
    let placed_utf8 = project_hud_labels(&cam, &utf8_nodes, w, h, 4);
    assert_eq!(placed_utf8.len(), 1);
    assert_eq!(placed_utf8[0].width, 22.0);

    // 3. Bit-exact touching-edge AABB vs 1-ULP overlap (horizontal & vertical, both orderings).
    // Label "ab" has width = 2*7 + 8 = 22.0, height = 16.0.
    let p0 = world_at_exact_screen(&cam, 100.0, 64.0, w, h);
    let p_touch_x = world_at_exact_screen(&cam, 122.0, 64.0, w, h);
    let p_hit_x = world_at_exact_screen(&cam, (122.0_f32).next_down(), 64.0, w, h);
    let p_touch_y = world_at_exact_screen(&cam, 100.0, 80.0, w, h);
    let p_hit_y = world_at_exact_screen(&cam, 100.0, (80.0_f32).next_down(), w, h);
    for pair in [
        [p0, p_touch_x],
        [p_touch_x, p0],
        [p0, p_touch_y],
        [p_touch_y, p0],
    ] {
        let got = project_hud_labels(
            &cam,
            &[
                Node3d::new(pair[0], 0.5, 0, 0, "ab"),
                Node3d::new(pair[1], 0.5, 0, 0, "ab"),
            ],
            w,
            h,
            4,
        );
        assert_eq!(got.len(), 2, "touching edges must not overlap");
    }
    for pair in [[p0, p_hit_x], [p_hit_x, p0], [p0, p_hit_y], [p_hit_y, p0]] {
        let got = project_hud_labels(
            &cam,
            &[
                Node3d::new(pair[0], 0.5, 0, 0, "ab"),
                Node3d::new(pair[1], 0.5, 0, 0, "ab"),
            ],
            w,
            h,
            4,
        );
        assert_eq!(got.len(), 1, "1-ULP overlap must cull second label");
    }

    // 4. Bit-exact viewport boundary edges vs 1-ULP out-of-bounds cull (left, right, top, bottom).
    let edge_in = [
        world_at_exact_screen(&cam, -11.0, 64.0, w, h), // x + 22 == 0.0
        world_at_exact_screen(&cam, w + 11.0, 64.0, w, h), // x == w
        world_at_exact_screen(&cam, 128.0, -8.0, w, h), // y + 16 == 0.0
        world_at_exact_screen(&cam, 128.0, h + 8.0, w, h), // y == h
    ];
    for pos in edge_in {
        let got = project_hud_labels(&cam, &[Node3d::new(pos, 0.5, 0, 0, "ab")], w, h, 4);
        assert_eq!(got.len(), 1, "expected exact-boundary in-bounds label");
    }
    let edge_out = [
        world_at_exact_screen(&cam, -11.0 - 1.0 / 65536.0, 64.0, w, h), // 1 projectable ULP left of 0
        world_at_exact_screen(&cam, (w + 11.0_f32).next_up(), 64.0, w, h), // 1 ULP right of w
        world_at_exact_screen(&cam, 128.0, -8.0 - 1.0 / 131072.0, w, h), // 1 projectable ULP above 0
        world_at_exact_screen(&cam, 128.0, (h + 8.0_f32).next_up(), w, h), // 1 ULP below h
    ];
    for pos in edge_out {
        let got = project_hud_labels(&cam, &[Node3d::new(pos, 0.5, 0, 0, "ab")], w, h, 4);
        assert!(got.is_empty(), "expected out-of-bounds cull");
    }
    // 2^-19 grid-minimum left/right/top/bottom cull pins on a 16x16 viewport.
    let (sw, sh) = (16.0_f32, 16.0_f32);
    let min_step = 1.0_f32 / 524_288.0; // 2^-19
    for (pos, expect_sx, expect_sy) in [
        (
            world_at_exact_screen(&cam, -11.0 - min_step, 8.0, sw, sh),
            -11.0 - min_step,
            8.0,
        ),
        (
            world_at_exact_screen(&cam, sw + 11.0 + min_step, 8.0, sw, sh),
            sw + 11.0 + min_step,
            8.0,
        ),
        (
            world_at_exact_screen(&cam, 8.0, -8.0 - min_step, sw, sh),
            8.0,
            -8.0 - min_step,
        ),
        (
            world_at_exact_screen(&cam, 8.0, sh + 8.0 + min_step, sw, sh),
            8.0,
            sh + 8.0 + min_step,
        ),
    ] {
        let [sx, sy, _] = cam.project(pos, sw, sh).expect("16x16 projection");
        assert_eq!(sx, expect_sx);
        assert_eq!(sy, expect_sy);
        let got = project_hud_labels(&cam, &[Node3d::new(pos, 0.5, 0, 0, "ab")], sw, sh, 4);
        assert!(got.is_empty(), "expected 2^-19 16x16 out-of-bounds cull");
    }
    // 8x4 exact-on-the-edge in-bounds probes (kills inward mutants x <= w - eps, y <= h - eps, etc.).
    let (mw, mh) = (8.0_f32, 4.0_f32);
    for (pos, expect_sx, expect_sy) in [
        (world_at_exact_screen(&cam, -7.5, 2.0, mw, mh), -7.5, 2.0),
        (
            world_at_exact_screen(&cam, mw + 7.5, 2.0, mw, mh),
            mw + 7.5,
            2.0,
        ),
        (world_at_exact_screen(&cam, 4.0, -8.0, mw, mh), 4.0, -8.0),
        (
            world_at_exact_screen(&cam, 4.0, mh + 8.0, mw, mh),
            4.0,
            mh + 8.0,
        ),
    ] {
        let [sx, sy, _] = cam.project(pos, mw, mh).expect("8x4 on-edge projection");
        assert_eq!(sx, expect_sx);
        assert_eq!(sy, expect_sy);
        let got = project_hud_labels(&cam, &[Node3d::new(pos, 0.5, 0, 0, "a")], mw, mh, 4);
        assert_eq!(got.len(), 1, "expected exact 8x4 on-edge label present");
    }
    // 2^-20 grid-minimum left/right/top/bottom cull pins on non-square 8x4 viewport for "a" (w=15).
    let eps20 = 1.0_f32 / 1_048_576.0; // 2^-20
    for (pos, expect_sx, expect_sy) in [
        (
            world_at_exact_screen(&cam, -7.5 - eps20, 2.0, mw, mh),
            -7.5 - eps20,
            2.0,
        ),
        (
            world_at_exact_screen(&cam, mw + 7.5 + eps20, 2.0, mw, mh),
            mw + 7.5 + eps20,
            2.0,
        ),
        (
            world_at_exact_screen(&cam, 4.0, -8.0 - 2.0 * eps20, mw, mh),
            4.0,
            -8.0 - 2.0 * eps20,
        ),
        (
            world_at_exact_screen(&cam, 4.0, mh + 8.0 + eps20, mw, mh),
            4.0,
            mh + 8.0 + eps20,
        ),
    ] {
        let [sx, sy, _] = cam.project(pos, mw, mh).expect("8x4 projection");
        assert_eq!(sx, expect_sx);
        assert_eq!(sy, expect_sy);
        assert!(
            project_hud_labels(&cam, &[Node3d::new(pos, 0.5, 0, 0, "a")], mw, mh, 4).is_empty(),
            "expected 2^-20 8x4 out-of-bounds cull for 1-char label"
        );
    }
}
