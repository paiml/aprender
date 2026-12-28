//! Deterministic 2D hole-aware ear-clipping polygon triangulator for STEP B-Rep faces.

/// Signed area of a 2D polygon (`> 0` for CCW, `< 0` for CW).
pub(crate) fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// 2D cross product `(b - a) x (c - a)`.
#[inline]
fn cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Point-in-triangle test (inclusive of boundary, assumes CCW `(a, b, c)`).
fn point_in_tri_ccw(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let eps = -1e-12;
    cross_2d(a, b, p) >= eps && cross_2d(b, c, p) >= eps && cross_2d(c, a, p) >= eps
}

/// Triangulate a 2D polygon with optional holes.
///
/// `outer` is a list of 2D vertices (oriented CCW internally if needed) and `holes` is a list
/// of hole loops (oriented CW internally if needed). Returns `(merged_points, triangle_indices)`
/// where every triangle is CCW in 2D.
pub(crate) fn triangulate_polygon_with_holes(
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
    let mut outer_pts = dedup_consecutive_2d(outer);
    if outer_pts.len() < 3 {
        return (Vec::new(), Vec::new());
    }
    if signed_area_2d(&outer_pts) < 0.0 {
        outer_pts.reverse();
    }

    let mut clean_holes: Vec<Vec<[f64; 2]>> = holes
        .iter()
        .map(|h| {
            let mut hp = dedup_consecutive_2d(h);
            if signed_area_2d(&hp) > 0.0 {
                hp.reverse();
            }
            hp
        })
        .filter(|h| h.len() >= 3)
        .collect();

    // Sort holes by descending maximum X for deterministic bridge splicing (Eberly's algorithm).
    clean_holes.sort_by(|a, b| {
        let ma = max_x_val(a);
        let mb = max_x_val(b);
        mb.total_cmp(&ma)
    });

    let mut all_pts = outer_pts;
    let mut ring: Vec<usize> = (0..all_pts.len()).collect();

    for hole in clean_holes {
        let base = all_pts.len();
        all_pts.extend_from_slice(&hole);
        let hole_ring: Vec<usize> = (base..base + hole.len()).collect();
        ring = splice_hole(&all_pts, &ring, &hole_ring);
    }

    let tris = ear_clip(&all_pts, &ring);
    (all_pts, tris)
}

fn max_x_val(pts: &[[f64; 2]]) -> f64 {
    pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max)
}

fn dedup_consecutive_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&last) = out.last() {
            if (p[0] - last[0]).hypot(p[1] - last[1]) <= 1e-10 {
                continue;
            }
        }
        out.push(p);
    }
    while out.len() > 1 {
        let first = out[0];
        let last = out[out.len() - 1];
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-10 {
            out.pop();
        } else {
            break;
        }
    }
    out
}

/// Splice a CW hole ring into a CCW outer ring by finding a mutually visible bridge vertex.
fn splice_hole(pts: &[[f64; 2]], outer: &[usize], hole: &[usize]) -> Vec<usize> {
    let h_pos = hole
        .iter()
        .enumerate()
        .max_by(|(_, &ia), (_, &ib)| {
            pts[ia][0]
                .total_cmp(&pts[ib][0])
                .then_with(|| pts[ia][1].total_cmp(&pts[ib][1]))
        })
        .map_or(0, |(idx, _)| idx);
    let m = pts[hole[h_pos]];

    let bridge_pos = find_bridge_vertex(pts, outer, m);

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=bridge_pos]);
    for i in 0..hole.len() {
        merged.push(hole[(h_pos + i) % hole.len()]);
    }
    merged.push(hole[h_pos]);
    merged.push(outer[bridge_pos]);
    merged.extend_from_slice(&outer[bridge_pos + 1..]);
    merged
}

/// Find the visible outer ring vertex for a hole's rightmost point `m` (Eberly bridge rule).
fn find_bridge_vertex(pts: &[[f64; 2]], outer: &[usize], m: [f64; 2]) -> usize {
    let Some((best_x, ei, ej)) = raycast_right_edge(pts, outer, m) else {
        return nearest_outer_vertex(pts, outer, m);
    };
    let candidate_pos = if pts[outer[ei]][0] >= pts[outer[ej]][0] {
        ei
    } else {
        ej
    };
    refine_bridge_candidate(pts, outer, m, [best_x, m[1]], candidate_pos)
}

fn raycast_right_edge(
    pts: &[[f64; 2]],
    outer: &[usize],
    m: [f64; 2],
) -> Option<(f64, usize, usize)> {
    let n = outer.len();
    let mut best_x = f64::INFINITY;
    let mut hit: Option<(usize, usize)> = None;
    for i in 0..n {
        let a = pts[outer[i]];
        let b = pts[outer[(i + 1) % n]];
        let crosses = (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]);
        if !crosses {
            continue;
        }
        let ix = a[0] + ((m[1] - a[1]) / (b[1] - a[1])) * (b[0] - a[0]);
        if ix >= m[0] - 1e-10 && ix < best_x {
            best_x = ix;
            hit = Some((i, (i + 1) % n));
        }
    }
    hit.map(|(ei, ej)| (best_x, ei, ej))
}

fn refine_bridge_candidate(
    pts: &[[f64; 2]],
    outer: &[usize],
    m: [f64; 2],
    i_pt: [f64; 2],
    candidate_pos: usize,
) -> usize {
    let p_cand = pts[outer[candidate_pos]];
    let tri_ccw = cross_2d(m, i_pt, p_cand) >= 0.0;
    let mut best_pos = candidate_pos;
    let mut best_angle = f64::INFINITY;
    let mut best_dist2 = f64::INFINITY;

    for (k, &vi) in outer.iter().enumerate() {
        if k == candidate_pos {
            continue;
        }
        let v = pts[vi];
        let inside = if tri_ccw {
            point_in_tri_ccw(v, m, i_pt, p_cand)
        } else {
            point_in_tri_ccw(v, m, p_cand, i_pt)
        };
        if !inside {
            continue;
        }
        let (dx, dy) = (v[0] - m[0], v[1] - m[1]);
        let dist2 = dx * dx + dy * dy;
        if dist2 < 1e-18 {
            continue;
        }
        let angle = dy.abs().atan2(dx.max(0.0));
        let better = angle < best_angle - 1e-12
            || ((angle - best_angle).abs() <= 1e-12 && dist2 < best_dist2);
        if better {
            best_angle = angle;
            best_dist2 = dist2;
            best_pos = k;
        }
    }
    best_pos
}

fn nearest_outer_vertex(pts: &[[f64; 2]], outer: &[usize], m: [f64; 2]) -> usize {
    outer
        .iter()
        .enumerate()
        .min_by(|(_, &ia), (_, &ib)| {
            let da = (pts[ia][0] - m[0]).powi(2) + (pts[ia][1] - m[1]).powi(2);
            let db = (pts[ib][0] - m[0]).powi(2) + (pts[ib][1] - m[1]).powi(2);
            da.total_cmp(&db)
        })
        .map_or(0, |(idx, _)| idx)
}

/// Ear-clipping triangulation of a simple CCW polygon ring.
fn ear_clip(pts: &[[f64; 2]], ring: &[usize]) -> Vec<[usize; 3]> {
    let mut idx = ring.to_vec();
    let mut tris = Vec::with_capacity(idx.len().saturating_sub(2));
    let mut guard = idx.len() * idx.len() + 16;

    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        if let Some(ear_pos) = find_ear(pts, &idx, false) {
            emit_ear(&mut idx, ear_pos, &mut tris);
            continue;
        }
        // Fallback pass allowing degenerate/near-collinear ears to avoid stalling on CAD seams.
        if let Some(ear_pos) = find_ear(pts, &idx, true) {
            emit_ear(&mut idx, ear_pos, &mut tris);
            continue;
        }
        // Last resort: clip the first non-degenerate triangle.
        emit_ear(&mut idx, 0, &mut tris);
    }

    if idx.len() == 3 {
        let (a, b, c) = (idx[0], idx[1], idx[2]);
        if cross_2d(pts[a], pts[b], pts[c]).abs() > 1e-14 {
            tris.push([a, b, c]);
        }
    }
    tris
}

fn emit_ear(idx: &mut Vec<usize>, pos: usize, tris: &mut Vec<[usize; 3]>) {
    let n = idx.len();
    let prev = idx[(pos + n - 1) % n];
    let curr = idx[pos];
    let next = idx[(pos + 1) % n];
    if prev != curr && curr != next && prev != next {
        tris.push([prev, curr, next]);
    }
    idx.remove(pos);
}

fn find_ear(pts: &[[f64; 2]], idx: &[usize], relaxed: bool) -> Option<usize> {
    let n = idx.len();
    let min_area = if relaxed { -1e-9 } else { 1e-12 };
    for i in 0..n {
        let prev = idx[(i + n - 1) % n];
        let curr = idx[i];
        let next = idx[(i + 1) % n];
        let (a, b, c) = (pts[prev], pts[curr], pts[next]);
        let area = cross_2d(a, b, c);
        if area <= min_area {
            continue;
        }
        if !relaxed && any_vertex_inside(pts, idx, prev, curr, next) {
            continue;
        }
        return Some(i);
    }
    None
}

fn any_vertex_inside(
    pts: &[[f64; 2]],
    idx: &[usize],
    prev: usize,
    curr: usize,
    next: usize,
) -> bool {
    let (a, b, c) = (pts[prev], pts[curr], pts[next]);
    for &vi in idx {
        if vi == prev || vi == curr || vi == next {
            continue;
        }
        let p = pts[vi];
        // Ignore vertices coincident with triangle corners (hole bridge duplicates).
        if approx_eq_2d(p, a) || approx_eq_2d(p, b) || approx_eq_2d(p, c) {
            continue;
        }
        if point_in_tri_ccw(p, a, b, c) {
            return true;
        }
    }
    false
}

#[inline]
fn approx_eq_2d(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-10 && (a[1] - b[1]).abs() <= 1e-10
}
