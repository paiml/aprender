//! K-means clustering kernel.
//!
//! Matches `kmeans-kernel-v1.yaml`.
//!
//! Two-phase iteration: assign points to nearest centroid (L2 distance),
//! then update centroids as the mean of assigned points.

/// Assign each point to its nearest centroid using L2 distance.
///
/// - `points`: flattened `n x d` (row-major)
/// - `centroids`: flattened `k x d` (row-major)
/// - `assignments`: length `n`, each entry in `0..k`
///
/// # Panics
///
/// Panics if dimensions are inconsistent or if `k` or `d` is zero.
pub fn kmeans_assign_scalar(
    points: &[f32],
    centroids: &[f32],
    n: usize,
    k: usize,
    d: usize,
    assignments: &mut [u32],
) {
    assert_eq!(points.len(), n * d, "points length mismatch");
    assert_eq!(centroids.len(), k * d, "centroids length mismatch");
    assert_eq!(assignments.len(), n, "assignments length mismatch");
    assert!(k > 0, "k must be > 0");
    assert!(d > 0, "d must be > 0");

    for p in 0..n {
        let mut best_dist = f32::INFINITY;
        let mut best_k = 0_u32;
        for c in 0..k {
            let mut dist = 0.0_f32;
            for j in 0..d {
                let diff = points[p * d + j] - centroids[c * d + j];
                dist += diff * diff;
            }
            if dist < best_dist {
                best_dist = dist;
                best_k = c as u32;
            }
        }
        assignments[p] = best_k;
    }
}

/// Update centroids as the mean of their assigned points.
///
/// - `points`: flattened `n x d` (row-major)
/// - `assignments`: length `n`, each entry in `0..k`
/// - `centroids`: flattened `k x d`, updated in-place
///
/// If a cluster has no assigned points, its centroid is left unchanged.
///
/// # Panics
///
/// Panics if dimensions are inconsistent.
pub fn kmeans_update_scalar(
    points: &[f32],
    assignments: &[u32],
    n: usize,
    k: usize,
    d: usize,
    centroids: &mut [f32],
) {
    assert_eq!(points.len(), n * d, "points length mismatch");
    assert_eq!(assignments.len(), n, "assignments length mismatch");
    assert_eq!(centroids.len(), k * d, "centroids length mismatch");

    let mut counts = vec![0_u32; k];
    for &c in assignments {
        counts[c as usize] += 1;
    }

    // Zero out the centroids that get a new mean
    for c in 0..k {
        if counts[c] > 0 {
            centroids[c * d..(c + 1) * d].fill(0.0);
        }
    }

    // Accumulate
    for p in 0..n {
        let c = assignments[p] as usize;
        for j in 0..d {
            centroids[c * d + j] += points[p * d + j];
        }
    }

    // Divide by count
    for c in 0..k {
        if counts[c] > 0 {
            let inv = 1.0 / counts[c] as f32;
            for j in 0..d {
                centroids[c * d + j] *= inv;
            }
        }
    }
}

/// AVX2 implementation of K-means assignment.
///
/// Delegates to scalar for simplicity (gather patterns make SIMD nontrivial).
///
/// # Safety
///
/// Requires AVX2 support on the target CPU.
///
/// # Panics
///
/// Same as [`kmeans_assign_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn kmeans_assign_avx2(
    points: &[f32],
    centroids: &[f32],
    n: usize,
    k: usize,
    d: usize,
    assignments: &mut [u32],
) {
    kmeans_assign_scalar(points, centroids, n, k, d, assignments);
}

/// AVX2 implementation of K-means centroid update.
///
/// Delegates to scalar.
///
/// # Safety
///
/// Requires AVX2 support on the target CPU.
///
/// # Panics
///
/// Same as [`kmeans_update_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn kmeans_update_avx2(
    points: &[f32],
    assignments: &[u32],
    n: usize,
    k: usize,
    d: usize,
    centroids: &mut [f32],
) {
    kmeans_update_scalar(points, assignments, n, k, d, centroids);
}

/// PTX assembly for K-means assignment kernel.
///
/// 1 thread per point. Each thread computes L2 distance to all centroids
/// and stores the index of the nearest one.
pub fn kmeans_assign_ptx() -> &'static str {
    r#".version 8.5
.target sm_90
.address_size 64

// K-means assign kernel: 1 thread per point.
// Params: points_ptr, centroids_ptr, assignments_ptr, n, k, d
.visible .entry kmeans_assign_kernel(
    .param .u64 points_ptr,
    .param .u64 centroids_ptr,
    .param .u64 assignments_ptr,
    .param .u32 n,
    .param .u32 k,
    .param .u32 d
)
{
    .reg .u32 %tid, %ntid, %ctaid, %idx, %n, %k, %d;
    .reg .u32 %c, %j, %p_off, %c_off, %tmp;
    .reg .u64 %pts_base, %cen_base, %asg_base, %addr;
    .reg .f32 %diff, %dist, %best_dist, %val_p, %val_c;
    .reg .u32 %best_k;
    .reg .pred %p, %p_c, %p_j, %p_better;

    mov.u32 %tid, %tid.x;
    mov.u32 %ntid, %ntid.x;
    mov.u32 %ctaid, %ctaid.x;
    mad.lo.u32 %idx, %ctaid, %ntid, %tid;
    ld.param.u32 %n, [n];
    setp.ge.u32 %p, %idx, %n;
    @%p bra DONE;

    ld.param.u64 %pts_base, [points_ptr];
    ld.param.u64 %cen_base, [centroids_ptr];
    ld.param.u64 %asg_base, [assignments_ptr];
    ld.param.u32 %k, [k];
    ld.param.u32 %d, [d];

    // best_dist = MAX_FLOAT
    mov.f32 %best_dist, 0f7F800000;
    mov.u32 %best_k, 0;

    // p_off = idx * d
    mul.lo.u32 %p_off, %idx, %d;

    mov.u32 %c, 0;
C_LOOP:
    setp.ge.u32 %p_c, %c, %k;
    @%p_c bra C_DONE;

    mov.f32 %dist, 0f00000000;
    mul.lo.u32 %c_off, %c, %d;

    mov.u32 %j, 0;
D_LOOP:
    setp.ge.u32 %p_j, %j, %d;
    @%p_j bra D_DONE;

    // Load points[idx*d + j]
    add.u32 %tmp, %p_off, %j;
    cvt.u64.u32 %addr, %tmp;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %pts_base, %addr;
    ld.global.f32 %val_p, [%addr];

    // Load centroids[c*d + j]
    add.u32 %tmp, %c_off, %j;
    cvt.u64.u32 %addr, %tmp;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %cen_base, %addr;
    ld.global.f32 %val_c, [%addr];

    sub.f32 %diff, %val_p, %val_c;
    fma.rn.f32 %dist, %diff, %diff, %dist;

    add.u32 %j, %j, 1;
    bra D_LOOP;
D_DONE:

    setp.lt.f32 %p_better, %dist, %best_dist;
    @%p_better mov.f32 %best_dist, %dist;
    @%p_better mov.u32 %best_k, %c;

    add.u32 %c, %c, 1;
    bra C_LOOP;
C_DONE:

    // Store assignment
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %asg_base, %addr;
    st.global.u32 [%addr], %best_k;

DONE:
    ret;
}
"#
}

/// PTX assembly for K-means update kernel.
///
/// Reduction kernel: accumulates points per cluster, then divides.
/// Simplified structural version.
pub fn kmeans_update_ptx() -> &'static str {
    r#".version 8.5
.target sm_90
.address_size 64

// K-means update kernel (simplified): 1 thread per centroid dimension.
// Real implementation would use atomics or reduction.
.visible .entry kmeans_update_kernel(
    .param .u64 points_ptr,
    .param .u64 assignments_ptr,
    .param .u64 centroids_ptr,
    .param .u32 n,
    .param .u32 k,
    .param .u32 d
)
{
    .reg .u32 %tid, %ntid, %ctaid, %idx, %n, %k, %d;
    .reg .u64 %pts_base, %asg_base, %cen_base, %addr;
    .reg .u32 %kd;
    .reg .pred %p;

    mov.u32 %tid, %tid.x;
    mov.u32 %ntid, %ntid.x;
    mov.u32 %ctaid, %ctaid.x;
    mad.lo.u32 %idx, %ctaid, %ntid, %tid;
    ld.param.u32 %k, [k];
    ld.param.u32 %d, [d];

    // Bounds check: idx < k*d
    mul.lo.u32 %kd, %k, %d;
    setp.ge.u32 %p, %idx, %kd;
    @%p bra DONE;

    ld.param.u64 %pts_base, [points_ptr];
    ld.param.u64 %asg_base, [assignments_ptr];
    ld.param.u64 %cen_base, [centroids_ptr];
    ld.param.u32 %n, [n];

    // Placeholder: actual reduction omitted for structural test
    ret;

DONE:
    ret;
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------
    // Scalar tests
    // ---------------------------------------------------------------

    #[test]
    fn test_kmeans_assign_two_clusters() {
        // 2D points, 2 centroids at (0,0) and (10,10)
        let points = [
            1.0_f32, 1.0, // near (0,0)
            9.0, 9.0, // near (10,10)
            0.5, 0.5, // near (0,0)
            10.0, 10.0, // near (10,10)
        ];
        let centroids = [0.0_f32, 0.0, 10.0, 10.0];
        let mut assignments = [0_u32; 4];

        kmeans_assign_scalar(&points, &centroids, 4, 2, 2, &mut assignments);

        assert_eq!(assignments[0], 0);
        assert_eq!(assignments[1], 1);
        assert_eq!(assignments[2], 0);
        assert_eq!(assignments[3], 1);
    }

    #[test]
    fn test_kmeans_update_known() {
        // 4 points in 2D, assigned to 2 clusters
        let points = [
            1.0_f32, 2.0, // cluster 0
            3.0, 4.0, // cluster 0
            10.0, 20.0, // cluster 1
            30.0, 40.0, // cluster 1
        ];
        let assignments = [0_u32, 0, 1, 1];
        let mut centroids = [0.0_f32; 4]; // 2 x 2

        kmeans_update_scalar(&points, &assignments, 4, 2, 2, &mut centroids);

        // Cluster 0: mean of (1,2) and (3,4) = (2,3)
        assert!((centroids[0] - 2.0).abs() < 1e-6);
        assert!((centroids[1] - 3.0).abs() < 1e-6);
        // Cluster 1: mean of (10,20) and (30,40) = (20,30)
        assert!((centroids[2] - 20.0).abs() < 1e-6);
        assert!((centroids[3] - 30.0).abs() < 1e-6);
    }

    #[test]
    fn test_kmeans_assign_single_centroid() {
        let points = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let centroids = [0.0_f32, 0.0];
        let mut assignments = [99_u32; 3];

        kmeans_assign_scalar(&points, &centroids, 3, 1, 2, &mut assignments);

        // All points assigned to the only centroid
        assert_eq!(assignments, [0, 0, 0]);
    }

    #[test]
    fn test_kmeans_update_empty_cluster() {
        // 2 points, 2 clusters, but all assigned to cluster 0
        let points = [1.0_f32, 2.0, 3.0, 4.0];
        let assignments = [0_u32, 0];
        let mut centroids = [9.0_f32, 9.0, 7.0, -5.0];

        kmeans_update_scalar(&points, &assignments, 2, 2, 2, &mut centroids);

        // Cluster 0: mean of (1,2) and (3,4) = (2,3)
        assert!((centroids[0] - 2.0).abs() < 1e-6);
        assert!((centroids[1] - 3.0).abs() < 1e-6);
        // Cluster 1: no points -> unchanged
        assert_eq!(centroids[2..], [7.0, -5.0]);
    }

    /// FALSIFY-KM-001: the squared distance to the first centroid is infinite, that to the second is
    /// `f32::MAX`. So the second is nearer.
    #[test]
    fn falsify_km_001_a_distance_of_f32_max_still_counts() {
        // u * u rounds to the float below f32::MAX, and 2^104 is the step to it
        let u = 18_446_742_974_197_923_840.0_f32; // 2^64 - 2^40
        let v = 4_503_599_627_370_496.0_f32; // 2^52
        assert_eq!(u * u + v * v, f32::MAX);

        let centroids = [f32::MAX, 0.0, u, v];
        let mut labels = [9_u32];
        kmeans_assign_scalar(&[0.0, 0.0], &centroids, 1, 2, 2, &mut labels);
        assert_eq!(labels, [1]);
    }

    #[test]
    #[should_panic(expected = "points length mismatch")]
    fn test_kmeans_assign_points_mismatch() {
        let points = [1.0_f32; 5];
        let centroids = [0.0_f32; 4];
        let mut assignments = [0_u32; 3];
        kmeans_assign_scalar(&points, &centroids, 3, 2, 2, &mut assignments);
    }

    // ---------------------------------------------------------------
    // AVX2 tests
    // ---------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_kmeans_avx2_parity() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let points = [1.0_f32, 1.0, 9.0, 9.0, 0.5, 0.5, 10.0, 10.0];
        let centroids = [0.0_f32, 0.0, 10.0, 10.0];
        let mut asg_s = [0_u32; 4];
        let mut asg_a = [0_u32; 4];

        kmeans_assign_scalar(&points, &centroids, 4, 2, 2, &mut asg_s);
        unsafe {
            kmeans_assign_avx2(&points, &centroids, 4, 2, 2, &mut asg_a);
        }

        assert_eq!(asg_s, asg_a);
    }

    /// A uniform value in 0..1, from a xorshift state.
    fn next_unit(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 40) as f32 / 16_777_216.0
    }

    /// FALSIFY-KM-005: the AVX2 entry point gives the labels of the scalar one, value for value. A
    /// third of the cases sit on a small grid, where distances tie.
    #[test]
    fn falsify_km_005_avx2_labels_equal_scalar() {
        let mut state = 0x2545_F491_4F6C_DD1D;
        for case in 0..300 {
            let n = 1 + case % 37;
            let k = 1 + case % 11;
            let d = 1 + case % 19;
            let mut values = |len: usize| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        let v = next_unit(&mut state);
                        if case % 3 == 0 {
                            (v * 3.0).floor()
                        } else {
                            v * 100.0 - 50.0
                        }
                    })
                    .collect()
            };
            let points = values(n * d);
            let centroids = values(k * d);
            let mut scalar = vec![u32::MAX; n];
            kmeans_assign_scalar(&points, &centroids, n, k, d, &mut scalar);
            assert!(scalar.iter().all(|&label| (label as usize) < k));

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let mut avx2 = vec![u32::MAX; n];
                // SAFETY: AVX2 was detected.
                unsafe { kmeans_assign_avx2(&points, &centroids, n, k, d, &mut avx2) };
                assert_eq!(avx2, scalar, "n {n}, k {k}, d {d}");
            }
        }
    }

    /// FALSIFY-KM-002: over 100 rounds the objective never grows. The last centroid starts far away,
    /// so its cluster is empty and the update leaves it there.
    #[test]
    fn falsify_km_002_objective_never_grows_with_an_empty_cluster() {
        let (n, k, d) = (200, 5, 2);
        let mut state = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..20 {
            let points: Vec<f32> = (0..n * d).map(|_| 10.0 + next_unit(&mut state)).collect();
            let mut centroids = points[..k * d].to_vec();
            centroids[(k - 1) * d..].fill(1.0e6);
            let mut labels = vec![u32::MAX; n];
            let objective = |centroids: &[f32], labels: &[u32]| -> f64 {
                let mut total = 0.0;
                for (point, &label) in points.chunks(d).zip(labels) {
                    for (j, &v) in point.iter().enumerate() {
                        let diff = f64::from(v) - f64::from(centroids[label as usize * d + j]);
                        total += diff * diff;
                    }
                }
                total
            };

            kmeans_assign_scalar(&points, &centroids, n, k, d, &mut labels);
            assert!(
                !labels.contains(&(k as u32 - 1)),
                "the last cluster is empty"
            );
            let mut last = objective(&centroids, &labels);
            for round in 0..100 {
                kmeans_update_scalar(&points, &labels, n, k, d, &mut centroids);
                if round == 0 {
                    assert_eq!(centroids[(k - 1) * d..], [1.0e6; 2]);
                }
                kmeans_assign_scalar(&points, &centroids, n, k, d, &mut labels);
                let now = objective(&centroids, &labels);
                assert!(now >= 0.0 && now <= last, "round {round}: {last} to {now}");
                last = now;
            }
        }
    }

    // ---------------------------------------------------------------
    // PTX structural tests
    // ---------------------------------------------------------------

    #[test]
    fn test_kmeans_assign_ptx_version() {
        let ptx = kmeans_assign_ptx();
        assert!(
            ptx.contains(".version 8.5"),
            "PTX must declare .version 8.5"
        );
    }

    #[test]
    fn test_kmeans_assign_ptx_target() {
        let ptx = kmeans_assign_ptx();
        assert!(ptx.contains(".target sm_90"), "PTX must target sm_90");
    }

    #[test]
    fn test_kmeans_assign_ptx_entry() {
        let ptx = kmeans_assign_ptx();
        assert!(
            ptx.contains(".entry kmeans_assign_kernel"),
            "PTX must have .entry"
        );
    }

    #[test]
    fn test_kmeans_assign_ptx_ret() {
        let ptx = kmeans_assign_ptx();
        assert!(ptx.contains("ret;"), "PTX must have ret;");
    }

    #[test]
    fn test_kmeans_assign_ptx_balanced_braces() {
        let ptx = kmeans_assign_ptx();
        let opens = ptx.chars().filter(|&c| c == '{').count();
        let closes = ptx.chars().filter(|&c| c == '}').count();
        assert_eq!(
            opens, closes,
            "PTX must have balanced braces: {opens} opens vs {closes} closes"
        );
    }

    #[test]
    fn test_kmeans_update_ptx_version() {
        let ptx = kmeans_update_ptx();
        assert!(
            ptx.contains(".version 8.5"),
            "PTX must declare .version 8.5"
        );
    }

    #[test]
    fn test_kmeans_update_ptx_target() {
        let ptx = kmeans_update_ptx();
        assert!(ptx.contains(".target sm_90"), "PTX must target sm_90");
    }

    #[test]
    fn test_kmeans_update_ptx_entry() {
        let ptx = kmeans_update_ptx();
        assert!(
            ptx.contains(".entry kmeans_update_kernel"),
            "PTX must have .entry"
        );
    }

    #[test]
    fn test_kmeans_update_ptx_ret() {
        let ptx = kmeans_update_ptx();
        assert!(ptx.contains("ret;"), "PTX must have ret;");
    }

    #[test]
    fn test_kmeans_update_ptx_balanced_braces() {
        let ptx = kmeans_update_ptx();
        let opens = ptx.chars().filter(|&c| c == '{').count();
        let closes = ptx.chars().filter(|&c| c == '}').count();
        assert_eq!(
            opens, closes,
            "PTX must have balanced braces: {opens} opens vs {closes} closes"
        );
    }
}
