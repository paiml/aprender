#![cfg(feature = "cuda")]
use std::collections::BTreeSet;

use trueno_gpu::kernels::gdn::{
    g9_prewarm_manifest, launches_expected, G9LayerKind, PassDirection,
};

#[test]
fn manifest_has_unique_names_both_directions_and_is_deterministic() {
    for kind in [G9LayerKind::Gdn, G9LayerKind::Qsa, G9LayerKind::Shared] {
        let first = g9_prewarm_manifest(kind);
        let second = g9_prewarm_manifest(kind);
        assert_eq!(first, second, "manifest must be deterministic for {kind:?}");
        assert!(!first.is_empty(), "manifest must not be empty for {kind:?}");

        let mut names = BTreeSet::new();
        let mut has_fwd = false;
        let mut has_bwd = false;
        for entry in &first {
            assert!(
                names.insert(entry.name),
                "duplicate kernel name {} in {kind:?}",
                entry.name
            );
            assert_eq!(entry.kind, kind);
            assert!(entry.launches_per_step > 0);
            match entry.direction {
                PassDirection::Forward => has_fwd = true,
                PassDirection::Backward => has_bwd = true,
            }
        }
        assert!(
            has_fwd,
            "manifest for {kind:?} must include Forward entries"
        );
        assert!(
            has_bwd,
            "manifest for {kind:?} must include Backward entries"
        );
    }
}

#[test]
fn launches_expected_refuses_zero_seq_len_or_n_layers() {
    for kind in [G9LayerKind::Gdn, G9LayerKind::Qsa, G9LayerKind::Shared] {
        assert!(launches_expected(kind, 0, 4).is_err());
        assert!(launches_expected(kind, 128, 0).is_err());
        assert!(launches_expected(kind, 0, 0).is_err());
    }
}

#[test]
fn launches_expected_refuses_u64_overflow_and_is_seq_len_invariant() {
    assert_eq!(
        launches_expected(G9LayerKind::Gdn, 1, 1 << 63),
        Err("launch count overflow")
    );
    assert_eq!(
        launches_expected(G9LayerKind::Qsa, 1, 1 << 63),
        Err("launch count overflow")
    );
    for kind in [G9LayerKind::Gdn, G9LayerKind::Qsa, G9LayerKind::Shared] {
        assert_eq!(
            launches_expected(kind, 1, 2).expect("seq_len=1"),
            launches_expected(kind, 512, 2).expect("seq_len=512"),
            "per-step launch counts are seq_len-invariant for {kind:?}"
        );
    }
}

#[test]
fn launches_expected_matches_manifest_and_scales_monotonically_with_n_layers() {
    for kind in [G9LayerKind::Gdn, G9LayerKind::Qsa, G9LayerKind::Shared] {
        let manifest = g9_prewarm_manifest(kind);
        let expected_1 = launches_expected(kind, 256, 1).expect("valid config");
        let expected_4 = launches_expected(kind, 256, 4).expect("valid config");

        let manifest_names: BTreeSet<&str> = manifest.iter().map(|e| e.name).collect();
        let table_names: BTreeSet<&str> = expected_1.keys().map(String::as_str).collect();
        assert_eq!(
            manifest_names, table_names,
            "launches_expected keys must match manifest 1-to-1 for {kind:?}"
        );

        for entry in &manifest {
            let c1 = expected_1[entry.name];
            let c4 = expected_4[entry.name];
            assert_eq!(c1, entry.launches_per_step);
            assert_eq!(
                c4,
                entry.launches_per_step * 4,
                "expected launch count for {} must scale linearly with n_layers ({c4} == 4*{c1})",
                entry.name
            );
        }
    }
}
