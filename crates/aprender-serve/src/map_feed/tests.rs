//! Tests for the map column feed hub (PMAT-7552).

use super::*;

/// FNV-1a of the little-endian bits of `[1.0f32]`, pinned so that a change
/// to the hash breaks the client/server verification contract loudly.
const HASH_OF_ONE: u64 = 0x4b72_477f_9c5c_2f98;

fn hub_with(cap: usize) -> FeedHub {
    let mut hub = FeedHub::new(cap);
    hub.register("pop", 4).unwrap();
    hub
}

fn assert_std_error<E: std::error::Error>(_: &E) {}

#[test]
fn apply_bumps_seq_and_writes_cells() {
    let mut hub = hub_with(8);
    assert_eq!(hub.apply("pop", &[(1, 2.5), (3, -1.0)]), Ok(1));
    assert_eq!(hub.apply("pop", &[(1, 7.0)]), Ok(2));
    assert_eq!(hub.seq("pop"), Some(2));
    assert_eq!(
        hub.resume("pop", 0),
        Some(Resume::Replay(vec![
            Batch {
                seq: 1,
                changes: vec![(1, 2.5), (3, -1.0)]
            },
            Batch {
                seq: 2,
                changes: vec![(1, 7.0)]
            },
        ]))
    );
}

#[test]
fn unknown_column_and_out_of_range_cell_change_nothing() {
    let mut hub = hub_with(8);
    assert_eq!(
        hub.apply("nope", &[(0, 1.0)]),
        Err(FeedError::UnknownColumn("nope".into()))
    );
    let before = hub.hash("pop");
    assert_eq!(
        hub.apply("pop", &[(0, 9.0), (4, 9.0)]),
        Err(FeedError::CellOutOfRange { cell: 4, cells: 4 })
    );
    assert_eq!(hub.seq("pop"), Some(0), "refused batch must not bump seq");
    assert_eq!(
        hub.hash("pop"),
        before,
        "refused batch must not write cell 0"
    );
}

#[test]
fn duplicate_register_is_refused_and_changes_nothing() {
    let mut hub = hub_with(8);
    hub.apply("pop", &[(2, 5.0)]).unwrap();
    let before = hub.values("pop").unwrap().to_vec();
    assert_eq!(
        hub.register("pop", 9),
        Err(FeedError::DuplicateColumn("pop".into()))
    );
    assert_eq!(
        hub.values("pop"),
        Some(before.as_slice()),
        "duplicate register must keep the values"
    );
    assert_eq!(hub.seq("pop"), Some(1), "duplicate register must keep seq");
    assert!(
        matches!(hub.resume("pop", 0), Some(Resume::Replay(b)) if b.len() == 1),
        "duplicate register must keep the ring"
    );
}

#[test]
fn feed_error_display_names_column_cell_and_length() {
    let unknown = FeedError::UnknownColumn("nope".into());
    assert!(unknown.to_string().contains("nope"));
    let range = FeedError::CellOutOfRange { cell: 7, cells: 4 };
    let msg = range.to_string();
    assert!(msg.contains('7'), "names the cell: {msg}");
    assert!(msg.contains('4'), "names the length: {msg}");
    let dup = FeedError::DuplicateColumn("pop".into());
    assert!(dup.to_string().contains("pop"));
    assert_std_error(&unknown);
    assert_std_error(&range);
    assert_std_error(&dup);
}

#[test]
fn values_exposes_the_column_cells() {
    let mut hub = hub_with(8);
    assert_eq!(hub.values("pop"), Some(&[0.0f32; 4][..]));
    hub.apply("pop", &[(1, 2.5)]).unwrap();
    assert_eq!(hub.values("pop"), Some(&[0.0, 2.5, 0.0, 0.0][..]));
    assert_eq!(hub.values("nope"), None);
}

#[test]
fn resume_at_current_seq_is_empty_replay() {
    let mut hub = hub_with(8);
    hub.apply("pop", &[(0, 1.0)]).unwrap();
    assert_eq!(hub.resume("pop", 1), Some(Resume::Replay(Vec::new())));
}

#[test]
fn resume_replays_only_batches_after_last_seen() {
    let mut hub = hub_with(8);
    for i in 0..5u32 {
        hub.apply("pop", &[(i % 4, i as f32)]).unwrap();
    }
    let Some(Resume::Replay(batches)) = hub.resume("pop", 3) else {
        panic!("expected replay")
    };
    let seqs: Vec<u64> = batches.iter().map(|b| b.seq).collect();
    assert_eq!(seqs, vec![4, 5]);
}

#[test]
fn resume_falls_back_to_snapshot_when_ring_overflowed() {
    let mut hub = hub_with(2);
    for i in 0..6u32 {
        hub.apply("pop", &[(0, i as f32)]).unwrap();
    }
    // ring holds seqs 5 and 6; a client at seq 2 has lost 3 and 4
    assert_eq!(
        hub.resume("pop", 2),
        Some(Resume::Snapshot {
            seq: 6,
            values: vec![5.0, 0.0, 0.0, 0.0]
        })
    );
    // a client at seq 4 needs seq 5 onward, which the ring still holds
    assert!(matches!(hub.resume("pop", 4), Some(Resume::Replay(b)) if b.len() == 2));
}

#[test]
fn resume_at_exact_ring_boundary_replays_and_one_past_snapshots() {
    let mut hub = FeedHub::new(3);
    hub.register("pop", 4).unwrap();
    for i in 0..5u32 {
        hub.apply("pop", &[(i % 4, i as f32 + 1.0)]).unwrap();
    }
    // ring holds seqs 3, 4 and 5: a client at seq 2 has oldest == last_seen + 1
    let Some(Resume::Replay(batches)) = hub.resume("pop", 2) else {
        panic!("expected replay at the exact ring boundary")
    };
    let seqs: Vec<u64> = batches.iter().map(|b| b.seq).collect();
    assert_eq!(seqs, vec![3, 4, 5]);
    // a client at seq 1 is one past the boundary and must take a snapshot
    assert!(matches!(
        hub.resume("pop", 1),
        Some(Resume::Snapshot { seq: 5, .. })
    ));
}

#[test]
fn resume_from_a_client_ahead_of_server_is_a_snapshot() {
    let mut hub = hub_with(8);
    hub.apply("pop", &[(0, 1.0)]).unwrap();
    assert!(matches!(
        hub.resume("pop", 99),
        Some(Resume::Snapshot { seq: 1, .. })
    ));
}

#[test]
fn restarted_server_snapshots_a_client_from_before_the_restart() {
    let mut old = hub_with(8);
    for _ in 0..7 {
        old.apply("pop", &[(0, 1.0)]).unwrap();
    }
    let restarted = hub_with(8);
    assert!(matches!(
        restarted.resume("pop", old.seq("pop").unwrap()),
        Some(Resume::Snapshot { seq: 0, .. })
    ));
}

#[test]
fn resume_unknown_column_is_none() {
    assert_eq!(hub_with(8).resume("nope", 0), None);
    assert_eq!(hub_with(8).hash("nope"), None);
}

#[test]
fn zero_ring_cap_is_clamped_to_one() {
    let mut hub = FeedHub::new(0);
    hub.register("c", 1).unwrap();
    hub.apply("c", &[(0, 1.0)]).unwrap();
    hub.apply("c", &[(0, 2.0)]).unwrap();
    assert!(matches!(hub.resume("c", 1), Some(Resume::Replay(b)) if b.len() == 1));
    assert!(matches!(
        hub.resume("c", 0),
        Some(Resume::Snapshot { seq: 2, .. })
    ));
}

#[test]
fn hash_is_deterministic_and_value_sensitive() {
    let a = hash_values(&[1.0, 2.0]);
    assert_eq!(a, hash_values(&[1.0, 2.0]));
    assert_ne!(a, hash_values(&[2.0, 1.0]));
    assert_ne!(
        hash_values(&[0.0]),
        hash_values(&[-0.0]),
        "bits, not numeric equality"
    );
}

#[test]
fn hash_of_one_is_pinned_on_hub_and_mirror() {
    assert_eq!(hash_values(&[1.0f32]), HASH_OF_ONE);
    assert_eq!(Mirror::from_snapshot(0, vec![1.0]).hash(), HASH_OF_ONE);
}

#[test]
fn mirror_refuses_a_gap_and_changes_nothing() {
    let mut m = Mirror::from_snapshot(1, vec![0.0; 4]);
    let before = m.clone();
    assert_eq!(
        m.apply_batch(&Batch {
            seq: 3,
            changes: vec![(0, 1.0)]
        }),
        Err(MirrorError::Gap { have: 1, got: 3 })
    );
    assert_eq!(m, before);
}

#[test]
fn mirror_refuses_out_of_range_cell_and_changes_nothing() {
    let mut m = Mirror::from_snapshot(0, vec![0.0; 4]);
    let before = m.clone();
    assert_eq!(
        m.apply_batch(&Batch {
            seq: 1,
            changes: vec![(0, 1.0), (4, 2.0)]
        }),
        Err(MirrorError::CellOutOfRange { cell: 4, cells: 4 })
    );
    assert_eq!(m, before);
}

#[test]
fn mirror_skips_batches_at_or_before_its_seq_without_checking_them() {
    let mut m = Mirror::from_snapshot(5, vec![0.0; 4]);
    let before = m.clone();
    assert_eq!(
        m.apply_batch(&Batch {
            seq: 3,
            changes: vec![(9, 1.0)]
        }),
        Ok(())
    );
    assert_eq!(
        m.apply_batch(&Batch {
            seq: 5,
            changes: vec![(0, 1.0)]
        }),
        Ok(())
    );
    assert_eq!(m, before);
}

#[test]
fn refused_replay_changes_nothing() {
    let mut m = Mirror::from_snapshot(0, vec![0.0; 4]);
    let before = m.clone();
    let gap = Resume::Replay(vec![
        Batch {
            seq: 1,
            changes: vec![(0, 1.0)],
        },
        Batch {
            seq: 2,
            changes: vec![(1, 2.0)],
        },
        Batch {
            seq: 4,
            changes: vec![(2, 4.0)],
        },
    ]);
    assert_eq!(
        m.apply_resume(&gap),
        Err(MirrorError::Gap { have: 2, got: 4 })
    );
    assert_eq!(
        m, before,
        "a gap later in the replay must not part-apply it"
    );
    let bad_cell = Resume::Replay(vec![
        Batch {
            seq: 1,
            changes: vec![(0, 1.0)],
        },
        Batch {
            seq: 2,
            changes: vec![(7, 2.0)],
        },
    ]);
    assert_eq!(
        m.apply_resume(&bad_cell),
        Err(MirrorError::CellOutOfRange { cell: 7, cells: 4 })
    );
    assert_eq!(
        m, before,
        "a bad cell later in the replay must not part-apply it"
    );
}

#[test]
fn mirror_error_display_names_seq_or_cell() {
    let gap = MirrorError::Gap { have: 2, got: 9 };
    let msg = gap.to_string();
    assert!(msg.contains('2') && msg.contains('9'), "{msg}");
    let cell = MirrorError::CellOutOfRange { cell: 7, cells: 4 };
    let msg = cell.to_string();
    assert!(msg.contains('7') && msg.contains('4'), "{msg}");
    assert_std_error(&gap);
    assert_std_error(&cell);
}

/// Headless reconnect: the client drops, misses batches, then resumes.
/// It must equal the server by hash on the replay path and on the
/// ring-overflow snapshot path. A snapshot is needed exactly when the
/// client missed more batches than the ring holds (`missed > ring_cap`).
#[test]
fn reconnect_mirror_matches_server_on_replay_and_snapshot_paths() {
    // Deterministic pseudo-random changes (LCG), no external deps.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };

    for (ring_cap, missed) in [(16usize, 5u32), (4, 4), (4, 9)] {
        let mut hub = FeedHub::new(ring_cap);
        hub.register("pop", 8).unwrap();
        // Connected phase: the client takes every batch.
        let mut mirror = Mirror::from_snapshot(0, vec![0.0; 8]);
        for _ in 0..3 {
            let cell = (next() % 8) as u32;
            let value = (next() % 1000) as f32 / 10.0;
            let seq = hub.apply("pop", &[(cell, value)]).unwrap();
            let resume = hub.resume("pop", mirror.seq).unwrap();
            mirror.apply_resume(&resume).unwrap();
            assert_eq!(mirror.seq, seq);
        }
        // Dropped phase: the server moves on, the client is away.
        for _ in 0..missed {
            let cell = (next() % 8) as u32;
            hub.apply("pop", &[(cell, (next() % 1000) as f32)]).unwrap();
        }
        // Reconnect: resume from the last seen seq.
        let resume = hub.resume("pop", mirror.seq).unwrap();
        let expect_snapshot = matches!(resume, Resume::Snapshot { .. });
        assert_eq!(
            expect_snapshot,
            u64::from(missed) > ring_cap as u64,
            "path for ring {ring_cap}, missed {missed}"
        );
        mirror.apply_resume(&resume).unwrap();
        assert_eq!(mirror.seq, hub.seq("pop").unwrap());
        assert_eq!(mirror.hash(), hub.hash("pop").unwrap(), "ring {ring_cap}");
    }
}
