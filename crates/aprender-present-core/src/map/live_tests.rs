//! Tests for the client delta mirror (#7759). Each test names the mutation that turns it red.

use super::*;
use crate::map::{Camera2D, Renders};

/// FNV-1a of the little-endian bits of `[1.0f32]`. Cross-crate parity vector: the same literal is
/// `HASH_OF_ONE` in `crates/aprender-serve/src/map_feed/tests.rs:7`.
const HASH_OF_ONE: u64 = 0x4b72_477f_9c5c_2f98;

const ACTIVE: LensId = 1;
const INACTIVE: LensId = 2;

fn cam() -> Camera2D {
    Camera2D::new((0.0, 0.0), 10.0, (800.0, 600.0)).expect("valid camera")
}

/// Two registered lenses of four cells each. The cache's active lens is `ACTIVE`.
fn setup() -> (LiveColumns, Layers) {
    let mut live = LiveColumns::default();
    live.register(ACTIVE, 4).expect("fresh lens");
    live.register(INACTIVE, 4).expect("fresh lens");
    let (cache, _) = Layers::new(cam(), Some(ACTIVE));
    (live, cache)
}

fn bits(live: &LiveColumns, lens: LensId) -> Vec<u32> {
    live.values(lens)
        .expect("registered lens")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Asserts that a refused batch left the mirror, its hash and the cache exactly as they were.
fn assert_refused_changed_nothing(
    live: &LiveColumns,
    cache: &Layers,
    before: &(LiveColumns, Layers),
) {
    assert_eq!(live, &before.0, "mirror changed on refusal");
    assert_eq!(live.hash(ACTIVE), before.0.hash(ACTIVE), "hash changed");
    assert_eq!(cache, &before.1, "cache counters changed on refusal");
    assert_eq!(
        cache.pending_deltas(INACTIVE),
        before.1.pending_deltas(INACTIVE)
    );
}

#[test]
fn active_batch_renders_exactly_the_lens_layer() {
    // Mutation: LensDelta invalidating the base or overlay layer as well turns the counts red.
    // Mutation: an active lens never repainting (refresh skipping the lens) turns lens:1 red.
    let (mut live, mut cache) = setup();
    let out = live
        .apply_batch(&mut cache, ACTIVE, 1, &[(1, 2.5)])
        .expect("valid batch");
    assert_eq!(
        out.renders,
        Renders {
            base: 0,
            lens: 1,
            overlay: 0
        }
    );
    assert_eq!(live.values(ACTIVE), Some(&[0.0f32, 2.5, 0.0, 0.0][..]));
}

#[test]
fn changed_cell_takes_new_value_and_unchanged_cells_keep_bits() {
    // Mutation: rewriting every cell from the batch (or from zero) changes unchanged cells.
    // Mutation: normalising -0.0 to +0.0 on write breaks the bit check on cell 3.
    let (mut live, mut cache) = setup();
    live.apply_batch(&mut cache, ACTIVE, 1, &[(3, -0.0), (0, 1.0)])
        .expect("valid batch");
    let before = bits(&live, ACTIVE);
    live.apply_batch(&mut cache, ACTIVE, 2, &[(1, 7.5)])
        .expect("valid batch");
    let after = bits(&live, ACTIVE);
    assert_eq!(
        after[1],
        7.5f32.to_bits(),
        "changed cell takes the new value"
    );
    assert_eq!(after[0], before[0], "unchanged cell 0 keeps its bits");
    assert_eq!(after[2], before[2], "unchanged cell 2 keeps its bits");
    assert_eq!(after[3], (-0.0f32).to_bits(), "unchanged -0.0 stays -0.0");
}

#[test]
fn inactive_batch_renders_nothing_and_switch_shows_the_value() {
    // Mutation: rendering the lens layer for an inactive lens turns the zero counts red.
    // Mutation: dropping the write for an inactive lens leaves 0.0 after the switch (red).
    let (mut live, mut cache) = setup();
    let out = live
        .apply_batch(&mut cache, INACTIVE, 1, &[(2, 4.0)])
        .expect("valid batch");
    assert_eq!(out.renders, Renders::default());
    assert!(!out.frame_requested);
    assert_eq!(cache.pending_deltas(INACTIVE), 1);

    let switch = cache
        .handle(Event::LensSwitch(INACTIVE))
        .expect("switch is infallible");
    assert_eq!(switch.renders.lens, 1);
    assert_eq!(cache.active_lens(), Some(INACTIVE));
    assert_eq!(live.values(INACTIVE), Some(&[0.0f32, 0.0, 4.0, 0.0][..]));
}

#[test]
fn stale_or_repeated_seq_refuses_and_changes_nothing() {
    // Mutation: no seq check at all writes the batch, so the Err assertion turns red.
    // Mutation: checking only `seq != have` accepts the stale seqs 1 and 0 (turns red).
    let (mut live, mut cache) = setup();
    live.apply_batch(&mut cache, ACTIVE, 1, &[(0, 1.0)])
        .expect("first batch");
    live.apply_batch(&mut cache, ACTIVE, 2, &[(0, 2.0)])
        .expect("second batch");
    let before = (live.clone(), cache.clone());
    for stale in [2, 1, 0] {
        let err = live.apply_batch(&mut cache, ACTIVE, stale, &[(0, 9.0)]);
        assert_eq!(
            err,
            Err(MapError::BadSeq {
                have: 2,
                got: stale
            })
        );
        assert_refused_changed_nothing(&live, &cache, &before);
    }
    assert_eq!(live.seq(ACTIVE), Some(2));
}

#[test]
fn seq_gap_refuses_and_changes_nothing() {
    // Mutation: accepting any `seq > have` admits the gap from 0 to 2 (turns this red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    let err = live.apply_batch(&mut cache, ACTIVE, 2, &[(0, 1.0)]);
    assert_eq!(err, Err(MapError::BadSeq { have: 0, got: 2 }));
    assert_refused_changed_nothing(&live, &cache, &before);
    assert_eq!(live.values(ACTIVE), Some(&[0.0f32; 4][..]));
}

#[test]
fn out_of_range_cell_refuses_and_changes_nothing() {
    // Mutation: writing the valid cell 0 before the range check leaves it changed (turns red).
    // Mutation: a `>` bound instead of `>=` admits cell 4 of a 4-cell column (turns red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    let err = live.apply_batch(&mut cache, ACTIVE, 1, &[(0, 9.0), (4, 1.0)]);
    assert_eq!(err, Err(MapError::OutOfRange("cell")));
    assert_refused_changed_nothing(&live, &cache, &before);
    assert_eq!(live.values(ACTIVE), Some(&[0.0f32; 4][..]));
}

#[test]
fn non_finite_value_refuses_and_changes_nothing() {
    // Mutation: no infinity check lets ±Inf into the column (turns red).
    // Mutation: writing cell 0 before validating cell 1's value leaves 9.0 behind (turns red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    for bad in [f32::INFINITY, f32::NEG_INFINITY] {
        let err = live.apply_batch(&mut cache, ACTIVE, 1, &[(0, 9.0), (1, bad)]);
        assert_eq!(err, Err(MapError::NonFinite("value")));
        assert_refused_changed_nothing(&live, &cache, &before);
    }
}

#[test]
fn nan_is_accepted_as_explicit_no_data_in_batch_and_snapshot() {
    let (mut live, mut cache) = setup();
    let bins = Bins::new(0.0, 10.0, 5).expect("valid bins");
    live.attach_histogram(ACTIVE, bins).expect("attach hist");

    // Batch with NaN preserves NaN as NO_DATA and increments histogram no_data count.
    let out = live
        .apply_batch(&mut cache, ACTIVE, 1, &[(1, f32::NAN), (2, 5.0)])
        .expect("NaN batch accepted as NO_DATA");
    assert_eq!(out.renders.lens, 1);
    let vals = live.values(ACTIVE).expect("registered");
    assert!(
        vals[1].is_nan(),
        "cell 1 should be preserved as NaN NO_DATA"
    );
    assert_eq!(vals[2], 5.0);
    assert_eq!(live.histogram(ACTIVE).expect("hist").no_data(), 1);

    // Snapshot with NaN is accepted and updates histogram no_data accurately.
    let snap = vec![f32::NAN, 2.0, f32::NAN, 8.0];
    let hash = hash_values(&snap);
    live.apply_snapshot(&mut cache, ACTIVE, 2, snap, hash)
        .expect("NaN snapshot accepted as NO_DATA");
    let vals = live.values(ACTIVE).expect("registered");
    assert!(vals[0].is_nan() && vals[2].is_nan());
    assert_eq!(vals[1], 2.0);
    assert_eq!(vals[3], 8.0);
    assert_eq!(live.histogram(ACTIVE).expect("hist").no_data(), 2);
}

#[test]
fn unregistered_lens_refuses_and_changes_nothing() {
    // Mutation: creating the column on first use instead of refusing turns this red.
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    let err = live.apply_batch(&mut cache, 9, 1, &[(0, 1.0)]);
    assert_eq!(err, Err(MapError::UnknownLens(9)));
    assert_eq!(live.values(9), None);
    assert_refused_changed_nothing(&live, &cache, &before);
}

#[test]
fn switch_to_unregistered_lens_refuses_and_changes_nothing() {
    // Mutation: dropping the registry check in `switch_lens` turns this red: the cache would
    // take lens 9 as active and count its render.
    let (live, mut cache) = setup();
    let before = cache.clone();
    let err = live.switch_lens(&mut cache, 9);
    assert_eq!(err, Err(MapError::UnknownLens(9)));
    assert_eq!(cache.active_lens(), Some(ACTIVE));
    assert_eq!(
        cache, before,
        "refused switch changed the cache or counted a render"
    );
}

#[test]
fn switch_to_registered_lens_still_switches_and_renders_once() {
    let (live, mut cache) = setup();
    let out = live
        .switch_lens(&mut cache, INACTIVE)
        .expect("registered lens");
    assert_eq!(out.renders.lens, 1);
    assert_eq!(cache.active_lens(), Some(INACTIVE));
}

#[test]
fn register_refuses_a_second_registration() {
    // Mutation: overwriting the column on re-register resets its seq and values (turns red).
    let (mut live, mut cache) = setup();
    live.apply_batch(&mut cache, ACTIVE, 1, &[(0, 3.0)])
        .expect("valid batch");
    assert_eq!(
        live.register(ACTIVE, 8),
        Err(MapError::DuplicateLens(ACTIVE))
    );
    assert_eq!(live.seq(ACTIVE), Some(1));
    assert_eq!(live.values(ACTIVE).map(<[f32]>::len), Some(4));
}

#[test]
fn hash_of_one_matches_serve_parity_vector() {
    // Mutation: hashing big-endian bytes, or a different offset or prime, changes the value.
    // Mutation: `hash(lens)` reading the wrong column turns the mirror assertion red.
    assert_eq!(hash_values(&[1.0]), HASH_OF_ONE);
    let (mut live, mut cache) = setup();
    live.register(7, 1).expect("fresh lens");
    live.apply_batch(&mut cache, 7, 1, &[(0, 1.0)])
        .expect("valid batch");
    assert_eq!(live.hash(7), Some(HASH_OF_ONE));
}

#[test]
fn empty_input_hashes_to_the_fnv_offset_basis() {
    // Mutation: a different offset basis changes the empty-column hash (turns this red).
    assert_eq!(hash_values(&[]), 0xcbf2_9ce4_8422_2325);
}

#[test]
fn negative_zero_and_zero_hash_differently() {
    // Mutation: hashing by `==` on the value, rather than its bits, makes 0.0 and -0.0 collide.
    assert_ne!(hash_values(&[0.0]), hash_values(&[-0.0]));
}

#[test]
fn gap_then_snapshot_resyncs_the_mirror() {
    // Mutation: a snapshot that writes values but leaves the seq at 0 refuses the batch at 6 (red).
    // Mutation: a snapshot that skips the seq update accepts a batch at 5 again (the refusal turns red).
    let (mut live, mut cache) = setup();
    let gap = live.apply_batch(&mut cache, ACTIVE, 2, &[(0, 1.0)]);
    assert_eq!(gap, Err(MapError::BadSeq { have: 0, got: 2 }));

    let snap = vec![1.0f32, 2.0, 3.0, 4.0];
    let hash = hash_values(&snap);
    live.apply_snapshot(&mut cache, ACTIVE, 5, snap, hash)
        .expect("snapshot at seq 5");
    assert_eq!(live.seq(ACTIVE), Some(5));
    let repeat = live.apply_batch(&mut cache, ACTIVE, 5, &[(0, 8.0)]);
    assert_eq!(repeat, Err(MapError::BadSeq { have: 5, got: 5 }));

    live.apply_batch(&mut cache, ACTIVE, 6, &[(0, 9.0)])
        .expect("batch at seq 6 after resync");
    let stale = live.apply_batch(&mut cache, ACTIVE, 5, &[(0, 8.0)]);
    assert_eq!(stale, Err(MapError::BadSeq { have: 6, got: 5 }));

    let reference = [9.0f32, 2.0, 3.0, 4.0];
    assert_eq!(live.values(ACTIVE), Some(&reference[..]));
    assert_eq!(live.hash(ACTIVE), Some(hash_values(&reference)));
}

#[test]
fn snapshot_with_wrong_hash_refuses_and_changes_nothing() {
    // Mutation: skipping the hash comparison accepts the bad hash, so the Err assertion turns red.
    // Mutation: writing the column before the hash check leaves [5,5,5,5] and seq 4 behind (red).
    let (mut live, mut cache) = setup();
    let good = vec![1.0f32; 4];
    live.apply_snapshot(&mut cache, ACTIVE, 3, good.clone(), hash_values(&good))
        .expect("valid snapshot");
    let before = (live.clone(), cache.clone());

    let bogus = vec![5.0f32; 4];
    let err = live.apply_snapshot(&mut cache, ACTIVE, 4, bogus, hash_values(&good));
    assert_eq!(err, Err(MapError::Malformed("snapshot hash")));
    assert_refused_changed_nothing(&live, &cache, &before);
    assert_eq!(live.seq(ACTIVE), Some(3));
    assert_eq!(live.hash(ACTIVE), Some(hash_values(&good)));
    assert_eq!(live.values(ACTIVE), Some(&good[..]));
}

#[test]
fn snapshot_with_wrong_length_refuses_and_changes_nothing() {
    // Mutation: skipping the length check replaces the 4-cell column with 3 or 5 cells (red).
    // Mutation: checking `<` instead of `!=` admits the 3-cell snapshot (the 3-cell case turns red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    for short in [vec![1.0f32; 3], vec![1.0f32; 5]] {
        let hash = hash_values(&short);
        let err = live.apply_snapshot(&mut cache, ACTIVE, 1, short, hash);
        assert_eq!(err, Err(MapError::LengthMismatch));
        assert_refused_changed_nothing(&live, &cache, &before);
    }
    assert_eq!(live.values(ACTIVE), Some(&[0.0f32; 4][..]));
}

#[test]
fn snapshot_non_finite_or_unknown_lens_refuses_and_changes_nothing() {
    // Mutation: no infinity check lets ±Inf into the column (the Err assertion turns red).
    // Mutation: creating the column for an unknown lens instead of refusing (values(9) turns red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    for bad in [f32::INFINITY, f32::NEG_INFINITY] {
        let inf = vec![1.0f32, bad, 1.0, 1.0];
        let err = live.apply_snapshot(&mut cache, ACTIVE, 1, inf.clone(), hash_values(&inf));
        assert_eq!(err, Err(MapError::NonFinite("value")));
        assert_refused_changed_nothing(&live, &cache, &before);
    }

    let ok = vec![1.0f32; 4];
    let err = live.apply_snapshot(&mut cache, 9, 1, ok.clone(), hash_values(&ok));
    assert_eq!(err, Err(MapError::UnknownLens(9)));
    assert_eq!(live.values(9), None);
    assert_refused_changed_nothing(&live, &cache, &before);
}

#[test]
fn snapshot_renders_once_when_active_and_never_when_inactive() {
    // Mutation: a snapshot invalidating the base or overlay layer too turns the active counts red.
    // Mutation: a snapshot to an inactive lens rebuilding the lens layer turns the zero counts red.
    let (mut live, mut cache) = setup();
    let vals = vec![2.0f32; 4];
    let hash = hash_values(&vals);
    let active = live
        .apply_snapshot(&mut cache, ACTIVE, 1, vals.clone(), hash)
        .expect("active snapshot");
    assert_eq!(
        active.renders,
        Renders {
            base: 0,
            lens: 1,
            overlay: 0
        }
    );
    let inactive = live
        .apply_snapshot(&mut cache, INACTIVE, 1, vals, hash)
        .expect("inactive snapshot");
    assert_eq!(inactive.renders, Renders::default());
    assert!(!inactive.frame_requested);
}
