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
    // Mutation: no finite check lets NaN or an infinity into the column (turns red).
    // Mutation: writing cell 0 before validating cell 1's value leaves 9.0 behind (turns red).
    let (mut live, mut cache) = setup();
    let before = (live.clone(), cache.clone());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = live.apply_batch(&mut cache, ACTIVE, 1, &[(0, 9.0), (1, bad)]);
        assert_eq!(err, Err(MapError::NonFinite("value")));
        assert_refused_changed_nothing(&live, &cache, &before);
    }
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
