//! Tests for the per-lens histogram (#7551 item 4): unit rules, the from-scratch oracle, and the
//! incremental path through `LiveColumns` checked against `rebuild` after every step.
//!
//! Each oracle test names the mutation that turns it red. Run `cargo test -p aprender-present-core
//! --lib map::column_histogram` with `ColumnHistogram::replace` decrementing nothing to see them fail.

use super::*;
use crate::map::layers::Layers;
use crate::map::live::LiveColumns;
use crate::map::{hash_values, Camera2D};
use proptest::prelude::*;

/// Cell count of the MAP-5 headless reference grid (117 x 90, `baseline_tests.rs`).
const REFERENCE_CELLS: usize = 117 * 90;
const LENS: u32 = 7;

fn cam() -> Camera2D {
    Camera2D::new((0.0, 0.0), 10.0, (800.0, 600.0)).expect("valid camera")
}

/// Sixteen bins over `[-50, 150]`.
fn bins() -> Bins {
    Bins::new(-50.0, 150.0, 16).expect("valid bins")
}

/// Tiny deterministic LCG for the reference-size case. No new dependency.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// A finite value in `[-60, 160)`.
    fn value(&mut self) -> f32 {
        let unit = (self.next() % 10_000) as f32 / 10_000.0;
        -60.0 + unit * 220.0
    }
}

/// Oracle check: the incremental histogram of `lens` equals a from-scratch count of its column.
fn assert_matches_rebuild(live: &LiveColumns, context: &str) {
    let values = live.values(LENS).expect("registered lens");
    let cells: Vec<Option<f32>> = values.iter().map(|&v| Some(v)).collect();
    let want = rebuild(bins(), &cells);
    assert_eq!(
        live.histogram(LENS),
        Some(&want),
        "incremental histogram drifted from rebuild {context}"
    );
}

fn setup(cells: usize) -> (LiveColumns, Layers) {
    let mut live = LiveColumns::default();
    live.register(LENS, cells).expect("fresh lens");
    live.attach_histogram(LENS, bins())
        .expect("fresh histogram");
    let (cache, _) = Layers::new(cam(), Some(LENS));
    (live, cache)
}

// ---- unit rules -----------------------------------------------------------------------------

#[test]
fn bins_refuse_bad_edges() {
    // Mutation: accepting min == max or min > max would let every value divide by zero or wrap.
    assert_eq!(Bins::new(1.0, 1.0, 4), Err(MapError::InvertedBounds));
    assert_eq!(Bins::new(2.0, 1.0, 4), Err(MapError::InvertedBounds));
    assert_eq!(
        Bins::new(f64::NAN, 1.0, 4),
        Err(MapError::NonFinite("bin edge"))
    );
    assert_eq!(
        Bins::new(0.0, f64::INFINITY, 4),
        Err(MapError::NonFinite("bin edge"))
    );
    assert_eq!(
        Bins::new(0.0, 1.0, 0),
        Err(MapError::OutOfRange("bin count"))
    );
}

#[test]
fn edges_and_out_of_range_values_clamp_to_end_bins() {
    // Mutation: no clamp at the ends makes -1000.0 index below zero (panic) and max overflow.
    // Mutation: half-open off-by-one puts max in bin count, out of bounds, so this turns red.
    let mut hist = ColumnHistogram::empty(Bins::new(0.0, 10.0, 5).expect("bins"));
    for v in [
        -1000.0,
        f32::NEG_INFINITY,
        0.0,
        1.999,
        2.0,
        9.999,
        10.0,
        1000.0,
        f32::INFINITY,
    ] {
        hist.insert(Some(v));
    }
    // Bins are [0,2) [2,4) [4,6) [6,8) [8,10]: below-min and 0.0 and 1.999 in bin 0,
    // 2.0 in bin 1, 9.999, 10.0 and above-max in bin 4.
    assert_eq!(hist.counts(), &[4, 1, 0, 0, 4]);
    assert_eq!(hist.no_data(), 0);
    assert_eq!(hist.total(), 9);
}

#[test]
fn nan_and_missing_cells_count_as_no_data() {
    // Mutation: counting NaN in a bin (instead of no-data) would move this count into a bin.
    let cells = [Some(f32::NAN), None, Some(0.0), Some(f32::NAN)];
    let hist = rebuild(bins(), &cells);
    assert_eq!(hist.no_data(), 3);
    assert_eq!(hist.counts().iter().sum::<u64>(), 1);
    assert_eq!(hist.total(), 4);
}

#[test]
fn replace_within_one_slot_is_a_no_op_and_across_slots_moves_one_cell() {
    // Mutation: incrementing without decrementing would make total() exceed the cell count.
    let mut hist = rebuild(bins(), &[Some(1.0), Some(1.5)]);
    let before = hist.clone();
    assert!(hist.replace(Some(1.0), Some(1.5)));
    assert_eq!(hist, before, "same-slot replace changed the histogram");

    assert!(hist.replace(Some(1.5), None));
    assert_eq!(hist.no_data(), 1);
    assert_eq!(hist.total(), 2);
    assert_eq!(hist.counts().iter().sum::<u64>(), 1);
}

#[test]
fn wide_edges_place_infinities_and_mid_values_correctly() {
    // Mutation: computing max - min directly overflows to +inf for (-1e308, 1e308). Then +inf
    // maps to NaN (cast to bin 0) and 0.0 maps to bin 0 instead of the middle bin.
    let mut hist = ColumnHistogram::empty(Bins::new(-1e308, 1e308, 4).expect("bins"));
    hist.insert(Some(f32::NEG_INFINITY));
    hist.insert(Some(f32::INFINITY));
    hist.insert(Some(0.0));
    assert_eq!(hist.counts(), &[1, 0, 1, 1]);
    assert_eq!(hist.no_data(), 0);
}

#[test]
fn replace_from_an_empty_bin_reports_drift_and_changes_nothing() {
    // Mutation: clamping the empty slot to 0 and still adding the new value (the old
    // `checked_sub(1).unwrap_or(0)`) makes `replace` report true and total() 2 != 1 cell.
    let mut hist = rebuild(bins(), &[Some(1.0)]);
    let before = hist.clone();
    let empty_old_bin = Some(120.0); // bin 13 of 16 over [-50, 150]: empty
    assert!(
        !hist.replace(empty_old_bin, Some(1.0)),
        "drift must be reported"
    );
    assert_eq!(
        hist, before,
        "a drifted replace must not change the histogram"
    );
    assert_eq!(hist.total(), 1, "total must still equal the cell count");
}

// ---- oracle property: random delta sequences, refusals included ----------------------------

/// One step of a random session against a 16-cell lens.
#[derive(Debug, Clone)]
enum Step {
    /// A batch. `seq_kind` 0 is the next seq, 1 a stale or repeated seq, 2 a gap.
    Batch {
        seq_kind: u8,
        changes: Vec<(u32, f32)>,
    },
    /// A snapshot of the whole column with a correct or a wrong hash.
    Snapshot { good_hash: bool, values: Vec<f32> },
}

fn value_strategy() -> impl Strategy<Value = f32> {
    prop_oneof![
        8 => -60.0f32..160.0f32,
        1 => Just(f32::NAN),
        1 => Just(f32::INFINITY),
    ]
}

fn step_strategy() -> impl Strategy<Value = Step> {
    let batch = (
        0u8..3,
        prop::collection::vec((0u32..18, value_strategy()), 0..6),
    )
        .prop_map(|(seq_kind, changes)| Step::Batch { seq_kind, changes });
    let snapshot = (any::<bool>(), prop::collection::vec(-60.0f32..160.0f32, 16))
        .prop_map(|(good_hash, values)| Step::Snapshot { good_hash, values });
    prop_oneof![4 => batch, 1 => snapshot]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn incremental_equals_rebuild_after_every_random_step(
        steps in prop::collection::vec(step_strategy(), 1..40)
    ) {
        // Mutation: a refused batch that still moves histogram counts fails the unchanged check.
        // Mutation: a decrement that skips the old slot fails the rebuild comparison.
        let (mut live, mut cache) = setup(16);
        for step in steps {
            let seq = live.seq(LENS).expect("registered") + 1;
            let before = live.histogram(LENS).cloned();
            let refused = match step {
                Step::Batch { seq_kind, changes } => {
                    let want = match seq_kind {
                        0 => seq,
                        1 => seq.saturating_sub(1),
                        _ => seq + 1,
                    };
                    live.apply_batch(&mut cache, LENS, want, &changes).is_err()
                }
                Step::Snapshot { good_hash, values } => {
                    let hash = if good_hash {
                        hash_values(&values)
                    } else {
                        hash_values(&values) ^ 1
                    };
                    live.apply_snapshot(&mut cache, LENS, seq, values, hash)
                        .is_err()
                }
            };
            if refused {
                prop_assert_eq!(live.histogram(LENS).cloned(), before, "refusal moved counts");
            }
            let values = live.values(LENS).expect("registered");
            let cells: Vec<Option<f32>> = values.iter().map(|&v| Some(v)).collect();
            prop_assert_eq!(live.histogram(LENS), Some(&rebuild(bins(), &cells)));
        }
    }
}

// ---- reference-size case: 10,530 cells, a few hundred deltas -------------------------------

#[test]
fn reference_grid_few_hundred_deltas_equal_rebuild() {
    // Mutation: a decrement that uses the new value's slot desynchronises the counts here.
    assert_eq!(REFERENCE_CELLS, 10_530);
    let (mut live, mut cache) = setup(REFERENCE_CELLS);
    let mut rng = Lcg(0x7551);
    for seq in 1..=300u64 {
        let n = 1 + (rng.next() % 20) as usize;
        let changes: Vec<(u32, f32)> = (0..n)
            .map(|_| {
                let cell = (rng.next() % REFERENCE_CELLS as u64) as u32;
                (cell, rng.value())
            })
            .collect();
        live.apply_batch(&mut cache, LENS, seq, &changes)
            .expect("in-order batch with finite values");
        assert_matches_rebuild(&live, &format!("after seq {seq}"));
    }
    assert_eq!(
        live.histogram(LENS).expect("attached").total(),
        REFERENCE_CELLS as u64
    );
}

// ---- snapshot resync ------------------------------------------------------------------------

#[test]
fn snapshot_resync_equals_rebuild_and_refused_snapshot_changes_nothing() {
    // Mutation: a snapshot that replaces values without moving counts fails the rebuild check.
    let (mut live, mut cache) = setup(16);
    live.apply_batch(&mut cache, LENS, 1, &[(0, 3.0), (5, 120.0)])
        .expect("first batch");

    let before = live.histogram(LENS).cloned();
    let wrong = vec![9.0f32; 16];
    let bad_hash = hash_values(&wrong) ^ 1;
    assert!(live
        .apply_snapshot(&mut cache, LENS, 9, wrong, bad_hash)
        .is_err());
    assert_eq!(
        live.histogram(LENS).cloned(),
        before,
        "refused snapshot moved counts"
    );

    let server: Vec<f32> = (0..16).map(|i| (i as f32) * 9.5 - 40.0).collect();
    let hash = hash_values(&server);
    live.apply_snapshot(&mut cache, LENS, 40, server, hash)
        .expect("valid snapshot");
    assert_matches_rebuild(&live, "after snapshot resync");

    live.apply_batch(&mut cache, LENS, 41, &[(2, -55.0)])
        .expect("batch after resync");
    assert_matches_rebuild(&live, "after batch following resync");
}

// ---- attachment ----------------------------------------------------------------------------

#[test]
fn attach_counts_existing_values_and_refuses_a_second_attach() {
    // Mutation: attaching an empty histogram (skipping the initial count) breaks the first check.
    let mut live = LiveColumns::default();
    live.register(LENS, 4).expect("fresh lens");
    live.attach_histogram(LENS, bins()).expect("first attach");
    assert_eq!(live.histogram(LENS).expect("attached").total(), 4);
    assert_eq!(
        live.attach_histogram(LENS, bins()),
        Err(MapError::DuplicateLens(LENS))
    );
    assert_eq!(
        live.attach_histogram(99, bins()),
        Err(MapError::UnknownLens(99))
    );
}

#[test]
fn accessors_nan_index_and_no_data_removal_are_covered() {
    // Mutation: `count()` returning a constant breaks the first check; `index` treating NaN as
    // the last bin breaks the NaN check; `remove` skipping the no-data counter breaks the move.
    let b = bins();
    assert_eq!(b.count(), 16);
    assert_eq!(b.index(f64::NAN), 0);

    let mut h = ColumnHistogram::empty(bins());
    assert_eq!(h.bins().count(), 16);
    h.insert(None);
    assert_eq!(h.no_data(), 1);
    assert!(h.replace(None, Some(10.0)));
    assert_eq!(h.no_data(), 0);
    assert_eq!(h.total(), 1);
    assert!(!h.replace(None, Some(10.0)));
}
