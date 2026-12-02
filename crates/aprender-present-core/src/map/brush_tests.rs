//! Tests for two-way brushing through `Store` (MAP-7). Every brush is dispatched through the
//! store, never applied to the state directly. Each test names the mutation that turns it red.

use super::*;
use crate::Store;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn ids(values: &[EntityId]) -> BTreeSet<EntityId> {
    values.iter().copied().collect()
}

/// A store over the default brush state, with one subscriber that counts its calls.
fn counting_store() -> (Store<BrushState>, Arc<AtomicUsize>) {
    let mut store = Store::new(BrushState::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    store.subscribe(move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
    });
    (store, calls)
}

#[test]
fn scatter_brush_sets_the_map_selection() {
    // Mutation: update() ignores the Scatter message -> the selection stays empty, first
    // assertion red. Mutation: Scatter writes the highlight instead -> highlight assertion red.
    let (mut store, calls) = counting_store();
    store.dispatch(BrushMessage::Scatter(ids(&[3, 1, 2])));
    assert_eq!(store.state().selection(), &ids(&[1, 2, 3]));
    assert_eq!(store.state().highlight(), None);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn legend_brush_sets_the_scatter_highlight() {
    // Mutation: Legend writes the selection instead -> the selection assertion red.
    // Mutation: Legend drops the range -> the highlight assertion red.
    let (mut store, calls) = counting_store();
    let brush = BrushMessage::legend(2.0, 5.0).expect("valid range");
    store.dispatch(brush);
    assert_eq!(store.state().highlight(), Some((2.0, 5.0)));
    assert!(store.state().selection().is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn both_brushes_link_through_one_store() {
    // Mutation: both brushes write one shared slot -> the selection after the legend brush is
    // lost, assertion red. Mutation: a brush does not notify -> the call count is short of 3.
    let (mut store, calls) = counting_store();
    store.dispatch(BrushMessage::Scatter(ids(&[7])));
    store.dispatch(BrushMessage::legend(0.0, 1.0).expect("valid range"));
    assert_eq!(store.state().selection(), &ids(&[7]));
    assert_eq!(store.state().highlight(), Some((0.0, 1.0)));

    store.dispatch(BrushMessage::Scatter(BTreeSet::new()));
    assert!(store.state().selection().is_empty());
    assert_eq!(store.state().highlight(), Some((0.0, 1.0)));
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[test]
fn subscribers_see_each_change_once_with_the_state_after_it() {
    // Mutation: the store notifies before update() runs -> the recorded snapshots lag one change
    // behind, the vector assertion red. Mutation: a second notify per dispatch -> length red.
    let mut store = Store::new(BrushState::default());
    let snapshots: Arc<Mutex<Vec<(usize, Option<(f64, f64)>)>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&snapshots);
    store.subscribe(move |s: &BrushState| {
        if let Ok(mut rows) = sink.lock() {
            rows.push((s.selection().len(), s.highlight()));
        }
    });

    store.dispatch(BrushMessage::Scatter(ids(&[1, 2])));
    store.dispatch(BrushMessage::legend(3.0, 4.0).expect("valid range"));

    let rows = snapshots.lock().expect("subscriber log").clone();
    assert_eq!(rows, vec![(2, None), (2, Some((3.0, 4.0)))]);
}

#[test]
fn legend_brush_refuses_inverted_and_non_finite_ranges() {
    // Mutation: the order check is dropped -> an inverted range builds a message.
    assert_eq!(
        BrushMessage::legend(5.0, 2.0).err(),
        Some(MapError::InvertedBounds)
    );
    // Mutation: the finite check is dropped -> NaN or infinity builds a message.
    assert_eq!(
        BrushMessage::legend(f64::NAN, 2.0).err(),
        Some(MapError::NonFinite("legend"))
    );
    assert_eq!(
        BrushMessage::legend(1.0, f64::INFINITY).err(),
        Some(MapError::NonFinite("legend"))
    );
    // A zero-width range is a valid brush.
    assert!(BrushMessage::legend(2.0, 2.0).is_ok());
}
