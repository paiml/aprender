use presentar_core::map::brush::{BrushMessage, BrushState};
use presentar_core::{SelectionBus, Store};
use std::collections::BTreeSet;

#[test]
fn selection_bus_select_and_replace_track_revisions_deterministically() {
    let mut bus: SelectionBus<u64> = SelectionBus::default();
    assert_eq!(bus.revision(), 0);
    assert!(bus.selected().is_empty());

    // Inserting a new id returns true and increments revision by 1.
    assert!(bus.select(42));
    assert_eq!(bus.revision(), 1);
    assert_eq!(bus.selected().iter().copied().collect::<Vec<_>>(), vec![42]);

    // Inserting a duplicate id is a no-op (returns false, revision unchanged).
    assert!(!bus.select(42));
    assert_eq!(bus.revision(), 1);

    // Ascending deterministic ordering regardless of insertion order.
    assert!(bus.select(7));
    assert_eq!(bus.revision(), 2);
    assert_eq!(
        bus.selected().iter().copied().collect::<Vec<_>>(),
        vec![7, 42]
    );

    // Replacing with an equal set is a no-op.
    let same: BTreeSet<u64> = [7, 42].into_iter().collect();
    assert!(!bus.replace(same));
    assert_eq!(bus.revision(), 2);

    // Replacing with a distinct set updates selection and increments revision by 1.
    let next: BTreeSet<u64> = [1, 9].into_iter().collect();
    assert!(bus.replace(next));
    assert_eq!(bus.revision(), 3);
    assert_eq!(
        bus.selected().iter().copied().collect::<Vec<_>>(),
        vec![1, 9]
    );

    // Replacing with empty clears selection and advances revision.
    assert!(bus.replace(BTreeSet::new()));
    assert_eq!(bus.revision(), 4);
    assert!(bus.selected().is_empty());
    assert!(!bus.replace(BTreeSet::new()));
    assert_eq!(bus.revision(), 4);

    // JSON round-trip preserves both selected set and revision.
    assert!(bus.select(99));
    let json = serde_json::to_string(&bus).expect("serialize");
    let decoded: SelectionBus<u64> = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, bus);
    assert_eq!(decoded.revision(), 5);
}

#[test]
fn brush_state_uses_selection_bus_revision() {
    let mut store = Store::new(BrushState::default());
    assert_eq!(store.state().selection_revision(), 0);

    let set_a: BTreeSet<u64> = [3, 1].into_iter().collect();
    store.dispatch(BrushMessage::Scatter(set_a.clone()));
    assert_eq!(store.state().selection(), &set_a);
    assert_eq!(store.state().selection_revision(), 1);

    // Identical scatter brush keeps revision unchanged.
    store.dispatch(BrushMessage::Scatter(set_a));
    assert_eq!(store.state().selection_revision(), 1);

    // Different scatter brush increments revision to 2.
    let set_b: BTreeSet<u64> = [2].into_iter().collect();
    store.dispatch(BrushMessage::Scatter(set_b.clone()));
    assert_eq!(store.state().selection(), &set_b);
    assert_eq!(store.state().selection_revision(), 2);
}
