//! Tests for the headless dock switcher (MAP-7). Each test names the mutation that turns it red.

use super::*;

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn dock_switcher_literal() {
    let mut docks = DockSwitcher::new(ids(&["economy", "land"])).expect("two docks");
    assert_eq!(docks.active(), "economy");

    // Mutation: switch() returns true for every known id, even the active one -> the second
    // call below is true and fails.
    assert!(docks.switch("land"));
    assert!(!docks.switch("land"));

    // Mutation: switch() moves to an unknown id (or resets to index 0) -> active changes.
    assert!(!docks.switch("x"));
    assert_eq!(docks.active(), "land");

    // Mutation: next() does not wrap around the end of the list -> stays on "land".
    assert_eq!(docks.next(), "economy");
    assert_eq!(docks.active(), "economy");
}

#[test]
fn dock_switcher_next_cycles_in_order() {
    let mut docks = DockSwitcher::new(ids(&["a", "b", "c"])).expect("three docks");
    // Mutation: next() steps backwards, or skips an entry -> the sequence differs.
    assert_eq!(docks.next(), "b");
    assert_eq!(docks.next(), "c");
    assert_eq!(docks.next(), "a");
}

#[test]
fn dock_switcher_refuses_empty_and_duplicate_ids() {
    // Mutation: the emptiness check is dropped -> an empty list builds a switcher with no active
    // dock.
    assert_eq!(
        DockSwitcher::new(Vec::new()).err(),
        Some(MapError::Malformed("dock ids"))
    );
    // Mutation: the duplicate check is dropped -> a repeated id is accepted.
    assert_eq!(
        DockSwitcher::new(ids(&["land", "economy", "land"])).err(),
        Some(MapError::Malformed("dock ids"))
    );
}
