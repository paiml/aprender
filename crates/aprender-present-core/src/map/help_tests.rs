//! Tests for the help overlay state: hidden at start, flipped by each toggle, and the lines name
//! the `?` binding.

use super::*;

#[test]
fn help_starts_hidden() {
    assert!(!Help::default().visible());
}

#[test]
fn toggle_shows_then_hides() {
    let mut help = Help::default();
    assert!(help.toggle());
    assert!(help.visible());
    assert!(!help.toggle());
    assert!(!help.visible());
}

#[test]
fn help_lines_name_the_question_mark_binding() {
    assert!(HELP_LINES.iter().any(|line| line.starts_with("?:")));
    assert!(HELP_LINES.iter().all(|line| !line.is_empty()));
}
