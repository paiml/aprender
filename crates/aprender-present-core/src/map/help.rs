//! Help overlay state for the map runtime (APR-MAP-001 MAP-6, PMAT-7769).
//!
//! The overlay is a visibility flag and the lines it lists. The `?` key flips the flag, and
//! [`Interaction::toggle_help`](super::interact::Interaction::toggle_help) repaints the overlay
//! once. This module draws nothing and writes no history.

/// Lines the overlay lists, one per bound input.
pub const HELP_LINES: [&str; 5] = [
    "Drag: pan the map",
    "Two fingers: pan and zoom",
    "Arrow keys: pan; + and -: zoom",
    "Escape: clear the selection",
    "?: show or hide this help",
];

/// Visibility of the help overlay. Hidden at start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Help {
    visible: bool,
}

impl Help {
    /// True while the overlay is shown.
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Flips the overlay and returns the new visibility.
    pub fn toggle(&mut self) -> bool {
        self.visible = !self.visible;
        self.visible
    }
}

#[cfg(test)]
#[path = "help_tests.rs"]
mod tests;
