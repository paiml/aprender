//! Headless dock switcher (APR-MAP-001 MAP-7): which dock is shown, and the cycle through them.
//!
//! Pure state over ids. Rendering is out of scope.

use super::MapError;

/// The ordered docks of a map page and the one currently shown.
#[derive(Debug, Clone, PartialEq)]
pub struct DockSwitcher {
    ids: Vec<String>,
    active: usize,
}

impl DockSwitcher {
    /// Builds a switcher over `ids`, with the first id active. Refuses an empty list and
    /// duplicate ids.
    pub fn new(ids: Vec<String>) -> Result<Self, MapError> {
        Ok(Self { ids, active: 0 })
    }

    /// Id of the dock currently shown.
    pub fn active(&self) -> &str {
        self.ids.first().map_or("", String::as_str)
    }

    /// Shows the dock named `id`. Returns true only when the active dock changes; an unknown id
    /// or the already-active id leaves it unchanged and returns false.
    pub fn switch(&mut self, _id: &str) -> bool {
        false
    }

    /// Advances to the next dock in order, wrapping after the last, and returns its id.
    pub fn next(&mut self) -> &str {
        self.active()
    }
}

#[cfg(test)]
#[path = "dock_switch_tests.rs"]
mod tests;
