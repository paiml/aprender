//! Headless dock switcher (APR-MAP-001 MAP-7): which dock is shown, and the cycle through them.
//!
//! Pure state over ids. Rendering is out of scope.

use std::collections::BTreeSet;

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
        let distinct = ids.iter().collect::<BTreeSet<_>>().len();
        if ids.is_empty() || distinct != ids.len() {
            return Err(MapError::Malformed("dock ids"));
        }
        Ok(Self { ids, active: 0 })
    }

    /// Id of the dock currently shown.
    pub fn active(&self) -> &str {
        self.ids.get(self.active).map_or("", String::as_str)
    }

    /// Shows the dock named `id`. Returns true only when the active dock changes; an unknown id
    /// or the already-active id leaves it unchanged and returns false.
    pub fn switch(&mut self, id: &str) -> bool {
        match self.ids.iter().position(|dock| dock == id) {
            Some(pos) if pos != self.active => {
                self.active = pos;
                true
            }
            _ => false,
        }
    }

    /// Advances to the next dock in order, wrapping after the last, and returns its id.
    pub fn next(&mut self) -> &str {
        if !self.ids.is_empty() {
            self.active = (self.active + 1) % self.ids.len();
        }
        self.active()
    }
}

#[cfg(test)]
#[path = "dock_switch_tests.rs"]
mod tests;
