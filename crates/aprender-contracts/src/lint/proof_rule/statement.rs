//! The statement of a Lean theorem, read from blanked source, and whether it says anything.

/// One word or sign.
pub struct Symbol;

/// Blanked Lean source as words and single signs.
pub fn symbols(_blanked: &str) -> Vec<Symbol> {
    Vec::new()
}

/// The symbols from after a theorem's name to its proof.
pub fn statement(_after: &[Symbol]) -> String {
    String::new()
}

/// Is the statement one that holds whatever the code does?
pub fn says_nothing(_statement: &str) -> bool {
    false
}

#[cfg(test)]
#[path = "statement_tests.rs"]
mod tests;
