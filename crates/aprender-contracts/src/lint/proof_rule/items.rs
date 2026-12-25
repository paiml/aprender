//! The items of one source file, each under its path in the crate and in one token form. Comparing these for BASE and
//! HEAD says which items a change touches. Test code is left out.

use std::collections::BTreeMap;

/// Key (`crate::module::name`) to the forms that carry it; two `cfg` variants of one name are two forms.
pub type Items = BTreeMap<String, Vec<String>>;

/// What stands in the braces the source is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Module,
    Impl,
    Trait,
}

/// Another file that is part of this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    /// Key of the module, impl or trait it adds to.
    pub scope: String,
    /// Inline modules between the file and the link.
    pub inline: Vec<String>,
    pub level: Level,
    pub target: Target,
    /// Reached only when tests are built.
    pub test: bool,
}

/// Where a [`Link`] leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// `mod name;`, with its `#[path]`.
    Module { name: String, path: Option<String> },
    /// `include!("path")`.
    Include { path: String },
}

/// What one file declares.
#[derive(Debug, Default)]
pub struct Source {
    pub items: Items,
    pub links: Vec<Link>,
}

/// # Errors
/// The source is not Rust that can be read at this level.
pub fn read(_source: &str, _scope: &str, _level: Level) -> Result<Source, String> {
    Ok(Source::default())
}

#[cfg(test)]
#[path = "items_tests.rs"]
mod tests;
