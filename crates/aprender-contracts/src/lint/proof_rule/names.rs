//! What the tokens of one declaration say: its name, whether only tests build it, and what it pulls in.

use proc_macro2::TokenTree;

/// The tokens after the outer attributes.
pub fn after_attributes(list: &[TokenTree]) -> &[TokenTree] {
    list
}

/// Is this built for tests only?
pub fn test_only(_own: &[TokenTree]) -> bool {
    false
}

/// The file an `include!("..")` names.
pub fn included(_own: &[TokenTree]) -> Option<String> {
    None
}

/// The file a `#[path = ".."]` names.
pub fn path_attribute(_attributes: &[syn::Attribute]) -> Option<String> {
    None
}

/// What a declaration is called.
pub fn name(_own: &[TokenTree]) -> String {
    String::new()
}

/// What an `impl` is called.
pub fn impl_name(_own: &[TokenTree]) -> String {
    String::new()
}

/// What a `use` brings in, one entry each.
pub fn use_leaves(_item: &syn::ItemUse, _own: &[TokenTree]) -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
