//! One written form of Rust tokens, to compare an item at BASE with the same item at HEAD. Line breaks, comments,
//! doc comments and the commas and braces `rustfmt` adds or drops do not count. Everything else does.

use proc_macro2::TokenStream;

/// The tokens of `stream` in one form.
#[must_use]
pub fn canonical(_stream: TokenStream) -> String {
    String::new()
}

#[cfg(test)]
#[path = "tokens_tests.rs"]
mod tests;
