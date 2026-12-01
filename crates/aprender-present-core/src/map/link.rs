//! Shareable map links (PMAT-7734, MAP-6). A copied link is the base address with its fragment
//! replaced by the URL state codec's hash, so the link carries the state a viewer needs.

use super::{
    urlstate::{self, UrlState},
    MapError,
};

/// Builds the link to copy: `base` with everything from its first `#` dropped, then `#` and the
/// encoded `state`.
///
/// Fails with `OutOfRange("link")` when the whole link would exceed [`urlstate::MAX_URL_LEN`].
/// Encoding failures from [`urlstate::encode`] are returned unchanged.
pub fn copy_link(base: &str, state: &UrlState) -> Result<String, MapError> {
    let stem = match base.find('#') {
        Some(at) => &base[..at],
        None => base,
    };
    let link = format!("{stem}#{}", urlstate::encode(state)?);
    if link.len() > urlstate::MAX_URL_LEN {
        return Err(MapError::OutOfRange("link"));
    }
    Ok(link)
}

#[cfg(test)]
#[path = "link_tests.rs"]
mod tests;
