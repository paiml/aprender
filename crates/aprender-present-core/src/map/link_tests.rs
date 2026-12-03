//! Tests for the shareable link builder. The fragment of a copied link is the URL state codec's
//! output, so every case that checks the fragment decodes it back with `urlstate::decode`.

use super::*;
use crate::map::Camera2D;

const VIEW: (f64, f64) = (800.0, 600.0);
const BASE: &str = "https://example.test/map";

fn full_state() -> UrlState {
    let camera = Camera2D::new((1.5, -2.0), 2.0, VIEW).expect("valid camera");
    let mut state = UrlState::new(Some(camera), Some(7), Some(3));
    state.insert_extra("theme", "midnight").expect("extra key");
    state
}

fn fragment_of(link: &str) -> &str {
    &link[link.find('#').expect("link carries a fragment") + 1..]
}

#[test]
fn copy_link_hash_decodes_to_the_state() {
    let state = full_state();
    let link = copy_link(BASE, &state).expect("link within bounds");
    assert_eq!(urlstate::decode(fragment_of(&link)), Ok(state));
}

#[test]
fn copy_link_replaces_an_old_fragment() {
    let state = UrlState::new(None, Some(2), None);
    let base = "https://example.test/map#cam=1,2,3,4,5&sel=9";
    assert_eq!(
        copy_link(base, &state),
        Ok("https://example.test/map#sel=2".to_owned())
    );
}

#[test]
fn copy_link_appends_a_fragment_to_a_bare_base() {
    let state = UrlState::new(None, Some(2), None);
    assert_eq!(
        copy_link(BASE, &state),
        Ok("https://example.test/map#sel=2".to_owned())
    );
}

#[test]
fn copy_link_of_an_empty_state_ends_in_a_bare_hash() {
    assert_eq!(
        copy_link(BASE, &UrlState::default()),
        Ok("https://example.test/map#".to_owned())
    );
}

#[test]
fn copy_link_refuses_a_result_longer_than_the_url_bound() {
    let base = "x".repeat(urlstate::MAX_URL_LEN);
    assert_eq!(
        copy_link(&base, &UrlState::default()),
        Err(MapError::OutOfRange("link"))
    );
}

#[test]
fn copy_link_accepts_a_result_exactly_at_the_url_bound() {
    let base = "x".repeat(urlstate::MAX_URL_LEN - 1);
    let link = copy_link(&base, &UrlState::default()).expect("result fits the bound");
    assert_eq!(link.len(), urlstate::MAX_URL_LEN);
}
