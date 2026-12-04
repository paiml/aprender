//! Map URL state codec and history policy (APR-MAP-001, MAP-6a).
//!
//! Headless: no DOM, no WASM. The contract is `contracts/aprender-viz-map-url-state-v1.yaml`:
//!
//! - `decode(encode(s)) == s` for every state the type can hold,
//! - `encode` is canonical (a pure function of the state, keys in one fixed order),
//! - a key no extension registered survives `decode` then `encode`, its value bytes unchanged
//!   (the escaping is normalised, and a repeated key keeps its last value),
//! - a selection or a lens switch pushes one history entry, a camera move replaces.
//!
//! Hash form: `cx=<f64>&cy=<f64>&z=<f64>&sel=<str>&lens=<str>&<extra>=<bytes>...`, with every
//! key and value percent-escaped (unreserved bytes `A-Za-z0-9-._~` pass through unchanged).

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Registered camera key for the x centre.
const KEY_CX: &str = "cx";
/// Registered camera key for the y centre.
const KEY_CY: &str = "cy";
/// Registered camera key for the scale.
const KEY_Z: &str = "z";
/// Registered key for the selected feature.
const KEY_SEL: &str = "sel";
/// Registered key for the active lens.
const KEY_LENS: &str = "lens";

/// Camera position in map units. Every field is finite by construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    cx: f64,
    cy: f64,
    z: f64,
}

impl Camera {
    /// Build a camera; `None` if any component is NaN or infinite.
    #[must_use]
    pub fn new(cx: f64, cy: f64, z: f64) -> Option<Self> {
        (cx.is_finite() && cy.is_finite() && z.is_finite()).then_some(Self { cx, cy, z })
    }

    /// Centre x.
    #[must_use]
    pub fn cx(&self) -> f64 {
        self.cx
    }

    /// Centre y.
    #[must_use]
    pub fn cy(&self) -> f64 {
        self.cy
    }

    /// Scale.
    #[must_use]
    pub fn z(&self) -> f64 {
        self.z
    }
}

/// The URL-visible state of the map runtime.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MapUrlState {
    camera: Option<Camera>,
    selection: Option<String>,
    lens: Option<String>,
    /// Opaque pairs as unescaped bytes, so a value that is not UTF-8 is not rewritten.
    extra: BTreeMap<Vec<u8>, Vec<u8>>,
}

/// Why an opaque key cannot be stored with [`MapUrlState::insert_extra`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraKeyError {
    /// The key is empty, so it would not survive a round trip.
    Empty,
    /// The key is registered by the runtime and has its own setter.
    Registered,
}

impl MapUrlState {
    /// The empty state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The camera, if set.
    #[must_use]
    pub fn camera(&self) -> Option<Camera> {
        self.camera
    }

    /// Set or clear the camera. Setting one drops any opaque `cx`/`cy`/`z` pairs that `decode`
    /// kept from an incomplete or malformed camera; clearing leaves them.
    pub fn set_camera(&mut self, camera: Option<Camera>) {
        if camera.is_some() {
            for key in [KEY_CX, KEY_CY, KEY_Z] {
                self.extra.remove(key.as_bytes());
            }
        }
        self.camera = camera;
    }

    /// The selected feature id, if any.
    #[must_use]
    pub fn selection(&self) -> Option<&str> {
        self.selection.as_deref()
    }

    /// Set or clear the selection.
    pub fn set_selection(&mut self, selection: Option<String>) {
        self.selection = selection;
    }

    /// The active lens, if any.
    #[must_use]
    pub fn lens(&self) -> Option<&str> {
        self.lens.as_deref()
    }

    /// Set or clear the lens.
    pub fn set_lens(&mut self, lens: Option<String>) {
        self.lens = lens;
    }

    /// Value of an opaque key, if present and valid UTF-8. A value that is not UTF-8 gives
    /// `None` here and is still re-emitted by `encode`.
    #[must_use]
    pub fn extra(&self, key: &str) -> Option<&str> {
        self.extra.get(key.as_bytes()).and_then(|v| std::str::from_utf8(v).ok())
    }

    /// Store an opaque key. Refuses an empty key and the registered camera, selection and
    /// lens keys, which have their own setters.
    ///
    /// # Errors
    /// [`ExtraKeyError::Empty`] for an empty key, [`ExtraKeyError::Registered`] for a
    /// registered key.
    pub fn insert_extra(&mut self, key: &str, value: &str) -> Result<(), ExtraKeyError> {
        if key.is_empty() {
            return Err(ExtraKeyError::Empty);
        }
        if matches!(key, KEY_CX | KEY_CY | KEY_Z | KEY_SEL | KEY_LENS) {
            return Err(ExtraKeyError::Registered);
        }
        self.extra.insert(key.into(), value.into());
        Ok(())
    }

    /// Encode to a hash string (no leading `#`). A pure function of the state.
    #[must_use]
    pub fn encode(&self) -> String {
        let mut pairs: Vec<String> = Vec::new();
        if let Some(c) = self.camera {
            pairs.push(pair(KEY_CX.as_bytes(), c.cx.to_string().as_bytes()));
            pairs.push(pair(KEY_CY.as_bytes(), c.cy.to_string().as_bytes()));
            pairs.push(pair(KEY_Z.as_bytes(), c.z.to_string().as_bytes()));
        }
        if let Some(sel) = &self.selection {
            pairs.push(pair(KEY_SEL.as_bytes(), sel.as_bytes()));
        }
        if let Some(lens) = &self.lens {
            pairs.push(pair(KEY_LENS.as_bytes(), lens.as_bytes()));
        }
        for (k, v) in &self.extra {
            pairs.push(pair(k, v));
        }
        pairs.join("&")
    }

    /// Decode a hash string. Accepts an optional leading `#`. Never fails: a pair with an
    /// empty key is skipped, a repeated key keeps its last value, an incomplete or malformed
    /// camera is kept as opaque pairs, and invalid escapes are kept literally. A `sel` or
    /// `lens` value that is not UTF-8 is decoded lossily (U+FFFD).
    #[must_use]
    pub fn decode(hash: &str) -> Self {
        let hash = hash.strip_prefix('#').unwrap_or(hash);
        let mut raw: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        for part in hash.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            let key = unescape(k);
            if key.is_empty() {
                continue;
            }
            raw.insert(key, unescape(v));
        }

        let mut state = Self::default();
        // The camera is registered only when all three components parse as finite numbers.
        // Otherwise its keys are kept as opaque pairs so no caller data is lost.
        let camera_ok = match (
            raw.get(KEY_CX.as_bytes()).and_then(|v| parse_finite(v)),
            raw.get(KEY_CY.as_bytes()).and_then(|v| parse_finite(v)),
            raw.get(KEY_Z.as_bytes()).and_then(|v| parse_finite(v)),
        ) {
            (Some(cx), Some(cy), Some(z)) => {
                state.camera = Camera::new(cx, cy, z);
                state.camera.is_some()
            }
            _ => false,
        };
        for (key, value) in raw {
            match std::str::from_utf8(&key) {
                Ok(KEY_CX | KEY_CY | KEY_Z) if camera_ok => {}
                Ok(KEY_SEL) => state.selection = Some(lossy(&value)),
                Ok(KEY_LENS) => state.lens = Some(lossy(&value)),
                _ => {
                    state.extra.insert(key, value);
                }
            }
        }
        state
    }
}

/// The URL-state effect of a user event, per the contract's history policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryEffect {
    /// `pushState`: one history entry.
    Push,
    /// `replaceState`, after the debounce interval: no new entry.
    Replace,
}

/// A user event that changes the URL-visible state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapEvent {
    /// Pan or zoom.
    CameraMove,
    /// A feature was selected.
    Selection,
    /// The lens was switched.
    LensSwitch,
    /// Hover. The contract does not fix its history effect.
    Hover,
    /// A layer was toggled. The contract does not fix its history effect.
    LayerToggle,
}

/// History effect of `event`. `None` where the contract does not fix one.
#[must_use]
pub fn history_effect(event: MapEvent) -> Option<HistoryEffect> {
    match event {
        MapEvent::Selection | MapEvent::LensSwitch => Some(HistoryEffect::Push),
        MapEvent::CameraMove => Some(HistoryEffect::Replace),
        MapEvent::Hover | MapEvent::LayerToggle => None,
    }
}

fn pair(key: &[u8], value: &[u8]) -> String {
    let mut out = escape(key);
    out.push('=');
    out.push_str(&escape(value));
    out
}

fn escape(s: &[u8]) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            // Writing to a String cannot fail.
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn unescape(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if let (Some(hi), Some(lo)) = (
                bytes.get(i + 1).and_then(|b| hex_digit(*b)),
                bytes.get(i + 2).and_then(|b| hex_digit(*b)),
            ) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn parse_finite(bytes: &[u8]) -> Option<f64> {
    let s = std::str::from_utf8(bytes).ok()?;
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn camera_rejects_non_finite() {
        assert!(Camera::new(f64::NAN, 0.0, 1.0).is_none());
        assert!(Camera::new(0.0, f64::INFINITY, 1.0).is_none());
        assert!(Camera::new(0.0, 0.0, f64::NEG_INFINITY).is_none());
        assert!(Camera::new(0.0, 0.0, 1.0).is_some());
    }

    #[test]
    fn empty_state_encodes_to_empty_string() {
        assert_eq!(MapUrlState::new().encode(), "");
        assert_eq!(MapUrlState::decode(""), MapUrlState::new());
        assert_eq!(MapUrlState::decode("#"), MapUrlState::new());
    }

    #[test]
    fn round_trip_full_precision_camera_and_escaped_strings() {
        let mut s = MapUrlState::new();
        s.set_camera(Camera::new(0.1 + 0.2, -123.456_789_012_345_6, 1e-9));
        s.set_selection(Some("zone a&b=c %20 é".to_owned()));
        s.set_lens(Some("hist+ogram/1".to_owned()));
        s.insert_extra("ext key", "v=1&2").expect("extra");
        let h = s.encode();
        assert_eq!(MapUrlState::decode(&h), s);
    }

    #[test]
    fn encode_is_canonical_and_stable() {
        let h = "lens=a&cx=1.50&sel=x&cy=2&z=3&zz=9";
        let once = MapUrlState::decode(h).encode();
        let twice = MapUrlState::decode(&once).encode();
        assert_eq!(once, twice);
        assert_eq!(once, MapUrlState::decode(&once).encode());
        assert_eq!(MapUrlState::decode(h).encode(), MapUrlState::decode(h).encode());
    }

    #[test]
    fn unknown_keys_survive_decode_then_encode() {
        let s = MapUrlState::decode("cx=1&cy=2&z=3&theme=dark%20mode&future-v2=%E2%9C%93");
        assert_eq!(s.extra("theme"), Some("dark mode"));
        assert_eq!(s.extra("future-v2"), Some("\u{2713}"));
        let out = s.encode();
        assert!(out.contains("theme=dark%20mode"));
        assert!(out.contains("future-v2=%E2%9C%93"));
    }

    #[test]
    fn malformed_camera_keeps_its_keys_as_opaque_pairs() {
        let s = MapUrlState::decode("cx=abc&cy=2&z=3");
        assert!(s.camera().is_none());
        assert_eq!(s.extra("cx"), Some("abc"));
        assert_eq!(s.extra("cy"), Some("2"));
        assert_eq!(MapUrlState::decode(&s.encode()), s);
    }

    #[test]
    fn non_finite_camera_text_is_not_a_camera() {
        let s = MapUrlState::decode("cx=inf&cy=2&z=3");
        assert!(s.camera().is_none());
        assert_eq!(s.extra("cx"), Some("inf"));
    }

    #[test]
    fn invalid_escape_is_kept_literally() {
        let s = MapUrlState::decode("sel=100%&lens=%zz");
        assert_eq!(s.selection(), Some("100%"));
        assert_eq!(s.lens(), Some("%zz"));
    }

    #[test]
    fn insert_extra_refuses_empty_and_registered_keys() {
        let mut s = MapUrlState::new();
        assert_eq!(s.insert_extra("", "x"), Err(ExtraKeyError::Empty));
        for k in ["cx", "cy", "z", "sel", "lens"] {
            assert_eq!(s.insert_extra(k, "x"), Err(ExtraKeyError::Registered));
        }
        assert!(s.insert_extra("theme", "x").is_ok());
    }

    #[test]
    fn set_camera_replaces_an_incomplete_camera() {
        let mut s = MapUrlState::decode("cy=5");
        s.set_camera(Camera::new(1.0, 2.0, 3.0));
        assert_eq!(s.encode(), "cx=1&cy=2&z=3");
        assert_eq!(MapUrlState::decode(&s.encode()), s);
    }

    #[test]
    fn set_camera_replaces_a_malformed_camera() {
        let mut s = MapUrlState::decode("cx=abc&theme=x");
        s.set_camera(Camera::new(1.0, 2.0, 3.0));
        assert_eq!(s.encode(), "cx=1&cy=2&z=3&theme=x");
        assert_eq!(MapUrlState::decode(&s.encode()), s);
    }

    #[test]
    fn clearing_an_unset_camera_keeps_the_opaque_camera_pairs() {
        let mut s = MapUrlState::decode("cx=abc");
        s.set_camera(None);
        assert_eq!(s.encode(), "cx=abc");
    }

    #[test]
    fn non_utf8_unregistered_pairs_are_re_emitted_unchanged() {
        assert_eq!(MapUrlState::decode("ext=%FF").encode(), "ext=%FF");
        assert_eq!(MapUrlState::decode("%FE=1&%FF=2").encode(), "%FE=1&%FF=2");
    }

    #[test]
    fn history_policy_push_for_selection_and_lens_replace_for_camera() {
        assert_eq!(history_effect(MapEvent::Selection), Some(HistoryEffect::Push));
        assert_eq!(history_effect(MapEvent::LensSwitch), Some(HistoryEffect::Push));
        assert_eq!(history_effect(MapEvent::CameraMove), Some(HistoryEffect::Replace));
        assert_eq!(history_effect(MapEvent::Hover), None);
        assert_eq!(history_effect(MapEvent::LayerToggle), None);
    }

    /// Bytes of the value in a single-pair hash, read independently of the codec.
    fn unescaped_value(hash: &str) -> Vec<u8> {
        let mut rest = hash.strip_prefix("ext=").expect("ext pair").as_bytes();
        let mut out = Vec::new();
        while let Some((&first, tail)) = rest.split_first() {
            if first == b'%' {
                let hex = std::str::from_utf8(&tail[..2]).expect("hex");
                out.push(u8::from_str_radix(hex, 16).expect("hex"));
                rest = &tail[2..];
            } else {
                out.push(first);
                rest = tail;
            }
        }
        out
    }

    fn arb_camera() -> impl Strategy<Value = Option<Camera>> {
        proptest::option::of(
            (any::<f64>(), any::<f64>(), any::<f64>())
                .prop_filter_map("finite", |(x, y, z)| Camera::new(x, y, z)),
        )
    }

    proptest! {
        #[test]
        fn round_trip_and_canonical_for_any_state(
            camera in arb_camera(),
            sel in proptest::option::of(any::<String>()),
            lens in proptest::option::of(any::<String>()),
            extra in proptest::collection::btree_map("[a-z][a-z0-9_-]{0,8}", any::<String>(), 0..4),
        ) {
            let mut s = MapUrlState::new();
            s.set_camera(camera);
            s.set_selection(sel);
            s.set_lens(lens);
            for (k, v) in &extra {
                // The regex can produce a registered name such as `cx`; insert_extra refuses
                // those by design, so the error is the expected outcome and is ignored here.
                let _ = s.insert_extra(k, v);
            }
            let h = s.encode();
            prop_assert_eq!(MapUrlState::decode(&h), s.clone());
            prop_assert_eq!(MapUrlState::decode(&h).encode(), h.clone());
            prop_assert_eq!(s.encode(), h);
        }

        #[test]
        fn round_trip_after_setting_a_camera_on_a_decoded_state(
            parts in proptest::collection::vec(
                ("(cx|cy|z|sel|lens|theme|%FF)", "(|1|-2\\.5|abc|inf|%FF)"),
                0..6,
            ),
            camera in arb_camera(),
        ) {
            let hash: Vec<String> = parts.iter().map(|(k, v)| format!("{k}={v}")).collect();
            let mut s = MapUrlState::decode(&hash.join("&"));
            prop_assert_eq!(MapUrlState::decode(&s.encode()), s.clone());
            s.set_camera(camera);
            prop_assert_eq!(MapUrlState::decode(&s.encode()), s);
        }

        #[test]
        fn unregistered_bytes_are_re_emitted_unchanged(value in proptest::collection::vec(any::<u8>(), 0..8)) {
            let hash = format!("ext={}", value.iter().map(|b| format!("%{b:02X}")).collect::<String>());
            let out = MapUrlState::decode(&hash).encode();
            prop_assert_eq!(unescaped_value(&out), value);
        }

        #[test]
        fn decode_never_panics_and_re_encodes_canonically(h in any::<String>()) {
            let once = MapUrlState::decode(&h).encode();
            prop_assert_eq!(MapUrlState::decode(&once).encode(), once);
        }
    }

    #[test]
    fn map_url_camera_getters_return_the_components() {
        let camera = Camera::new(1.5, -2.0, 4.0).expect("finite camera");
        assert_eq!(camera.cx(), 1.5);
        assert_eq!(camera.cy(), -2.0);
        assert_eq!(camera.z(), 4.0);
        assert!(Camera::new(f64::NAN, 0.0, 1.0).is_none());
    }
}
