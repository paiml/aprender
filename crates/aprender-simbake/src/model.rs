//! Base layer model (SIMBAKE-001 rev 6 §3) and the OPBD1 base digest (§8.2).
//!
//! Only the facts §8.2 hashes are modelled here. Provenance and location (asset
//! `root_id`/`rel_path`, recipes, loudness, `fcpxml_version_reason`) are carried by
//! the FCPXML writer but never enter the digest.

use std::collections::HashSet;
use std::fmt;

use crate::blob::sha256_hex;

/// `profile_version` written by this crate (SIMBAKE-001 D39: `1-draft` until freeze).
pub const PROFILE_VERSION: &str = "1-draft";

/// A refusal, named by the falsifier or rule it enforces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// Rule or falsifier id, e.g. `F-19` or `R14`.
    pub rule: &'static str,
    /// What was refused.
    pub detail: String,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule, self.detail)
    }
}

impl std::error::Error for Refusal {}

pub(crate) fn refuse<T>(rule: &'static str, detail: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal {
        rule,
        detail: detail.into(),
    })
}

/// Project kind (`org.paiml.project.kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectKind {
    Media,
    Sim,
}

impl ProjectKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Media => "media",
            Self::Sim => "sim",
        }
    }
}

/// Frame rate as a rational `num/den` (SIMBAKE-001 rev 8 makes fps a Rational).
/// The digest hashes `num` only, so `den` must be 1 (D9: integer fps); see `validate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    pub num: u32,
    pub den: u32,
}

/// One media asset: a sha256-identified blob at a root-relative location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub sha256: String,
    pub bytes: u64,
    pub root_id: String,
    pub rel_path: String,
}

/// Lane type: 0 = video, 1 = audio in the digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneKind {
    Video,
    Audio,
}

/// One clip on a lane. Times are in frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    /// sha256 (lowercase hex) of the referenced asset.
    pub asset_sha256: String,
    pub offset_frames: u64,
    pub in_frames: u64,
    pub duration_frames: u64,
    pub audio_enabled: bool,
    /// `(frame, dB)` volume keyframes, in written order.
    pub volume_kf: Vec<(u64, f64)>,
    pub fade_in_frames: u32,
    pub fade_out_frames: u32,
}

/// One lane. `role` is empty for video lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct Lane {
    pub kind: LaneKind,
    pub role: String,
    pub clips: Vec<Clip>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Marker {
    pub frame: u64,
    pub name: String,
    pub note: String,
}

/// Caption mode. S0R fixed `cited` (inline captions did not survive Resolve).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Captions {
    None,
    Cited { sha256: String },
    Inline { sha256: String },
}

/// The base layer `org.paiml.project` of one project.
#[derive(Debug, Clone, PartialEq)]
pub struct BaseProject {
    pub kind: ProjectKind,
    pub id: String,
    pub fps: Rational,
    pub frames: u64,
    pub assets: Vec<Asset>,
    pub lanes: Vec<Lane>,
    pub markers: Vec<Marker>,
    pub captions: Captions,
}

pub(crate) fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// True when `s` holds an absolute filesystem path or a `file:` URI anywhere in it
/// (F-16). A reference may start at the beginning of the value or after any character
/// that does not continue a word (see [`continues_word`]). So `profile:` and `and/or`
/// pass, `path:/home/x` and `x\u{a0}/home/x` do not, and `File: take 2` passes because
/// `file:` is a scheme only when a slash follows it. The root placeholder is exempt
/// only where the reader checks it exactly (the asset `src`).
pub(crate) fn has_absolute_ref(s: &str) -> bool {
    s.char_indices().any(|(i, _)| {
        let word_start = match s[..i].chars().next_back() {
            None => true,
            Some(prev) => !continues_word(prev),
        };
        word_start && !is_authority_slash(s, i) && starts_ref(&s[i..])
    })
}

/// A character that continues a word, so a reference cannot start right after it.
/// Alphanumerics are Unicode (`char::is_alphanumeric`), so `café/thé` and `漢/x` are
/// relative text. Whitespace such as U+00A0 or U+2028 is not alphanumeric and breaks.
fn continues_word(c: char) -> bool {
    c.is_alphanumeric() || ".-_/\\)]}+*%~#?&!".contains(c)
}

/// The first `/` of the `//` in a URL authority (`scheme://host`). It is not a path
/// start. A `///` after the colon is not an authority, so `https:///home/x` is refused.
fn is_authority_slash(s: &str, i: usize) -> bool {
    let b = s.as_bytes();
    i > 0
        && b[i] == b'/'
        && b[i - 1] == b':'
        && b.get(i + 1) == Some(&b'/')
        && b.get(i + 2) != Some(&b'/')
}

fn starts_ref(rest: &str) -> bool {
    let mut chars = rest.chars();
    let rooted = matches!(chars.next(), Some('/' | '\\'))
        && chars.next().is_some_and(|next| !next.is_whitespace());
    let b = rest.as_bytes();
    let drive = matches!(b, [d, b':', b'/' | b'\\', ..] if d.is_ascii_alphabetic());
    let file_uri = b.get(..5).is_some_and(|p| p.eq_ignore_ascii_case(b"file:"))
        && matches!(b.get(5), Some(b'/' | b'\\'));
    rooted || drive || file_uri
}

/// True for a character XML 1.0 allows (production `Char`).
pub(crate) fn xml_char(c: char) -> bool {
    matches!(
        c,
        '\u{9}' | '\u{A}' | '\u{D}' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}'
    )
}

/// Refuses text the writer cannot put in a file the reader accepts.
fn check_text(field: &str, s: &str) -> Result<(), Refusal> {
    if let Some(c) = s.chars().find(|c| !xml_char(*c)) {
        return refuse(
            "R12",
            format!(
                "{field} holds U+{:04X}, which XML 1.0 forbids",
                u32::from(c)
            ),
        );
    }
    if has_absolute_ref(s) {
        return refuse(
            "F-16",
            format!("{field} holds an absolute path or file: URI"),
        );
    }
    Ok(())
}

/// `..` and its percent-encoded spellings: a component that climbs out of the root.
fn is_parent_component(c: &str) -> bool {
    matches!(
        c.to_ascii_lowercase().as_str(),
        ".." | "%2e%2e" | "%2e." | ".%2e"
    )
}

/// `%` is refused outright: an encoded separator (`%2F`, `%5C`) decodes to a path
/// separator once the file URI is resolved, and component checks never see it. `#`
/// and `?` would start a fragment or query in the URI, so they are refused too.
fn check_root_id(root_id: &str) -> Result<(), Refusal> {
    if root_id.is_empty()
        || root_id.contains(['/', '\\', '\0', '%', '#', '?'])
        || is_parent_component(root_id)
    {
        return refuse(
            "F-16",
            format!("root_id {root_id:?} is not one plain component"),
        );
    }
    Ok(())
}

/// `rel_path` may hold real file names with `%`, `#`, `?` and spaces: the writer
/// percent-encodes them in the media `src` (see `fcpxml`). A `..` component, or its
/// encoded spelling, still climbs out of the root and is refused.
fn check_rel_path(rel_path: &str) -> Result<(), Refusal> {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.contains(['\\', '\0'])
        || rel_path.split('/').any(is_parent_component)
    {
        return refuse(
            "F-16",
            format!("rel_path {rel_path:?} is not root-relative"),
        );
    }
    Ok(())
}

impl BaseProject {
    /// Checks the rules the writer and the reader both enforce.
    ///
    /// # Errors
    /// Returns a [`Refusal`] naming the rule that the project breaks.
    pub fn validate(&self) -> Result<(), Refusal> {
        self.check_header()?;
        self.check_assets()?;
        self.check_text_fields()?;
        self.check_audio_roles()?;
        self.check_clips()
    }

    /// §3.3: every audio lane's role is `dialogue`, `music` or `effects`.
    fn check_audio_roles(&self) -> Result<(), Refusal> {
        for lane in self.lanes.iter().filter(|l| l.kind == LaneKind::Audio) {
            if !matches!(lane.role.as_str(), "dialogue" | "music" | "effects") {
                return refuse(
                    "R12",
                    format!(
                        "audio role {:?} is not dialogue, music or effects (SIMBAKE-001 §3.3)",
                        lane.role
                    ),
                );
            }
        }
        Ok(())
    }

    fn check_text_fields(&self) -> Result<(), Refusal> {
        check_text("id", &self.id)?;
        for a in &self.assets {
            check_text("root_id", &a.root_id)?;
            check_text("rel_path", &a.rel_path)?;
        }
        for lane in &self.lanes {
            check_text("lane role", &lane.role)?;
        }
        for m in &self.markers {
            check_text("marker name", &m.name)?;
            check_text("marker note", &m.note)?;
        }
        if let Captions::Cited { sha256 } | Captions::Inline { sha256 } = &self.captions {
            check_text("captions sha256", sha256)?;
        }
        Ok(())
    }

    fn check_header(&self) -> Result<(), Refusal> {
        if self.fps.num == 0 || self.fps.den == 0 {
            return refuse("R6", "fps must be a positive rational");
        }
        if self.fps.den != 1 {
            return refuse(
                "R12",
                "fps must be an integer: SIMBAKE-001 §8.2 gives no encoding for a non-integer rate",
            );
        }
        if self.kind == ProjectKind::Sim && self.lanes.iter().any(|l| l.kind == LaneKind::Audio) {
            return refuse("F-19", "a kind = sim project carries an audio lane (R14)");
        }
        Ok(())
    }

    fn check_assets(&self) -> Result<(), Refusal> {
        for a in &self.assets {
            if !is_sha256_hex(&a.sha256) {
                return refuse(
                    "R12",
                    format!("asset sha256 is not 64 lowercase hex: {}", a.sha256),
                );
            }
            check_root_id(&a.root_id)?;
            check_rel_path(&a.rel_path)?;
        }
        Ok(())
    }

    fn check_clips(&self) -> Result<(), Refusal> {
        let known: HashSet<&str> = self.assets.iter().map(|a| a.sha256.as_str()).collect();
        for clip in self.lanes.iter().flat_map(|l| &l.clips) {
            if !known.contains(clip.asset_sha256.as_str()) {
                return refuse(
                    "R12",
                    format!("clip refers to unknown asset {}", clip.asset_sha256),
                );
            }
            if clip.volume_kf.iter().any(|(_, db)| !db.is_finite()) {
                return refuse("R-write", "volume keyframe is not finite");
            }
        }
        Ok(())
    }

    /// OPBD1 base digest as lowercase hex (SIMBAKE-001 §8.2).
    ///
    /// The stream is built from the model alone, so two writers of the same
    /// facts agree. `fps` is hashed as the single `u32le(fps)` that §8.2 gives;
    /// [`BaseProject::validate`] refuses any rate whose denominator is not 1.
    pub fn base_digest(&self) -> String {
        sha256_hex(&self.digest_stream())
    }

    fn digest_stream(&self) -> Vec<u8> {
        let mut s = Stream::default();
        s.raw(b"OPBD1\0");
        s.str(PROFILE_VERSION);
        s.str(self.kind.as_str());
        s.u32(self.fps.num);
        s.u64(self.frames);

        let mut assets: Vec<&Asset> = self.assets.iter().collect();
        assets.sort_by(|a, b| a.sha256.cmp(&b.sha256));
        s.count(assets.len());
        for a in assets {
            s.str(&a.sha256);
            s.u64(a.bytes);
        }

        // Video lanes first, then audio lanes; written order within each kind.
        let mut lanes: Vec<&Lane> = self.lanes.iter().collect();
        lanes.sort_by_key(|l| l.kind != LaneKind::Video);
        s.count(lanes.len());
        for lane in lanes {
            s.u8(u8::from(lane.kind == LaneKind::Audio));
            s.str(&lane.role);
            s.count(lane.clips.len());
            let mut clips: Vec<&Clip> = lane.clips.iter().collect();
            clips.sort_by_key(|c| c.offset_frames);
            for c in clips {
                s.str(&c.asset_sha256);
                s.u64(c.offset_frames);
                s.u64(c.in_frames);
                s.u64(c.duration_frames);
                s.u8(u8::from(c.audio_enabled));
                s.count(c.volume_kf.len());
                for (frame, db) in &c.volume_kf {
                    s.u64(*frame);
                    s.raw(&db.to_le_bytes());
                }
                s.u32(c.fade_in_frames);
                s.u32(c.fade_out_frames);
            }
        }

        let mut markers: Vec<&Marker> = self.markers.iter().collect();
        markers.sort_by(|a, b| (a.frame, &a.name).cmp(&(b.frame, &b.name)));
        s.count(markers.len());
        for m in markers {
            s.u64(m.frame);
            s.str(&m.name);
            s.str(&m.note);
        }

        match &self.captions {
            Captions::None => s.u8(0),
            Captions::Cited { sha256 } => {
                s.u8(1);
                s.str(sha256);
            }
            Captions::Inline { sha256 } => {
                s.u8(2);
                s.str(sha256);
            }
        }
        s.buf
    }
}

#[derive(Default)]
struct Stream {
    buf: Vec<u8>,
}

impl Stream {
    fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn count(&mut self, n: usize) {
        self.u32(u32::try_from(n).expect("digest count fits in u32"));
    }
    fn str(&mut self, s: &str) {
        self.count(s.len());
        self.raw(s.as_bytes());
    }
}
