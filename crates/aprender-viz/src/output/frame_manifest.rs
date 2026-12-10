//! The manifest of an ordered set of animation frames.

use crate::error::{Error, Result};
use crate::manifest::digest_bytes;

/// The frames of an animation, by hash and in order, with what they were made from.
///
/// Changing, dropping, adding or reordering a frame, or changing `fps`, the seed or the source,
/// changes [`FrameManifest::hash`]. [`crate::manifest::Manifest`] cannot serve here: it sorts
/// its entries, so it does not see a reordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameManifest {
    fps: u32,
    seed: u64,
    source: String,
    frames: Vec<String>,
}

impl FrameManifest {
    /// Record `frames`, the encoded bytes of each frame (PNG or SVG) in order.
    ///
    /// `source` is the SHA-256, in lowercase hex, of the output the frames were rendered from.
    ///
    /// # Errors
    ///
    /// - [`Error::FrameManifestEmpty`]: `frames` is empty.
    /// - [`Error::FrameManifestFps`]: `fps` is 0.
    /// - [`Error::FrameManifestSource`]: `source` is not 64 lowercase hex digits.
    pub fn new<F: AsRef<[u8]>>(frames: &[F], fps: u32, source: &str, seed: u64) -> Result<Self> {
        if frames.is_empty() {
            return Err(Error::FrameManifestEmpty);
        }
        if fps == 0 {
            return Err(Error::FrameManifestFps);
        }
        let is_hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if source.len() != 64 || !source.bytes().all(is_hex) {
            return Err(Error::FrameManifestSource { actual: source.to_string() });
        }
        Ok(Self { fps, seed, source: source.to_string(), frames: hashes(frames) })
    }

    /// The manifest as text: the same manifest always gives the same bytes.
    #[must_use]
    pub fn canonical(&self) -> String {
        let mut out = format!(
            "frame-manifest 1\nfps {}\nseed {}\nsource {}\nframes {}\n",
            self.fps,
            self.seed,
            self.source,
            self.frames.len()
        );
        for (i, hash) in self.frames.iter().enumerate() {
            out.push_str(&format!("{i} {hash}\n"));
        }
        out
    }

    /// The SHA-256 of [`FrameManifest::canonical`], in lowercase hex.
    #[must_use]
    pub fn hash(&self) -> String {
        digest_bytes(self.canonical().as_bytes())
    }

    /// Check that `frames` are the recorded frames, all of them and in order.
    ///
    /// # Errors
    ///
    /// - [`Error::FrameManifestCount`]: there are more or fewer frames than recorded.
    /// - [`Error::FrameManifestChanged`]: a frame is not the one recorded at its place, because
    ///   it was altered or moved. Names the first such frame.
    pub fn verify<F: AsRef<[u8]>>(&self, frames: &[F]) -> Result<()> {
        if frames.len() != self.frames.len() {
            return Err(Error::FrameManifestCount {
                expected: self.frames.len(),
                actual: frames.len(),
            });
        }
        let actual = hashes(frames);
        match (0..actual.len()).find(|&i| actual[i] != self.frames[i]) {
            None => Ok(()),
            Some(frame) => Err(Error::FrameManifestChanged {
                frame,
                expected: self.frames[frame].clone(),
                actual: actual[frame].clone(),
            }),
        }
    }
}

fn hashes<F: AsRef<[u8]>>(frames: &[F]) -> Vec<String> {
    frames.iter().map(|f| digest_bytes(f.as_ref())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAMES: [&[u8]; 3] = [b"abc", b"two", b"three"];
    /// SHA-256 of "abc", the value published in FIPS 180-2.
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn manifest(frames: &[&[u8]]) -> FrameManifest {
        FrameManifest::new(frames, 12, ABC, 7).expect("manifest")
    }

    #[test]
    fn the_text_holds_every_field_and_the_frames_in_order() {
        let want = format!(
            "frame-manifest 1\nfps 12\nseed 7\nsource {ABC}\nframes 3\n0 {ABC}\n1 {}\n2 {}\n",
            digest_bytes(b"two"),
            digest_bytes(b"three")
        );
        let m = manifest(&FRAMES);
        assert_eq!(m.canonical(), want);
        assert_eq!(m.hash(), digest_bytes(want.as_bytes()));
        m.verify(&FRAMES).expect("unchanged frames pass");
    }

    #[test]
    fn a_reordered_frame_is_refused_and_changes_the_hash() {
        let swapped: [&[u8]; 3] = [b"abc", b"three", b"two"];
        let m = manifest(&FRAMES);
        let err = m.verify(&swapped).expect_err("refused");
        assert!(
            matches!(&err, Error::FrameManifestChanged { frame: 1, expected, actual }
                if *expected == digest_bytes(b"two") && *actual == digest_bytes(b"three")),
            "{err}"
        );
        assert_ne!(m.hash(), manifest(&swapped).hash());
    }

    #[test]
    fn an_altered_frame_is_refused_and_changes_the_hash() {
        let altered: [&[u8]; 3] = [b"abc", b"two", b"threE"];
        let m = manifest(&FRAMES);
        let err = m.verify(&altered).expect_err("refused");
        assert!(matches!(err, Error::FrameManifestChanged { frame: 2, .. }), "{err}");
        assert_ne!(m.hash(), manifest(&altered).hash());
    }

    #[test]
    fn a_dropped_or_added_frame_is_refused_and_changes_the_hash() {
        let added: [&[u8]; 4] = [b"abc", b"two", b"three", b"four"];
        let m = manifest(&FRAMES);
        for (frames, count) in [(&FRAMES[..2], 2), (&added[..], 4)] {
            let err = m.verify(frames).expect_err("refused");
            assert!(
                matches!(err, Error::FrameManifestCount { expected: 3, actual } if actual == count),
                "{err}"
            );
            assert_ne!(m.hash(), manifest(frames).hash());
        }
    }

    #[test]
    fn fps_seed_and_source_each_change_the_hash() {
        let hash = |fps, source: &str, seed| {
            FrameManifest::new(&FRAMES, fps, source, seed).expect("manifest").hash()
        };
        let base = hash(12, ABC, 7);
        assert_eq!(base, hash(12, ABC, 7));
        assert_ne!(base, hash(13, ABC, 7));
        assert_ne!(base, hash(12, ABC, 8));
        assert_ne!(base, hash(12, &digest_bytes(b"other"), 7));
    }

    #[test]
    fn no_frames_and_no_fps_are_refused() {
        let none: [&[u8]; 0] = [];
        let err = FrameManifest::new(&none, 12, ABC, 7).expect_err("refused");
        assert!(matches!(err, Error::FrameManifestEmpty), "{err}");
        let err = FrameManifest::new(&FRAMES, 0, ABC, 7).expect_err("refused");
        assert!(matches!(err, Error::FrameManifestFps), "{err}");
    }

    #[test]
    fn a_source_that_is_not_a_sha256_is_refused() {
        let upper = ABC.to_uppercase();
        let long = format!("{ABC}0");
        let newline = format!("{}\n", &ABC[..63]);
        for bad in ["", &ABC[..63], &long, &upper, &newline] {
            let err = FrameManifest::new(&FRAMES, 12, bad, 7).expect_err("refused");
            assert!(
                matches!(&err, Error::FrameManifestSource { actual } if actual == bad),
                "{err}"
            );
        }
    }
}
