//! Animated GIF encoder.
//!
//! A GIF89a writer with no dependency. The same frames and `fps` give the same bytes: the
//! palette is sorted, and nothing reads a clock, a thread count or a random source.
//!
//! The writer is lossless or it refuses. A frame with more than 256 colours is an error, never
//! a silent re-colouring.

use crate::error::{Error, Result};
use crate::framebuffer::Framebuffer;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The most colours one GIF colour table can hold.
const MAX_COLORS: usize = 256;

/// The fastest accepted rate. Above it a frame lasts under 2 hundredths of a second, which
/// browsers slow down to 10.
const MAX_FPS: u32 = 50;

/// One past the largest LZW code, which is 12 bits wide.
const LZW_LIMIT: u16 = 4096;

/// Encodes framebuffers as an animated GIF that repeats for ever.
pub struct GifEncoder;

impl GifEncoder {
    /// Encode `frames`, in order, at `fps` frames per second.
    ///
    /// GIF stores delays in whole hundredths of a second. Frame `i` starts at `i * 100 / fps`
    /// rounded to the nearest hundredth, so at 30 fps the delays are 3, 4, 3, 3, 4, 3, ... and
    /// the error never adds up.
    ///
    /// # Errors
    ///
    /// - [`Error::GifNoFrames`]: `frames` is empty.
    /// - [`Error::GifFps`]: `fps` is not in `1..=50`.
    /// - [`Error::GifOversize`]: a side is longer than 65535 pixels.
    /// - [`Error::GifSizeMismatch`]: a frame differs in size from the first.
    /// - [`Error::GifNotOpaque`]: a pixel's alpha is not 255.
    /// - [`Error::GifTooManyColors`]: a frame has more than 256 colours.
    pub fn to_bytes(frames: &[Framebuffer], fps: u32) -> Result<Vec<u8>> {
        let first = frames.first().ok_or(Error::GifNoFrames)?;
        if fps == 0 || fps > MAX_FPS {
            return Err(Error::GifFps { fps });
        }
        let (width, height) = (first.width(), first.height());
        let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
            return Err(Error::GifOversize { width, height });
        };

        let mut out = b"GIF89a".to_vec();
        out.extend(w.to_le_bytes());
        out.extend(h.to_le_bytes());
        // No global colour table, background colour 0, no aspect ratio.
        out.extend([0x70, 0, 0]);
        // Repeat for ever.
        out.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00");

        for (index, frame) in frames.iter().enumerate() {
            if (frame.width(), frame.height()) != (width, height) {
                return Err(Error::GifSizeMismatch {
                    frame: index,
                    expected: (width, height),
                    actual: (frame.width(), frame.height()),
                });
            }
            let (palette, indices) = index_colors(index, &frame.to_compact_pixels())?;
            // A table holds 2^bits colours. LZW needs at least 2 bits.
            let bits = (2..8u8).find(|b| palette.len() <= 1usize << b).unwrap_or(8);

            let delay = start(index as u64 + 1, fps) - start(index as u64, fps);
            // Graphic control: leave the frame in place, no transparent colour.
            out.extend([0x21, 0xF9, 4, 0x04]);
            out.extend((delay as u16).to_le_bytes());
            out.extend([0, 0]);
            // Image descriptor: at 0,0, full size, with its own colour table.
            out.extend([0x2C, 0, 0, 0, 0]);
            out.extend(w.to_le_bytes());
            out.extend(h.to_le_bytes());
            out.push(0x80 | (bits - 1));
            let table_end = out.len() + (3 << bits);
            out.extend(palette.iter().flatten());
            out.resize(table_end, 0);

            out.push(bits);
            for block in lzw(&indices, bits).chunks(255) {
                out.push(block.len() as u8);
                out.extend(block);
            }
            out.push(0);
        }
        out.push(0x3B);
        Ok(out)
    }

    /// Encode `frames` and write them to `path`. Refused frames write no file.
    ///
    /// # Errors
    ///
    /// Those of [`GifEncoder::to_bytes`], and [`Error::Io`] if the file cannot be written.
    pub fn write_to_file<P: AsRef<Path>>(frames: &[Framebuffer], fps: u32, path: P) -> Result<()> {
        let bytes = Self::to_bytes(frames, fps)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

/// When frame `index` starts, in hundredths of a second.
fn start(index: u64, fps: u32) -> u64 {
    let fps = u64::from(fps);
    (index * 100 + fps / 2) / fps
}

/// Split RGBA `pixels` into a sorted palette and one palette index per pixel.
fn index_colors(frame: usize, pixels: &[u8]) -> Result<(Vec<[u8; 3]>, Vec<u8>)> {
    if pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
        return Err(Error::GifNotOpaque { frame });
    }
    let colors: BTreeSet<[u8; 3]> =
        pixels.as_chunks::<4>().0.iter().map(|p| [p[0], p[1], p[2]]).collect();
    if colors.len() > MAX_COLORS {
        return Err(Error::GifTooManyColors { frame, colors: colors.len() });
    }
    let palette: Vec<[u8; 3]> = colors.into_iter().collect();
    let lookup: HashMap<[u8; 3], u8> =
        palette.iter().enumerate().map(|(i, c)| (*c, i as u8)).collect();
    let indices = pixels.as_chunks::<4>().0.iter().map(|p| lookup[&[p[0], p[1], p[2]]]).collect();
    Ok((palette, indices))
}

/// LZW codes packed into bytes, lowest bit first.
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    pending: u32,
    used: u32,
}

impl BitWriter {
    fn push(&mut self, code: u16, width: u32) {
        self.pending |= u32::from(code) << self.used;
        self.used += width;
        while self.used >= 8 {
            self.out.push(self.pending as u8);
            self.pending >>= 8;
            self.used -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.out.push(self.pending as u8);
        }
        self.out
    }
}

/// Compress palette `indices`, each below `2^bits`, with GIF's variable-width LZW.
fn lzw(indices: &[u8], bits: u8) -> Vec<u8> {
    let clear = 1u16 << bits;
    let end = clear + 1;
    let first_width = u32::from(bits) + 1;

    let mut writer = BitWriter::default();
    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let (mut next, mut width) = (end + 1, first_width);
    writer.push(clear, width);

    let mut rest = indices.iter().copied();
    if let Some(first) = rest.next() {
        let mut prefix = u16::from(first);
        for index in rest {
            if let Some(&code) = table.get(&(prefix, index)) {
                prefix = code;
                continue;
            }
            writer.push(prefix, width);
            if next == LZW_LIMIT {
                writer.push(clear, width);
                table.clear();
                (next, width) = (end + 1, first_width);
            } else {
                table.insert((prefix, index), next);
                width += u32::from(u32::from(next) == 1 << width);
                next += 1;
            }
            prefix = u16::from(index);
        }
        writer.push(prefix, width);
        // The decoder adds one more entry after this code, which can widen the next.
        width += u32::from(next < LZW_LIMIT && u32::from(next) == 1 << width);
    }
    writer.push(end, width);
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Rgba;

    /// A frame whose pixel `i`, in reading order, is `color(i)`.
    fn frame(width: u32, height: u32, color: impl Fn(u32) -> [u8; 3]) -> Framebuffer {
        let mut fb = Framebuffer::new(width, height).expect("framebuffer");
        for y in 0..height {
            let row = fb.row_mut(y).expect("row");
            for (x, pixel) in (0..width).zip(row.chunks_exact_mut(4)) {
                let [r, g, b] = color(y * width + x);
                pixel.copy_from_slice(&[r, g, b, 255]);
            }
        }
        fb
    }

    fn solid(width: u32, height: u32) -> Framebuffer {
        frame(width, height, |_| [1, 2, 3])
    }

    /// Pixels with no pattern, over `colors` grey levels, always the same for one `seed`.
    fn noise(width: u32, height: u32, colors: u32, seed: u32) -> Framebuffer {
        frame(width, height, |i| {
            let mut x = i.wrapping_add(seed).wrapping_mul(0x9E37_79B9);
            x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
            [((x >> 13) % colors) as u8; 3]
        })
    }

    struct Decoded {
        width: u16,
        height: u16,
        repeat: ::gif::Repeat,
        delays: Vec<u16>,
        frames: Vec<Vec<u8>>,
    }

    /// Decode with the `gif` crate, which shares no code with this writer.
    fn decode(bytes: &[u8]) -> Decoded {
        let mut options = ::gif::DecodeOptions::new();
        options.set_color_output(::gif::ColorOutput::RGBA);
        // This check skips any block after the last pixel's, so it cries wolf when the end code
        // falls in a later block. A file under 300 bytes has one block of pixels per frame.
        options.check_lzw_end_code(bytes.len() < 300);
        options.check_frame_consistency(true);
        let mut decoder = options.read_info(bytes).expect("gif header");
        let (width, height) = (decoder.width(), decoder.height());
        let (mut delays, mut frames) = (Vec::new(), Vec::new());
        while let Some(f) = decoder.read_next_frame().expect("gif frame") {
            assert_eq!((f.left, f.top, f.width, f.height), (0, 0, width, height));
            delays.push(f.delay);
            frames.push(f.buffer.to_vec());
        }
        Decoded { width, height, repeat: decoder.repeat(), delays, frames }
    }

    /// Encode, decode, and check the frame count, the size and every pixel.
    fn assert_round_trip(frames: &[Framebuffer]) {
        let decoded = decode(&GifEncoder::to_bytes(frames, 10).expect("encode"));
        assert_eq!(
            (u32::from(decoded.width), u32::from(decoded.height)),
            (frames[0].width(), frames[0].height())
        );
        assert_eq!(decoded.frames.len(), frames.len());
        for (i, (got, sent)) in decoded.frames.iter().zip(frames).enumerate() {
            assert!(*got == sent.to_compact_pixels(), "frame {i} changed");
        }
    }

    #[test]
    fn frames_round_trip_in_order() {
        // A 5-pixel row is padded in the framebuffer, so this also covers the stride.
        let frames = [noise(5, 7, 2, 1), noise(5, 7, 3, 2), solid(5, 7), noise(5, 7, 30, 3)];
        assert_round_trip(&frames);
    }

    #[test]
    fn every_colour_count_round_trips() {
        for colors in 1..=256 {
            assert_round_trip(&[frame(32, 32, |i| [(i % colors) as u8; 3])]);
        }
    }

    #[test]
    fn every_pixel_count_round_trips() {
        // The code width changes at a different pixel for each length, including the last.
        for width in 1..=700 {
            assert_round_trip(&[noise(width, 1, 4, 9)]);
            assert_round_trip(&[noise(width, 1, 256, 9)]);
        }
    }

    #[test]
    fn a_full_code_table_round_trips() {
        // 90,000 patternless pixels fill the 4096-code table many times over.
        assert_round_trip(&[noise(300, 300, 256, 4), noise(300, 300, 5, 5)]);
        // One colour: the longest runs.
        assert_round_trip(&[solid(300, 300)]);
    }

    #[test]
    fn the_same_frames_give_the_same_bytes() {
        let frames = [noise(40, 30, 200, 1), noise(40, 30, 7, 2)];
        let first = GifEncoder::to_bytes(&frames, 12).expect("encode");
        for _ in 0..5 {
            assert_eq!(first, GifEncoder::to_bytes(&frames, 12).expect("encode"));
        }
    }

    #[test]
    fn a_small_file_is_these_exact_bytes() {
        // Two pixels, black then white. Worked out by hand from the GIF89a specification: the
        // codes are clear(4), 0, 1, end(5), each 3 bits wide.
        let fb = frame(2, 1, |i| [if i == 0 { 0 } else { 255 }; 3]);
        let mut want = b"GIF89a\x02\x00\x01\x00\x70\x00\x00".to_vec();
        want.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00");
        want.extend(b"\x21\xF9\x04\x04\x0A\x00\x00\x00");
        want.extend(b"\x2C\x00\x00\x00\x00\x02\x00\x01\x00\x81");
        want.extend(b"\x00\x00\x00\xFF\xFF\xFF\x00\x00\x00\x00\x00\x00");
        want.extend(b"\x02\x02\x44\x0A\x00\x3B");
        assert_eq!(GifEncoder::to_bytes(&[fb], 10).expect("encode"), want);
    }

    #[test]
    fn delays_follow_fps_without_drift_and_the_file_repeats() {
        let frames = vec![solid(2, 2); 30];
        for (fps, first) in [(10, vec![10, 10, 10]), (30, vec![3, 4, 3]), (50, vec![2, 2, 2])] {
            let decoded = decode(&GifEncoder::to_bytes(&frames, fps).expect("encode"));
            assert_eq!(decoded.delays[..3], first, "fps {fps}");
            let total: u32 = decoded.delays.iter().map(|d| u32::from(*d)).sum();
            assert_eq!(total, 3000 / fps, "fps {fps}");
            assert_eq!(decoded.repeat, ::gif::Repeat::Infinite);
        }
    }

    #[test]
    fn no_frames_is_refused() {
        let err = GifEncoder::to_bytes(&[], 10).expect_err("refused");
        assert!(matches!(err, Error::GifNoFrames), "{err}");
    }

    #[test]
    fn an_unsupported_fps_is_refused() {
        for bad in [0, 51, u32::MAX] {
            let err = GifEncoder::to_bytes(&[solid(2, 2)], bad).expect_err("refused");
            assert!(matches!(err, Error::GifFps { fps } if fps == bad), "{err}");
        }
        assert!(GifEncoder::to_bytes(&[solid(2, 2)], 1).is_ok());
        assert!(GifEncoder::to_bytes(&[solid(2, 2)], 50).is_ok());
    }

    #[test]
    fn a_frame_of_another_size_is_refused() {
        for other in [solid(3, 2), solid(2, 3)] {
            let size = (other.width(), other.height());
            let err =
                GifEncoder::to_bytes(&[solid(2, 2), solid(2, 2), other], 10).expect_err("refused");
            assert!(
                matches!(err, Error::GifSizeMismatch { frame: 2, expected: (2, 2), actual }
                    if actual == size),
                "{err}"
            );
        }
    }

    #[test]
    fn a_side_over_65535_is_refused() {
        for big in [solid(65_536, 1), solid(1, 65_536)] {
            let size = (big.width(), big.height());
            let err = GifEncoder::to_bytes(&[big], 10).expect_err("refused");
            assert!(
                matches!(err, Error::GifOversize { width, height } if (width, height) == size),
                "{err}"
            );
        }
        assert_round_trip(&[solid(65_535, 1)]);
    }

    #[test]
    fn a_257th_colour_is_refused_and_the_256th_is_not() {
        let colors = |n: u32| frame(257, 1, move |i| [(i % n) as u8, ((i % n) >> 8) as u8, 0]);
        assert_round_trip(&[colors(256)]);
        let err = GifEncoder::to_bytes(&[colors(1), colors(257)], 10).expect_err("refused");
        assert!(matches!(err, Error::GifTooManyColors { frame: 1, colors: 257 }), "{err}");
    }

    #[test]
    fn a_pixel_that_is_not_opaque_is_refused() {
        let mut bad = solid(3, 3);
        bad.fill_rect(2, 2, 1, 1, Rgba::new(1, 2, 3, 254));
        let err = GifEncoder::to_bytes(&[solid(3, 3), bad], 10).expect_err("refused");
        assert!(matches!(err, Error::GifNotOpaque { frame: 1 }), "{err}");
    }

    #[test]
    fn a_file_is_written_or_nothing_is() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("out.gif");
        assert!(GifEncoder::write_to_file(&[], 10, &path).is_err());
        assert!(!path.exists());
        let frames = [solid(4, 4)];
        GifEncoder::write_to_file(&frames, 10, &path).expect("write");
        let written = std::fs::read(&path).expect("read");
        assert_eq!(written, GifEncoder::to_bytes(&frames, 10).expect("encode"));
    }
}
