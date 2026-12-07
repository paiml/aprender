//! Compact deterministic binary `.termtape` codec (`MAGIC = b"TRMT\x01"`).
//!
//! Zero-`serde`, zero-`core::fmt`, zero-panic fail-closed decoder.

/// Exact 5-byte `.termtape` v1 magic header.
pub const MAGIC: [u8; 5] = *b"TRMT\x01";

/// Fixed binary header length in bytes:
/// `5 (magic) + 1 (cols) + 1 (rows) + 2 (loop_pause_ms) + 32 (sha256) + 2 (frame_count)`.
pub const HEADER_LEN: usize = 43;

/// Frame operation tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameOp {
    /// Interactive prompt line (typed char-by-char when `typing_ms_per_char > 0`).
    Prompt = 0,
    /// Output line appended immediately or typed.
    Line = 1,
    /// Clear screen and reset cursor to `(0, 0)`.
    Clear = 2,
}

impl FrameOp {
    /// Decode a `u8` tag into a [`FrameOp`].
    pub const fn from_u8(v: u8) -> Result<Self, TapeError> {
        match v {
            0 => Ok(Self::Prompt),
            1 => Ok(Self::Line),
            2 => Ok(Self::Clear),
            _ => Err(TapeError::InvalidOp),
        }
    }
}

/// ANSI color / semantic style tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Style {
    Default = 0,
    Info = 1,
    Ok = 2,
    Warn = 3,
    Err = 4,
    Accent = 5,
    Dim = 6,
}

impl Style {
    /// Decode a `u8` tag into a [`Style`].
    pub const fn from_u8(v: u8) -> Result<Self, TapeError> {
        match v {
            0 => Ok(Self::Default),
            1 => Ok(Self::Info),
            2 => Ok(Self::Ok),
            3 => Ok(Self::Warn),
            4 => Ok(Self::Err),
            5 => Ok(Self::Accent),
            6 => Ok(Self::Dim),
            _ => Err(TapeError::InvalidStyle),
        }
    }

    /// Zero-allocation index into the 7-entry color LUT.
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// A single timed event in a `.termtape` recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapeFrame {
    /// Activation timestamp in milliseconds from loop start.
    pub at_ms: u32,
    /// Frame operation (`Prompt`, `Line`, or `Clear`).
    pub op: FrameOp,
    /// Semantic color style.
    pub style: Style,
    /// Per-character typing cadence in milliseconds (`0` = instant).
    pub typing_ms_per_char: u16,
    /// UTF-8 line payload (empty for `Clear`).
    pub text: String,
}

/// Complete decoded `.termtape` payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermTape {
    /// Terminal width in character columns (`>= 1`).
    pub cols: u8,
    /// Terminal height in character rows (`>= 1`).
    pub rows: u8,
    /// Dwell time in milliseconds after the final frame before looping.
    pub loop_pause_ms: u16,
    /// SHA-256 digest of the canonical source transcript.
    pub transcript_sha256: [u8; 32],
    /// Ordered frames.
    pub frames: Vec<TapeFrame>,
}

/// Fail-closed `.termtape` codec error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapeError {
    InvalidMagic,
    InvalidDimensions,
    Truncated,
    InvalidOp,
    InvalidStyle,
    InvalidUtf8,
    TrailingBytes,
    TooManyFrames,
    FrameTextTooLong,
}

/// Encode a [`TermTape`] into its canonical binary `.termtape` representation.
pub fn encode_tape(tape: &TermTape) -> Result<Vec<u8>, TapeError> {
    if tape.cols == 0 || tape.rows == 0 {
        return Err(TapeError::InvalidDimensions);
    }
    let frame_count = u16::try_from(tape.frames.len()).map_err(|_| TapeError::TooManyFrames)?;
    let mut out = Vec::with_capacity(HEADER_LEN + tape.frames.len() * 24);
    out.extend_from_slice(&MAGIC);
    out.push(tape.cols);
    out.push(tape.rows);
    out.extend_from_slice(&tape.loop_pause_ms.to_le_bytes());
    out.extend_from_slice(&tape.transcript_sha256);
    out.extend_from_slice(&frame_count.to_le_bytes());
    for frame in &tape.frames {
        let text_bytes = frame.text.as_bytes();
        let text_len = u16::try_from(text_bytes.len()).map_err(|_| TapeError::FrameTextTooLong)?;
        out.extend_from_slice(&frame.at_ms.to_le_bytes());
        out.push(frame.op as u8);
        out.push(frame.style as u8);
        out.extend_from_slice(&frame.typing_ms_per_char.to_le_bytes());
        out.extend_from_slice(&text_len.to_le_bytes());
        out.extend_from_slice(text_bytes);
    }
    Ok(out)
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], TapeError> {
    let end = pos.checked_add(n).ok_or(TapeError::Truncated)?;
    let slice = buf.get(*pos..end).ok_or(TapeError::Truncated)?;
    *pos = end;
    Ok(slice)
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Result<u8, TapeError> {
    Ok(read_bytes(buf, pos, 1)?[0])
}

fn read_u16_le(buf: &[u8], pos: &mut usize) -> Result<u16, TapeError> {
    let b = read_bytes(buf, pos, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, TapeError> {
    let b = read_bytes(buf, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn decode_frame(buf: &[u8], pos: &mut usize) -> Result<TapeFrame, TapeError> {
    let at_ms = read_u32_le(buf, pos)?;
    let op = FrameOp::from_u8(read_u8(buf, pos)?)?;
    let style = Style::from_u8(read_u8(buf, pos)?)?;
    let typing_ms_per_char = read_u16_le(buf, pos)?;
    let text_len = usize::from(read_u16_le(buf, pos)?);
    let raw_text = read_bytes(buf, pos, text_len)?;
    let text = core::str::from_utf8(raw_text)
        .map_err(|_| TapeError::InvalidUtf8)?
        .to_string();
    Ok(TapeFrame {
        at_ms,
        op,
        style,
        typing_ms_per_char,
        text,
    })
}

/// Fail-closed, zero-panic binary `.termtape` decoder.
pub fn decode_tape(buf: &[u8]) -> Result<TermTape, TapeError> {
    if buf.len() < HEADER_LEN {
        return Err(TapeError::Truncated);
    }
    let mut pos = 0usize;
    if read_bytes(buf, &mut pos, 5)? != MAGIC {
        return Err(TapeError::InvalidMagic);
    }
    let cols = read_u8(buf, &mut pos)?;
    let rows = read_u8(buf, &mut pos)?;
    if cols == 0 || rows == 0 {
        return Err(TapeError::InvalidDimensions);
    }
    let loop_pause_ms = read_u16_le(buf, &mut pos)?;
    let mut transcript_sha256 = [0u8; 32];
    transcript_sha256.copy_from_slice(read_bytes(buf, &mut pos, 32)?);
    let frame_count = usize::from(read_u16_le(buf, &mut pos)?);
    let mut frames = Vec::with_capacity(frame_count.min(256));
    for _ in 0..frame_count {
        frames.push(decode_frame(buf, &mut pos)?);
    }
    if pos != buf.len() {
        return Err(TapeError::TrailingBytes);
    }
    Ok(TermTape {
        cols,
        rows,
        loop_pause_ms,
        transcript_sha256,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tape() -> TermTape {
        TermTape {
            cols: 80,
            rows: 22,
            loop_pause_ms: 1500,
            transcript_sha256: [0xab; 32],
            frames: vec![
                TapeFrame {
                    at_ms: 0,
                    op: FrameOp::Prompt,
                    style: Style::Accent,
                    typing_ms_per_char: 25,
                    text: "$ apr check model.apr".to_string(),
                },
                TapeFrame {
                    at_ms: 700,
                    op: FrameOp::Line,
                    style: Style::Ok,
                    typing_ms_per_char: 0,
                    text: "PASS: sha256 verified".to_string(),
                },
                TapeFrame {
                    at_ms: 1400,
                    op: FrameOp::Clear,
                    style: Style::Default,
                    typing_ms_per_char: 0,
                    text: String::new(),
                },
            ],
        }
    }

    #[test]
    fn roundtrip_and_all_tags() {
        for (i, s) in [
            Style::Default,
            Style::Info,
            Style::Ok,
            Style::Warn,
            Style::Err,
            Style::Accent,
            Style::Dim,
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(Style::from_u8(i as u8), Ok(*s));
            assert_eq!(s.as_index(), i);
        }
        assert_eq!(Style::from_u8(7), Err(TapeError::InvalidStyle));
        assert_eq!(FrameOp::from_u8(3), Err(TapeError::InvalidOp));

        let tape = sample_tape();
        let bytes = encode_tape(&tape).expect("encode valid tape");
        let decoded = decode_tape(&bytes).expect("decode valid tape");
        assert_eq!(decoded, tape);
    }

    #[test]
    fn rejects_invalid_inputs_fail_closed() {
        let mut bad_dims = sample_tape();
        bad_dims.cols = 0;
        assert_eq!(encode_tape(&bad_dims), Err(TapeError::InvalidDimensions));
        bad_dims.cols = 80;
        bad_dims.rows = 0;
        assert_eq!(encode_tape(&bad_dims), Err(TapeError::InvalidDimensions));

        let mut long_text = sample_tape();
        long_text.frames[0].text = "x".repeat(usize::from(u16::MAX) + 1);
        assert_eq!(encode_tape(&long_text), Err(TapeError::FrameTextTooLong));

        let valid = encode_tape(&sample_tape()).expect("encode");
        for cut in 0..valid.len() {
            assert_eq!(decode_tape(&valid[..cut]), Err(TapeError::Truncated));
        }

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(decode_tape(&bad_magic), Err(TapeError::InvalidMagic));

        let mut zero_cols = valid.clone();
        zero_cols[5] = 0;
        assert_eq!(decode_tape(&zero_cols), Err(TapeError::InvalidDimensions));

        let mut zero_rows = valid.clone();
        zero_rows[6] = 0;
        assert_eq!(decode_tape(&zero_rows), Err(TapeError::InvalidDimensions));

        let mut bad_op = valid.clone();
        bad_op[HEADER_LEN + 4] = 99;
        assert_eq!(decode_tape(&bad_op), Err(TapeError::InvalidOp));

        let mut bad_style = valid.clone();
        bad_style[HEADER_LEN + 5] = 99;
        assert_eq!(decode_tape(&bad_style), Err(TapeError::InvalidStyle));

        let mut bad_utf8 = valid.clone();
        bad_utf8[HEADER_LEN + 10] = 0xff;
        assert_eq!(decode_tape(&bad_utf8), Err(TapeError::InvalidUtf8));

        let mut trailing = valid.clone();
        trailing.push(0);
        assert_eq!(decode_tape(&trailing), Err(TapeError::TrailingBytes));
    }

    #[test]
    fn rejects_too_many_frames() {
        let tape = TermTape {
            cols: 40,
            rows: 12,
            loop_pause_ms: 0,
            transcript_sha256: [0; 32],
            frames: vec![
                TapeFrame {
                    at_ms: 0,
                    op: FrameOp::Clear,
                    style: Style::Default,
                    typing_ms_per_char: 0,
                    text: String::new(),
                };
                usize::from(u16::MAX) + 1
            ],
        };
        assert_eq!(encode_tape(&tape), Err(TapeError::TooManyFrames));
    }
}
