//! Error types for trueno-viz operations.

use std::io;
use thiserror::Error;

/// Result type alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Errors that can occur in trueno-viz operations.
#[derive(Error, Debug)]
pub enum Error {
    /// I/O error (file operations, etc.).
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// PNG encoding error.
    #[error("PNG encoding error: {0}")]
    PngEncoding(#[from] png::EncodingError),

    /// Invalid dimensions for framebuffer or plot.
    #[error("Invalid dimensions: {width}x{height}")]
    InvalidDimensions {
        /// Width value.
        width: u32,
        /// Height value.
        height: u32,
    },

    /// Data length mismatch between x and y arrays.
    #[error("Data length mismatch: x has {x_len} elements, y has {y_len} elements")]
    DataLengthMismatch {
        /// Length of x data.
        x_len: usize,
        /// Length of y data.
        y_len: usize,
    },

    /// Empty data provided where non-empty is required.
    #[error("Empty data provided")]
    EmptyData,

    /// Scale domain error (e.g., log of non-positive value).
    #[error("Scale domain error: {0}")]
    ScaleDomain(String),

    /// Color parsing error.
    #[error("Invalid color: {0}")]
    InvalidColor(String),

    /// Rendering error.
    #[error("Rendering error: {0}")]
    Rendering(String),

    /// A manifest did not match the root it was verified against.
    ///
    /// Verification refuses; it never repairs. See [`crate::manifest::Manifest::verify`].
    #[error(
        "lock root mismatch: expected {expected}, computed {actual} over {entries} entries \
         — refusing to proceed (verification does not repair)"
    )]
    ManifestMismatch {
        /// The root recorded when the tree was locked.
        expected: String,
        /// The root computed from the manifest as it stands now.
        actual: String,
        /// How many entries were hashed to produce `actual`.
        entries: usize,
    },

    /// A column was named that the frame does not have (e.g. a faceting variable).
    #[error("Unknown column: {0}")]
    UnknownColumn(String),

    /// A coordinate system was requested whose transform is not implemented.
    ///
    /// Returned rather than silently passing coordinates through unchanged: a `Coord` that does
    /// nothing is indistinguishable from one that works, which is the defect
    /// [`crate::grammar::apply`] exists to remove.
    #[error("Unsupported coordinate system: {0}")]
    UnsupportedCoord(&'static str),

    /// A statistical transformation was requested that the operation does not compute.
    ///
    /// Returned rather than answering with the untransformed data: a `Stat` that is silently
    /// skipped gives numbers that look valid and differ from the ones ggplot2 computes.
    #[error("Unsupported stat: {0}")]
    UnsupportedStat(&'static str),

    /// A layer was combined with others in a way the operation does not resolve (for example a
    /// layer whose ggplot2 stat or geometry setup would change the shared position scales).
    #[error("Unsupported layer: {0}")]
    UnsupportedLayer(&'static str),

    /// A raster's pre-scan found an SVG element it will never pass to `usvg` (APEX-001 EV-2d).
    ///
    /// See [`crate::raster::svg_to_png`]: text/font elements are refused because a font-free
    /// `usvg` would silently drop them rather than fail, and `image`/`foreignObject`-family
    /// elements are refused because they can read the filesystem or hide nested content the
    /// pre-scan cannot see.
    #[error(
        "SVG element <{element}> refused ({count} occurrence(s)): a raster must not resolve \
         fonts or external resources"
    )]
    SvgElementRefused {
        /// The local name of the first refused element found, in document order.
        element: String,
        /// The total number of refused elements found.
        count: usize,
    },

    /// A `<metadata>` payload was not well-formed XML (APEX-001 EV-2e).
    ///
    /// See [`crate::output::SvgEncoder::metadata`]: the payload is refused, never emitted, so a
    /// caller cannot break the document or close the wrapper early.
    #[error("SVG <metadata> payload refused: not well-formed XML ({reason})")]
    SvgMetadataRefused {
        /// The parser's description of the first well-formedness error.
        reason: String,
    },

    /// An animation was requested with no frames.
    #[error("GIF refused: no frames")]
    GifNoFrames,

    /// A frame rate the GIF writer does not support.
    #[error("GIF refused: {fps} frames per second is not in 1..=50")]
    GifFps {
        /// The rate asked for.
        fps: u32,
    },

    /// An image too large for GIF's 16-bit sizes.
    #[error("GIF refused: {width}x{height} is larger than 65535 pixels on a side")]
    GifOversize {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// A frame's size differs from the first frame's.
    #[error("GIF refused: frame {frame} is {actual:?} pixels, frame 0 is {expected:?}")]
    GifSizeMismatch {
        /// The frame, counted from 0.
        frame: usize,
        /// Width and height of frame 0.
        expected: (u32, u32),
        /// Width and height of this frame.
        actual: (u32, u32),
    },

    /// A frame has a pixel that is not fully opaque.
    #[error("GIF refused: frame {frame} has a pixel that is not opaque")]
    GifNotOpaque {
        /// The frame, counted from 0.
        frame: usize,
    },

    /// A frame has more colours than a GIF colour table holds.
    #[error("GIF refused: frame {frame} has {colors} colours, the limit is 256")]
    GifTooManyColors {
        /// The frame, counted from 0.
        frame: usize,
        /// How many distinct colours it has.
        colors: usize,
    },

    /// A frame manifest was requested for no frames.
    #[error("frame manifest refused: no frames")]
    FrameManifestEmpty,

    /// A frame manifest was requested for 0 frames per second.
    #[error("frame manifest refused: 0 frames per second")]
    FrameManifestFps,

    /// The source hash of a frame manifest is not a SHA-256.
    #[error("frame manifest refused: source {actual:?} is not 64 lowercase hex digits")]
    FrameManifestSource {
        /// The source hash given.
        actual: String,
    },

    /// There are more or fewer frames than the manifest records.
    #[error("frames refused: the manifest records {expected}, there are {actual}")]
    FrameManifestCount {
        /// How many frames the manifest records.
        expected: usize,
        /// How many frames there are.
        actual: usize,
    },

    /// A frame is not the one the manifest records at its place.
    #[error("frames refused: frame {frame} hashes to {actual}, the manifest records {expected}")]
    FrameManifestChanged {
        /// The frame, counted from 0.
        frame: usize,
        /// The recorded SHA-256.
        expected: String,
        /// The SHA-256 of the frame as it is now.
        actual: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display() {
        let err = Error::InvalidDimensions { width: 0, height: 100 };
        assert!(err.to_string().contains("Invalid dimensions"));
    }

    #[test]
    fn test_data_length_mismatch() {
        let err = Error::DataLengthMismatch { x_len: 10, y_len: 20 };
        assert!(err.to_string().contains("10"));
        assert!(err.to_string().contains("20"));
    }
}
