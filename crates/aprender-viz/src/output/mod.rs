//! Output encoders (PNG, GIF, SVG, HTML, terminal).

mod frame_manifest;
mod gif;
mod html;
mod png_encoder;
mod svg;
mod terminal;

pub use self::gif::GifEncoder;
pub use frame_manifest::FrameManifest;
pub use html::HtmlExporter;
pub use png_encoder::PngEncoder;
pub use svg::{SvgElement, SvgEncoder, TextAnchor};
pub use terminal::{TerminalEncoder, TerminalMode};
