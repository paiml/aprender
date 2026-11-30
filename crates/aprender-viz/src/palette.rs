//! Categorical palette (PMAT-7507): six colours, in a fixed order, for multi-series plots.
//!
//! The order is the contract: series `i` takes [`CategoricalPalette::colour`]`(i)`, and the
//! sequence wraps after the sixth colour.

use crate::color::Rgba;

/// Six categorical colours, in the order series take them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CategoricalPalette;

impl CategoricalPalette {
    /// The six colours: gold, blue, orange, purple, green, pink. Green and pink come last, so
    /// up to four groups never take either.
    pub const COLOURS: [Rgba; 6] = [
        Rgba::rgb(0xF4, 0xC6, 0x3F),
        Rgba::rgb(0x42, 0x81, 0xF5),
        Rgba::rgb(0xF2, 0x72, 0x29),
        Rgba::rgb(0xAD, 0x57, 0xF0),
        Rgba::rgb(0x27, 0xBD, 0x73),
        Rgba::rgb(0xDC, 0x51, 0x94),
    ];

    /// Colour `i`, wrapping around after the sixth.
    #[must_use]
    pub fn colour(i: usize) -> Rgba {
        Self::COLOURS[i % Self::COLOURS.len()]
    }
}

/// WCAG 2.x relative luminance of an sRGB colour (test oracle, not a renderer input).
#[cfg(test)]
pub(crate) fn relative_luminance(c: Rgba) -> f64 {
    let lin = |v: u8| {
        let s = f64::from(v) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
}

/// WCAG 2.x contrast ratio between two colours, in `1.0..=21.0`.
#[cfg(test)]
pub(crate) fn contrast_ratio(a: Rgba, b: Rgba) -> f64 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_are_the_six_in_order() {
        let hex: Vec<u32> = CategoricalPalette::COLOURS
            .iter()
            .map(|c| u32::from(c.r) << 16 | u32::from(c.g) << 8 | u32::from(c.b))
            .collect();
        assert_eq!(hex, [0xF4C63F, 0x4281F5, 0xF27229, 0xAD57F0, 0x27BD73, 0xDC5194]);
    }

    #[test]
    fn colour_wraps_around_after_six() {
        for i in 0..6 {
            assert_eq!(CategoricalPalette::colour(i + 6), CategoricalPalette::colour(i));
            assert_eq!(CategoricalPalette::colour(i + 12), CategoricalPalette::colour(i));
        }
        assert_eq!(CategoricalPalette::colour(0), Rgba::rgb(0xF4, 0xC6, 0x3F));
    }

    #[test]
    fn luminance_and_contrast_match_wcag_reference_points() {
        assert!((contrast_ratio(Rgba::BLACK, Rgba::WHITE) - 21.0).abs() < 1e-9);
        assert!((contrast_ratio(Rgba::WHITE, Rgba::WHITE) - 1.0).abs() < 1e-9);
    }
}
