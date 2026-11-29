//! Grammar of Graphics implementation.
//!
//! Provides declarative visualization specification based on Wilkinson's
//! Grammar of Graphics [Wilkinson 2005].
//!
//! # Components
//!
//! - **Aesthetics**: Mappings from data to visual properties (x, y, color, size, shape)
//! - **Geometries**: Visual representations (point, line, bar, area)
//! - **Statistics**: Data transformations (identity, bin, smooth, density)
//! - **Scales**: Domain-to-range mappings
//! - **Coordinates**: Coordinate systems (cartesian, polar)
//! - **Facets**: Small multiples for conditioning
//!
//! # Example
//!
//! ```rust
//! use trueno_viz::grammar::*;
//!
//! let plot = GGPlot::new()
//!     .data_xy(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
//!     .geom(Geom::point())
//!     .aes(Aes::new().color_value(trueno_viz::color::Rgba::BLUE))
//!     .build()
//!     .unwrap();
//! ```
//!
//! # References
//!
//! - Wilkinson, L. (2005). *The Grammar of Graphics*. Springer.
//! - Wickham, H. (2010). "A Layered Grammar of Graphics." Journal of Computational
//!   and Graphical Statistics.

mod aes;
mod area_fill;
#[cfg(test)]
mod area_fill_tests;
mod build;
#[cfg(test)]
mod category_fill_tests;
mod coord;
mod data;
mod dist;
mod dist_math;
mod facet;
mod filled;
#[cfg(all(test, feature = "geo"))]
mod geo_hex_tests;
#[cfg(all(test, feature = "geo"))]
mod geo_midnight_tests;
mod geo_plot;
mod geom;
mod ggplot;
#[cfg(test)]
mod ggplot2_bars_fill_oracle;
#[cfg(test)]
mod ggplot2_bars_oracle;
#[cfg(test)]
mod ggplot2_bars_stack_oracle;
#[cfg(test)]
mod ggplot2_dist_density_oracle;
#[cfg(test)]
mod ggplot2_dist_freqpoly_oracle;
#[cfg(test)]
mod ggplot2_dist_oracle;
#[cfg(test)]
mod ggplot2_geom_area_oracle;
#[cfg(test)]
mod ggplot2_geom_ribbon_oracle;
#[cfg(test)]
mod ggplot2_lines_oracle;
#[cfg(test)]
mod ggplot2_marks_oracle;
#[cfg(test)]
mod ggplot2_oracle;
#[cfg(test)]
mod ggplot2_oracle_scales;
#[cfg(test)]
mod ggplot2_position_dodge_oracle;
#[cfg(test)]
mod ggplot2_raster_oracle;
#[cfg(test)]
mod ggplot2_rect_oracle;
#[cfg(test)]
mod ggplot2_rects_common;
#[cfg(test)]
mod ggplot2_tile_oracle;
mod legend;
#[cfg(test)]
mod legend_tests;
mod marks;
mod path;
#[cfg(test)]
mod points_missing_tests;
mod position;
mod r_format;
mod rects;
mod scale_discrete;
mod scale_spec;
mod scale_trans;
mod stat;
mod stat_count;
mod stroke;
mod term;
mod theme;

pub use aes::Aes;
pub use build::{
    format_labels, point_defaults, point_diameter_px, point_size_mm_for_diameter_px, BuiltBins,
    BuiltDensity, BuiltLayer, BuiltLayout, PointAes, PositionScale,
};
pub use coord::{apply, apply_limits, Coord};
pub use data::{DataFrame, DataValue};
pub use dist::{DistKind, DistSpec};
pub use facet::{panels, Facet, Panel};
pub use filled::BuiltFilled;
pub use geom::{Geom, StepDirection};
pub use ggplot::{BuiltGGPlot, GGPlot, Layer};
pub use path::{BuiltPath, Reference, ReferenceKind, Stairs, StrokeAes};
pub use position::{apply as apply_position, apply_panels, BarRow, Position, Preserve};
pub use rects::{BuiltRects, RectKind};
pub use scale_discrete::{DiscreteSpec, DISCRETE_EXPAND_ADD};
pub use scale_spec::{
    scale_continuous, scale_discrete, scale_log10, zero_range, ContinuousSpec, Expansion,
    PositionScaleSpec,
};
pub use stat::Stat;
pub use stat_count::{
    bar_layout, bar_layout_in, BarError, BarSpec, BarStat, BuiltBars, DiscreteAxis,
};
pub use term::{
    TerminalPlot, LINE_GLYPH, MAX_TERMINAL_HEIGHT, MAX_TERMINAL_WIDTH, MIN_TERMINAL_HEIGHT,
    MIN_TERMINAL_WIDTH, POINT_GLYPH,
};
pub use theme::Theme;
