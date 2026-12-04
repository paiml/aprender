//! The numeric kernels behind the distribution rows (PLOT-GG-001, paiml/aprender#6909), ported
//! from ggplot2 4.0.3 and R 4.6. This slice holds `stat_bin` (`seq.default`, `cut`, `%%`,
//! `bin_breaks_*`, `bin_vector`), the size guards the stat layers call, and R's `order()`
//! comparison the group ids use; `stat_density`, `stat_boxplot` and `position_dodge2` land with
//! their rows.
//!
//! Every function names the R or ggplot2 routine it follows. Nothing here panics on any finite
//! input: loops are bounded by [`MAX_BINS`] and [`MAX_OUTPUT_ROWS`], and slices are read with
//! `get`/iterators.
//!
//! The stat functions have no caller until the histogram row lands; until then they are reached
//! by the tests below, which pin each against values read from ggplot2 4.0.3 (R 4.6.2, run with
//! `LC_ALL=C`), so the module allows `dead_code`.
#![allow(dead_code)]

use std::cmp::Ordering;

use crate::error::{Error, Result};

/// ggplot2's cap on histogram bins (`bin_breaks_width`: "must be less than 1,000,000").
pub(super) const MAX_BINS: f64 = 1e6;

/// Cap on the rows one layer may build (bins or grid points times groups). ggplot2 has no such
/// cap and would allocate; a layout that large is refused rather than attempted.
pub(super) const MAX_OUTPUT_ROWS: usize = 5_000_000;

/// Largest `n` for `stat_density` (a grid of 2^20 points; the FFT then runs on 2^21).
pub(super) const MAX_DENSITY_N: usize = 1 << 20;

/// `.Machine$double.eps`.
const EPS: f64 = f64::EPSILON;

fn refuse(msg: impl Into<String>) -> Error {
    Error::Rendering(msg.into())
}

/// Which side of a bin is closed (`closed = c("right", "left")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Closed {
    /// Bins are `(a, b]`; ggplot2's default.
    #[default]
    Right,
    /// Bins are `[a, b)`.
    Left,
}

/// R's `x %% y` for doubles (`myfmod` in arithmetic.c).
pub(super) fn r_mod(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return f64::NAN;
    }
    let q = x / y;
    let tmp = x - q.floor() * y;
    let q2 = (tmp / y).floor();
    tmp - q2 * y
}

/// `scales::zero_range(c(lo, hi))` with its default tolerance `1000 * .Machine$double.eps`.
pub(super) fn zero_range(lo: f64, hi: f64) -> bool {
    if lo.is_nan() || hi.is_nan() {
        return false;
    }
    if lo == hi {
        return true;
    }
    if lo.is_infinite() || hi.is_infinite() {
        return false;
    }
    let m = lo.abs().min(hi.abs());
    if m == 0.0 {
        return false;
    }
    ((lo - hi) / m).abs() < 1000.0 * EPS
}

/// `seq.default(from, to, by)` for `by > 0`: `from + (0:n) * by`, capped at `to`.
fn seq_by(from: f64, to: f64, by: f64) -> Result<Vec<f64>> {
    let del = to - from;
    if del == 0.0 && to == 0.0 {
        return Ok(vec![to]);
    }
    let n = del / by;
    if !n.is_finite() || n < 0.0 || n > MAX_BINS * 2.0 {
        return Err(refuse("seq(): the bin sequence is not finite or is too long"));
    }
    let dd = del.abs() / to.abs().max(from.abs());
    if dd < 100.0 * EPS {
        return Ok(vec![from]);
    }
    let count = (n + 1e-10) as usize;
    Ok((0..=count).map(|i| (from + i as f64 * by).min(to)).collect())
}

/// ggplot2's `bins` object: sorted `breaks`, fuzzed `fuzzy` copy, and the closed side.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Bins {
    pub breaks: Vec<f64>,
    fuzzy: Vec<f64>,
    right_closed: bool,
}

fn median_of_sorted(v: &[f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let hi = v.get(mid).copied().unwrap_or(f64::NAN);
    if n % 2 == 1 {
        hi
    } else {
        let lo = v.get(mid.wrapping_sub(1)).copied().unwrap_or(f64::NAN);
        (lo + hi) / 2.0
    }
}

/// `bins(breaks, closed)`: sort, then fuzz each break by `1e-8 * median(diff(breaks))` toward the
/// open side, so a value sitting on a break lands in the closed bin despite rounding.
pub(super) fn bin_breaks(mut breaks: Vec<f64>, closed: Closed) -> Result<Bins> {
    if breaks.iter().any(|b| !b.is_finite()) {
        return Err(refuse("bin breaks must all be finite"));
    }
    if breaks.len() as f64 > MAX_BINS + 1.0 {
        return Err(refuse("the number of histogram bins must be less than 1,000,000"));
    }
    breaks.sort_by(f64::total_cmp);
    let mut diffs: Vec<f64> = breaks.windows(2).map(|w| w[1] - w[0]).collect();
    diffs.sort_by(f64::total_cmp);
    let mut fuzz = 1e-8 * median_of_sorted(&diffs);
    if !fuzz.is_finite() {
        fuzz = EPS * 1000.0;
    }
    let last = breaks.len().saturating_sub(1);
    let fuzzy = breaks
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let f = match closed {
                Closed::Right if i == 0 => -fuzz,
                Closed::Right => fuzz,
                Closed::Left if i == last => fuzz,
                Closed::Left => -fuzz,
            };
            b + f
        })
        .collect();
    Ok(Bins { breaks, fuzzy, right_closed: closed == Closed::Right })
}

/// `bin_breaks_width(x_range, width, center, boundary, closed)`.
pub(super) fn bin_breaks_width(
    range: (f64, f64),
    width: f64,
    center: Option<f64>,
    boundary: Option<f64>,
    closed: Closed,
) -> Result<Bins> {
    if !width.is_finite() || width <= 0.0 {
        return Err(refuse("binwidth must be a positive finite number"));
    }
    let boundary = boundary.unwrap_or_else(|| center.map_or(width / 2.0, |c| c - width / 2.0));
    let shift = ((range.0 - boundary) / width).floor();
    let origin = boundary + shift * width;
    let max_x = range.1 + (1.0 - 1e-8) * width;
    let nbins = (max_x - origin) / width;
    if !nbins.is_finite() || nbins > MAX_BINS {
        return Err(refuse(
            "the number of histogram bins must be less than 1,000,000 (is binwidth too small?)",
        ));
    }
    let mut breaks = seq_by(origin, max_x, width)?;
    if breaks.len() == 1 {
        let b = breaks.first().copied().unwrap_or(origin);
        breaks.push(b + width);
    }
    bin_breaks(breaks, closed)
}

/// `bin_breaks_bins(x_range, bins, center, boundary, closed)`.
pub(super) fn bin_breaks_bins(
    range: (f64, f64),
    bins: usize,
    center: Option<f64>,
    boundary: Option<f64>,
    closed: Closed,
) -> Result<Bins> {
    if bins == 0 {
        return Err(refuse("bins must be at least 1"));
    }
    if bins as f64 > MAX_BINS {
        return Err(refuse("the number of histogram bins must be less than 1,000,000"));
    }
    let nb = bins as f64;
    let (mut center, mut boundary) = (center, boundary);
    let width;
    if zero_range(range.0, range.1) {
        width = 0.1;
    } else if bins == 1 {
        width = range.1 - range.0;
        boundary = Some(range.0);
        center = None;
    } else {
        let mut w = (range.1 - range.0) / (nb - 1.0);
        if center.is_none() {
            boundary = boundary.or(Some(range.0 - w / 2.0));
        }
        if let Some(b) = boundary {
            let bm = r_mod(b, w);
            if r_mod(range.0, w) == bm || r_mod(range.1, w) == bm {
                w = (range.1 - range.0) / nb;
            }
        }
        width = w;
    }
    bin_breaks_width(range, width, center, boundary, closed)
}

/// `cut(x, fuzzy, right, include.lowest = TRUE)` as a 0-based bin index (`.bincode`), or `None`
/// for a value outside every bin or `NaN`.
fn bin_cut(x: f64, bins: &Bins) -> Option<usize> {
    let b = &bins.fuzzy;
    let nb1 = b.len().checked_sub(1)?;
    let first = b.first().copied()?;
    let last = b.get(nb1).copied()?;
    if x.is_nan() || x < first || last < x {
        return None;
    }
    let (mut lo, mut hi) = (0usize, nb1);
    while hi - lo >= 2 {
        let mid = (lo + hi) / 2;
        let m = b.get(mid).copied()?;
        if x > m || (!bins.right_closed && x == m) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// One group's `bin_vector()` result: ggplot2's `bin_out()` columns.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct BinOut {
    pub count: Vec<f64>,
    pub x: Vec<f64>,
    pub xmin: Vec<f64>,
    pub xmax: Vec<f64>,
    pub width: Vec<f64>,
    pub density: Vec<f64>,
    pub ncount: Vec<f64>,
    pub ndensity: Vec<f64>,
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(f64::NEG_INFINITY, |m, x| m.max(x.abs()))
}

/// `bin_vector(x, bins, pad)` followed by `bin_out()`. A bin with no value counts 0.
pub(super) fn bin_vector(x: &[f64], bins: &Bins, pad: bool) -> BinOut {
    let nbin = bins.breaks.len().saturating_sub(1);
    let mut count = vec![0.0_f64; nbin];
    for v in x {
        if let Some(slot) = bin_cut(*v, bins).and_then(|i| count.get_mut(i)) {
            *slot += 1.0;
        }
    }
    let mut centres: Vec<f64> = bins.breaks.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    let mut widths: Vec<f64> = bins.breaks.windows(2).map(|w| w[1] - w[0]).collect();
    if pad {
        let w1 = widths.first().copied().unwrap_or(f64::NAN);
        let wn = widths.last().copied().unwrap_or(f64::NAN);
        let c1 = centres.first().copied().unwrap_or(f64::NAN);
        let cn = centres.last().copied().unwrap_or(f64::NAN);
        count.insert(0, 0.0);
        count.push(0.0);
        widths.insert(0, w1);
        widths.push(wn);
        centres.insert(0, c1 - w1);
        centres.push(cn + wn);
    }
    let total: f64 = count.iter().map(|c| c.abs()).sum();
    let density: Vec<f64> = count.iter().zip(&widths).map(|(c, w)| c / w / total).collect();
    let cmax = max_abs(&count);
    let dmax = max_abs(&density);
    BinOut {
        ncount: count.iter().map(|c| c / cmax).collect(),
        ndensity: density.iter().map(|d| d / dmax).collect(),
        xmin: centres.iter().zip(&widths).map(|(x, w)| x - w / 2.0).collect(),
        xmax: centres.iter().zip(&widths).map(|(x, w)| x + w / 2.0).collect(),
        count,
        x: centres,
        width: widths,
        density,
    }
}

/// The two size checks `stat_density` makes before it allocates: `n` is between 1 and
/// [`MAX_DENSITY_N`], and `n` grid points for each of `groups` groups stay within
/// [`MAX_OUTPUT_ROWS`]. ggplot2 has neither cap and would allocate; the layout is refused instead.
pub(super) fn check_density_size(n: usize, groups: usize) -> Result<()> {
    if n == 0 || n > MAX_DENSITY_N {
        return Err(refuse(format!("`n` must be between 1 and {MAX_DENSITY_N}")));
    }
    if n.saturating_mul(groups) > MAX_OUTPUT_ROWS {
        return Err(refuse("the layer would build too many rows"));
    }
    Ok(())
}

/// Ascending with `NaN` last (R's `order()`).
pub(super) fn cmp_na_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every expected vector below was read from `ggplot2:::bin_breaks_width`, `bin_breaks_bins`
    /// and `bin_vector` (ggplot2 4.0.3, R 4.6.2, `LC_ALL=C`); equal to 1e-12 relative.
    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0), "{a:?} vs {b:?}");
        }
    }

    /// Ascending with NaN last: R's `order()`.
    #[test]
    fn na_last_ordering() {
        assert_eq!(cmp_na_last(f64::NAN, f64::NAN), Ordering::Equal);
        assert_eq!(cmp_na_last(f64::NAN, 1.0), Ordering::Greater);
        assert_eq!(cmp_na_last(1.0, f64::NAN), Ordering::Less);
        assert_eq!(cmp_na_last(1.0, 2.0), Ordering::Less);
        assert_eq!(cmp_na_last(2.0, 1.0), Ordering::Greater);
    }

    #[test]
    fn r_mod_and_zero_range_edges() {
        assert!(r_mod(1.0, 0.0).is_nan());
        assert!((r_mod(-1.0, 3.0) - 2.0).abs() < 1e-15);
        assert_eq!(r_mod(7.0, 3.0), 1.0);
        assert!(!zero_range(f64::NAN, 1.0));
        assert!(!zero_range(1.0, f64::NAN));
        assert!(zero_range(2.0, 2.0));
        assert!(!zero_range(1.0, f64::INFINITY));
        assert!(!zero_range(f64::NEG_INFINITY, 1.0));
        assert!(!zero_range(0.0, 1.0));
        assert!(zero_range(1.0, 1.0 + 1e-15));
        assert!(!zero_range(1.0, 1.0 + 1e-12));
    }

    #[test]
    fn seq_by_edges() {
        assert_eq!(seq_by(0.0, 0.0, 1.0).expect("ok"), vec![0.0]);
        assert!(seq_by(0.0, 1.0, 1e-12).is_err());
        assert!(seq_by(1.0, 0.0, 1.0).is_err());
        assert_eq!(seq_by(1.0, 1.0 + 1e-15, 1.0).expect("ok"), vec![1.0]);
        assert_eq!(seq_by(0.0, 2.0, 1.0).expect("ok"), vec![0.0, 1.0, 2.0]);
        // The last point is capped at `to`, never past it.
        assert_eq!(seq_by(0.0, 1.0, 0.4).expect("ok"), vec![0.0, 0.4, 0.8]);
    }

    #[test]
    fn bin_breaks_edges() {
        assert!(median_of_sorted(&[]).is_nan());
        assert_eq!(median_of_sorted(&[1.0, 3.0]), 2.0);
        assert_eq!(median_of_sorted(&[1.0, 2.0, 9.0]), 2.0);
        assert!(bin_breaks(vec![f64::NAN, 1.0], Closed::Right).is_err());
        assert!(bin_breaks(vec![1.0, f64::INFINITY], Closed::Right).is_err());
        let too_many: Vec<f64> = (0..1_000_002).map(f64::from).collect();
        assert!(bin_breaks(too_many, Closed::Right).is_err());
        let at_cap: Vec<f64> = (0..=1_000_000).map(f64::from).collect();
        assert!(bin_breaks(at_cap, Closed::Right).is_ok());
        // One break has no spacing to take a median of: the fuzz falls back to a constant.
        let b = bin_breaks(vec![1.0], Closed::Right).expect("ok");
        assert_eq!(b.breaks, vec![1.0]);
        assert_eq!(b.fuzzy, vec![1.0 - 1000.0 * EPS]);
    }

    #[test]
    fn breaks_are_sorted_and_fuzzed_toward_the_open_side() {
        let r = bin_breaks(vec![4.0, 0.0, 2.0], Closed::Right).expect("ok");
        assert_eq!(r.breaks, vec![0.0, 2.0, 4.0]);
        // fuzz = 1e-8 * median(diff) = 2e-8: the first break moves down, the others up.
        close(&r.fuzzy, &[-2e-8, 2.0 + 2e-8, 4.0 + 2e-8]);
        let l = bin_breaks(vec![0.0, 2.0, 4.0], Closed::Left).expect("ok");
        close(&l.fuzzy, &[-2e-8, 2.0 - 2e-8, 4.0 + 2e-8]);
    }

    #[test]
    fn width_breaks_match_r() {
        let w = |r, wd, c, b| bin_breaks_width(r, wd, c, b, Closed::Right).expect("ok").breaks;
        close(&w((0.0, 10.0), 3.0, None, None), &[-1.5, 1.5, 4.5, 7.5, 10.5]);
        close(&w((0.0, 10.0), 3.0, Some(1.0), None), &[-0.5, 2.5, 5.5, 8.5, 11.5]);
        close(&w((0.5, 9.2), 2.0, None, Some(1.0)), &[-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);
        // A zero-width range still gets two breaks.
        close(&w((5.0, 5.0), 2.0, None, Some(5.0)), &[5.0, 7.0]);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(bin_breaks_width((0.0, 1.0), bad, None, None, Closed::Right).is_err());
        }
        assert!(bin_breaks_width((0.0, 2e6), 1.0, None, None, Closed::Right).is_err());
        assert!(bin_breaks_width((0.0, 2e5), 1.0, None, None, Closed::Right).is_ok());
    }

    #[test]
    fn bins_breaks_match_r() {
        let b = |r, n, c, bd| bin_breaks_bins(r, n, c, bd, Closed::Right).expect("ok").breaks;
        close(&b((0.0, 10.0), 5, None, None), &[-1.25, 1.25, 3.75, 6.25, 8.75, 11.25]);
        let b30 = b((0.0, 10.0), 30, None, None);
        close(
            &b30[..3],
            &[-0.172_413_793_103_448_29, 0.172_413_793_103_448_29, 0.517_241_379_310_344_86],
        );
        // One bin spans the whole range from its minimum; a zero range uses width 0.1.
        close(&b((2.0, 9.0), 1, None, None), &[2.0, 9.0]);
        close(&b((3.0, 3.0), 4, None, None), &[2.95, 3.05]);
        let centred = b((0.0, 10.0), 5, Some(0.0), None);
        assert!(centred.len() >= 6);
        assert!(bin_breaks_bins((0.0, 10.0), 0, None, None, Closed::Right).is_err());
        assert!(bin_breaks_bins((0.0, 10.0), 1_000_001, None, None, Closed::Right).is_err());
    }

    #[test]
    fn bins_move_off_a_boundary_that_lands_on_the_data() {
        // 11 bins over (0, 10) would give width 1 and a break on both ends: ggplot2 widens to 10/11.
        let b = bin_breaks_bins((0.0, 10.0), 11, None, Some(0.0), Closed::Right).expect("ok");
        assert_eq!(b.breaks.len(), 12);
        assert!((b.breaks[1] - 10.0 / 11.0).abs() < 1e-12, "{:?}", b.breaks);
        close(
            &b.breaks[..4],
            &[0.0, 0.909_090_909_090_909_06, 1.818_181_818_181_818_1, 2.727_272_727_272_727_1],
        );
        assert!((b.breaks[11] - 10.0).abs() < 1e-12);
        // 5 bins over (0, 10) with boundary 0: width 2.5 puts the boundary on the data, so 2.
        let b = bin_breaks_bins((0.0, 10.0), 5, None, Some(0.0), Closed::Right).expect("ok");
        close(&b.breaks, &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    }

    const X: [f64; 11] = [0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 7.0, 9.5, 10.0];

    fn binned(closed: Closed, pad: bool) -> BinOut {
        let bins = bin_breaks_bins((0.0, 10.0), 5, None, Some(0.0), closed).expect("ok");
        bin_vector(&X, &bins, pad)
    }

    #[test]
    fn right_closed_counts_match_r() {
        let o = binned(Closed::Right, false);
        close(&o.count, &[4.0, 4.0, 0.0, 1.0, 2.0]);
        close(&o.x, &[1.0, 3.0, 5.0, 7.0, 9.0]);
        close(&o.xmin, &[0.0, 2.0, 4.0, 6.0, 8.0]);
        close(&o.xmax, &[2.0, 4.0, 6.0, 8.0, 10.0]);
        close(&o.width, &[2.0; 5]);
        let d = [
            0.181_818_181_818_181_82,
            0.181_818_181_818_181_82,
            0.0,
            0.045_454_545_454_545_456,
            0.090_909_090_909_090_91,
        ];
        close(&o.density, &d);
        close(&o.ncount, &[1.0, 1.0, 0.0, 0.25, 0.5]);
        close(&o.ndensity, &[1.0, 1.0, 0.0, 0.25, 0.5]);
    }

    #[test]
    fn left_closed_counts_match_r() {
        let o = binned(Closed::Left, false);
        close(&o.count, &[2.0, 3.0, 3.0, 1.0, 2.0]);
        close(&o.ncount, &[2.0 / 3.0, 1.0, 1.0, 1.0 / 3.0, 2.0 / 3.0]);
        let d = [
            0.090_909_090_909_090_91,
            0.136_363_636_363_636_35,
            0.136_363_636_363_636_35,
            0.045_454_545_454_545_456,
            0.090_909_090_909_090_91,
        ];
        close(&o.density, &d);
        close(&o.ndensity, &[2.0 / 3.0, 1.0, 1.0, 1.0 / 3.0, 2.0 / 3.0]);
    }

    #[test]
    fn padding_adds_an_empty_bin_each_side() {
        for closed in [Closed::Right, Closed::Left] {
            let (plain, padded) = (binned(closed, false), binned(closed, true));
            assert_eq!(padded.count.len(), 7);
            assert_eq!((padded.count[0], padded.count[6]), (0.0, 0.0));
            close(&padded.count[1..6], &plain.count);
            close(&padded.x, &[-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);
            close(&padded.xmin, &[-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
            close(&padded.xmax, &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
            close(&padded.width, &[2.0; 7]);
            close(&padded.density[1..6], &plain.density);
            close(&padded.ncount[1..6], &plain.ncount);
            close(&padded.ndensity[1..6], &plain.ndensity);
        }
    }

    #[test]
    fn values_outside_every_bin_and_nan_are_not_counted() {
        let bins = bin_breaks(vec![0.0, 1.0, 2.0], Closed::Right).expect("ok");
        let o = bin_vector(&[-5.0, 5.0, f64::NAN, 0.5], &bins, false);
        close(&o.count, &[1.0, 0.0]);
        assert_eq!(bin_cut(f64::NAN, &bins), None);
        assert_eq!(bin_cut(-0.1, &bins), None);
        assert_eq!(bin_cut(2.1, &bins), None);
        // Right-closed: a value on an inner break joins the lower bin; left-closed, the upper.
        assert_eq!(bin_cut(1.0, &bins), Some(0));
        let left = bin_breaks(vec![0.0, 1.0, 2.0], Closed::Left).expect("ok");
        assert_eq!(bin_cut(1.0, &left), Some(1));
        assert_eq!(bin_cut(0.0, &left), Some(0));
        assert_eq!(bin_cut(2.0, &left), Some(1));
    }

    #[test]
    fn density_size_guard_pins_both_caps() {
        assert!(check_density_size(0, 1).is_err());
        assert!(check_density_size(1, 1).is_ok());
        assert!(check_density_size(MAX_DENSITY_N, 1).is_ok());
        assert!(check_density_size(MAX_DENSITY_N + 1, 1).is_err());
        // Four groups of 2^20 fit under the row cap; five do not.
        assert!(check_density_size(MAX_DENSITY_N, 4).is_ok());
        assert!(check_density_size(MAX_DENSITY_N, 5).is_err());
        // The row cap is inclusive: 5,000,000 rows pass, 5,000,001 do not.
        assert!(check_density_size(500_000, 10).is_ok());
        assert!(check_density_size(500_001, 10).is_err());
        // The default n = 512 with 9,765 groups passes; 9,766 do not.
        assert!(check_density_size(512, 9_765).is_ok());
        assert!(check_density_size(512, 9_766).is_err());
        // A huge group count saturates instead of overflowing.
        assert!(check_density_size(2, usize::MAX).is_err());
    }
}
