//! Cosine and sine of a rational part of a turn, with the same bits on
//! every host.
//!
//! # Contract: fft-f32-v1.yaml
//!
//! The twiddle and chirp tables are built here and not with `f64::cos`
//! and `f64::sin`, whose last bit depends on the math library of the
//! host. This file uses only `+`, `-`, `*` and `/` on `f64` and integer
//! arithmetic, each of which IEEE 754 rounds one way, so a transform gives
//! the same bits on x86-64, arm64 and WebAssembly.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

/// `(cos, sin)` of `2π · num / den`.
///
/// `den` must be in `1..2^120`; every caller passes at most twice a slice
/// length. The angle is reduced to an eighth of a turn in whole numbers,
/// so the result is exact on the axes (`0`, `1` or `-1`, never a negative
/// zero) and has the two parts equal in size on the diagonals. Elsewhere a
/// test bounds its error by `2e-15`, far below the spacing of the `f32` it
/// is stored as.
pub(crate) fn turn(num: u128, den: u128) -> (f64, f64) {
    let eighths = 8 * (num % den);
    let octant = eighths / den;
    let rest = eighths % den;
    let odd = octant % 2 == 1;
    let (c, s) = if odd && rest == 0 {
        (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
    } else {
        // An odd eighth is measured back from its far end.
        let part = if odd { den - rest } else { rest };
        let x = FRAC_PI_4 * (part as f64 / den as f64);
        (cos_small(x), sin_small(x))
    };
    let (cos, sin) = match octant {
        0 => (c, s),
        1 => (s, c),
        2 => (-s, c),
        3 => (-c, s),
        4 => (-c, -s),
        5 => (-s, -c),
        6 => (s, -c),
        _ => (c, -s),
    };
    // Adding zero turns a negative zero into zero and changes nothing else.
    (cos + 0.0, sin + 0.0)
}

/// `sin x` for `0 <= x <= π/4`, by its Taylor series to `x^17`. The first
/// term left out is under `1e-19`.
fn sin_small(x: f64) -> f64 {
    // ruchy replace ../trig.ruchy:sin_small as-written new-order
    let v1 = x * x;
    let v2 = v1 * v1;
    x + x
        * v1
        * (-1.0 / 6.0
            + v1 * (1.0 / 120.0)
            + v2 * (-1.0 / 5040.0 + v1 * (1.0 / 362880.0))
            + v2 * v2
                * (-1.0 / 39916800.0
                    + v1 * (1.0 / 6227020800.0)
                    + v2 * (-1.0 / 1307674368000.0 + v1 * (1.0 / 355687428096000.0))))
}

/// `cos x` for `0 <= x <= π/4`, by its Taylor series to `x^18`. The first
/// term left out is under `1e-20`.
fn cos_small(x: f64) -> f64 {
    // ruchy replace ../trig.ruchy:cos_small as-written new-order
    let v1 = x * x;
    let v2 = v1 * v1;
    let v3 = v2 * v2;
    1.0 + v1 * (-1.0 / 2.0)
        + v2 * (1.0 / 24.0 + v1 * (-1.0 / 720.0))
        + v3 * (1.0 / 40320.0
            + v1 * (-1.0 / 3628800.0)
            + v2 * (1.0 / 479001600.0 + v1 * (-1.0 / 87178291200.0))
            + v3 * (1.0 / 20922789888000.0 + v1 * (-1.0 / 6402373705728000.0)))
}

#[cfg(test)]
mod tests {
    use super::turn;
    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    #[test]
    fn the_axes_and_diagonals_are_exact() {
        let h = FRAC_1_SQRT_2;
        let want = [
            (1.0, 0.0),
            (h, h),
            (0.0, 1.0),
            (-h, h),
            (-1.0, 0.0),
            (-h, -h),
            (0.0, -1.0),
            (h, -h),
        ];
        for den in [8_u128, 16, 24, 1 << 40, 3 << 60] {
            for (i, (c, s)) in want.iter().enumerate() {
                let (cos, sin) = turn(i as u128 * (den / 8), den);
                assert_eq!((cos.to_bits(), sin.to_bits()), (c.to_bits(), s.to_bits()));
            }
        }
        // A whole number of turns is the angle 0.
        assert_eq!(turn(35, 7), (1.0, 0.0));
        assert_eq!(turn(0, 1), (1.0, 0.0));
    }

    #[test]
    fn every_part_is_close_to_the_host_cosine_and_sine() {
        for den in [1_u128, 2, 3, 5, 7, 12, 64, 97, 360, 1000, 4096, 65_537] {
            for num in 0..den.min(5000) {
                let (cos, sin) = turn(num, den);
                let angle = 2.0 * PI * num as f64 / den as f64;
                assert!((cos - angle.cos()).abs() < 2e-15, "cos {num}/{den}");
                assert!((sin - angle.sin()).abs() < 2e-15, "sin {num}/{den}");
                assert!((cos * cos + sin * sin - 1.0).abs() < 5e-16, "{num}/{den}");
            }
        }
    }

    #[test]
    fn a_numerator_past_one_turn_is_reduced_in_whole_numbers() {
        // 2^100 + 1 parts in 2^20 is one part in 2^20, exactly.
        let den = 1_u128 << 20;
        assert_eq!(turn((1 << 100) + 1, den), turn(1, den));
        let n = u128::from(u64::MAX);
        assert_eq!(turn(n * n, 2 * 1000), turn((n * n) % 2000, 2000));
    }

    /// The bits of the tables, pinned. A host whose arithmetic gave other
    /// bits would fail here.
    #[test]
    fn the_bits_of_the_table_are_pinned() {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |x: f64| {
            for byte in x.to_bits().to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for den in [3_u128, 7, 10, 4096, 6000] {
            for num in 0..den {
                let (cos, sin) = turn(num, den);
                mix(cos);
                mix(sin);
            }
        }
        assert_eq!(hash, PINNED, "hash is {hash:#x}");
        let (cos, sin) = turn(1, 16);
        assert_eq!(
            (cos.to_bits(), sin.to_bits()),
            (PINNED_COS_16TH, PINNED_SIN_16TH),
            "{:#x} {:#x}",
            cos.to_bits(),
            sin.to_bits()
        );
    }

    const PINNED: u64 = 0xf9c7_8fe5_04bf_b99d;
    const PINNED_COS_16TH: u64 = 0x3fed_906b_cf32_8d46;
    const PINNED_SIN_16TH: u64 = 0x3fd8_7de2_a6ae_a963;
}
