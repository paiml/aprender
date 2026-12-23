//! The rules of `ProvableContracts.Claims.q6Unpack_range` and `q6Unpack_pack` on the real ARM
//! kernel (contract `neon-dequant-v1`, FALSIFY-NEON-004). Off ARM the same source runs over the
//! instruction stand-ins of `neon_q6k_matvec4_tests.rs`.

use super::q6k_f32_matvec4_neon_into;
use crate::quantize::dequant::dequantize_q6_k;

/// One super-block with scale 1 everywhere, packed by the rule of the GGML format, which is
/// `q6Pack` of the proof.
fn packed(values: &[i8; 256]) -> [u8; 210] {
    let mut sb = [0u8; 210];
    for half in 0..2 {
        for l in 0..32 {
            let v: [u8; 4] = core::array::from_fn(|k| (values[half * 128 + k * 32 + l] + 32) as u8);
            sb[half * 64 + l] = (v[0] & 0x0F) | ((v[2] & 0x0F) << 4);
            sb[half * 64 + 32 + l] = (v[1] & 0x0F) | ((v[3] & 0x0F) << 4);
            sb[128 + half * 32 + l] =
                (v[0] >> 4) | ((v[1] >> 4) << 2) | ((v[2] >> 4) << 4) | ((v[3] >> 4) << 6);
        }
    }
    sb[192..208].fill(1);
    sb[208..210].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    sb
}

/// Each of the 64 values comes back exactly from each of the 256 places: an input that is 1 at one
/// place and 0 elsewhere reads that weight. 65 rows run the four-row and the one-row path; row
/// `r` holds the values from `r` on.
#[test]
fn neon_q6k_gives_back_all_64_values_in_every_place() {
    const ROWS: usize = 65;
    let values: Vec<[i8; 256]> = (0..ROWS)
        .map(|r| core::array::from_fn(|i| ((i + r) % 64) as i8 - 32))
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(packed).collect();
    let plain = dequantize_q6_k(&bytes).expect("65 super-blocks");
    for place in 0..256 {
        let mut x = [0.0f32; 256];
        x[place] = 1.0;
        let mut out = [f32::NAN; ROWS];
        q6k_f32_matvec4_neon_into(&bytes, &x, (256, ROWS), &mut out).expect("65 rows of 256");
        for (r, &got) in out.iter().enumerate() {
            let want = f32::from(values[r][place]);
            assert_eq!(got, want, "ARM kernel, row {r}, place {place}");
            assert_eq!(
                plain[r * 256 + place],
                want,
                "plain code, row {r}, place {place}"
            );
        }
    }
}
