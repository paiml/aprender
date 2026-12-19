use super::f16_normal_to_f32_bits;
use crate::inference::{simd_bf16_dot, simd_bf16_to_f32, simd_f16_to_f32};
use crate::sampling::argmax;

#[test]
fn test_f16_normal_to_f32_bits_exhaustive_all_65536() {
    let mut normals = 0usize;
    let mut specials = 0usize;
    for h in 0u16..=u16::MAX {
        let exp = (h >> 10) & 0x1f;
        let expected = half::f16::from_bits(h).to_f32();
        match f16_normal_to_f32_bits(h) {
            Some(bits) => {
                assert!(exp >= 1 && exp <= 30, "unexpected normal for h={h:#06x}");
                assert_eq!(
                    bits,
                    expected.to_bits(),
                    "bit mismatch for h={h:#06x}: got={bits:#010x} want={:#010x}",
                    expected.to_bits()
                );
                normals += 1;
            },
            None => {
                assert!(exp == 0 || exp == 31, "unexpected special for h={h:#06x}");
                specials += 1;
            },
        }
    }
    assert_eq!(normals, 61_440);
    assert_eq!(specials, 4_096);
}

#[test]
fn test_bookend_argmax_ties_nan_and_tails() {
    assert_eq!(argmax(&[]), 0);
    // All -inf -> last index wins (sampling::argmax convention)
    assert_eq!(argmax(&[f32::NEG_INFINITY; 7]), 6);
    // Exact tie across lanes -> last index wins
    assert_eq!(argmax(&[0.0, 5.0, 5.0, 5.0, 5.0, 5.0]), 5);
    // Max in scalar tail beyond multiple-of-4 -> last index wins
    assert_eq!(argmax(&[1.0, 2.0, 3.0, 4.0, 5.0, 9.5, 9.5]), 6);
}

#[test]
fn test_bookend_bf16_f16_and_dot_parity() {
    // BF16->F32 including non-multiple-of-8 tail (11 values) and odd trailing byte
    let vals: Vec<f32> = (-5..=5).map(|i| i as f32 * 0.5).collect();
    let mut bf16_bytes = Vec::new();
    for &v in &vals {
        let top16 = (v.to_bits() >> 16) as u16;
        bf16_bytes.extend_from_slice(&top16.to_le_bytes());
    }
    bf16_bytes.push(0xFF); // odd trailing byte must be ignored
    let dec_bf16 = simd_bf16_to_f32(&bf16_bytes);
    assert_eq!(dec_bf16.len(), vals.len());
    for (g, w) in dec_bf16.iter().zip(&vals) {
        assert_eq!(g.to_bits(), w.to_bits());
    }

    // BF16 dot product parity (unequal lengths -> min)
    let dot = simd_bf16_dot(&bf16_bytes, &bf16_bytes[..18]); // 9 elements
    let expected_dot: f32 = vals[..9].iter().map(|v| v * v).sum();
    assert!((dot - expected_dot).abs() < 1e-5);

    // F16->F32 including normal, zero, subnormal, -inf, +inf, NaN + tail
    let raw_f16: [u16; 9] = [
        0x3c00, // 1.0
        0xc000, // -2.0
        0x0000, // +0.0
        0x0001, // smallest subnormal
        0x7c00, // +inf
        0xfc00, // -inf
        0x7e00, // NaN
        0x3800, // 0.5
        0x4200, // 3.0 (tail)
    ];
    let f16_bytes: Vec<u8> = raw_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
    let dec_f16 = simd_f16_to_f32(&f16_bytes);
    assert_eq!(dec_f16.len(), raw_f16.len());
    for (i, (&got, &h)) in dec_f16.iter().zip(&raw_f16).enumerate() {
        let want = half::f16::from_bits(h).to_f32();
        if want.is_nan() {
            assert!(got.is_nan(), "expected NaN at {i}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "bit mismatch at {i}");
        }
    }
}
