//! The row-parallel Q2_K / Q3_K matvec returns the bits, and the errors, of the path it
//! replaced, kept here as the reference: dequantize the whole tensor, then a serial
//! left-to-right dot per row.

use crate::gguf::types::{GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K};
use crate::gguf::{OwnedQuantizedModel, OwnedQuantizedTensor};
use crate::quantize::read_f16;

fn block_bytes(qtype: u32) -> usize {
    if qtype == GGUF_TYPE_Q2_K {
        84
    } else {
        110
    }
}

fn reference_q2_k(block: &[u8], result: &mut Vec<f32>) {
    let (scales, qs) = (&block[..16], &block[16..80]);
    let d = read_f16(&block[80..82]);
    let dmin = read_f16(&block[82..84]);
    let mut is = 0;
    for group in 0..2 {
        let chunk = &qs[group * 32..group * 32 + 32];
        for shift in [0u8, 2, 4, 6] {
            for half in [&chunk[..16], &chunk[16..]] {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                for &q in half {
                    result.push(dl * f32::from((q >> shift) & 0x03) - ml);
                }
            }
        }
    }
}

fn reference_q3_k(block: &[u8], result: &mut Vec<f32>) {
    let (hmask, qs, raw) = (&block[..32], &block[32..96], &block[96..108]);
    let d_all = read_f16(&block[108..110]);
    for g in 0..16 {
        // Scale g: its low 4 bits are packed two per byte in raw[..8], its high 2 bits four
        // per byte in raw[8..].
        let low = if g < 8 {
            raw[g] & 0x0F
        } else {
            raw[g - 8] >> 4
        };
        let high = (raw[8 + g % 4] >> (g / 4 * 2)) & 3;
        let dl = d_all * (f32::from((low | (high << 4)) as i8) - 32.0);
        let (half, blk) = (g / 8, g / 2);
        for i in 0..16 {
            let idx = i + 16 * (g % 2);
            let low = ((qs[half * 32 + idx] >> (blk % 4 * 2)) & 3) as i8;
            let high = if hmask[idx] & (1 << blk) == 0 { 4 } else { 0 };
            result.push(dl * f32::from(low - high));
        }
    }
}

fn reference_matvec(x: &[f32], t: &OwnedQuantizedTensor) -> Result<Vec<f32>, String> {
    let bytes = block_bytes(t.qtype);
    let label = if t.qtype == GGUF_TYPE_Q2_K {
        "Q2_K"
    } else {
        "Q3_K"
    };
    if t.data.len() % bytes != 0 {
        return Err(format!(
            "Invalid shape: {label} data length {} is not a multiple of super-block size {bytes}",
            t.data.len()
        ));
    }
    let mut weights = Vec::new();
    for block in t.data.chunks_exact(bytes) {
        if t.qtype == GGUF_TYPE_Q2_K {
            reference_q2_k(block, &mut weights);
        } else {
            reference_q3_k(block, &mut weights);
        }
    }
    let (in_dim, out_dim) = (t.in_dim, t.out_dim);
    if weights.len() < in_dim * out_dim {
        return Err(format!(
            "Invalid shape: dequantized weight has {} values, needs {} for {out_dim}x{in_dim}",
            weights.len(),
            in_dim * out_dim
        ));
    }
    Ok(weights
        .chunks_exact(in_dim)
        .take(out_dim)
        .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect())
}

fn assert_same(input: &[f32], t: &OwnedQuantizedTensor, what: &str) {
    let bits = |v: Vec<f32>| -> Vec<u32> {
        v.iter()
            .map(|v| if v.is_nan() { f32::NAN } else { *v }.to_bits())
            .collect()
    };
    let got = OwnedQuantizedModel::matmul_any(input, t)
        .map(bits)
        .map_err(|e| e.to_string());
    let want: Result<Vec<Vec<f32>>, String> = input
        .chunks_exact(t.in_dim)
        .map(|x| reference_matvec(x, t))
        .collect();
    let want = want.map(|rows| bits(rows.concat()));
    assert_eq!(
        got, want,
        "type {} {}x{} {what}",
        t.qtype, t.out_dim, t.in_dim
    );
}

/// xorshift64 bytes; the two trailing halves (scale, and `dmin` for Q2_K) stay finite
/// unless `raw_scales`.
fn tensor(
    state: &mut u64,
    qtype: u32,
    in_dim: usize,
    out_dim: usize,
    raw_scales: bool,
) -> OwnedQuantizedTensor {
    let mut byte = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as u8
    };
    let bytes = block_bytes(qtype);
    let mut data: Vec<u8> = (0..(in_dim * out_dim).div_ceil(256) * bytes)
        .map(|_| byte())
        .collect();
    if !raw_scales {
        for block in data.chunks_exact_mut(bytes) {
            block[bytes - 1] = 0x20 | (block[bytes - 1] & 0x07);
            if qtype == GGUF_TYPE_Q2_K {
                block[bytes - 3] = 0x20 | (block[bytes - 3] & 0x07);
            }
        }
    }
    OwnedQuantizedTensor {
        data,
        in_dim,
        out_dim,
        qtype,
    }
}

fn activations(state: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state % 20_001) as f32 / 1000.0 - 10.0
        })
        .collect()
}

#[test]
fn super_block_matvec_equals_the_whole_tensor_path() {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    // Whole-tensor path: one super-block, a few rows, rows that straddle super-blocks. Row
    // tasks: a full last task and a partial one, a batch of activations.
    let shapes = [
        (256, 1, 1),
        (256, 3, 1),
        (512, 9, 1),
        (1024, 65, 1),
        (1024, 64, 1),
        (1536, 40, 3),
        (128, 6, 1),
        (384, 96, 2),
    ];
    for qtype in [GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K] {
        for (in_dim, out_dim, seq_len) in shapes {
            for raw_scales in [false, true] {
                let t = tensor(&mut state, qtype, in_dim, out_dim, raw_scales);
                let input = activations(&mut state, in_dim * seq_len);
                assert_same(&input, &t, "well-formed");
            }
        }
    }
}

#[test]
fn super_block_matvec_keeps_the_edge_outcomes() {
    let mut state = 7;
    for qtype in [GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K] {
        let bytes = block_bytes(qtype);
        let base = tensor(&mut state, qtype, 512, 75, false);
        let x = activations(&mut state, 512);
        let len = base.data.len();
        for new_len in [1, bytes, len - bytes, len - 1, len + 1, len + bytes] {
            let mut t = base.clone();
            t.data.resize(new_len, 0x5A);
            assert_same(&x, &t, &format!("{new_len} of {len} bytes"));
        }
        // A zero scale makes every product a signed zero; the sign of the sum must hold.
        let mut zeros = base.clone();
        for block in zeros.data.chunks_exact_mut(bytes) {
            block[bytes - 4..].fill(0);
        }
        assert_same(&vec![-1.0; 512], &zeros, "signed zeros");
        assert_same(&vec![0.0; 512], &base, "zero input");
        assert_same(&vec![-0.0; 512], &base, "negative zero input");
    }
}
