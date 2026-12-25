//! The row-at-a-time dequantize-then-dot matmul (Q4_1, Q5_0, Q5_1, APR-Q4, APR-Q8) returns
//! the bits, and the errors, of the whole-tensor path it replaced. That path is kept here
//! as the reference: scalar decoders over the whole buffer, then one trueno matvec.

use crate::gguf::types::{
    APR_TYPE_Q4, APR_TYPE_Q8, GGUF_TYPE_Q4_1, GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1,
};
use crate::gguf::{OwnedQuantizedModel, OwnedQuantizedTensor};
use crate::quantize::f16_to_f32;

/// xorshift64: deterministic bytes and activations.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn activations(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| match i % 97 {
                13 => 0.0,
                14 => -0.0,
                _ => (self.next() % 20_001) as f32 / 1000.0 - 10.0,
            })
            .collect()
    }
}

fn half_at(data: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([data[at], data[at + 1]]))
}

/// The decoder each format had: one loop over every block of the tensor, value by value.
fn reference_blocks(qtype: u32, data: &[u8]) -> Vec<f32> {
    let block_bytes = block_bytes(qtype);
    let mut result = vec![0.0f32; data.len() / block_bytes * 32];
    for (b, block) in data.chunks_exact(block_bytes).enumerate() {
        let d = half_at(block, 0);
        let (min, high_at, quants_at) = match qtype {
            GGUF_TYPE_Q4_1 => (half_at(block, 2), None, 4),
            GGUF_TYPE_Q5_0 => (0.0, Some(2), 6),
            GGUF_TYPE_Q5_1 => (half_at(block, 2), Some(4), 8),
            _ => (0.0, None, 2),
        };
        let qh = high_at.map_or(0, |h| {
            u32::from_le_bytes([block[h], block[h + 1], block[h + 2], block[h + 3]])
        });
        for (i, &byte) in block[quants_at..].iter().enumerate() {
            let low = (byte & 0x0F) | ((((qh >> i) & 1) as u8) << 4);
            let high = (byte >> 4) | ((((qh >> (i + 16)) & 1) as u8) << 4);
            let value = |q: u8| match qtype {
                GGUF_TYPE_Q5_0 => d * f32::from(q as i8 - 16),
                APR_TYPE_Q4 => (f32::from(q) - 8.0) * d,
                _ => d * f32::from(q) + min,
            };
            let (low_at, high_at) = if qtype == APR_TYPE_Q4 {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + 16)
            };
            result[b * 32 + low_at] = value(low);
            result[b * 32 + high_at] = value(high);
        }
    }
    result
}

fn block_bytes(qtype: u32) -> usize {
    match qtype {
        GGUF_TYPE_Q4_1 => 20,
        GGUF_TYPE_Q5_0 => 22,
        GGUF_TYPE_Q5_1 => 24,
        _ => 18,
    }
}

fn reference_weights(t: &OwnedQuantizedTensor) -> Result<Vec<f32>, String> {
    let wanted = t.in_dim * t.out_dim;
    let bytes = block_bytes(t.qtype);
    match t.qtype {
        APR_TYPE_Q8 if t.data.len() < 4 => Ok(vec![0.0; wanted]),
        APR_TYPE_Q8 => {
            let scale = f32::from_le_bytes([t.data[0], t.data[1], t.data[2], t.data[3]]);
            let quants = t.data[4..].iter().take(wanted);
            Ok(quants.map(|&q| f32::from(q as i8) * scale).collect())
        },
        APR_TYPE_Q4 => {
            let mut w = reference_blocks(t.qtype, &t.data);
            w.truncate(wanted);
            Ok(w)
        },
        _ if t.data.len() % bytes != 0 => Err(format!(
            "Invalid shape: {} data length {} is not a multiple of block size {bytes}",
            label(t.qtype),
            t.data.len(),
        )),
        _ => Ok(reference_blocks(t.qtype, &t.data)),
    }
}

fn label(qtype: u32) -> &'static str {
    match qtype {
        GGUF_TYPE_Q4_1 => "Q4_1",
        GGUF_TYPE_Q5_0 => "Q5_0",
        GGUF_TYPE_Q5_1 => "Q5_1",
        APR_TYPE_Q4 => "APR-Q4",
        _ => "APR-Q8",
    }
}

fn reference_matmul(input: &[f32], t: &OwnedQuantizedTensor) -> Result<Vec<f32>, String> {
    let weights = reference_weights(t)?;
    let matrix = trueno::Matrix::from_vec(t.out_dim, t.in_dim, weights).map_err(|_| {
        format!(
            "Invalid shape: Failed to create weight matrix for {}",
            label(t.qtype)
        )
    })?;
    let mut out = Vec::new();
    for x in input.chunks_exact(t.in_dim) {
        let r = matrix
            .matvec(&trueno::Vector::from_slice(x))
            .expect("matvec");
        out.extend_from_slice(r.as_slice());
    }
    Ok(out)
}

/// Every NaN counts as one value: which operand's payload survives is the compiler's choice.
fn bits(values: &[f32]) -> Vec<u32> {
    let canonical = |v: &f32| if v.is_nan() { f32::NAN } else { *v }.to_bits();
    values.iter().map(canonical).collect()
}

fn assert_same(input: &[f32], t: &OwnedQuantizedTensor, what: &str) {
    let got = OwnedQuantizedModel::matmul_any(input, t).map_err(|e| e.to_string());
    let want = reference_matmul(input, t);
    let head = format!(
        "{} {}x{} seq {} {what}",
        label(t.qtype),
        t.out_dim,
        t.in_dim,
        input.len() / t.in_dim
    );
    match (got, want) {
        (Ok(got), Ok(want)) => assert_eq!(bits(&got), bits(&want), "{head}"),
        (got, want) => assert_eq!(got.err(), want.err(), "{head}"),
    }
}

/// Random payload; scales and minima are small normal halves, except that `odd_scales`
/// also draws infinities, NaNs, zeros and negatives.
fn tensor(
    rng: &mut Rng,
    qtype: u32,
    in_dim: usize,
    out_dim: usize,
    odd_scales: bool,
) -> OwnedQuantizedTensor {
    let half = |rng: &mut Rng| -> [u8; 2] {
        let normal = 0x2000 | (rng.next() as u16 & 0x07FF);
        let odd = [0x7C00, 0xFC00, 0x7E01, 0x0000, 0x8000, 0x0001, 0xB800];
        let pick = rng.next() as usize;
        if odd_scales && pick % 11 == 0 {
            odd[pick / 11 % odd.len()]
        } else {
            normal
        }
        .to_le_bytes()
    };
    let num_weights = in_dim * out_dim;
    let data = if qtype == APR_TYPE_Q8 {
        let mut data = 0.0173_f32.to_le_bytes().to_vec();
        data.extend((0..num_weights).map(|_| rng.next() as u8));
        data
    } else {
        let mut data = Vec::new();
        for _ in 0..num_weights.div_ceil(32) {
            let mut block: Vec<u8> = (0..block_bytes(qtype)).map(|_| rng.next() as u8).collect();
            block[..2].copy_from_slice(&half(rng));
            if matches!(qtype, GGUF_TYPE_Q4_1 | GGUF_TYPE_Q5_1) {
                block[2..4].copy_from_slice(&half(rng));
            }
            data.extend(block);
        }
        data
    };
    OwnedQuantizedTensor {
        data,
        in_dim,
        out_dim,
        qtype,
    }
}

const TYPES: [u32; 5] = [
    GGUF_TYPE_Q4_1,
    GGUF_TYPE_Q5_0,
    GGUF_TYPE_Q5_1,
    APR_TYPE_Q4,
    APR_TYPE_Q8,
];

#[test]
fn rowwise_dequant_matmul_equals_the_whole_tensor_path() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // (in_dim, out_dim, seq_len): one block, one row, several tasks, a row larger than a
    // task, the row count from which trueno's own matvec goes parallel, a batch of
    // activations on each side of both thresholds, and rows that do not start on a block.
    let shapes = [
        (32, 1, 1),
        (32, 7, 1),
        (64, 3, 2),
        (896, 40, 1),
        (896, 150, 1),
        (256, 600, 3),
        (1024, 33, 5),
        (32, 2047, 9),
        (32, 2100, 3),
        (288, 460, 40),
        (16_416, 9, 1),
        (32, 4200, 1),
        (48, 2, 1),
        (48, 4, 2),
        (8, 12, 1),
        (1, 32, 2),
    ];
    for qtype in TYPES {
        for (in_dim, out_dim, seq_len) in shapes {
            for odd_scales in [false, true] {
                let t = tensor(&mut rng, qtype, in_dim, out_dim, odd_scales);
                let input = rng.activations(in_dim * seq_len);
                assert_same(&input, &t, "well-formed");
            }
        }
    }
}

#[test]
fn rowwise_dequant_matmul_keeps_the_malformed_outcomes() {
    let mut rng = Rng(42);
    for qtype in TYPES {
        let base = tensor(&mut rng, qtype, 64, 5, false);
        let input = rng.activations(64 * 2);
        let len = base.data.len();
        for new_len in [1, 3, 4, len - block_bytes(qtype), len - 1, len + 1] {
            let mut t = base.clone();
            t.data.resize(new_len, 0x5A);
            assert_same(&input, &t, &format!("{new_len} of {len} bytes"));
        }
        let mut t = base.clone();
        t.data.extend_from_slice(&base.data[..block_bytes(qtype)]);
        assert_same(&input, &t, "one block too many");
        // A shape whose rows straddle blocks and whose weights do not fill the last one.
        let straddle = tensor(&mut rng, qtype, 48, 3, false);
        assert_same(&rng.activations(48), &straddle, "partial last block");
        // Fewer activations than one row: no output. A partial second row: ignored.
        assert_same(&input[..63], &base, "short input");
        assert_same(&input[..70], &base, "ragged input");
        assert_same(&[], &base, "empty input");
    }
}
