use super::*;
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use crate::gguf::test_factory::GGUFBuilder;
use crate::quantize::iq4_nl::dequantize_iq4_nl;
use crate::quantize::{dequantize_f16, dequantize_iq4_xs, dequantize_q5_k, dequantize_q6_k};
use crate::qwen4_ple_gguf::decode_ple_conv1d;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const QTYPE_F16: u32 = 1;
const QTYPE_Q5_K: u32 = 13;
const QTYPE_Q6_K: u32 = 14;
const QTYPE_IQ4_NL: u32 = 20;
const QTYPE_IQ4_XS: u32 = 23;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("q4dt_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn f16_half_bytes(bits: [u8; 2], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let b = if i % 2 == 0 { bits } else { [0x00, 0x38] }; // 0.5
        out.extend_from_slice(&b);
    }
    out
}

fn q5k_block(seed: u8) -> Vec<u8> {
    let mut b = vec![0u8; 176];
    b[0..2].copy_from_slice(&[0x00, 0x3C]); // d = 1.0 (f16)
    b[2..4].copy_from_slice(&[0x00, 0x38]); // dmin = 0.5 (f16)
    for (i, slot) in b[4..16].iter_mut().enumerate() {
        *slot = (seed.wrapping_add(i as u8) & 0x3F).max(1);
    }
    for (i, slot) in b[16..176].iter_mut().enumerate() {
        *slot = seed.wrapping_mul(7).wrapping_add(i as u8);
    }
    b
}

fn q6k_block(seed: u8) -> Vec<u8> {
    let mut b = vec![0u8; 210];
    for (i, slot) in b[0..208].iter_mut().enumerate() {
        *slot = seed.wrapping_mul(5).wrapping_add(i as u8);
    }
    b[208..210].copy_from_slice(&[0x00, 0x38]); // d = 0.5 (f16)
    b
}

fn iq4_nl_block(seed: u8) -> Vec<u8> {
    let mut b = vec![0u8; 18];
    b[0..2].copy_from_slice(&[0x00, 0x38]); // d = 0.5 (f16)
    for (i, slot) in b[2..18].iter_mut().enumerate() {
        *slot = seed.wrapping_mul(11).wrapping_add(i as u8);
    }
    b
}

fn iq4_xs_block(seed: u8) -> Vec<u8> {
    let mut b = vec![0u8; 136];
    b[0..2].copy_from_slice(&[0x00, 0x38]); // d = 0.5 (f16)
    for (i, slot) in b[2..136].iter_mut().enumerate() {
        *slot = seed.wrapping_mul(13).wrapping_add(i as u8);
    }
    b
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[test]
fn qmat_row_f32_and_matvec_support_all_five_ud_q4km_dtypes() {
    type DeqFn = fn(&[u8]) -> crate::error::Result<Vec<f32>>;
    let cases: [(&str, u32, usize, Vec<u8>, DeqFn); 5] = [
        (
            "blk.1.ple_conv1d.weight",
            QTYPE_F16,
            8,
            [
                f16_half_bytes([0x00, 0x3C], 8),
                f16_half_bytes([0x00, 0x40], 8),
            ]
            .concat(),
            dequantize_f16,
        ),
        (
            "token_embd.weight",
            QTYPE_Q5_K,
            256,
            [q5k_block(1), q5k_block(2)].concat(),
            dequantize_q5_k,
        ),
        (
            "blk.0.ffn_down_shexp.weight",
            QTYPE_Q6_K,
            256,
            [q6k_block(3), q6k_block(4)].concat(),
            dequantize_q6_k,
        ),
        (
            "blk.0.iq4_nl.weight",
            QTYPE_IQ4_NL,
            32,
            [iq4_nl_block(5), iq4_nl_block(6)].concat(),
            dequantize_iq4_nl,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            QTYPE_IQ4_XS,
            256,
            [iq4_xs_block(7), iq4_xs_block(8)].concat(),
            dequantize_iq4_xs,
        ),
    ];

    for (name, qtype, cols, bytes, deq) in cases {
        let mat = QMat::new(name, qtype, &[2, cols as u64], &bytes).expect("construct QMat");
        assert_eq!((mat.rows(), mat.cols()), (2, cols));

        let expected = deq(&bytes).expect("reference dequantize");
        assert_eq!(expected.len(), 2 * cols);
        let r0 = mat.row_f32(0).expect("row_f32(0)");
        let r1 = mat.row_f32(1).expect("row_f32(1)");
        assert_eq!(r0, &expected[..cols], "{name} row 0 mismatch");
        assert_eq!(r1, &expected[cols..], "{name} row 1 mismatch");
        assert!(mat.row_f32(2).is_err(), "{name} out-of-range row must fail");

        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let mv = mat.matvec(&x).expect("matvec");
        assert!((mv[0] - dot(&r0, &x)).abs() < 1e-3, "{name} mv[0]");
        assert!((mv[1] - dot(&r1, &x)).abs() < 1e-3, "{name} mv[1]");

        // Wrong byte length must fail closed.
        assert!(QMat::new(name, qtype, &[2, cols as u64], &bytes[..bytes.len() - 1]).is_err());

        // QExperts slicing also works across all 5 dtypes.
        let exp = QExperts::new(name, qtype, &[2, 1, cols as u64], &bytes).expect("QExperts");
        assert_eq!(
            exp.expert(1).expect("expert 1").row_f32(0).expect("e1 r0"),
            r1
        );
    }
}

#[test]
fn decode_ple_conv1d_accepts_f16_from_split_reader() {
    let dir = TempDir::new("ple_f16");
    let p = dir.0.join("shard0.gguf");
    let raw = f16_half_bytes([0x00, 0x3C], 8); // 4 channels x kernel 2: alternating 1.0, 0.5
    let g = GGUFBuilder::new()
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 1)
        .add_f16_tensor("blk.1.ple_conv1d.weight", &[4, 2], &raw);
    fs::write(&p, g.build()).expect("write gguf");
    let r = Qwen4SplitReader::open(&[p]).expect("open reader");
    let got = decode_ple_conv1d(&r, "blk.1.ple_conv1d.weight", 4, 2).expect("decode f16 conv1d");
    assert_eq!(got, vec![1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5]);
}
