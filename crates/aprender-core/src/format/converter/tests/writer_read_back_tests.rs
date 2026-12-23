//! What a written model file gives back (contracts/model-file-writers-v1.yaml).
//! The bounds are those of the Lean theorems in `ProvableContracts/Theorems/Formats`.

use super::super::*;
use crate::format::v2::{AprV2Reader, TensorDType};
use crate::format::AprV2DequantExt;
use tempfile::TempDir;

const NAME: &str = "model.layers.0.mlp.up_proj.weight";
/// What the f32 steps of writer and reader may add to a bound that is proved over the reals.
const F32_STEPS: f32 = 1.0e-5;

/// `data` through `apr_convert` into an APR: declared type, stored bytes, numbers read back.
fn written(
    shape: &[usize],
    data: &[f32],
    quantize: Option<QuantizationType>,
) -> (TensorDType, Vec<u8>, Vec<f32>) {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.safetensors");
    let tensors = BTreeMap::from([(NAME.to_string(), (data.to_vec(), shape.to_vec()))]);
    save_safetensors(&src, &tensors).expect("source");
    let out = dir.path().join("o.apr");
    let options = ConvertOptions {
        quantize,
        ..Default::default()
    };
    apr_convert(&src, &out, options).expect("convert");
    let bytes = fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse");
    (
        reader.get_tensor(NAME).expect("entry").dtype,
        reader.get_tensor_data(NAME).expect("bytes").to_vec(),
        reader.get_tensor_as_f32(NAME).expect("numbers"),
    )
}

/// A wave with a largest size of its own in every 32 numbers, and both signs in each.
fn wave(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * 0.7).sin() * (1.0 + (i / 32 % 5) as f32))
        .collect()
}

fn max_abs(data: &[f32]) -> f32 {
    data.iter().fold(0.0, |a, v| a.max(v.abs()))
}

#[test]
fn written_bytes_are_as_long_as_the_declared_type_needs() {
    // 1024 fills every block, the others end in a short one.
    for n in [1024usize, 1025, 1055, 1279, 1300] {
        let blocks = |b: usize| n / b + usize::from(n % b != 0);
        for (quantize, dtype, need) in [
            (None, TensorDType::F32, 4 * n),
            (Some(QuantizationType::Fp16), TensorDType::F16, 2 * n),
            (Some(QuantizationType::Int8), TensorDType::AprQ8, 4 + n),
            (
                Some(QuantizationType::Int4),
                TensorDType::AprQ4,
                18 * blocks(32),
            ),
            (
                Some(QuantizationType::Q4K),
                TensorDType::Q4K,
                144 * blocks(256),
            ),
        ] {
            let (declared, bytes, back) = written(&[1, n], &wave(n), quantize);
            assert_eq!(declared, dtype, "{n} {quantize:?}");
            assert_eq!(bytes.len(), need, "{n} {quantize:?}");
            assert_eq!(back.len(), n, "{n} {quantize:?}");
        }
    }
}

#[test]
fn q4k_pads_every_row_to_whole_blocks() {
    let (dtype, bytes, _) = written(&[4, 300], &wave(1200), Some(QuantizationType::Q4K));
    assert_eq!(dtype, TensorDType::Q4K);
    assert_eq!(bytes.len(), 4 * 2 * 144);
    let (_, bytes, _) = written(&[4, 512], &wave(2048), Some(QuantizationType::Q4K));
    assert_eq!(bytes.len(), 2048 / 256 * 144);
}

#[test]
fn int8_is_half_a_step_off_and_exact_at_the_ends() {
    let data = wave(1300);
    let step = max_abs(&data) / 127.0;
    let (_, _, back) = written(&[1, 1300], &data, Some(QuantizationType::Int8));
    for (v, b) in data.iter().zip(&back) {
        assert!(
            (v - b).abs() <= step * (0.5 + F32_STEPS * 127.0),
            "{v} came back as {b}"
        );
    }
    for a in [3.0f32, -3.0, 0.0] {
        let (_, _, back) = written(&[1, 1024], &[a; 1024], Some(QuantizationType::Int8));
        assert!(
            back.iter().all(|b| (b - a).abs() <= a.abs() * F32_STEPS),
            "{a}: {}",
            back[0]
        );
    }
}

#[test]
fn int4_is_half_a_step_off_plus_the_loss_on_its_scale() {
    let data = wave(1300);
    let (_, bytes, back) = written(&[1, 1300], &data, Some(QuantizationType::Int4));
    for (k, (block, read)) in data.chunks(32).zip(back.chunks(32)).enumerate() {
        let scale = max_abs(block) / 7.0;
        let kept = f16_to_f32(u16::from_le_bytes([bytes[18 * k], bytes[18 * k + 1]]));
        assert!(
            (kept - scale).abs() <= scale / 2048.0 * 1.001,
            "scale {scale} kept as {kept}"
        );
        let bound = scale / 2.0 + 7.0 * (kept - scale).abs() + max_abs(block) * F32_STEPS;
        for (v, b) in block.iter().zip(read) {
            assert!(
                (v - b).abs() <= bound,
                "{v} came back as {b}, bound {bound}"
            );
        }
    }
}

/// The bound of `q4k_read_back`, worked out from the 256 numbers and the two kept steps.
#[test]
fn q4k_is_within_the_proved_bound() {
    let mut data = wave(1024);
    data[256..288].iter_mut().for_each(|v| *v = v.abs() + 0.25); // a part above zero
    data[512..768].iter_mut().for_each(|v| *v *= 1.0e-3); // small numbers
    data[768..1024].iter_mut().for_each(|v| *v = -1.0); // all equal
    let floor = 6.1e-5f32;
    let step = |f: &[f32]| {
        let top = f.iter().fold(0.0f32, |a, v| a.max(*v));
        if top > floor {
            top / 63.0
        } else {
            floor
        }
    };
    let bytes = quantize_q4_k(&data);
    let back = dequantize_q4_k_to_f32(&bytes, data.len());
    for (k, (block, read)) in data.chunks(256).zip(back.chunks(256)).enumerate() {
        let lo: Vec<f32> = block
            .chunks(32)
            .map(|p| p.iter().copied().fold(f32::MAX, f32::min))
            .collect();
        let hi: Vec<f32> = block
            .chunks(32)
            .map(|p| p.iter().copied().fold(f32::MIN, f32::max))
            .collect();
        let scales: Vec<f32> = lo
            .iter()
            .zip(&hi)
            .map(|(l, h)| if h - l > floor { (h - l) / 15.0 } else { floor })
            .collect();
        let offsets: Vec<f32> = lo.iter().map(|l| (-l).max(0.0)).collect();
        let (d, m) = (step(&scales), step(&offsets));
        let kept = |at: usize| {
            f16_to_f32(u16::from_le_bytes([
                bytes[144 * k + at],
                bytes[144 * k + at + 1],
            ]))
        };
        let header = 945.0 * (kept(0) - d).abs() + 63.0 * (kept(2) - m).abs();
        for (i, (v, b)) in block.iter().zip(read).enumerate() {
            let part = i / 32;
            let own = d * (scales[part] / d).round().min(63.0);
            let outside = 7.5 * d + m / 2.0 + lo[part].max(0.0);
            let bound = (own / 2.0).max(outside) + header + max_abs(block) * F32_STEPS;
            assert!(
                (v - b).abs() <= bound,
                "block {k}, {i}: {v} came back as {b}, bound {bound}"
            );
        }
    }
    assert_eq!(
        dequantize_q4_k_to_f32(&quantize_q4_k(&[0.0; 256]), 256),
        vec![0.0; 256]
    );
}

#[test]
fn half_precision_is_half_a_step_off_and_infinite_from_65520() {
    for e in 60u32..142 {
        for m in [
            0u32, 1, 0xFFF, 0x1000, 0x1001, 0x3000, 0x2F_FFFF, 0x7F_EFFF, 0x7F_FFFF,
        ] {
            let v = f32::from_bits(e << 23 | m);
            let b = f16_to_f32(f32_to_f16(v));
            let bound = (v / 2048.0).max(2f32.powi(-25));
            assert!((v - b).abs() <= bound, "{v} came back as {b}");
            assert_eq!(f32_to_f16(-v), f32_to_f16(v) | 0x8000);
            assert_eq!(
                f32_to_f16(v),
                trueno_quant::f32_to_f16(v),
                "not what the APR writer stores"
            );
        }
    }
    let tie = |bits: u32| f32_to_f16(f32::from_bits(bits));
    assert_eq!((tie(0x3F80_1000), tie(0x3F80_3000)), (0x3C00, 0x3C02));
    assert_eq!(
        (f32_to_f16(65519.996), f32_to_f16(65520.0)),
        (0x7BFF, 0x7C00)
    );
}
