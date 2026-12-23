//! Quantize command implementation

use crate::cli::logging::log;
use crate::cli::LogLevel;
use crate::config::{QuantMethod, QuantizeArgs};
use crate::quant::{quantize_tensor, QuantGranularity, QuantMode, QuantizedTensor};
use safetensors::SafeTensors;
use std::collections::HashMap;

/// Load and deserialize a SafeTensors model from disk.
fn load_safetensors(args: &QuantizeArgs) -> Result<Vec<u8>, String> {
    std::fs::read(&args.model).map_err(|e| format!("Failed to read model file: {e}"))
}

/// Serialize quantized tensors and write to output path (JSON format).
fn save_quantized_json(
    quantized_tensors: &HashMap<String, QuantizedTensor>,
    args: &QuantizeArgs,
) -> Result<(), String> {
    let output_data = serde_json::to_vec_pretty(quantized_tensors)
        .map_err(|e| format!("Failed to serialize: {e}"))?;

    std::fs::write(&args.output, &output_data)
        .map_err(|e| format!("Failed to write output: {e}"))?;

    Ok(())
}

/// Serialize quantized tensors to SafeTensors format with I8 dtype + scale tensors.
///
/// For each tensor `name`, outputs:
/// - `name` → I8 data (the quantized weights)
/// - `name.__scale` → F32 scale factors (per-tensor or per-channel)
/// - `name.__zero_point` → I32 zero points (asymmetric mode only; omitted for symmetric)
///
/// Asymmetric dequantization: `value = (i32::from(byte_as_i8) + 128 - zero_point) * scale`,
/// with one scale and zero point per tensor, or per first-dimension channel with
/// `--per-channel` (also for 4-bit).
fn save_quantized_safetensors(
    quantized_tensors: &HashMap<String, QuantizedTensor>,
    args: &QuantizeArgs,
) -> Result<(), String> {
    use safetensors::tensor::{Dtype, TensorView};

    // Collect data buffers that live long enough for TensorView references
    let mut i8_buffers: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
    let mut scale_buffers: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
    let mut zp_buffers: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();

    for (name, qt) in quantized_tensors {
        // I8 data: reinterpret i8 as u8 for safetensors byte storage
        let i8_bytes: Vec<u8> = qt.data.iter().map(|&v| v as u8).collect();
        i8_buffers.push((name.clone(), i8_bytes, qt.shape.clone()));

        // Scale factors as F32
        let scale_name = format!("{name}.__scale");
        let scale_bytes: Vec<u8> = qt.params.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let scale_shape = vec![qt.params.scales.len()];
        scale_buffers.push((scale_name, scale_bytes, scale_shape));

        if !qt.params.zero_points.is_empty() {
            let zp_bytes: Vec<u8> =
                qt.params.zero_points.iter().flat_map(|z| z.to_le_bytes()).collect();
            let zp_shape = vec![qt.params.zero_points.len()];
            zp_buffers.push((format!("{name}.__zero_point"), zp_bytes, zp_shape));
        }
    }

    // Build TensorViews
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::new();

    for (name, bytes, shape) in &i8_buffers {
        let view = TensorView::new(Dtype::I8, shape.clone(), bytes)
            .map_err(|e| format!("Failed to create I8 TensorView for {name}: {e}"))?;
        views.push((name.as_str(), view));
    }

    for (name, bytes, shape) in &scale_buffers {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes)
            .map_err(|e| format!("Failed to create F32 TensorView for {name}: {e}"))?;
        views.push((name.as_str(), view));
    }

    for (name, bytes, shape) in &zp_buffers {
        let view = TensorView::new(Dtype::I32, shape.clone(), bytes)
            .map_err(|e| format!("Failed to create I32 TensorView for {name}: {e}"))?;
        views.push((name.as_str(), view));
    }

    // Metadata
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert("quantization".to_string(), format!("int{}", args.bits));
    metadata.insert("method".to_string(), format!("{:?}", args.method).to_lowercase());
    metadata.insert("num_tensors".to_string(), quantized_tensors.len().to_string());

    let safetensor_bytes =
        crate::io::serialize_with_ordered_metadata(views, &metadata).map_err(|e| e.to_string())?;

    std::fs::write(&args.output, safetensor_bytes)
        .map_err(|e| format!("Failed to write output: {e}"))?;

    Ok(())
}

/// Validate and convert CLI arguments to quant module types.
fn resolve_quant_params(args: &QuantizeArgs) -> Result<(QuantMode, QuantGranularity), String> {
    if args.bits != 4 && args.bits != 8 {
        return Err(format!("Unsupported bit width: {}. Use 4 or 8.", args.bits));
    }

    let mode = match args.method {
        QuantMethod::Symmetric => QuantMode::Symmetric,
        QuantMethod::Asymmetric => QuantMode::Asymmetric,
    };

    let granularity =
        if args.per_channel { QuantGranularity::PerChannel } else { QuantGranularity::PerTensor };

    Ok((mode, granularity))
}

/// Byte-size tracking for compression ratio computation.
struct ByteAccumulator {
    original: usize,
    quantized: usize,
}

impl ByteAccumulator {
    fn new() -> Self {
        Self { original: 0, quantized: 0 }
    }

    fn compression_ratio(&self) -> f64 {
        if self.quantized > 0 {
            self.original as f64 / self.quantized as f64
        } else {
            1.0
        }
    }
}

/// Quantize a single F32 tensor and return the result with byte accounting.
fn quantize_single_tensor(
    tensor: &safetensors::tensor::TensorView<'_>,
    granularity: QuantGranularity,
    mode: QuantMode,
    bits: u8,
) -> (QuantizedTensor, usize) {
    let shape: Vec<usize> = tensor.shape().to_vec();
    let num_elements: usize = shape.iter().product();
    let original_bytes = num_elements * 4; // 4 bytes per f32

    let bytes = tensor.data();
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    let quantized = quantize_tensor(&values, &shape, granularity, mode, bits);
    (quantized, original_bytes)
}

/// Log verbose details about quantization arguments.
fn log_quant_args(args: &QuantizeArgs, level: LogLevel) {
    log(level, LogLevel::Verbose, &format!("  Method: {:?}", args.method));
    log(level, LogLevel::Verbose, &format!("  Per-channel: {}", args.per_channel));
    log(level, LogLevel::Verbose, &format!("  Output: {}", args.output.display()));
}

/// Report skipped non-F32 tensors, or fail if no F32 tensor was quantized.
fn report_skipped_tensors(mut skipped: Vec<String>, quantized_count: usize) -> Result<(), String> {
    if skipped.is_empty() {
        return Ok(());
    }
    skipped.sort();
    let list = skipped.join(", ");
    if quantized_count == 0 {
        return Err(format!("No F32 tensor to quantize; skipped non-F32 tensors: {list}"));
    }
    eprintln!("Warning: {} non-F32 tensor(s) not in output: {list}", skipped.len());
    Ok(())
}

pub fn run_quantize(args: QuantizeArgs, level: LogLevel) -> Result<(), String> {
    if args.calibration_data.is_some() {
        return Err(String::from(concat!(
            "--calibration-data is not implemented; scales come from the tensors themselves, ",
            "so run without it",
        )));
    }

    log(
        level,
        LogLevel::Normal,
        &format!("Quantizing {} to {}-bit", args.model.display(), args.bits),
    );

    log_quant_args(&args, level);

    let (mode, granularity) = resolve_quant_params(&args)?;

    let data = load_safetensors(&args)?;
    let tensors =
        SafeTensors::deserialize(&data).map_err(|e| format!("Failed to parse safetensors: {e}"))?;

    let mut quantized_tensors: HashMap<String, QuantizedTensor> = HashMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut bytes = ByteAccumulator::new();

    for name in tensors.names() {
        let tensor =
            tensors.tensor(name).map_err(|e| format!("Failed to get tensor {name}: {e}"))?;

        if tensor.dtype() != safetensors::tensor::Dtype::F32 {
            skipped.push(format!("{name} ({:?})", tensor.dtype()));
            continue;
        }

        let (quantized, original_bytes) =
            quantize_single_tensor(&tensor, granularity, mode, args.bits);
        bytes.original += original_bytes;
        bytes.quantized += quantized.memory_bytes();

        log(
            level,
            LogLevel::Verbose,
            &format!(
                "  Quantized {}: {:?} -> {} bytes",
                name,
                tensor.shape(),
                quantized.memory_bytes()
            ),
        );

        quantized_tensors.insert((*name).to_string(), quantized);
    }

    report_skipped_tensors(skipped, quantized_tensors.len())?;

    if args.safetensors {
        save_quantized_safetensors(&quantized_tensors, &args)?;
    } else {
        save_quantized_json(&quantized_tensors, &args)?;
    }

    log(
        level,
        LogLevel::Normal,
        &format!(
            "Quantization complete: {} tensors, {:.1}x compression",
            quantized_tensors.len(),
            bytes.compression_ratio()
        ),
    );
    log(level, LogLevel::Normal, &format!("  Output: {}", args.output.display()));

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};

    /// Create a minimal safetensors file with known F32 data for testing.
    fn create_test_safetensors(path: &std::path::Path) {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![8, 8], &bytes).unwrap();
        let views = vec![("test_weight", view)];
        let serialized = safetensors::serialize(views, None::<HashMap<String, String>>).unwrap();
        std::fs::write(path, serialized).unwrap();
    }

    #[test]
    fn test_wasm002_quantize_safetensors_int8_output() {
        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("model.safetensors");
        let output_path = dir.path().join("model_int8.safetensors");

        create_test_safetensors(&input_path);

        let args = QuantizeArgs {
            model: input_path,
            output: output_path.clone(),
            bits: 8,
            method: crate::config::QuantMethod::Symmetric,
            per_channel: false,
            calibration_data: None,
            safetensors: true,
        };

        run_quantize(args, crate::cli::LogLevel::Quiet).expect("quantize should succeed");

        // Verify output is valid safetensors with I8 tensors
        let data = std::fs::read(&output_path).unwrap();
        let tensors = SafeTensors::deserialize(&data).unwrap();

        // Should have weight tensor (I8) and scale tensor (F32)
        let names: Vec<&str> = tensors.names().into_iter().collect();
        assert!(names.contains(&"test_weight"), "Must contain weight tensor");
        assert!(names.contains(&"test_weight.__scale"), "Must contain scale tensor");

        // Verify dtype
        let weight = tensors.tensor("test_weight").unwrap();
        assert_eq!(weight.dtype(), Dtype::I8);
        assert_eq!(weight.shape(), &[8, 8]);
        assert_eq!(weight.data().len(), 64); // 64 i8 values = 64 bytes

        let scale = tensors.tensor("test_weight.__scale").unwrap();
        assert_eq!(scale.dtype(), Dtype::F32);
    }

    #[test]
    fn test_wasm002_quantize_safetensors_compression() {
        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("model.safetensors");
        let output_path = dir.path().join("model_int8.safetensors");

        create_test_safetensors(&input_path);

        let args = QuantizeArgs {
            model: input_path.clone(),
            output: output_path.clone(),
            bits: 8,
            method: crate::config::QuantMethod::Symmetric,
            per_channel: false,
            calibration_data: None,
            safetensors: true,
        };

        run_quantize(args, crate::cli::LogLevel::Quiet).expect("quantize");

        let input_size = std::fs::metadata(&input_path).unwrap().len();
        let output_size = std::fs::metadata(&output_path).unwrap().len();

        // Int8 should be significantly smaller than F32 (roughly 4x)
        assert!(
            output_size < input_size,
            "Int8 output ({output_size}) must be smaller than F32 input ({input_size})"
        );
    }

    #[test]
    fn test_wasm002_quantize_json_still_works() {
        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("model.safetensors");
        let output_path = dir.path().join("model_int8.json");

        create_test_safetensors(&input_path);

        let args = QuantizeArgs {
            model: input_path,
            output: output_path.clone(),
            bits: 8,
            method: crate::config::QuantMethod::Symmetric,
            per_channel: false,
            calibration_data: None,
            safetensors: false,
        };

        run_quantize(args, crate::cli::LogLevel::Quiet).expect("quantize");

        // Verify JSON output still works
        let json = std::fs::read_to_string(&output_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(parsed.is_object());
        assert!(parsed.get("test_weight").is_some());
    }

    fn write_st(path: &std::path::Path, entries: &[(&str, Dtype, &[usize], &[u8])]) {
        let views: Vec<_> = entries
            .iter()
            .map(|&(n, dt, sh, b)| (n, TensorView::new(dt, sh.to_vec(), b).unwrap()))
            .collect();
        let data = safetensors::serialize(views, None::<HashMap<String, String>>).unwrap();
        std::fs::write(path, data).unwrap();
    }

    fn q_args(m: &std::path::Path, o: &std::path::Path, method: QuantMethod) -> QuantizeArgs {
        QuantizeArgs {
            model: m.to_path_buf(),
            output: o.to_path_buf(),
            bits: 8,
            method,
            per_channel: false,
            calibration_data: None,
            safetensors: true,
        }
    }

    #[test]
    fn test_quantize_safetensors_asymmetric_round_trip() {
        // 10 -> q 232 -> 10.00784 (scale 11/255, zp 0); -1 -> q 0 -> -1.00392 (4/255, zp 64)
        let dir = tempfile::tempdir().unwrap();
        let (inp, out) = (dir.path().join("in.st"), dir.path().join("out.st"));
        let pos: Vec<u8> = [10.0f32, 11.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let mix: Vec<u8> = [-1.0f32, 3.0].into_iter().flat_map(f32::to_le_bytes).collect();
        write_st(&inp, &[("positive", Dtype::F32, &[2], &pos), ("mixed", Dtype::F32, &[2], &mix)]);
        run_quantize(q_args(&inp, &out, QuantMethod::Asymmetric), LogLevel::Quiet).unwrap();
        let raw = std::fs::read(&out).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        for (name, orig, exp_s, exp_zp) in [
            ("positive", [10.0f32, 11.0], 11.0 / 255.0, 0i32),
            ("mixed", [-1.0f32, 3.0], 4.0 / 255.0, 64i32),
        ] {
            let w = st.tensor(name).unwrap();
            let s = st.tensor(&format!("{name}.__scale")).unwrap();
            let z = st.tensor(&format!("{name}.__zero_point")).unwrap();
            assert_eq!((w.dtype(), s.dtype(), z.dtype()), (Dtype::I8, Dtype::F32, Dtype::I32));
            assert_eq!((w.shape(), s.shape(), z.shape()), (&[2][..], &[1][..], &[1][..]));
            let scale = f32::from_le_bytes(s.data().try_into().unwrap());
            let zp = i32::from_le_bytes(z.data().try_into().unwrap());
            assert!((scale - exp_s).abs() < 1e-6 && zp == exp_zp, "{name}: ({scale}, {zp})");
            for (&b, x) in w.data().iter().zip(orig) {
                let got = (i32::from(b as i8) + 128 - zp) as f32 * scale;
                assert!((got - x).abs() <= scale / 2.0, "{name}: {x} -> {got}");
            }
        }
    }

    #[test]
    fn test_quantize_safetensors_symmetric_has_no_zero_point() {
        let dir = tempfile::tempdir().unwrap();
        let (inp, out) = (dir.path().join("in.st"), dir.path().join("out.st"));
        write_st(&inp, &[("w", Dtype::F32, &[1], &1.0f32.to_le_bytes())]);
        run_quantize(q_args(&inp, &out, QuantMethod::Symmetric), LogLevel::Quiet).unwrap();
        let raw = std::fs::read(&out).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        assert!(!st.names().is_empty() && st.names().iter().all(|n| !n.ends_with("__zero_point")));
    }

    #[test]
    fn test_quantize_rejects_calibration_data() {
        let dir = tempfile::tempdir().unwrap();
        let (inp, out) = (dir.path().join("in.st"), dir.path().join("out.st"));
        write_st(&inp, &[("w", Dtype::F32, &[1], &1.0f32.to_le_bytes())]);
        let mut args = q_args(&inp, &out, QuantMethod::Symmetric);
        args.calibration_data = Some(dir.path().join("cal.json"));
        let err = run_quantize(args, LogLevel::Quiet).unwrap_err();
        assert!(err.contains("--calibration-data") && !out.exists(), "{err}");
    }

    #[test]
    fn test_quantize_skips_non_f32_and_errors_if_none() {
        let dir = tempfile::tempdir().unwrap();
        let (f32_b, i64_b) = (1.0f32.to_le_bytes(), 1i64.to_le_bytes());
        let (in1, out1) = (dir.path().join("m.st"), dir.path().join("m_out.st"));
        write_st(&in1, &[("w", Dtype::F32, &[1], &f32_b), ("ids", Dtype::I64, &[1], &i64_b)]);
        run_quantize(q_args(&in1, &out1, QuantMethod::Symmetric), LogLevel::Quiet).unwrap();
        let raw = std::fs::read(&out1).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        assert!(st.names().contains(&"w") && st.names().contains(&"w.__scale"));
        assert!(!st.names().iter().any(|n| n.starts_with("ids")));
        let (in2, out2) = (dir.path().join("i.st"), dir.path().join("i_out.st"));
        write_st(&in2, &[("ids", Dtype::I64, &[1], &i64_b)]);
        let res = run_quantize(q_args(&in2, &out2, QuantMethod::Symmetric), LogLevel::Quiet);
        assert!(res.unwrap_err().contains("No F32") && !out2.exists());
    }
}
