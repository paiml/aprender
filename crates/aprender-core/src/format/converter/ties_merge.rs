// ============================================================================
// TIES (Trim, Elect Sign, Merge)
// ============================================================================

/// TIES merge: Trim, Elect Sign, Merge.
///
/// 1. Compute task vectors: delta_i = model_i - base
/// 2. Trim: zero elements where |delta| < density * max(|delta|) per tensor
/// 3. Elect sign: majority vote across models per element
/// 4. Merge: average values agreeing with elected sign
/// 5. Result: base + merged_delta
fn ties_merge(
    base_tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    task_models: &[BTreeMap<String, (Vec<f32>, Vec<usize>)>],
    density: f32,
) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let mut merged = BTreeMap::new();

    for (name, (base_data, shape)) in base_tensors {
        // Step 1: Compute task vectors (deltas)
        let deltas: Vec<Vec<f32>> = task_models
            .iter()
            .map(|model| {
                let (model_data, _) = model.get(name).expect("validated above");
                model_data
                    .iter()
                    .zip(base_data.iter())
                    .map(|(&m, &b)| m - b)
                    .collect()
            })
            .collect();

        // Step 2: Trim small values per delta
        let trimmed: Vec<Vec<f32>> = deltas
            .iter()
            .map(|delta| ties_trim(delta, density))
            .collect();

        // Step 3 + 4: Elect sign and merge
        let merged_delta = ties_elect_and_merge(&trimmed, base_data.len());

        // Step 5: base + merged_delta
        let result: Vec<f32> = base_data
            .iter()
            .zip(merged_delta.iter())
            .map(|(&b, &d)| b + d)
            .collect();

        merged.insert(name.clone(), (result, shape.clone()));
    }

    merged
}

/// Trim elements with magnitude below density * max(|delta|).
fn ties_trim(delta: &[f32], density: f32) -> Vec<f32> {
    let max_abs = delta.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

    if max_abs < 1e-12 {
        return vec![0.0; delta.len()];
    }

    let threshold = density * max_abs;
    delta
        .iter()
        .map(|&x| if x.abs() >= threshold { x } else { 0.0 })
        .collect()
}

/// Elect sign per element (majority vote) and merge agreeing values.
/// Elect the sign (positive or negative) for element `i` across trimmed deltas.
/// Returns `true` if the elected sign is positive.
fn ties_elect_sign(trimmed_deltas: &[Vec<f32>], i: usize) -> bool {
    let mut pos_count = 0i32;
    let mut neg_count = 0i32;
    for delta in trimmed_deltas {
        let val = delta[i];
        if val > 0.0 {
            pos_count += 1;
        } else if val < 0.0 {
            neg_count += 1;
        }
    }
    pos_count >= neg_count
}

/// Sum values that agree with the elected sign, returning (sum, count).
fn ties_sum_agreeing(trimmed_deltas: &[Vec<f32>], i: usize, elected_positive: bool) -> (f32, u32) {
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for delta in trimmed_deltas {
        let val = delta[i];
        let agrees = (elected_positive && val > 0.0) || (!elected_positive && val < 0.0);
        if agrees {
            sum += val;
            count += 1;
        }
    }
    (sum, count)
}

fn ties_elect_and_merge(trimmed_deltas: &[Vec<f32>], len: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; len];
    let num_models = trimmed_deltas.len();

    for i in 0..len {
        let elected_positive = ties_elect_sign(trimmed_deltas, i);
        let (sum, count) = ties_sum_agreeing(trimmed_deltas, i, elected_positive);

        if count > 0 {
            // Scale by num_models (not count) to preserve magnitude relative to all models
            result[i] = sum / num_models as f32;
        }
    }

    result
}

// ============================================================================
// DARE (Drop And Rescale)
// ============================================================================

/// DARE merge: Drop And Rescale.
///
/// 1. Compute task vectors: delta_i = model_i - base
/// 2. Randomly drop elements with probability `drop_rate` (using seeded RNG)
/// 3. Rescale remaining by 1/(1 - drop_rate)
/// 4. Average rescaled deltas (with optional weights)
/// 5. Result: base + avg(rescaled_deltas)
fn dare_merge(
    base_tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    task_models: &[BTreeMap<String, (Vec<f32>, Vec<usize>)>],
    drop_rate: f32,
    seed: u64,
    weights: Option<&[f32]>,
) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let mut merged = BTreeMap::new();
    let rescale = 1.0 / (1.0 - drop_rate);
    let num_models = task_models.len();

    // Equal weights if not specified
    let default_weights: Vec<f32> = vec![1.0 / num_models as f32; num_models];
    let w = weights.unwrap_or(&default_weights);

    // Each tensor gets its own RNG seeded from base seed + tensor index
    // to ensure determinism independent of tensor iteration order
    for (tensor_idx, (name, (base_data, shape))) in base_tensors.iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(seed.wrapping_add(tensor_idx as u64));

        let mut merged_delta = vec![0.0f32; base_data.len()];

        for (model_idx, model_tensors) in task_models.iter().enumerate() {
            let (model_data, _) = model_tensors.get(name).expect("validated above");
            let weight = w[model_idx];

            for (i, (&m_val, &b_val)) in model_data.iter().zip(base_data.iter()).enumerate() {
                let delta = m_val - b_val;
                // Drop with probability drop_rate; keep with probability (1 - drop_rate)
                let keep: bool = rng.random::<f32>() >= drop_rate;
                if keep {
                    merged_delta[i] += delta * rescale * weight;
                }
            }
        }

        // Result: base + merged_delta
        let result: Vec<f32> = base_data
            .iter()
            .zip(merged_delta.iter())
            .map(|(&b, &d)| b + d)
            .collect();

        merged.insert(name.clone(), (result, shape.clone()));
    }

    merged
}

/// The second model's share in a two-model SLERP. The first weight belongs to
/// the first model; a single weight `w` means `w` and `1 - w`.
fn slerp_t(weights: Option<&[f32]>) -> Result<f32> {
    let t = match weights {
        None => 0.5,
        Some(&[first]) => 1.0 - f64::from(first),
        Some(&[a, b]) if a >= 0.0 && b >= 0.0 && a.is_finite() && b.is_finite() => {
            f64::from(b) / (f64::from(a) + f64::from(b))
        }
        _ => f64::NAN,
    };
    if (0.0..=1.0).contains(&t) {
        return Ok(t as f32);
    }
    Err(format!("SLERP weights must be non-negative and not all zero: {weights:?}").into())
}

/// Validate and normalize optional share weights (`MultiSlerp`, `Sce`).
fn checked_share_weights(weights: Option<&[f32]>, n: usize) -> Result<Vec<f32>> {
    let Some(w) = weights else {
        return Ok(vec![1.0 / n as f32; n]);
    };
    let sum: f64 = w.iter().map(|&x| f64::from(x)).sum();
    if w.len() != n
        || w.iter().any(|x| !x.is_finite() || *x < 0.0)
        || !(sum > 0.0 && sum.is_finite())
    {
        return Err(format!(
            "Merge weights must be {n} non-negative finite numbers with positive sum: {w:?}"
        )
        .into());
    }
    Ok(w.iter().map(|&x| (f64::from(x) / sum) as f32).collect())
}

/// Validate optional per-model delta scale factors (`Dare`, `Della`): refuse
/// only wrong length or non-finite values, keeping valid scales unchanged.
fn checked_scale_weights(weights: Option<&[f32]>, n: usize) -> Result<()> {
    let Some(w) = weights else {
        return Ok(());
    };
    if w.len() != n || w.iter().any(|x| !x.is_finite()) {
        return Err(format!("Merge weights must be {n} finite scale factors: {w:?}").into());
    }
    Ok(())
}

/// Run MultiSLERP over only the positive-weight models so zero-weight prefixes
/// cannot hit `0.0 / 0.0` in `multi_slerp_tensors`.
fn run_multi_slerp(
    all_tensors: &[BTreeMap<String, (Vec<f32>, Vec<usize>)>],
    weights: &[f32],
) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let active: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i))
        .collect();
    match active.as_slice() {
        [] => all_tensors[0].clone(),
        &[only] => all_tensors[only].clone(),
        _ => {
            let models: Vec<_> = active.iter().map(|&i| all_tensors[i].clone()).collect();
            let w: Vec<f32> = active.iter().map(|&i| weights[i]).collect();
            multi_slerp_tensors(&models, &w)
        }
    }
}

/// Validate strategy-specific options before running or planning a merge.
pub fn validate_merge_plan<P: AsRef<Path>>(inputs: &[P], options: &MergeOptions) -> Result<()> {
    validate_merge_options(inputs, options)
}

/// Refuse, before any work, an output `apr merge` cannot write. APR output takes
/// its metadata from `first`.
pub fn check_merge_output(first: &Path, output: &Path) -> Result<()> {
    match output.extension().and_then(|e| e.to_str()) {
        Some("safetensors") => Ok(()),
        Some("apr") => apr_metadata(first).map(drop),
        _ => Err(format!(
            "merge writes .apr or .safetensors, not {}",
            output.display()
        )
        .into()),
    }
}

/// Architecture, tokenizer, metadata and header flags of an APR file.
fn apr_metadata(
    source: &Path,
) -> Result<(
    crate::format::v2::AprV2Metadata,
    crate::format::v2::AprV2Flags,
)> {
    let bytes = fs::read(source)?;
    let reader = crate::format::v2::AprV2Reader::from_bytes(&bytes).map_err(|e| {
        let file = source.display();
        format!("{file} is not an APR file ({e}): run `apr import` on it first")
    })?;
    Ok((reader.metadata().clone(), reader.header().flags))
}

/// Flags that stay valid when rewriting tensors as uncompressed single-file F32 APR.
fn preserved_f32_apr_flags(
    source_flags: crate::format::v2::AprV2Flags,
    metadata: &crate::format::v2::AprV2Metadata,
) -> crate::format::v2::AprV2Flags {
    use crate::format::v2::AprV2Flags;
    let keep = AprV2Flags::HAS_VOCAB | AprV2Flags::HAS_MODEL_CARD | AprV2Flags::HAS_FILTERBANK;
    let mut flags = AprV2Flags::from_bits(source_flags.bits() & keep);
    let has_vocab = metadata
        .custom
        .get("tokenizer.vocabulary")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    if has_vocab {
        flags = flags.with(AprV2Flags::HAS_VOCAB);
    }
    flags
}

/// Build the `tensor_shapes` metadata object matching the written tensors.
fn tensor_shapes_value(tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>) -> serde_json::Value {
    let map: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, (_, shape))| {
            let dims = shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d as u64)))
                .collect();
            (name.clone(), serde_json::Value::Array(dims))
        })
        .collect();
    serde_json::Value::Object(map)
}

/// Write `tensors` as F32 to an APR file that keeps the metadata (architecture,
/// tokenizer) and valid content flags of the APR file `source`; `edit` changes
/// what no longer holds.
pub fn write_apr_keeping_metadata(
    source: &Path,
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    edit: impl FnOnce(&mut crate::format::v2::AprV2Metadata),
) -> Result<()> {
    let (mut metadata, source_flags) = apr_metadata(source)?;
    metadata.canonicalize_hf_aliases();
    metadata.param_count = tensors.values().map(|(data, _)| data.len() as u64).sum();
    metadata.total_size = 0;
    metadata.quantization = None;
    metadata.sharding = None;
    metadata.name = output.file_stem().map(|s| s.to_string_lossy().into());
    edit(&mut metadata);
    if let Some(n) = metadata.num_layers {
        if metadata.custom.contains_key("model.num_layers") {
            metadata.custom.insert(
                "model.num_layers".to_string(),
                serde_json::Value::Number(serde_json::Number::from(n)),
            );
        }
    }
    metadata
        .custom
        .insert("tensor_shapes".to_string(), tensor_shapes_value(tensors));
    let flags = preserved_f32_apr_flags(source_flags, &metadata);
    let mut writer = crate::format::v2::AprV2Writer::new(metadata);
    writer.set_header_flags(flags);
    for (name, (data, shape)) in tensors {
        writer.add_f32_tensor(name, shape.clone(), data);
    }
    let bytes = writer
        .write()
        .map_err(|e| format!("Failed to serialize APR format: {e}"))?;
    fs::write(output, bytes)?;
    Ok(())
}

/// Save merged tensors as APR (updating `num_layers` on passthrough) or SafeTensors.
fn save_merged_output(
    first: &Path,
    output_path: &Path,
    strategy: MergeStrategy,
    merged: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
) -> Result<()> {
    if output_path.extension().is_some_and(|e| e == "apr") {
        let passthrough_layers = (strategy == MergeStrategy::Passthrough)
            .then(|| {
                merged
                    .keys()
                    .filter_map(|n| parse_layer_tensor_name(n).map(|(l, _, _)| l + 1))
                    .max()
            })
            .flatten();
        write_apr_keeping_metadata(first, merged, output_path, |metadata| {
            if let Some(n) = passthrough_layers {
                metadata.num_layers = Some(n);
            }
        })
    } else {
        save_safetensors(output_path, merged).map_err(|e| AprenderError::FormatError {
            message: format!("Failed to save merged model: {e}"),
        })
    }
}

// ============================================================================
// MAIN MERGE ENTRY POINT
// ============================================================================

/// Merge multiple models into one
///
/// # Arguments
///
/// * `inputs` - Input model paths (.apr or .safetensors)
/// * `output` - Output file: `.safetensors`, or `.apr` when the first input is APR
/// * `options` - Merge options
///
/// # Returns
///
/// Merge report with statistics
///
/// # Errors
///
/// Returns error if:
/// - Less than 2 input files
/// - Input files don't exist
/// - Models have incompatible tensor shapes
/// - Strategy not supported
/// - SLERP with != 2 models
/// - TIES/DARE without base model
pub fn apr_merge<P: AsRef<Path>>(
    inputs: &[P],
    output: P,
    options: MergeOptions,
) -> Result<MergeReport> {
    // Validate inputs and options
    validate_merge_options(inputs, &options)?;
    let output_path = output.as_ref();
    let first = inputs[0].as_ref();
    check_merge_output(first, output_path)?;

    // Load all models
    let all_tensors = load_all_models(inputs)?;

    // Verify tensor compatibility
    verify_tensor_compatibility(&all_tensors)?;

    // Dispatch to strategy-specific merge
    let merged = match options.strategy {
        MergeStrategy::Average | MergeStrategy::Weighted => {
            let weights = calculate_merge_weights(inputs.len(), &options)?;
            merge_tensors(&all_tensors, &weights)
        }
        MergeStrategy::Slerp => {
            let t = slerp_t(options.weights.as_deref())?;
            slerp_tensors(&all_tensors[0], &all_tensors[1], t)
        }
        MergeStrategy::NuSlerp => {
            let t = slerp_t(options.weights.as_deref())?;
            nuslerp_tensors(&all_tensors[0], &all_tensors[1], t)
        }
        MergeStrategy::MultiSlerp => {
            let weights = checked_share_weights(options.weights.as_deref(), inputs.len())?;
            run_multi_slerp(&all_tensors, &weights)
        }
        MergeStrategy::Ties => {
            let base_path = options.base_model.as_ref().expect("validated above");
            let base_tensors = load_model_tensors(base_path)?;
            // Verify base is compatible with task models
            verify_tensor_compatibility(&[base_tensors.clone(), all_tensors[0].clone()])?;
            ties_merge(&base_tensors, &all_tensors, options.density)
        }
        MergeStrategy::Dare => {
            let base_path = options.base_model.as_ref().expect("validated above");
            let base_tensors = load_model_tensors(base_path)?;
            verify_tensor_compatibility(&[base_tensors.clone(), all_tensors[0].clone()])?;
            checked_scale_weights(options.weights.as_deref(), inputs.len())?;
            dare_merge(
                &base_tensors,
                &all_tensors,
                options.drop_rate,
                options.seed,
                options.weights.as_deref(),
            )
        }
        MergeStrategy::TaskArithmetic => {
            let base_path = options.base_model.as_ref().expect("validated above");
            let base_tensors = load_model_tensors(base_path)?;
            verify_tensor_compatibility(&[base_tensors.clone(), all_tensors[0].clone()])?;
            let default_scales = vec![1.0f32; all_tensors.len()];
            let scales = options.scales.as_deref().unwrap_or(&default_scales);
            task_arithmetic_merge(&base_tensors, &all_tensors, scales)
        }
        MergeStrategy::Della => {
            let base_path = options.base_model.as_ref().expect("validated above");
            let base_tensors = load_model_tensors(base_path)?;
            verify_tensor_compatibility(&[base_tensors.clone(), all_tensors[0].clone()])?;
            checked_scale_weights(options.weights.as_deref(), inputs.len())?;
            della_merge(
                &base_tensors,
                &all_tensors,
                options.drop_rate,
                options.seed,
                options.weights.as_deref(),
            )
        }
        MergeStrategy::Breadcrumbs => {
            let base_path = options.base_model.as_ref().expect("validated above");
            let base_tensors = load_model_tensors(base_path)?;
            verify_tensor_compatibility(&[base_tensors.clone(), all_tensors[0].clone()])?;
            let default_scales = vec![1.0f32; all_tensors.len()];
            let scales = options.scales.as_deref().unwrap_or(&default_scales);
            breadcrumbs_merge(&base_tensors, &all_tensors, scales, options.outlier_k)
        }
        MergeStrategy::Sce => {
            let weights = checked_share_weights(options.weights.as_deref(), inputs.len())?;
            sce_merge(&all_tensors, &weights)
        }
        MergeStrategy::Passthrough => {
            let ranges = options.layer_ranges.as_ref().expect("validated above");
            passthrough_merge(&all_tensors, ranges)
        }
    };

    // Save merged model
    save_merged_output(first, output_path, options.strategy, &merged)?;

    // Get output file size
    let output_size = fs::metadata(output_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    Ok(MergeReport {
        model_count: inputs.len(),
        tensor_count: merged.len(),
        output_size,
        strategy: options.strategy,
        weights_used: options.weights,
    })
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
