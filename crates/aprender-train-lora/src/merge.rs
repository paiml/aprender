//! LoRA adapter merging (SMED principle - quick changeover).

use entrenar_common::{EntrenarError, Result};
use std::path::Path;

/// LoRA adapter merging engine.
#[derive(Debug)]
pub struct MergeEngine {
    scale: f32,
}

impl Default for MergeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MergeEngine {
    /// Create a new merge engine with default scale.
    pub fn new() -> Self {
        Self { scale: 1.0 }
    }

    /// Set the merge scale factor.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Merge adapter weights into base model.
    ///
    /// For each LoRA target module:
    /// W_merged = W_base + (scale * alpha / rank) * (B @ A)
    ///
    /// Uses the STANDARD PEFT adapter layout produced by `apr finetune`
    /// (`crates/apr-cli/src/commands/finetune.rs:842,845`):
    /// `lora_a` is [rank, d_in] and `lora_b` is [d_out, rank], both row-major.
    /// The merge computes ΔW = B @ A (shape [d_out, d_in]) and adds scale·ΔW to W_base.
    /// This matches the in-repo correct twin `QLoRALayer::merge_to_f32`.
    pub fn merge(
        &self,
        base_weights: &[f32],
        lora_a: &[f32],
        lora_b: &[f32],
        alpha: f32,
        rank: u32,
    ) -> Vec<f32> {
        let mut result = base_weights.to_vec();
        add_delta(
            &mut result,
            lora_a,
            lora_b,
            self.scale * alpha / rank as f32,
            rank as usize,
        );
        result
    }

    /// Merge several adapters, each with its own rank, alpha and scale.
    ///
    /// W_merged = W_base + Σ over the adapters of (engine scale * adapter scale * alpha / rank) * (B @ A)
    ///
    /// The layout is that of [`MergeEngine::merge`], and the result is that of merging the adapters
    /// one after the other. An adapter whose shape does not fit the base weights is left out, with a
    /// warning. Contract: `contracts/lora-merge-multiple-v1.yaml`.
    pub fn merge_multiple(&self, base_weights: &[f32], adapters: &[AdapterWeights]) -> Vec<f32> {
        let mut result = base_weights.to_vec();
        for adapter in adapters {
            add_delta(
                &mut result,
                &adapter.lora_a,
                &adapter.lora_b,
                self.scale * adapter.scale * adapter.alpha / adapter.rank as f32,
                adapter.rank as usize,
            );
        }
        result
    }

    /// Load adapter from file and merge.
    pub fn merge_from_file(
        &self,
        base_path: &Path,
        adapter_path: &Path,
        output_path: &Path,
    ) -> Result<MergeResult> {
        // Verify files exist
        if !base_path.exists() {
            return Err(EntrenarError::ModelNotFound {
                path: base_path.to_path_buf(),
            });
        }
        if !adapter_path.exists() {
            return Err(EntrenarError::ModelNotFound {
                path: adapter_path.to_path_buf(),
            });
        }

        // The SafeTensors load-and-merge is not written yet. This used to return a
        // placeholder Ok, so the CLI printed "Merged adapter into base model" with exit 0
        // and wrote no file (ONT-10 S16 surface probe). Fail until it is real.
        Err(EntrenarError::Internal {
            message: format!(
                "adapter merge is not implemented; nothing was written to {}",
                output_path.display()
            ),
        })
    }
}

/// Add `scale * (B @ A)` to `weights`, all row-major: A is [r, d_in], B is [d_out, r] and the weights
/// are [d_out, d_in]. The same indexing as `QLoRALayer::merge_to_f32`. If the shapes do not fit, warn
/// and leave the weights as they are.
fn add_delta(weights: &mut [f32], lora_a: &[f32], lora_b: &[f32], scale: f32, r: usize) {
    let d_in = lora_a.len() / r;
    let d_out = lora_b.len() / r;
    if d_out * d_in != weights.len() {
        eprintln!(
            "[WARN] LoRA merge dimension mismatch: base={}, A={r}x{d_in}, B={d_out}x{r}",
            weights.len(),
        );
        return;
    }
    for row in 0..d_out {
        for col in 0..d_in {
            let mut sum = 0.0f32;
            for k in 0..r {
                sum += lora_b[row * r + k] * lora_a[k * d_in + col];
            }
            weights[row * d_in + col] += scale * sum;
        }
    }
}

/// Adapter weights for merging.
#[derive(Debug, Clone)]
pub struct AdapterWeights {
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
    pub alpha: f32,
    pub rank: u32,
    pub scale: f32,
}

impl AdapterWeights {
    /// Create new adapter weights.
    pub fn new(lora_a: Vec<f32>, lora_b: Vec<f32>, alpha: f32, rank: u32) -> Self {
        Self {
            lora_a,
            lora_b,
            alpha,
            rank,
            scale: 1.0,
        }
    }

    /// Set the scale factor.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }
}

/// Result of a merge operation.
#[derive(Debug, Clone)]
pub struct MergeResult {
    /// Path to the merged output
    pub output_path: std::path::PathBuf,
    /// Number of parameters merged
    pub merged_params: u64,
    /// Base model size in bytes
    pub base_size_bytes: u64,
    /// Output model size in bytes
    pub output_size_bytes: u64,
}

impl MergeResult {
    /// Check if the merge resulted in size increase.
    pub fn size_increase_percent(&self) -> f64 {
        if self.base_size_bytes == 0 {
            return 0.0;
        }
        ((self.output_size_bytes as f64 - self.base_size_bytes as f64)
            / self.base_size_bytes as f64)
            * 100.0
    }
}

/// Analyze adapter sparsity and effective rank.
#[derive(Debug, Clone)]
pub struct AdapterAnalysis {
    /// Stated rank
    pub rank: u32,
    /// Alpha scaling
    pub alpha: f32,
    /// Computed scale factor
    pub scale: f32,
    /// Effective rank based on SVD analysis
    pub effective_rank: f32,
    /// Rank utilization percentage
    pub rank_utilization: f64,
    /// Sparsity percentage (near-zero values)
    pub sparsity: f64,
    /// Frobenius norm of adapter
    pub frobenius_norm: f64,
}

/// Analyze an adapter's structure.
pub fn analyze_adapter(lora_a: &[f32], lora_b: &[f32], alpha: f32, rank: u32) -> AdapterAnalysis {
    let sparsity = calculate_sparsity(lora_a) * 0.5 + calculate_sparsity(lora_b) * 0.5;

    // Simplified effective rank estimation
    let effective_rank = (rank as f32) * (1.0 - sparsity as f32);

    let frobenius_norm = f64::from(
        (lora_a.iter().map(|x| x * x).sum::<f32>() + lora_b.iter().map(|x| x * x).sum::<f32>())
            .sqrt(),
    );

    AdapterAnalysis {
        rank,
        alpha,
        scale: alpha / rank as f32,
        effective_rank,
        rank_utilization: f64::from(effective_rank / rank as f32) * 100.0,
        sparsity: sparsity * 100.0,
        frobenius_norm,
    }
}

fn calculate_sparsity(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let near_zero = values.iter().filter(|&&x| x.abs() < 1e-6).count();
    near_zero as f64 / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merge_adds_adapter_contribution() {
        let engine = MergeEngine::new();
        let base = vec![1.0, 2.0, 3.0, 4.0]; // [2, 2] weight matrix
                                             // rank=1: A=[2,1], B=[1,2]
        let lora_a = vec![0.1, 0.2];
        let lora_b = vec![0.5, 0.5];

        let merged = engine.merge(&base, &lora_a, &lora_b, 16.0, 1);

        // Merged should differ from base
        assert!(merged.iter().zip(&base).any(|(m, b)| (m - b).abs() > 1e-6));
    }

    #[test]
    fn test_merge_scale_affects_result() {
        let base = vec![1.0, 2.0, 3.0, 4.0];
        // rank=1: A=[2,1], B=[1,2]
        let lora_a = vec![0.1, 0.2];
        let lora_b = vec![0.5, 0.5];

        let merged_1 = MergeEngine::new()
            .with_scale(1.0)
            .merge(&base, &lora_a, &lora_b, 16.0, 1);
        let merged_2 = MergeEngine::new()
            .with_scale(2.0)
            .merge(&base, &lora_a, &lora_b, 16.0, 1);

        // Higher scale should produce larger difference from base
        let diff_1: f32 = merged_1.iter().zip(&base).map(|(m, b)| (m - b).abs()).sum();
        let diff_2: f32 = merged_2.iter().zip(&base).map(|(m, b)| (m - b).abs()).sum();
        assert!(diff_2 > diff_1);
    }

    #[test]
    fn test_merge_multiple_adapters() {
        let engine = MergeEngine::new();
        let base = vec![1.0, 2.0, 3.0, 4.0];

        let adapters = vec![
            AdapterWeights::new(vec![0.1, 0.1], vec![0.5, 0.5], 16.0, 1),
            AdapterWeights::new(vec![0.2, 0.2], vec![0.3, 0.3], 8.0, 1).with_scale(0.5),
        ];

        let merged = engine.merge_multiple(&base, &adapters);

        // Result should differ from base
        assert!(merged.iter().zip(&base).any(|(m, b)| (m - b).abs() > 1e-6));
    }

    /// FALSIFY-LMM-001 (`lora-merge-multiple-v1.yaml`): two adapters of different rank, worked out
    /// by hand. `d_in` is 3 and `d_out` is 2, so a transposed or element-wise product shows.
    #[test]
    fn falsify_lmm_001_merge_multiple_adds_matrix_products() {
        let base = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        // B A = [3, 4]^T [1, 0, 2] = [3, 0, 6, 4, 0, 8], times 0.5 * 2 / 1 = 1.
        let first =
            AdapterWeights::new(vec![1.0, 0.0, 2.0], vec![3.0, 4.0], 2.0, 1).with_scale(0.5);
        // B is the identity, so B A = A = [1, 2, 3, 4, 5, 6], times 4 / 2 = 2.
        let second = AdapterWeights::new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1.0, 0.0, 0.0, 1.0],
            4.0,
            2,
        );
        let engine = MergeEngine::new();
        assert_eq!(
            engine.merge_multiple(&base, &[first.clone(), second.clone()]),
            [15.0, 24.0, 42.0, 52.0, 60.0, 80.0]
        );
        // The scale of the engine counts too, as in `merge`.
        assert_eq!(
            engine
                .with_scale(2.0)
                .merge_multiple(&base, &[first, second]),
            [20.0, 28.0, 54.0, 64.0, 70.0, 100.0]
        );
    }

    /// FALSIFY-LMM-002: merging a list is merging its adapters one after the other, bit for bit.
    #[test]
    fn falsify_lmm_002_merge_multiple_is_repeated_merge() {
        let value = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        for (d_out, d_in) in [(1, 1), (2, 3), (3, 2), (5, 7), (8, 8)] {
            let base: Vec<f32> = (0..d_out * d_in).map(value).collect();
            let adapters: Vec<AdapterWeights> = (1..=4)
                .map(|r| {
                    let a = (0..r * d_in).map(|i| value(i + 7 * r)).collect();
                    let b = (0..d_out * r).map(|i| value(i + 13 * r)).collect();
                    AdapterWeights::new(a, b, 8.0, r as u32)
                })
                .collect();
            let engine = MergeEngine::new().with_scale(0.75);
            let mut one_by_one = base.clone();
            for a in &adapters {
                one_by_one = engine.merge(&one_by_one, &a.lora_a, &a.lora_b, a.alpha, a.rank);
            }
            assert_eq!(engine.merge_multiple(&base, &adapters), one_by_one);
        }
    }

    /// Two adapters for a 2x3 weight with small whole numbers, so that `f32` is exact.
    fn whole_number_adapters() -> Vec<AdapterWeights> {
        vec![
            AdapterWeights::new(vec![1.0, -2.0, 3.0], vec![4.0, -5.0], 2.0, 1),
            AdapterWeights::new(
                vec![1.0, 2.0, 0.0, -1.0, 3.0, 2.0],
                vec![2.0, 1.0, -3.0, 4.0],
                2.0,
                2,
            ),
        ]
    }

    /// FALSIFY-LMM-003: the merged weights act as `W x + sum of scale * B (A x)`.
    #[test]
    fn falsify_lmm_003_merged_forward_is_base_plus_adapters() {
        let (d_out, d_in) = (2, 3);
        let times = |m: &[f32], x: &[f32]| -> Vec<f32> {
            m.chunks(x.len())
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let base = [7.0, -1.0, 2.0, 0.0, 5.0, -4.0];
        let adapters = whole_number_adapters();
        let merged = MergeEngine::new().merge_multiple(&base, &adapters);
        assert_eq!(merged.len(), d_out * d_in);
        for x in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [3.0, -2.0, 5.0]] {
            let mut expected = times(&base, &x);
            for a in &adapters {
                let up = times(&a.lora_b, &times(&a.lora_a, &x));
                for (e, u) in expected.iter_mut().zip(up) {
                    *e += a.scale * a.alpha / a.rank as f32 * u;
                }
            }
            assert_eq!(times(&merged, &x), expected);
        }
    }

    /// FALSIFY-LMM-004: the order of the adapters does not matter where `f32` is exact.
    #[test]
    fn falsify_lmm_004_order_of_adapters_is_irrelevant() {
        let base = [7.0, -1.0, 2.0, 0.0, 5.0, -4.0];
        let mut adapters = whole_number_adapters();
        let merged = MergeEngine::new().merge_multiple(&base, &adapters);
        adapters.reverse();
        assert_eq!(MergeEngine::new().merge_multiple(&base, &adapters), merged);
        assert_ne!(merged, base);
    }

    /// FALSIFY-LMM-005: the input on which the element-wise product gave `[3, 8, 3, 8]`.
    #[test]
    fn falsify_lmm_005_not_the_elementwise_product() {
        let adapter = AdapterWeights::new(vec![1.0, 2.0], vec![3.0, 4.0], 1.0, 1);
        let merged = MergeEngine::new().merge_multiple(&[0.0; 4], &[adapter]);
        assert_eq!(merged, [3.0, 6.0, 4.0, 8.0]);
    }

    #[test]
    fn test_adapter_analysis() {
        let lora_a = vec![0.1, 0.2, 0.3, 0.0, 0.0];
        let lora_b = vec![0.5, 0.5, 0.0, 0.0, 0.5];

        let analysis = analyze_adapter(&lora_a, &lora_b, 16.0, 64);

        assert_eq!(analysis.rank, 64);
        assert_eq!(analysis.alpha, 16.0);
        assert!(analysis.sparsity > 0.0); // Some zeros
        assert!(analysis.frobenius_norm > 0.0);
    }

    #[test]
    fn test_sparsity_calculation() {
        let sparse = vec![0.0, 0.0, 0.0, 1.0];
        assert!((calculate_sparsity(&sparse) - 0.75).abs() < 0.01);

        let dense = vec![1.0, 2.0, 3.0, 4.0];
        assert!((calculate_sparsity(&dense)).abs() < 0.01);
    }

    #[test]
    fn test_merge_result_size_increase() {
        let result = MergeResult {
            output_path: std::path::PathBuf::from("/tmp/out"),
            merged_params: 1000,
            base_size_bytes: 1000,
            output_size_bytes: 1100,
        };

        assert!((result.size_increase_percent() - 10.0).abs() < 0.01);
    }

    #[test]
    fn test_merge_result_zero_base() {
        let result = MergeResult {
            output_path: std::path::PathBuf::from("/tmp/out"),
            merged_params: 1000,
            base_size_bytes: 0,
            output_size_bytes: 1100,
        };

        // Should not panic, returns 0.0
        assert_eq!(result.size_increase_percent(), 0.0);
    }

    #[test]
    fn test_merge_engine_default() {
        let engine = MergeEngine::default();
        // Default scale is 1.0; rank=1: A=[1,1], B=[1,1], base=[1,1]
        let base = vec![1.0];
        let lora_a = vec![1.0];
        let lora_b = vec![1.0];
        let merged = engine.merge(&base, &lora_a, &lora_b, 16.0, 1);
        // scale_factor = 1.0 * 16.0 / 1 = 16.0
        // merged[0] = 1.0 + 16.0 * 1.0 * 1.0 = 17.0
        assert!((merged[0] - 17.0).abs() < 0.01);
    }

    #[test]
    fn test_adapter_weights_with_scale() {
        let adapter = AdapterWeights::new(vec![0.1], vec![0.2], 8.0, 32).with_scale(0.5);
        assert_eq!(adapter.scale, 0.5);
        assert_eq!(adapter.alpha, 8.0);
        assert_eq!(adapter.rank, 32);
    }

    #[test]
    fn test_merge_with_empty_adapters() {
        let engine = MergeEngine::new();
        let base = vec![1.0, 2.0, 3.0];
        let adapters: Vec<AdapterWeights> = vec![];

        let merged = engine.merge_multiple(&base, &adapters);
        // No adapters = result equals base
        assert_eq!(merged, base);
    }

    #[test]
    fn test_merge_from_file_missing_base() {
        let engine = MergeEngine::new();
        let result = engine.merge_from_file(
            Path::new("/nonexistent/base.safetensors"),
            Path::new("/nonexistent/adapter.safetensors"),
            Path::new("/tmp/output.safetensors"),
        );

        assert!(result.is_err());
        if let Err(EntrenarError::ModelNotFound { path }) = result {
            assert!(path.to_string_lossy().contains("base.safetensors"));
        }
    }

    #[test]
    fn test_merge_from_file_existing_inputs_is_an_error_not_a_fake_success() {
        let dir = std::env::temp_dir().join(format!("lora-merge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let base = dir.join("base.safetensors");
        let adapter = dir.join("adapter.safetensors");
        std::fs::write(&base, b"garbage").expect("write base");
        std::fs::write(&adapter, b"garbage").expect("write adapter");
        let output = dir.join("merged.safetensors");

        let result = MergeEngine::new().merge_from_file(&base, &adapter, &output);

        assert!(matches!(result, Err(EntrenarError::Internal { .. })));
        assert!(!output.exists());
    }

    #[test]
    fn test_sparsity_empty_input() {
        assert_eq!(calculate_sparsity(&[]), 0.0);
    }

    #[test]
    fn test_sparsity_all_zeros() {
        let zeros = vec![0.0, 0.0, 0.0, 0.0];
        assert!((calculate_sparsity(&zeros) - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_adapter_analysis_effective_rank() {
        // Dense adapter (no zeros)
        let lora_a = vec![0.1, 0.2, 0.3, 0.4];
        let lora_b = vec![0.5, 0.6, 0.7, 0.8];
        let analysis = analyze_adapter(&lora_a, &lora_b, 16.0, 64);

        // Dense adapter should have high effective rank
        assert!(analysis.effective_rank > 60.0);
        assert!(analysis.rank_utilization > 90.0);
    }

    #[test]
    fn test_adapter_analysis_scale_calculation() {
        let lora_a = vec![0.1];
        let lora_b = vec![0.1];
        let analysis = analyze_adapter(&lora_a, &lora_b, 32.0, 64);

        // scale = alpha / rank = 32 / 64 = 0.5
        assert!((analysis.scale - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_merge_engine_with_scale_builder() {
        let engine = MergeEngine::new().with_scale(0.75);
        // rank=1: A=[1,1], B=[1,1], base=[1,1]
        let base = vec![1.0];
        let lora_a = vec![1.0];
        let lora_b = vec![1.0];
        // scale_factor = 0.75 * 8.0 / 1 = 6.0
        let merged = engine.merge(&base, &lora_a, &lora_b, 8.0, 1);
        // merged[0] = 1.0 + 6.0 * 1.0 * 1.0 = 7.0
        assert!((merged[0] - 7.0).abs() < 0.01);
    }

    /// PMAT-854 falsifier: `MergeEngine::merge` must honor the STANDARD PEFT
    /// adapter layout produced by `apr finetune` — A:[rank,d_in], B:[d_out,rank]
    /// (see `crates/apr-cli/src/commands/finetune.rs:842,845`). The merge must fold
    /// `W += scale·(B@A)` using THAT indexing, matching the in-repo correct twin
    /// `QLoRALayer::merge_to_f32` (`crates/aprender-train/src/lora/qlora.rs:245-250`).
    ///
    /// Repro (d_in=3, d_out=2, rank=2, alpha=2 → scale=alpha/rank=1, W=zeros):
    ///   A = [[1,0,0],[0,2,0]]  ([rank,d_in])
    ///   B = identity           ([d_out,rank])
    ///   B@A = [[1,0,0],[0,2,0]]
    /// Correct merge → [1,0,0, 0,2,0]. The pre-fix (transposed) code yielded
    /// [1,0,2, 0,0,0] (max abs error 2.0) because it read BOTH factors transposed.
    #[test]
    fn merge_uses_peft_layout() {
        // PEFT layout: A is [rank, d_in], B is [d_out, rank].
        let a: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0]; // [2,3] = [rank, d_in]
        let b: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0]; // [2,2] = [d_out, rank] identity
        let w_base: Vec<f32> = vec![0.0; 6]; // [d_out=2, d_in=3]

        // alpha=2, rank=2 → scale_factor = 1.0 * 2.0 / 2 = 1.0
        let merged = MergeEngine::new().merge(&w_base, &a, &b, 2.0, 2);

        // B@A = [[1,0,0],[0,2,0]] → W + 1.0*(B@A).
        let expected = vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let max_abs_diff = merged
            .iter()
            .zip(expected.iter())
            .map(|(m, e)| (m - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_diff < 1e-6,
            "PMAT-854: MergeEngine::merge does NOT honor PEFT layout (A:[rank,d_in], \
             B:[d_out,rank]). Got {merged:?}, expected {expected:?} (= W + scale·(B@A)). \
             The pre-fix transposed code yields [1,0,2, 0,0,0]."
        );
    }

    /// BEAT-LORA-MERGE — Pillar-3 (Unsloth) correctness beat (PMAT-747).
    ///
    /// The other half of "replace Unsloth's QLoRA pipeline" (NF4 quant ≡ bitsandbytes
    /// is PMAT-745; this is fine-tune→merge). apr's `MergeEngine::merge` folds the
    /// LoRA delta `scale·(B@A)` into the base weight; this gate proves the MERGED
    /// weights produce a forward pass NUMERICALLY EQUIVALENT to applying the LoRA
    /// factors unmerged — i.e. the merge is mathematically faithful, contract-gated,
    /// where PEFT/Unsloth ship merge_and_unload with no such equivalence guarantee.
    ///
    /// The reference is computed INDEPENDENTLY from the A,B factors via a different
    /// path (x @ A @ B), so this is not tautological: a transpose/indexing bug in
    /// `merge` would diverge. Self-contained (CPU, deterministic).
    #[test]
    fn beat_lora_merge_forward_equivalence() {
        // dims chosen so d_out != d_in (unambiguous merge path).
        let (d_in, d_out, r) = (4usize, 3usize, 2usize);
        let n = 2usize; // batch

        // PEFT layout (matches `apr finetune`): A:[rank,d_in] row-major (2x4),
        // B:[d_out,rank] row-major (3x2); W_base:[d_out,d_in] (3x4).
        let a: Vec<f32> = vec![0.10, -0.20, 0.05, 0.30, -0.10, 0.25, 0.40, -0.15]; // 2x4 [rank,d_in]
        let b: Vec<f32> = vec![0.20, -0.30, 0.10, 0.15, 0.05, -0.25]; // 3x2 [d_out,rank]
        let w_base: Vec<f32> = (0..d_out * d_in).map(|i| (i as f32 - 6.0) * 0.07).collect(); // 3x4
        let x: Vec<f32> = vec![0.5, -0.2, 0.3, 0.1, -0.4, 0.6, 0.2, -0.1]; // 2x4
        let (alpha, rank) = (4.0_f32, r as u32);
        let scale_factor = 1.0 * alpha / rank as f32; // default scale 1.0 → 2.0

        // apr merge: fold delta into base.
        let merged = MergeEngine::new().merge(&w_base, &a, &b, alpha, rank);

        // Forward with MERGED weights: y_m[i,row] = sum_col x[i,col]*merged[row,col].
        let mut y_merged = vec![0.0f32; n * d_out];
        for i in 0..n {
            for row in 0..d_out {
                let mut s = 0.0;
                for col in 0..d_in {
                    s += x[i * d_in + col] * merged[row * d_in + col];
                }
                y_merged[i * d_out + row] = s;
            }
        }

        // INDEPENDENT reference: base forward + scale·(x @ A^T @ B^T) where ΔW = B@A.
        // PEFT layout: A[k,col]=a[k*d_in+col]; B[row,k]=b[row*r+k].
        // (x@A^T)[i,k] = sum_col x[i,col]*A[k,col]; then (..@B^T)[i,row] = sum_k xat[i,k]*B[row,k].
        let mut y_ref = vec![0.0f32; n * d_out];
        for i in 0..n {
            // base contribution
            for row in 0..d_out {
                let mut base = 0.0;
                for col in 0..d_in {
                    base += x[i * d_in + col] * w_base[row * d_in + col];
                }
                y_ref[i * d_out + row] = base;
            }
            // LoRA contribution via the factors (different computation path)
            let mut xat = vec![0.0f32; r];
            for (k, xat_k) in xat.iter_mut().enumerate() {
                let mut s = 0.0;
                for col in 0..d_in {
                    s += x[i * d_in + col] * a[k * d_in + col]; // A[k,col]
                }
                *xat_k = s;
            }
            for row in 0..d_out {
                let mut s = 0.0;
                for (k, &xat_k) in xat.iter().enumerate() {
                    s += xat_k * b[row * r + k]; // B[row,k]
                }
                y_ref[i * d_out + row] += scale_factor * s;
            }
        }

        let max_abs_diff = y_merged
            .iter()
            .zip(y_ref.iter())
            .map(|(m, r)| (m - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_diff < 1e-4,
            "LoRA merge NOT forward-equivalent: max|y_merged - y_factored|={max_abs_diff:.6} \
             (a transpose/indexing bug in MergeEngine::merge). y_merged={y_merged:?} y_ref={y_ref:?}"
        );
        println!(
            "BEAT-LORA-MERGE: merged-forward ≡ factored-LoRA-forward — max|Δ|={max_abs_diff:.2e}"
        );
    }

    fn times(m: &[f32], x: &[f32]) -> Vec<f32> {
        m.chunks(x.len())
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// FT-MERGE-004 (`lora-merge-peft-layout-v1.yaml`): the merged weights act as the base with the
    /// unmerged factors, up to the rounding of f32. The error grows with the numbers, so the limit is
    /// relative to the sum of the sizes of all terms: a fixed limit of 1e-4 is broken by large weights.
    #[test]
    fn falsify_lmpl_004_forward_error_is_relative_to_the_terms() {
        let mut seed = 1_u32;
        let mut value = |size: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 * size - size
        };
        let mut largest_error = 0.0_f32;
        for (d_out, d_in, r) in [(3, 4, 2), (1, 9, 1), (16, 5, 8), (2, 64, 4)] {
            for size in [1e-3_f32, 1.0, 1e3] {
                for _ in 0..50 {
                    let base: Vec<f32> = (0..d_out * d_in).map(|_| value(size)).collect();
                    let a: Vec<f32> = (0..r * d_in).map(|_| value(size)).collect();
                    let b: Vec<f32> = (0..d_out * r).map(|_| value(size)).collect();
                    let x: Vec<f32> = (0..d_in).map(|_| value(1.0)).collect();
                    let alpha = 16.0_f32;
                    let scale = alpha / r as f32;
                    let merged = MergeEngine::new().merge(&base, &a, &b, alpha, r as u32);
                    let by_merged = times(&merged, &x);
                    let by_base = times(&base, &x);
                    let by_factors = times(&b, &times(&a, &x));

                    let sizes = |v: &[f32]| v.iter().map(|v| v.abs()).collect::<Vec<_>>();
                    let x_size = sizes(&x);
                    let base_size = times(&sizes(&base), &x_size);
                    let factor_size = times(&sizes(&b), &times(&sizes(&a), &x_size));
                    for row in 0..d_out {
                        let error =
                            (by_merged[row] - (by_base[row] + scale * by_factors[row])).abs();
                        let terms = base_size[row] + scale * factor_size[row];
                        let limit = (d_in + r + 4) as f32 * f32::EPSILON * terms;
                        assert!(
                            error <= limit,
                            "FALSIFIED FT-MERGE-004: error {error} above {limit}, {d_out}x{d_in}, rank {r}"
                        );
                        largest_error = largest_error.max(error);
                    }
                }
            }
        }
        assert!(
            largest_error > 1e-4,
            "no input breaks the fixed limit: {largest_error}"
        );
    }

    /// FT-MERGE-003 (`lora-merge-peft-layout-v1.yaml`): `merge` gives the values of
    /// `QLoRALayer::merge_to_f32` bit for bit, on the same dequantized base.
    #[test]
    fn falsify_lmpl_005_merge_agrees_with_the_qlora_twin() {
        use entrenar::lora::{LoRALayer, QLoRALayer};
        use entrenar::Tensor;
        let value = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        for (d_out, d_in, r) in [(2, 3, 2), (5, 7, 1), (8, 4, 3), (16, 16, 4)] {
            let base = Tensor::from_vec((0..d_out * d_in).map(value).collect(), false);
            let mut layer = LoRALayer::new(base, d_out, d_in, r, 6.0);
            // B is 0 in a new layer, so its merge is the dequantized base.
            let dequantized = QLoRALayer::from_lora(layer.clone()).merge_to_f32();
            let b: Vec<f32> = (0..d_out * r).map(|i| value(i + 5)).collect();
            let a: Vec<f32> = (0..r * d_in).map(|i| value(i + 17)).collect();
            *layer.lora_b_mut().data_mut() = b.clone().into();
            *layer.lora_a_mut().data_mut() = a.clone().into();
            let twin = QLoRALayer::from_lora(layer).merge_to_f32();
            let merged = MergeEngine::new().merge(&dequantized, &a, &b, 6.0, r as u32);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&merged),
                bits(&twin),
                "FALSIFIED FT-MERGE-003: {d_out}x{d_in}, rank {r}"
            );
            assert_ne!(bits(&merged), bits(&dequantized));
        }
    }
}
