# What the Lean Proofs Say

Some changes in this repository come with a proof in Lean 4. For each one this page says in plain
words what is proved, for which code, which test ties the two together, and what is **not** proved.

## Read This First

- **Some files are not there yet.** This page was merged before the files it lists. If you do not
  find a file, its change is not merged, and its test and new behaviour are not there either.
- **The proofs are about the method, not about the program.** They speak about real numbers, lists
  of rows or positions in memory. That the Rust code follows the method is tested where an entry
  names a test, and never proved. What the rounding of floats does is not proved either, except in
  the section *Faster Code, Same Result*.
- **Where the files are.** The module `ProvableContracts.Theorems.Table.Unique` is the file
  `crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Table/Unique.lean`.

## The Rule of This Page

A new Lean file gets its entry here **in the same commit**, with its full module name.

`pv lint contracts/ --gate theorem-pairing` counts the Lean files that no book page names, and the
test `repo_tree_pv` accepts exactly the number recorded in `contracts/lint-baseline.json`. One new
file without an entry makes it fail. So does an entry for an old file, unless the same commit lowers
the recorded number with `make lint-ratchet`. The number never goes up.

## Faster Code, Same Result

These files compare a function with the slower code it replaced. They do not speak about real numbers:
the numbers may be of any type with any operations, so what is proved holds for rounded floats too.
The order in which numbers are added is part of the proof.

### Vector and Matrix Kernels

**`ProvableContracts.Theorems.Refinement.VecMat`**
- Proved: reading the weights row by row gives every output the same sum, in the same order, as a
  loop down its column.
- Code: `vecmat_accumulate` in `crates/aprender-compute/src/scalar_kernels.rs`.
- Test: `vecmat_accumulate_equals_the_column_at_a_time_sum`.
- Not proved: what the compiler does with the loop.

**`ProvableContracts.Theorems.Refinement.DotRows`**
- Proved: choosing the kernel once and then taking all rows gives the same values as choosing it
  again for every row.
- Code: `dot_rows` in `crates/aprender-compute/src/scalar_kernels.rs`.
- Test: `dot_rows_equals_the_per_row_rule`.
- Not proved: the body of the AVX2 kernel, which moved here. Its one changed line is proved.

**`ProvableContracts.Theorems.Refinement.AddWeightedRows`**
- Proved: adding all weighted rows in one call gives the same output as one call for each row.
- Code: `add_weighted_rows` in `crates/aprender-compute/src/scalar_kernels.rs`.
- Test: `add_weighted_rows_equals_the_per_row_rule`.
- Not proved: the body of the AVX2 kernel, which moved here unchanged.

**`ProvableContracts.Theorems.Refinement.BlockedMatmul`**
- Proved: a matrix product cut into blocks equals the plain triple loop, for every block size above
  0.
- Code: `blocked_matmul` in `crates/aprender-compute/src/scalar_kernels.rs`.
- Test: `blocked_matmul_equals_naive_matmul`.
- Not proved: that the two loops are the ones from before the move. That was checked by comparing
  the text.

**`ProvableContracts.Theorems.Refinement.CpuVectorMatmul`**
- Proved: a vector-matrix product gives each output its ordered sum, in one piece or in chunks of
  1024.
- Code: `cpu_vector_matmul` in `crates/aprender-serve/src/cpu_matvec.rs`.
- Test: `cpu_vector_matmul_equals_the_output_by_output_sum`.
- Not proved: the thread pool.

**`ProvableContracts.Theorems.Refinement.MatvecChunks`**
- Proved: giving each thread its own part of the weights gives the same output as one dot product
  for each row.
- Code: `f32_matvec_parallel` in `crates/aprender-serve/src/apr_transformer/helpers.rs`.
- Test: `test_f32_matmul_equals_simd_dot_f32_per_output`.
- Not proved: the thread pool.

### Inference

**`ProvableContracts.Theorems.Refinement.AttentionScores`**
- Proved: attention that works on a whole row at a time gives the scores and outputs of the loops
  over single elements. Two facts about adding `0.0` are assumed, and a test checks them.
- Code: `Attention::forward` in `crates/aprender-serve/src/layers/errors.rs`.
- Test: `test_attention_forward_equals_the_element_by_element_rule`.
- Not proved: the bits of a NaN.

**`ProvableContracts.Theorems.Refinement.CachedAttention`**
- Proved: attention over the key-value cache gives the same output as the code that took one
  position at a time.
- Code: `AprTransformer::compute_attention_with_cache` in
  `crates/aprender-serve/src/apr_transformer/cache_attention.rs`.
- Test: `parallel_heads_equal_one_head_after_the_other`.
- Not proved: what `exp` computes, and the thread pool.

**`ProvableContracts.Theorems.Refinement.LinearForward`**
- Proved: adding one weight row at a time gives the sums of the loop over the outputs.
- Code: `Linear::forward` in `crates/aprender-serve/src/layers/linear.rs`.
- Test: `test_linear_forward_equals_the_output_by_output_sum`.
- Not proved: the shape checks, which did not change.

**`ProvableContracts.Theorems.Refinement.FusedLayerNormRow`**
- Proved: normalizing each feature once gives the same output as normalizing it again for every
  output.
- Code: `FusedLayerNormLinear::forward` in
  `crates/aprender-serve/src/layers/fused_layer_norm_linear.rs`.
- Test: `test_fused_layer_norm_linear_equals_the_output_by_output_sum`.
- Not proved: the thread pool.

**`ProvableContracts.Theorems.Refinement.LastLogits`**
- Proved: projecting only the last position gives the last row of the full projection. A debug build
  no longer stops at an earlier position that is not finite.
- Code: `Model::last_logits` in `crates/aprender-serve/src/layers/model_model.rs`.
- Test: `test_last_logits_are_the_last_row_of_forward`.
- Not proved: the sampling after it.

### Training

**`ProvableContracts.Theorems.Refinement.SmallAdam`**
- Proved: the step of Adam and AdamW in place gives the same numbers as the array expressions. It
  panics exactly when a length does not match, where the old code could stretch a single value.
- Code: `SmallAdamStep::apply` in `crates/aprender-train/src/optim/small_tensor.rs`.
- Test: `in_place_step_matches_array_expressions_bit_for_bit`.
- Not proved: tensors of 16 elements and up, whose code moved unchanged.

**`ProvableContracts.Theorems.Refinement.SmallSgd`**
- Proved: the step of SGD in place, with and without momentum, gives the same numbers as the array
  expressions. Lengths are treated as in `SmallAdam`.
- Code: `SGD::momentum_step_small` in `crates/aprender-train/src/optim/sgd.rs`.
- Test: `test_sgd_small_tensor_matches_array_expressions`.
- Not proved: tensors of 16 elements and up, whose code moved unchanged.

**`ProvableContracts.Theorems.Refinement.GridAxes`**
- Proved: the grid search builds its configurations one by one in the order of the full list.
- Code: `GridAxes::configuration` in `crates/aprender-train/src/optim/hpo/grid.rs`.
- Test: `test_grid_search_order_matches_recursive_product`.
- Not proved: how the points of one axis are chosen.

**`ProvableContracts.Theorems.Refinement.GeneratorLastLayer`**
- Proved: finding the last layer by its number gives the same network exactly when no earlier layer
  has the same weights and the last one holds no NaN. Otherwise the results differ.
- Code: `Generator::forward_logits` in `crates/aprender-train/src/generative/code_gan/generator.rs`.
- Test: `test_generator_last_layer_by_index_matches_weight_compare`.
- Not proved: that random weights always meet this condition.

**`ProvableContracts.Theorems.Refinement.KdLossAndGrad`**
- Proved: one call that returns loss and gradient of the distillation gives what two calls gave.
- Code: `kd_loss_and_grad` in `crates/aprender-train-distill/src/kd_step.rs`.
- Test: `kd_loss_and_grad_equals_separate_calls_bit_for_bit`.
- Not proved: the loop over the batches.

**`ProvableContracts.Theorems.Refinement.StudentStep`**
- Proved: a step that borrows the rows of the gradient gives the same student as one that copies
  them.
- Code: `FixtureStudent` in `crates/aprender-train-distill/src/student_provider.rs`.
- Test: `fixture_student_per_position_step_equals_default_step`.
- Not proved: other students, which keep the old step.

**`ProvableContracts.Theorems.Refinement.DoubleQuantScales`**
- Proved: quantizing the base weight once gives the same layer as quantizing it twice, however the
  weight lies in memory.
- Code: `QLoRALayer::from_lora_double_quant` in `crates/aprender-train/src/lora/qlora.rs`.
- Test: `test_ent_lora_008_double_quant_equals_quantizing_the_weights_again`.
- Not proved: the arithmetic of the 4-bit format.

**`ProvableContracts.Theorems.Refinement.ZeroStartInit`**
- Proved: a model filled from an init file does not depend on its start weights, on the CPU and on
  CUDA. After a bad file the global seed is now left alone.
- Code: `trainer_from_init_tensors` in `crates/aprender-train/src/train/pretrain_real.rs`.
- Test: `init_from_zero_start_equals_init_from_random_start`.
- Not proved: LoRA layers that copy the start weights. The CUDA path has no test of its own.

**`ProvableContracts.Theorems.Refinement.ZeroedLinear`**
- Proved: a layer that starts at zero and is then loaded equals one that starts at random. A layer
  that is never loaded is zero now, and was random before.
- Code: `Linear` in `crates/aprender-core/src/nn/linear.rs`.
- Test: `test_loaded_layer_does_not_depend_on_its_start`.
- Not proved: embeddings and layer norms.

### Reading and Writing Models

**`ProvableContracts.Theorems.Refinement.F32Bytes`**
- Proved: filling a buffer in one pass gives the bytes of the conversion number by number.
- Code: `f32s_to_le_bytes` in `crates/apr-format/src/le_bytes.rs`.
- Test: `test_bulk_conversions_equal_per_byte_iteration`.
- Not proved: sizes too large for the integer type.

**`ProvableContracts.Theorems.Refinement.TiedEmbeddingF32`**
- Proved: borrowing the tensors instead of copying them gives the same tensors in the same order,
  with the shared embedding added where it was.
- Code: `resolve_f32_tied_embeddings` in `crates/aprender-core/src/format/converter/write.rs`.
- Test: `test_tied_f32_resolution_equals_cloning_rule`.
- Not proved: the writer that reads them.

**`ProvableContracts.Theorems.Refinement.TiedRawF16`**
- Proved: the same for tensors kept in 16 bits.
- Code: `raw_f16_view` in `crates/aprender-core/src/format/converter/write.rs`.
- Test: `test_raw_f16_view_equals_cloning_rule`.
- Not proved: the writer that reads them.

**`ProvableContracts.Theorems.Refinement.TiedEmbeddingGguf`**
- Proved: the same for tensors from a GGUF file.
- Code: `resolve_tied_embeddings` in `crates/aprender-core/src/format/converter/write.rs`.
- Test: `test_resolve_tied_raw_equals_cloning_rule`.
- Not proved: the writer that reads them.

## Tables

**`ProvableContracts.Theorems.Table.Unique`**
- Proved: with one set of seen keys, removing duplicate rows piece by piece keeps the same rows as
  one pass over the whole table, wherever it is cut, whether the first or the last row of a key stays.
- Code: `Unique::apply_batches` in `crates/aprender-data/src/transform/row_ops.rs`.
- Test: `falsify_table_unique_002_across_batches`.
- Not proved: how the program turns a row into its key.

**`ProvableContracts.Theorems.Table.TakeSkip`**
- Proved: with a running count, `Take(n)` keeps the first `n` rows of the whole table and `Skip(n)`
  keeps all the others. A step that looks at one row at a time may be run on each piece alone.
- Code: `apply_pieces` of `Take` and `Skip`, `crates/aprender-data/src/transform/row_ops.rs`.
- Test: `falsify_table_transforms_001_see_the_whole_table`.
- Not proved: the transforms that join the pieces first, such as sort, sample and shuffle.

## Sampling

**`ProvableContracts.Theorems.Sampling.Nucleus`**
- Proved: for `p` above 0, top-p sampling keeps the fewest tokens whose probabilities together reach
  `p`. If all tokens together stay below `p`, it keeps all of them.
- Code: `draw` in `crates/aprender-serve/src/sampling.rs`. At 0 and from 1 on, the filter is off.
- Test: `falsify_sa_003_top_p_keeps_the_smallest_leading_set`.
- Not proved: anything about a list that holds a NaN.

**`ProvableContracts.Theorems.Sampling.TopKChoice`**
- Proved: the first `k` tokens of the sorted list are the `k` largest. Only tokens with equal values
  at the cut can be exchanged for each other.
- Code: `draw` in `crates/aprender-serve/src/sampling.rs`, for `k` of 1 and more. `k = 0` turns the
  filter off.
- Test: `falsify_sa_002_top_k_keeps_the_k_largest`.
- Not proved: anything about a list that holds a NaN, and the probabilities of the kept tokens.

**`ProvableContracts.Theorems.Sampling.TinyTemperature`**
- Proved: taking the same number off every logit before dividing by the temperature does not change
  the distribution. With the largest logit taken off, its quotient is 0 and no other is above it. A
  token that lies `d` below the largest has at most the probability `exp(-d / T)`.
- Proved for a quotient too low for a 32-bit float, which is set to the lowest one: no probability
  moves by more than next to nothing, unless the largest quotient is itself close to that value.
- Code: `scaled` and `draw` in `crates/aprender-serve/src/sampling.rs`.
- Proved for the two together: the values `scaled` gives have the softmax of `x / T` up to next to
  nothing.
- Tests: `falsify_sa_010_scaled_gives_the_rows_of_the_lean_table` reads the table of cases out of the
  Lean file, where each row is proved for the model. The table covers the shift, the division and the
  floor. The exponential of a real number cannot be computed in Lean, so the draw itself is tested in
  Rust alone: `falsify_sa_010_tiny_temperature_draws_the_likeliest`.
- Not proved: logits that are not finite, and the filters top-k and top-p.

**`ProvableContracts.Theorems.Sampling.BlockArgmax`**
- Proved: finding the greatest value of each block, then looking for its place from the first best
  block on, gives the token of the plain loop over all logits: the first one with the greatest value.
- Code: `argmax` in `crates/aprender-serve/src/gguf/ops.rs`.
- Test: `falsify_sa_011_blocks_find_the_token_of_the_plain_loop`.
- Not proved: lists that hold a NaN. The test has them. The other `argmax` functions of the crate
  take the last of equal values and are not changed.

The penalty for repeated tokens has an older file, `Theorems/Sampling/RepeatPenalty.lean`.
- Proved: a penalty of 1 changes nothing, and a larger one never raises a logit.
- From a later change on, with `falsify_sa_009_penalty_is_bounded_and_never_raises` as its test: for
  every penalty `p` above 0 the new logit is at most `max(p, 1/p)` times as large as the old one.
- Not proved: a penalty of 0, where the program divides by 0.

**`ProvableContracts.Theorems.Sampling.NanDropped`**
- Proved: calling a NaN equal to every other value is not an order. Without the NaN tokens, larger
  value first and then smaller index is one: there is only one sorted list, and choosing the best `k`
  tokens and sorting those gives its first `k`.
- Code: `best_first` and `draw` in `crates/aprender-serve/src/sampling.rs`.
- Test: `falsify_sampler_nan_001_draws_as_if_the_nan_tokens_were_not_there`.
- Not proved: the probabilities, the draw itself, and the other samplers of the workspace.

**`ProvableContracts.Theorems.Sampling.SeededDraw`**
- Proved: a token is drawn exactly when the random number lies in the part of the line from 0 to 1
  that belongs to it. That part is as long as the probability of the token among those top-k and
  top-p keep: the softmax of its logit at the temperature. A token they leave out is never drawn.
- Proved: top-k keeps the first `k` tokens, all of them at 0. Top-p keeps the shortest leading part
  of those whose probabilities reach it, and is off at 0 and at 1. If rounding leaves the sum below
  the random number, the last kept token is drawn.
- Proved for temperature 0: the pick is a largest logit, and the first of them if there are several.
- Code: `draw` in `crates/aprender-serve/src/sampling.rs`, and `greedy_argmax` in
  `crates/apr-cli/src/commands/qwen4_bench_metrics.rs`, the greedy pick for Qwen4 files.
- Tests: `falsify_sa_012_draw_gives_the_rows_of_the_lean_table` and
  `falsify_sa_013_greedy_argmax_gives_the_rows_of_the_lean_table` read their tables out of the Lean
  file, where the rows are proved for the model. The table of draws covers everything but the
  exponential, which Lean cannot compute: it gives the weights, and the test takes logarithms.
  `falsify_sa_012_a_token_is_drawn_in_its_own_part_of_the_line` and
  `falsify_sa_013_the_greedy_pick_is_the_first_largest_logit` compare many more cases.
- Not proved: the rounding of 32-bit sums, how evenly the random numbers are spread, and logits that
  are not finite.

**`ProvableContracts.Theorems.Sampling.RepeatWindow`**
- Proved: the repeat penalty lowers each token of its window once and touches no other; a penalty of 1 or
  an empty window changes nothing. A repeated token falls behind a token outside the window that the
  penalty takes it below. With both in the window it can stay ahead: the contract had promised otherwise.
  With top-k and top-p off every token is kept, and at temperature 1 the softmax is that of the logits.
- Code: `OwnedQuantizedModel::apply_repeat_penalty`, and `draw` in `crates/aprender-serve/src/sampling.rs`.
- Tests: `falsify_sa_018_the_window_is_lowered_once` and `falsify_sa_007_neutral_settings_change_no_draw`.
- Not proved: rounding, and logits that are not finite.

**`ProvableContracts.Theorems.Sampling.TopKSelect`**
- Proved: finding the best `k` tokens first and sorting only those gives the same tokens in the same
  order as sorting all of them and cutting. Equal logits at the edge stay in the order of the tokens.
- Code: `sort_best_first` in `crates/aprender-serve/src/sampling.rs`.
- Tests: `falsify_sa_014_the_selection_gives_the_rows_of_the_lean_table` reads its table out of the
  Lean file, and `selecting_the_top_k_equals_sorting_everything` compares 600 longer lists.
- Not proved: that the sort and the selection of the standard library do what they promise. With a
  NaN among the logits everything is sorted, as before.

## 8-Bit Storage

**`ProvableContracts.Theorems.Quantization.Q8BlockBound`**
- Proved: a value written in the `Q8_0` format and read back is off by at most `max / 254` for the
  8-bit rounding plus `max / 2048` for the 16-bit scale, where `max` is the largest absolute value
  of its block. For very small blocks the second part is `127 / 2^25` instead.
- Proved as well, where the format fails: a block with `max` of at most `127 / 2^25`, about
  0.0000038, comes back as zeros. From a `max` of 8,321,040 on, a block cannot be read back at all.
- Code: `Q8_0Quantizer` in `crates/aprender-core/src/format/quantize.rs`.
- Test: `falsify_q8_0_block_error_within_proved_bound`.
- Not proved: the 32-bit rounding on the way, and values that are not finite.

**`ProvableContracts.Theorems.Quantization.FiveBitCodes`**
- Proved: bit `k % 8` of byte `k / 8` is the fifth bit of code `k`, and with its nibble it gives the
  stored code back, for all 32 codes of a `Q5_0` or `Q5_1` block. Subtracting 16 in a signed byte
  never wraps.
- Code: `q5_0_block` and `q5_1_block` in `crates/aprender-serve/src/quantize/dequant.rs`.
- Test: `falsify_qo_006_q5_blocks_decode_to_the_same_bits_with_avx2`.
- Not proved: that the vector instructions do these steps, and the rounding of the 32-bit floats.

**`ProvableContracts.Theorems.FP8.BlockScale`**
- Proved: with one scale for each block of a matrix, every value finds its scale inside the table,
  and writer and matrix product use the same one. An accepted scale is 0 or a positive normal float.
- Code: `crates/aprender-serve/src/quantize/fp8_block128.rs`. Test: none is tied to this proof yet.
- Not proved: the rounding of 32-bit floats, and sizes too large for the integer type.

**`ProvableContracts.Theorems.FP8.Interchange`**
- Proved: on a uniform grid with positive step size, rounding moves an in-range value by at most half a grid step; clamping keeps magnitudes within the format maxima (`448` for E4M3 and `57344` for E5M2); zero rounds and encodes to zero; positive and negative values that do not flush to zero keep their sign; and grid rounding preserves order.
- Code: `e4m3_round_to_nearest` and `e4m3_positive_finites` in `crates/apr-cli/src/commands/fp8_classifier.rs`.
- Test: `crates/apr-cli/src/commands/fp8_classifier.rs::roundtrip_preserves_sign` (with zero-roundtrip, clamping, and exact-grid companions in the same file).
- Not proved: variable power-of-two spacing across IEEE-754 normal exponent bins (the proof uses a single uniform grid step), subnormal-to-normal transitions, NaN or E5M2 infinity encoding, and E5M2 Rust runtime paths.

**`ProvableContracts.Theorems.Quantization.ClampThenRound`**
- Proved: the K-quant encoders may limit a value to the range of levels first and round it after.
  Taking any nearest whole number of the size and stepping up when it lies one half below is what
  `f32::round` does, for positive and negative values. The level is always in range.
- Code: `round_level` in `crates/aprender-quant/src/quantize.rs`.
- Test: `falsify_qrt_005_round_level_is_round_then_clamp`, and
  `encoders_emit_the_bytes_of_the_plain_algorithm` for whole matrices.
- Not proved: that adding and taking away `2^23` leaves a nearest whole number, and NaN. The first
  test checks both on samples.

**`ProvableContracts.Theorems.Quantization.PaddedRows`**
- Proved: a matrix written in a K-quant format with every row padded to whole blocks of 256 values,
  and read back row by row, comes back in the right places. Reading the blocks as one run is right
  only if the row width is a multiple of 256. For every other width all rows after the first are off.
- Proved as well: one run never needs more blocks than padded rows, so a file that is too small for
  padded rows was written as one run.
- Code: `dequantize_k_matrix` in `crates/aprender-core/src/format/gguf/dequant.rs`, and the
  functions `quantize_q4_k_matrix`, `quantize_q5_k_matrix` and `quantize_q6_k_matrix` in
  `crates/aprender-quant/src/quantize.rs`.
- Test: `falsify_qs_008_padded_rows_survive_the_file`.
- Not proved: what is lost when the values of a block are quantized.

**`ProvableContracts.Theorems.Quantization.GgufKQuantSize`**
- Proved: for the 8 modeled GGML quantization types `{Q4_0, Q8_0, Q2_K..Q8_K}` (codes 2, 8,
  10–15), the exact `ggml-common.h` super-block byte sizes (`Q2_K=84`, `Q3_K=110`, `Q4_K=144`,
  `Q5_K=176`, `Q6_K=210`, `Q8_K=292`, `Q4_0=18`, `Q8_0=34`), exact dyadic `block_bytes/256` ratios
  (`Q4_K = 9/16`, `Q5_K = 11/16`), strict K-quant ordering and sub-F32 compression, the `4.0` F32
  fallback on genuinely unassigned/removed GGML IDs (`{4,5,31..33,36..38} ∪ [43, ∞)`), exact floor
  byte count for `k` full super-blocks (`256` elements of `Q2_K` = `84` B, `Q8_K` = `292` B), and
  ceiling-block coverage and monotonicity.
- Code: `ggml_dtype_element_size` in `crates/aprender-core/src/format/safetensors.rs` (included into `format::tensors`).
- Test: `test_kquant_element_size_exact_block_ratio_pmat869`.
- Not proved: the 27 other live `trueno_quant::GgmlType` dtypes (`F16`, `BF16`, `F64`, `I8..I64`,
  `IQ*`, `TQ*`, `MXFP4`, `NVFP4`), non-multiple element counts or `num_elements > 2^53` `f64` cast
  rounding, and `u64` overflow.

**`ProvableContracts.Theorems.Quantization.QuantizeRoundtrip`**
- Proved: the 16-entry NF4 codebook `NF4_LUT` is strictly increasing with distinct entries anchored
  at `-1`, `0`, `1`, and the 15-threshold binary search tree `quantize_nf4` recovers the exact 4-bit
  index `quantize_nf4(NF4_LUT[i]) = i` for every `i : Fin 16` under exact `2^-28`-scaled `f32`
  literals.
- Code: `quantize_nf4` in `crates/aprender-compute/src/brick/quant_ops/nf4.rs`.
- Test: `test_nf4_roundtrip_exhaustive`.
- Not proved: quantization error on inputs outside `NF4_LUT`, NaN/Inf inputs, or AVX2 SIMD parity.

## Kernels

**`ProvableContracts.Theorems.Compute.SwigluKernel`**
- Proved: over exact real arithmetic, the matrix-projected gated linear unit maps a zero input with zero biases to zero while its sigmoid gate is zero at zero and strictly increasing on positive inputs; single-pass fused gate-and-up evaluation equals the two-pass unfused composition; and eight-lane chunked reduction with scalar tail matches scalar reduction exactly.
- Code: `swiglu` in `crates/aprender-core/src/nn/functional.rs` and `swiglu_scalar` / `swiglu_avx2` in `crates/aprender-contracts/src/kernels/swiglu.rs`.
- Test: `crates/aprender-core/src/nn/functional_tests_swiglu_contract.rs::falsify_sg_001_zero_x_preservation`.
- Not proved: IEEE-754 `f32` rounding and ULP tolerances of fused or AVX2 paths, `exp` approximation inside the sigmoid gate, or hardware SIMD/PTX instruction lowering.

**`ProvableContracts.Theorems.Compute.FftF32`**
- Proved: over exact complex numbers, octant indices stay within zero through seven and the eight-point impulse transform hits the exact axes and diagonals; four-point and one-point transforms satisfy exact closed forms and invert cleanly; plan and buffer validation reject zero, non-power-of-two, and mismatched lengths without writing outputs; real inputs satisfy Hermitian conjugate symmetry at every size and two-point complex-to-real keeps the real part; the two-dimensional separable transform matches its two-by-two closed form and the three-dimensional separable transform inverts at two-by-two-by-two alongside dimension and batch-zero guards; and the Bluestein chirp-z reformulation equals the defining discrete Fourier transform at every positive size.
- Code: `FftPlan::forward` (`crates/aprender-fft/src/stockham.rs`), `turn` (`crates/aprender-fft/src/trig.rs`), `fft_3d` and `fft_batched` (`crates/aprender-fft/src/fft3d.rs`), and `bluestein_fft` (`crates/aprender-fft/src/bluestein.rs`).
- Test: `crates/aprender-fft/src/tests.rs::falsify_fft_f32_size_4_exact_forward_and_inverse` (`FALSIFY-FFTF32-002`; companion twiddle, plan-error, real-to-complex, multidimensional, and Bluestein tests live in the same file).
- Not proved: IEEE-754 `f32` rounding, pinned FNV-1a hashes, Stockham butterfly indexing, two-dimensional inversion, three-dimensional closed-form entries, or general multi-dimensional inversion beyond two-by-two-by-two three-dimensional transforms.

**`ProvableContracts.Theorems.GEMV.TiledMatvec`**
- Proved: a matrix-vector product may be cut into chunks of rows. Every row is computed exactly
  once, and from the same bytes as in one call over the whole matrix.
- Code: `crates/aprender-serve/src/quantize/generic_matvec.rs`. The function that works in chunks
  arrives with a later change too. Test: none is tied to this proof yet.
- Not proved: what the kernel computes from the bytes of a row.

**`ProvableContracts.Theorems.PTX.FloatRounding`**
- Proved: an addition, subtraction or multiplication of 32-bit or 64-bit floats always gets a
  rounding mode that is allowed for it. Without a valid choice this is `.rn`, to the nearest.
- Code: `crates/aprender-gpu/src/ptx/builder/emit/arithmetic.rs`.
- Test: `float_f32_and_f64_add_sub_mul_honor_explicit_rounding`.
- Not proved: that the text of the instructions follows this table.

**`ProvableContracts.Theorems.MatMul.EdgeSum`**
- Proved: updating all cells of a tile together, one step after the other, gives every cell the same
  additions in the same order as a loop over that cell alone. This holds for any arithmetic, also
  with rounding. Starting the sums at `C` instead of zero would be another computation.
- Code: `SharedBBlock::edge_tile` in `crates/aprender-compute/src/blis/parallel.rs`.
- Test: `falsify_blis_010_shared_b_edge_tile_matches_scalar_loop`.
- Not proved: that the vector instructions do what the model of a step says.

**`ProvableContracts.Theorems.MatMul.RowPartition`**
- Proved: when the rows of a matrix product are shared among threads in whole blocks, every row goes
  to exactly one thread and every part starts on a block boundary. No other way to share the blocks
  has a shorter longest part. With blocks of 8 rows instead of 128, the longest part of 200 rows on
  4 threads falls from 128 to 56 rows.
- Code: `HeijunkaScheduler::partition_m`, and the size of the blocks in `row_unit`, both in
  `crates/aprender-compute/src/blis/parallel.rs`.
- Test: `falsify_threadcap_003_rows_are_shared_evenly`, and
  `finer_split_matches_the_split_by_128_rows` for the results.
- Not proved: that equal numbers of rows take equal time. For matrices with `n` and `k` up to 256 they do
  not, and the program keeps blocks of 128 rows there.

**`ProvableContracts.Theorems.MatMul.TileOrder`**
- Proved: the tiles of a matrix product may run in any order, as long as none runs twice. So the
  loops over tile rows and tile columns may be swapped, and 8 rows of `A` gathered once into a panel
  serve all tile columns. Every cell is updated exactly once. This holds for any arithmetic, also
  with rounding.
- Code: `gemm_small_strided_avx2` in `crates/aprender-compute/src/blis/compute.rs`.
- Test: `falsify_blis_009_small_strided_matches_one_cell_at_a_time`.
- Not proved: that the vector instructions of a tile do what the model of a tile says.

**`ProvableContracts.Theorems.GatedDeltaNet.HeadBlocks`**
- Proved: the value heads of one Gated DeltaNet step may run in any order, so also on several
  threads. State and output are those of the loop over all heads. Heads whose blocks overlap would
  not have this property.
- Code: `delta_rule_recurrence_gqa` in
  `crates/aprender-serve/src/gguf/inference/forward/forward_qwen35.rs`.
- Test: `qwen35_value_heads_may_run_in_any_order`.
- Not proved: what one head computes, and that the program cuts state and output as the proof does.

**`ProvableContracts.Theorems.Inference.PrefillHead`**
- Proved: a prefill that runs the LM head for the last token only ends with the same cache and the
  same logits as one that runs it for every token, and fails for the same prompts in the layers.
- Code: `forward` in `crates/aprender-serve/src/gguf/inference/forward/moe_session.rs`.
- Test: `moe_prefill_returns_the_last_logits_of_the_full_forwards`.
- Not proved: a head that fails. If it would fail for an earlier token only, the new prefill
  succeeds.

**`ProvableContracts.Theorems.Inference.StepUndo`**
- Proved: a decode step can be taken back with little more than the replaced recurrent states and
  the old lengths of the histories. The result is exactly the state before the step, wherever the
  step stopped. The replaced states must be put back newest first.
- Code: `undo_step` in `crates/aprender-serve/src/qwen4_p1_state.rs`, used by the CPU runner in
  `crates/aprender-serve/src/qwen4_cpu_runner.rs`.
- Test: `undo_step_equals_restoring_a_full_snapshot`, `failed_cpu_step_after_a_prefix_is_undone`.
- Not proved: that a step changes nothing else. The second test compares the whole state.

**`ProvableContracts.Theorems.Inference.LayerDecode`**
- Proved: the layers of a model file may be decoded in any order, if each one goes into the slot
  with its number. The result is the list of the loop from the first to the last layer.
- Code: `build_apr_layers` in `crates/aprender-serve/src/apr_transformer/mod_dequant_q4k_apr.rs`.
- Test: `layers_of_an_apr_file_keep_their_order_and_parts`.
- Not proved: that `rayon` fills the slots this way, and how one tensor is decoded.

**`ProvableContracts.Theorems.Quantization.RowGroups`**
- Proved: several rows of a matrix-vector product may be summed side by side, in squares of eight
  rows and eight columns. Every row gets the sum of its own loop from the first column to the last,
  whatever the rounding of an addition does. Several sums over one row would change the result.
- Code: `add_row_dots` in `crates/aprender-serve/src/quantize/row_dot.rs`, for the IQ types and the
  router of Qwen3-MoE (`router_logits` in `crates/aprender-serve/src/gguf/qwen3_moe_load.rs`).
- Test: `grouped_rows_equal_rows_computed_one_by_one`,
  `grouped_router_rows_equal_rows_computed_one_by_one`.
- Not proved: that the program reads the right weight for each row and column. This is tested.

**`ProvableContracts.Theorems.BLAS.BlisGemm`**
- Proved: BLIS `kc`-blocked, `k`-tail zero-padded GEMM equals scalar reference GEMM over `ℝ` (`gemm_blis_eq_ref`, `gemm_correctness`, `BG-INV-001`), and piecewise AVX2 SiLU (Cody-Waite degree-6 Taylor `exp` on `|x| ≤ 50`, falling back to `silu_scalar` for `|x| > 50`) stays within `1e-5` of scalar SiLU (`silu_avx2_parity`, `BG-INV-002`).
- Code: `gemm_blis` in `crates/aprender-compute/src/blis/compute.rs` and `Avx2Backend::swish` in `crates/aprender-compute/src/backends/avx2/mod.rs`.
- Test: `crates/aprender-compute/src/blis/tests/blis_gemm.rs::test_gemm_blis_edge_m_not_divisible_by_mr` (`FALSIFY-BLIS-002`, non-`mr`-aligned GEMM).
- Not proved: `|x| > 50` SIMD branch (scalar fallback in model), `elementwise_parity` ops `{add, sub, mul, gelu}`, AVX-512 paths, out-of-range `mr × nr` panel lanes (only `kc`-tail zero-padding is exercised at valid `(i, j)`), and IEEE-754 `f32` rounding or SIMD instruction encoding.

## Statistics

**`ProvableContracts.Theorems.Statistics.SumsOfSquares`**
- Proved: adding a constant to all values changes neither variance nor covariance. A wrong mean
  always makes the variance too large.
- Code: `cov` and its relatives in `crates/aprender-core/src/stats/covariance.rs`.
- Test: `falsify_ssq_001_values_far_from_zero`, with data sets of NIST.
- Not proved: how far a computed mean is from the true one.

**`ProvableContracts.Theorems.Statistics.MeanTests`**
- Proved: `t` and `F` do not change when the same constant is added to all values, and `F = t²` for
  two groups.
- Code: `ttest_1samp`, `ttest_ind` and `f_oneway` in `crates/aprender-core/src/stats/hypothesis.rs`.
- Test: `falsify_meantest_001_values_far_from_zero`.
- Not proved: the p-values. The next two files are about them.

**`ProvableContracts.Theorems.Statistics.BetaTail`**
- Proved: when the sum for the tail of the t or the F distribution stops, what it leaves out is at
  most the bound that the code compares it with.
- Code: `beta_sum` in `crates/aprender-core/src/stats/hypothesis.rs`.
- Test: `falsify_ibeta_tails_closed_and_published`.
- Not proved: that the whole series gives the tail. This is a classical result.

**`ProvableContracts.Theorems.Statistics.GammaTail`**
- Proved: each term of the sum for the chi-square tail is the difference of two neighbouring areas,
  and what the upward sum leaves out has a bound.
- Code: `chi_square_pvalue` in `crates/aprender-core/src/stats/hypothesis.rs`.
- Test: `falsify_chi2_tail_closed_and_published`.
- Not proved: the case of one degree of freedom, which uses other code.

**`ProvableContracts.Theorems.Statistics.Gini`**
- Proved: the sum over the gaps of the sorted values gives the Gini coefficient of the definition.
  For values that are not negative it lies between 0 and `1 - 1/n`.
- Code: `Vector::gini_coefficient` in `crates/aprender-core/src/primitives/vector.rs`.
- Test: `falsify_gini_001_closed_values`.
- Not proved: the rounding of the 64-bit sums.

## Models

**`ProvableContracts.Theorems.Metrics.TreeScores`**
- Proved: on its training rows the R² of a regression tree is never below 0. The out-of-bag score
  of a forest does not depend on rows without a vote.
- Code: `score` in `regressor.rs`, `score` and `oob_score` in `random_forest.rs`, `oob_score` in
  `random_forest_classifier.rs`, all in the folder `crates/aprender-core/src/tree`.
- Test: `falsify_dt_012_tree_r2_is_nist_smls01`.
- Not proved: targets that are all equal. The program returns 0 there.

**`ProvableContracts.Theorems.LinearModels.LeastSquares`**
- Proved: the slopes from the centred columns, with the intercept from the means, have the smallest
  squared error of all lines. With a ridge penalty, the sum of error and penalty is the smallest.
- Code: `solve_least_squares` in `crates/aprender-core/src/linear_model/mod.rs`.
- Test: `falsify_lm_006_nist_longley`.
- Not proved: how large the rounding error is for columns that nearly depend on each other.

**`ProvableContracts.Theorems.GLM.StandardizedColumns`**
- Proved: coefficients that are best on the standardized columns are, mapped back, best on the
  columns the user gave.
- Code: `GLM::fit` in `crates/aprender-core/src/glm/mod.rs`.
- Test: `falsify_glm_005_predictors_far_from_zero`.
- Not proved: that the fit reaches the best coefficients. See the next file.

**`ProvableContracts.Theorems.GLM.ScoreEquations`**
- Proved: the iteration stands still exactly where the likelihood is stationary in every
  coefficient, whatever the ridge is.
- Code: `GLM::irls_step` in `crates/aprender-core/src/glm/mod.rs`.
- Test: `falsify_glm_007_start_and_stop_rule_have_no_units`.
- Not proved: that the iteration gets there. That such a point is a best fit is proved only for
  counts with the log link.

**`ProvableContracts.Theorems.TimeSeries.AutoRegression`**
- Proved: solving for all lags together leaves the smallest sum of squares. A lag that is a
  combination of the others can get the coefficient 0 without any loss.
- Code: `ARIMA::estimate_ar_parameters` in `crates/aprender-core/src/time_series/mod.rs`.
- Test: `falsify_arima_ar_lags_together`.
- Not proved: that the model fits the series well.

**`ProvableContracts.Theorems.TimeSeries.MovingAverage`**
- Proved: the coefficient of a first-order moving average depends on the correlation of neighbouring
  values. The fixed value `1/4` of the old code is right for one correlation only, `4/17`.
- Code: `ARIMA::fit` in `crates/aprender-core/src/time_series/mod.rs`, which refuses such models.
- Test: `test_arima_with_ma_component`.
- Not proved: that `fit` refuses them. This is tested.

**`ProvableContracts.Theorems.Classification.SvcRbfSmoRefactor`**
- Proved: symmetric kernel matrix, row/column decision equivalence, SMO box bounds `0 ≤ L ≤ H ≤ C`, SMO box+equality preservation, and `DualProblem::second_index` (`j ≠ i`, `|E_i - E_j| > 0`) via `svc_rbf_smo_refactor_sound`.
- Code: `SVCRbf::fit` in `crates/aprender-core/src/classification/svc_rbf.rs`.
- Test: `tests_svc_smo_reference::fit_matches_the_repeating_solver` (`SR-INV-006`).
- Not proved: IEEE-754 floating-point rounding and argmax optimality across ties (tested in Rust).

**`ProvableContracts.Theorems.Classification.ConstantColumn`**
- Proved: a column with the same value in every training row, and one variance for all classes, does
  not change the probability of any class. So the code may leave it out.
- Code: `fit` in `crates/aprender-core/src/classification/discriminant_analysis.rs`.
- Test: `falsify_da_constant_007_constant_column_changes_nothing`.
- Not proved: columns that are only nearly constant.

## Serving

**`ProvableContracts.Theorems.Serving.StreamDecode`**
- Proved: keeping the finished text and at most three left-over bytes gives, after every token, the
  text that decoding all tokens again gives, wherever the tokens cut a character.
- Code: `StreamDecoder` in `crates/aprender-serve/src/gguf/stream_decode.rs`.
- Test: `falsify_stream_decode_001_equals_decoding_everything_again`.
- Not proved: that the byte ranges in the proof are those of Rust's `from_utf8`, and that the program
  turns a token into the right bytes.

**`ProvableContracts.Theorems.Serving.StopWindow`**
- Proved: if the old text holds no stop sequence, a search that starts one byte less than the longest
  stop sequence before its end finds one exactly when a search of the whole text does.
- Code: `Qwen35StreamText::push` in `crates/aprender-serve/src/api/qwen35_completions_backend.rs`.
- Test: `falsify_stream_decode_002_stream_steps_equal_the_whole_reply_decoded_again`.
- Not proved: that every client gets the text in the same pieces from another backend.

**`ProvableContracts.Theorems.Tokenizer.ByteGlyph`**
- Proved: the glyph of a byte in a GPT-2 style vocabulary leads back to that byte, for all 256 bytes
  and so for every text. The rule that the banco server used before was right only below `0x7F`.
- Code: `gpt2_unicode_to_byte` in `crates/aprender-serve/src/gguf/utils.rs`, used by `decode_tokens` in
  `crates/aprender-orchestrate/src/serve/banco/inference.rs`.
- Tests: `falsify_bpe_decode_003_every_byte_comes_back_from_its_glyph` and
  `falsify_bpe_decode_004_every_byte_comes_back`.
- Not proved: that the server recognises which kind of vocabulary a model has.

**`ProvableContracts.Theorems.Serving.PrefillLastLogits`**
- Proved: running the output layer for the last prompt token alone leaves the same cache and the same
  logits as running it for every token. Leaving out the step after the last token of a reply does not
  change the reply.
- Code: `forward_tokens_with_cache` in
  `crates/aprender-serve/src/gguf/inference/forward/ffn_block.rs` and `generate` in
  `crates/aprender-orchestrate/src/serve/banco/inference.rs`.
- Tests: `prefill_returns_the_last_logits_and_cache_of_the_full_forwards` and
  `falsify_kce_007_generation_equals_the_loop_that_computed_every_logit`.
- Not proved: that the output layer leaves the cache alone. The proof takes this from the shape of
  the code. An error in the step that is left out is no longer reported.

**`ProvableContracts.Theorems.Serving.PerModelTokenizer`**
- Proved: a tokenizer that is built for the first request and kept with its model gives every later
  request the ids of a freshly built one, for any order of requests to any models. One tokenizer for
  all models would not.
- Code: `MappedGGUFModel::encode` in `crates/aprender-serve/src/gguf/model.rs`, `encode_text` in
  `crates/aprender-orchestrate/src/serve/banco/model_slot.rs`, and
  `EmbeddedTokenizer::logprobs_tokenizer` in `crates/apr-cli/src/commands/serve/handlers.rs`.
- Tests: `falsify_ptc_001_kept_tokenizer_tables_encode_as_tables_built_each_time`,
  `falsify_ptc_002_a_new_model_never_sees_the_last_ones_ids` and
  `falsify_ptc_003_the_logprobs_tokenizer_is_built_once_and_equals_a_fresh_one`.
- Not proved: that two requests at the same moment build it once. This rests on `OnceLock`.

## Tokenizer Training

**`ProvableContracts.Theorems.Tokenizer.MergeIds`**
- Proved: when a merge gives a string that is already a token, the token keeps its id, and only a
  new string gets the next id. So no two tokens ever share an id, after any number of merges. The
  old rule, the next id in every case, gives a token that was already there and the next new token
  the same id.
- Code: `train_fast` and `train_naive_reference` in `crates/aprender-train/src/tokenizer/bpe.rs`.
- Test: `bpe_training_gives_every_token_its_own_id`, which trains twice, so that the second run
  rebuilds tokens of the first.
- Not proved: that the Rust code follows this model. The two hash maps are modelled as one function
  from token to id.

**`ProvableContracts.Theorems.Tokenizer.MergeHeap`**
- Proved: if the heap holds an entry with the current count for every pair that is still there,
  and the entry on top is current, its pair is the one a full count of the corpus would merge: the
  largest count, the smaller pair on equal counts. Throwing away an outdated top keeps that true,
  and so does pushing one entry for each pair whose count changed; without that push it can fail.
  A merge leaves a word without the pair as it is, so the code may visit only the words that hold
  the pair, and taking off the old pairs of those words and adding their new ones gives the counts
  of the merged corpus.
- Code: `bpe_merge_loop` in `crates/aprender-core/src/text/tokenize/bpe_training.rs`, used by
  `BpeTokenizer::train` and `train_with_special_tokens`.
- Test: `bpe_training_matches_a_full_recount_per_merge`, against a full recount kept in the test,
  and against the old code wherever no two pairs tie.
- Not proved: that the Rust code follows this model, and that `i64` counts do not overflow. The
  model writes a pair as one number; the code compares `(left, right)` in the same order.
## The Gate for Inference, Compute and Training

A contract makes promises, its *proof obligations*. For the contracts of three areas a pull request
is checked with

```text
pv discharge gate contracts --base origin/main
```

It reads files and git, starts no Lean, and needs the full git history of the branch.

**Which contracts.** `contracts/proof-areas.json` lists them by area, together with the code of each
area. The name of a contract plays no role. A contract that is tied to this code and is not listed
fails the gate. It is tied if a `binding.yaml` binds it there, if the code names it in `contract("...")`,
or if its own text names the directory or `-p <crate>`. If the contract is about something else, put it
under `outside` with a reason. A new contract without any such tie is only named in the output.

**What an obligation counts as.**

| Counts as | When |
|---|---|
| proved | `lean.status: proved`, the theorem is in a fresh `discharge-summary.json`, and a file in `Challenge/` states it |
| exempt | `lean.status: not-applicable`, with `lean.reason` (why Lean cannot prove it) and `lean.test` (a Rust test that exists and is not ignored) |
| open | everything else |

An exemption looks like this. Speed, files, the network and exact float rounding are typical reasons.

```yaml
lean:
  theorem: none
  status: not-applicable
  reason: The promise is about the speed of one machine.
  test: crates/aprender-serve/src/sampling.rs::name_of_the_test
```

**What fails.** It compares with the commit where the branch left `main`.

- A contract of an area was changed, renamed or added, and one of its obligations is open.
- An area has more open obligations than `proof-areas.json` records, or the record was raised.
- An obligation, a contract or a piece of an area's code is gone. If that is right, add an entry to
  `removed` in the same change: `contract.yaml#ID`, `contract.yaml` or `code:crates/x/`, with a reason.
  An old entry covers nothing new.

Code of an area that changes without a contract is only reported. After a proof is added,
`pv discharge gate contracts --lower` writes the new, lower numbers. It never raises one.

**Exit codes.** 0 passed, 1 failed, 2 no commit to compare with, 3 a file or git could not be read.
2 is not a pass: the check could not be done.

**What it does not see.**

- Whether a theorem really says what the obligation says. The gate checks that it exists, was checked
  by Lean and has its statement written down. A person has to read the two side by side.
- Whether the Rust code does what the theorem says. That is why `pv lean-status` can show 0 where this
  gate shows proofs: it counts a theorem only if a model ties it to the code, and none exists yet.
- Whether the summary is honest. It is a file, and only the job with `pv discharge run` makes it again.

**After a change to a Lean file or to a theorem name in a contract**, commit it, then run
`pv challenge gen`, `pv discharge gen-axioms` and `pv discharge run`. Until then the summary is out of
date and no theorem counts.

**`ProvableContracts.Theorems.Clustering.KMeansAssignEquiv`**
- Proved: centroid feature-major indexing `j * K + k` is injective over `[0, K) × [0, D)`, `16×16`
  blocked tiling covers every `(k, j)` centroid entry exactly once, the feature-major and row-major
  assignment loops produce identical accumulated distances and nearest-centroid labels for any fixed
  step function (without requiring associativity, including `D = 0` and `K = 0`), and thresholded
  serial vs. parallel-chunk Lloyd iterations produce identical cluster assignments.
- Code: `KMeans` in `crates/aprender-core/src/cluster/kmeans.rs` and `crates/aprender-core/src/cluster/kmeans_impl.rs`.
- Test: `both_assignment_loops_match_the_reference` and `parallel_assignment_matches_the_reference`.
- Not proved: SIMD/FMA contraction or reassociation changing the accumulation step, NaN/Inf
  tie-breaking, that `centroids_by_feature` produces the exact transpose, centroid initialization,
  or convergence.

**`ProvableContracts.Theorems.Mining.AprioriSingleItemSkip`**
- Proved: when fewer than 2 frequent 1-itemsets exist, pair generation is empty, no non-empty
  disjoint association rule can exist, the fast path matches the full pipeline while clearing prior
  `Apriori` state on refit, and binary search on `Array Nat` is unconditionally sound on hits and
  misses (including empty arrays and absent items) and complete and unique on strictly sorted arrays.
- Code: `Apriori::fit` in `crates/aprender-core/src/mining/mod.rs`.
- Test: `refit_with_one_or_no_frequent_item_drops_old_results`.
- Not proved: multi-item candidate pruning (`|L1| >= 2`), confidence thresholds, or `f64` division.

**`ProvableContracts.Theorems.GPU.CacheKeyParity`** (`ProvableContracts.Theorems.GPU.CacheKeyParity.cacheKey_injective`)
- Proved: `renderKey` is strictly injective across all 8 weight roles, layer indices, `lm_head`, and
  64-bit pointers (`ptr < 2^64`) via left-inverse `parseKey`, layer keys are unconditionally
  disjoint from `lm_head` keys, old `q4k_{:016x}` keys collide on distinct slots, and both
  last-write-wins and insert-if-absent associative weight cache insertion preserve non-interference.
- Code: `clone_layer_weights.rs`, `matmul.rs` in `crates/aprender-serve/src/gguf/cuda/`.
- Test: `clone_layer_weights_tests.rs` in `crates/aprender-serve/src/gguf/cuda/`.
- Not proved: host pointer stability across allocations, `cuda.rs:406` generic fallback, other weight-cache writers, SwiGLU FFN dispatch, or CUDA kernel numerical parity.

## Inference

**`ProvableContracts.Theorems.Inference.ServeStreamToolCalls`**
- Proved: for marker sets with no marker strictly nested inside another (shown for the concrete ASCII markers `<tool_call>` and `<function=`), the streaming detector's emitted text, extracted calls, and finish reason depend only on the flattened byte stream, while extracted calls and finish reason match non-streaming detection; extracted calls never leak into emitted text; streams without extracted calls lose no bytes; the held suffix is strictly shorter than the longest marker (at most ten bytes for the concrete markers); and requests without tools or with `tool_choice` set to none pass through unchanged.
- Code: `ToolCallDetector` in `crates/aprender-serve/src/api/stream_tool_calls.rs`.
- Test: `crates/aprender-serve/src/api/tests/stream_tool_calls_4918.rs::t3_any_split_emits_the_calls_of_the_captured_text` (`FALSIFY-SSTC-003`).
- Not proved: emitted-text parity with non-streaming detection (streamed pre-marker text may differ per contract), JSON or XML payload parsing of captured call text, UTF-8 multi-byte boundary framing, or SSE HTTP transport framing.

**`ProvableContracts.Theorems.Inference.Qwen4Messages`**
- Proved: two conversations that give a Qwen4 file the same prompt say the same, message by message.
  So every message is in the prompt, none is lost and none is moved. Needed: no text holds the end
  mark of the format.
- What the prompt does not keep: `developer` is written as `system`, and the white space around the
  text of an earlier answer is removed.
- Code: `render_official` in `crates/aprender-serve/src/chat_template_official.rs`. The template is
  data in the model file. The proof is about the one of a public Qwen4 GGUF, without tools.
- Test: `falsify_qwen4_prompt_8079_every_message_is_in_the_prompt`. It reads the table of cases out
  of the Lean file, where each row is proved for the model, and asks the renderer for the same rows.
- Not proved: that the renderer follows the template, and what the tokenizer does with the prompt.

**`ProvableContracts.Theorems.Inference.DecodeLoop`**
- Proved, for every model, sampler, budget and list of stop tokens: an answer holds no stop token, is
  at most the budget long, and is shorter exactly when a stop token was picked. So `finish_reason`
  is true: `stop` for an answer that ended, `length` for one the budget or the context cut.
- Proved too: the prompt and its answer fit the context, no answer is longer than `max_tokens`, and
  one that ends for `length` has every token the two allow.
- Code: `run_timed_phases_streaming_stops` in `crates/apr-cli/src/commands/qwen4_bench_metrics.rs`
  and `finish_reason` in `crates/apr-cli/src/commands/qwen4_run.rs`, both for Qwen4 files.
- Tests: `falsify_qwen4_end_8079_an_answer_ends_at_a_stop_token_or_the_budget` and
  `falsify_qwen4_reason_8079_the_reason_is_that_of_the_lean_model`. Each reads its table of cases
  out of the Lean file, where the rows are proved for the model.
- Not proved: which tokens of a file are stop tokens.

**`ProvableContracts.Theorems.Inference.DictGet`**
- Proved: `dict.get` in a chat template gives the value stored under the key, also if that value is
  `none`. A missing key gives the default, or `none` without one. Most of this is the definition.
- Proved too: no simpler rule does the same. "The default where the value is `none`" differs exactly
  where a `none` is stored, and the plain lookup has no value for a missing key.
- Code: `dict_get` in `crates/aprender-serve/src/chat_template_official.rs`.
- Test: `falsify_template_get_8079_dict_get_is_that_of_the_lean_model`. It reads the table of cases
  out of the Lean file, where each row is proved for the model.
- Not proved: that the template asks for the right keys.

**`ProvableContracts.Theorems.Inference.RequestFields`**
- Proved: a field of a request that neither the route nor the table names is refused, whatever its
  value. Four names pass with every value: `user`, `stream_options`, `repeat_last_n` and `stream`;
  `stream` has a refusal of its own behind the table.
- Proved for a body that passes: the four penalties, the bias and `min_p` change no logit and drop no
  token. A temperature is at least 0 and a `top_p` lies between 0 and 1.
- Code: `qwen4_obeys` and `qwen4_refused_field` in
  `crates/apr-cli/src/commands/serve/handler_qwen4.rs`.
- Test: `falsify_qwen4_fields_8079_the_table_is_that_of_the_lean_model` reads the 34 rows out
  of the Lean file, where each is proved for the model, and asks the server for each value.
- Not proved: that the accepted values of the other names, such as `store` and `tools`, ask for
  nothing. The reason stands beside each in the code. The fields of a message are checked elsewhere.
- Proved too: `max_tokens`, `top_k`, `seed`, `top_logprobs`, `n` and `best_of` take whole numbers
  only, so `1.0` is refused there. `max_tokens` and `seed` also take -1, for "not set".
- Proved for a chat: it answers no more tokens than each of `max_tokens` and `max_completion_tokens`
  allows, and 32 if neither is given. `developer` is read as `system`, and no other two roles are
  taken for one another. Code: `qwen4_chat_prompt`. Test:
  `falsify_qwen4_limit_8079_limits_and_roles_are_those_of_the_lean_model`, 14 and 6 rows.

**`ProvableContracts.Theorems.Inference.ChatHistory`**
- Proved: a Qwen4 chat sends the system text, every kept pair of question and answer since the
  last `/clear`, in order, and the question. A turn that fails or ends inside its thinking changes
  nothing.
- Proved: with thinking on, the kept answer is what follows the first end mark, without the line
  ends in front. Without a mark there is no answer. With thinking off the whole reply is the
  answer.
- Code: `Memory`, `answer_part` and `Conversation` in `crates/apr-cli/src/commands/chat/chat_qwen4.rs`.
- Tests: the two `falsify_chat_history_8079_*` read their tables out of the Lean file, where the
  rows are proved for the model. `apr_chat_does_not_keep_a_reply_that_ended_while_thinking` types
  into the binary.
- Not proved: that `turn` and `repl` call `Memory` as the model says. The tests that type into the
  binary show it for `/clear`, `/system`, a turn lost in its thinking and a question that is too
  long.

**`ProvableContracts.Theorems.Inference.RunOptions`**
- Proved: which options of `apr run` pass for a Qwen4 file, as a plain condition on each. What is
  refused asked for something the decoder does not do, and the first such check gives the name.
- Proved: at a value that passes, the penalty for repeated tokens leaves every logit as it is.
- Code: `refuse_unbuilt_options` in `crates/apr-cli/src/commands/qwen4_run.rs`.
- Test: `falsify_qwen4_options_8079_the_rows_of_the_lean_table` reads its table out of the Lean
  file, where each row is proved for the model, and compares the refused name.
- Not proved here: that no option is forgotten. The compiler sees to that: the function takes the
  options apart field by field, so a new one does not compile until it is named there. That an
  option on the list of the obeyed ones is obeyed is shown by tests. A temperature that is not a
  number is refused too; the model has real numbers only.

## Formats and Embeddings

**`ProvableContracts.Theorems.Embedding.TiedZeroByte`**
- Proved: for the container's output-layer names (`lm_head.weight`, `output.weight`), canonical
  embedding candidates (`TIED_EMBED_CANDIDATES`), 2-D `[vocab, hidden]` shape check, and non-empty
  embedding payload check, a 0-byte tied output layer resolves to the matching embedding table,
  while any untied, non-output, non-2D, dimension-mismatched, or empty-embedding layer is refused.
- Code: `resolve_tied_embed_name` in `crates/aprender-core/src/format/dequant_ext.rs` and
  `AprReader::read_tensor_as_f32` in `crates/aprender-core/src/serialization/apr/mod.rs`.
- Test: `test_tied_placeholder_readers_and_all_export_formats`.
- Not proved: byte-level dequantization of the resolved embedding tensor.

**`ProvableContracts.Theorems.Inference.Wasm32InferenceParity`**
- Proved: 4 GiB WASM32 ceiling, combined weights+KV+reserve budget with exact deficit, forced-WebGPU refusal, WebGPU binding-split ceiling cover, `dequant_verdict` 80% (`5*peak ≤ 4*m`) fail-closed RAM guard, and serial-vs-chunked Q4K GEMV parity (`wasm32_uma_budget_and_dequant_sound`).
- Code: `validate_wasm_runtime_budget` in `crates/aprender-train-common/src/wasm_budget.rs` and `dequant_verdict` in `crates/aprender-serve/src/contract_gate.rs`.
- Test: `wasm_budget_tests::p10_weights_kv_reserve_over_limit_refused` (`FALSIFY-UMA-WASM-003`).
- Not proved: WASM host-import trapping and `wasmi` runtime execution (verified by `wasm32_engine_parity_expanded_and_packed`).

**`ProvableContracts.Theorems.Inference.AprQ4kLmHeadPolicy`**
- Proved: exact 6-branch dispatch of `validate_apr_q4k_lm_head` (quantized `lm_head` never falls back to tied embeddings), F32 upload skip guard, and 4-way forward LM-head dispatch (`apr_q4k_lmhead_policy_sound`).
- Code: `validate_apr_q4k_lm_head` in `crates/aprender-serve/src/gpu/adapters/apr_q4k_lmhead.rs`.
- Test: `apr_q4k_lmhead_tests::untied_f32_lm_head_refused_in_apr_q4k` (`ALFCC-INV-003`).
- Not proved: raw tensor byte equality and CUDA kernel numeric output (tested in Rust).

**`ProvableContracts.Theorems.Inference.TiedLmHeadZeroLogits`**
- Proved: 0-byte non-empty rank-2 metadata-matching tied `lm_head.weight`/`output.weight` resolution soundness and unconditional `logitsValid` iff non-empty, finite, and not all-zero (`tied_lmhead_and_zero_logits_sound`).
- Code: `AprV2Model::get_tensor_f32` in `crates/aprender-serve/src/apr/loading_mmap.rs` and `check.rs`/`stage.rs`.
- Test: `vocab_lmhead_parity::apr_v2_model_matches_owned_quantized_on_tied_zero_byte_lm_head` (`ALFCC-INV-004`).
- Not proved: mmap byte decoding and floating-point NaN/Inf bit encoding (tested in Rust).

**`ProvableContracts.Theorems.Document.DocumentIntegrityA`**
- Proved: exact sound-and-complete characterizations of Markdown heading hierarchy (`DI-INV-001`: empty list or starts with H1, single H1, levels in `1..=6`, no level skips), SVG safety (`DI-INV-002`: contains `<svg>`, `viewBox`, `xmlns`, zero `<script>`/`<foreignObject>`), and GFM table column parity (`DI-INV-003`).
- Code: `validate_heading_hierarchy`, `validate_svg`, `validate_tables` in `crates/aprender-contracts/src/doc_integrity.rs`.
- Test: `crates/aprender-contracts/src/doc_integrity_tests.rs::falsify_doc_001_heading_skip` (`FALSIFY-DOC-001`, heading skip; companion SVG/table tests live in `doc_integrity_tests.rs`).
- Not proved: raw Markdown/XML lexical parsing, XML tree root placement vs substring `<svg>`, SVG `width/height ∈ (0, 10000]` bounds, exact `xmlns` URI matching, or `DI-INV-007..008`, `DI-BND-009..010` (unimplemented in Rust).

**`ProvableContracts.Theorems.Document.DocumentIntegrityB`**
- Proved: exact sound-and-complete characterizations of line-level README drift detection (`DI-POST-004`: `¬isStale ↔ actual = generated`), link well-formedness (`DI-INV-005`: non-empty, no `javascript:` prefix, no spaces), and code fence language tags (`DI-INV-006`).
- Code: `detect_readme_drift`, `validate_links`, `validate_code_fences` in `crates/aprender-contracts/src/doc_integrity.rs`.
- Test: `crates/aprender-contracts/src/doc_integrity_tests.rs::falsify_doc_007_readme_drift` (`FALSIFY-DOC-007`, README drift; companion link/fence tests live in `doc_integrity_tests.rs`).
- Not proved: Markdown lexical extraction of links/fences, README trailing-whitespace/final-newline normalization and `generate_readme`, `KNOWN_LANGUAGES` or whitespace-only fence tags, filesystem link target resolution, HTTP reachability, or case-folded URL scheme normalization.

**`ProvableContracts.Theorems.Security.AprModelSecurity`**
- Proved: byte-exact AEAD XOR-stream roundtrip with payload length and `12+16` wire framing (`AMS-RT-001`), non-vacuous 16-byte tag tamper rejection plus ciphertext, 12-byte nonce, and wrong-key rejection when MAC differs (`AMS-INV-002`), manifest tensor coverage and hash-mismatch rejection (`AMS-POST-003`), and injective length-prefixed KDF input framing with sound-and-complete Argon2id minimum parameter validation (`65536 KiB / 3 / 1`, satisfied by default `65536 KiB / 3 / 4`, `kdf_framing_and_params`).
- Code: `encrypt_model`, `decrypt_model`, `EncryptionConfig` (ChaCha20-Poly1305 + Argon2id; contract header cites AES-256-GCM) in `crates/aprender-registry/src/crypto.rs` and `crates/apr-cli/src/commands/publish.rs`.
- Test: `crates/aprender-registry/src/crypto.rs::test_encrypt_decrypt_roundtrip` (`FALSIFY-SEC-001`, roundtrip; companion tamper/manifest tests live in `crypto.rs` and `publish_tests.rs`).
- Not proved: `AMS-DET-004` unconditional salt-injectivity into 32-byte keys (remains `sorry`; false by pigeonhole on unbounded `Bytes`), cryptographic IND-CCA2/MAC/SHA-256/Argon2id collision resistance, nonce uniqueness across calls, constant-time tag verification / timing side-channel resistance, distinct-key ciphertext inequality (`encrypt(m, k1) ≠ encrypt(m, k2)`), tensor-name keying in manifests (modeled positionally as `List Bytes`), canonical JSON serialization, and cryptographic manifest signing.

## Contracts With No Open Proof

Every promise of the contracts in this section is proved, or is closed by a named Rust test because it
is about float rounding or about the running program. The proofs of this section are over the reals, so
float rounding is not covered, except where an entry says that the values may be of any type.

**`ProvableContracts.Theorems.Attention.ScaledScoreGuarantees`** (`contracts/attention-scaling-v1.yaml`)
- Proved: scores have shape n × m; independent entries with mean 0 and variance 1 give a score of
  variance 1; with QK-norm weights of at most 1 a score is at most √d_k; division by √d_k raises the
  entropy of the softmax for every row whose scores are not all equal.
- Code: `scaled_dot_product_attention_seeded` in `crates/aprender-core/src/nn/transformer/`.
- Test: `falsify_ascl_006_shape_correctness` (the shape only).
- Not proved: that trained projections have unit variance. A trained weight above 1 can exceed √d_k.

**`ProvableContracts.Theorems.RMSNorm.QkHeadNorm`** (`contracts/qk-norm-v1.yaml`)
- Proved: a head whose mean square is at least 5 ε gets an RMS between 0.9 and 1; the output is bounded;
  a second pass changes little; a zero head stays zero; heads do not affect each other.
- Code: `apply_per_head_rms_norm` in `crates/aprender-serve/src/gguf/ops.rs`.
- Test: `pmat799_qk_norm_matches_independent_reference` (one head).
- Not proved: the GPU kernel. That the AVX2 norm is within 8 ULP of the scalar one is tested, by
  `test_rmsnorm_simd_within_8_ulp_of_scalar_at_head_widths`. For heads small against √ε the RMS is not
  near 1.

**`ProvableContracts.Theorems.Transpose.BlockedKernel`** (`contracts/transpose-kernel-v1.yaml`)
- Proved, for values of any type: the AVX2 transpose leaves the same buffer as the scalar one, and moves
  every element exactly once.
- Code: `transpose_avx2` in `crates/aprender-contracts/src/kernels/transpose.rs` and
  `transpose_avx2_impl` in `crates/aprender-compute/src/blis/transpose.rs`.
- Test: `falsify_tp_004_avx2_scalar_parity`.
- Not proved: the parallel path, and that the processor follows the lane rules of the four intrinsics.

**`ProvableContracts.Theorems.Training.DropoutLayer`** (`contracts/dropout-v1.yaml`)
- Proved: evaluation gives back the input; training keeps the shape and has the input as its mean, if
  the draws are independent and uniform; the constructor takes exactly the p in [0, 1).
- Code: `Dropout` in `crates/aprender-core/src/nn/dropout/`.
- Test: `falsify_do_002_unbiased_expectation`.
- Not proved: the quality of the generator. That the free function and the attention layers check p too is
  tested, by `falsify_do_005_every_entry_refuses_a_bad_probability`.

**`ProvableContracts.Theorems.Training.LossFunctions`** (`contracts/loss-functions-v1.yaml`)
- Proved: all losses are non-negative on their domains; a perfect prediction gives zero; BCE grows as
  predictions move away from their labels; the Huber loss is smooth at ±δ; L1 is symmetric.
- Code: the losses in `crates/aprender-core/src/nn/loss.rs` and `crates/aprender-core/src/loss/`.
- Test: `falsify_lf_007_bce_pos_weight_pytorch_parity`.
- Not proved: the stored L1 gradient, the agreement with PyTorch, and that `with_pos_weight` refuses a
  weight that is negative or not finite; these are tested.

**`ProvableContracts.Theorems.Clustering.LloydIteration`** (`contracts/kmeans-kernel-v1.yaml`)
- Proved: each point gets a nearest centroid; the objective is non-negative and never grows from round
  to round; a cluster with points gets their mean, and an empty one keeps its centroid. For values of any type:
  labels are below K, and the loops by feature and in parallel give the labels of the loop by row.
- Code: `kmeans_assign_scalar` and `kmeans_update_scalar` in
  `crates/aprender-contracts/src/kernels/kmeans.rs`, and `KMeans` in
  `crates/aprender-core/src/cluster/kmeans_impl.rs`.
- Test: `falsify_km_002_objective_never_grows_with_an_empty_cluster`.
- Not proved: descent in f32. For points far from zero compared with their spread the objective can
  grow: by up to 1 % in one round, in a run at 100000 with spread 1. That the AVX2 entry point gives
  the scalar labels is tested, by `falsify_km_005_avx2_labels_equal_scalar`.

**`ProvableContracts.Theorems.Training.PlateauScheduler`** (`contracts/reduce-lr-plateau-v1.yaml`)
- Proved: with patience N, N bad epochs in a row keep the learning rate, and the next one multiplies it
  by the factor, down to `min_lr`. While the metric improves, the rate stays. All but the size of the
  new rate holds for values of any type. Calls of `step`, which takes no metric, change no rate.
- Code: `ReduceLROnPlateau` in `crates/aprender-core/src/nn/scheduler/improvement.rs`.
- Test: `test_reduce_on_plateau_patience_strictly_greater`.
- Not proved: a metric that is NaN.
**`ProvableContracts.Theorems.Training.Qwen2WeightShapes`** (`contracts/qwen2-weight-loading-v1.yaml`)
- Proved: for the config of Qwen2.5-Coder-0.5B, the Q weight is 896 × 896, seven query heads share one
  key/value head, gate and up are 4864 × 896 and down is 896 × 4864. Q is square exactly if the heads
  divide the hidden size.
- Code: `TransformerConfig::qwen2_0_5b` in `crates/aprender-train/src/transformer/config.rs` and
  `FeedForward` in `crates/aprender-train/src/transformer/feedforward.rs`.
- Test: `falsify_wgt_009_qwen2_projection_sizes`, and `falsify_wgt_008_qwen2_ffn_weights_are_rows_of_inputs`
  for the feed-forward weights.
- Not proved: that a real file loads. The loader compares only the number of values, so it cannot see a
  gate weight in the place of a down weight.

**`ProvableContracts.Theorems.Tokenizer.SpecialTokenRegistry`** (`contracts/special-tokens-registry-v1.yaml`)
- Proved: every special token id of the nine families is below the vocabulary size of its family; every
  mapped architecture leads to exactly one family; a loaded model is accepted exactly if its present eos
  and bos ids are below its vocabulary size and the other checks pass.
- Code: `SpecialTokens` in `crates/aprender-core/src/demo/mod.rs` and `ValidatedModelConfig::validate` in
  `crates/aprender-serve/src/gguf/config.rs`.
- Test: `falsify_st_001_rust_constructors_match_yaml`.
- Not proved: that the ids are those of the published tokenizers.

**`ProvableContracts.Theorems.Training.SgdFitModes`** (`contracts/apr-stochastic-lr-v1.yaml`)
- Proved, for values of any type: the default fit is full-batch gradient descent, and a mini-batch of
  all samples gives the same model. The stochastic fit shuffles in every epoch and visits each sample
  once. The shuffle is a permutation, and the same one where `usize` has 32 bits. An SGD mode stops
  early only after an epoch in which every gradient, that of the intercept too, was small.
- Code: `LogisticRegression::fit` and `shuffle_partner` in `crates/aprender-core/src/classification/mod.rs`.
- Test: `test_minibatch_equals_batch`.
- Not proved: how random the orders are, and that the stochastic fit converges or helps a rare class.
  `test_stochastic_imbalanced` checks one such data set.

**`ProvableContracts.Theorems.Quantization.Q3kSuperBlock`** (`contracts/q3k-dequant-v1.yaml`)
- Proved, for any float arithmetic: data that is not whole 110-byte blocks is refused; each block gives
  256 values; a GGUF tensor of type 11 reaches this decoder and is never an unsupported type.
- Proved, with exact products: the first three values of the hand-computed block are 2, 0 and -8.
- Code: `dequantize_q3_k` in `crates/aprender-serve/src/quantize/dequant_q4k.rs` and
  `GGUFModel::get_tensor_f32` in `crates/aprender-serve/src/gguf/metadata.rs`.
- Test: `test_dequantize_q3_k_golden_values`.
- Not proved: that every other block decodes as in ggml, and what happens when sizes overflow.

**`ProvableContracts.Theorems.Rand.CounterGenerators`** (`contracts/rand-counter-v1.yaml`)
- Proved: Philox 4x32-10 and Threefry 4x64-20 give their published known answers; call number t of a
  generator with state gives the output at its first counter plus t; on the input of the test, each
  of the 704 bit flips changes between a third and two thirds of the output bits.
- Code: `crates/aprender-rand/src/philox.rs` and `crates/aprender-rand/src/threefry.rs`.
- Test: `falsify_rand_counter_philox_known_answers`.
- Not proved: anything about the quality of the numbers on other inputs, and the step from words to
  floats.

**`ProvableContracts.Theorems.Quantization.GgmlTypeIds`** (`contracts/ggml-type-v1.yaml`)
- Proved: the removed ids are exactly those below 43 that are no type, and are reported by name, while
  ids from 43 on are unknown; the names and sizes of the replaced enums are unchanged.
- Code: `GgmlType` and `TRAITS` in `crates/aprender-quant/src/ggml_type.rs`.
- Test: `falsify_ggmlt_003_ids_names_and_sizes`, which also compares the table of the model with
  `TRAITS`.
- Not proved: that the table is the one of upstream ggml, read at the pinned commit. Three more tests
  compare it with the extracted file, and that file with the pin.

**`ProvableContracts.Theorems.Training.CrossEntropyKernel`** (`contracts/cross-entropy-kernel-v1.yaml`)
- Proved: over exact real arithmetic, shifting logits by any constant leaves log-softmax unchanged; cross-entropy on bounded logits over a probability simplex is non-negative and bounded; for lengths divisible by eight, eight-lane chunked reduction equals scalar reduction and per-class rounding errors propagate bounded by target sum times error; exact derivatives for mean, sum, and unreduced modes match the scaled softmax-minus-target gradient; and label smoothing on the unit interval yields a non-negative target distribution summing to one whose gradient equals softmax minus the smoothed target.
- Code: `CrossEntropyLoss::forward` in `crates/aprender-core/src/nn/loss.rs` and `cross_entropy_scalar` in `crates/aprender-contracts/src/kernels/cross_entropy.rs`.
- Test: `crates/aprender-core/src/nn/loss_tests_ce_contract.rs::falsify_ce_reduction_001_sum_grad_not_divided_by_batch`.
- Not proved: scalar-tail lengths not divisible by eight for the chunked SIMD reduction, IEEE-754 `f32` overflow/underflow handling, non-finite inputs, or GPU kernel launch schedules.

**`ProvableContracts.Theorems.Training.LoraMergeSeveral`** (`contracts/lora-merge-multiple-v1.yaml`)
- Proved: merging several LoRA adapters adds, to every weight, the scaled matrix product `B A` of each;
  the merged weights act as the base with its adapters on every input; the order does not matter. For
  values of any type: a list is merged as its adapters one after the other. The code before December
  2026 multiplied element by element, and an example refutes it.
- Code: `MergeEngine::merge_multiple`, `MergeEngine::merge` and `add_delta` in
  `crates/aprender-train-lora/src/merge.rs`.
- Test: `falsify_lmm_001_merge_multiple_adds_matrix_products`.
- Not proved: float rounding. An adapter that does not fit is left out with a warning, not an error.

**`ProvableContracts.Theorems.Serving.BidirectionalWindow`** (`contracts/bidirectional-window-v1.yaml`)
- Proved: in the bidirectional mode a query sees exactly the keys at most half a window away, also with
  more queries than keys. The bounds are in order, so their difference is not negative.
- Code: `SlidingWindowAttention` in `crates/aprender-serve/src/layers/sliding_window.rs`.
- Test: `falsify_bdw_001_window_is_the_near_keys`.
- Not proved: the attention scores.

**`ProvableContracts.Theorems.Serving.SharedPageUpdate`** (`contracts/paged-kv-update-cow-v1.yaml`)
- Proved: `update_tokens` changes the token count of one sequence and nothing that another sequence
  sees; the count read back is the count set; it fails only if too few pages are free.
- Code: `PagedKvCache::update_tokens` and `get_page_mut` in
  `crates/aprender-serve/src/paged_kv/mod_paged.rs`.
- Test: `falsify_pku_001_update_leaves_other_sequences_alone`.
- Assumed: that the cache is valid at the start. `PagePool` below proves it.

**`ProvableContracts.Theorems.Serving.TensorRange`** (`contracts/gguf-tensor-range-v1.yaml`)
- Proved: a tensor gets a byte range exactly if its true bytes lie in the file, whatever size and offset
  the file claims. The range holds all values.
- Code: `tensor_range`, `GGUFModel::dequantize_at` and `GGUFModel::get_tensor_f32` in
  `crates/aprender-serve/src/gguf/metadata.rs`.
- Test: `falsify_gtr_002_range_ends_with_the_file`.
- Not proved: the other readers of tensor bytes.

**`ProvableContracts.Theorems.Softmax.RoundedSum`** (`contracts/softmax-kernel-v1.yaml`)
- Proved: for a row of up to 2^31 entries the sum of the rounded output is off from one by less than
  10^-6, if the exponentials are added up one by one in f64. No output is negative or above 1 + 10^-6.
  In exact arithmetic every output lies above 0 and is at most 1, and the sum is one.
- Code: `softmax` in `crates/aprender-core/src/nn/functional.rs`, `softmax_scalar` in
  `crates/aprender-compute/src/blis/softmax.rs`, and the softmax functions of the serving code.
- Test: `falsify_sm_010_long_rows_sum_to_one`.
- Not proved: that rounding on the machine keeps to the error bounds of IEEE 754; the error of `exp`
  itself, which the sum does not depend on. The AVX2 path adds in blocks of 256 values, and is tested.

**`ProvableContracts.Theorems.Softmax.ChosenAxis`** (`contracts/nn-softmax-dim-v1.yaml`)
- Proved: for axis 0 of a matrix each column of the result is the row kernel applied to that column, so
  it sums to one as closely as the kernel does; `-1` and `ndim - 1` give the last axis, for any number of
  axes. For `[[1, 2], [3, 4]]` the two axes give 0.1192 and 0.2689 in the first place, to 0.0001.
- Code: `Softmax` in `crates/aprender-core/src/nn/activation.rs`.
- Test: `test_softmax_dim0_column_pmat867`.
- Not proved: that the gradient gets through, which is tested. Other axes panic.

**`ProvableContracts.Theorems.Training.LearnedPositions`** (`contracts/learned-position-embedding-v1.yaml`)
- Proved: there is a result exactly when every position has a row in the table; position `pos` gets row
  `pos`, for any length and start; the output holds one row for each position. For values of any type.
  A model with absolute positions loads exactly when its file has a table of whole rows.
- Code: `position_table::checked` in `crates/aprender-serve/src/gguf/position_table.rs`,
  `LearnedPositionEmbedding` in `crates/aprender-train/src/transformer/embedding.rs` and
  `add_learned_positions` in `crates/aprender-serve/src/gguf/ops.rs`.
- Test: `falsify_pos_001_a_sequence_past_the_table_is_an_error`.
- Not proved: that every forward pass calls the function. One model is tested as a whole.
**`ProvableContracts.Theorems.Training.AdamWStepRange`** (`contracts/adamw-kernel-v1.yaml`)
- Proved, with rounding: a step runs exactly if its hyperparameters are valid and its inputs finite. Then
  the new weight and both moments are finite, whatever the size of the gradient, and the second moment is
  never negative, after any number of steps. The f64 step that replaces an overflowing one cannot
  overflow. The f32 bias factors lie between 1 and 2^24.
- Proved without rounding: the moments are moving averages, and weight decay reaches the weight only.
- Code: `adamw_step_scalar` and `StepCoeffs` in `crates/aprender-contracts/src/kernels/adamw.rs`.
- Test: `falsify_aw_004_finite_inputs_give_finite_weights_and_moments`.
- Not proved: the AVX2 and PTX versions, which tests compare with the scalar one, and the size of the
  rounding error. The PTX text was run by an interpreter in the test, not on a GPU. The AdamW optimizers
  of `aprender-core` and `aprender-train` are other code.

**`ProvableContracts.Theorems.Sparse.PageRankAndReach`** (`contracts/trueno-graph/graph-pagerank-bfs-v1.yaml`)
- Proved for every graph, tolerance and number of iterations: without rounding the PageRank scores sum to
  1. In f32 the sum is within `7 (K + 3) 2^-24` of 1, where `K` counts the edges into a node plus the
  dangling nodes, and no score is negative.
- Proved: `bfs` returns exactly the nodes that can be reached from the source, and an error for a source
  that is no node.
- Code: `pagerank` in `crates/aprender-graph/src/algorithms/pagerank.rs` and `bfs` in
  `crates/aprender-graph/src/algorithms/traversal.rs`.
- Test: `falsify_tg_001_scores_sum_to_one` and `falsify_tg_004_bfs_returns_exactly_the_reachable_nodes`.
- Not proved: that the scores converge to the PageRank vector, and the GPU versions. Assumed: every f32
  operation has a relative error of at most `2^-24`, and `K + 3 <= 2^16`.

**`ProvableContracts.Theorems.Quantization.InterleavedQ4kDot`** (`contracts/q4k-interleaved-scale-min-v1.yaml`)
- Proved over the reals: the dot product of `InterleavedQ4K` is that of the weights `dequantize_q4_k`
  gives. With `d = 0` the minimum part `-dmin * min` remains, so the result is 0 only if `dmin = 0` too. A
  wrong number of activations is refused.
- Proved exactly: the decoder of the 12 scale bytes undoes the packing of the encoder for all values.
- Code: `InterleavedQ4K` in `crates/aprender-serve/src/quantize/product.rs` and `extract_scale_min` in
  `crates/aprender-serve/src/quantize/simd.rs`.
- Test: `falsify_qism_003_zero_scale_leaves_the_minimum_part`.
- Not proved: the float rounding, which `falsify_qism_005_dot_is_within_its_rounding_bound` checks against a
  bound for the scalar and the AVX2 loop.

**`ProvableContracts.Theorems.Tensor.TensorNameSearch`** (`contracts/tensor-names-v1.yaml`)
- Proved for every table of names: a tensor is looked up under the names of the architecture, then the
  fallbacks, then the names without `model.`, and the first one there wins. If there is none, the error
  lists all of them.
- Proved: an architecture that is no key counts as `llama`, also if it differs from a key only in upper and
  lower case.
- Code: `resolve_global`, `resolve_layer` and `resolve_fused` in `crates/aprender-serve/src/tensor_names.rs`,
  `normalize_architecture` in `crates/aprender-serve/src/tensor_names_fallback.rs`.
- Test: `falsify_tname_008_names_are_tried_in_order`.
- Not proved: that the Rust tables are those of the contract, which
  `falsify_tname_001_yaml_and_rust_state_the_same_names` compares, and that real models use these names.

**`ProvableContracts.Theorems.Quantization.Int8PerRow`** (`contracts/int8-symmetric-quant-v1.yaml`)
- Proved with the f32 rounding of the code: quantizing to INT8 with a scale per row moves each weight by at
  most `(1/2 + 2^-15) * scale`. So row `r` of a matrix-vector product moves by at most that times the sum
  of `|x|`. The scale is positive for every row, the integers lie in -127 to 127, and a zero row gives the
  bias.
- Code: `calibrate_per_channel`, `quantize_with_params` and `dequantize_with_params` in
  `crates/aprender-train/src/quant/granularity/`.
- Test: `falsify_i8q_001_matvec_error_is_within_the_row_bound`.
- Not proved: the rounding of the sum over a row, and the block formats `Q8_0`, which use a scale per 32
  values. Assumed: finite weights up to `2^127`; beyond that a dequantized weight can overflow.
**`ProvableContracts.Theorems.Metrics.ClassificationCounts`** (`contracts/metrics-classification-v1.yaml`)
- Proved: accuracy, precision, recall and F1 lie in [0, 1] for all three averages, F1 is at most the
  larger of precision and recall, perfect predictions score 1, the confusion matrix counts every sample
  once, and the Micro averages are the accuracy.
- Code: `crates/aprender-core/src/metrics/classification.rs`.
- Test: `falsify_cm_009_f32_metrics_are_close_to_the_exact_fractions`.
- Not proved: float rounding. In f32 a Weighted average can be a rounding step above 1; the test bounds
  by how much.

**`ProvableContracts.Theorems.Metrics.RegressionScores`** (`contracts/metrics-regression-v1.yaml`)
- Proved: R² is at most 1, MSE, MAE and RMSE are not negative, MAE is at most RMSE, MSE is symmetric, and a
  perfect prediction has errors of 0 and, if the targets vary, R² = 1. The two sums of R² are at most
  4 n M² for values up to M, so they fit f64 for all f32 values.
- Code: `r_squared`, `mse`, `mae` and `rmse` in `crates/aprender-core/src/metrics/mod.rs`.
- Test: `falsify_rm_008_r_squared_holds_for_every_size_of_target`.
- Not proved: float rounding. The sums are in f64; the result of `mse` is f32 and overflows for errors above
  about 1e19, that of `rmse` does not.

**`ProvableContracts.Theorems.Metrics.RankingScores`** (`contracts/metrics-ranking-v1.yaml`)
- Proved: Hit@K is 0 or 1; the reciprocal rank and MRR lie in [0, 1]; NDCG@K lies in [0, 1] if no
  relevance is negative, and is 1 for items in order of decreasing relevance with a positive one. With the
  gain 2^rel - 1 it lies in [0, 1] too.
- Code: `crates/aprender-core/src/metrics/ranking.rs`, and `ndcg_at_k` in
  `crates/aprender-train/src/eval/generative/retrieval.rs`.
- Test: `falsify_rank_005_ndcg_stays_in_the_unit_interval_up_to_rounding`.
- Not proved: float rounding, which can lift NDCG just above 1; the test bounds by how much.

**`ProvableContracts.Theorems.Training.PreferenceLoss`** (`contracts/dpo-loss-v1.yaml`)
- Proved: the DPO loss is not negative, is log 2 at the reference policy, and falls strictly as the log
  ratio of the preferred answer grows. At the reference the gradient in the two log ratios is
  (-beta/2, beta/2), not 0. `gradient` is the derivative of `compute` for every label smoothing.
  `accuracy` counts the pairs with a loss below log 2. A log ratio is bounded if the token probabilities
  are.
- Code: `DpoLoss::compute`, `DpoLoss::gradient`, `DpoLoss::accuracy` and `log_sigmoid` in
  `crates/aprender-core/src/online/dpo.rs`.
- Test: `falsify_dpo_003_loss_falls_with_the_chosen_ratio`.
- Not proved: float rounding.

**`ProvableContracts.Theorems.Training.SoftTargetKl`** (`contracts/kd-loss-forward-kl-v1.yaml`)
- Proved: the forward divergence is not negative, and 0 exactly for equal distributions. The code, which
  takes no logarithm below 1e-9, computes it exactly while no probability is below that, and never more
  than V * 1e-9 beside it on the wrong side of 0 or above it. The slope of T² times the divergence in a
  student logit is the KD term of `kd_logit_gradient`; the logged loss has it above the floor.
- Code: `kd_loss`, `kd_logit_gradient` and `kd_loss_and_grad` in
  `crates/aprender-train-distill/src/kd_step.rs`.
- Test: `falsify_kd_008_soft_term_is_forward_kl_above_the_floor`.
- Not proved: float rounding. A student that gives a token less than 1e-9 has a logged loss below the
  divergence that it is trained on.

**`ProvableContracts.Theorems.Training.SgdMomentum`** (`contracts/sgd-momentum-lrsched-v1.yaml`)
- Proved: each step takes its own learning rate times the sum of the gradients so far, an older one weighted
  by a higher power of the momentum. The scalar and the SIMD step agree over every run. While the rate does
  not change, the old rule with the rate in the buffer gives the same weights.
- Code: `SGD` in `crates/aprender-train/src/optim/sgd.rs`.
- Tests: `falsify_sgd_momentum_lrsched_scalar`, `falsify_sgd_momentum_lrsched_simd` and
  `falsify_sgd_step_refs_is_step`.
- Not proved: rounding.

**`ProvableContracts.Theorems.Training.PerPositionStep`** (`contracts/distill-per-position-kd-v1.yaml`)
- Proved: a row trains on exactly the smallest of the numbers of teacher positions, student positions and
  labels, and no read is past the end; so B rows of L positions give B * L gradients. Equal logits with
  alpha = 0 give a loss and gradients of 0.
- Code: `kd_step_per_position` in `crates/aprender-train-distill/src/kd_step.rs`.
- Test: `falsify_perpos_003_agreement_is_exactly_zero`.
- Not proved: float overflow. In f32 a temperature of 1e20 gives NaN.

**`ProvableContracts.Theorems.Training.PeftLayoutMerge`** (`contracts/lora-merge-peft-layout-v1.yaml`)
- Proved: `merge` adds the scale times `B A` with `A` as rank x d_in and `B` as d_out x rank; the merged
  weights act as the base with the unmerged factors on every input. For numbers of any type `merge` and
  `QLoRALayer::merge_to_f32` give the same values.
- Code: `MergeEngine::merge` in `crates/aprender-train-lora/src/merge.rs` and
  `QLoRALayer::merge_to_f32` in `crates/aprender-train/src/lora/qlora.rs`.
- Test: `falsify_lmpl_005_merge_agrees_with_the_qlora_twin`.
- Not proved: float rounding; `falsify_lmpl_004_forward_error_is_relative_to_the_terms` bounds it.

**`ProvableContracts.Theorems.Training.UniformBiasInit`** (`contracts/linear-bias-init-v1.yaml`)
- Proved: every entry of the first bias is at most 1 / sqrt(in_features) in size. An entry is 0 exactly
  for the middle one of the 2^23 draws, so exactly one of all draws gives a bias of zeros.
- Code: `Linear::with_seed` in `crates/aprender-core/src/nn/linear.rs` and `uniform` in
  `crates/aprender-core/src/nn/init.rs`.
- Test: `falsify_lp_bias_878_zero_only_for_the_middle_draw`.
- Not proved: that the generator draws uniformly.

**`ProvableContracts.Theorems.BatchNorm.RunningBuffers`** (`contracts/batchnorm-running-stats-v1.yaml`)
- Proved: after K training passes over one batch the running mean is mu (1 - (1-m)^K) and the running
  variance 1 + (v - 1)(1 - (1-m)^K) for the unbiased variance v, so it leaves 1 exactly if v is not 1.
  The variance is never negative. Eval mode uses the buffers and keeps them.
- Code: `BatchNorm1d::forward` in `crates/aprender-core/src/nn/normalization/mod.rs`.
- Test: `falsify_brs_002_running_mean_has_the_closed_form`.
- Not proved: float rounding, which the tests bound.

**`ProvableContracts.Theorems.Training.RouterBalance`** (`contracts/moe-load-balance-loss-v1.yaml`)
- Proved: the code computes alpha N sum f_i P_i with the full softmax in P_i; the f_i and the P_i sum to
  1. Balanced shares, or balanced mean probabilities, give the loss alpha, which is not the least value:
  the loss lies between alpha / n and alpha N / k. The old sum over the routed tokens was too small.
- Code: `MixtureOfExperts::compute_load_balance_loss` in `crates/aprender-core/src/ensemble/moe.rs`.
- Test: `falsify_moe_lb_006_loss_bounds_and_a_loss_below_alpha`.
- Not proved: float rounding. A model loaded from a file does not go through the checks of the builder.
**`ProvableContracts.Theorems.Serving.PagePool`** (`contracts/paged-kv-cache-v1.yaml` and
`contracts/paged-attention-v1.yaml`)
- Proved, for every cache that the methods of `PagedKvCache` can give: a page is free or held, not both,
  and the two add up to the pool; `ref_count` counts the sequences that hold a page; no sequence holds a
  page twice; two positions have one slot only in a page that a fork shares; `get_page_mut` gives a page
  that no other sequence holds. The blocks of `allocate_blocks` come back when their sequence is freed.
  Before December 2026 they belonged to no sequence and were lost.
- Code: `crates/aprender-serve/src/paged_kv/mod_paged.rs` and `contiguous.rs` beside it.
- Test: `falsify_pkv_005_pool_stays_sound_in_mixed_runs`.
- Not proved: attention over pages, for no attention code reads a page table yet. `QuantizedPagedKvCache`
  is not modelled.

**`ProvableContracts.Theorems.Rope.ScaledFrequencies`** (`contracts/rope-extrapolation-v1.yaml`)
- Proved, over the reals: base frequencies fall from 1 for a base above 1; the NTK base is the base at the
  trained length and grows with the target; linear scaling keeps the ratios; the YaRN ramp stays in
  `[0, 1]` and never falls, and mixes each frequency with its scaled value; every block is a rotation,
  and the identity at position 0; `new` takes an NTK scaling only for more than two dimensions,
  and only scales, lengths and YaRN factors for which every divisor is positive. Before December 2026 it
  took them all, and the base or the angles could be infinite.
- Code: `crates/aprender-serve/src/layers/scaled_rope.rs`.
- Test: `falsify_rext_004_effective_frequencies`.
- Not proved: rounding. `falsify_rext_005_blocks_are_rotations` checks the blocks in f32 to 2^-22.

**`ProvableContracts.Theorems.Rope.YarnOriginalBase`** (`contracts/yarn-rope-original-base-v1.yaml`)
- Proved, over the reals: YaRN keeps the original base; past the first pair its frequencies differ from
  the NTK ones exactly if the scale is not 1; only the two NTK scalings change the base.
- Code: `crates/aprender-serve/src/layers/scaled_rope.rs`.
- Test: `falsify_yrob_001_yarn_keeps_the_original_base`.
- Not proved: rounding.

**`ProvableContracts.Theorems.Softmax.OnlineScan`** (`contracts/online-softmax-v1.yaml`)
- Proved, over the reals and for every tile size: after each tile the state is the largest score seen and
  the sum of the exponentials taken from it; the scan ends; the result is the standard softmax, so its
  weights are positive, sum to 1, keep the order and do not change with a shift. Each score is read
  three times.
- Code: `online_softmax` in `crates/aprender-serve/src/gguf/inference/forward/attention.rs`.
- Test: `falsify_osm_001_online_softmax_in_f32`.
- Not proved: rounding. The test checks the bounds for f32. There a weight can be 0. Before December
  2026 the running sum was f32, and drifted on long inputs.

**`ProvableContracts.Theorems.Attention.SlidingWindowMasks`** (`contracts/sliding-window-attention-v1.yaml`)
- Proved: which keys a query sees in the causal and the symmetric mode, and how many: up to `W` and up to
  `2 (W / 2) + 1`; the same with more queries than keys; the effective context; the sparsity of wide windows; the reach of `L` causal layers;
  over the reals, that the weights of a query sum to 1.
- Code: `crates/aprender-serve/src/layers/sliding_window.rs`.
- Test: `falsify_swa_001_who_sees_whom`.
- Not proved: rounding. `falsify_swa_009_weights_of_long_windows_sum_to_one` checks the sums in f32 to 2^-22.

**`ProvableContracts.Theorems.Serving.KvCacheBytes`** (`contracts/kv-cache-sizing-v1.yaml`)
- Proved: the bytes of a KV cache per position and layer, and that a longer sequence takes more, up to
  `u64::MAX`; a hybrid model has `L / interval` attention layers; an architecture without bias requires
  no bias weight; a projection gives its bias on a zero input.
- Code: `crates/aprender-core/src/format/model_arithmetic.rs`, and in `crates/aprender-serve/src/`
  `gpu/streaming_kv.rs`, `arch_requirements.rs` and `layers/linear.rs`.
- Test: `falsify_kv_001_memory_breakdown_kv_term`.
- Not proved: quantized caches, and overflow of `usize` in the streaming caches.
- Not proved: float rounding.

**`ProvableContracts.Theorems.Training.ClassificationLosses`** (`contracts/classification-loss-v1.yaml`)
- Proved: the cross-entropy lies between the gap from the target logit to the largest one and that gap plus
  log K; with the floor of 1e-10 under the probability it is at most log(1e10) times the class weight; the
  BCE loss is at most log 2 above the largest logit. A batch with one bad sample leaves the weights as they
  were. In a sorted leaderboard the trials that failed or diverged stand after all others.
- Code: `cross_entropy_loss`, `weighted_cross_entropy` and `bce_with_logits_loss` in
  `crates/aprender-train/src/finetune/classification.rs`, and the steps in `classify_pipeline/training.rs`.
- Test: `falsify_closs_007_classification_losses_stay_in_their_bounds`.
- Not proved: that the code finds every loss and gradient that is not finite, which is tested. Gradients that
  stay on a CUDA device are not checked.

**`ProvableContracts.Theorems.Training.MicroBatchStep`** (`contracts/batch-training-v1.yaml`)
- Proved: micro-batches of any sizes give the gradient of the whole batch, no longer than the longest gradient
  of a sample; clipping gives the norm min(norm, limit) and keeps the direction; the mean loss lies in the
  range of the losses. If one shard is not finite no replica steps, else all end with the same weights.
- Code: `accumulate_gradients`, `apply_accumulated_gradients` and `train_batch` in
  `crates/aprender-train/src/finetune/classify_pipeline/training.rs`, `clip_grad_norm_refs` in
  `crates/aprender-train/src/optim/clip.rs`, `train_batch_parallel` in `finetune/data_parallel.rs`.
- Test: `falsify_batch_003_clipping_bounds_the_norm_and_keeps_the_direction`.
- Not proved: rounding, and that the code finds every gradient that is not finite.
**`ProvableContracts.Theorems.Inference.HybridLayerDispatch`** (`contracts/hybrid-layer-dispatch-v1.yaml`)
- Proved: every valid layer index partitions exclusively into `attention` or `linear`; matrix multiplication is associative over exact reals; linear attention differs from softmax attention on a concrete `1x1` witness; asymmetric K/V head shapes are realizable while `oProj` + residual addition preserve `hiddenDim`; head grouping `nV % nK = 0` holds iff `nV = nK * g` for positive `g`; causal 1D convolution preserves sequence length; and lane-blocked SIMD linear attention (`B` blocks × `W` lanes) equals scalar `linearAttn` exactly.
- Code: `LayerStateKind`, `Qwen4RequestState`, and causal Conv1D state in `crates/aprender-serve/src/qwen4_p1_state.rs`.
- Test: `crates/aprender-serve/src/qwen4_p1_state.rs::gdn_conv_ring_matches_causal_conv1d_channel_outer`.
- Not proved: IEEE-754 `f32` FMA accumulation order differences between SIMD and scalar linear attention or GPU kernel scheduling.

**`ProvableContracts.Theorems.Agent.AgentLoop`** (`contracts/batuta/agent-loop-v1.yaml`)
- Proved: the agent loop preserves iteration and cost bounds and reaches a fixed point within `maxIter - s.iter` steps; `failed` and `done` states are absorbing and non-guard `act` transitions return to `reason`; context compaction enforces the token window while preserving the system prompt and is idempotent; parallel write-write calls require distinct resources, message appends preserve existing prefixes, and a `block` pre-hook prevents `execute`; and under the `sovereign` privacy tier, valid manifests disallow remote models and non-stdio MCP transports, unauthorized calls return `permError`, and every tool trace emits zero network egress.
- Code: `LoopGuard` in `crates/aprender-orchestrate/src/agent/guard.rs` and privacy enforcement in `crates/aprender-orchestrate/src/agent/`.
- Test: `crates/aprender-orchestrate/src/agent/runtime_tests_advanced.rs::test_sovereign_privacy_blocks_network`.
- Not proved: OS kernel Landlock/Seatbelt syscall enforcement, JSONL file crash-truncation I/O, or LLM ping-pong detection heuristics.

**`ProvableContracts.Theorems.Training.BayesianLogisticMap`** (`contracts/bayesian-logistic-map-v1.yaml`)
- Proved: over exact real arithmetic, the coordinate derivative of the un-normalized log-posterior equals `Xᵀ(y - p) - λβ`; the directional derivative of the negative gradient equals the symmetric positive-definite quadratic form `vᵀ(XᵀWX + λI)v` bounded below by `λ‖v‖²`; for `n ≥ 2` and `λ > 0`, the true stationary point at precision `λ` never coincides with the over-shrunk `(1/n)`-averaged data-gradient stationary point at precision `n·λ` for any nonzero `β`; and uniform positive step scaling `η / n` preserves the exact stationary point.
- Code: `BayesianLogisticRegression::fit` in `crates/aprender-core/src/bayesian/logistic.rs`.
- Test: `crates/aprender-core/src/bayesian/logistic_tests.rs::test_pmat864_map_targets_declared_precision_not_n_lambda`.
- Not proved: IEEE-754 `f32` rounding, gradient-ascent step-size convergence rate, or Cholesky inversion conditioning of the Laplace Hessian.

**`ProvableContracts.Theorems.Training.NormBackwardGradflow`** (`contracts/norm-backward-gradflow-v1.yaml`)
- Proved: over exact real arithmetic, the analytic backward formulas for `LayerNorm`, `RMSNorm` (without mean subtraction), `BatchNorm1d` (train mode over batch statistics), and `GroupNorm` match the exact `HasDerivAt` derivatives with respect to `gamma`, `beta`, and input `x`; scaling a nonzero derivative by a non-unit factor strictly separates it, and a concrete non-constant BatchNorm loss witness gives a nonzero `gamma` gradient.
- Code: `LayerNormBackward`, `RmsNormBackward`, `BatchNorm1dBackward`, and `GroupNormBackward` in `crates/aprender-core/src/autograd/grad_fn.rs`, wired from `crates/aprender-core/src/nn/normalization/`.
- Test: `crates/aprender-core/src/nn/normalization/tests_norm_backward_gradflow.rs::layernorm_backward_flows_grad_to_gamma_and_beta`.
- Not proved: autograd tape wiring at runtime, IEEE-754 `f32` rounding, or finite-difference step-size truncation error.

**`ProvableContracts.Theorems.Training.PoolFlattenEmbeddingGradflow`** (`contracts/pool-flatten-embedding-backward-gradflow-v1.yaml`)
- Proved: over exact real arithmetic, `Flatten` forward/backward are inverse row-major reshapes (`finProdFinEquiv`) and exact VJP adjoints; `MaxPool1d` and `MaxPool2d` backward scatter-add rules match the exact central finite-difference VJP of windowed `sup'` max-pooling at every strict per-window maximizer; `AvgPool2d`, `GlobalAvgPool2d`, and `Embedding` satisfy exact VJP adjoint identities with their forward operators; `Embedding` leaves unreferenced rows zero and accumulates repeated token indices additively (strictly distinct from overwrite when the first upstream gradient is nonzero); and central finite differences on `embeddingFwd` recover the exact `embeddingBwd` VJP.
- Code: `FlattenBackward`, `MaxPool1dBackward`, `MaxPool2dBackward`, `AvgPool2dBackward`, `GlobalAvgPool2dBackward`, and `EmbeddingBackward` in `crates/aprender-core/src/autograd/grad_fn.rs`.
- Test: `crates/aprender-core/src/nn/conv/tests_pool_flatten_backward_gradflow.rs::flatten_backward_flows_grad_to_input`.
- Not proved: runtime autograd tape graph recording, IEEE-754 `f32` rounding, out-of-bounds token index skipping (`row >= vocab_size`), or MaxPool tie-breaking order when window maxima are equal.

**`ProvableContracts.Theorems.Inference.ShardedGgufMerge`** (`contracts/sharded-gguf-merge-v1.yaml`)
- Proved: merging shards with fewer than two parts or duplicate tensor names returns an error; a valid merge unions all tensors in order with 32-byte aligned, monotonic non-overlapping offsets, preserves non-whitelisted `<arch>.*` metadata while stripping `split.*` and `general.alignment`, satisfies all loader invariants, and under the one-part-at-a-time streaming fold `runStream` keeps peak resident tensor payload at `maxPartBytes`, never exceeding total shard size.
- Code: `merge_gguf_shards` in `crates/aprender-core/src/format/gguf/merge.rs`.
- Test: `crates/aprender-core/src/format/gguf/merge.rs::merge_two_part_roundtrip`.
- Not proved: filesystem I/O, OS allocator or header-buffer heap overhead outside tensor payloads, or GGUF binary header wire parsing (checked by `merged_sharded_gguf_loads_in_realizar` in `crates/apr-cli/src/commands/pull.rs`).

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
