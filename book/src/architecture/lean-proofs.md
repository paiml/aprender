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

**`ProvableContracts.Theorems.Sampling.TopKSelect`**
- Proved: finding the best `k` tokens first and sorting only those gives the same tokens in the same
  order as sorting all of them and cutting. Equal logits at the edge stay in the order of the tokens.
- Code: `sort_best_first` in `crates/aprender-serve/src/sampling.rs`.
- Tests: `falsify_sa_014_the_selection_gives_the_rows_of_the_lean_table` reads its table out of the
  Lean file, and `selecting_the_top_k_equals_sorting_everything` compares 600 longer lists.
- Not proved: that the sort and the selection of the standard library do what they promise. With a
  NaN among the logits everything is sorted, as before.

**`ProvableContracts.Theorems.Sampling.SimdArgmax`**
- Proved: 4-lane strided SIMD reduction (`argmaxSimd4`) with index-ordered horizontal merge
  (`betterPair`) and scalar tail fold returns the exact same last-maximum token index as scalar
  `argmaxLast`, including on ties.
- Code: `argmax` in `crates/aprender-serve/src/sampling.rs` and `argmax_f32_wasm_simd128` in
  `crates/aprender-serve/src/inference/wasm_simd_bookend.rs`.
- Test: `argmax_case_table` (`cargo test -p aprender-serve --lib argmax_case_table`).
- Not proved: IEEE-754 `f32` NaN handling (the SIMD path falls back to scalar on NaN) and machine
  intrinsic bit-encodings.

**`ProvableContracts.Theorems.Sampling.RepeatPenaltyVec`**
- Proved: applying repeat penalty with `ρ = 1` over any trailing `last_n` window leaves the entire
  logit list unchanged; for `ρ ≥ 1`, a repeated token with positive logit strictly weaker than an
  unpenalized competitor after division by `ρ` is never selected by `argmaxLast`.
- Code: `OwnedQuantizedModel::apply_repeat_penalty` in
  `crates/aprender-serve/src/gguf/inference/generate_quantized.rs`.
- Test: `test_repeat_penalty_changes_greedy_argmax_away_from_repeated_token` and
  `test_repeat_penalty_unity_is_byte_identical_no_op`.
- Not proved: IEEE-754 `f32` rounding, NaN logits, and in-place slice mutation.

**`ProvableContracts.Theorems.Sampling.AprSampleEquiv`**
- Proved: at temperature `T = 1`, `SeededDraw.probs 1` equals unscaled softmax; under non-greedy
  neutral parameters (`T > 0`, `k = 0` or `k ≥ len` with `k ≠ 1`, `p ≥ 1`), `aprSample` retains
  all tokens and equals temperature-only sampling; at `T = 0`, `aprSample` dispatches to
  `argmaxLast`, returning an in-bounds last global maximum on non-empty logits.
- Code: `is_greedy` / `draw` in `crates/aprender-serve/src/sampling.rs` and `sample_from_logits` in
  `crates/aprender-serve/src/apr_transformer/generation.rs`.
- Test: `temperature_zero_or_top_k_one_is_the_argmax` and
  `apr_transformer::generation::top_p_top_k_tests::{neutral_params_byte_identical_to_legacy, top_k_ge_vocab_is_neutral, greedy_unaffected_by_top_k_top_p}`.
- Not proved: IEEE-754 `f32` rounding, NaN logits, and `exp` overflow.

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

**`ProvableContracts.Theorems.Security.BrowserPolicy`**
- Proved: total, deterministic, fail-closed `BrowserPolicy::evaluate` decision kernel over `ActionCtx` (`2×7×4×4×2×5 = 2,240` contexts, zero axioms across all 9 security theorems): non-allowlisted URL schemes denied (`BR-POL-001`), `browser_eval` structurally impossible on authenticated profiles (`BR-POL-002`), zero `allow_loopback_any_port` gap (`BR-POL-003`), DNS `"localhost"` never granted loopback exemption (`BR-POL-004`), untrusted origin egress denied (`BR-POL-005`), self-HITL never elevates privileged actions (`BR-POL-006`), replayed `PUBLISH FREE` receipts hard-denied (`BR-POL-007`), valid `PUBLISH FREE` receipts strictly narrower than HITL (`BR-POL-008`), and unknown WebMCP tools unconditionally denied (`BR-POL-009`).
- Code: `evaluate_policy` in `crates/aprender-contracts/src/browser_policy.rs`, `contracts/apr-browser-policy-v1.yaml`, and exhaustive 2,240-row differential vector fixture `contracts/fixtures/browser-policy-br008-vectors.jsonl` (consumed by Track A `crates/aprender-browser`).
- Test: `crates/aprender-contracts/src/browser_policy_tests.rs::exhaustive_2240_lean_rust_differential_conformance` (`FALSIFY-BR-001`, 2,240/2,240 Lean↔Rust parity + zero-escape audit).
- Not proved: URL string parsing (`url::Url`), OS-keyring credential lookup, Ed25519 signature verification, Unix socket `peer_cred` extraction, and CDP wire framing (verified by runtime/falsification tests `BR-001..BR-007`).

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
- Not proved: the quality of the generator. The free function `nn::functional::dropout` does not check p.

**`ProvableContracts.Theorems.Training.LossFunctions`** (`contracts/loss-functions-v1.yaml`)
- Proved: all losses are non-negative on their domains; a perfect prediction gives zero; BCE grows as
  predictions move away from their labels; the Huber loss is smooth at ±δ; L1 is symmetric.
- Code: the losses in `crates/aprender-core/src/nn/loss.rs` and `crates/aprender-core/src/loss/`.
- Test: `falsify_lf_007_bce_pos_weight_pytorch_parity`.
- Not proved: a negative `pos_weight`, which the code accepts and which can give a negative loss. The
  stored L1 gradient and the agreement with PyTorch are tested.

**`ProvableContracts.Theorems.Clustering.LloydIteration`** (`contracts/kmeans-kernel-v1.yaml`)
- Proved: each point gets a nearest centroid; the objective is non-negative and never grows from round
  to round, whatever centroid an empty cluster gets; the code gives it zero. For values of any type:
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

**`ProvableContracts.Theorems.Serving.ServeCancellation`** (`contracts/apr-serve-cancellation-v1.yaml`)
- Proved: top-of-loop `CancelToken` budget bounds (`ASC-INV-001`, `ASC-INV-002`, zero decode work when pre-cancelled, `polls ≤ tokens + 1`), `CancelOnDrop` armed-drop cancellation and disarmed normal-completion invariance (`ASC-INV-003`, `ASC-INV-005`), single-abandonment streaming sink exit (`ASC-INV-004`), dedicated-thread Q4K scheduler cancellation (`ASC-INV-006`), and two-phase `StreamSettlementGate` / `settle` invariants preserving `retired_count ≤ 1` and `queue_in_flight ≤ queue_capacity` (`ASC-INV-007`).
- Code: `settle` and `StreamSettlementGate` in `crates/aprender-serve/src/api/stream_gate.rs`, `CancelToken` / `CancelOnDrop` in `crates/aprender-serve/src/generate/cancel.rs`, and `streaming_token_sink` in `crates/aprender-serve/src/api/openai_handlers.rs`.
- Test: `crates/aprender-serve/src/api/stream_gate_tests.rs::seeded_adversarial_fault_replay_preserves_all_invariants` (`FALSIFY-SERVE-CANCEL-001..013`).
- Not proved: async tokio task scheduling, HTTP socket framing, and CUDA kernel launch synchronization (covered by runtime falsifiers `FALSIFY-SERVE-CANCEL-004..011`).

**`ProvableContracts.Theorems.Serving.SharedPageUpdate`** (`contracts/paged-kv-update-cow-v1.yaml`)
- Proved: `update_tokens` changes the token count of one sequence and nothing that another sequence
  sees; the count read back is the count set; it fails only if too few pages are free.
- Code: `PagedKvCache::update_tokens` and `get_page_mut` in
  `crates/aprender-serve/src/paged_kv/mod_paged.rs`.
- Test: `falsify_pku_001_update_leaves_other_sequences_alone`.
- Not proved: that the other methods keep the cache valid, which the proof assumes at the start.
  `allocate_blocks` hands out pages that belong to no sequence.

**`ProvableContracts.Theorems.Serving.TensorRange`** (`contracts/gguf-tensor-range-v1.yaml`)
- Proved: a tensor gets a byte range exactly if its true bytes lie in the file, whatever size and offset
  the file claims. The range holds all values.
- Code: `tensor_range`, `GGUFModel::dequantize_at` and `GGUFModel::get_tensor_f32` in
  `crates/aprender-serve/src/gguf/metadata.rs`.
- Test: `falsify_gtr_002_range_ends_with_the_file`.
- Not proved: the other readers of tensor bytes.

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

**`ProvableContracts.Theorems.Compute.BlisThreadCap`** (`contracts/trueno/blis-thread-cap-v1.yaml`)
- Proved: for any `physCores >= 1`, `rayonThreads >= 1`, and GEMM dimensions `(m, n, k)`, `effectiveThreads` (combining `shouldRunSerial` for `< 8M` FLOPs or thin `< 64M` with `n < 192` and the 4-tier FLOPs cap `threadCap`) and `threadCap` both lie in `[1, physCores]`, with serial cases returning `1`; `workingSetBytes = 3 * M * K * 4 > 0` for `M, K > 0`; and Amdahl speedup `S(p, n) = 1 / ((1 - p) + p / n)` satisfies `1 <= S(p, n) <= n` with `S(1, n) = n` for `p in [0, 1]` and `n >= 1`.
- Code: `gemm_should_run_serial` and `gemm_blis_parallel` in `crates/aprender-compute/src/blis/parallel.rs`.
- Test: `crates/aprender-compute/src/blis/parallel.rs::falsify_threadcap_003_rows_are_shared_evenly`.
- Not proved: runtime OS/Rayon thread discovery, empirical hardware cache contention or L2/L3 thrashing, and `usize`/`f64` overflow or rounding (`BTC-INV-003` and `BTC-BND-004` are discharged in `MatMul.RowPartition`); contract YAML drift: `btc_thread_cap_within_cores` models `parallel.rs:64-73, 124-163` (`m * n * k`, serial `<8M` or `<64M && n < 192`, `<4B => min 8`, `>=4B => min(max(cores/2, 8), cores)`) rather than the pre-existing stale `equations.thread_cap_policy` YAML tiers (`<4B => cores/2`, `_ => cores`, domain `M*N*K*2`).

**`ProvableContracts.Theorems.Inference.RopeExtrapolation`** (`contracts/rope-extrapolation-v1.yaml`)
- Proved: over exact real arithmetic, base RoPE frequencies `theta^(-2i/d)` start at `1`, stay positive, and strictly decrease in `i`; NTK-scaled base (`alpha = 1`, `d != 2`) is identity at `L_new = L_orig` and strictly grows for `d > 2` and `L_new > L_orig`; linear interpolation preserves frequency ratios and strictly lowers frequencies for `scale > 1`; the YaRN wavelength ramp lies in `[0, 1]`, is monotone non-decreasing, clamps to `0` (full extrapolation `freq`) for `wavelen <= highWavelen` and `1` (full interpolation `freq / scale`) for `wavelen >= lowWavelen`, and preserves positivity of mixed frequencies; and 2D rotary blocks with `mscale` satisfy `R^T R = I`, `det R = 1`, squared-norm scaling by `mscale^2`, and exact norm preservation plus `pos = 0` identity when `mscale = 1` (None/Linear/Ntk/DynamicNtk).
- Code: `ScaledRoPE::compute_frequencies` and `ScaledRoPE::forward` in `crates/aprender-serve/src/layers/scaled_rope.rs`.
- Test: `crates/aprender-serve/src/layers/tests/scaled_rope.rs::test_scaled_rope_ntk_scaling`.
- Not proved: IEEE-754 `f32` rounding in `powf`/`sin`/`cos`/`ln`/`sqrt`, `dim = 2` edge case in NTK/DynamicNTK, general `alpha != 1` NTK variants, YaRN `mscale > 1` attention-temperature rescaling (which intentionally scales norms by `mscale^2`), and `ScaledRoPE::new` runtime shape/even-dim checks; contract YAML drift: `yarnRamp`/`yarnMixedFreq` follow `scaled_rope.rs:189-222` wavelength ramp polarity (`ramp = 0` extrap `freq`, `ramp = 1` interp `freq / scale`) rather than `contracts/rope-extrapolation-v1.yaml:57-67` `equations.yarn_mixed_frequency` rotation-count `s_i = 1 - ramp` polarity (`s_i = 0` interp, `s_i = 1` extrap).

**`ProvableContracts.Theorems.Training.CruxF09GradientNormTelemetry`** (`contracts/crux-F-09-v1.yaml`)
- Proved: over exact real arithmetic, `computeGradNormL2` returns distinct outcomes for empty vs non-finite gradients and yields `0 ≤ v` with `v² = sumSq` on non-empty finite vectors; `clipVec`/`clipNormPair` with `maxNorm > 0` are non-expansive (`post ≤ pre`), leave the gradient vector unchanged (`clipVec g maxNorm = g`, `post = pre`) when `pre ≤ maxNorm`, and respect the cap (`post ≤ maxNorm ≤ maxNorm + 1e-6`); `windowSlice` has length `window`, odd/even `medianOfSorted` lies in `[min, max]`, and `detectGradSpike` returns `.notEnoughHistory` for `k < window` and flags `.spike` iff `val > mult * medianOfSorted` (with dominance above `mult * max` and below `mult * min`); and `analyzeHistory` on non-empty records satisfies `numSteps = len`, `min ≤ mean ≤ max`, `allNonNegative → 0 ≤ minVal`, `maxGradNorm = none → maxExceedsCap = false`, and exact `allNonNegative`/`maxExceedsCap` equivalences.
- Code: `compute_grad_norm_l2`, `clip_grad_norm`, `detect_grad_spike`, and `analyze_history` in `crates/aprender-core/src/metrics/grad_norm.rs`.
- Test: `crates/aprender-core/src/metrics/grad_norm.rs::l2_norm_of_3_4_is_5` (plus companion clip, spike, and history tests in the same module).
- Not proved: IEEE-754 `f64` rounding/overflow/NaN/Inf (`GradVal`), in-place `f64` `sort_by` on `history[k-window..k]` (abstracted to sorted window `w0 :: ws`), `detect_grad_spike` `ratio` field and `assert!` preconditions, `clip_grad_norm` error variants (`EmptyGradients`, `NonFiniteGradient`, `NonFiniteMaxNorm`, `NonPositiveMaxNorm` — `clipNormPair [] maxNorm = (0, 0)` vs Rust `ClipOutcome::EmptyGradients` at `grad_norm.rs:78`), empty-history defaults/`num_spikes`/`clipping_non_expansive` (`+ 1e-9` tolerance at `grad_norm.rs:206-210` vs exact `<=` in YAML), and CLI `--history-file --json` dispatch/8-key JSON serialization/unimplemented live `--log-grad-norm` hook (`CF0EFDC-INV-005`, exempt via `crates/apr-cli/src/commands/grad_norm.rs::well_formed_but_empty_history_is_still_a_validation_failure` and integration test `crates/apr-cli/tests/falsification_crux_f_09.rs::falsify_crux_f_09_json_emits_aggregate_keys`).

**`ProvableContracts.Theorems.Inference.CruxE07LatencyPercentiles`** (`contracts/crux-E-07-v1.yaml`)
- Proved: for sorted non-empty `List Nat` samples, nearest-rank `nearestRankIdx p n` is monotone non-decreasing in `p` (`P50 ≤ P95 ≤ P99`), preserves strict positivity and membership, and selects `n - 1` (`max`) at `p = 100`; `validatePercentile` maps empty, out-of-range, non-finite, and negative inputs to four pairwise-distinct failure variants never equal to `.ok` (all 10 constructor disequalities); and `computePercentileLadder` returns `.pointsNotSorted` on unsorted points, `.subFailure .emptySamples` on empty samples, and `.ok` with a monotone non-decreasing ladder on valid ascending points (including `[50, 95, 99]`).
- Code: `compute_percentile` and `compute_percentile_ladder` in `crates/aprender-core/src/metrics/percentile.rs`.
- Test: `crates/aprender-core/src/metrics/percentile.rs::ladder_50_95_99_monotone_on_positive` (plus companion `empty_samples_distinct_outcome`, `p100_equals_max`, and `p50_of_sorted_1_to_10_is_5`).
- Not proved: IEEE-754 `f64` rounding/casting in `(percentile / 100.0 * n).ceil() as usize`, non-integer/non-finite `f64` percentiles, in-place `f64` `sort_by`, CLI `--percentiles` parsing/JSON formatting/live benchmarking (`CE08FD8-INV-005` exempt via `crates/apr-cli/src/commands/bench_brick_name.rs::parse_percentile_accepts_the_documented_range` and integration test `crates/apr-cli/tests/falsification_crux_e_07.rs::falsify_crux_e_07_help_mentions_default_50_95_99`; `FALSIFY-CRUX-E-07-006` blocked on GGUF fixture), and the fact that `crates/apr-cli/src/commands/bench.rs:536-545` loops over `compute_percentile` directly (mapping non-`Ok` to `null`) rather than calling `compute_percentile_ladder`.

**`ProvableContracts.Theorems.Shacl.TriBool`** (`contracts/shacl-engine-v1.yaml`)
- Proved: Kleene K3 three-valued logic (`True`, `False`, `Error`) satisfies commutativity, associativity, idempotence, involution, De Morgan laws, distributivity, absorption, and SPARQL 1.1 §17.2 `passesFilter` semantics (`passesFilter x = true ↔ x = .t`).
- Code: `TriBool` in `crates/aprender-contracts/src/ontology/sparql/expr.rs`.
- Test: `crates/aprender-contracts/src/ontology/sparql/expr_tests.rs::tribool_kleene_truth_tables_and_filter`.
- Not proved: XSD lexical parsing and IEEE-754 floating-point edge cases in `effective_boolean_value` and `compare_terms`.

**`ProvableContracts.Theorems.Shacl.VerdictLattice`** (`contracts/shacl-engine-v1.yaml`)
- Proved: `ShaclVerdict.merge` forms a bounded join-semilattice (`Conforms < Violation < Malformed < Refused`) with commutativity, associativity, idempotence, `Conforms` identity, `Refused` absorption, monotone `exitCode` (`0/1/2/3`), and fail-closed `toCoreVerdict` mapping (`toCoreVerdict .malformed = .unknown`, `toCoreVerdict .refused = .unknown`).
- Code: `ShaclVerdict::merge` in `crates/aprender-contracts/src/ontology/shacl_verdict.rs`.
- Test: `crates/aprender-contracts/src/ontology/shacl_verdict.rs::merge_exit_code_monotone` (plus commutativity, associativity, identity, and absorption tests in the same module).
- Not proved: CLI argument parsing or OS process exit-code propagation outside `ShaclVerdict::exit_code`.

**`ProvableContracts.Theorems.Shacl.PathClosure`** (`contracts/shacl-engine-v1.yaml`)
- Proved: finite-graph BFS closure (`bfsZeroOrMore`, `bfsOneOrMore`) terminates on arbitrary cyclic finite graphs (`Fin n`) and is sound and complete (`zeroOrMore_iff`, `oneOrMore_iff`) with respect to reflexive-transitive and transitive reachability.
- Code: `eval_path` in `crates/aprender-contracts/src/ontology/path.rs`.
- Test: `crates/aprender-contracts/src/ontology/path_tests.rs::eval_cycle_self_loop_and_disconnected_nodes`.
- Not proved: runtime step-budget exhaustion (`PathError::BudgetExceeded`) and RDF blank-node list parsing (`parse_property_path`).

**`ProvableContracts.Theorems.Shacl.TermOrder`** (`contracts/shacl-engine-v1.yaml`)
- Proved: canonical RDF term ordering (`Blank < Iri < Literal` with lexical form, datatype, and optional language tag) satisfies reflexivity, antisymmetry, transitivity, and totality (`term_total_order`).
- Code: `Term::cmp_canonical` in `crates/aprender-contracts/src/ontology/rdf.rs`.
- Test: `crates/aprender-contracts/src/ontology/rdf_order_tests.rs::prop_triple_cmp_canonical_total_order`.
- Not proved: UTF-8 byte-slice encoding invariants outside Unicode scalar-value lexicographic order (`test_witnessed`).

**`ProvableContracts.Theorems.Shacl.Prebind`** (`contracts/shacl-engine-v1.yaml`)
- Proved: Appendix A `$this` pre-binding invariance (`sparql_prebind_invariance`) across row extension, `FILTER`, `OPTIONAL`, and `GROUP BY`/aggregates, plus N-Triples literal escaping injectivity (`escapeChars_injective`).
- Code: `check_prebind_safety` and `eval_algebra` in `crates/aprender-contracts/src/ontology/sparql/`.
- Test: `crates/aprender-contracts/src/ontology/sparql/check_tests.rs::falsify_shacl_004_refuses_this_rebind_and_minus`.
- Not proved: full SPARQL 1.1 lexer/parser grammar coverage (`test_witnessed`).

**`ProvableContracts.Theorems.Shacl.CoreCombinators`** (`contracts/shacl-engine-v1.yaml`)
- Proved: W3C SHACL 1.0 §3.6.1.1 report conformance (`w3c_conforms_iff_empty`, `warning_only_not_w3c_conforms`), CLI exit-policy separation (`strictSeverity_policy_matches_w3c`, `violationOnly_policy_conforms_on_warning_only`), fail-closed recursive-shape re-entry refusal (`recursive_reentry_refuses`, `recursive_reentry_never_masked`), and QVS disjointness counting bound (`qvs_disjoint_count_le_total`).
- Code: `validate_shacl_full` in `crates/aprender-contracts/src/ontology/shacl_sparql_eval.rs`.
- Test: `crates/aprender-contracts/src/ontology/shacl_rdf_tests.rs::severity_message_and_deactivated`.
- Not proved: XSD regex engine and datatype lexical coercion details (`test_witnessed`).

**`ProvableContracts.Theorems.Shacl.AfStratified`** (`contracts/pvshacl-af-v1.yaml`)
- Proved: acyclic `NodeExpr` structural termination (`acyclic_nodeExpr_terminates`), static-classifier soundness for the closed constructive recursive-SCC allowlist (`isPositiveSafe_sound`: `Monotone ∧ PreservesUniverse V_s`), `NoDup` step equivalence (`nodup_step_equiv`), finite per-stratum Herbrand-base termination (`fixpoint_terminates_le_herbrand`, `≤ |H_s|`), canonical insertion-order confluence (`fixpoint_canonical_confluent`), strict `[true^^xsd:boolean]` `sh:expression` soundness (`conformsExpr_sound`), and fail-closed budget exhaustion preservation (`budget_exhausted_fail_closed`).
- Code: `stratify_af_program` in `crates/aprender-contracts/src/ontology/shacl_af/stratify.rs`.
- Test: `crates/aprender-contracts/src/ontology/shacl_af/stratify_tests.rs::stratify_recursive_scc_constructive_allowlist_witness`.
- Not proved: cryptographic BLAKE3 collision resistance for canonical DAG blank-node labels (`test_witnessed`).

**`ProvableContracts.Theorems.AprCode.Sovereign`** (`contracts/apr-code-sovereign-v1.yaml`)
- Proved: `allowEgress` blocks external network sockets in `localAirGap` mode and unconditionally blocks telemetry across all modes and endpoints (`pv_code_001_airgap_and_telemetry`); `classifyTurnReceipt` returns `inputNotConsumed` on any prompt byte drop and `ok_iff_integrity` proves `classifyTurnReceipt r expected = .ok ↔` exact byte conservation, valid 64-character lowercase hex SHA-256 prompt and model digests, and exact pinned model digest equality; `allowWrite` blocks writes to `readOnlyEvalSuite`, `readOnlyContractPin`, and `outsideWorkspace` (`allowWrite_true_iff`: `allowWrite z = true ↔ z = .workspaceWritable`); and `pass_iff_measured_green` proves `isVerifiedPass o = true ↔` `verifierRan = true ∧ verifierExitCode = 0 ∧ evalSuiteDigestIntact = true`, while unmeasured runs (`verifierRan = false`) never pass.
- Code: `allow_egress`, `classify_turn_receipt` / `validate_turn_receipt`, `allow_write`, and `is_verified_pass` in `crates/aprender-orchestrate/src/agent/sovereign/{airgap,receipt,sandbox}.rs`.
- Test: `airgap_tests::pv001_airgap_blocks_external_and_telemetry`, `receipt_tests::pv002_planted_drop_and_model_reroute_fail_loudly`, `sandbox_tests::pv004_sandbox_blocks_traversal_and_detects_tampering`, and `sandbox_tests::pv005_unmeasured_or_nonzero_verifier_never_passes`.
- Not proved: Linux `unshare -r -n` network namespace isolation, OS filesystem symlink/TOCTOU enforcement, or SHA-256/BLAKE3 cryptographic collision resistance.

**`ProvableContracts.Theorems.Rooflab.MeasurementRigor`** (`contracts/measurement-rigor-v1.yaml`)
- Proved: confound precedence (`aa_noise_floor_gate` exit 2, `thermal_throttle_void` exit 1, `power_cap_imbalance_gate` >= 15 pp exit 1 vs clean exit 0), bounded clock elasticity clamping and unit-ratio/zero-elasticity identity (`bounded_clock_elasticity`), Miller (2024) discordant-pair SE radicand non-negativity and small-sample zero-discordant inconclusive guard (`miller_discordant_pair_se`), speculative throughput domain guard and exact cross-multiplied speedup identity (`speculative_throughput_identity`), and folded Plackett-Burman exact orthogonality (`folded_pb_orthogonality`).
- Code: `crates/aprender-cgp/src/analysis/stats_rigor.rs`, `stats_rigor_clock.rs`, `non_inferiority.rs`, and `doe_pb.rs`.
- Test: `crates/aprender-cgp/src/analysis/stats_rigor_tests.rs::missing_aa_returns_exit_2` (plus companion clock, non-inferiority, and Plackett-Burman tests in `*_tests.rs`).
- Not proved: IEEE-754 `f64` rounding in OLS slope, `sqrt`, and z-score CI arithmetic, or concrete PB12/20/24/48 generator tables.

**`ProvableContracts.Theorems.Rooflab.RooflineV2`** (`contracts/roofline-model-v1.yaml`)
- Proved: GDN recurrent state read+write traffic (`gdn_recurrent_state_bytes`, `rm71bc_inv_008`), P2 DRAM ceiling tightening and state-byte monotonicity (`p2_dram_ceiling`, `rm71bc_bnd_006`), CUDA Graph+Host launch/sync ceiling positivity and strict tightening (`graph_host_ceiling`, `rm71bc_bnd_007`), positive bandwidth/compute ceilings (`rm71bc_bnd_001`), memory-bound classification (`rm71bc_inv_002`), coupled throughput upper bound (`rm71bc_bnd_003`), parameter-to-bytes and bandwidth-ceiling monotonicity (`rm71bc_mon_004`), and exact scalar/SIMD roofline equivalence (`rm71bc_eq_005`).
- Code: `crates/aprender-cgp/src/analysis/roofline_coupled.rs`.
- Test: `crates/aprender-cgp/src/analysis/roofline_coupled_tests.rs::p2_dram_ceiling_tightens_nominal_bandwidth` (plus graph+host and coupled-bound tests in the same file).
- Not proved: IEEE-754 `f64` division rounding or hardware-measured P2/P0 memory clock transitions.
## Messages

**`ProvableContracts.Theorems.Text.MessageText`**
- Proved: message text is encoded as text. Before the chat template writes a request, the check
  accepts it exactly if no field, no joined text and not the tool text holds a mark of the model,
  although only the end of a joined text is read. The number it names is that of the first message
  at fault. Taking marks out of a reply one after another ends and leaves none.
  Covers the tokens the model file marks as control tokens, and also turn marks and `<|name|>`
  tokens; other tokens it marks as user-defined are read as before.
- Code: `refuse_control_marks` and `removed_from` in `crates/aprender-serve/src/control_marks.rs`.
  `apr run` on a Qwen4 file asks through `gguf_message_prompt_text`; `apr chat` on one asks before
  every turn, in `crates/apr-cli/src/commands/chat/chat_qwen4.rs`.
- Test: `a_mark_joined_from_two_fields_or_two_messages_is_refused`, and for the two Qwen4 commands
  `apr_run_refuses_a_control_mark_in_a_chat_prompt`, `apr_chat_refuses_a_control_mark_in_a_turn` and
  `apr_chat_remembers_a_reply_without_its_marks`.
- Not proved: that a tokenizer makes a control token only out of a listed mark, a mark that the
  template and a field spell together, and a template that trims some fields and not others. A route
  whose prompt is the content of the last message alone passes that content as the only field. No
  theorem says that every entrance asks the check; the tests of each entrance show it.

**`ProvableContracts.Theorems.Text.MessageSearch`**
- Proved: the search of the program finds a mark exactly if one stands in the text, also where no
  vocabulary was read, and the loop that takes marks out of a reply leaves none.
- Code: `spelled_in` and `removed_from` in `crates/aprender-serve/src/control_marks.rs`.
- Test: `the_cases_of_the_model_hold`, on the table in
  `ProvableContracts.Theorems.Text.MessageCases`.

**`ProvableContracts.Theorems.Text.MessageCases`**
- Proves nothing new. It runs the model on a table of short cases, which the test above reads too.

## Training & Core Algorithms

**`ProvableContracts.Theorems.BpeMerge.QueueEquiv`** (`contracts/bpe-merge-queue-v1.yaml`)
- Proved: priority-queue BPE merge execution matches single-pass rule application (`queue_merges_eq_passes`, `queue_token_ids_eq_passes`) and byte-initialized token sequences under `NoSelfLeft(rules)` over unbounded `Nat` / pure lists.
- Code: `MergeIndex::encode` in `crates/aprender-train/src/tokenizer/merge_index.rs`.
- Test: `crates/aprender-train/src/tokenizer/merge_index.rs::bpe_merge_queue_shared_table_and_faults` (shared fixture `contracts/fixtures/bpe-merge-queue-cases.tsv`).
- Not proved: fixed-width `u32`/`usize` indexing (`NONE = u32::MAX`), `HashMap`/`BinaryHeap` runtime internals, or Rust-to-model extraction (`test_witnessed`).

**`ProvableContracts.Theorems.DecisionTree.StackBuild`** (`contracts/decision-tree-stack-v1.yaml`)
- Proved: polymorphic over abstract `{S L N : Type}` and `SplitRule S L N`, explicit-stack decision tree construction matches recursive tree construction (`buildStack_eq_buildRec`, `buildSlot_eq_buildRec`, `buildStackOpt_eq_buildRecOpt`), and unbounded-depth construction terminates without recursion under `ShrinkingRule S L N`.
- Code: explicit-stack tree builder in `crates/aprender-core/src/tree/`.
- Test: `crates/aprender-core/src/tree/tests_build_stack.rs::shared_table_matches_and_catches_faults` (shared fixture `contracts/fixtures/decision-tree-stack-cases.tsv`).
- Not proved: IEEE-754 `f32` Gini/MSE rounding or Rust memory-drop semantics (`test_witnessed`).

**`ProvableContracts.Theorems.LoRA.FrozenBaseGrad`** (`contracts/lora-frozen-base-grad-v1.yaml`)
- Proved: freezing base weights during LoRA backward preserves exact adjoint gradients for all trained adapter parameters, matches unfrozen backward on trained parameters, propagates gradients across mixed-input ops, accumulates across batches, and preserves optimizer steps over `ℝ`, while planted faults are refuted.
- Code: `TransformerTrainer::freeze_base_weights` in `crates/aprender-train/src/train/transformer_trainer/trainer.rs`.
- Test: `crates/aprender-train/src/train/transformer_trainer/tests.rs::test_ent_lora_002_shared_case_table_and_faults` (shared fixture `contracts/fixtures/lora-frozen-base-cases.tsv`).
- Not proved: IEEE-754 `f32` rounding or Rust autograd tape pointer/aliasing behavior (`test_witnessed`).

**`ProvableContracts.Theorems.MatMul.TiledFlip`** (`contracts/matmul-tiled-flip-v1.yaml`)
- Proved: polymorphic over arbitrary element types `{α : Type}`, flat-buffer tiled matrix transposition produces `dst[j * rows + i] = src[i * cols + j]` for all dimensions, positive tile sizes, and tile traversal permutations (`gridFlip_entry`), ignores tail elements past `rows * cols`, and refutes planted-fault transpositions (universal specification refuted at `ℕ`).
- Code: `transpose` in `crates/aprender-train/src/autograd/ops/matmul.rs`.
- Test: `crates/aprender-train/src/autograd/ops/matmul.rs::transpose_shared_table_and_fault_mutants` (shared fixture `contracts/fixtures/matmul-tiled-flip-cases.tsv`).
- Not proved: SIMD/BLIS microkernel instruction lowering or Rust slice bounds codegen (`test_witnessed`).

**`ProvableContracts.Theorems.RowSumGrad.BackwardRowSum`** (`contracts/softmax-backward-row-v1.yaml`)
- Proved: over `ℝ`, hoisting the per-row dot product in softmax backward matches per-column recomputation (`hoisted_eq_per_column`), equals the explicit Jacobian-vector product (`hoisted_eq_jacobian_vjp`), gives exact directional (`rowProb_vjp_directional_hasDerivAt`) and coordinate partial (`rowProb_vjp_partial_hasDerivAt`) derivatives for full softmax and the coordinate partial derivative (`masked_rowProb_vjp_partial_hasDerivAt`) for masked softmax, preserves masked zeros and zero row sums, and refutes 6 planted faults.
- Code: `softmax_backward_row` in `crates/aprender-train/src/autograd/ops/attention.rs`.
- Test: `crates/aprender-train/src/autograd/ops/attention.rs::softmax_backward_row_shared_table_and_faults` (shared fixture `contracts/fixtures/softmax-backward-row-cases.tsv`).
- Not proved: masked directional derivatives, IEEE-754 `f32` rounding, signed-zero accumulation order, or Inf/NaN propagation (`test_witnessed`).

**`ProvableContracts.Theorems.Inference.EmbeddingGemma2Forward`** (`contracts/embeddinggemma2-forward-v1.yaml`)
- Proved: all 9 analytic EmbeddingGemma 2 forward-pass obligations (`EG2-INV-001`..`EG2-INV-009`): permutation-equivariant file-derived layer kinds (`layerKindAt`), symmetric sliding-window local attention (`|i - j| ≤ W / 2`) with partition of unity, bidirectional global attention positive on real tokens and zero on padding, strict `silu x < geluTanh c x` separation (`c ≥ 1/2, x > 0`), padding-invariant mean pooling, projection/mean-pool commutativity, exact L2 unit normalization (`≤ 1e-5`), scale-invariant Matryoshka prefix truncation re-normalization, and padded-batch order invariance.
- Code: `EmbeddingGemma2::embed`, `truncate_to`, and `unit_length` in `crates/aprender-serve/src/gguf/inference/forward/forward_embedding_gemma2.rs` and `layer_attention_kinds` in `crates/aprender-serve/src/model_kind.rs`.
- Test: `crates/aprender-serve/src/gguf/inference/forward/forward_embedding_gemma2_tests.rs::embeds_to_a_unit_vector_of_the_output_width_eg2` (plus `a_position_outside_the_window_has_no_effect_eg2`, `truncation_keeps_the_prefix_direction_at_unit_length_eg2`, and `falsify_eg2l_003_swapped_shapes_swap_kinds`).
- Not proved: empirical external `llama.cpp` golden-vector cosine parity (`EG2-EQ-010` exempt via `crates/apr-cli/src/commands/qa_golden_embedding.rs::falsify_eg5_golden_embedding_passes_an_ordered_triple`), IEEE-754 `f32`/`f64` rounding/overflow/NaN guards, and full multi-layer trunk dynamics.

**`ProvableContracts.Theorems.Inference.AprTtftRatioVerdict`** (`contracts/apr-ttft-ratio-verdict-v1.yaml`)
- Proved: all 8 TTFT ratio verdict and phase-split obligations (`APR-TTFT-INV-001`..`APR-TTFT-INV-008`): inclusive matrix floor verdict (`floorVerdict`), true minimum over replicates (`hostMin`), fail-closed `NOT MEASURED` (exit 2) absorption on missing evidence/provenance/uncountable bands (`Provenance`, `evidenceGate`, `combineOutcome`), exact countable-band characterization (`bandCountable`) wired to exit 2, CLI-to-library exit-code bijection (`0`/`1`/`2`) disjoint from `apr` error codes (`≥ 3`), phase decomposition (`serverTtft = load_ms + prompt_ms + first_token_ms`, `checkedMarkDelta` absent on missing/out-of-order marks) plus planted-delay single-phase isolation (`phasesFromMarks`), two-call checkpoint `PrefillTimeline` bracketing and `promptMs` bound, and gap-reader per-part isolation, timed-out sample exclusion, absent-part reporting (`none`, never `0`), shift equivariance, and outcome invariance wrt phase keys.
- Code: `crates/aprender-test-lib/src/perf_gate/ttft_verdict.rs`, `crates/aprender-serve/src/api/mod_create_demo.rs`, and `crates/aprender-serve/src/session.rs`.
- Test: `crates/aprender-test-lib/src/perf_gate/ttft_verdict.rs::floor_from_matrix` (plus `min_over_replicates` and `missing_host`).
- Not proved: YAML/JSON parsing, live cryptographic SHA-256 hashing, live `Session` callback instrumentation, OS process exit propagation, and IEEE-754 `f64` percentile interpolation rounding (`test_witnessed`).

**`ProvableContracts.Theorems.Metrics.Classification`** (`contracts/metrics-classification-v1.yaml`)
- Proved: all 8 classification metric obligations (`MC-BND-001`..`MC-INV-008`) over finite multi-class predictions `y, ŷ : Fin n → Fin C` and real-valued ratios: accuracy in `[0, 1]` with `= 1` / `= 0` iff characterizations (`mc_accuracy_bounded`), per-class/micro/macro/weighted precision and recall in `[0, 1]` (`mc_precision_bounded`, `mc_recall_bounded`), F1 in `[0, 1]` with zero/diagonal identities (`mc_f1_bounded`), harmonic-mean inequality `min(p, r) ≤ F1 ≤ (p + r) / 2 ≤ max(p, r)` (`mc_f1_harmonic_le_max`), confusion matrix non-negativity, row-sum support conservation, and total conservation `∑ CM = n` (`mc_confusion_matrix_conservation`), perfect-classification unity (`mc_perfect_classification`), and multi-class single-label micro-average identity `micro_precision = micro_recall = F1_micro = accuracy` (`mc_micro_average_identity`).
- Code: `accuracy`, `precision`, `recall`, `f1_score`, and `confusion_matrix` in `crates/aprender-core/src/metrics/classification.rs`.
- Test: `crates/aprender-core/src/metrics/tests_classification_contract.rs::falsify_mc_001_accuracy_bounded` (plus `falsify_mc_002_perfect_accuracy`, `falsify_mc_003_precision_bounded`, `falsify_mc_004_perfect_f1`).
- Not proved: IEEE-754 `f32` rounding, empty-slice panic guards, `present_classes` deduplication, and `Matrix` storage layout (`test_witnessed`).

**`ProvableContracts.Theorems.Metrics.Regression`** (`contracts/metrics-regression-v1.yaml`)
- Proved: all 7 regression metric obligations (`MR-BND-001`..`MR-BND-007`) over arbitrary finite index sets `s : Finset ι` and real-valued targets/predictions `y, ŷ : ι → ℝ`: `R² ≤ 1` when `SS_tot > 0` (`mr_r_squared_le_one`, plus `R² = 0` when predicting the sample mean in `mr_r_squared_zero_at_mean`), MSE/MAE/RMSE non-negativity (`mr_mse_nonneg`, `mr_mae_nonneg`, `mr_rmse_nonneg`), Cauchy–Schwarz/Jensen ordering `MAE ≤ RMSE` for non-empty `s` (`mr_mae_le_rmse`), perfect-prediction identity `R² = 1 ∧ MSE = MAE = RMSE = 0` (`mr_perfect_prediction_identity`), and `(y, ŷ)` symmetry of MSE, MAE, and RMSE (`mr_mse_symm`).
- Code: `r_squared`, `mse`, `mae`, and `rmse` in `crates/aprender-core/src/metrics/mod.rs` (and slice-based counterparts in `crates/aprender-core/src/metrics/regression.rs`).
- Test: `crates/aprender-core/src/metrics/tests_regression_contract.rs::falsify_mr_001_r2_perfect` (plus `falsify_mr_002_r2_upper_bound`, `falsify_mr_003_r2_negative_for_bad_predictions`, `falsify_mr_004_r2_deterministic`, and `metrics_tests.rs`).
- Not proved: IEEE-754 `f32`/`f64` rounding/overflow, zero-variance/empty-slice guard branches, and length-mismatch panics (`test_witnessed`).

**`ProvableContracts.Theorems.Metrics.Ranking`** (`contracts/metrics-ranking-v1.yaml`)
- Proved: all 4 ranking metric obligations (`RANK-BND-001`..`RANK-INV-004`) over lists and finite real relevance vectors: `hit@k ∈ {0, 1}` and monotone non-decreasing in `k` (`rank_hit_at_k_binary`), reciprocal rank in `[0, 1]` with `RR = 1` iff rank-1 hit and `RR = 0` iff absent (`rank_all_metrics_bounded`), MRR in `[0, 1]` with `MRR = 1` iff all queries hit at rank 1 (`rank_mrr_bounded`), and `NDCG@k ∈ [0, 1]` with `NDCG@k = 1` for antitone rankings via the rearrangement inequality and `NDCG@k = 0` when all relevances are zero (`rank_ndcg_perfect_ranking`).
- Code: `hit_at_k`, `reciprocal_rank`, `mrr`, `dcg_at_k`, and `ndcg_at_k` in `crates/aprender-core/src/metrics/ranking.rs`.
- Test: `crates/aprender-core/src/metrics/tests_ranking_contract.rs::falsify_rk_001_hit_at_k_binary` (plus `falsify_rk_002_hit_monotone_in_k`, `falsify_rk_003_ndcg_bounded`, `falsify_rk_004_reciprocal_rank_bounded`).
- Not proved: IEEE-754 `f32` rounding, NaN/Inf behavior in `partial_cmp`, slice-length mismatch guards, and Rust `Vec::sort_by` internals (`test_witnessed`).

**`ProvableContracts.Theorems.Inference.GqaKvDimFailClosed`** (`contracts/gqa-kv-dim-fail-closed-v1.yaml`)
- Proved: both GQA KV-cache dimension guard obligations (`GKDFC-INV-001`, `GKDFC-INV-002`) in pure Lean 4: exact fail-closed characterization `validate_gqa_kv_dims = true ↔ ValidGqaDims` with in-bounds cache and current-K/V slice indexing (`gqa_kv_dim_reject_on_violation`), and zero false positives on valid GQA, empty-cache first-token, and MHA (`num_kv_heads = num_heads`) configurations (`gqa_kv_dim_no_false_positive`).
- Code: `validate_gqa_kv_dims` in `crates/aprender-serve/src/gguf/inference/attention_gqa.rs`.
- Test: `crates/aprender-serve/src/gguf/inference/attention_gqa_tests.rs::test_pmat880_kcache_not_multiple_of_kv_dim_rejected` (plus `FT-GQA-KVDIM-002..007`).
- Not proved: IEEE-754 `f32` attention arithmetic, SIMD dot/axpy numerical accuracy, and Rust `RealizarError` string formatting (`test_witnessed`).

**`ProvableContracts.Theorems.Inference.KvPageLedger`** (`contracts/kv-page-ledger-v1.yaml`)
- Proved: all 5 KV physical-page ledger obligations (`KVL-INV-001`..`KVL-INV-005`) in pure Lean 4: capacity conservation `occupied(refs) = pinned ≤ committed ≤ capacity` preserved across `new`, `reserve`, `grow`, `retract`, `discharge`, and `close` (`kvl_capacity_conservation`), atomic rejection leaving state bit-for-bit unchanged (`kvl_rejection_atomicity`), `ClosedSpent` shared-pin non-theft and exact `StoppedIssued` ticket discharge (`kvl_shared_pin_non_theft`), growth trading 1 suffix demand for 1 pin with `committed` preserved (`kvl_growth_debt_preservation`), and private-only suffix retraction when `OpenIdle` and `issued = completed` (`kvl_retraction_private_only_release`).
- Code: `KvPageLedger` in `crates/aprender-serve/src/paged_kv/ledger.rs`.
- Test: `crates/aprender-serve/src/paged_kv/ledger_tests.rs::reserve_credits_only_already_pinned_pages_and_conserves_capacity` (plus `FALSIFY-KVLEDGER-002..005`).
- Not proved: Rust `Vec<u16>` heap layout, `SEEN_BIT` MSB scratch-mask encoding, `u16`/`usize` machine overflow beyond `MAX_REFS = 32767`, and multi-row scheduler orchestration (`test_witnessed`).

**`ProvableContracts.Theorems.Training.KdLossForwardKl`** (`contracts/kd-loss-forward-kl-v1.yaml`)
- Proved: 5 knowledge-distillation forward-KL obligations (`KD-PRE-001`..`KD-INV-005`) plus `kd_forward_kl_soft_target_spec` and `kd_loss_alpha1_and_shift_invariance` over `ℝ`: positive `T²` and normalized temperature-scaled softmaxes (`kd_precondition_well_defined`), Gibbs' inequality `KL(p ‖ q) ≥ 0` (`kd_forward_kl_gibbs_nonneg`), non-negativity of soft-target KL, `T² · KL`, and combined `kd_loss` with `α = 1` pure-CE and `α = 0` soft-target boundary identities (`kd_postcondition_forward_kl_nonneg`), exact zero characterization `KL(p ‖ q) = 0 ↔ p = q` (`kd_forward_kl_zero_iff`), exact `HasDerivAt` antiderivative consistency `∂/∂s_j [T² · KL(p_t ‖ p_s)] = T · (p_s_j − p_t_j)` (`kd_loss_gradient_consistency`), and `α = 1` teacher independence / logit shift invariance (`kd_loss_alpha1_and_shift_invariance`).
- Code: `kd_loss`, `kd_logit_gradient`, and `kd_loss_and_grad` in `crates/aprender-train-distill/src/kd_step.rs`.
- Test: `crates/aprender-train-distill/src/kd_step.rs::pmat_868_kd_loss_soft_term_is_forward_kl` (plus `kd_loss_alpha_1_is_pure_ce`).
- Not proved: `KD-FRM-006` Rust shared-slice immutability (`modifies(∅)`, enforced at compile time by Rust's `&[f32]` borrow checker and `test_witnessed`), IEEE-754 `f32` rounding, probability floor clamping (`1e-9`), temperature clamping (`1e-6`), and batch-level Rust loop orchestration (`test_witnessed`).

**`ProvableContracts.Theorems.WorldLander.Core`** and **`ProvableContracts.Theorems.WorldLander.Winnable`** (`contracts/world-lander-v1.yaml`)
- Proved: all 9 lunar-lander laws (`WL-LAW-001`..`WL-LAW-009`, 10 theorems across `ProvableContracts.Theorems.WorldLander.Core` and `ProvableContracts.Theorems.WorldLander.Winnable`) in pure Lean 4 core (no Mathlib, standard axioms only): fuel bounds (`fuel_law`), no free push (`no_free_push`), termination by tick 3175 (`every_game_ends`), earned landing and no mid-air termination (`landing_is_earned`, `no_play_ends_in_the_air`), terminal idempotency (`the_end_is_final`), winnability of all 64 starts via kernel-verified witnesses (`every_start_can_be_won`), 32-bit signed no-overflow (`no_overflow`), exact vertical-speed account (`the_explanation_adds_up`), and crash reason (`every_crash_has_a_reason`).
- Code: `step`, `start`, `why`, and `pilot::play` in `crates/aprender-world/src/lib.rs` and `crates/aprender-world/src/pilot.rs`.
- Test: `crates/aprender-world/src/tests.rs::witness_lean_core_laws_on_real_and_empty_world` and `crates/aprender-world/src/tests.rs::witness_lean_winnable_on_real_and_empty_world` (plus `FALSIFY-WORLD-LANDER-001..006`).
- Not proved: Rust `i64` compiler lowering and cross-implementation Lean-vs-Rust replay (tracked in `#9787`, `test_witnessed`).

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
