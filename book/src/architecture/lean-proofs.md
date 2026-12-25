# What the Lean Proofs Say

Some changes in this repository come with a proof in Lean 4. For each one this page says in plain
words what is proved, for which code, which test ties the two together, and what is **not** proved.

## Read This First

- **Some files are not there yet.** This page was merged before the files it lists. If you do not
  find a file, its change is not merged, and its test and new behaviour are not there either.
- **The proofs are about the method, not about the program.** They speak about real numbers, lists
  of rows or positions in memory. That the Rust code follows the method is tested where an entry
  names a test, and never proved. What the rounding of floats does is not proved either.
- **Where the files are.** The module `ProvableContracts.Theorems.Table.Unique` is the file
  `crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Table/Unique.lean`.

## The Rule of This Page

A new Lean file gets its entry here **in the same commit**, with its full module name.

`pv lint contracts/ --gate theorem-pairing` counts the Lean files that no book page names, and the
test `repo_tree_pv` accepts exactly the number recorded in `contracts/lint-baseline.json`. One new
file without an entry makes it fail. So does an entry for an old file, unless the same commit lowers
the recorded number with `make lint-ratchet`. The number never goes up.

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

## Kernels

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
**`ProvableContracts.Theorems.GPU.CacheKeyParity`** (`ProvableContracts.Theorems.GPU.CacheKeyParity.cacheKey_injective`)
- Proved: `renderKey` is strictly injective across all 8 weight roles, layer indices, `lm_head`, and
  64-bit pointers (`ptr < 2^64`) via left-inverse `parseKey`, layer keys are unconditionally
  disjoint from `lm_head` keys, old `q4k_{:016x}` keys collide on distinct slots, and both
  last-write-wins and insert-if-absent associative weight cache insertion preserve non-interference.
- Code: `clone_layer_weights.rs`, `matmul.rs` in `crates/aprender-serve/src/gguf/cuda/`.
- Test: `clone_layer_weights_tests.rs` in `crates/aprender-serve/src/gguf/cuda/`.
- Not proved: host pointer stability across allocations, `cuda.rs:406` generic fallback, other weight-cache writers, SwiGLU FFN dispatch, or CUDA kernel numerical parity.

## Inference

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

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
