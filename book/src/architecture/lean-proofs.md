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
- Proved: subtracting the largest logit before dividing by the temperature does not change the
  distribution. A token that lies `d` below the largest has at most the probability `exp(-d / T)`.
- Code: `scaled` and `draw` in `crates/aprender-serve/src/sampling.rs`.
- Test: `falsify_sa_010_tiny_temperature_draws_the_likeliest`.
- Not proved: logits that are not finite, and the filters top-k and top-p.

The penalty for repeated tokens has an older file, `Theorems/Sampling/RepeatPenalty.lean`.
- Proved: a penalty of 1 changes nothing, and a larger one never raises a logit.
- From a later change on, with `falsify_sa_009_penalty_is_bounded_and_never_raises` as its test: for
  every penalty `p` above 0 the new logit is at most `max(p, 1/p)` times as large as the old one.
- Not proved: a penalty of 0, where the program divides by 0.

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

**`ProvableContracts.Theorems.FP8.BlockScale`**
- Proved: with one scale for each block of a matrix, every value finds its scale inside the table,
  and writer and matrix product use the same one. An accepted scale is 0 or a positive normal float.
- Code: `crates/aprender-serve/src/quantize/fp8_block128.rs`. Test: none is tied to this proof yet.
- Not proved: the rounding of 32-bit floats, and sizes too large for the integer type.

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

**`ProvableContracts.Theorems.Kernels.BlockRows`**
- Proved: decoding the blocks of one row while adding gives the entry that decoding the whole
  matrix gave, and quantizing parts that end on a block gives the bytes of the whole.
- Code: the row-wise paths in `crates/aprender-serve/src/gguf/inference` and
  `quantize_k_matrix_parallel` in `crates/aprender-core/src/format/converter/streaming_quantize.rs`.
- Test: `super_block_rows_give_the_proved_cases` reads the table of the theorem file;
  `quantize_k_matrix_parallel_matches_serial_on_every_shape` and
  `rowwise_dequant_matmul_equals_the_whole_tensor_path` compare with the whole path.
- Not proved: a matrix whose shape disagrees with its data, which is quantized by its shape now.

**`ProvableContracts.Theorems.Kernels.OwnPart`**
- Proved: threads that write only their own part give the same output however they take turns,
  and an edge tile written strip by strip is the tile of the plain loop.
- Code: `attention_with_cache_gqa_into` in `crates/aprender-serve`, the edge kernels in
  `crates/aprender-compute/src/blis/microkernels/edge.rs`, and
  `covariance` in `crates/aprender-core/src/preprocessing/pca.rs`, which `PCA::fit` calls.
- Test: `covariance_gives_the_proved_cases` reads the table of the theorem file;
  `parallel_heads_equal_the_serial_kernel` and `covariance_keeps_its_bits` compare bits.
- Not proved: that the threads see the same cache and float mode, and which NaN payload stays.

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

**`ProvableContracts.Theorems.Eigen.RotationByRows`**
- Proved: for a symmetric matrix a Jacobi sweep along rows gives the sweep along columns, bit for
  bit, and keeps the matrix symmetric.
- Code: `jacobi_sweep` in `crates/aprender-compute/src/eigen/mod.rs`.
- Test: `jacobi_sweep_gives_the_proved_cases` reads the table of the theorem file;
  `test_jacobi_rows_match_columns_bit_for_bit` compares the bits.
- Not proved: the values written where the rotated lines cross, which both sweeps share.

**`ProvableContracts.Theorems.Eigen.LazyTest`**
- Proved: testing for symmetry at the first rotation of a sweep gives the sweep that tested at its
  start, for any test and any write.
- Code: `jacobi_sweep` in `crates/aprender-compute/src/eigen/mod.rs`.
- Test: `test_jacobi_rows_match_columns_bit_for_bit`.
- Not proved: that the loop writes nothing before its first rotation, which is by reading.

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

## Inference

**`ProvableContracts.Theorems.Inference.PromptHeadOnce`**
- Proved: running the output head only for the last token of a prompt gives the same logits and
  the same cache as running it for every token. A head that cannot run is still an error.
- Code: `forward_tokens_with_cache` in `crates/aprender-serve/src/apr_transformer/forward_with_cache.rs`
  and in `crates/aprender-serve/src/gguf/inference/forward/ffn_block.rs`.
- Test: `prefill_gives_the_proved_cases` reads the table of the theorem file;
  `prefill_equals_the_full_forward_at_every_position` and
  `prefill_returns_the_last_logits_and_cache_of_the_full_forwards` compare bits.
- Not proved: that the head writes nothing a later step reads, and the embedding path, which runs
  the head once at the first position.

**`ProvableContracts.Theorems.Inference.LoadedOnce`**
- Proved: a tokenizer that was loaded and kept is the one the prompt would load itself, while the
  file does not change; a failed load is not kept.
- Code: `keep_loaded` in `crates/aprender-serve/src/infer/gguf_gpu_generate.rs`.
- Test: `keep_loaded_gives_the_proved_cases` reads the case table that Lean checks;
  `a_batch_with_shared_tokenizers_writes_the_rows_of_one_load_per_prompt` compares whole batches.
- Not proved: a file that is replaced during a batch.

**`ProvableContracts.Theorems.Inference.ExpertRead`**
- Proved: an expert read alone has the bytes that are cut out of the whole tensor, and all of them
  when the file holds the tensor.
- Code: `ExpertStack::expert` in `crates/aprender-serve/src/qwen4_cpu_runner.rs`.
- Test: `an_expert_read_alone_gives_the_proved_cases` reads the table of the theorem file;
  `on_demand_experts_match_the_whole_expert_tensors` compares with the whole tensors.
- Not proved: a file that changes after it was opened.

**`ProvableContracts.Theorems.Inference.HeadPresence`**
- Proved: asking for the raw bytes of the output head answers as asking for the decoded tensor did,
  while the decoding returns for every tensor inside the file.
- Code: `load_apr_lm_head` in `crates/aprender-serve/src/apr_transformer/embedding.rs`.
- Test: `listed_and_in_bounds_is_the_same_answer_as_decoded`.
- Not proved: a decoding that panics.

## Tokenization

**`ProvableContracts.Theorems.Tokenization.MergeSweep`**
- Proved: a BPE sweep that visits only the places of the current pair gives the tokens of one plain
  walk over every segment for each merge rule, leftmost first.
- Code: `bpe_encode` in `crates/aprender-serve/src/apr/tokenizer.rs`.
- Test: `bpe_encode_gives_the_proved_cases` reads the case table that Lean checks;
  `bpe_encode_matches_the_plain_sweep_over_random_rules` compares both on random rules.
- Not proved: the split at special tokens and the map from tokens to ids, which did not change.

**`ProvableContracts.Theorems.Tokenization.PieceWindow`**
- Proved: beginning the search for pieces the longest piece before each end gives what trying every
  start gave, and the 33 places a greedy encoder collects are all it reads.
- Code: `viterbi_forward` in `crates/aprender-serve/src/tokenizer_sentence_piece.rs`, the greedy
  encoders in `tokenizer.rs` and `gguf/token.rs` of the same crate.
- Test: `viterbi_gives_the_proved_cases` and `greedy_encode_gives_the_proved_cases` read the
  tables of the theorem file; `viterbi_window_matches_the_search_over_every_substring` compares
  with the search over every substring.
- Not proved: the step both loops call, and the order of the starts.

**`ProvableContracts.Theorems.Tokenization.BuiltOnce`**
- Proved: building the vocabulary once gives the results and the first error of building it for
  every text, when there is at least one text.
- Code: `run_batch` in `crates/apr-cli/src/commands/rerank.rs` and the text loop of
  `crates/apr-cli/src/commands/embed.rs`.
- Test: `one_tokenizer_encodes_a_batch_like_a_fresh_one_per_pair` and
  `vocabulary_errors_keep_their_text`.
- Not proved: a vocabulary file that changes during the call.

**`ProvableContracts.Theorems.Tokenization.BorrowedVocabulary`**
- Proved: the token string borrowed from the GGUF array is the one the copy of the array held.
- Code: `decode` in `crates/aprender-serve/src/gguf/token.rs`.
- Test: `decode_gives_the_proved_cases` reads the table of the theorem file;
  `decode_matches_the_owned_vocabulary_for_every_id` compares with the copied array.
- Not proved: the step from the bytes of the tokens to the text, which did not change.

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
