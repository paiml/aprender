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

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
