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

**`ProvableContracts.Theorems.Classification.ConstantColumn`**
- Proved: a column with the same value in every training row, and one variance for all classes, does
  not change the probability of any class. So the code may leave it out.
- Code: `fit` in `crates/aprender-core/src/classification/discriminant_analysis.rs`.
- Test: `falsify_da_constant_007_constant_column_changes_nothing`.
- Not proved: columns that are only nearly constant.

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

## Definitions Without a Proof

**`ProvableContracts.Defs.Autograd`**
- Proves nothing. It defines when the backward step of one operation is right, and in which order a
  backward pass runs the steps. The gate counts files under `Theorems/` only, so not this one.
