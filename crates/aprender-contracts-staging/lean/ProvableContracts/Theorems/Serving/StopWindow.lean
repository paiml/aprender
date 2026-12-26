import Mathlib.Data.List.Infix
import Mathlib.Tactic

/-!
# Looking for a stop sequence in the new end of the text only

After each token the server asks whether the reply contains a stop sequence. The reply had none
before the token, so a stop sequence of at most `hold + 1` bytes that is there now starts in the
last `hold` old bytes or later. `stop_in_window` says that searching from there finds a stop
sequence exactly when the whole text holds one. `sent_text_is_kept` says why the server may send
all but the last `hold` bytes at once: no stop sequence can start inside them any more.

Code: `Qwen35StreamText::push` in `crates/aprender-serve/src/api/qwen35_completions_backend.rs`.
-/

namespace ProvableContracts.Theorems.Serving.StopWindow

variable {α : Type*}

/-- A stop sequence that the old text does not hold starts in its last `hold` bytes or later. -/
theorem sent_text_is_kept {stop old new pre post : List α} {hold : ℕ}
    (short : stop.length ≤ hold + 1) (absent : ¬ stop <:+: old)
    (found : pre ++ stop ++ post = old ++ new) : old.length - hold ≤ pre.length := by
  by_contra early
  have fits : (pre ++ stop).length ≤ old.length := by
    rw [List.length_append]
    omega
  have front : pre ++ stop <+: old :=
    List.prefix_of_prefix_length_le ⟨post, found⟩ (List.prefix_append old new) fits
  exact absent ((List.suffix_append pre stop).isInfix.trans front.isInfix)

/-- The search from `start` on finds the same stop sequences as a search of the whole text, for
    every `start` that leaves at least `hold` old bytes in the window. The code moves `start`
    left to a character boundary, which this allows. -/
theorem stop_in_window {stop old new : List α} {hold start : ℕ}
    (short : stop.length ≤ hold + 1) (absent : ¬ stop <:+: old)
    (window : start ≤ old.length - hold) :
    stop <:+: old ++ new ↔ stop <:+: (old ++ new).drop start := by
  constructor
  · rintro ⟨pre, post, found⟩
    have late := sent_text_is_kept short absent found
    refine ⟨pre.drop start, post, ?_⟩
    rw [← found, List.append_assoc, List.append_assoc,
      List.drop_append_of_le_length (window.trans late)]
  · exact fun h => h.trans (List.drop_suffix start _).isInfix

/-- One byte less of overlap is not enough: `ab`, cut between its bytes, would be missed. -/
theorem smaller_window_misses :
    ¬ [1, 2] <:+: [1] ∧ [1, 2] <:+: [1] ++ [2] ∧ ¬ [1, 2] <:+: ([1] ++ [2]).drop 1 := by
  decide

end ProvableContracts.Theorems.Serving.StopWindow
