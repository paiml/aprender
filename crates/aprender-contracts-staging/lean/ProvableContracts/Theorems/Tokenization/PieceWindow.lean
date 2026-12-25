import Mathlib.Data.List.Basic
import Mathlib.Data.List.Range
import Mathlib.Tactic

/-!
# Only pieces that can match are tried

Two tokenizers of `crates/aprender-serve` stopped looking at parts of the text that no token can
fill.

`viterbi_forward` (`src/tokenizer_sentence_piece.rs`) looks up the text between `start` and
`end` for every `end`. Before, `start` ran from 0; now it begins `M` characters before `end`,
with `M` the length of the longest piece. Every start left out finds no piece, and a start without
a piece changes nothing. `take` stands for the comparison and the two assignments; nothing is
assumed about it, so ties, NaN, infinities and the roundings of the scores are included.

The greedy encoders (`src/tokenizer.rs`, `src/gguf/token.rs`) read the places of the next characters
up to number 32. They now collect 33 places instead of all.
-/

namespace ProvableContracts.PieceWindow

variable {α V S : Type*}

/-- One `end`: the starts in `starts`, one after the other -/
def tryStarts (score : List α → Option V) (take : S → ℕ → V → S) (text : List α) (stop : ℕ)
    (starts : List ℕ) (s : S) : S :=
  starts.foldl (fun s start =>
    match score ((text.take stop).drop start) with
    | none => s
    | some v => take s start v) s

/-- Starts that find no piece change nothing -/
theorem no_piece_no_change {score : List α → Option V} {take : S → ℕ → V → S} {text : List α}
    {stop : ℕ} : ∀ (starts : List ℕ) (s : S),
    (∀ i ∈ starts, score ((text.take stop).drop i) = none) →
      tryStarts score take text stop starts s = s
  | [], _, _ => rfl
  | i :: starts, s, h => by
    have h0 := h i (by simp)
    have ih := no_piece_no_change (take := take) starts s fun j hj => h j (by simp [hj])
    simp only [tryStarts, List.foldl_cons, h0] at ih ⊢
    exact ih

/-- One `end` of the text: the window gives what all starts gave -/
theorem window_is_enough (score : List α → Option V) (take : S → ℕ → V → S) (text : List α) (M : ℕ)
    (longest : ∀ piece v, score piece = some v → piece.length ≤ M) (stop : ℕ)
    (inside : stop ≤ text.length) (s : S) :
    tryStarts score take text stop (List.range' (stop - M) (stop - (stop - M))) s =
      tryStarts score take text stop (List.range stop) s := by
  have split : List.range stop =
      List.range (stop - M) ++ List.range' (stop - M) (stop - (stop - M)) := by
    have h := List.range'_append_1 (s := 0) (m := stop - M) (n := stop - (stop - M))
    rw [Nat.zero_add, Nat.add_sub_cancel' (Nat.sub_le stop M)] at h
    rw [List.range_eq_range', List.range_eq_range', h]
  have none_there : ∀ i ∈ List.range (stop - M), score ((text.take stop).drop i) = none := by
    intro i hi
    have hi : i < stop - M := List.mem_range.1 hi
    cases h : score ((text.take stop).drop i) with
    | none => rfl
    | some v =>
      have := longest _ v h
      simp only [List.length_drop, List.length_take, Nat.min_eq_left inside] at this
      omega
  rw [split]
  conv_rhs => rw [tryStarts, List.foldl_append]
  have h := no_piece_no_change (take := take) (List.range (stop - M)) s none_there
  rw [tryStarts] at h
  rw [h, tryStarts]

/-- The whole forward pass: every `end` from 1 to the length of the text -/
theorem same_forward_pass (score : List α → Option V) (take : ℕ → S → ℕ → V → S) (text : List α)
    (M : ℕ) (longest : ∀ piece v, score piece = some v → piece.length ≤ M) (s : S) :
    (List.range' 1 text.length).foldl (fun s stop =>
        tryStarts score (take stop) text stop (List.range' (stop - M) (stop - (stop - M))) s) s =
      (List.range' 1 text.length).foldl (fun s stop =>
        tryStarts score (take stop) text stop (List.range stop) s) s := by
  refine List.foldl_ext _ _ _ fun s stop h => ?_
  have : stop ≤ text.length := by
    have := (List.mem_range'_1.1 h).2
    omega
  exact window_is_enough score (take stop) text M longest stop this s

/-- The same with the step that `viterbi_forward` does after the starts of each `end`, the one for
an unknown character. Nothing is assumed about it. -/
theorem same_forward_pass_with_fallback (score : List α → Option V) (take : ℕ → S → ℕ → V → S)
    (fallback : ℕ → S → S) (text : List α) (M : ℕ)
    (longest : ∀ piece v, score piece = some v → piece.length ≤ M) (s : S) :
    (List.range' 1 text.length).foldl (fun s stop => fallback stop
        (tryStarts score (take stop) text stop (List.range' (stop - M) (stop - (stop - M))) s)) s =
      (List.range' 1 text.length).foldl (fun s stop => fallback stop
        (tryStarts score (take stop) text stop (List.range stop) s)) s := by
  refine List.foldl_ext _ _ _ fun s stop h => ?_
  have : stop ≤ text.length := by
    have := (List.mem_range'_1.1 h).2
    omega
  rw [window_is_enough score (take stop) text M longest stop this s]

/-- The places a greedy encoder collects for tokens of at most `n` characters -/
def collected (n : ℕ) (places : List α) : List α := places.take (n + 1)

/-- The longest token it tries: `n` characters, or what is left of the text -/
def longestTry (n : ℕ) (places : List α) : ℕ := min n (places.length - 1)

/-- The places a greedy encoder reads are the same in the ones it collects, and so is the largest
number it tries -/
theorem first_places_are_enough (places : List α) (n i : ℕ) (hi : i ≤ n) :
    (collected n places)[i]? = places[i]? ∧
      longestTry n (collected n places) = longestTry n places := by
  simp only [collected, longestTry]
  constructor
  · rw [List.getElem?_take_of_lt (by omega)]
  · simp only [List.length_take]
    omega

/-! ## Cases for the two tokenizers

The tests `viterbi_gives_the_proved_cases` and `greedy_encode_gives_the_proved_cases` read the same
lines. A case of the first is: the pieces with their scores, the text, one string for each
character, and the tokens. A case of the second is: the lengths of the tokens `a`, `aa`, …, the
length of a text of `a`s, and the lengths of the tokens it is cut into. -/

abbrev Piece := List String

/-- For every place of the text the best score and its tokens, if the place is reached -/
abbrev Best := List (Option (ℤ × List Piece))

def scoreOf (vocab : List (Piece × ℤ)) (p : Piece) : Option ℤ := (vocab.find? (·.1 = p)).map (·.2)

/-- The comparison and the two assignments of `viterbi_forward` -/
def better (text : Piece) (stop : ℕ) (s : Best) (start : ℕ) (v : ℤ) : Best :=
  match s.getD start none with
  | none => s
  | some (b, toks) =>
    if (s.getD stop none).all (fun old => old.1 < b + v) then
      s.set stop (some (b + v, toks ++ [(text.take stop).drop start]))
    else s

/-- The step for a place that no piece ends at -/
def unknown (text : Piece) (stop : ℕ) (s : Best) : Best :=
  match s.getD stop none, s.getD (stop - 1) none with
  | none, some (b, toks) => s.set stop (some (b - 100, toks ++ [(text.take stop).drop (stop - 1)]))
  | _, _ => s

/-- The forward pass with the window, then the tokens of the last place -/
def viterbi (vocab : List (Piece × ℤ)) (text : Piece) : List Piece :=
  let M := (vocab.map (·.1.length)).foldr max 0
  ((((List.range' 1 text.length).foldl (fun s stop => unknown text stop
      (tryStarts (scoreOf vocab) (better text stop) text stop
        (List.range' (stop - M) (stop - (stop - M))) s))
    (some (0, []) :: List.replicate text.length none)).getD text.length none).map (·.2)).getD []

def cases : List (List (Piece × ℤ) × Piece × List Piece) :=
  [
  ([(["a"], -1), (["b"], -1), (["a", "b"], -1)], ["a", "b", "a", "b"], [["a", "b"], ["a", "b"]]),
  ([(["a"], -1), (["a", "a", "a"], -5)], ["a", "a", "a", "a"], [["a"], ["a"], ["a"], ["a"]]),
  ([(["a", "b", "c"], -1), (["a"], -5), (["b"], -5), (["c"], -5)],
    ["a", "b", "c", "a", "b", "c"], [["a", "b", "c"], ["a", "b", "c"]]),
  ([(["a"], -1)], ["a", "z", "a"], [["a"], ["z"], ["a"]]),
  ([(["a"], -2), (["b"], -2), (["a", "b"], -4)], ["a", "b"], [["a", "b"]]),
  ([(["a", "b", "c", "d"], -1)], ["a", "b", "c", "d", "z"], [["a", "b", "c", "d"], ["z"]]),
  ([(["a"], -1)], [], [])]

theorem cases_hold : ∀ c ∈ cases, viterbi c.1 c.2.1 = c.2.2 := by decide +kernel

/-- One token after the other: the longest of `lens` among the lengths the encoder tries -/
def greedy (lens : List ℕ) : ℕ → ℕ → List ℕ
  | 0, _ => []
  | _ + 1, 0 => []
  | fuel + 1, n + 1 =>
    match ((List.range' 1 (longestTry 32 (collected 32 (List.range (n + 2))))).filter
        (· ∈ lens)).getLast? with
    | none => []
    | some l => l :: greedy lens fuel (n + 1 - l)

def run_cases : List (List ℕ × ℕ × List ℕ) :=
  [
  ([1, 32, 33], 40, [32, 1, 1, 1, 1, 1, 1, 1, 1]),
  ([1, 2, 31, 32, 33], 33, [32, 1]),
  ([1, 31], 40, [31, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
  ([1, 2, 31, 32, 33], 100, [32, 32, 32, 2, 2]),
  ([1, 32], 32, [32]),
  ([1], 3, [1, 1, 1])]

theorem run_cases_hold : ∀ c ∈ run_cases, greedy c.1 c.2.1 c.2.1 = c.2.2 := by
  decide +kernel

end ProvableContracts.PieceWindow
