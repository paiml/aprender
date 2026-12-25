import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# Decoding a streamed reply token by token

`StreamDecoder` of `crates/aprender-serve/src/gguf/stream_decode.rs` keeps the text of the tokens
seen so far and at most three bytes of an unfinished character. A new token only adds its own
bytes. `text_after_push` says that what it shows after each token is what `GGUFModel::decode`
gives for all tokens up to that one, wherever the tokens cut a character.

`scan` is the UTF-8 reader that `std::str::from_utf8` describes: how many bytes the next
character takes, or how many bytes are certainly not a character, or that the bytes end inside a
character that could still become valid. `emit` is what is written for such a piece. It is a
parameter: the text itself, U+FFFD for a bad piece, a space for the SentencePiece mark `▁`.
-/

namespace ProvableContracts.Theorems.Serving.StreamDecode

/-- What the reader says about the front of a byte list. -/
inductive Step where
  /-- The bytes end inside a character. -/
  | more : Step
  /-- The first `n` bytes are a character (`true`) or can never be part of one (`false`). -/
  | take : (n : ℕ) → (ok : Bool) → Step
  deriving DecidableEq

/-- Length of the character a lead byte announces, 0 for a byte that is no lead byte. -/
def width (a : ℕ) : ℕ :=
  if 0xC2 ≤ a ∧ a ≤ 0xDF then 2
  else if 0xE0 ≤ a ∧ a ≤ 0xEF then 3
  else if 0xF0 ≤ a ∧ a ≤ 0xF4 then 4
  else 0

/-- The second bytes that may follow the lead byte `a` (Unicode, table 3-7). -/
def second (a b : ℕ) : Prop :=
  (if a = 0xE0 then 0xA0 else if a = 0xF0 then 0x90 else 0x80) ≤ b ∧
    b ≤ (if a = 0xED then 0x9F else if a = 0xF4 then 0x8F else 0xBF)

instance (a b : ℕ) : Decidable (second a b) := by unfold second; infer_instance

/-- A continuation byte. -/
def cont (b : ℕ) : Prop := 0x80 ≤ b ∧ b ≤ 0xBF

instance (b : ℕ) : Decidable (cont b) := by unfold cont; infer_instance

/-- The next step of the reader. -/
def scan : List ℕ → Step
  | [] => .more
  | a :: t =>
    if a < 0x80 then .take 1 true
    else if width a = 0 then .take 1 false
    else match t with
      | [] => .more
      | b :: t =>
        if ¬ second a b then .take 1 false
        else if width a = 2 then .take 2 true
        else match t with
          | [] => .more
          | c :: t =>
            if ¬ cont c then .take 2 false
            else if width a = 3 then .take 3 true
            else match t with
              | [] => .more
              | d :: _ => if ¬ cont d then .take 3 false else .take 4 true

/-- Once the reader has decided, more bytes behind do not change its decision. -/
theorem scan_append {xs : List ℕ} {n : ℕ} {ok : Bool} (h : scan xs = .take n ok) (ys : List ℕ) :
    scan (xs ++ ys) = .take n ok := by
  rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, t⟩⟩⟩⟩
  · simp [scan] at h
  all_goals
    simp only [scan, List.cons_append, List.nil_append] at h ⊢
    split_ifs at h ⊢ <;> simp_all

/-- A decided piece has at least one byte and lies inside the list. -/
theorem scan_bounds {xs : List ℕ} {n : ℕ} {ok : Bool} (h : scan xs = .take n ok) :
    0 < n ∧ n ≤ xs.length := by
  rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, t⟩⟩⟩⟩
  · simp [scan] at h
  all_goals
    simp only [scan] at h
    split_ifs at h <;> simp only [Step.take.injEq] at h <;>
      simp only [List.length_cons] <;> omega

variable (emit : List ℕ → Bool → List ℕ)

/-- Everything the reader can decide: the text written for it, and the bytes left over. -/
def finals (xs : List ℕ) : List ℕ × List ℕ :=
  match _h : scan xs with
  | .more => ([], xs)
  | .take n ok =>
    let rest := finals (xs.drop n)
    (emit (xs.take n) ok ++ rest.1, rest.2)
termination_by xs.length
decreasing_by
  have := scan_bounds _h
  simp only [List.length_drop]
  omega

theorem finals_more {xs : List ℕ} (h : scan xs = .more) : finals emit xs = ([], xs) := by
  unfold finals
  split
  · rfl
  · simp_all

theorem finals_take {xs : List ℕ} {n : ℕ} {ok : Bool} (h : scan xs = .take n ok) :
    finals emit xs = (emit (xs.take n) ok ++ (finals emit (xs.drop n)).1,
      (finals emit (xs.drop n)).2) := by
  conv_lhs => unfold finals
  split
  · simp_all
  · next n' ok' h' =>
    rw [h] at h'
    cases h'
    rfl

/-- Reading `xs` and then `ys` behind the leftover of `xs` is reading `xs ++ ys`. -/
theorem finals_append (xs ys : List ℕ) :
    finals emit (xs ++ ys) =
      ((finals emit xs).1 ++ (finals emit ((finals emit xs).2 ++ ys)).1,
        (finals emit ((finals emit xs).2 ++ ys)).2) := by
  induction hn : xs.length using Nat.strong_induction_on generalizing xs with
  | _ n ih =>
    subst hn
    cases h : scan xs with
    | more => simp [finals_more emit h]
    | take k ok =>
      have hb := scan_bounds h
      rw [finals_take emit h, finals_take emit (scan_append h ys),
        List.drop_append_of_le_length hb.2, List.take_append_of_le_length hb.2,
        ih (xs.drop k).length (by simp only [List.length_drop]; omega) (xs.drop k) rfl]
      simp

/-- The text shown for a state: an unfinished character at the end is one U+FFFD. -/
def shown (state : List ℕ × List ℕ) : List ℕ :=
  state.1 ++ if state.2 = [] then [] else [0xEF, 0xBF, 0xBD]

/-- `GGUFModel::decode` on the bytes of all tokens. -/
def decodeAll (bytes : List ℕ) : List ℕ := shown (finals emit bytes)

/-- `StreamDecoder::push`: read the leftover and the new bytes, append what is decided. -/
def push (state : List ℕ × List ℕ) (token : List ℕ) : List ℕ × List ℕ :=
  let new := finals emit (state.2 ++ token)
  (state.1 ++ new.1, new.2)

/-- The state after any tokens is the state of one read over all their bytes. -/
theorem foldl_push (tokens : List (List ℕ)) :
    tokens.foldl (push emit) ([], []) = finals emit tokens.flatten := by
  induction tokens using List.reverseRecOn with
  | nil => simp [finals_more emit (show scan [] = .more from rfl)]
  | append_singleton init token ih =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil, ih, List.flatten_append,
      List.flatten_singleton, finals_append]
    rfl

/-- **Streaming equals decoding everything again**, after every token of the reply. -/
theorem text_after_push (tokens : List (List ℕ)) (k : ℕ) :
    shown ((tokens.take k).foldl (push emit) ([], [])) = decodeAll emit (tokens.take k).flatten := by
  rw [foldl_push, decodeAll]

/-- At most three bytes wait for the next token, so a push costs the length of its token. -/
theorem leftover_lt_four (xs : List ℕ) : (finals emit xs).2.length < 4 := by
  induction hn : xs.length using Nat.strong_induction_on generalizing xs with
  | _ n ih =>
    subst hn
    cases h : scan xs with
    | more =>
      rw [finals_more emit h]
      rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, t⟩⟩⟩⟩
      · simp
      all_goals
        simp only [scan] at h
        split_ifs at h <;> simp
    | take k ok =>
      have hb := scan_bounds h
      rw [finals_take emit h]
      exact ih (xs.drop k).length (by simp only [List.length_drop]; omega) (xs.drop k) rfl

/-- Decoding each token alone is not the same: `é` is C3 A9, and cut in two it becomes two
    replacement characters. -/
theorem tokens_alone_differ :
    ([[0xC3], [0xA9]].map (decodeAll fun p ok => if ok then p else [0xEF, 0xBF, 0xBD])).flatten ≠
      decodeAll (fun p ok => if ok then p else [0xEF, 0xBF, 0xBD]) [0xC3, 0xA9] := by
  have h₁ : scan [0xC3] = .more := by decide
  have h₂ : scan [0xA9] = .take 1 false := by decide
  have h₃ : scan [0xC3, 0xA9] = .take 2 true := by decide
  have h₀ : scan [] = .more := rfl
  simp [decodeAll, shown, finals_more _ h₁, finals_take _ h₂, finals_take _ h₃, finals_more _ h₀]

end ProvableContracts.Theorems.Serving.StreamDecode
