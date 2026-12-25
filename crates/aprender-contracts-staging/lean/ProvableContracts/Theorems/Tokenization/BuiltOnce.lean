import Mathlib.Data.List.Monad
import Mathlib.Tactic

/-!
# The vocabulary is built once for all texts

`apr embed` and `apr rerank` (`crates/apr-cli/src/commands`) built the word-piece tokenizer from
the vocabulary file for every text. They now build it once. `build` is loading and checking the
vocabulary, which may fail; `work v t` is all that is done with text `t`, which may fail too. Both
are any functions; that the file does not change meanwhile is in `build` being one value.
-/

namespace ProvableContracts.BuiltOnce

universe u

-- `V` and `R` live in one universe, as `>>=` asks
variable {T E : Type*} {V R : Type u}

/-- Before: build and use, text by text; the first error ends it -/
def perText (build : Except E V) (work : V → T → Except E R) (texts : List T) :
    Except E (List R) :=
  texts.mapM fun t => build >>= fun v => work v t

/-- Now: build first, then use it for every text -/
def once (build : Except E V) (work : V → T → Except E R) (texts : List T) : Except E (List R) :=
  build >>= fun v => texts.mapM (work v)

/-- The same results and the same first error, as long as there is a text -/
theorem same_result (build : Except E V) (work : V → T → Except E R) (texts : List T)
    (some_text : texts ≠ []) : once build work texts = perText build work texts := by
  unfold once perText
  cases build with
  | ok v => rfl
  | error e =>
    cases texts with
    | nil => exact absurd rfl some_text
    | cons t ts =>
      rw [List.mapM_cons]
      rfl

/-- With no text the old loop never built it: `some_text` is needed -/
example : once (V := ℕ) (.error ()) (fun _ t => .ok t) ([] : List ℕ) ≠
    perText (V := ℕ) (.error ()) (fun _ t => .ok t) [] :=
  fun h => nomatch h

end ProvableContracts.BuiltOnce
