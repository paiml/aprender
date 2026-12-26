import Mathlib.Data.List.Basic
import Mathlib.Logic.Function.Basic

/-!
# One tokenizer per loaded model, built once

Building the tokenizer of a model reads all its token strings and merge rules. The server builds
it for the first request and keeps it with the model. `serve_eq` says that every request, in any
order and to any of the loaded models, still gets the ids that a tokenizer built from the tables
of its own model gives. `one_cell_for_all_is_wrong` says why the cell belongs to the model: one
cell for all of them gives the second model the tokenizer of the first.

Code: `MappedGGUFModel::encode` in `crates/aprender-serve/src/gguf/model.rs`.
-/

namespace ProvableContracts.Theorems.Serving.PerModelTokenizer

variable {Model Tables Tokenizer Text Ids : Type*} [DecidableEq Model]
  (build : Tables → Tokenizer) (encode : Tokenizer → Text → Ids) (tables : Model → Tables)

/-- Serve the requests in order. A model's cell is filled by its first request. The number counts
    the builds. -/
def serve (cells : Model → Option Tokenizer) : List (Model × Text) → List Ids × ℕ
  | [] => ([], 0)
  | (m, text) :: rest =>
    match cells m with
    | some t =>
      let r := serve cells rest
      (encode t text :: r.1, r.2)
    | none =>
      let t := build (tables m)
      let r := serve (Function.update cells m (some t)) rest
      (encode t text :: r.1, r.2 + 1)

/-- Every filled cell holds the tokenizer of its own model. -/
def Own (cells : Model → Option Tokenizer) : Prop :=
  ∀ m t, cells m = some t → t = build (tables m)

theorem Own.cache_own_tables {cells : Model → Option Tokenizer} (h : Own build tables cells) (m : Model) :
    Own build tables (Function.update cells m (some (build (tables m)))) := by
  intro k t hk
  by_cases e : k = m
  · subst e
    rw [Function.update_self] at hk
    exact (Option.some.inj hk).symm
  · rw [Function.update_of_ne e] at hk
    exact h k t hk

theorem serve_eq_of_own (requests : List (Model × Text)) (cells : Model → Option Tokenizer)
    (h : Own build tables cells) :
    (serve build encode tables cells requests).1 =
      requests.map fun r => encode (build (tables r.1)) r.2 := by
  induction requests generalizing cells with
  | nil => rfl
  | cons r rest ih =>
    obtain ⟨m, text⟩ := r
    rw [serve, List.map_cons]
    split
    · next t ht => exact congrArg₂ List.cons (by rw [h m t ht]) (ih cells h)
    · exact congrArg _ (ih _ (h.cache_own_tables build tables m))

/-- **Keeping the tokenizer changes no answer.** -/
theorem serve_eq (requests : List (Model × Text)) :
    (serve build encode tables (fun _ => none) requests).1 =
      requests.map fun r => encode (build (tables r.1)) r.2 :=
  serve_eq_of_own build encode tables requests _ fun _ _ h => by cases h

/-- Requests to models whose cell is filled build nothing. -/
theorem filled_builds_nothing (requests : List (Model × Text)) (cells : Model → Option Tokenizer)
    (h : ∀ r ∈ requests, cells r.1 ≠ none) :
    (serve build encode tables cells requests).2 = 0 := by
  induction requests with
  | nil => rfl
  | cons r rest ih =>
    obtain ⟨m, text⟩ := r
    rw [serve]
    split
    · exact ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    · next hm => exact absurd hm (h (m, text) List.mem_cons_self)

/-- One cell for all models: the model is not looked at. -/
def serveShared (cell : Option Tokenizer) : List (Model × Text) → List Ids
  | [] => []
  | (m, text) :: rest =>
    let t := cell.getD (build (tables m))
    encode t text :: serveShared (some t) rest

theorem one_cell_for_all_is_wrong :
    serveShared (build := id) (encode := fun t x => t + x) (tables := fun m : ℕ => 10 * m) none
        [(1, 0), (2, 0)] ≠
      [(1, 0), (2, 0)].map fun r : ℕ × ℕ => 10 * r.1 + r.2 := by
  decide

end ProvableContracts.Theorems.Serving.PerModelTokenizer
