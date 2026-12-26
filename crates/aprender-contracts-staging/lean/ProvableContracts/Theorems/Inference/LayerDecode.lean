import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.List.Nodup
import Mathlib.Logic.Function.Basic

/-!
# The layers of a model file may be decoded in any order

The loader decoded layer 0, pushed it, decoded layer 1, pushed it, and so on. Now several
threads decode, and a layer that is ready goes into the slot with its number. `inSlots` is that
loader for a given order of finishing.

`inSlots_eq_push` proves that it gives the list of the old loop for every order in which each
layer finishes once. The slots matter: `push_as_ready_is_wrong` shows that pushing the layers as
they become ready does not. `any_quantized_eq` is about the flag the old loop carried along.
-/

namespace ProvableContracts.Inference

variable {L : Type*}

/-- The old loop: decode and push, `0, 1, .., n - 1`. -/
def pushInOrder (decode : ℕ → L) (order : List ℕ) : List L :=
  order.foldl (fun out i => out ++ [decode i]) []

/-- Decode the layers of `order` one after the other, each into its own slot; then read the
slots `0, 1, .., n - 1`. -/
def inSlots (decode : ℕ → L) (n : ℕ) (order : List ℕ) (empty : ℕ → L) : List L :=
  (List.range n).map (order.foldl (fun slots i => Function.update slots i (decode i)) empty)

theorem slot_eq (decode : ℕ → L) (order : List ℕ) (slots : ℕ → L) (i : ℕ) :
    order.foldl (fun slots i => Function.update slots i (decode i)) slots i =
      if i ∈ order then decode i else slots i := by
  induction order generalizing slots with
  | nil => simp
  | cons j order ih =>
    rw [List.foldl_cons, ih]
    by_cases h : i ∈ order
    · simp [h]
    · by_cases hj : i = j
      · subst hj; simp [h]
      · simp [h, hj]

theorem pushInOrder_eq (decode : ℕ → L) (order : List ℕ) :
    pushInOrder decode order = order.map decode := by
  have key : ∀ (order : List ℕ) (out : List L),
      order.foldl (fun out i => out ++ [decode i]) out = out ++ order.map decode := by
    intro order
    induction order with
    | nil => simp
    | cons j order ih => intro out; simp [ih]
  simpa [pushInOrder] using key order []

/-- Whichever layer finishes first, the slots hold what the serial loop pushed. -/
theorem inSlots_eq_push (decode : ℕ → L) (n : ℕ) (order : List ℕ)
    (h : order.Perm (List.range n)) (empty : ℕ → L) :
    inSlots decode n order empty = pushInOrder decode (List.range n) := by
  rw [pushInOrder_eq, inSlots]
  refine List.map_congr_left fun i hi => ?_
  rw [slot_eq, if_pos (h.mem_iff.mpr hi)]

/-- Two layers, the second one ready first: pushing them as they come swaps them. -/
theorem push_as_ready_is_wrong :
    pushInOrder (fun i => i) [1, 0] ≠ pushInOrder (fun i => i) (List.range 2) := by
  decide

/-- The flag "some layer is quantized", set in the loop, is the question asked of the finished
list. -/
theorem any_quantized_eq (decode : ℕ → L) (quantized : L → Bool) (order : List ℕ) :
    order.foldl (fun flag i => if quantized (decode i) then true else flag) false =
      (pushInOrder decode order).any quantized := by
  have key : ∀ (order : List ℕ) (flag : Bool),
      order.foldl (fun flag i => if quantized (decode i) then true else flag) flag =
        (flag || order.any fun i => quantized (decode i)) := by
    intro order
    induction order with
    | nil => simp
    | cons j order ih =>
      intro flag
      rw [List.foldl_cons, ih, List.any_cons]
      cases quantized (decode j) <;> cases flag <;> simp
  rw [pushInOrder_eq, List.any_map]
  simpa using key order false

end ProvableContracts.Inference
