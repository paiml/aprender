import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.List.Nodup

/-!
# The value heads of a Gated DeltaNet step may run in any order

One recurrence step of a Gated DeltaNet layer runs `nv` value heads over one flat
state and one flat output. Head `h` owns the elements `[h * s, h * s + s)` of the state
(`s = head_v_dim * head_k_dim`) and `[h * d, h * d + d)` of the output (`d = head_v_dim`).
It reads its own old state and the shared queries, keys, values and gates, which no head
writes. `runHeads` runs the heads of a list one after the other, as the serial loop does.

`runHeads_eq` gives the result element by element. It does not mention the order, so any
schedule that runs every head once gives the same bits: `heads_any_order`. The theorem
needs the blocks to be apart; `overlap_order_matters` shows that it is false for blocks
that overlap.
-/

namespace ProvableContracts.GatedDeltaNet

variable {α : Type*}

/-- The old state of head `h`: `s` elements from `h * s` on. -/
def headBlock (s h : ℕ) (S : ℕ → α) : Fin s → α := fun j => S (h * s + j)

/-- Write `new` over block `h` of a flat buffer cut into blocks of `s` elements. -/
def putBlock (s h : ℕ) (new : Fin s → α) (M : ℕ → α) : ℕ → α := fun i =>
  if hi : 0 < s ∧ i / s = h then new ⟨i % s, Nat.mod_lt _ hi.1⟩ else M i

/-- One head: `f h` turns the head's old state into its new state and its outputs. What it
reads besides (q, k, v, beta, gate) is the same for every schedule and is inside `f`. -/
def runHead (s d : ℕ) (f : ℕ → (Fin s → α) → (Fin s → α) × (Fin d → α))
    (m : (ℕ → α) × (ℕ → α)) (h : ℕ) : (ℕ → α) × (ℕ → α) :=
  let r := f h (headBlock s h m.1)
  (putBlock s h r.1 m.1, putBlock d h r.2 m.2)

/-- The heads of `l`, one after the other. -/
def runHeads (s d : ℕ) (f : ℕ → (Fin s → α) → (Fin s → α) × (Fin d → α))
    (l : List ℕ) (m : (ℕ → α) × (ℕ → α)) : (ℕ → α) × (ℕ → α) :=
  l.foldl (runHead s d f) m

/-- Writing block `h` leaves every other block as it was. -/
theorem headBlock_putBlock_of_ne {s h h' : ℕ} (hne : h' ≠ h) (new : Fin s → α) (M : ℕ → α) :
    headBlock s h' (putBlock s h new M) = headBlock s h' M := by
  funext j
  have hs : 0 < s := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
  have hd : (h' * s + j) / s = h' := by
    rw [Nat.mul_comm, Nat.mul_add_div hs, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
  simp [headBlock, putBlock, hd, hne]

/-- Every element after the heads of `l`, each run once: the elements of a head in `l` come
from that head's state *before* the step, all others are untouched. -/
theorem runHeads_eq {s d : ℕ} (f : ℕ → (Fin s → α) → (Fin s → α) × (Fin d → α))
    (l : List ℕ) (hl : l.Nodup) (S O : ℕ → α) (i : ℕ) :
    (runHeads s d f l (S, O)).1 i =
        (if hi : 0 < s ∧ i / s ∈ l then
          (f (i / s) (headBlock s (i / s) S)).1 ⟨i % s, Nat.mod_lt _ hi.1⟩ else S i) ∧
      (runHeads s d f l (S, O)).2 i =
        (if hi : 0 < d ∧ i / d ∈ l then
          (f (i / d) (headBlock s (i / d) S)).2 ⟨i % d, Nat.mod_lt _ hi.1⟩ else O i) := by
  induction l generalizing S O with
  | nil => simp [runHeads]
  | cons h l ih =>
    obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hl
    have step := ih hnd (putBlock s h (f h (headBlock s h S)).1 S)
      (putBlock d h (f h (headBlock s h S)).2 O)
    have e : runHeads s d f (h :: l) (S, O) = runHeads s d f l
        (putBlock s h (f h (headBlock s h S)).1 S,
          putBlock d h (f h (headBlock s h S)).2 O) := rfl
    rw [e, step.1, step.2]
    constructor
    · by_cases h1 : i / s ∈ l
      · have hne : i / s ≠ h := fun hc => hnot (hc ▸ h1)
        rw [headBlock_putBlock_of_ne hne]
        by_cases hs : 0 < s
        · simp [h1, hs]
        · simp [hs, putBlock]
      · by_cases h2 : 0 < s ∧ i / s = h
        · obtain ⟨hs, rfl⟩ := h2
          simp [h1, hs, putBlock]
        · have h3 : ¬(0 < s ∧ i / s ∈ h :: l) := by
            rintro ⟨hs, hm⟩
            rcases List.mem_cons.mp hm with hm | hm
            · exact h2 ⟨hs, hm⟩
            · exact h1 hm
          rw [dif_neg (fun hc => h1 hc.2), dif_neg h3, putBlock, dif_neg h2]
    · by_cases h1 : i / d ∈ l
      · have hne : i / d ≠ h := fun hc => hnot (hc ▸ h1)
        rw [headBlock_putBlock_of_ne hne]
        by_cases hd : 0 < d
        · simp [h1, hd]
        · simp [hd, putBlock]
      · by_cases h2 : 0 < d ∧ i / d = h
        · obtain ⟨hd, rfl⟩ := h2
          simp [h1, hd, putBlock]
        · have h3 : ¬(0 < d ∧ i / d ∈ h :: l) := by
            rintro ⟨hd, hm⟩
            rcases List.mem_cons.mp hm with hm | hm
            · exact h2 ⟨hd, hm⟩
            · exact h1 hm
          rw [dif_neg (fun hc => h1 hc.2), dif_neg h3, putBlock, dif_neg h2]

/-- Any order in which threads finish the `nv` heads, each run once, gives the state and the
output of the serial loop over `0, 1, .., nv - 1`. -/
theorem heads_any_order {s d nv : ℕ} (f : ℕ → (Fin s → α) → (Fin s → α) × (Fin d → α))
    (l : List ℕ) (hl : l.Perm (List.range nv)) (S O : ℕ → α) :
    runHeads s d f l (S, O) = runHeads s d f (List.range nv) (S, O) := by
  have hn : l.Nodup := hl.nodup_iff.mpr List.nodup_range
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · rw [(runHeads_eq f l hn S O i).1, (runHeads_eq f _ List.nodup_range S O i).1]
    simp only [hl.mem_iff]
  · rw [(runHeads_eq f l hn S O i).2, (runHeads_eq f _ List.nodup_range S O i).2]
    simp only [hl.mem_iff]

/-- The `nv` heads together write every element of a state of `nv * s` elements and nothing
behind it: no element is left to a head that does not exist. -/
theorem heads_cover_state {s d nv : ℕ} (hs : 0 < s)
    (f : ℕ → (Fin s → α) → (Fin s → α) × (Fin d → α)) (S O : ℕ → α) (i : ℕ) :
    (runHeads s d f (List.range nv) (S, O)).1 i =
      if i < nv * s then
        (f (i / s) (headBlock s (i / s) S)).1 ⟨i % s, Nat.mod_lt _ hs⟩ else S i := by
  rw [(runHeads_eq f _ List.nodup_range S O i).1]
  simp only [List.mem_range, Nat.div_lt_iff_lt_mul hs, hs, true_and]
  by_cases h : i < nv * s <;> simp [h]

/-- Heads whose blocks overlap: head `h` adds 1 to and then doubles the two elements from `h` on
(blocks 2 long, 1 apart). -/
def overlapHead (S : ℕ → ℕ) (h : ℕ) : ℕ → ℕ := fun i =>
  if h ≤ i ∧ i < h + 2 then 2 * S i + h else S i

/-- With overlapping blocks the order changes the result, so the theorem above does say
something about the block borders. -/
theorem overlap_order_matters :
    [0, 1].foldl overlapHead (fun _ => 1) ≠ [1, 0].foldl overlapHead (fun _ => 1) := by
  intro h
  have := congrFun h 1
  simp [overlapHead] at this

end ProvableContracts.GatedDeltaNet
