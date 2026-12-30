/-!
# SHACL Property Path Kleene Closure Termination & Reachability

Mathlib-free Lean 4 core proofs for finite-graph Kleene path closure
termination, fixed-point persistence, and BFS reachability soundness and
completeness for `sh:zeroOrMorePath` ($R^*$) and `sh:oneOrMorePath` ($R^+$)
(`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.PathClosure

/-- Deterministic bounded iteration of a state transition function. -/
def iter {α : Type} (step : α → α) : Nat → α → α
  | 0, x => x
  | m + 1, x => step (iter step m x)

/-- Pigeonhole fixed-point theorem: if `card : Nat → Nat` is non-decreasing and
    bounded by `n`, then `card (k + 1) = card k` for some `k ≤ n`. -/
theorem bounded_monotone_stabilizes :
    ∀ (n : Nat) (card : Nat → Nat),
      (∀ k, card k ≤ card (k + 1)) →
      (∀ k, card k ≤ n) →
      ∃ k, k ≤ n ∧ card (k + 1) = card k
  | 0, card, _, hbound => by
      have h0 : card 0 ≤ 0 := hbound 0
      have h1 : card (0 + 1) ≤ 0 := hbound 1
      exact ⟨0, Nat.le_refl 0, by omega⟩
  | n + 1, card, hmono, hbound => by
      if h0 : card 1 = card 0 then exact ⟨0, Nat.zero_le (n + 1), h0⟩
      else
        have hstep : card 0 < card 1 := by have : card 0 ≤ card 1 := hmono 0; omega
        let card' : Nat → Nat := fun k => card (k + 1) - 1
        have hge1 : ∀ k, 1 ≤ card (k + 1) := by
          intro k; induction k with
          | zero => change 1 ≤ card 1; omega
          | succ m ih => have := hmono (m + 1); omega
        have hmono' : ∀ k, card' k ≤ card' (k + 1) := fun k => by
          have := hmono (k + 1); dsimp [card']; omega
        have hbound' : ∀ k, card' k ≤ n := fun k => by
          have hb := hbound (k + 1); have hg := hge1 k; dsimp [card']; omega
        have ⟨k, hk, heq⟩ := bounded_monotone_stabilizes n card' hmono' hbound'
        refine ⟨k + 1, Nat.succ_le_succ hk, ?_⟩
        have hg1 := hge1 k; have hg2 := hge1 (k + 1); dsimp [card'] at heq; omega

/-- Once iteration reaches a fixed point, further steps are no-ops. -/
theorem fixed_point_persists {α : Type} (step : α → α) (x : α)
    (hfix : step x = x) : ∀ m : Nat, iter step m x = x
  | 0 => rfl
  | m + 1 => by simp [iter, fixed_point_persists step x hfix m, hfix]

theorem iter_add {α : Type} (step : α → α) (a : Nat) :
    ∀ b (x : α), iter step (a + b) x = iter step b (iter step a x)
  | 0, _ => rfl
  | b + 1, x => by simp [iter, iter_add step a b x]

/-- Boolean membership set over a finite `n`-node graph. -/
abbrev NodeSet (n : Nat) := Fin n → Bool
def singleton {n : Nat} (start : Fin n) : NodeSet n := fun v => decide (v = start)
def subSet {n : Nat} (s t : NodeSet n) : Prop := ∀ v, s v = true → t v = true

def existsFin : {n : Nat} → (Fin n → Bool) → Bool
  | 0, _ => false
  | _ + 1, p => p 0 || existsFin (fun i => p i.succ)

theorem existsFin_eq_true : ∀ {n : Nat} (p : Fin n → Bool),
    existsFin p = true ↔ ∃ i : Fin n, p i = true
  | 0, _ => ⟨fun h => Bool.noConfusion h, fun ⟨i, _⟩ => Fin.elim0 i⟩
  | _ + 1, p => by
      simp only [existsFin, Bool.or_eq_true, existsFin_eq_true]
      exact ⟨fun h => h.elim (fun h0 => ⟨0, h0⟩) (fun ⟨i, hi⟩ => ⟨i.succ, hi⟩),
             fun ⟨i, hi⟩ => Fin.cases Or.inl (fun j hj => Or.inr ⟨j, hj⟩) i hi⟩

/-- Cardinality of a finite Boolean node set. -/
def cardFin : {n : Nat} → NodeSet n → Nat
  | 0, _ => 0
  | _ + 1, s => (if s 0 then 1 else 0) + cardFin (fun i => s i.succ)

theorem cardFin_le : ∀ {n : Nat} (s : NodeSet n), cardFin s ≤ n
  | 0, _ => Nat.le_refl 0
  | _ + 1, s => by
      have ih := cardFin_le (fun i => s i.succ)
      dsimp [cardFin]; split <;> omega

theorem cardFin_mono : ∀ {n : Nat} {s t : NodeSet n},
    subSet s t → cardFin s ≤ cardFin t
  | 0, _, _, _ => Nat.le_refl 0
  | _ + 1, s, t, h => by
      have ih := cardFin_mono (fun i hi => h i.succ hi)
      have h0 : (if s 0 then 1 else 0) ≤ (if t 0 then 1 else 0) := by
        cases hs : s 0 with
        | false => simp
        | true => simp [h 0 hs]
      dsimp [cardFin]; omega

/-- If `s ⊆ t` and `|t| = |s|` on a finite graph, then `t = s`. -/
theorem eq_of_subSet_of_cardFin_eq : ∀ {n : Nat} {s t : NodeSet n},
    subSet s t → cardFin t = cardFin s → t = s
  | 0, _, _, _, _ => funext fun i => Fin.elim0 i
  | _ + 1, s, t, hsub, hcard => by
      have hsub_tail : subSet (fun i => s i.succ) (fun i => t i.succ) := fun i hi => hsub i.succ hi
      have hle_tail := cardFin_mono hsub_tail
      have h0_eq : t 0 = s 0 := by
        cases hs : s 0 with
        | true => exact hsub 0 hs
        | false =>
            cases ht : t 0 with
            | false => rfl
            | true => simp [cardFin, hs, ht] at hcard; omega
      have hcard_tail : cardFin (fun i => t i.succ) = cardFin (fun i => s i.succ) := by
        simp [cardFin, h0_eq] at hcard; exact hcard
      have htail := eq_of_subSet_of_cardFin_eq hsub_tail hcard_tail
      funext i
      refine Fin.cases h0_eq (fun j => congrFun htail j) i

/-- Zero-or-more-step reachability (`sh:zeroOrMorePath`, $R^*$). -/
inductive Path {n : Nat} (adj : Fin n → Fin n → Bool) : Fin n → Fin n → Prop where
  | refl (u : Fin n) : Path adj u u
  | snoc {u v w : Fin n} : Path adj u v → adj v w = true → Path adj u w

/-- One-or-more-step reachability (`sh:oneOrMorePath`, $R^+$). -/
def PathPlus {n : Nat} (adj : Fin n → Fin n → Bool) (u w : Fin n) : Prop :=
  ∃ v, Path adj u v ∧ adj v w = true

/-- Single-hop neighbor expansion over a finite graph. -/
def oneStep {n : Nat} (adj : Fin n → Fin n → Bool) (s : NodeSet n) : NodeSet n :=
  fun w => existsFin (fun v => s v && adj v w)

/-- Inflationary BFS frontier expansion step. -/
def bfsStep {n : Nat} (adj : Fin n → Fin n → Bool) (s : NodeSet n) : NodeSet n :=
  fun w => s w || oneStep adj s w

theorem bfsStep_inflationary {n : Nat} (adj : Fin n → Fin n → Bool) (s : NodeSet n) :
    subSet s (bfsStep adj s) := by
  intro u hu; simp [bfsStep, hu]

theorem iter_bfsStep_base {n : Nat} (adj : Fin n → Fin n → Bool) (s : NodeSet n) :
    ∀ k, subSet s (iter (bfsStep adj) k s)
  | 0 => fun _ h => h
  | k + 1 => fun u hu => bfsStep_inflationary adj _ u (iter_bfsStep_base adj s k u hu)

/-- BFS closure reaches a true fixed point within at most `n = |V|` steps. -/
theorem bfsStep_stabilizes_at_n {n : Nat} (adj : Fin n → Fin n → Bool) (s : NodeSet n) :
    bfsStep adj (iter (bfsStep adj) n s) = iter (bfsStep adj) n s := by
  have hmono : ∀ k, cardFin (iter (bfsStep adj) k s) ≤ cardFin (iter (bfsStep adj) (k + 1) s) :=
    fun k => cardFin_mono (bfsStep_inflationary adj (iter (bfsStep adj) k s))
  have hbound : ∀ k, cardFin (iter (bfsStep adj) k s) ≤ n :=
    fun k => cardFin_le _
  have ⟨k, hk, hcard⟩ := bounded_monotone_stabilizes n _ hmono hbound
  have hfix : bfsStep adj (iter (bfsStep adj) k s) = iter (bfsStep adj) k s :=
    eq_of_subSet_of_cardFin_eq (bfsStep_inflationary adj _) hcard
  have hEq : iter (bfsStep adj) (k + (n - k)) s = iter (bfsStep adj) k s := by
    rw [iter_add]
    exact fixed_point_persists (bfsStep adj) _ hfix (n - k)
  rw [Nat.add_sub_of_le hk] at hEq
  rw [hEq, hfix]

/-- Soundness: every node visited by `k` BFS steps from `start` is `Path`-reachable. -/
theorem iter_bfsStep_sound {n : Nat} (adj : Fin n → Fin n → Bool) (start : Fin n) :
    ∀ k w, iter (bfsStep adj) k (singleton start) w = true → Path adj start w
  | 0, w, hw => by
      simp [iter, singleton] at hw; subst hw; exact Path.refl _
  | k + 1, w, hw => by
      simp only [iter, bfsStep, Bool.or_eq_true] at hw
      rcases hw with hw | hstep
      · exact iter_bfsStep_sound adj start k w hw
      · rw [oneStep, existsFin_eq_true] at hstep
        rcases hstep with ⟨v, hv⟩
        simp only [Bool.and_eq_true] at hv
        exact Path.snoc (iter_bfsStep_sound adj start k v hv.1) hv.2

/-- Completeness for `sh:zeroOrMorePath` ($R^*$): `n` BFS steps capture all reachable nodes. -/
theorem zeroOrMore_complete {n : Nat} (adj : Fin n → Fin n → Bool) (start w : Fin n)
    (hp : Path adj start w) : iter (bfsStep adj) n (singleton start) w = true := by
  induction hp with
  | refl =>
      exact iter_bfsStep_base adj (singleton start) n start (by simp [singleton])
  | @snoc v _ _ hadj ih =>
      rw [← bfsStep_stabilizes_at_n adj (singleton start)]
      simp only [bfsStep, Bool.or_eq_true, oneStep, existsFin_eq_true]
      exact Or.inr ⟨v, by simp [ih, hadj]⟩

/-- Exact characterization of `sh:zeroOrMorePath` ($R^*$) via `n`-step BFS closure. -/
theorem zeroOrMore_iff {n : Nat} (adj : Fin n → Fin n → Bool) (start w : Fin n) :
    iter (bfsStep adj) n (singleton start) w = true ↔ Path adj start w :=
  ⟨iter_bfsStep_sound adj start n w, zeroOrMore_complete adj start w⟩

/-- Exact characterization of `sh:oneOrMorePath` ($R^+$) via `oneStep` after `n`-step BFS. -/
theorem oneOrMore_iff {n : Nat} (adj : Fin n → Fin n → Bool) (start w : Fin n) :
    oneStep adj (iter (bfsStep adj) n (singleton start)) w = true ↔ PathPlus adj start w := by
  simp only [oneStep, existsFin_eq_true, Bool.and_eq_true, zeroOrMore_iff, PathPlus]

end ProvableContracts.Theorems.Shacl.PathClosure
