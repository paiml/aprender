import Mathlib.Algebra.BigOperators.Group.List.Basic
import ProvableContracts.Theorems.Training.SoftTargetKl

/-!
# Distillation on every position of a window

Models `kd_step_per_position` and `kd_loss_and_grad` (`crates/aprender-train-distill/src/kd_step.rs`).
A row of the batch is the teacher logits, the student logits and the labels of its positions, three lists
that may differ in length. The loop runs over `0..min(teacher, student, labels)` and reads the three lists
by position; `rowStep` is `none` if one read were past the end.

Logits are real numbers; the rounding of `f32` is not covered. Every logit vector has the `V` entries of the
vocabulary, since the code returns an error for any other length.
-/

namespace ProvableContracts.Training.PerPositionStep

open SoftTargetKl

variable {V : ℕ}

/-- `ce_loss` of the student at temperature 1; a label outside the vocabulary counts nothing. -/
noncomputable def ceLoss (s : Fin V → ℝ) (label : ℕ) : ℝ :=
  if h : label < V then -Real.log (max (softmaxOf s ⟨label, h⟩) floorP) else 0

/-- `softmax(s) - one_hot(label)` -/
noncomputable def ceGrad (s : Fin V → ℝ) (label : ℕ) (j : Fin V) : ℝ :=
  softmaxOf s j - if j.val = label then 1 else 0

/-- `kd_loss_and_grad` -/
noncomputable def lossAndGrad (T α : ℝ) (s t : Fin V → ℝ) (label : ℕ) : ℝ × (Fin V → ℝ) :=
  if 1 ≤ α then (ceLoss s label, ceGrad s label)
  else (α * ceLoss s label + (1 - α) * softTerm T s t,
    fun j => α * ceGrad s label j + (1 - α) * softGrad T s t j)

/-- One row: teacher logits, student logits and labels. -/
structure Row (V : ℕ) where
  teacher : List (Fin V → ℝ)
  student : List (Fin V → ℝ)
  labels : List ℕ

/-- `n_pos` -/
def Row.positions (r : Row V) : ℕ := min (min r.teacher.length r.student.length) r.labels.length

/-- The loop over the positions of one row. -/
noncomputable def rowStep (T α : ℝ) (r : Row V) : Option (List (ℝ × (Fin V → ℝ))) :=
  (List.range r.positions).mapM fun p =>
    match r.student[p]?, r.teacher[p]?, r.labels[p]? with
    | some s, some t, some l => some (lossAndGrad T α s t l)
    | _, _, _ => none

/-- The losses and gradients of all rows. -/
noncomputable def batchStep (T α : ℝ) (rows : List (Row V)) : Option (List (List (ℝ × (Fin V → ℝ)))) :=
  rows.mapM (rowStep T α)

/-- `avg_loss`: the sum over all predictions by their number, and 0 without one -/
noncomputable def avgLoss (out : List (List (ℝ × (Fin V → ℝ)))) : ℝ :=
  if out.flatten.length = 0 then 0
  else (out.flatten.map Prod.fst).sum / (out.flatten.length : ℝ)

/-- A `mapM` whose steps all succeed gives one result per element. -/
theorem mapM_some {α β : Type*} (f : α → Option β) (P : α → β → Prop) :
    ∀ l : List α, (∀ a ∈ l, ∃ b, f a = some b ∧ P a b) →
      ∃ bs, l.mapM f = some bs ∧ List.Forall₂ P l bs := by
  intro l
  induction l with
  | nil => intro _; exact ⟨[], rfl, .nil⟩
  | cons a l ih =>
    intro h
    obtain ⟨b, hb, hP⟩ := h a List.mem_cons_self
    obtain ⟨bs, hbs, hF⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    exact ⟨b :: bs, by simp [hb, hbs], .cons hP hF⟩

/-- Every position of the loop is inside all three lists. -/
theorem row_reads (T α : ℝ) (r : Row V) :
    ∃ out, rowStep T α r = some out ∧ List.Forall₂ (fun p o =>
      ∃ s t l, r.student[p]? = some s ∧ r.teacher[p]? = some t ∧ r.labels[p]? = some l ∧
        o = lossAndGrad T α s t l) (List.range r.positions) out := by
  refine mapM_some _ _ _ fun p hp => ?_
  have hp := List.mem_range.1 hp
  have h1 : p < r.student.length := by unfold Row.positions at hp; omega
  have h2 : p < r.teacher.length := by unfold Row.positions at hp; omega
  have h3 : p < r.labels.length := by unfold Row.positions at hp; omega
  refine ⟨lossAndGrad T α r.student[p] r.teacher[p] r.labels[p], ?_, _, _, _,
    List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2, List.getElem?_eq_getElem h3, rfl⟩
  simp only [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2, List.getElem?_eq_getElem h3]

-- Status: proved
/-- **Rows of different lengths are safe.** Whatever the numbers of positions of teacher, student and
labels, no read is past the end, and row `r` trains on exactly the smallest of the three numbers. -/
theorem ragged_rows_train_on_min (T α : ℝ) (rows : List (Row V)) :
    ∃ out, batchStep T α rows = some out ∧ out.map List.length =
      rows.map fun r => min (min r.teacher.length r.student.length) r.labels.length := by
  obtain ⟨out, h, hF⟩ := mapM_some (rowStep T α) (fun r o => o.length = r.positions) rows fun r _ => by
    obtain ⟨o, ho, hF⟩ := row_reads T α r
    exact ⟨o, ho, by simpa using hF.length_eq.symm⟩
  refine ⟨out, h, ?_⟩
  clear h
  induction hF with
  | nil => rfl
  | cons h _ ih => rw [List.map_cons, List.map_cons, ih, h]; rfl

-- Status: proved
/-- **Every position is trained**: `B` rows with `L` positions each give `L` gradients per row and
`B * L` in all, not `B`. -/
theorem all_positions_are_trained (T α : ℝ) (rows : List (Row V)) (L : ℕ)
    (h : ∀ r ∈ rows, r.teacher.length = L ∧ r.student.length = L ∧ r.labels.length = L) :
    ∃ out, batchStep T α rows = some out ∧ out.map List.length = List.replicate rows.length L ∧
      (out.map List.length).sum = rows.length * L := by
  obtain ⟨out, ho, hl⟩ := ragged_rows_train_on_min T α rows
  have hr : out.map List.length = List.replicate rows.length L := by
    rw [hl, List.eq_replicate_iff]
    refine ⟨by simp, fun b hb => ?_⟩
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hb
    obtain ⟨h1, h2, h3⟩ := h r hr
    simp [h1, h2, h3]
  exact ⟨out, ho, hr, by rw [hr, List.sum_replicate, smul_eq_mul]⟩

/-- Without the hard labels and with equal logits, one prediction gives no loss and no gradient. -/
theorem equal_logits_give_nothing (T : ℝ) (s : Fin V → ℝ) (label : ℕ) :
    lossAndGrad T 0 s s label = (0, fun _ => 0) := by
  unfold lossAndGrad
  rw [if_neg (by norm_num)]
  simp [softTerm, softGrad, klCode_self]

-- Status: proved
/-- **Perfect agreement gives no loss and no gradient**: if student and teacher have the same logits at
every trained position and `alpha = 0`, the average loss is 0 and so is every entry of every gradient, for
every temperature. -/
theorem agreement_gives_zero_loss_and_gradient (T : ℝ) (rows : List (Row V))
    (h : ∀ r ∈ rows, ∀ p < r.positions, r.student[p]? = r.teacher[p]?) :
    ∃ out, batchStep T 0 rows = some out ∧ avgLoss out = 0 ∧
      ∀ row ∈ out, ∀ o ∈ row, o.2 = fun _ => 0 := by
  obtain ⟨out, ho, hF⟩ := mapM_some (rowStep T 0) (fun _ o => ∀ x ∈ o, x = (0, fun _ => 0)) rows
    fun r hr => by
      obtain ⟨o, ho, hF⟩ := row_reads T 0 r
      refine ⟨o, ho, fun x hx => ?_⟩
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
      have hlen := hF.length_eq
      have hi' : i < (List.range r.positions).length := hlen ▸ hi
      obtain ⟨s, t, l, h1, h2, _, h4⟩ := hF.get hi' hi
      simp only [List.get_eq_getElem, List.getElem_range] at h1 h2 h4
      have he := h r hr i (by simpa using hi')
      rw [h1, h2] at he
      rw [h4, Option.some.inj he, equal_logits_give_nothing]
  have hall : ∀ row ∈ out, ∀ o ∈ row, o = (0, fun _ => 0) := by
    clear ho h
    induction hF with
    | nil => simp
    | cons h1 _ ih =>
      intro row hrow
      rcases List.mem_cons.1 hrow with rfl | h
      · exact h1
      · exact ih row h
  refine ⟨out, ho, ?_, fun row hr o hox => by rw [hall row hr o hox]⟩
  have hsum : (out.flatten.map Prod.fst).sum = 0 := by
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    obtain ⟨row, hr, hor⟩ := List.mem_flatten.1 ho
    rw [hall row hr o hor]
  unfold avgLoss
  rw [hsum]
  simp

end ProvableContracts.Training.PerPositionStep
