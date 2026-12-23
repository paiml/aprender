import ProvableContracts.Defs.Autograd
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Backward Pass Order and Total Derivative

Proves that the backward pass in `crates/aprender-train/src/autograd/backward.rs` (`pass`,
`finish`, and `Step::backward`) computes the exact total derivative when each step runs once from
newest value to oldest, is linear in the incoming seed, splits cleanly across nested `finish`
calls, and differs from the old run-at-once order on shared values.
-/

namespace ProvableContracts.Autograd

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by
  simp [asMap]

private lemma fin2_cases : ∀ j : Fin 2, j = 0 ∨ j = 1
  | ⟨0, _⟩ => Or.inl rfl
  | ⟨1, _⟩ => Or.inr rfl
  | ⟨_ + 2, h⟩ => absurd h (by omega)

private lemma foldl_step_of_le {n : ℕ} {J : Fin n → Fin n → ℝ} (hJ : Older J) (m : Fin n) :
    ∀ (l : List (Fin n)), (∀ k ∈ l, k ≤ m) → ∀ (g : Fin n → ℝ),
      l.foldl (step J) g m = g m
  | [], _, _ => rfl
  | k :: l, hl, g => by
    have hk : k ≤ m := hl k (List.mem_cons.mpr (Or.inl rfl))
    have htl : ∀ k' ∈ l, k' ≤ m := fun k' hk' => hl k' (List.mem_cons.mpr (Or.inr hk'))
    have hstep : step J g k m = g m := by
      change g m + g k * J k m = g m
      rw [hJ k m hk, mul_zero, add_zero]
    calc (k :: l).foldl (step J) g m
        = l.foldl (step J) (step J g k) m := rfl
      _ = step J g k m := foldl_step_of_le hJ m l htl (step J g k)
      _ = g m := hstep

private lemma foldl_step_eq {n : ℕ} {J : Fin n → Fin n → ℝ} (hJ : Older J) :
    ∀ (l : List (Fin n)), l.Pairwise (· > ·) → ∀ (g : Fin n → ℝ) (j : Fin n),
      l.foldl (step J) g j = g j + (l.map fun k => l.foldl (step J) g k * J k j).sum
  | [], _, _, _ => by
    rw [List.foldl_nil, List.map_nil, List.sum_nil, add_zero]
  | k :: l, hpair, g, j => by
    obtain ⟨hk, htl⟩ := List.pairwise_cons.mp hpair
    have hfix : (k :: l).foldl (step J) g k = g k :=
      foldl_step_of_le hJ k (k :: l) (fun k' hk' => by
        rcases List.mem_cons.mp hk' with rfl | hmem
        · exact le_rfl
        · exact le_of_lt (hk k' hmem)) g
    calc (k :: l).foldl (step J) g j
        = l.foldl (step J) (step J g k) j := rfl
      _ = step J g k j +
            (l.map fun k' => l.foldl (step J) (step J g k) k' * J k' j).sum :=
          foldl_step_eq hJ l htl (step J g k) j
      _ = g j + g k * J k j +
            (l.map fun k' => (k :: l).foldl (step J) g k' * J k' j).sum := rfl
      _ = g j + ((k :: l).foldl (step J) g k * J k j +
            (l.map fun k' => (k :: l).foldl (step J) g k' * J k' j).sum) := by
          rw [hfix, add_assoc]
      _ = g j + ((k :: l).map fun k' => (k :: l).foldl (step J) g k' * J k' j).sum := by
          rw [List.map_cons, List.sum_cons]

/-- Fixed-point equation for `pass` in `crates/aprender-train/src/autograd/backward.rs` (driven by
`Step::backward` popping steps in reverse order).

- `hJ`: `Older J` means operation `k` only depends on values `j < k` created before it. -/
theorem pass_eq {n : ℕ} {J : Fin n → Fin n → ℝ} (hJ : Older J)
    (seed : Fin n → ℝ) (j : Fin n) :
    pass J seed j = seed j + ∑ k, pass J seed k * J k j := by
  have hrev : (List.finRange n).reverse.Pairwise (· > ·) := by
    rw [List.pairwise_reverse]
    apply List.pairwise_lt_finRange
  have h := foldl_step_eq hJ (List.finRange n).reverse hrev seed j
  rw [List.map_reverse, List.sum_reverse, ← Fin.sum_univ_def] at h
  exact h

example :
    let J : Fin 2 → Fin 2 → ℝ := fun k j => match k.val, j.val with | 1, 0 => 3 | _, _ => 0
    let seed : Fin 2 → ℝ := fun i => match i.val with | 1 => 1 | _ => 0
    pass J seed 0 = seed 0 + ∑ k, pass J seed k * J k 0 := by
  intro J seed
  refine pass_eq (fun k j hkj => ?_) seed 0
  rcases fin2_cases k with rfl | rfl <;> rcases fin2_cases j with rfl | rfl
  · rfl
  · rfl
  · exact absurd hkj (by decide)
  · rfl

/-- Uniqueness of the backward fixed point computed by `pass` in
`crates/aprender-train/src/autograd/backward.rs`.

- `hJ`: `Older J` means operation `k` only depends on values `j < k` created before it.
- `hG`: `G` satisfies the backward recurrence at every value `j`. -/
theorem pass_unique {n : ℕ} {J : Fin n → Fin n → ℝ} (hJ : Older J)
    {seed G : Fin n → ℝ} (hG : ∀ j, G j = seed j + ∑ k, G k * J k j) :
    G = pass J seed := by
  have haux : ∀ d (j : Fin n), n - 1 - j.val = d → G j = pass J seed j := by
    intro d
    induction d using Nat.strongRecOn with
    | ind d ih =>
      intro j hd
      rw [hG j, pass_eq hJ seed j]
      congr 1
      apply Finset.sum_congr rfl
      intro k _
      by_cases hjk : j < k
      · have hlt : n - 1 - k.val < d := by
          have : j.val < k.val := hjk
          have := k.isLt
          omega
        rw [ih (n - 1 - k.val) hlt k rfl]
      · have hkj : k ≤ j := not_lt.mp hjk
        rw [hJ k j hkj, mul_zero, mul_zero]
  funext j
  exact haux (n - 1 - j.val) j rfl

example :
    let J : Fin 2 → Fin 2 → ℝ := fun k j => match k.val, j.val with | 1, 0 => 3 | _, _ => 0
    let seed : Fin 2 → ℝ := fun i => match i.val with | 1 => 1 | _ => 0
    let G : Fin 2 → ℝ := fun i => match i.val with | 0 => 3 | _ => 1
    G = pass J seed := by
  intro J seed G
  refine pass_unique (fun k j hkj => ?_) (fun j => ?_)
  · rcases fin2_cases k with rfl | rfl <;> rcases fin2_cases j with rfl | rfl
    · rfl
    · rfl
    · exact absurd hkj (by decide)
    · rfl
  · rw [Fin.sum_univ_two]
    rcases fin2_cases j with rfl | rfl
    · change (3 : ℝ) = 0 + (3 * 0 + 1 * 3); norm_num
    · change (1 : ℝ) = 1 + (3 * 0 + 1 * 0); norm_num

/-- Adjoint identity connecting forward tangents `T` to reverse sensitivities `pass J seed` for
`pass` in `crates/aprender-train/src/autograd/backward.rs`.

- `hJ`: `Older J` means operation `k` only depends on values `j < k` created before it.
- `hT`: `T` is the forward tangent for input perturbation `s`, satisfying
  `T k = s k + ∑ j, J k j * T j`. -/
theorem pass_adjoint {n : ℕ} {J : Fin n → Fin n → ℝ} (hJ : Older J)
    (seed s T : Fin n → ℝ) (hT : ∀ k, T k = s k + ∑ j, J k j * T j) :
    ∑ k, seed k * T k = ∑ j, pass J seed j * s j := by
  have h1 : ∑ k, pass J seed k * T k =
      (∑ k, pass J seed k * s k) + ∑ k, ∑ j, pass J seed k * J k j * T j := by
    calc ∑ k, pass J seed k * T k
        = ∑ k, pass J seed k * (s k + ∑ j, J k j * T j) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [hT k]
      _ = ∑ k, (pass J seed k * s k + ∑ j, pass J seed k * J k j * T j) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [mul_add, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [← mul_assoc]
      _ = (∑ k, pass J seed k * s k) + ∑ k, ∑ j, pass J seed k * J k j * T j :=
          Finset.sum_add_distrib
  have h2 : ∑ j, pass J seed j * T j =
      (∑ j, seed j * T j) + ∑ k, ∑ j, pass J seed k * J k j * T j := by
    calc ∑ j, pass J seed j * T j
        = ∑ j, (seed j + ∑ k, pass J seed k * J k j) * T j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [pass_eq hJ seed j]
      _ = ∑ j, (seed j * T j + ∑ k, pass J seed k * J k j * T j) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [add_mul, Finset.sum_mul]
      _ = (∑ j, seed j * T j) + ∑ j, ∑ k, pass J seed k * J k j * T j :=
          Finset.sum_add_distrib
      _ = (∑ j, seed j * T j) + ∑ k, ∑ j, pass J seed k * J k j * T j := by
          rw [Finset.sum_comm]
  exact add_right_cancel (h2.symm.trans h1)

example :
    let J : Fin 2 → Fin 2 → ℝ := fun k j => match k.val, j.val with | 1, 0 => 3 | _, _ => 0
    let seed : Fin 2 → ℝ := fun i => match i.val with | 1 => 1 | _ => 0
    let s : Fin 2 → ℝ := fun i => match i.val with | 0 => 2 | _ => 5
    let T : Fin 2 → ℝ := fun i => match i.val with | 0 => 2 | _ => 11
    ∑ k, seed k * T k = ∑ j, pass J seed j * s j := by
  intro J seed s T
  refine pass_adjoint (fun k j hkj => ?_) seed s T (fun k => ?_)
  · rcases fin2_cases k with rfl | rfl <;> rcases fin2_cases j with rfl | rfl
    · rfl
    · rfl
    · exact absurd hkj (by decide)
    · rfl
  · rw [Fin.sum_univ_two]
    rcases fin2_cases k with rfl | rfl
    · change (2 : ℝ) = 2 + (0 * 2 + 0 * 11); norm_num
    · change (11 : ℝ) = 5 + (3 * 2 + 0 * 11); norm_num

private lemma older_of_hasFDerivAt {n : ℕ}
    {f : Fin n → (Fin n → ℝ) → ℝ} {a : Fin n → ℝ} {J : Fin n → Fin n → ℝ}
    (hf : ∀ k u v, (∀ j, j < k → u j = v j) → f k u = f k v)
    (hJ : ∀ k, HasFDerivAt (f k) (asMap (J k)) a) :
    Older J := by
  intro k j hkj
  let g : (Fin n → ℝ) → (Fin n → ℝ) := fun y i => if i = j then y j else a i
  have hga : g a = a := by
    funext i
    dsimp only [g]
    by_cases h : i = j
    · rw [if_pos h, h]
    · rw [if_neg h]
  have hfg : (fun y => f k (g y)) = fun _ => f k a := by
    funext y
    apply hf k
    intro i hi
    dsimp only [g]
    rw [if_neg (ne_of_lt (lt_of_lt_of_le hi hkj))]
  let L : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) :=
    ContinuousLinearMap.pi fun i =>
      if i = j then (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ) else 0
  have hg : HasFDerivAt g L a := by
    rw [hasFDerivAt_pi]
    intro i
    by_cases h : i = j
    · simp only [if_pos h]
      exact (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt
    · simp only [if_neg h]
      exact hasFDerivAt_const _ _
  have hJk : HasFDerivAt (f k) (asMap (J k)) (g a) := by
    rw [hga]
    exact hJ k
  have hcomp : HasFDerivAt (fun y => f k (g y)) ((asMap (J k)).comp L) a :=
    hJk.comp a hg
  have hconst : HasFDerivAt (fun y => f k (g y)) (0 : (Fin n → ℝ) →L[ℝ] ℝ) a := by
    rw [hfg]
    exact hasFDerivAt_const _ _
  have heq : (asMap (J k)).comp L = 0 := hcomp.unique hconst
  have h1 : ((asMap (J k)).comp L) (fun _ => 1) = 0 := by
    rw [heq]
    rfl
  have hL : L (fun _ => 1) = fun i => if i = j then (1 : ℝ) else 0 := by
    funext i
    change (if i = j then (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ) else 0)
      (fun _ => 1) = if i = j then (1 : ℝ) else 0
    split_ifs <;> rfl
  rw [ContinuousLinearMap.comp_apply, hL, asMap_apply] at h1
  have hsum : (∑ i : Fin n, J k i * if i = j then (1 : ℝ) else 0) = J k j := by
    rw [Finset.sum_eq_single j]
    · rw [if_pos (rfl : j = j), mul_one]
    · intro i _ hij
      rw [if_neg hij, mul_zero]
    · intro hmem
      exact absurd (Finset.mem_univ j) hmem
  rw [hsum] at h1
  exact h1

private lemma value_differentiableAt {n : ℕ}
    {f : Fin n → (Fin n → ℝ) → ℝ} {value : (Fin n → ℝ) → Fin n → ℝ}
    {J : Fin n → Fin n → ℝ} {x : Fin n → ℝ}
    (hf : ∀ k a b, (∀ j, j < k → a j = b j) → f k a = f k b)
    (hvalue : ∀ y k, value y k = y k + f k (value y))
    (hJ : ∀ k, HasFDerivAt (f k) (asMap (J k)) (value x)) :
    ∀ k, DifferentiableAt ℝ (fun y => value y k) x := by
  have haux : ∀ m (k : Fin n), k.val = m → DifferentiableAt ℝ (fun y => value y k) x := by
    intro m
    induction m using Nat.strongRecOn with
    | ind m ih =>
      intro k hk
      let cut : (Fin n → ℝ) → (Fin n → ℝ) :=
        fun y j => if j < k then value y j else value x j
      have hcut_x : cut x = value x := by
        funext j
        dsimp only [cut]
        split_ifs <;> rfl
      have hcut_diff : DifferentiableAt ℝ cut x := by
        rw [differentiableAt_pi]
        intro j
        by_cases hjk : j < k
        · simp only [cut, if_pos hjk]
          have hlt : j.val < m := by
            have : j.val < k.val := hjk
            omega
          exact ih j.val hlt j rfl
        · simp only [cut, if_neg hjk]
          exact differentiableAt_const (value x j)
      have hf_diff : DifferentiableAt ℝ (f k) (cut x) := by
        rw [hcut_x]
        exact (hJ k).differentiableAt
      have hcomp : DifferentiableAt ℝ (fun y => f k (cut y)) x :=
        hf_diff.comp x hcut_diff
      have hfeq : (fun y => value y k) = fun y => y k + f k (cut y) := by
        funext y
        rw [hvalue y k]
        congr 1
        apply hf k
        intro j hjk
        dsimp only [cut]
        rw [if_pos hjk]
      rw [hfeq]
      have hproj : DifferentiableAt ℝ (fun y : Fin n → ℝ => y k) x :=
        (ContinuousLinearMap.proj k : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt.differentiableAt
      exact hproj.add hcomp
  intro k
  exact haux k.val k rfl

/-- Total-derivative theorem for `pass` and `Step::backward` in
`crates/aprender-train/src/autograd/backward.rs`: seeding node `loss` with `1` and running every
step once from newest to oldest computes the Fréchet derivative of `y ↦ value y loss` at `x`.
`Older J` follows from `hf` and `hJ` (`older_of_hasFDerivAt`), so it is not assumed separately.

`hJ` requires every operation to be differentiable at the values reached, so this theorem says
nothing at a kink (such as ReLU at `0`) where the code picks one slope. It also does not show that
each Rust backward step computes its `J`; that is proved per operation elsewhere or tested.

- `hf`: operation `f k` only reads values `j < k` created before value `k`.
- `hvalue`: value `k` equals its direct input `y k` plus its operation `f k (value y)`.
- `hJ`: `asMap (J k)` is the Fréchet derivative of `f k` at `value x`. -/
theorem pass_is_the_derivative {n : ℕ}
    {f : Fin n → (Fin n → ℝ) → ℝ} {value : (Fin n → ℝ) → Fin n → ℝ}
    {J : Fin n → Fin n → ℝ} {x : Fin n → ℝ}
    (hf : ∀ k a b, (∀ j, j < k → a j = b j) → f k a = f k b)
    (hvalue : ∀ y k, value y k = y k + f k (value y))
    (hJ : ∀ k, HasFDerivAt (f k) (asMap (J k)) (value x))
    (loss : Fin n) :
    HasFDerivAt (fun y => value y loss) (asMap (pass J (Pi.single loss 1))) x := by
  have hJ0 : Older J := older_of_hasFDerivAt hf hJ
  have hdiff : ∀ k, DifferentiableAt ℝ (fun y => value y k) x :=
    value_differentiableAt hf hvalue hJ
  let D : Fin n → (Fin n → ℝ) →L[ℝ] ℝ := fun k => fderiv ℝ (fun y => value y k) x
  have hD : ∀ k, HasFDerivAt (fun y => value y k) (D k) x :=
    fun k => (hdiff k).hasFDerivAt
  have hval : HasFDerivAt value (ContinuousLinearMap.pi D) x := by
    rw [hasFDerivAt_pi]
    exact hD
  have hDeq : ∀ k, D k = (ContinuousLinearMap.proj k : (Fin n → ℝ) →L[ℝ] ℝ) +
      (asMap (J k)).comp (ContinuousLinearMap.pi D) := by
    intro k
    have hsum : HasFDerivAt (fun y => y k + f k (value y))
        ((ContinuousLinearMap.proj k : (Fin n → ℝ) →L[ℝ] ℝ) +
          (asMap (J k)).comp (ContinuousLinearMap.pi D)) x :=
      (ContinuousLinearMap.proj k : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt.add
        ((hJ k).comp x hval)
    have hfeq : (fun y => value y k) = fun y => y k + f k (value y) := by
      funext y
      exact hvalue y k
    rw [← hfeq] at hsum
    exact (hD k).unique hsum
  have hloss : D loss = asMap (pass J (Pi.single loss 1)) := by
    ext v
    have hT : ∀ k, D k v = v k + ∑ j, J k j * D j v := by
      intro k
      have hk : D k v =
          ((ContinuousLinearMap.proj k : (Fin n → ℝ) →L[ℝ] ℝ) +
            (asMap (J k)).comp (ContinuousLinearMap.pi D)) v :=
        congrArg (fun L => L v) (hDeq k)
      rw [ContinuousLinearMap.add_apply, ContinuousLinearMap.proj_apply,
        ContinuousLinearMap.comp_apply, asMap_apply] at hk
      exact hk
    have hadj := pass_adjoint hJ0 (Pi.single loss 1) v (fun k => D k v) hT
    have hlhs : (∑ k, (Pi.single loss 1 : Fin n → ℝ) k * D k v) = D loss v := by
      rw [Finset.sum_eq_single loss]
      · rw [Pi.single_eq_same, one_mul]
      · intro k _ hkl
        rw [Pi.single_eq_of_ne hkl, zero_mul]
      · intro hmem
        exact absurd (Finset.mem_univ loss) hmem
    rw [asMap_apply, ← hadj, hlhs]
  rw [← hloss]
  exact hD loss

example :
    let value : (Fin 2 → ℝ) → Fin 2 → ℝ :=
      fun y k => match k.val with | 1 => y 1 + 3 * y 0 | _ => y 0
    let J : Fin 2 → Fin 2 → ℝ := fun k j => match k.val, j.val with | 1, 0 => 3 | _, _ => 0
    HasFDerivAt (fun y => value y 1) (asMap (pass J (Pi.single 1 1))) (fun _ => 1) := by
  intro value J
  let f : Fin 2 → (Fin 2 → ℝ) → ℝ := fun k a => match k.val with | 1 => 3 * a 0 | _ => 0
  refine pass_is_the_derivative (f := f) (value := value) (J := J)
    (fun k a b hab => ?_) (fun y k => ?_) (fun k => ?_) 1
  · rcases fin2_cases k with rfl | rfl
    · rfl
    · change 3 * a 0 = 3 * b 0
      rw [hab 0 (by decide)]
  · rcases fin2_cases k with rfl | rfl
    · change y 0 = y 0 + 0; ring
    · rfl
  · have hfeq : f k = asMap (J k) := by
      funext a
      rw [asMap_apply, Fin.sum_univ_two]
      rcases fin2_cases k with rfl | rfl
      · change (0 : ℝ) = 0 * a 0 + 0 * a 1; ring
      · change 3 * a 0 = 3 * a 0 + 0 * a 1; ring
    rw [hfeq]
    exact (asMap (J k)).hasFDerivAt

private lemma step_smul {n : ℕ} (J : Fin n → Fin n → ℝ) (c : ℝ) (g : Fin n → ℝ) (k : Fin n) :
    step J (c • g) k = c • step J g k := by
  funext j
  simp only [step, Pi.smul_apply, smul_eq_mul]
  ring

private lemma step_add {n : ℕ} (J : Fin n → Fin n → ℝ) (a b : Fin n → ℝ) (k : Fin n) :
    step J (a + b) k = step J a k + step J b k := by
  funext j
  simp only [step, Pi.add_apply]
  ring

private lemma foldl_step_smul {n : ℕ} (J : Fin n → Fin n → ℝ) (c : ℝ) :
    ∀ (l : List (Fin n)) (g : Fin n → ℝ),
      l.foldl (step J) (c • g) = c • l.foldl (step J) g
  | [], _ => rfl
  | k :: l, g => by
    change l.foldl (step J) (step J (c • g) k) = c • l.foldl (step J) (step J g k)
    rw [step_smul]
    exact foldl_step_smul J c l (step J g k)

private lemma foldl_step_add {n : ℕ} (J : Fin n → Fin n → ℝ) :
    ∀ (l : List (Fin n)) (a b : Fin n → ℝ),
      l.foldl (step J) (a + b) = l.foldl (step J) a + l.foldl (step J) b
  | [], _, _ => rfl
  | k :: l, a, b => by
    change l.foldl (step J) (step J (a + b) k) =
      l.foldl (step J) (step J a k) + l.foldl (step J) (step J b k)
    rw [step_add]
    exact foldl_step_add J l (step J a k) (step J b k)

/-- Scaling the incoming seed scales every gradient computed by `pass` in
`crates/aprender-train/src/autograd/backward.rs` (`Step::backward`). -/
theorem pass_smul {n : ℕ} (J : Fin n → Fin n → ℝ) (c : ℝ) (seed : Fin n → ℝ) :
    pass J (c • seed) = c • pass J seed :=
  foldl_step_smul J c (List.finRange n).reverse seed

/-- Adding two incoming seeds adds the gradients computed by `pass` in
`crates/aprender-train/src/autograd/backward.rs` (`Step::backward`). -/
theorem pass_add {n : ℕ} (J : Fin n → Fin n → ℝ) (a b : Fin n → ℝ) :
    pass J (a + b) = pass J a + pass J b :=
  foldl_step_add J (List.finRange n).reverse a b

/-- Splitting `pass` after the first `c` newest steps and resuming on the remaining older steps
gives the same gradients; this models nested `finish` inside an outer `pass` in
`crates/aprender-train/src/autograd/backward.rs`. -/
theorem nested_pass {n : ℕ} (J : Fin n → Fin n → ℝ) (seed : Fin n → ℝ) (c : ℕ) :
    pass J seed =
      ((List.finRange n).reverse.drop c).foldl (step J)
        (((List.finRange n).reverse.take c).foldl (step J) seed) := by
  unfold pass
  rw [← List.foldl_append, List.take_append_drop]

/-- The old run-at-once order before `pass` and `Step::backward` in
`crates/aprender-train/src/autograd/backward.rs`: each entry `(j, d)` in `uses k` adds
`g k * d` into `j` and immediately runs `j`'s step, with `fuel` ensuring termination. -/
def runAtOnce {n : ℕ} (uses : Fin n → List (Fin n × ℝ)) :
    ℕ → (Fin n → ℝ) → Fin n → (Fin n → ℝ)
  | 0, g, _ => g
  | fuel + 1, g, k =>
    let gk := g k
    (uses k).foldl (fun acc p =>
      let acc' := fun i => if i = p.1 then acc i + gk * p.2 else acc i
      runAtOnce uses fuel acc' p.1) g

/-- Jacobian induced by a list of uses: sums the derivatives of all uses of `j` in `uses k`. -/
def jacobianOfUses {n : ℕ} (uses : Fin n → List (Fin n × ℝ)) (k j : Fin n) : ℝ :=
  ((uses k).map fun p => if p.1 = j then p.2 else 0).sum

/-- The shared-value graph `a = 2 * w`, `loss = a + a`, indexed `0 = w`, `1 = a`, `2 = loss`. -/
def twoUseGraph (k : Fin 3) : List (Fin 3 × ℝ) :=
  match k.val with
  | 1 => [(0, 2)]
  | 2 => [(1, 1), (1, 1)]
  | _ => []

/-- Counterexample to the old run-at-once order replaced by `Step::backward` and `pass` in
`crates/aprender-train/src/autograd/backward.rs`: on `a = 2 * w`, `loss = a + a`, running each
step immediately upon gradient arrival gives `6` for `w`, whereas `pass` gives `4`. -/
theorem run_at_once_is_wrong :
    runAtOnce twoUseGraph 3 (Pi.single 2 1) 2 0 = 6 ∧
    pass (jacobianOfUses twoUseGraph) (Pi.single 2 1) 0 = 4 := by
  set s : Fin 3 → ℝ := Pi.single 2 1
  have hs0 : s 0 = 0 := Pi.single_eq_of_ne (by decide : (0 : Fin 3) ≠ 2) 1
  have hs1 : s 1 = 0 := Pi.single_eq_of_ne (by decide : (1 : Fin 3) ≠ 2) 1
  have hs2 : s 2 = 1 := by
    dsimp only [s]
    rw [Pi.single_eq_same]
  have h01 : (0 : Fin 3) ≠ 1 := by decide
  have h10 : (1 : Fin 3) ≠ 0 := by decide
  constructor
  · have hr1 : ∀ g, runAtOnce twoUseGraph 2 g 1 =
        fun i => if i = 0 then g i + g 1 * 2 else g i := fun _ => rfl
    have hr1_0 : ∀ g, runAtOnce twoUseGraph 2 g 1 0 = g 0 + g 1 * 2 := fun g => by
      exact (congrFun (hr1 g) 0).trans (if_pos rfl)
    have hr1_1 : ∀ g, runAtOnce twoUseGraph 2 g 1 1 = g 1 := fun g => by
      exact (congrFun (hr1 g) 1).trans (if_neg h10)
    have hr2 : runAtOnce twoUseGraph 3 s 2 =
        runAtOnce twoUseGraph 2
          (fun i => if i = 1 then
            runAtOnce twoUseGraph 2 (fun j => if j = 1 then s j + s 2 * 1 else s j) 1 i +
              s 2 * 1
          else
            runAtOnce twoUseGraph 2 (fun j => if j = 1 then s j + s 2 * 1 else s j) 1 i)
          1 := rfl
    rw [hr2, hr1_0, if_neg h01, if_pos (rfl : (1 : Fin 3) = 1), hr1_0, hr1_1,
      if_neg h01, if_pos (rfl : (1 : Fin 3) = 1), hs0, hs1, hs2]
    norm_num
  · let J := jacobianOfUses twoUseGraph
    have hJ00 : J 0 0 = 0 := by
      change (([] : List (Fin 3 × ℝ)).map fun p => if p.1 = 0 then p.2 else 0).sum = 0
      rw [List.map_nil, List.sum_nil]
    have hJ10 : J 1 0 = 2 := by
      change ([(0, 2)].map fun p : Fin 3 × ℝ => if p.1 = 0 then p.2 else 0).sum = 2
      rw [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        if_pos (rfl : (0 : Fin 3) = 0), add_zero]
    have hJ20 : J 2 0 = 0 := by
      change ([(1, 1), (1, 1)].map fun p : Fin 3 × ℝ => if p.1 = 0 then p.2 else 0).sum = 0
      rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons,
        List.sum_nil, if_neg h10]
      norm_num
    have hJ21 : J 2 1 = 2 := by
      change ([(1, 1), (1, 1)].map fun p : Fin 3 × ℝ => if p.1 = 1 then p.2 else 0).sum = 2
      rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons,
        List.sum_nil, if_pos (rfl : (1 : Fin 3) = 1)]
      norm_num
    have hfr : (List.finRange 3).reverse = [2, 1, 0] := by decide
    have hpass : pass J s = step J (step J (step J s 2) 1) 0 := by
      rw [pass, hfr, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_nil]
    rw [hpass]
    simp only [step, hJ00, hJ10, hJ20, hJ21, hs0, hs1, hs2]
    norm_num

end ProvableContracts.Autograd
