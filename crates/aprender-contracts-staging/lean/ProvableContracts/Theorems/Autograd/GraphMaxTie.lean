import ProvableContracts.Theorems.Autograd.GraphMax
import Mathlib.Tactic.Linarith

/-!
# Max-Row Tie Impossibility (`gnn/message.rs` `max_rows`)

Proves for every finite `N`, `R`, `D` that whenever two distinct nodes in some row's list tie
for the maximum at some feature, NO backward step at all satisfies `RightBackward` for
`gnn/message.rs` `max_rows`. Also gives concrete numbers on `[0, 1]` with `x = (1, 1)` showing
that the code routes the entire gradient to the first index in list order (`1` to `0`, `0` to `1`).
-/

namespace ProvableContracts.Autograd

private lemma listMax_eq_of_max' {N : Type*} [DecidableEq N]
    (v : N → ℝ) (l : List N) (i : N) (hi : i ∈ l) (hmax : ∀ k ∈ l, v k ≤ v i) :
    listMax v l = v i := by
  unfold listMax
  have hne : l.toFinset.Nonempty := ⟨i, List.mem_toFinset.mpr hi⟩
  rw [dif_pos hne]
  exact le_antisymm
    (Finset.sup'_le hne _ fun k hk => hmax k (List.mem_toFinset.mp hk))
    (Finset.le_sup' v (List.mem_toFinset.mpr hi))

/-- `gnn/message.rs` `max_rows`: for any finite `N`, `R`, `D`, if row `r₀` contains two
distinct nodes (`hne : i₁ ≠ i₂`, `hi₁ : i₁ ∈ lists r₀`, `hi₂ : i₂ ∈ lists r₀`) that both
attain the maximum at feature `d₀` (`hmax`, `htie`), then NO backward step at all satisfies
`RightBackward` (`lists` fixed). At such a tie, `max_rows` sends the whole gradient to the
FIRST maximizing index in list order (see `maxRows_tie_no_rightBackward`). When `hne` fails
(e.g. a duplicate single node `[0, 0]` with no other tied node) or every nonempty list has a
unique maximizing node, `maxRows_rightBackward` applies; if `hi₁` or `hi₂` fails, that node
does not enter `maxRows lists x (r₀, d₀)`. -/
theorem maxRows_distinct_tie_no_rightBackward {N R D : Type*}
    [Fintype N] [Fintype R] [Fintype D] [DecidableEq N]
    (lists : R → List N) (x : N × D → ℝ)
    (r₀ : R) (d₀ : D) (i₁ i₂ : N)
    (hne : i₁ ≠ i₂) (hi₁ : i₁ ∈ lists r₀) (hi₂ : i₂ ∈ lists r₀)
    (hmax : ∀ k ∈ lists r₀, x (k, d₀) ≤ x (i₁, d₀))
    (htie : x (i₂, d₀) = x (i₁, d₀)) :
    ¬ ∃ bwd, RightBackward (maxRows lists) bwd x := by
  letI : DecidableEq R := fun a b => Classical.propDecidable (a = b)
  letI : DecidableEq D := fun a b => Classical.propDecidable (a = b)
  rintro ⟨bwd, hbwd⟩
  let g : R × D → ℝ := fun p => if p = (r₀, d₀) then 1 else 0
  have hbd := (hasFDerivAt_iff_isLittleO.mp (hbwd g)).bound
    (show (0 : ℝ) < 1 / 4 by norm_num)
  obtain ⟨ε, hε, hle⟩ := Metric.eventually_nhds_iff.mp hbd
  set t : ℝ := ε / 2
  have ht : 0 < t := half_pos hε
  have hte : t < ε := half_lt_self hε
  set c : ℝ := bwd g (i₁, d₀)
  have hsumg : ∀ y : N × D → ℝ,
      (∑ p : R × D, g p * maxRows lists y p) = maxRows lists y (r₀, d₀) := by
    intro y
    rw [Finset.sum_eq_single (r₀, d₀)]
    · dsimp only [g]; rw [if_pos rfl, one_mul]
    · intro _ _ hp; dsimp only [g]; rw [if_neg hp, zero_mul]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hfx : maxRows lists x (r₀, d₀) = x (i₁, d₀) :=
    listMax_eq_of_max' (fun k => x (k, d₀)) (lists r₀) i₁ hi₁ hmax
  have hstep : ∀ δ : ℝ, |δ| = t →
      |maxRows lists (fun p => if p = (i₁, d₀) then x (i₁, d₀) + δ else x p) (r₀, d₀) -
        x (i₁, d₀) - c * δ| ≤ (1 / 4) * t := by
    intro δ hδ
    let y : N × D → ℝ := fun p => if p = (i₁, d₀) then x (i₁, d₀) + δ else x p
    have hsub : y - x = fun p => if p = (i₁, d₀) then δ else 0 := by
      funext p; dsimp only [Pi.sub_apply, y]
      split_ifs with hp
      · rw [hp]; exact add_sub_cancel_left (x (i₁, d₀)) δ
      · exact sub_self (x p)
    have hnorm : ‖y - x‖ ≤ t := by
      rw [pi_norm_le_iff_of_nonneg (le_of_lt ht)]
      intro p; rw [hsub]; dsimp only; split_ifs
      · rw [Real.norm_eq_abs, hδ]
      · rw [norm_zero]; exact le_of_lt ht
    have h1 := hle (by rw [dist_eq_norm]; exact lt_of_le_of_lt hnorm hte)
    have hlin : asMap (bwd g) (y - x) = c * δ := by
      rw [asMap_apply, hsub]; dsimp only
      rw [Finset.sum_eq_single (i₁, d₀)]
      · rw [if_pos rfl]
      · intro _ _ hp; rw [if_neg hp, mul_zero]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hsumg y, hsumg x, hfx, hlin, Real.norm_eq_abs] at h1
    exact h1.trans (mul_le_mul_of_nonneg_left hnorm (by norm_num))
  have hpos := hstep t (abs_of_pos ht)
  have hneg := hstep (-t) (by rw [abs_neg, abs_of_pos ht])
  have hmax_pos :
      maxRows lists (fun p => if p = (i₁, d₀) then x (i₁, d₀) + t else x p) (r₀, d₀) =
        x (i₁, d₀) + t := by
    have hval : (if (i₁, d₀) = (i₁, d₀) then x (i₁, d₀) + t else x (i₁, d₀)) =
        x (i₁, d₀) + t := if_pos rfl
    refine (listMax_eq_of_max'
      (fun k => if (k, d₀) = (i₁, d₀) then x (i₁, d₀) + t else x (k, d₀))
      (lists r₀) i₁ hi₁ fun k hk => ?_).trans hval
    dsimp only; rw [hval]; split_ifs
    · exact le_rfl
    · linarith [hmax k hk]
  have hmax_neg :
      maxRows lists (fun p => if p = (i₁, d₀) then x (i₁, d₀) + -t else x p) (r₀, d₀) =
        x (i₁, d₀) := by
    have h21 : (i₂, d₀) ≠ (i₁, d₀) := fun h => hne (congrArg Prod.fst h).symm
    have hval : (if (i₂, d₀) = (i₁, d₀) then x (i₁, d₀) + -t else x (i₂, d₀)) =
        x (i₁, d₀) := by rw [if_neg h21, htie]
    refine (listMax_eq_of_max'
      (fun k => if (k, d₀) = (i₁, d₀) then x (i₁, d₀) + -t else x (k, d₀))
      (lists r₀) i₂ hi₂ fun k hk => ?_).trans hval
    dsimp only; rw [hval]; split_ifs
    · linarith
    · exact hmax k hk
  rw [hmax_pos, add_sub_cancel_left] at hpos
  rw [hmax_neg, sub_self, zero_sub, mul_neg, neg_neg] at hneg
  have h1 : t - c * t ≤ (1 / 4) * t := (abs_le.mp hpos).2
  have h2 : c * t ≤ (1 / 4) * t := (abs_le.mp hneg).2
  have hadd := add_le_add h1 h2
  rw [sub_add_cancel] at hadd
  linarith

example :
    let lists : Fin 2 → List (Fin 3) := fun r => if r = 0 then [0, 1, 2] else []
    let x : Fin 3 × Fin 2 → ℝ := fun p => if p.1 = 0 then 1 else 5
    ¬ ∃ bwd, RightBackward (maxRows lists) bwd x := by
  intro lists x
  have h10 : (1 : Fin 3) ≠ 0 := by decide
  have h20 : (2 : Fin 3) ≠ 0 := by decide
  refine maxRows_distinct_tie_no_rightBackward lists x 0 0 1 2
    (by decide) (by simp [lists]) (by simp [lists]) (fun _ _ => ?_) ?_
  · dsimp only [x]; rw [if_neg h10]; split_ifs <;> norm_num
  · dsimp only [x]; rw [if_neg h10, if_neg h20]

/-- Concrete witness for a distinct-node tie `x = (1, 1)` on `[0, 1]`: `gnn/message.rs`
`max_rows` routes the whole gradient to the FIRST index `0` in list order (`1` to node `0`,
`0` to node `1`), and NO backward step at all satisfies `RightBackward` (`lists` fixed;
no hypotheses). -/
theorem maxRows_tie_no_rightBackward :
    let lists : Fin 1 → List (Fin 2) := fun _ => [0, 1]
    let x : Fin 2 × Fin 1 → ℝ := fun _ => 1
    takeBwd (maxRowsPick lists x) (fun _ => 1) (0, 0) = 1 ∧
      takeBwd (maxRowsPick lists x) (fun _ => 1) (1, 0) = 0 ∧
      ¬ ∃ bwd, RightBackward (maxRows lists) bwd x := by
  intro lists x
  have hmx : maxRows lists x (0, 0) = 1 :=
    listMax_eq_of_max' (fun i => x (i, 0)) (lists 0) 0 (by simp [lists]) (fun _ _ => le_rfl)
  have hpick : maxRowsPick lists x (0, 0) = some (0, 0) := by
    unfold maxRowsPick; rw [hmx]; dsimp only [lists, x]; unfold firstEq; rw [if_pos rfl]; rfl
  have h01 : ((0 : Fin 2), (0 : Fin 1)) ≠ (1, 0) := by decide
  refine ⟨?_, ?_, maxRows_distinct_tie_no_rightBackward lists x 0 0 0 1
      (by decide) (by simp [lists]) (by simp [lists]) (fun _ _ => le_rfl) rfl⟩
  · unfold takeBwd
    rw [Finset.sum_filter, Fintype.sum_prod_type, Fin.sum_univ_one, Fin.sum_univ_one,
      hpick, if_pos rfl]
  · unfold takeBwd
    rw [Finset.sum_filter, Fintype.sum_prod_type, Fin.sum_univ_one, Fin.sum_univ_one,
      hpick, if_neg fun h => h01 (Option.some.inj h)]

end ProvableContracts.Autograd
