import ProvableContracts.Theorems.Autograd.LayerNorm

/-!
# CoreNorm Backward Correctness (`LayerNorm` and `GroupNorm` in `aprender-core`)

Proves `RightBackward` for normalization operations in `crates/aprender-core`:
- `coreLayerNorm_rightBackward` and `coreLayerNorm_rightBackward_pos`: `LayerNormBackward`
  (corollary of `layerNormRows_rightBackward`).
- `layerNormNoWeight_rightBackward` and `layerNormNoWeight_rightBackward_pos`: unweighted
  `LayerNorm` and `GroupNorm` (`gamma = 1`, `beta = 0`, `x` gradient only), derived from
  `layerNormCells_rightBackward`.
- `layerNormNoWeight_zeroBwd_not_rightBackward`: recording no step (`0`) is wrong.
- `groupNorm_rightBackward` and `groupNorm_rightBackward_pos`: `GroupNormBackward` for general
  finite types `N G K S`, derived from `layerNormMapped_rightBackward`.
-/

namespace ProvableContracts.Autograd

open ContinuousLinearMap (pi proj)

/-- Affine `LayerNorm` of `aprender-core` (`nn/functional.rs`), matching `layerNormRows`. -/
noncomputable def coreLayerNorm {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) (p : ρ × κ) : ℝ :=
  let row := fun c => w (.inl (p.1, c))
  let stdInv := (lnStd eps row)⁻¹
  let z := (row p.2 - lnMean row) * stdInv
  z * w (.inr (.inl p.2)) + w (.inr (.inr p.2))

/-- Backward step matching `LayerNormBackward` in `aprender-core/src/autograd/grad_fn.rs`.
`eps > 0` (or a non-constant row) is needed; with `eps = 0` on a constant row `std_inv` is
`1.0 / 0.0 = inf` and `0.0 * inf = NaN` in f32. -/
noncomputable def coreLayerNormBwd {ρ κ : Type*} [Fintype ρ] [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) (g : ρ × κ → ℝ) : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ
  | .inl (r, c) =>
      let row := fun k => w (.inl (r, k))
      let stdInv := (lnStd eps row)⁻¹
      let z := fun k => (row k - lnMean row) * stdInv
      let g' := fun k => g (r, k) * w (.inr (.inl k))
      stdInv * (g' c - lnMean g' - z c * lnMean (fun k => g' k * z k))
  | .inr (.inl c) =>
      ∑ r, g (r, c) * ((w (.inl (r, c)) - lnMean (fun k => w (.inl (r, k)))) *
        (lnStd eps (fun k => w (.inl (r, k))))⁻¹)
  | .inr (.inr c) => ∑ r, g (r, c)

/-- `coreLayerNormBwd` is the right backward step of `coreLayerNorm` whenever `0 < lnVar + eps`
on every row (`Nonempty κ` excludes `norm_dim = 0`, where Rust panics on `x.len() / 0`). -/
theorem coreLayerNorm_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => w (.inl (r, c))) + eps) :
    RightBackward (coreLayerNorm eps) (coreLayerNormBwd eps w) w := by
  have hf : coreLayerNorm (ρ := ρ) (κ := κ) eps = layerNormRows eps := by
    funext y p; simp [coreLayerNorm, layerNormRows, lnNorm, div_eq_mul_inv]
  have hb : coreLayerNormBwd eps w = layerNormRowsBwd eps w := by
    funext g a; rcases a with ⟨r, c⟩ | c | c
    · simp only [coreLayerNormBwd, layerNormRowsBwd, lnNorm, lnMean, div_eq_mul_inv]; ring
    · simp only [coreLayerNormBwd, layerNormRowsBwd, lnNorm, div_eq_mul_inv]
    · rfl
  rw [hf, hb]; exact layerNormRows_rightBackward eps w h

/-- Corollary of `coreLayerNorm_rightBackward` when `0 < eps` (since `lnVar ≥ 0`). -/
theorem coreLayerNorm_rightBackward_pos {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (heps : 0 < eps) (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) :
    RightBackward (coreLayerNorm eps) (coreLayerNormBwd eps w) w :=
  coreLayerNorm_rightBackward eps w fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) heps

-- Concrete instantiation of `coreLayerNorm_rightBackward` on 2×2 inputs with eps = 1.
example :
    let w : (Fin 2 × Fin 2) ⊕ (Fin 2 ⊕ Fin 2) → ℝ := fun
      | .inl (r, c) => (r.val : ℝ) + (c.val : ℝ)
      | .inr (.inl _) => 1 | .inr (.inr _) => 0
    RightBackward (coreLayerNorm (ρ := Fin 2) (κ := Fin 2) 1) (coreLayerNormBwd 1 w) w :=
  coreLayerNorm_rightBackward_pos 1 one_pos _

/-- Layer or group normalization without affine weights: `z = (x - mean) / std` per row. -/
noncomputable def layerNormNoWeight {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (x : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  lnNorm eps (fun c => x (p.1, c)) p.2

/-- Backward step for unweighted layer/group norm (`gamma = 1`, `beta = 0`, `x` gradient only). -/
noncomputable def layerNormNoWeightBwd {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (x : ρ × κ → ℝ) (g : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  let row := fun k => x (p.1, k)
  let stdInv := (lnStd eps row)⁻¹
  let z := fun k => (row k - lnMean row) * stdInv
  let gr := fun k => g (p.1, k)
  stdInv * (gr p.2 - lnMean gr - z p.2 * lnMean (fun k => gr k * z k))

/-- `layerNormNoWeightBwd` is the right backward step of `layerNormNoWeight` whenever
`0 < lnVar + eps` on every row (`Nonempty κ` excludes `norm_dim = 0`, where `LayerNormBackward`
panics on `x.len() / 0`). Setting `ρ = N × G`, `κ = K × S` (with `Nonempty G`) gives unweighted
`GroupNorm`. -/
theorem layerNormNoWeight_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (x : ρ × κ → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => x (r, c)) + eps) :
    RightBackward (layerNormNoWeight eps) (layerNormNoWeightBwd eps x) x := by
  intro g
  let emb : (ρ × κ → ℝ) →L[ℝ] ((ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) :=
    pi (Sum.elim (fun p => proj p) (Sum.elim (fun _ => 0) (fun _ => 0)))
  let c1 : (ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ :=
    Sum.elim (fun _ => 0) (Sum.elim (fun _ => 1) (fun _ => 0))
  have hcomp : (fun y => ∑ p, g p * layerNormCells eps (emb y + c1) p) =
      fun y => ∑ p, g p * layerNormNoWeight eps y p := by
    funext y; refine Finset.sum_congr rfl fun p _ => ?_
    simp [layerNormCells, layerNormNoWeight, emb, c1]
  have h0 := layerNormCells_rightBackward eps (emb x + c1) (by simpa [emb, c1] using h) g
  rw [← hcomp]; refine (h0.comp x (emb.hasFDerivAt.add_const c1)).congr_fderiv ?_
  ext v
  simp [asMap, Fintype.sum_sum_type, emb]
  refine Finset.sum_congr rfl fun ⟨r, c⟩ _ => congrArg (· * v (r, c)) ?_
  simp [layerNormCellsBwd, layerNormNoWeightBwd, c1, lnNorm, lnMean, div_eq_mul_inv]
  ring

/-- Corollary of `layerNormNoWeight_rightBackward` when `0 < eps` (since `lnVar ≥ 0`). -/
theorem layerNormNoWeight_rightBackward_pos {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (heps : 0 < eps) (x : ρ × κ → ℝ) :
    RightBackward (layerNormNoWeight eps) (layerNormNoWeightBwd eps x) x :=
  layerNormNoWeight_rightBackward eps x fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) heps

-- Concrete instantiation of `layerNormNoWeight_rightBackward` on 2×2 inputs with eps = 1.
example :
    let x : Fin 2 × Fin 2 → ℝ := fun (r, c) => (r.val : ℝ) + (c.val : ℝ)
    RightBackward (layerNormNoWeight (ρ := Fin 2) (κ := Fin 2) 1)
      (layerNormNoWeightBwd 1 x) x :=
  layerNormNoWeight_rightBackward_pos 1 one_pos _

/-- Collapses a double sum filtered by pair equality `(g', k') = (grp, k)` to the inner sum. -/
private lemma sum_ite_pair {G K S : Type*} [Fintype G] [Fintype K] [Fintype S]
    [DecidableEq G] [DecidableEq K] (grp : G) (k : K) (f : G → K → S → ℝ) :
    (∑ g', ∑ k', ∑ s, if (g', k') = (grp, k) then f g' k' s else 0) = ∑ s, f grp k s := by
  rw [Finset.sum_eq_single_of_mem grp (Finset.mem_univ _) fun g' _ hg' => by simp [hg'],
    Finset.sum_eq_single_of_mem k (Finset.mem_univ _) fun k' _ hk' => by simp [hk']]
  simp

/-- Affine `GroupNorm` on `(N × G) × (K × S)` with per-channel `gamma, beta : G × K → ℝ`. -/
noncomputable def groupNorm {N G K S : Type*} [Fintype K] [Fintype S] (eps : ℝ)
    (w : ((N × G) × (K × S)) ⊕ ((G × K) ⊕ (G × K)) → ℝ)
    (p : (N × G) × (K × S)) : ℝ :=
  lnNorm eps (fun ks => w (.inl (p.1, ks))) p.2 *
    w (.inr (.inl (p.1.2, p.2.1))) + w (.inr (.inr (p.1.2, p.2.1)))

/-- Backward step matching `GroupNormBackward` in `aprender-core/src/autograd/grad_fn.rs`,
with group means over `K × S` and per-channel parameter sums over `n : N` and `s : S`. -/
noncomputable def groupNormBwd {N G K S : Type*} [Fintype N] [Fintype K] [Fintype S] (eps : ℝ)
    (w : ((N × G) × (K × S)) ⊕ ((G × K) ⊕ (G × K)) → ℝ)
    (g : (N × G) × (K × S) → ℝ) :
    ((N × G) × (K × S)) ⊕ ((G × K) ⊕ (G × K)) → ℝ
  | .inl ((n, grp), (k, s)) =>
      let row : K × S → ℝ := fun ks => w (.inl ((n, grp), ks))
      let stdInv := (lnStd eps row)⁻¹
      let z := lnNorm eps row
      let g' : K × S → ℝ := fun ks => g ((n, grp), ks) * w (.inr (.inl (grp, ks.1)))
      stdInv * (g' (k, s) - lnMean g' - z (k, s) * lnMean (fun ks => g' ks * z ks))
  | .inr (.inl (grp, k)) =>
      ∑ n : N, ∑ s : S, g ((n, grp), (k, s)) *
        lnNorm eps (fun ks => w (.inl ((n, grp), ks))) (k, s)
  | .inr (.inr (grp, k)) => ∑ n : N, ∑ s : S, g ((n, grp), (k, s))

/-- `groupNormBwd` is the right backward step of `groupNorm` whenever `0 < lnVar + eps` on every
`(n, grp)` group (`Nonempty G`, `K`, `S` exclude `num_groups = 0`, which panics on `channels / 0`,
and `group_size = 0`, where `sum / 0.0 = NaN`). -/
theorem groupNorm_rightBackward {N G K S : Type*}
    [Fintype N] [Fintype G] [Fintype K] [Fintype S] [Nonempty G] [Nonempty K] [Nonempty S]
    (eps : ℝ) (w : ((N × G) × (K × S)) ⊕ ((G × K) ⊕ (G × K)) → ℝ)
    (h : ∀ ng : N × G, 0 < lnVar (fun ks => w (.inl (ng, ks))) + eps) :
    RightBackward (groupNorm eps) (groupNormBwd eps w) w := by
  classical
  let e : (N × G) × (K × S) → G × K := fun p => (p.1.2, p.2.1)
  have h0 := layerNormMapped_rightBackward eps id e w h
  have hbwd : layerNormMappedBwd eps id e w = groupNormBwd eps w := by
    funext g b; rcases b with ⟨⟨n, grp⟩, ⟨k, s⟩⟩ | ⟨grp, k⟩ | ⟨grp, k⟩
    · simp only [layerNormMappedBwd, layerNormCellsBwd, groupNormBwd, e, id_eq,
        Sum.map_inl, Sum.map_inr, Finset.sum_ite_eq', Finset.mem_univ, if_true,
        lnMean, div_eq_mul_inv]
      ring
    · simp only [layerNormMappedBwd, groupNormBwd, e, id_eq, Fintype.sum_prod_type]
      exact Finset.sum_congr rfl fun n _ => sum_ite_pair grp k _
    · simp only [layerNormMappedBwd, groupNormBwd, e, Fintype.sum_prod_type]
      exact Finset.sum_congr rfl fun n _ => sum_ite_pair grp k _
  rwa [hbwd] at h0

/-- Corollary of `groupNorm_rightBackward` when `0 < eps` (since `lnVar ≥ 0`). -/
theorem groupNorm_rightBackward_pos {N G K S : Type*}
    [Fintype N] [Fintype G] [Fintype K] [Fintype S] [Nonempty G] [Nonempty K] [Nonempty S]
    (eps : ℝ) (heps : 0 < eps) (w : ((N × G) × (K × S)) ⊕ ((G × K) ⊕ (G × K)) → ℝ) :
    RightBackward (groupNorm eps) (groupNormBwd eps w) w :=
  groupNorm_rightBackward eps w fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) heps

-- Concrete instantiation of `groupNorm_rightBackward` on N=2, G=2, K=2, S=2 with eps = 1.
example :
    let w : ((Fin 2 × Fin 2) × (Fin 2 × Fin 2)) ⊕ ((Fin 2 × Fin 2) ⊕ (Fin 2 × Fin 2)) → ℝ :=
      fun | .inl ((n, _), (k, s)) => (n.val : ℝ) + (k.val : ℝ) + (s.val : ℝ)
          | .inr (.inl _) => 1 | .inr (.inr _) => 0
    RightBackward (groupNorm (N := Fin 2) (G := Fin 2) (K := Fin 2) (S := Fin 2) 1)
      (groupNormBwd 1 w) w :=
  groupNorm_rightBackward_pos 1 one_pos _

/-- Uniqueness of a right backward step at a point on every incoming gradient and coordinate. -/
private lemma rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd₁ bwd₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h1 : RightBackward F bwd₁ x) (h2 : RightBackward F bwd₂ x) (g : κ → ℝ) (i : ι) :
    bwd₁ g i = bwd₂ g i := by
  classical
  have h := congr_arg (fun L : (ι → ℝ) →L[ℝ] ℝ => L (Pi.single i 1)) ((h1 g).unique (h2 g))
  simp only [asMap, ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul] at h
  simp_rw [Pi.single_apply] at h; simpa using h

/-- Recording no backward step (`0`) is wrong for unweighted layer/group norm. -/
theorem layerNormNoWeight_zeroBwd_not_rightBackward :
    ¬ RightBackward (layerNormNoWeight (ρ := Fin 1) (κ := Fin 2) 1) (fun _ _ => 0)
      (0 : Fin 1 × Fin 2 → ℝ) := by
  intro hzero
  have hgood := layerNormNoWeight_rightBackward_pos (ρ := Fin 1) (κ := Fin 2) 1 one_pos 0
  have heq := rightBackward_unique hgood hzero
    (fun p => if p.2 = 0 then (1 : ℝ) else 0) (0, 0)
  simp [layerNormNoWeightBwd, lnStd, lnVar, lnMean] at heq
  norm_num at heq

end ProvableContracts.Autograd
