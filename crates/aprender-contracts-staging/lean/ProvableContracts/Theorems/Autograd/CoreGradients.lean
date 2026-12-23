import ProvableContracts.Defs.Autograd
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Real.Sqrt

/-! Core gradient & optimizer contracts over exact real numbers (`aprender-core` uses `f32`). -/

namespace ProvableContracts.Autograd
open Real Finset Filter

/-- Leaf-weight events (`autograd/graph.rs`). The user's own copy never gets `accumulate_grad`,
so a forward pass is `register none`. -/
inductive graphEvent (G : Type*) where
  | register (own : Option G)
  | backward (g : G)
  | zeroGrad
  | clearGraph

section Graph
variable {G : Type*}

def graphStep [AddZeroClass G] (s : Option (Option G)) : graphEvent G → Option (Option G)
  | .register (some g) => some (some g)
  | .register none => some (s.getD none)
  | .backward g => s.map fun old => some (old.getD 0 + g)
  | .zeroGrad => s.map fun _ => none
  | .clearGraph => none

def graphGrad (s : Option (Option G)) : Option G := s.getD none

def graphSum [AddCommMonoid G] : List (graphEvent G) → G
  | [] => 0
  | .backward g :: es => g + graphSum es
  | _ :: es => graphSum es

def graphAccumOnly (l : List (graphEvent G)) := ∀ e ∈ l, e = .register none ∨ ∃ g, e = .backward g

def graphStepOld [AddZeroClass G] (s : Option (Option G)) : graphEvent G → Option (Option G)
  | .register own => some own
  | e => graphStep s e

/-- `autograd/graph.rs` (`register_tensor`, `backward`): from `some g0`, forwards (`register none`)
and backwards add `graphSum l` to `g0`, staying `some` once `g0` was `some` or a backward ran. -/
theorem graphAccum_grad [AddCommMonoid G] (g0 : Option G) (l : List (graphEvent G))
    (h : graphAccumOnly l) :
    (graphGrad (l.foldl graphStep (some g0))).getD 0 = g0.getD 0 + graphSum l ∧
    (g0.isSome ∨ (∃ g, .backward g ∈ l) →
      graphGrad (l.foldl graphStep (some g0)) = some (g0.getD 0 + graphSum l)) := by
  induction l generalizing g0 with
  | nil =>
    refine ⟨by simp [graphGrad, graphSum], fun hs => ?_⟩
    cases g0 with
    | none => simp at hs
    | some _ => simp [graphGrad, graphSum]
  | cons e l ih =>
    have ht : graphAccumOnly l := fun x hx => h x (List.mem_cons.mpr (Or.inr hx))
    rcases h e (List.mem_cons.mpr (Or.inl rfl)) with rfl | ⟨g, rfl⟩
    · exact (ih g0 ht).imp_right fun h2 hs =>
        h2 (hs.imp_right fun ⟨g, hm⟩ => ⟨g, (List.mem_cons.mp hm).resolve_left (by simp)⟩)
    · rw [List.foldl_cons, graphSum, ← add_assoc]
      exact (ih (some (g0.getD 0 + g)) ht).imp_right fun h2 _ => h2 (Or.inl rfl)

example : (graphGrad ([.register none, .backward (2 : ℝ)].foldl graphStep (some (some 1)))).getD 0
    = (some (1 : ℝ)).getD 0 + graphSum [.register none, .backward 2] :=
  (graphAccum_grad (some (1 : ℝ)) _ (by simp [graphAccumOnly])).1

/-- `autograd/graph.rs` (`register_tensor`, `backward`): `some none` + ≥ 1 bwd gives `graphSum`. -/
theorem graphAccum_from_none [AddCommMonoid G] (l : List (graphEvent G)) (h : graphAccumOnly l)
    (hb : ∃ g, .backward g ∈ l) : graphGrad (l.foldl graphStep (some none)) = some (graphSum l) :=
  by simpa using (graphAccum_grad (none : Option G) l h).2 (Or.inr hb)

example : graphGrad ([.register none, .backward (fun _ : Fin 2 => (2 : ℝ))].foldl graphStep
    (some none)) = some (graphSum [.register none, .backward (fun _ : Fin 2 => (2 : ℝ))]) :=
  graphAccum_from_none _ (by simp [graphAccumOnly]) ⟨fun _ => 2, by simp⟩

/-- `autograd/graph.rs` (`clear_grad`, `clear`) & `autograd/mod.rs`: clears `get_grad` to `none`. -/
theorem graphClear_clears [AddZeroClass G] (s : Option (Option G)) (h : List (graphEvent G)) :
    graphGrad ((h ++ [graphEvent.zeroGrad]).foldl graphStep s) = none ∧
    graphGrad ((h ++ [graphEvent.clearGraph]).foldl graphStep s) = none :=
  ⟨by rw [List.foldl_append]; cases h.foldl graphStep s <;> rfl, by rw [List.foldl_append]; rfl⟩

/-- `autograd/graph.rs` (`clear_grad`): after a registered history, `zeroGrad` sums only `l`. -/
theorem graphZeroGrad_resets [AddCommMonoid G] (s : Option (Option G)) (h0 l : List (graphEvent G))
    (hreg : (h0.foldl graphStep s).isSome) (h : graphAccumOnly l) :
    (graphGrad ((h0 ++ .zeroGrad :: l).foldl graphStep s)).getD 0 = graphSum l ∧
    ((∃ g, .backward g ∈ l) →
      graphGrad ((h0 ++ .zeroGrad :: l).foldl graphStep s) = some (graphSum l)) := by
  rw [List.foldl_append]; cases hst : h0.foldl graphStep s with
  | none => rw [hst] at hreg; cases hreg
  | some _ => simpa using graphAccum_grad (none : Option G) l h

example : (graphGrad (([graphEvent.register none, graphEvent.backward (3 : ℝ)] ++
    [graphEvent.zeroGrad, graphEvent.backward (4 : ℝ)]).foldl graphStep none)).getD 0 =
    graphSum [.backward 4] := (graphZeroGrad_resets none _ _ rfl (by simp [graphAccumOnly])).1

/-- `autograd/graph.rs` (old vs new `register_tensor`): `[fwd, bwd 2, fwd, bwd 5]` (+ `fwd`). -/
theorem graphOld_vs_new :
    (graphGrad (([.register none, .backward 2, .register none, .backward 5] :
        List (graphEvent ℝ)).foldl graphStepOld none) = some 5 ∧
      graphGrad (([.register none, .backward 2, .register none, .backward 5] :
        List (graphEvent ℝ)).foldl graphStep none) = some 7) ∧
    (graphGrad (([.register none, .backward 2, .register none, .backward 5, .register none] :
        List (graphEvent ℝ)).foldl graphStepOld none) = none ∧
      graphGrad (([.register none, .backward 2, .register none, .backward 5, .register none] :
        List (graphEvent ℝ)).foldl graphStep none) = some 7) := by
  refine ⟨⟨by change some ((0 : ℝ) + 5) = some 5; norm_num, ?_⟩, ⟨rfl, ?_⟩⟩ <;>
    (change some ((0 : ℝ) + 2 + 5) = some 7; norm_num)

/-- `autograd/graph.rs` (old `register_tensor`): any history + `fwd` + `bwd g` reads `some g`. -/
theorem graphOld_overwrites [AddZeroClass G] (s : Option (Option G))
    (h : List (graphEvent G)) (g : G) :
    graphGrad ((h ++ [graphEvent.register none, graphEvent.backward g]).foldl graphStepOld s) =
      some g := by rw [List.foldl_append]; exact congrArg some (zero_add g)
end Graph

section Masked
variable {ι : Type*} [Fintype ι] (x : ι → ℝ) (free : ι → Prop) [DecidablePred free] (m : ℝ)

noncomputable def maskedWeight (i : ι) := if free i then exp (x i - m) else 0

noncomputable def maskedSoftmax (k : ι) := maskedWeight x free m k / ∑ j, maskedWeight x free m j

noncomputable def maskedStandIn (s : ℝ) (i : ι) :=
  exp (if free i then x i else s) / ∑ j, exp (if free j then x j else s)

noncomputable def maskedSoftmax1d (δ : ℝ) (i : ι) :=
  if free i then exp (x i - m) / ∑ j, (if free j then exp (x j - m) else δ) else 0

private lemma maskedSum_subtype (f : ι → ℝ) :
    (∑ j : ι, if free j then f j else 0) = ∑ j : {j // free j}, f j.1 := by
  rw [← sum_filter, ← Finset.sum_subtype]; intro; simp

/-- `nn/functional.rs` (`finite_masks`, `softmax`), one row: masked `0`, free softmax, sum `1`.
Weight `0` at masked = float underflow of `exp(f32::MIN - max)`; no free: debug refuses. -/
theorem maskedSoftmax_spec (hfree : ∃ i, free i) :
    (∀ i, ¬ free i → maskedSoftmax x free m i = 0) ∧
    (∀ i, free i → maskedSoftmax x free m i = exp (x i) / ∑ j : {j // free j}, exp (x j.1)) ∧
    ∑ i, maskedSoftmax x free m i = 1 := by
  refine ⟨fun i hi => by simp only [maskedSoftmax, maskedWeight, if_neg hi, zero_div], ?_, ?_⟩
  · intro i hi; simp only [maskedSoftmax, maskedWeight, if_pos hi]; rw [maskedSum_subtype]
    simp_rw [sub_eq_add_neg, exp_add]; rw [← sum_mul]
    exact mul_div_mul_right _ _ (ne_of_gt (exp_pos (-m)))
  · rcases hfree with ⟨i0, hi0⟩; simp only [maskedSoftmax]; rw [← sum_div]; apply div_self
    apply ne_of_gt; simp only [maskedWeight]; rw [maskedSum_subtype]
    exact sum_pos (fun _ _ => exp_pos _) ⟨⟨i0, hi0⟩, mem_univ _⟩

example : ∑ i : Fin 2, maskedSoftmax (fun j : Fin 2 => (j : ℝ)) (· = 0) 1 i = 1 :=
  (maskedSoftmax_spec _ (· = 0) 1 ⟨0, rfl⟩).2.2

/-- `nn/functional.rs` (`finite_masks`, `softmax`): finite stand-in `s` keeps masked entries > 0. -/
theorem maskedStandIn_pos (s : ℝ) (i : ι) (hi : ¬ free i) : 0 < maskedStandIn x free s i := by
  simp only [maskedStandIn, if_neg hi]
  exact div_pos (exp_pos s) (sum_pos (fun j _ => exp_pos _) ⟨i, mem_univ i⟩)

example : 0 < maskedStandIn (fun j : Fin 2 => (j : ℝ)) (· = 0) (-100) 1 :=
  maskedStandIn_pos _ (· = 0) (-100) 1 (by decide)

/-- `nn/functional.rs` (`finite_masks`, `softmax`): stand-in softmax tends to `maskedSoftmax`. -/
theorem maskedStandIn_tendsto (hfree : ∃ j, free j) (i : ι) :
    Tendsto (fun s => maskedStandIn x free s i) atBot (nhds (maskedSoftmax x free m i)) := by
  have ht : ∀ j : ι, Tendsto (fun s => exp (if free j then x j else s)) atBot
      (nhds (maskedWeight x free 0 j)) := fun j =>
    if hj : free j then by simp only [maskedWeight, if_pos hj, sub_zero]; exact tendsto_const_nhds
    else by simp only [maskedWeight, if_neg hj]; exact tendsto_exp_atBot
  let hm := maskedSoftmax_spec x free m hfree; let h0 := maskedSoftmax_spec x free 0 hfree
  rw [show maskedSoftmax x free m i = maskedSoftmax x free 0 i from
    if hi : free i then by rw [hm.2.1 i hi, h0.2.1 i hi] else by rw [hm.1 i hi, h0.1 i hi]]
  exact (ht i).div (tendsto_finset_sum univ fun j _ => ht j)
    (fun hz => by have := h0.2.2; simp [maskedSoftmax, hz] at this)

example : Tendsto (fun s => maskedStandIn (fun j : Fin 2 => (j : ℝ)) (· = 0) s 0) atBot
    (nhds (maskedSoftmax (fun j : Fin 2 => (j : ℝ)) (· = 0) 1 0)) :=
  maskedStandIn_tendsto _ (· = 0) 1 ⟨0, rfl⟩ 0

/-- `nn/functional.rs::softmax_1d`: for `δ ≥ 0`, masked is `0`, free formula holds, sum `≤ 1`. -/
theorem maskedSoftmax1d_spec (δ : ℝ) (hδ : 0 ≤ δ) :
    (∀ i, ¬ free i → maskedSoftmax1d x free m δ i = 0) ∧
    (∀ i, free i → maskedSoftmax1d x free m δ i = exp (x i - m) /
      ((∑ j : {j // free j}, exp (x j.1 - m)) + ((univ.filter (¬ free ·)).card : ℝ) * δ)) ∧
    ∑ i, maskedSoftmax1d x free m δ i ≤ 1 := by
  refine ⟨fun i hi => by simp only [maskedSoftmax1d, if_neg hi], fun i hi => ?_, ?_⟩
  · simp only [maskedSoftmax1d, if_pos hi]; congr 1
    rw [show (∑ j : ι, if free j then exp (x j - m) else δ) =
      (∑ j : ι, if free j then exp (x j - m) else 0) + ∑ j : ι, if ¬ free j then δ else 0 from by
        rw [← sum_add_distrib]; exact sum_congr rfl fun j _ => by by_cases h : free j <;> simp [h],
      maskedSum_subtype, ← sum_filter, sum_const, nsmul_eq_mul]
  · set w : ι → ℝ := fun j => if free j then exp (x j - m) else δ
    have hw : ∀ j ∈ (univ : Finset ι), 0 ≤ w j := fun j _ =>
      if hj : free j then by simp only [w, if_pos hj]; exact le_of_lt (exp_pos _)
      else by simp only [w, if_neg hj]; exact hδ
    have hle : ∑ i, maskedSoftmax1d x free m δ i ≤ (∑ j, w j) / ∑ j, w j := by
      rw [sum_div]; exact sum_le_sum fun i hi' =>
        if hi : free i then by simp only [maskedSoftmax1d, w, if_pos hi, le_refl]
        else by rw [maskedSoftmax1d, if_neg hi]; exact div_nonneg (hw i hi') (sum_nonneg hw)
    exact (eq_or_ne (∑ j, w j) 0).elim (fun hZ => by rw [hZ, div_zero] at hle; linarith)
      (fun hZ => by rwa [div_self hZ] at hle)

example : ∑ i : Fin 2, maskedSoftmax1d (fun j : Fin 2 => (j : ℝ)) (· = 0) 1 (1 / 4) i ≤ 1 :=
  (maskedSoftmax1d_spec _ (· = 0) 1 (1 / 4) (by norm_num)).2.2

/-- `nn/functional.rs::softmax_1d`: at `δ = 0`, `softmax_1d` equals `maskedSoftmax`. -/
theorem maskedSoftmax1d_zero (i : ι) : maskedSoftmax1d x free m 0 i = maskedSoftmax x free m i :=
  if h : free i then by simp only [maskedSoftmax1d, maskedSoftmax, maskedWeight, if_pos h]
  else by simp only [maskedSoftmax1d, maskedSoftmax, maskedWeight, if_neg h, zero_div]
end Masked

noncomputable def sampleF {ι : Type*} (eps : ι → ℝ) (y : ι ⊕ ι → ℝ) (i : ι) : ℝ :=
  y (Sum.inl i) + exp (y (Sum.inr i) * (1 / 2)) * eps i

noncomputable def sampleBwd {ι : Type*} (eps : ι → ℝ) (x : ι ⊕ ι → ℝ) (g : ι → ℝ) : ι ⊕ ι → ℝ
  | Sum.inl i => g i
  | Sum.inr i => let gStd := g i * eps i; (gStd * exp (x (Sum.inr i) * (1 / 2))) * (1 / 2)

/-- `nn/vae.rs::reparameterize`, `nn/vae_conditional.rs` (`exp_half`, `add_mul`),
`autograd/ops/mod.rs`, `autograd/grad_fn.rs`: tape-computed `sampleBwd` is `RightBackward`. -/
theorem sample_rightBackward {ι : Type*} [Fintype ι] (eps : ι → ℝ) (x : ι ⊕ ι → ℝ) :
    RightBackward (sampleF eps) (sampleBwd eps x) x := fun g => by
  let d (j : ι ⊕ ι) := hasFDerivAt_apply (𝕜 := ℝ) j x
  have hsum := HasFDerivAt.fun_sum (u := (univ : Finset ι)) fun i _ =>
    ((d (.inl i)).fun_add (((d (.inr i)).mul_const (1 / 2)).exp.mul_const (eps i))).const_mul (g i)
  dsimp only [sampleF]; convert hsum using 1
  ext v; simp [asMap, sampleBwd]; rw [← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring

/-- `nn/vae_conditional.rs` (pre-fix `exp_half`, `add_mul`): zero gradient fails `RightBackward`. -/
theorem sample_old_zero_wrong : ¬ RightBackward (sampleF (fun _ : Fin 1 => (1 : ℝ))) (fun _ => 0)
    (fun _ : Fin 1 ⊕ Fin 1 => (0 : ℝ)) := fun h => by
  have hv := congrArg (fun L => L (fun a => if a = Sum.inl 0 then (1 : ℝ) else 0))
    ((sample_rightBackward _ _ (fun _ => 1)).unique (h (fun _ => 1)))
  simp [asMap, sampleBwd] at hv

def oneHotF {β ι κ : Type*} [DecidableEq κ] (label : κ) (y : β × ι → ℝ) : β × (ι ⊕ κ) → ℝ
  | (b, Sum.inl i) => y (b, i)
  | (_, Sum.inr c) => if c = label then 1 else 0

def oneHotBwd {β ι κ : Type*} (g : β × (ι ⊕ κ) → ℝ) (p : β × ι) : ℝ := g (p.1, Sum.inl p.2)

/-- `nn/vae_conditional.rs` (`ConcatOneHotBackward`, `concat_one_hot`): slicing the feature part
is `RightBackward`. Rust omits `class_label < num_classes`; `label : κ` assumes it. -/
theorem oneHot_rightBackward {β ι κ : Type*} [Fintype β] [Fintype ι] [Fintype κ] [DecidableEq κ]
    (label : κ) (x : β × ι → ℝ) : RightBackward (oneHotF label) oneHotBwd x := fun g => by
  rw [show (fun y => ∑ p, g p * oneHotF label y p) = fun y =>
    asMap (oneHotBwd g) y + ∑ b, g (b, Sum.inr label) from
    funext fun y => by simp [asMap, Fintype.sum_prod_type, oneHotF, oneHotBwd, sum_add_distrib]]
  exact (asMap (oneHotBwd g)).hasFDerivAt.add_const _

/-- `nn/vae_conditional.rs` (pre-fix `concat_one_hot`): zero backward fails `RightBackward`. -/
theorem oneHot_old_zero_wrong :
    ¬ RightBackward (oneHotF (0 : Fin 1) : (Fin 1 × Fin 1 → ℝ) → Fin 1 × (Fin 1 ⊕ Fin 1) → ℝ)
      (fun _ => 0) (fun _ => 0) := fun h => by
  have hv := congrArg (fun L => L (fun _ => (1 : ℝ)))
    ((oneHot_rightBackward (β := Fin 1) (ι := Fin 1) (0 : Fin 1) _ (fun _ => 1)).unique (h _))
  simp [asMap, oneHotBwd] at hv

section Optim
variable {S P W : Type*} (f : S → P → W → S × P)

def lazyRun (s0 : S) (st : Option S × P) (gs : List (Option W)) :=
  gs.foldl (fun st og => og.elim st fun g => let r := f (st.1.getD s0) st.2 g; (some r.1, r.2)) st

def lazyEagerRun (st : S × P) (gs : List (Option W)) :=
  gs.foldl (fun st og => og.elim st fun g => f st.1 st.2 g) st

/-- Shape of `update_param` (`nn/optim`), any update `f`: state made lazily as `s0` = eager `s0`. -/
theorem lazy_eq_eager (s0 : S) (p : P) (gs : List (Option W)) :
    (lazyRun f s0 (none, p) gs).2 = (lazyEagerRun f (s0, p) gs).2 ∧
    (lazyRun f s0 (none, p) gs).1.getD s0 = (lazyEagerRun f (s0, p) gs).1 :=
  let rec go : ∀ gs os q, (lazyRun f s0 (os, q) gs).2 = (lazyEagerRun f (os.getD s0, q) gs).2 ∧
      (lazyRun f s0 (os, q) gs).1.getD s0 = (lazyEagerRun f (os.getD s0, q) gs).1
    | [], _, _ => ⟨rfl, rfl⟩
    | none :: gs, os, q => go gs os q
    | some g :: gs, os, q => go gs (some (f (os.getD s0) q g).1) (f (os.getD s0) q g).2
  go gs none p
end Optim

noncomputable def sgdUpdate {ι : Type*} (wd μ lr : ℝ) (nesterov : Bool) (v p g : ι → ℝ) :
    (ι → ℝ) × (ι → ℝ) := open Classical in
  let g' (i : ι) := g i + wd * p i; let v' (i : ι) := μ * v i + g' i;
  if μ ≠ 0 then (v', fun i => p i - lr * (if nesterov then μ * v' i + g' i else v' i))
  else (v, fun i => p i - lr * g' i)

/-- `nn/optim/mod.rs` (`SGD::update_param`, `step_with_params`): lazy velocity equals eager `0`. -/
theorem sgd_lazy_eq_eager {ι : Type*} (wd μ lr : ℝ) (nesterov : Bool) (p : ι → ℝ)
    (gs : List (Option (ι → ℝ))) :
    (lazyRun (sgdUpdate wd μ lr nesterov) 0 (none, p) gs).2 =
      (lazyEagerRun (sgdUpdate wd μ lr nesterov) (0, p) gs).2 ∧
    (lazyRun (sgdUpdate wd μ lr nesterov) 0 (none, p) gs).1.getD 0 =
      (lazyEagerRun (sgdUpdate wd μ lr nesterov) (0, p) gs).1 :=
  lazy_eq_eager _ 0 p gs

section Adam
variable {ι : Type*} (wd β₁ β₂ ε lr : ℝ)

noncomputable def adamUpdate (t : ℕ) (mv : (ι → ℝ) × (ι → ℝ)) (p g : ι → ℝ) :
    ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ) :=
  let g' (i : ι) := g i + wd * p i; let m' (i : ι) := β₁ * mv.1 i + (1 - β₁) * g' i;
  let v' (i : ι) := β₂ * mv.2 i + (1 - β₂) * g' i * g' i
  ((m', v'), fun i => p i - lr * (m' i / (1 - β₁ ^ t)) / (sqrt (v' i / (1 - β₂ ^ t)) + ε))

noncomputable def adamRunLazy (st : ℕ × Option ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ))
    (gs : List (Option (ι → ℝ))) := gs.foldl (fun st og => og.elim (st.1 + 1, st.2) fun g =>
  let r := adamUpdate wd β₁ β₂ ε lr (st.1 + 1) (st.2.1.getD (0, 0)) st.2.2 g;
  (st.1 + 1, some r.1, r.2)) st

noncomputable def adamRunEager (st : ℕ × ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ))
    (gs : List (Option (ι → ℝ))) := gs.foldl (fun st og => og.elim (st.1 + 1, st.2) fun g =>
  let r := adamUpdate wd β₁ β₂ ε lr (st.1 + 1) st.2.1 st.2.2 g; (st.1 + 1, r.1, r.2)) st

/-- `nn/optim/mod.rs` (`Adam::update_param`, `step_with_params`): lazy `(m,v)` equals eager `0`. -/
theorem adam_lazy_eq_eager (t0 : ℕ) (p : ι → ℝ) (gs : List (Option (ι → ℝ))) :
    (adamRunLazy wd β₁ β₂ ε lr (t0, none, p) gs).1 =
      (adamRunEager wd β₁ β₂ ε lr (t0, (0, 0), p) gs).1 ∧
    (adamRunLazy wd β₁ β₂ ε lr (t0, none, p) gs).2.2 =
      (adamRunEager wd β₁ β₂ ε lr (t0, (0, 0), p) gs).2.2 ∧
    (adamRunLazy wd β₁ β₂ ε lr (t0, none, p) gs).2.1.getD (0, 0) =
      (adamRunEager wd β₁ β₂ ε lr (t0, (0, 0), p) gs).2.1 :=
  let rec go : ∀ gs t os q, let rL := adamRunLazy wd β₁ β₂ ε lr (t, os, q) gs;
      let rE := adamRunEager wd β₁ β₂ ε lr (t, os.getD (0, 0), q) gs;
      rL.1 = rE.1 ∧ rL.2.2 = rE.2.2 ∧ rL.2.1.getD (0, 0) = rE.2.1
    | [], _, _, _ => ⟨rfl, rfl, rfl⟩
    | none :: gs, t, os, q => go gs (t + 1) os q
    | some g :: gs, t, os, q =>
      let r := adamUpdate wd β₁ β₂ ε lr (t + 1) (os.getD (0, 0)) q g
      go gs (t + 1) (some r.1) r.2
  go gs t0 none p
end Adam

/-- `nn/optim/mod.rs::Adam::update_param`: first-step move from zero `(m, v)` at shared step `t`. -/
theorem adam_first_update {ι : Type*} (β₁ β₂ ε lr : ℝ) (t : ℕ) (p g : ι → ℝ) (i : ι) :
    p i - (adamUpdate 0 β₁ β₂ ε lr t (0, 0) p g).2 i =
      lr * ((1 - β₁) * g i / (1 - β₁ ^ t)) / (sqrt ((1 - β₂) * g i ^ 2 / (1 - β₂ ^ t)) + ε) := by
  simp only [adamUpdate, Pi.zero_apply]; rw [sub_sub_cancel,
    show β₁ * 0 + (1 - β₁) * (g i + 0 * p i) = (1 - β₁) * g i by ring,
    show β₂ * 0 + (1 - β₂) * (g i + 0 * p i) * (g i + 0 * p i) = (1 - β₂) * g i ^ 2 by ring]

/-- `nn/optim/mod.rs` (`Adam::step_with_params`): shared `t = 2` differs from per-weight `t = 1`. -/
theorem adam_shared_t_differs :
    (adamRunLazy 0 0 (1 / 2) 0 1 (0, none, (0 : Fin 1 → ℝ)) [none, some (fun _ => 1)]).2.2 0 ≠
      (adamRunLazy 0 0 (1 / 2) 0 1 (0, none, (0 : Fin 1 → ℝ)) [some (fun _ => 1)]).2.2 0 := by
  intro h; let u t := (adamUpdate (ι := Fin 1) 0 0 (1 / 2) 0 1 t (0, 0) 0 (fun _ => 1)).2 0
  have h2 := adam_first_update (ι := Fin 1) 0 (1 / 2) 0 1 2 0 (fun _ => 1) 0
  change u 2 = u 1 at h; dsimp only [u] at h
  rw [h, adam_first_update (ι := Fin 1) 0 (1 / 2) 0 1 1 0 (fun _ => 1) 0,
    show (1 - 1 / 2 : ℝ) * 1 ^ 2 / (1 - (1 / 2) ^ 2) = 2 / 3 by norm_num,
    show (1 - 1 / 2 : ℝ) * 1 ^ 2 / (1 - (1 / 2) ^ 1) = 1 by norm_num] at h2
  simp only [pow_one, sq, mul_zero, sub_zero, mul_one, div_one, sqrt_one, add_zero] at h2
  have h3 := congrArg (· * sqrt (2 / 3)) h2; dsimp only at h3
  rw [one_mul, div_mul_cancel₀ _ (ne_of_gt (sqrt_pos.mpr (by norm_num))),
    sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)] at h3; norm_num at h3

end ProvableContracts.Autograd
