import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# The dropout layer

Models `aprender::nn::Dropout` (`crates/aprender-core/src/nn/dropout/mod.rs`): `new` and
`with_seed`, which refuse a probability outside `[0, 1)`, `train`, `eval` and `forward`.

`forward` returns a copy of the input in eval mode and when `p == 0.0`. Otherwise it draws one
number per element with `rng.random::<f32>()`, builds a mask that is `0` where the draw is below
`p` and `1 / (1 - p)` elsewhere, gives the mask the shape of the input, and multiplies.

`eval_forward_identity` and `forward_keeps_shape` hold for any number type with any operations, so
rounding plays no role in them. The expectation is over the reals, with draws that are uniform on `[0, 1)` and
independent.
-/

namespace ProvableContracts.Training.DropoutLayer

open MeasureTheory

/-- The parts of `Tensor` that dropout reads: the flat values and the shape. -/
structure Tensor (α : Type*) where
  data : List α
  shape : List ℕ

/-- `Dropout` without its random generator, whose numbers are an argument of `forward`. -/
structure Layer (α : Type*) where
  p : α
  training : Bool

section Code

variable {α : Type*} [Zero α] [One α] [Sub α] [Div α] [Mul α] [LT α] [DecidableLT α]
  [DecidableEq α]

/-- `Dropout::new` and `with_seed`. `none` is the panic of `assert!((0.0..1.0).contains(&p))`. -/
def new [LE α] [DecidableLE α] (p : α) : Option (Layer α) :=
  if 0 ≤ p ∧ p < 1 then some { p := p, training := true } else none

/-- `Module::train` -/
def Layer.train (l : Layer α) : Layer α := { l with training := true }

/-- `Module::eval` -/
def Layer.eval (l : Layer α) : Layer α := { l with training := false }

/-- `Tensor::mul`: elementwise, with the shape of the left side. -/
def Tensor.mul (x y : Tensor α) : Tensor α :=
  { data := List.zipWith (· * ·) x.data y.data, shape := x.shape }

/-- The mask of `forward`, `u i` being the draw for element `i`. -/
def mask (p : α) (x : Tensor α) (u : Fin x.data.length → α) : Tensor α :=
  { data := List.ofFn fun i => if u i < p then 0 else 1 / (1 - p), shape := x.shape }

/-- `Dropout::forward` -/
def forward (l : Layer α) (x : Tensor α) (u : Fin x.data.length → α) : Tensor α :=
  if !l.training ∨ l.p = 0 then x else x.mul (mask l.p x u)

-- Status: proved
/-- **Eval mode returns the input**, values and shape, whatever `p` is and whatever the generator
would give. -/
theorem eval_forward_identity (l : Layer α) (x : Tensor α) (u : Fin x.data.length → α) :
    forward l.eval x u = x := by
  simp [forward, Layer.eval]

-- Status: proved
/-- **Both modes keep the shape** and the number of values. -/
theorem forward_keeps_shape (l : Layer α) (x : Tensor α) (u : Fin x.data.length → α) :
    ((forward l.eval x u).shape = x.shape ∧
        (forward l.eval x u).data.length = x.data.length) ∧
      ((forward l.train x u).shape = x.shape ∧
        (forward l.train x u).data.length = x.data.length) := by
  refine ⟨by simp [eval_forward_identity], ?_⟩
  unfold forward
  split <;> simp [Tensor.mul, mask]

end Code

/-- One draw: uniform on `[0, 1)`. -/
noncomputable def draw : Measure ℝ := volume.restrict (Set.Ico 0 1)

instance : IsProbabilityMeasure draw := ⟨by simp [draw]⟩

/-- Element `i` of a training pass with `p ≠ 0`. -/
theorem train_element {p : ℝ} (hp : p ≠ 0) (x : Tensor ℝ) (u : Fin x.data.length → ℝ)
    (i : Fin x.data.length) :
    (forward ⟨p, true⟩ x u).data[(i : ℕ)]?.getD 0 =
      x.data[i] * if u i < p then 0 else 1 / (1 - p) := by
  simp [forward, hp, Tensor.mul, mask]

/-- The mean of one mask value is 1. -/
theorem mask_mean {p : ℝ} (h0 : 0 ≤ p) (h1 : p < 1) :
    ∫ t, (if t < p then 0 else 1 / (1 - p)) ∂draw = 1 := by
  have hf : (fun t : ℝ => if t < p then (0 : ℝ) else 1 / (1 - p)) =
      (Set.Ici p).indicator fun _ => 1 / (1 - p) := by
    funext t
    by_cases h : t < p
    · simp [h]
    · simp [h, not_lt.mp h]
  have hs : Set.Ici p ∩ Set.Ico (0 : ℝ) 1 = Set.Ico p 1 := by
    ext t
    simp only [Set.mem_inter_iff, Set.mem_Ici, Set.mem_Ico]
    constructor
    · rintro ⟨h, _, h'⟩; exact ⟨h, h'⟩
    · rintro ⟨h, h'⟩; exact ⟨h, h0.trans h, h'⟩
  have hd : (1 - p) ≠ 0 := by linarith
  rw [hf, integral_indicator measurableSet_Ici, setIntegral_const, draw, measureReal_def,
    Measure.restrict_apply measurableSet_Ici, hs, Real.volume_Ico,
    ENNReal.toReal_ofReal (by linarith), smul_eq_mul, mul_one_div, div_self hd]

-- Status: proved
/-- **Train mode is unbiased.** For every layer that `new` returns and every input, the mean of
output element `i` over independent uniform draws is input element `i`. -/
theorem train_forward_unbiased {p : ℝ} {l : Layer ℝ} (hl : new p = some l) (x : Tensor ℝ)
    (i : Fin x.data.length) :
    ∫ u, (forward l.train x u).data[(i : ℕ)]?.getD 0 ∂(Measure.pi fun _ => draw) = x.data[i] := by
  unfold new at hl
  split at hl
  case isFalse => cases hl
  case isTrue h =>
    obtain ⟨h0, h1⟩ := h
    cases hl
    by_cases hp : p = 0
    · subst hp
      simp [forward, Layer.train]
    · simp only [Layer.train, train_element hp]
      rw [integral_const_mul]
      have hmap := (measurePreserving_eval (fun _ : Fin x.data.length => draw) i).map_eq
      have := integral_map (μ := Measure.pi fun _ : Fin x.data.length => draw)
        (φ := Function.eval i) (f := fun t : ℝ => if t < p then (0 : ℝ) else 1 / (1 - p))
        (measurable_pi_apply i).aemeasurable
        (Measurable.ite measurableSet_Iio measurable_const measurable_const).aestronglyMeasurable
      rw [hmap, mask_mean h0 h1] at this
      simp only [Function.eval] at this
      rw [← this, mul_one]

-- Status: proved
/-- **Only `p` in `[0, 1)` makes a layer.** `new` accepts exactly these values, the layer keeps the
value in both modes, and the divisor `1 - p` of the scale is then positive. `p = 1`, where the
divisor is zero, is refused. -/
theorem layer_probability_in_range :
    (∀ p : ℝ, (new p).isSome ↔ 0 ≤ p ∧ p < 1) ∧
      (∀ (p : ℝ) (l : Layer ℝ), new p = some l →
        l.train.p = p ∧ l.eval.p = p ∧ 0 ≤ p ∧ p < 1 ∧ 0 < 1 - p) ∧
      new (1 : ℝ) = none ∧ (1 : ℝ) - 1 = 0 := by
  refine ⟨fun p => ?_, fun p l h => ?_, by simp [new], sub_self 1⟩
  · unfold new
    split <;> simp_all
  · unfold new at h
    split at h
    case isFalse => cases h
    case isTrue hr =>
      cases h
      exact ⟨rfl, rfl, hr.1, hr.2, by linarith [hr.2]⟩

end ProvableContracts.Training.DropoutLayer
