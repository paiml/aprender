import ProvableContracts.Theorems.Autograd.ConvIndexSum
import Mathlib.Algebra.BigOperators.Fin

/-!
# Conv2d and Conv1d Forward Semantics and Autograd Backward Correctness

Proves over `ℝ` (the Rust code runs over `f32`) that `ConvBackward::backward`
(`crates/aprender-core/src/nn/conv/backward.rs`) is the exact reverse-mode backward step of
`Conv2d::forward_naive` (`conv2d.rs`) and `Conv1d::forward_naive` (`conv/mod.rs`).

No dilation and no groups exist in these layers; the code does not check that the kernel fits the
padded input (Rust would underflow and panic there; here subtraction is truncated); stride 0
panics in Rust.
-/

namespace ProvableContracts.Autograd

/-- Output spatial extent `(size + 2 * pad - kernel) / stride + 1`. No dilation and no groups
exist in these layers; the code does not check that the kernel fits the padded input (Rust would
underflow and panic there; here subtraction is truncated); stride 0 panics in Rust. -/
abbrev convOut (size kernel stride pad : ℕ) : ℕ :=
  (size + 2 * pad - kernel) / stride + 1

/-- Evaluating `asMap g` on a tangent vector `v` gives `∑ j, g j * v j`. -/
private theorem asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by simp [asMap]
/-- Mixed-radix flat index bound: `a < A → b < B → a * B + b < A * B`. -/
private theorem flat_lt {a b A B : ℕ} (ha : a < A) (hb : b < B) : a * B + b < A * B :=
  calc a * B + b < a * B + B := Nat.add_lt_add_left hb _
    _ = (a + 1) * B := (Nat.succ_mul a B).symm
    _ ≤ A * B := Nat.mul_le_mul_right B ha
/-- Strict quotient bound from a product bound: `a < b * c → a / c < b`. -/
private theorem div_lt_of_lt_mul_right {a b c : ℕ} (h : a < b * c) : a / c < b :=
  (Nat.div_lt_iff_lt_mul (Nat.pos_of_ne_zero fun h0 => by simp [h0] at h)).mpr h
/-- Low-digit recovery in mixed-radix encoding: `(q * b + r) % b = r` when `r < b`. -/
private theorem mul_add_mod_eq {q r b : ℕ} (hr : r < b) : (q * b + r) % b = r := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
/-- High-digit recovery in mixed-radix encoding: `(q * b + r) / b = q` when `r < b`. -/
private theorem mul_add_div_eq {q r b : ℕ} (hr : r < b) : (q * b + r) / b = q := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt hr),
    Nat.div_eq_of_lt hr, Nat.zero_add]

/-- Reindexing of flat kernel taps `Fin (ic * kh * kw)` into `(c, ky, kx)`. -/
private def tapEquiv (ic kh kw : ℕ) : Fin ic × Fin kh × Fin kw ≃ Fin (ic * kh * kw) where
  toFun p := ⟨(p.1 * kh + p.2.1) * kw + p.2.2, flat_lt (flat_lt p.1.isLt p.2.1.isLt) p.2.2.isLt⟩
  invFun tap :=
    (⟨tap.val / (kh * kw), div_lt_of_lt_mul_right (by simpa only [Nat.mul_assoc] using tap.isLt)⟩,
     ⟨tap.val / kw % kh, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by simpa [h0] using tap.isLt)⟩,
     ⟨tap.val % kw, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by simpa [h0] using tap.isLt)⟩)
  left_inv p := by
    rcases p with ⟨c, ky, kx⟩
    have hdiv : ((c * kh + ky) * kw + kx) / kw = c * kh + ky := mul_add_div_eq kx.isLt
    refine Prod.ext (Fin.ext ?_) (Prod.ext (Fin.ext ?_) (Fin.ext ?_))
    · change ((c * kh + ky) * kw + kx) / (kh * kw) = c
      rw [Nat.mul_comm kh kw, ← Nat.div_div_eq_div_mul, hdiv, mul_add_div_eq ky.isLt]
    · change ((c * kh + ky) * kw + kx) / kw % kh = ky; rw [hdiv, mul_add_mod_eq ky.isLt]
    · exact mul_add_mod_eq kx.isLt
  right_inv tap := by
    apply Fin.ext
    change (tap.val / (kh * kw) * kh + tap.val / kw % kh) * kw + tap.val % kw = tap.val
    rw [Nat.mul_comm kh kw, ← Nat.div_div_eq_div_mul,
      Nat.mul_comm _ kh, Nat.div_add_mod, Nat.mul_comm _ kw, Nat.div_add_mod]

/-- Bounds-checked array read at a natural index (`0` out of range; Rust would panic). -/
def readAt {m : ℕ} (v : Fin m → ℝ) (i : ℕ) : ℝ :=
  if h : i < m then v ⟨i, h⟩ else 0
/-- Reading at the value of a `Fin` index returns the corresponding entry. -/
private theorem readAt_eq {m : ℕ} (v : Fin m → ℝ) (i : Fin m) {k : ℕ} (hk : i.val = k) :
    readAt v k = v i := by subst hk; exact dif_pos i.isLt

/-- Bias channel index for 2D convolution (`ConvBackward`), `none` when `useBias = false`. -/
def conv2dBias (n h w oc kh kw sh sw ph pw : ℕ) (useBias : Bool)
    (o : Fin (n * oc * convOut h kh sh ph * convOut w kw sw pw)) : Option (Fin oc) :=
  match useBias with
  | false => none
  | true =>
    some ⟨o.val / (convOut h kh sh ph * convOut w kw sw pw) % oc,
      Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by simpa [h0] using o.isLt)⟩

section Conv2d
variable (n ic h w oc kh kw sh sw ph pw : ℕ)

/-- Weight flat index `out_channel * ic * kh * kw + tap` for 2D convolution (`ConvBackward`). -/
def conv2dWeight (o : Fin (n * oc * convOut h kh sh ph * convOut w kw sw pw))
    (tap : Fin (ic * kh * kw)) : Fin (oc * ic * kh * kw) :=
  let ocIdx := o.val / (convOut h kh sh ph * convOut w kw sw pw) % oc
  ⟨ocIdx * ic * kh * kw + tap.val, by
    have hoc : 0 < oc := Nat.pos_of_ne_zero fun h0 => by simpa [h0] using o.isLt
    simpa only [Nat.mul_assoc] using flat_lt (Nat.mod_lt _ hoc) tap.isLt⟩

/-- Input flat index for 2D convolution (`ConvBackward`), `none` on zero-padded taps. No dilation
and no groups exist; kernel larger than padded input or stride 0 panics in Rust. -/
def conv2dInput (o : Fin (n * oc * convOut h kh sh ph * convOut w kw sw pw))
    (tap : Fin (ic * kh * kw)) : Option (Fin (n * ic * h * w)) :=
  let outH := convOut h kh sh ph; let outW := convOut w kw sw pw
  let oh := o.val / outW % outH; let ow := o.val % outW; let sample := o.val / (oc * outH * outW)
  let c := tap.val / (kh * kw); let y := tap.val / kw % kh; let x := tap.val % kw
  if hih : ph ≤ oh * sh + y ∧ oh * sh + y - ph < h then
    if hiw : pw ≤ ow * sw + x ∧ ow * sw + x - pw < w then
      some ⟨((sample * ic + c) * h + (oh * sh + y - ph)) * w + (ow * sw + x - pw),
        flat_lt (flat_lt (flat_lt
          (div_lt_of_lt_mul_right (by simpa only [Nat.mul_assoc] using o.isLt))
          (div_lt_of_lt_mul_right (by simpa only [Nat.mul_assoc] using tap.isLt))) hih.2) hiw.2⟩
    else none
  else none

/-- 2D convolution over `ℝ` via `indexSum`. No dilation and no groups exist; the code does not
check that the kernel fits the padded input (Rust underflows and panics; here subtraction is
truncated); stride 0 panics in Rust. -/
def conv2d (useBias : Bool) :
    (Fin (n * ic * h * w) ⊕ (Fin (oc * ic * kh * kw) ⊕ Fin oc) → ℝ) →
      Fin (n * oc * convOut h kh sh ph * convOut w kw sw pw) → ℝ :=
  indexSum (conv2dWeight n ic h w oc kh kw sh sw ph pw)
    (conv2dInput n ic h w oc kh kw sh sw ph pw) (conv2dBias n h w oc kh kw sh sw ph pw useBias)

/-- Reverse-mode backward step for `conv2d`, matching `ConvBackward::backward` (`backward.rs`). -/
def conv2dBwd (useBias : Bool)
    (z : Fin (n * ic * h * w) ⊕ (Fin (oc * ic * kh * kw) ⊕ Fin oc) → ℝ) :
    (Fin (n * oc * convOut h kh sh ph * convOut w kw sw pw) → ℝ) →
      Fin (n * ic * h * w) ⊕ (Fin (oc * ic * kh * kw) ⊕ Fin oc) → ℝ :=
  indexSumBwd (conv2dWeight n ic h w oc kh kw sh sw ph pw)
    (conv2dInput n ic h w oc kh kw sh sw ph pw) (conv2dBias n h w oc kh kw sh sw ph pw useBias) z

/-- `conv2dBwd` is the exact reverse-mode backward step of `conv2d` at every point `z`. -/
theorem conv2d_rightBackward (useBias : Bool)
    (z : Fin (n * ic * h * w) ⊕ (Fin (oc * ic * kh * kw) ⊕ Fin oc) → ℝ) :
    RightBackward (conv2d n ic h w oc kh kw sh sw ph pw useBias)
      (conv2dBwd n ic h w oc kh kw sh sw ph pw useBias z) z :=
  indexSum_rightBackward (conv2dWeight n ic h w oc kh kw sh sw ph pw)
    (conv2dInput n ic h w oc kh kw sh sw ph pw) (conv2dBias n h w oc kh kw sh sw ph pw useBias) z

/-- `conv2d` agrees elementwise with `Conv2d::forward_naive` / `conv_kernel_sum` (`conv2d.rs`). -/
theorem conv2d_forward_at (useBias : Bool)
    (z : Fin (n * ic * h * w) ⊕ (Fin (oc * ic * kh * kw) ⊕ Fin oc) → ℝ)
    (s : Fin n) (co : Fin oc)
    (oh : Fin (convOut h kh sh ph)) (ow : Fin (convOut w kw sw pw)) :
    let outH := convOut h kh sh ph; let outW := convOut w kw sw pw
    let x := fun i => z (.inl i); let wt := fun k => z (.inr (.inl k))
    let bias := fun b => z (.inr (.inr b))
    conv2d n ic h w oc kh kw sh sw ph pw useBias z
        ⟨((s * oc + co) * outH + oh) * outW + ow,
          flat_lt (flat_lt (flat_lt s.isLt co.isLt) oh.isLt) ow.isLt⟩ =
      (∑ c : Fin ic, ∑ ky : Fin kh, ∑ kx : Fin kw,
        (if oh * sh + ky < ph ∨ h + ph ≤ oh * sh + ky ∨
            ow * sw + kx < pw ∨ w + pw ≤ ow * sw + kx then 0
         else readAt x (s * ic * h * w + c * h * w + (oh * sh + ky - ph) * w +
           (ow * sw + kx - pw)))
        * readAt wt (co * ic * kh * kw + c * kh * kw + ky * kw + kx))
      + if useBias then bias co else 0 := by
  intro outH outW x wt bias
  set o : Fin (n * oc * outH * outW) :=
    ⟨((s * oc + co) * outH + oh) * outW + ow,
      flat_lt (flat_lt (flat_lt s.isLt co.isLt) oh.isLt) ow.isLt⟩
  have how : o.val % outW = ow := mul_add_mod_eq ow.isLt
  have hdivW : o.val / outW = (s * oc + co) * outH + oh := mul_add_div_eq ow.isLt
  have hoh : o.val / outW % outH = oh := by rw [hdivW, mul_add_mod_eq oh.isLt]
  have hdivHW : o.val / (outH * outW) = s * oc + co := by
    rw [Nat.mul_comm outH outW, ← Nat.div_div_eq_div_mul, hdivW, mul_add_div_eq oh.isLt]
  have hco : o.val / (outH * outW) % oc = co := by rw [hdivHW, mul_add_mod_eq co.isLt]
  have hs : o.val / (oc * outH * outW) = s := by
    rw [Nat.mul_assoc oc outH outW, Nat.mul_comm oc (outH * outW), ← Nat.div_div_eq_div_mul,
      hdivHW, mul_add_div_eq co.isLt]
  unfold conv2d indexSum; congr 1
  · rw [← Equiv.sum_comp (tapEquiv ic kh kw), Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun c _ => ?_; rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun ky _ => Finset.sum_congr rfl fun kx _ => ?_
    set tap := tapEquiv ic kh kw (c, ky, kx)
    have hkx : tap.val % kw = kx := mul_add_mod_eq kx.isLt
    have hdivK : tap.val / kw = c * kh + ky := mul_add_div_eq kx.isLt
    have hky : tap.val / kw % kh = ky := by rw [hdivK, mul_add_mod_eq ky.isLt]
    have hc : tap.val / (kh * kw) = c := by
      rw [Nat.mul_comm kh kw, ← Nat.div_div_eq_div_mul, hdivK, mul_add_div_eq ky.isLt]
    have hwVal : (conv2dWeight n ic h w oc kh kw sh sw ph pw o tap).val =
        co * ic * kh * kw + c * kh * kw + ky * kw + kx := by
      change o.val / (outH * outW) % oc * ic * kh * kw + tap.val = _
      rw [hco]; change co * ic * kh * kw + ((c * kh + ky) * kw + kx) = _; ring
    by_cases hpad : oh * sh + ky < ph ∨ h + ph ≤ oh * sh + ky ∨
        ow * sw + kx < pw ∨ w + pw ≤ ow * sw + kx
    · rw [if_pos hpad, zero_mul]
      have hnone : conv2dInput n ic h w oc kh kw sh sw ph pw o tap = none := by
        dsimp only [conv2dInput]
        by_cases h1 : ph ≤ o.val / outW % outH * sh + tap.val / kw % kh ∧
            o.val / outW % outH * sh + tap.val / kw % kh - ph < h
        · rw [dif_pos h1, dif_neg]; intro h2; rw [hoh, hky] at h1; rw [how, hkx] at h2; omega
        · exact dif_neg h1
      rw [hnone]; rfl
    · rw [if_neg hpad]
      have h1 : ph ≤ o.val / outW % outH * sh + tap.val / kw % kh ∧
          o.val / outW % outH * sh + tap.val / kw % kh - ph < h := by rw [hoh, hky]; omega
      have h2 : pw ≤ o.val % outW * sw + tap.val % kw ∧
          o.val % outW * sw + tap.val % kw - pw < w := by rw [how, hkx]; omega
      dsimp only [conv2dInput]; rw [dif_pos h1, dif_pos h2, Option.elim_some, mul_comm]
      exact congrArg₂ (· * ·)
        (readAt_eq x _ (by dsimp only; rw [hoh, how, hs, hc, hky, hkx]; ring)).symm
        (readAt_eq wt _ hwVal).symm
  · cases useBias with
    | false => dsimp only [conv2dBias]; rw [Option.elim_none, if_neg Bool.false_ne_true]
    | true =>
      rw [show conv2dBias n h w oc kh kw sh sw ph pw true o = some co from
        congrArg some (Fin.ext hco), Option.elim_some, if_pos rfl]

end Conv2d

/-- Before the repair `Conv2d` recorded no backward step (gradient `0`), which fails
`RightBackward` even on a 1×1×1×1 layer with all entries 1. -/
theorem conv2d_no_step_wrong :
    ¬ RightBackward (conv2d 1 1 1 1 1 1 1 1 1 0 0 true) (fun _ _ => 0) (fun _ => 1) := by
  intro h
  have hEq := (conv2d_rightBackward 1 1 1 1 1 1 1 1 1 0 0 true (fun _ => 1) (fun _ => 1)).unique
    (h (fun _ => 1))
  have h1 : conv2dBwd 1 1 1 1 1 1 1 1 1 0 0 true
      (fun _ => 1) (fun _ => 1) (.inr (.inr 0)) = 0 := by
    simpa [asMap_apply, Pi.single_apply] using
      congrArg (fun L => L (Pi.single (.inr (.inr (0 : Fin 1))) (1 : ℝ))) hEq
  have hbi : conv2dBias 1 1 1 1 1 1 1 1 0 0 true (0 : Fin 1) = some (0 : Fin 1) := rfl
  dsimp only [conv2dBwd, indexSumBwd] at h1
  change (∑ o : Fin 1,
    if conv2dBias 1 1 1 1 1 1 1 1 0 0 true o = some (0 : Fin 1) then (1 : ℝ) else 0) = 0 at h1
  rw [Fin.sum_univ_one, hbi, if_pos rfl] at h1
  exact one_ne_zero h1

/-- Flat output index bound for `conv1d` in the lifted 4D output space. -/
private theorem conv1d_out_lt {n oc len k s p : ℕ}
    (s0 : Fin n) (co : Fin oc) (ol : Fin (convOut len k s p)) :
    (s0 * oc + co) * convOut len k s p + ol < n * oc * convOut 1 1 1 0 * convOut len k s p := by
  have h : n * oc * convOut 1 1 1 0 = n * oc := Nat.mul_one (n * oc)
  rw [h]; exact flat_lt (flat_lt s0.isLt co.isLt) ol.isLt

section Conv1d
variable (n ic len oc k s p : ℕ) (useBias : Bool)

/-- 1D convolution obtained by lifting `[N, C, L]` to `[N, C, 1, L]` (`dims4` in `conv/mod.rs`)
with `kh = 1`, `sh = 1`, `ph = 0`. No dilation and no groups exist; kernel larger than padded input
or stride 0 panics in Rust. -/
def conv1d :
    (Fin (n * ic * 1 * len) ⊕ (Fin (oc * ic * 1 * k) ⊕ Fin oc) → ℝ) →
      Fin (n * oc * convOut 1 1 1 0 * convOut len k s p) → ℝ :=
  conv2d n ic 1 len oc 1 k 1 s 0 p useBias
/-- Reverse-mode backward step for `conv1d`, delegating to `conv2dBwd`. -/
def conv1dBwd (z : Fin (n * ic * 1 * len) ⊕ (Fin (oc * ic * 1 * k) ⊕ Fin oc) → ℝ) :
    (Fin (n * oc * convOut 1 1 1 0 * convOut len k s p) → ℝ) →
      Fin (n * ic * 1 * len) ⊕ (Fin (oc * ic * 1 * k) ⊕ Fin oc) → ℝ :=
  conv2dBwd n ic 1 len oc 1 k 1 s 0 p useBias z
/-- `conv1dBwd` is the exact reverse-mode backward step of `conv1d` at every point `z`. -/
theorem conv1d_rightBackward (z : Fin (n * ic * 1 * len) ⊕ (Fin (oc * ic * 1 * k) ⊕ Fin oc) → ℝ) :
    RightBackward (conv1d n ic len oc k s p useBias)
      (conv1dBwd n ic len oc k s p useBias z) z :=
  conv2d_rightBackward n ic 1 len oc 1 k 1 s 0 p useBias z

/-- `conv1d` agrees elementwise with `Conv1d::forward_naive` (`conv/mod.rs`). -/
theorem conv1d_forward_at (z : Fin (n * ic * 1 * len) ⊕ (Fin (oc * ic * 1 * k) ⊕ Fin oc) → ℝ)
    (s0 : Fin n) (co : Fin oc) (ol : Fin (convOut len k s p)) :
    let outLen := convOut len k s p
    let x := fun i => z (.inl i); let wt := fun j => z (.inr (.inl j))
    let bias := fun b => z (.inr (.inr b))
    conv1d n ic len oc k s p useBias z
        ⟨(s0 * oc + co) * outLen + ol, conv1d_out_lt s0 co ol⟩ =
      (∑ c : Fin ic, ∑ j : Fin k,
        (if ol * s + j < p ∨ len + p ≤ ol * s + j then 0
         else readAt x (s0 * ic * len + c * len + (ol * s + j - p)))
        * readAt wt (co * ic * k + c * k + j))
      + if useBias then bias co else 0 := by
  intro outLen x wt bias
  have h2 := conv2d_forward_at n ic 1 len oc 1 k 1 s 0 p useBias z s0 co ⟨0, Nat.zero_lt_one⟩ ol
  dsimp only at h2
  refine (congrArg (conv2d n ic 1 len oc 1 k 1 s 0 p useBias z) (Fin.ext ?_)).trans (h2.trans ?_)
  · change (s0 * oc + co) * outLen + ol = ((s0 * oc + co) * 1 + 0) * outLen + ol
    rw [Nat.mul_one, Nat.add_zero]
  · congr 1
    refine Finset.sum_congr rfl fun c _ => ?_; rw [Fin.sum_univ_one]
    refine Finset.sum_congr rfl fun j _ => ?_; dsimp only; rw [Fin.val_zero]
    have hcond : (0 * 1 + 0 < 0 ∨ 1 + 0 ≤ 0 * 1 + 0 ∨ ol * s + j < p ∨ len + p ≤ ol * s + j) ↔
        (ol * s + j < p ∨ len + p ≤ ol * s + j) := by omega
    have hxIdx : s0 * ic * 1 * len + c * 1 * len + (0 * 1 + 0 - 0) * len + (ol * s + j - p) =
        s0 * ic * len + c * len + (ol * s + j - p) := by
      change s0 * ic * 1 * len + c * 1 * len + 0 * len + _ = _; ring
    have hwIdx : co * ic * 1 * k + c * 1 * k + 0 * k + j = co * ic * k + c * k + j := by ring
    simp only [hcond, hxIdx, hwIdx]; rfl

end Conv1d

/-- Before the repair `Conv1d` recorded no backward step (gradient `0`), which fails
`RightBackward` even on a 1×1×1 layer with all entries 1. -/
theorem conv1d_no_step_wrong :
    ¬ RightBackward (conv1d 1 1 1 1 1 1 0 true) (fun _ _ => 0) (fun _ => 1) :=
  conv2d_no_step_wrong

/-- Concrete padding check (`len = 3`, `k = 2`, `s = 2`, `p = 1`): output 0 tap 0 reads padding
(`none`), output 0 tap 1 reads input 0 (`some 0`), and a unit gradient on output 0 alone gives
zero weight gradient at tap 0. -/
theorem conv1d_bwd_example :
    conv2dInput 1 1 1 3 1 1 2 1 2 0 1 0 0 = none ∧
    conv2dInput 1 1 1 3 1 1 2 1 2 0 1 0 1 = some 0 ∧
    conv1dBwd 1 1 3 1 2 2 1 false (fun _ => 1)
      (fun o => if o.val = 0 then 1 else 0) (.inr (.inl 0)) = 0 := by
  refine ⟨rfl, rfl, ?_⟩
  have hw00 : conv2dWeight 1 1 1 3 1 1 2 1 2 0 1 (0 : Fin 2) (0 : Fin 2) = (0 : Fin 2) := rfl
  have hw01 : conv2dWeight 1 1 1 3 1 1 2 1 2 0 1 (0 : Fin 2) (1 : Fin 2) = (1 : Fin 2) := rfl
  have hw10 : conv2dWeight 1 1 1 3 1 1 2 1 2 0 1 (1 : Fin 2) (0 : Fin 2) = (0 : Fin 2) := rfl
  have hw11 : conv2dWeight 1 1 1 3 1 1 2 1 2 0 1 (1 : Fin 2) (1 : Fin 2) = (1 : Fin 2) := rfl
  have hx00 : conv2dInput 1 1 1 3 1 1 2 1 2 0 1 (0 : Fin 2) (0 : Fin 2) = none := rfl
  have hx10 : conv2dInput 1 1 1 3 1 1 2 1 2 0 1 (1 : Fin 2) (0 : Fin 2) = some 1 := rfl
  dsimp only [conv1dBwd, conv2dBwd, indexSumBwd]
  change (∑ o : Fin 2, ∑ t : Fin 2,
    if conv2dWeight 1 1 1 3 1 1 2 1 2 0 1 o t = (0 : Fin 2) then
      (conv2dInput 1 1 1 3 1 1 2 1 2 0 1 o t).elim 0 fun _ =>
        (if o.val = 0 then (1 : ℝ) else 0) * 1
    else 0) = 0
  rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two, hw00, hw01, hw10, hw11, hx00, hx10]
  simp

end ProvableContracts.Autograd
