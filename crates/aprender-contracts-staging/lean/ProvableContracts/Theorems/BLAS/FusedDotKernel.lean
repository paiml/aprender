import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# The AVX2 dot product: symmetric, not negative against itself, zero on nothing

Models `Avx2Backend::dot` (`crates/aprender-compute/src/backends/avx2/ops/reductions.rs`): four
registers take 32 values per round by fused multiply-add, the first one takes the remaining groups of
8, the registers are added up in the order of the code, and the last `n % 8` products are summed from
`-0.0` and added. Also the plain loop, `a.iter().zip(b).map(|(x, y)| x * y).sum()`.

`Arith` holds the operations of the numbers without any law, so `swap_same` and `empty_is_zero` name
exactly what they need, and `f32` has it. `self_dot_nonneg` is for real numbers rounded after every
operation by any monotone rounding that keeps 0, as rounding to the nearest float does.

Not covered: NaN and infinities in `self_dot_nonneg`, the payload of a NaN in `swap_same`, and how far
the result is from the exact one.
-/

namespace ProvableContracts.BLAS.FusedDotKernel

/-- The operations of the kernel. `sumStart` is where `Iterator::sum` starts: `-0.0` for `f32`. -/
structure Arith (α : Type*) where
  add : α → α → α
  mul : α → α → α
  fma : α → α → α → α
  zero : α
  sumStart : α

variable {α : Type*}

/-- `acc = _mm256_fmadd_ps(a[p..p + 8], b[p..p + 8], acc)`. -/
def fmaddAt (F : Arith α) (a b : ℕ → α) (p : ℕ) (acc : ℕ → α) : ℕ → α :=
  fun l => F.fma (a (p + l)) (b (p + l)) (acc l)

/-- Register `q` after the rounds of 32 values. -/
def rounds (F : Arith α) (a b : ℕ → α) (n q : ℕ) : ℕ → α :=
  (List.range (n / 32)).foldl (fun acc t => fmaddAt F a b (32 * t + 8 * q) acc) fun _ => F.zero

/-- Register 0 after the remaining groups of 8 values. -/
def groups (F : Arith α) (a b : ℕ → α) (n : ℕ) : ℕ → α :=
  (List.range (n % 32 / 8)).foldl (fun acc t => fmaddAt F a b (n / 32 * 32 + 8 * t) acc)
    (rounds F a b n 0)

/-- The lanes of a register added up: low half and high half, then `movehl`, then `shuffle`. -/
def horizontal (F : Arith α) (acc : ℕ → α) : α :=
  let s := fun l => F.add (acc l) (acc (4 + l))
  F.add (F.add (s 0) (s 2)) (F.add (s 1) (s 3))

/-- Products summed one after the other from `sumStart`, for the positions `lo..n`. -/
def plainSum (F : Arith α) (a b : ℕ → α) (lo n : ℕ) : α :=
  (List.range' lo (n - lo)).foldl (fun s i => F.add s (F.mul (a i) (b i))) F.sumStart

/-- `Avx2Backend::dot` for slices of `n` values. -/
def dotAvx2 (F : Arith α) (n : ℕ) (a b : ℕ → α) : α :=
  let acc := fun l => F.add (F.add (groups F a b n l) (rounds F a b n 1 l))
    (F.add (rounds F a b n 2 l) (rounds F a b n 3 l))
  F.add (horizontal F acc) (plainSum F a b (n / 8 * 8) n)

/-- The fallback without AVX2. -/
def dotPlain (F : Arith α) (n : ℕ) (a b : ℕ → α) : α := plainSum F a b 0 n

-- Status: proved
/-- **Swapping the arguments changes nothing**, not one bit, if a single product does not depend on
the order of its factors, fused or not. -/
theorem swap_same (F : Arith α) (hm : ∀ x y, F.mul x y = F.mul y x)
    (hf : ∀ x y z, F.fma x y z = F.fma y x z) (n : ℕ) (a b : ℕ → α) :
    dotAvx2 F n a b = dotAvx2 F n b a ∧ dotPlain F n a b = dotPlain F n b a := by
  have h1 : fmaddAt F a b = fmaddAt F b a := by
    funext p acc l
    exact hf _ _ _
  have h2 : ∀ lo, plainSum F a b lo n = plainSum F b a lo n := by
    intro lo
    simp only [plainSum, hm (a _) (b _)]
  constructor
  · simp only [dotAvx2, groups, rounds, h1, h2]
  · exact h2 0

-- Status: proved
/-- **No values, zero.** The AVX2 path gives `0.0`, for `0.0 + 0.0 = 0.0` and `0.0 + -0.0 = 0.0`. The
plain loop gives the start of its sum, which is `-0.0` and equal to `0.0`. -/
theorem empty_is_zero (F : Arith α) (h : F.add F.zero F.zero = F.zero)
    (hs : F.add F.zero F.sumStart = F.zero) (a b : ℕ → α) :
    dotAvx2 F 0 a b = F.zero ∧ dotPlain F 0 a b = F.sumStart := by
  constructor
  · simp [dotAvx2, groups, rounds, horizontal, plainSum, h, hs]
  · rfl

/-- Real numbers with `rnd` after every operation; the fused operation rounds once. -/
def rounded (rnd : ℝ → ℝ) : Arith ℝ where
  add x y := rnd (x + y)
  mul x y := rnd (x * y)
  fma x y z := rnd (x * y + z)
  zero := 0
  sumStart := 0

theorem foldl_inv {β γ : Type*} (P : β → Prop) (f : β → γ → β) (hf : ∀ b x, P b → P (f b x))
    (l : List γ) (b : β) (hb : P b) : P (l.foldl f b) := by
  induction l generalizing b with
  | nil => exact hb
  | cons x l ih => exact ih _ (hf b x hb)

-- Status: proved
/-- **A vector against itself is not negative**, for every length and every rounding that is monotone
and keeps 0. -/
theorem self_dot_nonneg (rnd : ℝ → ℝ) (hmono : Monotone rnd) (h0 : rnd 0 = 0) (n : ℕ) (a : ℕ → ℝ) :
    0 ≤ dotAvx2 (rounded rnd) n a a ∧ 0 ≤ dotPlain (rounded rnd) n a a := by
  have hr : ∀ {x : ℝ}, 0 ≤ x → 0 ≤ rnd x := fun hx => h0 ▸ hmono hx
  have hadd : ∀ {x y : ℝ}, 0 ≤ x → 0 ≤ y → 0 ≤ (rounded rnd).add x y :=
    fun hx hy => hr (add_nonneg hx hy)
  have hsum : ∀ lo, 0 ≤ plainSum (rounded rnd) a a lo n := fun lo =>
    foldl_inv (fun s : ℝ => 0 ≤ s) _ (fun _ i hs => hadd hs (hr (mul_self_nonneg (a i)))) _ _ le_rfl
  have hfma : ∀ (p : ℕ) (acc : ℕ → ℝ), (∀ l, 0 ≤ acc l) →
      ∀ l, 0 ≤ fmaddAt (rounded rnd) a a p acc l :=
    fun p _ h l => hr (add_nonneg (mul_self_nonneg (a (p + l))) (h l))
  have hrounds : ∀ q l, 0 ≤ rounds (rounded rnd) a a n q l := fun _ =>
    foldl_inv (fun acc : ℕ → ℝ => ∀ l, 0 ≤ acc l) _ (fun acc _ h => hfma _ acc h) _ _
      fun _ => le_rfl
  have hgroups : ∀ l, 0 ≤ groups (rounded rnd) a a n l :=
    foldl_inv (fun acc : ℕ → ℝ => ∀ l, 0 ≤ acc l) _ (fun acc _ h => hfma _ acc h) _ _ (hrounds 0)
  have hacc := fun l => hadd (hadd (hgroups l) (hrounds 1 l)) (hadd (hrounds 2 l) (hrounds 3 l))
  have hs := fun l => hadd (hacc l) (hacc (4 + l))
  exact ⟨hadd (hadd (hadd (hs 0) (hs 2)) (hadd (hs 1) (hs 3))) (hsum _), hsum 0⟩

/-- Exact arithmetic is one such rounding, so the assumptions can be met. -/
theorem exact_self_dot_nonneg (n : ℕ) (a : ℕ → ℝ) : 0 ≤ dotAvx2 (rounded id) n a a :=
  (self_dot_nonneg id monotone_id rfl n a).1

end ProvableContracts.BLAS.FusedDotKernel
