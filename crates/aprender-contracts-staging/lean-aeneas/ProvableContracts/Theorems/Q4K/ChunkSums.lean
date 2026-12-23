module
public import ProvableContracts.Generated.Q4kChunkSums
public import Mathlib.Algebra.BigOperators.Intervals
@[expose] public section

/-!
# The whole-number step of the 4-bit CPU product

`q4k_chunk_sums.q4k_q8k_chunk_sums` is not written by hand: Aeneas translated it from
`crates/aprender-serve/src/quantize/q4k_chunk_sums.rs` (see README.md, `regen.sh`).
-/

namespace ProvableContracts.Q4K

open Aeneas Aeneas.Std Result

/-- A nibble times an `i8` stays within 1920. -/
private theorem prod_le {x y : ℤ} (hx : 0 ≤ x ∧ x ≤ 15) (hy : -128 ≤ y ∧ y ≤ 127) :
    |x * y| ≤ 1920 := by
  rw [abs_mul]
  have h1 : |x| ≤ 15 := abs_le.2 ⟨by omega, hx.2⟩
  have h2 : |y| ≤ 128 := abs_le.2 ⟨hy.1, by omega⟩
  calc |x| * |y| ≤ 15 * 128 := mul_le_mul h1 h2 (abs_nonneg _) (by norm_num)
    _ = 1920 := by norm_num

private theorem i8_le (z : I8) : -128 ≤ z.val ∧ z.val ≤ 127 := by
  constructor <;> scalar_tac

/-- One turn of the loop. -/
private theorem body_spec (q4 : Slice U8) (q8 : Slice I8)
    (h4 : 32 ≤ q4.val.length) (h8 : 64 ≤ q8.val.length)
    (it : core.ops.range.Range Usize) (a b c d : I32)
    (hend : it.end.val = 32) (hk : it.start.val ≤ 32)
    (ha : |a.val| ≤ 1920 * it.start.val) (hb : |b.val| ≤ 1920 * it.start.val)
    (hc : |c.val| ≤ 128 * it.start.val) (hd : |d.val| ≤ 128 * it.start.val) :
    q4k_chunk_sums.q4k_q8k_chunk_sums_loop.body q4 q8 it a b c d ⦃ r => match r with
      | .done y => it.start.val = 32 ∧ y = (a, b, c, d)
      | .cont (it', a', b', c', d') => it.start.val < 32 ∧ it'.end.val = 32 ∧
          it'.start.val = it.start.val + 1 ∧
          a'.val = a.val + ((q4.val[it.start.val]!).val % 16 : ℤ) * (q8.val[it.start.val]!).val ∧
          b'.val = b.val + ((q4.val[it.start.val]!).val / 16 : ℤ) *
            (q8.val[32 + it.start.val]!).val ∧
          c'.val = c.val + (q8.val[it.start.val]!).val ∧
          d'.val = d.val + (q8.val[32 + it.start.val]!).val ⦄ := by
  unfold q4k_chunk_sums.q4k_q8k_chunk_sums_loop.body
  step as ⟨o, it1, h1, h2⟩
  by_cases hlt : it.start.val < it.end.val
  · simp only [hlt, ↓reduceIte] at h1
    obtain ⟨rfl, h3⟩ := h1
    have low (x : U8) : (x &&& 15#u8).val = x.val % 16 := by
      rw [UScalar.val_and]; exact Nat.and_two_pow_sub_one_eq_mod _ 4
    have g4 : q4.val[it.start.val]! = q4.val[it.start.val] := getElem!_pos ..
    have g8 : q8.val[it.start.val]! = q8.val[it.start.val] := getElem!_pos ..
    have g8' : q8.val[32 + it.start.val]! = q8.val[32 + it.start.val] := getElem!_pos ..
    rw [g4, g8, g8']
    rw [abs_le] at ha hb hc hd
    step as ⟨byte, hbyte⟩
    have hb8 : byte.val < 256 := by scalar_tac
    step as ⟨i, hi⟩
    replace hi : i.val = byte.val % 16 := by rw [hi, low]
    step with UScalar.hcast_inBounds_spec as ⟨x, hx⟩
    step as ⟨i1, hi1⟩
    step with IScalar.cast_inBounds_spec as ⟨y, hy⟩
    have ry := i8_le i1
    have pxy := abs_le.1 (prod_le (x := x.val) (y := y.val) (by omega) (by omega))
    step as ⟨i2, hi2⟩
    step as ⟨a', ha'⟩
    step as ⟨c', hc'⟩
    step as ⟨i3, hi3⟩
    replace hi3 : i3.val = byte.val / 16 := by
      rw [hi3]; exact Nat.shiftRight_eq_div_pow _ 4
    step as ⟨i4, hi4⟩
    replace hi4 : i4.val = byte.val / 16 := by rw [hi4, low, hi3]; omega
    step with UScalar.hcast_inBounds_spec as ⟨u, hu⟩
    step as ⟨i5, hi5⟩
    step as ⟨i6, hi6⟩
    step with IScalar.cast_inBounds_spec as ⟨v, hv⟩
    have rv := i8_le i6
    have puv := abs_le.1 (prod_le (x := u.val) (y := v.val) (by omega) (by omega))
    step as ⟨i7, hi7⟩
    step as ⟨b', hb'⟩
    step as ⟨d', hd'⟩
    have e6 : i6 = q8.val[32 + it.start.val] := by simp [hi6, hi5]
    subst hbyte hi1
    rw [← e6]
    refine ⟨by omega, by rw [h2]; exact hend, h3, ?_, ?_, by omega, by omega⟩
    · rw [ha', hi2, hx, hy, hi]; push_cast; rfl
    · rw [hb', hi7, hu, hv, hi4]; push_cast; rfl
  · simp only [hlt, ↓reduceIte] at h1
    obtain ⟨rfl, h3⟩ := h1
    simp only [WP.spec_ok]
    exact ⟨by omega, trivial⟩

/-- The state after `k` turns. -/
private def Inv (q4 : Slice U8) (q8 : Slice I8) :
    core.ops.range.Range Usize × I32 × I32 × I32 × I32 → Prop
  | (it, a, b, c, d) => it.end.val = 32 ∧ it.start.val ≤ 32 ∧
      a.val = ∑ i ∈ Finset.range it.start.val,
        ((q4.val[i]!).val % 16 : ℤ) * (q8.val[i]!).val ∧
      b.val = ∑ i ∈ Finset.range it.start.val,
        ((q4.val[i]!).val / 16 : ℤ) * (q8.val[32 + i]!).val ∧
      c.val = ∑ i ∈ Finset.range it.start.val, (q8.val[i]!).val ∧
      d.val = ∑ i ∈ Finset.range it.start.val, (q8.val[32 + i]!).val

private theorem sum_le {f : ℕ → ℤ} {m : ℤ} (h : ∀ i, |f i| ≤ m) (k : ℕ) :
    |∑ i ∈ Finset.range k, f i| ≤ m * k := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => h i).trans ?_)
  simp [mul_comm]

private theorem Inv.bounds {q4 : Slice U8} {q8 : Slice I8} {it a b c d}
    (h : Inv q4 q8 (it, a, b, c, d)) :
    |a.val| ≤ 1920 * it.start.val ∧ |b.val| ≤ 1920 * it.start.val ∧
    |c.val| ≤ 128 * it.start.val ∧ |d.val| ≤ 128 * it.start.val := by
  obtain ⟨_, _, ha, hb, hc, hd⟩ := h
  have u (x : U8) : x.val < 256 := by scalar_tac
  have e (z : I8) : |z.val| ≤ 128 := abs_le.2 ⟨(i8_le z).1, by have := (i8_le z).2; omega⟩
  rw [ha, hb, hc, hd]
  refine ⟨sum_le (fun i => prod_le ?_ (i8_le _)) _, sum_le (fun i => prod_le ?_ (i8_le _)) _,
    sum_le (fun i => e _) _, sum_le (fun i => e _) _⟩ <;>
  · have := u (q4.val[i]!); omega

/-- For every input with at least 32 packed bytes and 64 activations the translated Rust function
returns (no panic, no 32-bit overflow, no read out of bounds) the exact sums over the whole
numbers, and they are small enough for an exact `f32`. -/
theorem q4k_q8k_chunk_sums_spec (q4 : Slice U8) (q8 : Slice I8)
    (h4 : 32 ≤ q4.val.length) (h8 : 64 ≤ q8.val.length) :
    ∃ lo hi qlo qhi : I32,
      q4k_chunk_sums.q4k_q8k_chunk_sums q4 q8 = ok (lo, hi, qlo, qhi) ∧
      lo.val = ∑ i ∈ Finset.range 32, ((q4.val[i]!).val % 16 : ℤ) * (q8.val[i]!).val ∧
      hi.val = ∑ i ∈ Finset.range 32, ((q4.val[i]!).val / 16 : ℤ) * (q8.val[32 + i]!).val ∧
      qlo.val = ∑ i ∈ Finset.range 32, (q8.val[i]!).val ∧
      qhi.val = ∑ i ∈ Finset.range 32, (q8.val[32 + i]!).val ∧
      |lo.val| ≤ 61440 ∧ |hi.val| ≤ 61440 ∧ |qlo.val| ≤ 4096 ∧ |qhi.val| ≤ 4096 := by
  have key : q4k_chunk_sums.q4k_q8k_chunk_sums q4 q8 ⦃ y =>
      ∃ it : core.ops.range.Range Usize, it.start.val = 32 ∧ Inv q4 q8 (it, y) ⦄ := by
    unfold q4k_chunk_sums.q4k_q8k_chunk_sums q4k_chunk_sums.q4k_q8k_chunk_sums_loop
    refine loop.spec_decr_nat (fun s => 32 - s.1.start.val) (Inv q4 q8) _ _ _ ?_ ?_
    · rintro ⟨it, a, b, c, d⟩ hI
      obtain ⟨ba, bb, bc, bd⟩ := hI.bounds
      have hI' := hI
      obtain ⟨h1, h2, ha, hb, hc, hd⟩ := hI'
      refine WP.spec_mono (body_spec q4 q8 h4 h8 it a b c d h1 h2 ba bb bc bd) ?_
      rintro (⟨it', a', b', c', d'⟩ | y) hr
      · obtain ⟨r1, r2, r3, r4, r5, r6, r7⟩ := hr
        refine ⟨⟨r2, by omega, ?_, ?_, ?_, ?_⟩, by simp only; omega⟩ <;>
          rw [r3, Finset.sum_range_succ]
        · rw [r4, ha]
        · rw [r5, hb]
        · rw [r6, hc]
        · rw [r7, hd]
      · obtain ⟨r1, rfl⟩ := hr
        exact ⟨it, r1, hI⟩
    · simp [Inv]
  generalize q4k_chunk_sums.q4k_q8k_chunk_sums q4 q8 = m at key ⊢
  cases m with
  | ret y =>
    obtain ⟨it, hit, hI⟩ := (WP.spec_ok _).1 key
    obtain ⟨lo, hi, qlo, qhi⟩ := y
    have hb := hI.bounds
    obtain ⟨-, -, ha, hb1, hc, hd⟩ := hI
    rw [hit] at ha hb1 hc hd hb
    norm_num at hb
    exact ⟨lo, hi, qlo, qhi, rfl, ha, hb1, hc, hd, hb⟩
  | _ => simp at key

end ProvableContracts.Q4K
