import Mathlib.Data.Nat.Basic

/-!
# Convolution Window Bounds

Models `check_window` (called by `Conv1d::forward` once and by `Conv2d::forward` for height
and for width) and the index arithmetic of `forward_naive`, `kernel_sum`, `im2col_1d`, and
`im2col_2d` in `crates/aprender-core/src/nn/conv/mod.rs`.

For input length `L`, padding `p`, kernel size `K`, and stride `s`, the Rust check asserts
`s > 0 && K <= L + 2 * p` (else panics), then computes
`out_length = (L + 2 * p - K) / s + 1` and reads padded indices `t * s + k` for
`0 <= t < out_length` and `0 <= k < K`.

All statements here are about exact natural numbers (`ℕ`), where subtraction is cut at `0`
(`a - b = 0` when `a < b`). In Rust `usize` arithmetic, subtraction underflow is not cut at
`0`: it panics in a debug build and wraps in a release build. Absence of `usize` overflow
and the claim that the Rust code follows these formulas are tested, not proved.
-/

namespace ProvableContracts.Autograd

/-- Output length formula for a 1D convolution axis in `ℕ`:
`⌊(L + 2 * p - K) / s⌋ + 1`. -/
def convOutLen (L p K s : ℕ) : ℕ :=
  (L + 2 * p - K) / s + 1

private lemma le_div_iff {t m s : ℕ} (hs : 0 < s) : t ≤ m / s ↔ t * s ≤ m := by
  have hdm : s * (m / s) + m % s = m := Nat.div_add_mod m s
  have hmlt : m % s < s := Nat.mod_lt m hs
  have hcomm : (m / s) * s = s * (m / s) := Nat.mul_comm (m / s) s
  constructor
  · intro h
    have hmul : t * s ≤ (m / s) * s := Nat.mul_le_mul_right s h
    omega
  · intro h
    by_contra hlt
    have hsucc : m / s + 1 ≤ t := by omega
    have hmul : (m / s + 1) * s ≤ t * s := Nat.mul_le_mul_right s hsucc
    have hadd : (m / s + 1) * s = (m / s) * s + s := by rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Models `check_window` and `out_length` in `crates/aprender-core/src/nn/conv/mod.rs`
(`Conv1d::forward`, `Conv2d::forward`, `forward_naive`, `kernel_sum`, `im2col_1d`,
`im2col_2d`): at least one window exists and every output index `t < convOutLen L p K s`
places its window `[t * s, t * s + K)` within the padded input of length `L + 2 * p`.
Hypotheses: `hs : 0 < s` (positive stride) and `hK : K ≤ L + 2 * p` (kernel fits in the
padded input). When either fails, `check_window` panics before any output is computed. -/
theorem convWindow_fits (L p K s : ℕ) (hs : 0 < s) (hK : K ≤ L + 2 * p) :
    1 ≤ convOutLen L p K s ∧
      ∀ t : ℕ, t < convOutLen L p K s → t * s + K ≤ L + 2 * p := by
  refine ⟨by unfold convOutLen; exact Nat.succ_le_succ (Nat.zero_le _), fun t ht => ?_⟩
  unfold convOutLen at ht
  have hmul : t * s ≤ L + 2 * p - K := (le_div_iff hs).mp (Nat.lt_succ_iff.mp ht)
  omega

example : 1 ≤ convOutLen 5 1 3 2 ∧
    ∀ t : ℕ, t < convOutLen 5 1 3 2 → t * 2 + 3 ≤ 5 + 2 * 1 :=
  convWindow_fits 5 1 3 2 (by omega) (by omega)

/-- Models the inner padded-input read `il = ol * stride + k` in `forward_naive`,
`kernel_sum`, `im2col_1d`, and `im2col_2d` (`crates/aprender-core/src/nn/conv/mod.rs`):
every read index `t * s + k` lies strictly below the padded length `L + 2 * p`.
Hypotheses: `hs : 0 < s`, `hK : K ≤ L + 2 * p` (enforced by `check_window`, else panic),
`ht : t < convOutLen L p K s` (outer loop `0..out_length`), and `hk : k < K` (inner loop
`0..kernel`). -/
theorem convWindow_read_lt (L p K s t k : ℕ) (hs : 0 < s) (hK : K ≤ L + 2 * p)
    (ht : t < convOutLen L p K s) (hk : k < K) :
    t * s + k < L + 2 * p := by
  have hfit := (convWindow_fits L p K s hs hK).2 t ht
  omega

example : 2 * 2 + 2 < 5 + 2 * 1 :=
  convWindow_read_lt 5 1 3 2 2 2 (by omega) (by omega)
    (by unfold convOutLen; omega) (by omega)

/-- Models `check_window` and `out_length` in `crates/aprender-core/src/nn/conv/mod.rs`:
an index `t` is below `convOutLen L p K s` if and only if window `t` fits inside the padded
input, so `convOutLen` is the exact count of valid windows. Hypotheses: `hs : 0 < s` and
`hK : K ≤ L + 2 * p`; when either fails, `check_window` panics. -/
theorem convOutLen_iff (L p K s t : ℕ) (hs : 0 < s) (hK : K ≤ L + 2 * p) :
    t < convOutLen L p K s ↔ t * s + K ≤ L + 2 * p := by
  unfold convOutLen
  rw [Nat.lt_succ_iff, le_div_iff hs]
  omega

example : 2 < convOutLen 5 1 3 2 ↔ 2 * 2 + 3 ≤ 5 + 2 * 1 :=
  convOutLen_iff 5 1 3 2 2 (by omega) (by omega)

/-- Models the sharpness of `check_window` in `crates/aprender-core/src/nn/conv/mod.rs`:
when `hK : L + 2 * p < K` (kernel exceeds padded input), no window `t` fits, so the check
only rejects inputs that truly have no valid window. When `hK` fails (`K ≤ L + 2 * p`), at
least window `t = 0` fits and `check_window` permits the call (provided `0 < s`). -/
theorem convNoWindow (L p K s : ℕ) (hK : L + 2 * p < K) :
    ∀ t : ℕ, ¬ (t * s + K ≤ L + 2 * p) := by
  intro t
  omega

example : ∀ t : ℕ, ¬ (t * 1 + 3 ≤ 2 + 2 * 0) :=
  convNoWindow 2 0 3 1 (by omega)

/-- Concrete witness showing why `check_window` in `crates/aprender-core/src/nn/conv/mod.rs`
is needed: for `L = 2`, `p = 0`, `K = 3`, `s = 1`, we have `L + 2 * p < K` and `0 < s`, yet
cut `ℕ` subtraction gives `convOutLen 2 0 3 1 = 1` and the sole window `t = 0` reads index
`k = 2 < 3` with `0 * 1 + 2 ≥ 2 = L + 2 * p` (out of the padded input). In Rust, `usize`
subtraction would instead panic in debug mode or wrap in release mode without the check. -/
theorem convWindow_check_needed :
    2 + 2 * 0 < 3 ∧ 0 < 1 ∧ convOutLen 2 0 3 1 = 1 ∧
      ∃ k : ℕ, k < 3 ∧ 2 + 2 * 0 ≤ 0 * 1 + k := by
  refine ⟨by omega, by omega, ?_, 2, by omega, by omega⟩
  unfold convOutLen
  omega

-- Note on stride 0: in Lean `x / 0 = 0`, so `convOutLen L p K 0` would evaluate to `1`;
-- in Rust dividing by `stride == 0` panics with division by zero (and `check_window`
-- rejects `stride == 0` first). We claim no theorem for `s = 0`.

end ProvableContracts.Autograd
