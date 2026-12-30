import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# BLIS Parallel GEMM Thread Cap Policy (`trueno/blis-thread-cap-v1`)

Formalizes the remaining 2 open proof obligations (`BTC-INV-001`, `BTC-BND-002`)
and their equations (`thread_cap_policy`, `amdahl_speedup`, `working_set`) of
`crates/aprender-compute/src/blis/parallel.rs:64-73, 124-163`.
(`BTC-INV-003` and `BTC-BND-004` are already proved in
`ProvableContracts.Theorems.MatMul.RowPartition`.)

## Not Proved
- Runtime OS/Rayon thread discovery (`num_cpus::get_physical()`,
  `rayon::current_num_threads()`) and `parallel.rs` dispatch plumbing.
- Empirical hardware cache-line contention, L2/L3 thrashing, or memory-bandwidth
  ceilings (Amdahl's law is an idealized real-valued bound).
- `usize`/`f64` overflow or rounding in working-set and FLOPs arithmetic.
- `BTC-INV-003` and `BTC-BND-004` (discharged separately in `MatMul.RowPartition`).
- Contract YAML drift: `equations.thread_cap_policy` in `contracts/trueno/blis-thread-cap-v1.yaml:95-106`
  states stale tiers (`<4B => cores/2`, `_ => cores`) and domain `M*N*K*2`;
  `btc_thread_cap_within_cores` models `parallel.rs:64-73, 124-163` (`m * n * k`, serial
  `<8M ∨ (<64M ∧ n < 192) => 1`, `<4B => min 8 physCores`, `≥4B => min (max (physCores / 2) 8) physCores`).
-/

namespace ProvableContracts.Theorems.Compute.BlisThreadCap

/-- Serial-dispatch predicate matching `gemm_should_run_serial(m, n, k)`
    (`crates/aprender-compute/src/blis/parallel.rs:64-73`). -/
def shouldRunSerial (m n k : ℕ) : Bool :=
  let flops := m * n * k
  decide (flops < 8_000_000 ∨ (flops < 64_000_000 ∧ n < 192))

/-- 4-tier FLOPs-to-threads cap (`crates/aprender-compute/src/blis/parallel.rs:142-158`). -/
def threadCap (flops physCores : ℕ) : ℕ :=
  if flops < 64_000_000 then min 2 physCores
  else if flops < 512_000_000 then min 4 physCores
  else if flops < 4_000_000_000 then min 8 physCores
  else min (max (physCores / 2) 8) physCores

/-- Effective thread count of `gemm_blis_parallel` (`parallel.rs:124-163`):
    `1` when `gemm_should_run_serial` holds, else `min rayonThreads (threadCap flops physCores)`. -/
def effectiveThreads (m n k physCores rayonThreads : ℕ) : ℕ :=
  if shouldRunSerial m n k then 1
  else min rayonThreads (threadCap (m * n * k) physCores)

/-- Working set size in bytes for f32 GEMM (`3 * M * K * 4`). -/
def workingSetBytes (M K : ℕ) : ℕ := 3 * M * K * 4

/-- `BTC-INV-001` & `equations.thread_cap_policy`:
    For any `physCores ≥ 1`, `rayonThreads ≥ 1`, and GEMM dimensions `(m, n, k)`,
    both `effectiveThreads` (including `gemm_should_run_serial`) and `threadCap` lie in
    `[1, physCores]`, and both `< 8M` FLOPs and thin `< 64M` (`n < 192`) GEMMs run with `1` thread. -/
theorem btc_thread_cap_within_cores (m n k physCores rayonThreads : ℕ)
    (hc : 1 ≤ physCores) (hr : 1 ≤ rayonThreads) :
    (1 ≤ effectiveThreads m n k physCores rayonThreads ∧
      effectiveThreads m n k physCores rayonThreads ≤ physCores) ∧
    (m * n * k < 8_000_000 → effectiveThreads m n k physCores rayonThreads = 1) ∧
    (m * n * k < 64_000_000 ∧ n < 192 → effectiveThreads m n k physCores rayonThreads = 1) ∧
    (1 ≤ threadCap (m * n * k) physCores ∧ threadCap (m * n * k) physCores ≤ physCores) := by
  have hcap : 1 ≤ threadCap (m * n * k) physCores ∧
      threadCap (m * n * k) physCores ≤ physCores := by
    unfold threadCap
    split <;> try split <;> try split
    all_goals omega
  refine ⟨?_, ?_, ?_, hcap⟩
  · unfold effectiveThreads
    split
    · exact ⟨le_rfl, hc⟩
    · omega
  · intro hlt
    have hs : shouldRunSerial m n k = true := decide_eq_true (Or.inl hlt)
    simp [effectiveThreads, hs]
  · intro hthin
    have hs : shouldRunSerial m n k = true := decide_eq_true (Or.inr hthin)
    simp [effectiveThreads, hs]

/-- `equations.working_set`: Working-set byte footprint `3 * M * K * 4` is strictly
    positive for every non-empty matrix (`M > 0 ∧ K > 0`). -/
theorem btc_working_set_pos (M K : ℕ) (hM : 0 < M) (hK : 0 < K) :
    0 < workingSetBytes M K := by
  unfold workingSetBytes
  exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) hM) hK) (by decide)

/-- Amdahl's law speedup `S(p, n) = 1 / ((1 - p) + p / n)`. -/
noncomputable def amdahlSpeedup (p n : ℝ) : ℝ :=
  1 / ((1 - p) + p / n)

/-- `BTC-BND-002` & `equations.amdahl_speedup`: For any parallel fraction `p ∈ [0, 1]`
    and thread count `n ≥ 1`, Amdahl speedup satisfies `1 ≤ S(p, n) ≤ n`,
    with equality `S(1, n) = n` at `p = 1`. -/
theorem btc_amdahl_speedup_bounds (p n : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hn : 1 ≤ n) :
    (1 ≤ amdahlSpeedup p n ∧ amdahlSpeedup p n ≤ n) ∧
    amdahlSpeedup 1 n = n := by
  have hn_pos : 0 < n := by linarith
  have hdiv_le : p / n ≤ p := by
    rw [div_le_iff₀ hn_pos]
    nlinarith
  have hdiv_ge : p / n ≥ 0 := div_nonneg hp0 hn_pos.le
  have hden_le1 : (1 - p) + p / n ≤ 1 := by linarith
  have hden_ge_inv : 1 / n ≤ (1 - p) + p / n := by
    rw [div_le_iff₀ hn_pos]
    have hmul : ((1 - p) + p / n) * n = (1 - p) * n + p := by
      rw [add_mul, div_mul_cancel₀ p hn_pos.ne']
    rw [hmul]
    nlinarith
  have hden_pos : 0 < (1 - p) + p / n := lt_of_lt_of_le (div_pos one_pos hn_pos) hden_ge_inv
  unfold amdahlSpeedup
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · rw [le_div_iff₀ hden_pos]
    linarith
  · rw [div_le_iff₀ hden_pos]
    have h1 := (div_le_iff₀ hn_pos).mp hden_ge_inv
    linarith
  · rw [sub_self, zero_add, one_div_one_div]

end ProvableContracts.Theorems.Compute.BlisThreadCap
