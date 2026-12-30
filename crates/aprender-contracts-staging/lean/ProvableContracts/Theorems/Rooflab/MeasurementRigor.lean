/-!
# Measurement Rigor v2

Mathlib-free Lean 4 core proofs for `contracts/measurement-rigor-v1.yaml`.
-/

namespace ProvableContracts.Theorems.Rooflab.MeasurementRigor

inductive ConfoundStatus where
  | clean | voidThermal | powerCapConfound | invalidInputs | needsAaCalibration
  deriving DecidableEq, Repr

def ConfoundStatus.exitCode : ConfoundStatus → Nat
  | .clean => 0 | .needsAaCalibration => 2 | _ => 1

def evaluateConfound (hasAa inputsValid thermalA thermalB : Bool) (capA capB : Int) :
    ConfoundStatus :=
  if !hasAa then .needsAaCalibration else if !inputsValid then .invalidInputs
  else if thermalA || thermalB then .voidThermal
  else if Int.natAbs (capA - capB) ≥ 15 then .powerCapConfound else .clean

/-- Precedence 1: missing A/A calibration always returns `NeedsAaCalibration` (`exit_code = 2`). -/
theorem aa_noise_floor_gate (inputsValid thermalA thermalB : Bool) (capA capB : Int) :
    evaluateConfound false inputsValid thermalA thermalB capA capB = .needsAaCalibration ∧
    (evaluateConfound false inputsValid thermalA thermalB capA capB).exitCode = 2 := by
  simp [evaluateConfound, ConfoundStatus.exitCode]

inductive RawSlope where | finite (v : Int) | nonFinite deriving DecidableEq
def clampElasticity (scale : Int) : RawSlope → Int
  | .nonFinite => 0
  | .finite v => if v ≤ 0 then 0 else if v ≥ scale then scale else v

/-- Clock elasticity is bounded in `[0, scale]` for all raw slopes, and `clkRatio = 1` or `e = 0`
    leaves `rawDelta` unchanged under `(1 + rawDelta) / clkRatio^e - 1`. -/
theorem bounded_clock_elasticity (scale : Int) (hscale : 0 < scale) (s : RawSlope)
    (rawDelta clkRatio : Int) (e : Nat) :
    (0 ≤ clampElasticity scale s ∧ clampElasticity scale s ≤ scale) ∧
    ((clkRatio = 1 ∨ e = 0) → (1 + rawDelta) / (clkRatio ^ e) - 1 = rawDelta) := by
  constructor
  · cases s with
    | nonFinite => simp [clampElasticity]; omega
    | finite v => simp only [clampElasticity]; split <;> (try split) <;> omega
  · intro h; rcases h with rfl | rfl
    · simp only [Int.one_pow, Int.ediv_one]; omega
    · simp only [Int.pow_zero, Int.ediv_one]; omega

/-- Precedence 3: after A/A presence and input validation, thermal throttling voids the run. -/
theorem thermal_throttle_void (thermalA thermalB : Bool) (capA capB : Int)
    (h : thermalA = true ∨ thermalB = true) :
    evaluateConfound true true thermalA thermalB capA capB = .voidThermal ∧
    (evaluateConfound true true thermalA thermalB capA capB).exitCode = 1 := by
  rcases h with rfl | rfl <;> simp [evaluateConfound, ConfoundStatus.exitCode]

/-- Precedence 4: asymmetric power-cap >= 15 pp voids non-thermally-throttled runs;
    symmetric caps (< 15 pp) remain clean. -/
theorem power_cap_imbalance_gate (capA capB : Int) :
    (Int.natAbs (capA - capB) ≥ 15 →
      evaluateConfound true true false false capA capB = .powerCapConfound ∧
      (evaluateConfound true true false false capA capB).exitCode = 1) ∧
    (Int.natAbs (capA - capB) < 15 →
      evaluateConfound true true false false capA capB = .clean ∧
      (evaluateConfound true true false false capA capB).exitCode = 0) := by
  constructor
  · intro h; simp [evaluateConfound, ConfoundStatus.exitCode, h]
  · intro h
    have hnot : ¬(Int.natAbs (capA - capB) ≥ 15) := by omega
    simp [evaluateConfound, ConfoundStatus.exitCode, hnot]

inductive NonInferiorityVerdict where | nonInferior | inferior | inconclusive deriving DecidableEq, Repr
def zeroDiscordantVerdict (n b c : Nat) (fallback : NonInferiorityVerdict) : NonInferiorityVerdict :=
  if b = 0 && c = 0 && n < 30 then .inconclusive else fallback

/-- Miller (2024) discordant-pair SE radicand numerator `n * (b + c) - (b - c)^2` is always
    non-negative for any contingency table `(a, b, c, d)` with `n = a + b + c + d`, guaranteeing
    `se >= 0`; zero discordant pairs with `n < 30` returns `.inconclusive`. -/
theorem miller_discordant_pair_se (a b c d : Nat) (fallback : NonInferiorityVerdict) :
    let n : Nat := a + b + c + d
    ((b : Int) - (c : Int)) * ((b : Int) - (c : Int)) ≤ (n : Int) * ((b + c : Nat) : Int) ∧
    (b = 0 → c = 0 → n < 30 → zeroDiscordantVerdict n b c fallback = .inconclusive) := by
  intro n; constructor
  · have hbc : ((b : Int) - (c : Int)) * ((b : Int) - (c : Int)) ≤
        ((b + c : Nat) : Int) * ((b + c : Nat) : Int) := by
      have h4 : (0 : Int) ≤ (b : Int) * (c : Int) :=
        Int.mul_nonneg (Int.natCast_nonneg b) (Int.natCast_nonneg c)
      have h1 : ((b + c : Nat) : Int) * ((b + c : Nat) : Int) =
          (b : Int) * b + (b : Int) * c + ((c : Int) * b + (c : Int) * c) := by
        rw [Int.natCast_add, Int.add_mul, Int.mul_add, Int.mul_add, Int.add_assoc]
      have h2 : ((b : Int) - c) * ((b : Int) - c) =
          (b : Int) * b - (b : Int) * c - ((c : Int) * b - (c : Int) * c) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      rw [h1, h2, Int.mul_comm (c : Int) (b : Int)]; omega
    have hle : ((b + c : Nat) : Int) ≤ (n : Int) := by
      change ((b + c : Nat) : Int) ≤ ((a + b + c + d : Nat) : Int); omega
    exact Int.le_trans hbc (Int.mul_le_mul_of_nonneg_right hle (Int.natCast_nonneg (b + c)))
  · intro hb hc hlt; subst hb; subst hc; simp [zeroDiscordantVerdict, hlt]

def speculativeTps (tau tStepMs : Nat) : Option Nat :=
  if tau = 0 || tStepMs = 0 then none else some (1000 * tau / tStepMs)

/-- Non-positive `tau` or `tStepMs` is rejected loudly, and exact throughput pairs satisfy the
    cross-multiplied speedup identity `tps1 * t1 * tau0 = tps0 * t0 * tau1`. -/
theorem speculative_throughput_identity (tau0 tau1 t0 t1 tps0 tps1 : Nat) :
    (tau0 = 0 ∨ t0 = 0 → speculativeTps tau0 t0 = none) ∧
    (tps0 * t0 = 1000 * tau0 → tps1 * t1 = 1000 * tau1 →
      tps1 * t1 * tau0 = tps0 * t0 * tau1) := by
  constructor
  · intro h; rcases h with rfl | rfl <;> simp [speculativeTps]
  · intro h0 h1; rw [h0, h1, Nat.mul_assoc, Nat.mul_comm tau1 tau0, ← Nat.mul_assoc]

def dot : List Int → List Int → Int
  | [], _ | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

def negCol : List Int → List Int
  | [] => []
  | a :: as => (-a) :: negCol as

def colSum : List Int → Int
  | [] => 0
  | a :: as => a + colSum as

def IsPmOne (xs : List Int) : Prop := ∀ x ∈ xs, x = 1 ∨ x = -1

private theorem dot_append (u1 u2 v1 v2 : List Int) (h : u1.length = v1.length) :
    dot (u1 ++ u2) (v1 ++ v2) = dot u1 v1 + dot u2 v2 := by
  induction u1 generalizing v1 with
  | nil => cases v1 with | nil => simp [dot] | cons _ _ => simp at h
  | cons a as ih =>
    cases v1 with
    | nil => simp at h
    | cons b bs =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [dot, ih bs h, Int.add_assoc]

private theorem dot_negCol (u v : List Int) : dot (negCol u) (negCol v) = dot u v := by
  induction u generalizing v with
  | nil => simp [negCol, dot]
  | cons a as ih =>
    cases v with
    | nil => simp [negCol, dot]
    | cons b bs => simp [negCol, dot, Int.neg_mul_neg, ih bs]

private theorem dot_self_pmOne (u : List Int) (hu : IsPmOne u) : dot u u = u.length := by
  induction u with
  | nil => simp [dot]
  | cons a as ih =>
    have ha2 : a * a = 1 := by rcases hu a (List.mem_cons_self ..) with rfl | rfl <;> decide
    simp [dot, ha2, ih (fun x hx => hu x (List.mem_cons_of_mem _ hx))]; omega

private theorem colSum_append (u v : List Int) : colSum (u ++ v) = colSum u + colSum v := by
  induction u with
  | nil => simp [colSum]
  | cons a as ih => simp [colSum, ih, Int.add_assoc]

private theorem colSum_negCol (u : List Int) : colSum (negCol u) = -(colSum u) := by
  induction u with
  | nil => simp [negCol, colSum]
  | cons a as ih => simp [negCol, colSum, ih]; omega

/-- Folded Plackett-Burman exact orthogonality: folding `X_fold = [X; -X]` doubles every inner
    product, sets diagonal entries to `2 * N`, preserves off-diagonal zeros, and zeros column sums. -/
theorem folded_pb_orthogonality (u v : List Int) (hlen : u.length = v.length) (hu : IsPmOne u) :
    dot u u = u.length ∧
    dot (u ++ negCol u) (v ++ negCol v) = 2 * dot u v ∧
    dot (u ++ negCol u) (u ++ negCol u) = 2 * u.length ∧
    colSum (u ++ negCol u) = 0 := by
  have hfold : dot (u ++ negCol u) (v ++ negCol v) = 2 * dot u v := by
    rw [dot_append u (negCol u) v (negCol v) hlen, dot_negCol]; omega
  have hself : dot u u = u.length := dot_self_pmOne u hu
  have hfoldSelf : dot (u ++ negCol u) (u ++ negCol u) = 2 * u.length := by
    rw [dot_append u (negCol u) u (negCol u) rfl, dot_negCol, hself]; omega
  have hsum : colSum (u ++ negCol u) = 0 := by rw [colSum_append, colSum_negCol]; omega
  exact ⟨hself, hfold, hfoldSelf, hsum⟩

end ProvableContracts.Theorems.Rooflab.MeasurementRigor
