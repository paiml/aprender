/-!
# Coupled Roofline Model v2

Mathlib-free Lean 4 core proofs for `contracts/roofline-model-v1.yaml`.
-/

namespace ProvableContracts.Theorems.Rooflab.RooflineV2

def modelBytes (totalParams bitsPerWeight : Nat) : Nat :=
  totalParams * bitsPerWeight / 8

def gdnStateBytes (numGdnLayers stateBytesPerLayer : Nat) : Nat :=
  2 * numGdnLayers * stateBytesPerLayer

inductive Bottleneck where
  | memoryBound | computeBound
  deriving DecidableEq, Repr

def classifyBottleneck (bwCeiling computeCeiling : Nat) : Bottleneck :=
  if bwCeiling < computeCeiling then .memoryBound else .computeBound

def coupledCeiling (bw comp graph p2 : Nat) : Nat :=
  min bw (min comp (min graph p2))

/-- Exact rational comparison `a / b ≤ c / d` (`b, d > 0`) via `a * d ≤ c * b`. -/
def ratLe (a b c d : Nat) : Prop := a * d ≤ c * b

private theorem div_le_div_of_le_of_le {a c b d : Nat} (hac : a ≤ c) (hbd : d ≤ b) (hd : 0 < d) :
    a / b ≤ c / d :=
  Nat.le_trans (Nat.div_le_div_right hac) (Nat.div_le_div_left hbd hd)

/-- GDN recurrent state traffic counts both load and store (`2 * layers * bytesPerLayer`)
    and is monotone in both arguments. -/
theorem gdn_recurrent_state_bytes (l1 l2 b1 b2 : Nat) (hl : l1 ≤ l2) (hb : b1 ≤ b2) :
    gdnStateBytes l1 b1 = l1 * b1 + l1 * b1 ∧
    gdnStateBytes l1 b1 ≤ gdnStateBytes l2 b2 := by
  constructor
  · simp only [gdnStateBytes, Nat.two_mul, Nat.add_mul]
  · simp only [gdnStateBytes]; exact Nat.mul_le_mul (Nat.mul_le_mul_left 2 hl) hb

/-- P2 DRAM ceiling tightens nominal bandwidth ceiling when `p2Bw ≤ nomBw` and state bytes >= 0,
    and decreases monotonically as `kvBytes` or `gdnBytes` increases. -/
theorem p2_dram_ceiling (p2Bw nomBw modelB kv1 kv2 gdn1 gdn2 : Nat)
    (hm : 0 < modelB) (hbw : p2Bw ≤ nomBw) (hkv : kv1 ≤ kv2) (hgdn : gdn1 ≤ gdn2) :
    0 < modelB + kv1 + gdn1 ∧
    ratLe (p2Bw * 1000000000) (modelB + kv1 + gdn1) (nomBw * 1000000000) modelB ∧
    (p2Bw * 1000000000) / (modelB + kv1 + gdn1) ≤ (nomBw * 1000000000) / modelB ∧
    (p2Bw * 1000000000) / (modelB + kv2 + gdn2) ≤ (p2Bw * 1000000000) / (modelB + kv1 + gdn1) := by
  have hden1 : 0 < modelB + kv1 + gdn1 := by omega
  refine ⟨hden1, ?_, ?_, ?_⟩
  · exact Nat.mul_le_mul (Nat.mul_le_mul_right _ hbw) (by omega)
  · exact div_le_div_of_le_of_le (Nat.mul_le_mul_right _ hbw) (by omega) hm
  · exact div_le_div_of_le_of_le (Nat.le_refl _) (by omega) hden1

/-- CUDA Graph + Host ceiling is positive for `tDram > 0`, bounded above by `1000 / tDram`,
    strictly tighter for positive launch/sync overhead, and monotone in both overhead terms. -/
theorem graph_host_ceiling (tDram tLaunch1 tLaunch2 tSync1 tSync2 : Nat)
    (hd : 0 < tDram) (hl : tLaunch1 ≤ tLaunch2) (hs : tSync1 ≤ tSync2) :
    0 < tDram + tLaunch1 + tSync1 ∧
    ratLe 1000 (tDram + tLaunch1 + tSync1) 1000 tDram ∧
    1000 / (tDram + tLaunch1 + tSync1) ≤ 1000 / tDram ∧
    1000 / (tDram + tLaunch2 + tSync2) ≤ 1000 / (tDram + tLaunch1 + tSync1) ∧
    ((0 < tLaunch1 ∨ 0 < tSync1) → 1000 * tDram < 1000 * (tDram + tLaunch1 + tSync1)) := by
  have hden1 : 0 < tDram + tLaunch1 + tSync1 := by omega
  refine ⟨hden1, by unfold ratLe; omega, ?_, ?_, by intro _; omega⟩
  · exact div_le_div_of_le_of_le (Nat.le_refl _) (by omega) hd
  · exact div_le_div_of_le_of_le (Nat.le_refl _) (by omega) hden1

/-- RM71BC-BND-001: Bandwidth and compute ceilings are strictly positive for valid inputs. -/
theorem rm71bc_bnd_001 (bwNum bwDen compNum compDen : Nat)
    (hbwN : 0 < bwNum) (hbwD : 0 < bwDen) (hcN : 0 < compNum) (hcD : 0 < compDen) :
    0 < bwNum * 1000000000 ∧ 0 < bwDen ∧ 0 < compNum ∧ 0 < compDen ∧
    (bwDen ≤ bwNum → 0 < bwNum / bwDen) ∧
    (compDen ≤ compNum → 0 < compNum / compDen) :=
  ⟨by omega, hbwD, hcN, hcD, fun h => Nat.div_pos h hbwD, fun h => Nat.div_pos h hcD⟩

/-- RM71BC-INV-002: `bwCeiling < computeCeiling` iff the system is classified as memory-bound. -/
theorem rm71bc_inv_002 (bwCeiling computeCeiling : Nat) :
    bwCeiling < computeCeiling ↔ classifyBottleneck bwCeiling computeCeiling = .memoryBound := by
  unfold classifyBottleneck; split <;> simp_all

/-- RM71BC-BND-003: Throughput bounded by coupled ceiling never exceeds `min(bw, compute)`
    nor any individual physical/host ceiling. -/
theorem rm71bc_bnd_003 (throughput bw comp graph p2 : Nat)
    (h : throughput ≤ coupledCeiling bw comp graph p2) :
    throughput ≤ min bw comp ∧
    throughput ≤ bw ∧ throughput ≤ comp ∧ throughput ≤ graph ∧ throughput ≤ p2 := by
  unfold coupledCeiling at h; omega

/-- RM71BC-MON-004: More parameters at the same quantization yields at least as many bytes
    and a bandwidth ceiling no higher than the smaller model. -/
theorem rm71bc_mon_004 (p1 p2 bpw bwNum : Nat) (hp : p1 ≤ p2) (hpos : 0 < modelBytes p1 bpw) :
    modelBytes p1 bpw ≤ modelBytes p2 bpw ∧
    ratLe bwNum (modelBytes p2 bpw) bwNum (modelBytes p1 bpw) ∧
    bwNum / modelBytes p2 bpw ≤ bwNum / modelBytes p1 bpw := by
  have hmb : modelBytes p1 bpw ≤ modelBytes p2 bpw :=
    Nat.div_le_div_right (Nat.mul_le_mul_right bpw hp)
  exact ⟨hmb, Nat.mul_le_mul_left bwNum hmb, div_le_div_of_le_of_le (Nat.le_refl _) hmb hpos⟩

def rooflineScalar : List (Nat × Nat × Nat × Nat) → List Nat
  | [] => []
  | (bw, comp, graph, p2) :: rest => coupledCeiling bw comp graph p2 :: rooflineScalar rest

def rooflineSimd (xs : List (Nat × Nat × Nat × Nat)) : List Nat :=
  xs.map fun (bw, comp, graph, p2) => coupledCeiling bw comp graph p2

/-- RM71BC-EQ-005: SIMD roofline evaluation matches scalar evaluation exactly (zero tolerance). -/
theorem rm71bc_eq_005 (xs : List (Nat × Nat × Nat × Nat)) :
    rooflineSimd xs = rooflineScalar xs := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    rcases x with ⟨bw, comp, graph, p2⟩
    simp [rooflineSimd, rooflineScalar, ← ih]

/-- RM71BC-BND-006: P2 DRAM ceiling tightens nominal bandwidth ceiling for `p2Bw ≤ nomBw`. -/
theorem rm71bc_bnd_006 (p2Bw nomBw modelB kvBytes gdnBytes : Nat)
    (hm : 0 < modelB) (hbw : p2Bw ≤ nomBw) :
    ratLe (p2Bw * 1000000000) (modelB + kvBytes + gdnBytes) (nomBw * 1000000000) modelB ∧
    (p2Bw * 1000000000) / (modelB + kvBytes + gdnBytes) ≤ (nomBw * 1000000000) / modelB := by
  have h := p2_dram_ceiling p2Bw nomBw modelB kvBytes kvBytes gdnBytes gdnBytes hm hbw
    (Nat.le_refl _) (Nat.le_refl _)
  exact ⟨h.2.1, h.2.2.1⟩

/-- RM71BC-BND-007: Graph+Host ceiling is positive and bounded above by `1000 / tDram`. -/
theorem rm71bc_bnd_007 (tDram tLaunch tSync : Nat) (hd : 0 < tDram) :
    0 < tDram + tLaunch + tSync ∧
    ratLe 1000 (tDram + tLaunch + tSync) 1000 tDram ∧
    1000 / (tDram + tLaunch + tSync) ≤ 1000 / tDram := by
  have h := graph_host_ceiling tDram tLaunch tLaunch tSync tSync hd (Nat.le_refl _) (Nat.le_refl _)
  exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- RM71BC-INV-008: GDN recurrent state traffic counts both read and write per decode step. -/
theorem rm71bc_inv_008 (numGdnLayers stateBytesPerLayer : Nat) :
    gdnStateBytes numGdnLayers stateBytesPerLayer =
      2 * numGdnLayers * stateBytesPerLayer ∧
    gdnStateBytes numGdnLayers stateBytesPerLayer =
      numGdnLayers * stateBytesPerLayer + numGdnLayers * stateBytesPerLayer :=
  ⟨rfl, (gdn_recurrent_state_bytes numGdnLayers numGdnLayers stateBytesPerLayer stateBytesPerLayer
    (Nat.le_refl _) (Nat.le_refl _)).1⟩

end ProvableContracts.Theorems.Rooflab.RooflineV2
