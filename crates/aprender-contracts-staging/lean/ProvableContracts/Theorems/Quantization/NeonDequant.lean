/-!
# NEON Dequantization Correctness (Q4K, Q6K, Q8_0)
Contract: `contracts/trueno/neon-dequant-v1.yaml` (`ND-INV-001`, `ND-INV-002`, `ND-EQ-003`).
Models Q4_K (`dequantize_q4k_to_f32`), Q6_K (`extract_q6k_scalar`), and Q8_0 dequantization in pure Lean 4 core.
-/
namespace ProvableContracts.Theorems.Quantization.NeonDequant
abbrev Vec4 (α : Type) := Fin 4 → α
def vdupq {α : Type} (x : α) : Vec4 α := fun _ => x
def vandq (a b : Vec4 UInt8) : Vec4 UInt8 := fun i => a i &&& b i
def vshrq (a : Vec4 UInt8) (s : UInt8) : Vec4 UInt8 := fun i => a i >>> s
def vshlq (a : Vec4 UInt8) (s : UInt8) : Vec4 UInt8 := fun i => a i <<< s
def vorrq (a b : Vec4 UInt8) : Vec4 UInt8 := fun i => a i ||| b i
def vfmaq (acc a b : Vec4 Int) : Vec4 Int := fun i => acc i + a i * b i
def vec4ToList {α : Type} (v : Vec4 α) : List α := [v 0, v 1, v 2, v 3]
structure Q4KBlock where
  scale : Int
  minVal : Int
  qs : List UInt8
def dequantQ4kElem (scale minVal : Int) (nibble : UInt8) : Int :=
  scale * ((nibble &&& (0x0F : UInt8)).toNat : Int) - minVal
def dequantQ4kBlock (b : Q4KBlock) : List Int :=
  b.qs.flatMap fun byte =>
    [dequantQ4kElem b.scale b.minVal (byte &&& (0x0F : UInt8)),
     dequantQ4kElem b.scale b.minVal (byte >>> (4 : UInt8))]
/-- `ND-INV-001`: Q4_K block produces non-zero output when `scale ≠ 0` and either `minVal = 0` with
    a non-zero byte, or two bytes carry distinct low nibbles (plus exact cancellation witness). -/
theorem NeonQ4kDequant (b : Q4KBlock) (hs : b.scale ≠ 0) :
    (((b.minVal = 0 ∧ ∃ byte ∈ b.qs, byte ≠ 0) ∨
      (∃ b₁ ∈ b.qs, ∃ b₂ ∈ b.qs, (b₁ &&& (0x0F : UInt8)) ≠ (b₂ &&& (0x0F : UInt8)))) →
      ∃ v ∈ dequantQ4kBlock b, v ≠ 0) ∧
    (∃ (s m : Int) (nib : UInt8), s ≠ 0 ∧ (nib &&& (0x0F : UInt8)) ≠ 0 ∧ dequantQ4kElem s m nib = 0) := by
  have hu8 : ∀ {x y : UInt8}, x.toNat = y.toNat → x = y := fun h => UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h)
  have h0f : ∀ x : UInt8, (x &&& (0x0F : UInt8)).toNat = x.toNat % 16 := fun x => by
    simpa [UInt8.toNat_and] using Nat.and_two_pow_sub_one_eq_mod x.toNat 4
  have hshr : ∀ x : UInt8, (x >>> (4 : UInt8)).toNat = x.toNat / 16 := fun x => by
    simp [UInt8.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  have hid0f : ∀ x : UInt8, (x &&& (0x0F : UInt8)) &&& (0x0F : UInt8) = x &&& (0x0F : UInt8) :=
    fun x => hu8 (by rw [h0f, h0f]; omega)
  have hshr0f : ∀ x : UInt8, (x >>> (4 : UInt8)) &&& (0x0F : UInt8) = x >>> (4 : UInt8) :=
    fun x => hu8 (by rw [h0f, hshr]; have := UInt8.toNat_lt x; omega)
  refine ⟨fun hw => ?_, ⟨1, 3, 3, by decide, by decide, by decide⟩⟩
  have hnc : ∀ byte ∈ b.qs, b.scale * ((byte &&& (0x0F : UInt8)).toNat : Int) ≠ b.minVal ∨
      b.scale * ((byte >>> (4 : UInt8)).toNat : Int) ≠ b.minVal → ∃ v ∈ dequantQ4kBlock b, v ≠ 0 := by
    intro byte hmem h; rcases h with hlo | hhi
    · exact ⟨dequantQ4kElem b.scale b.minVal (byte &&& 0x0F), List.mem_flatMap.mpr ⟨byte, hmem, by simp⟩,
        by simp only [dequantQ4kElem, hid0f]; omega⟩
    · exact ⟨dequantQ4kElem b.scale b.minVal (byte >>> 4), List.mem_flatMap.mpr ⟨byte, hmem, by simp⟩,
        by simp only [dequantQ4kElem, hshr0f]; omega⟩
  rcases hw with ⟨hmin, byte, hmem, hnz⟩ | ⟨b₁, hm₁, b₂, hm₂, hdiff⟩
  · have hpos : (byte &&& (0x0F : UInt8)).toNat ≠ 0 ∨ (byte >>> (4 : UInt8)).toNat ≠ 0 := by
      rw [h0f, hshr]; by_cases h1 : byte.toNat % 16 = 0
      · exact Or.inr fun h2 => hnz (hu8 (by change byte.toNat = 0; omega))
      · exact Or.inl h1
    rcases hpos with hlo | hhi
    · exact hnc byte hmem (Or.inl fun hm => Or.elim (Int.mul_eq_zero.mp (by rw [hm, hmin])) hs (by omega))
    · exact hnc byte hmem (Or.inr fun hm => Or.elim (Int.mul_eq_zero.mp (by rw [hm, hmin])) hs (by omega))
  · by_cases h1 : b.scale * ((b₁ &&& (0x0F : UInt8)).toNat : Int) = b.minVal
    · refine hnc b₂ hm₂ (Or.inl fun h2 => ?_)
      have hmul : b.scale * (((b₁ &&& (0x0F : UInt8)).toNat : Int) - ((b₂ &&& (0x0F : UInt8)).toNat : Int)) = 0 := by
        rw [Int.mul_sub, h1, h2, Int.sub_self]
      exact Or.elim (Int.mul_eq_zero.mp hmul) hs (fun h => hdiff (hu8 (by omega)))
    · exact hnc b₁ hm₁ (Or.inl h1)
def extractQ6kRaw (ql qh : UInt8) : UInt8 :=
  (ql &&& (0x0F : UInt8)) ||| ((qh &&& (0x03 : UInt8)) <<< (4 : UInt8))
def extractQ6k (ql qh : UInt8) : Int := ((extractQ6kRaw ql qh).toNat : Int) - 32
/-- `ND-INV-002`: Q6_K 6-bit extraction always lies in `[-32, 31]` and is bijective onto `[-32, 31]`. -/
theorem NeonQ6kDequant (ql qh : UInt8) :
    (-32 ≤ extractQ6k ql qh ∧ extractQ6k ql qh ≤ 31) ∧
    (∀ ql₂ qh₂, extractQ6k ql qh = extractQ6k ql₂ qh₂ ↔
      ql &&& (0x0F : UInt8) = ql₂ &&& (0x0F : UInt8) ∧ qh &&& (0x03 : UInt8) = qh₂ &&& (0x03 : UInt8)) ∧
    (∀ v : Int, -32 ≤ v → v ≤ 31 → ∃ a b : UInt8, extractQ6k a b = v) := by
  have hu8 : ∀ {x y : UInt8}, x.toNat = y.toNat → x = y := fun h => UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h)
  have h0f : ∀ x : UInt8, (x &&& (0x0F : UInt8)).toNat = x.toNat % 16 := fun x => by
    simpa [UInt8.toNat_and] using Nat.and_two_pow_sub_one_eq_mod x.toNat 4
  have h03 : ∀ x : UInt8, (x &&& (0x03 : UInt8)).toNat = x.toNat % 4 := fun x => by
    simpa [UInt8.toNat_and] using Nat.and_two_pow_sub_one_eq_mod x.toNat 2
  have hadd : ∀ a b : UInt8, (extractQ6kRaw a b).toNat = (a &&& (0x0F : UInt8)).toNat + 16 * (b &&& (0x03 : UInt8)).toNat := by
    intro a b
    have hfin : ∀ (x : Fin 16) (y : Fin 4), ((UInt8.ofNat x.val) ||| ((UInt8.ofNat y.val) <<< (4 : UInt8))).toNat = x.val + 16 * y.val := by decide
    have ha : (a &&& (0x0F : UInt8)).toNat < 16 := by rw [h0f]; omega
    have hb : (b &&& (0x03 : UInt8)).toNat < 4 := by rw [h03]; omega
    have hql : UInt8.ofNat (a &&& (0x0F : UInt8)).toNat = a &&& (0x0F : UInt8) := hu8 (Nat.mod_eq_of_lt (by omega))
    have hqh : UInt8.ofNat (b &&& (0x03 : UInt8)).toNat = b &&& (0x03 : UInt8) := hu8 (Nat.mod_eq_of_lt (by omega))
    simpa only [extractQ6kRaw, hql, hqh] using hfin ⟨_, ha⟩ ⟨_, hb⟩
  refine ⟨by have h := hadd ql qh; rw [h0f, h03] at h; simp only [extractQ6k]; omega, ?_, ?_⟩
  · intro ql₂ qh₂; constructor
    · intro heq
      have hraw : (extractQ6kRaw ql qh).toNat = (extractQ6kRaw ql₂ qh₂).toNat := by simp only [extractQ6k] at heq; omega
      rw [hadd, hadd] at hraw
      have ha₁ : (ql &&& (0x0F : UInt8)).toNat < 16 := by rw [h0f]; omega
      have ha₂ : (ql₂ &&& (0x0F : UInt8)).toNat < 16 := by rw [h0f]; omega
      exact ⟨hu8 (by omega), hu8 (by omega)⟩
    · rintro ⟨h1, h2⟩; simp only [extractQ6k, extractQ6kRaw, h1, h2]
  · intro v hlo hhi
    have hsur : ∀ n : Fin 64, (extractQ6kRaw (UInt8.ofNat (n.val % 16)) (UInt8.ofNat (n.val / 16))).toNat = n.val := by decide
    let n : Fin 64 := ⟨(v + 32).toNat, by omega⟩
    exact ⟨UInt8.ofNat (n.val % 16), UInt8.ofNat (n.val / 16), by simp only [extractQ6k, hsur n, n]; omega⟩
def signExtendI8 (b : UInt8) : Int := if b.toNat < 128 then (b.toNat : Int) else (b.toNat : Int) - 256
inductive QuantBlock where
  | q4k (scale minVal : Int) (qs : Vec4 UInt8)
  | q6k (scale : Int) (ql qh : Vec4 UInt8)
  | q8_0 (scale : Int) (qs : Vec4 UInt8)
def dequantScalar : QuantBlock → List Int
  | .q4k s m qs => vec4ToList (fun i => dequantQ4kElem s m (qs i &&& 0x0F)) ++ vec4ToList (fun i => dequantQ4kElem s m (qs i >>> 4))
  | .q6k s ql qh => vec4ToList (fun i => s * extractQ6k (ql i) (qh i))
  | .q8_0 s qs => vec4ToList (fun i => s * signExtendI8 (qs i))
def dequantNeon : QuantBlock → List Int
  | .q4k s m qs => vec4ToList (vfmaq (vdupq (-m)) (vdupq s) (fun i => ((vandq qs (vdupq 0x0F) i).toNat : Int))) ++
      vec4ToList (vfmaq (vdupq (-m)) (vdupq s) (fun i => ((vshrq qs 4 i).toNat : Int)))
  | .q6k s ql qh => vec4ToList (vfmaq (vdupq 0) (vdupq s) (fun i => ((vorrq (vandq ql (vdupq 0x0F)) (vshlq (vandq qh (vdupq 0x03)) 4) i).toNat : Int) - 32))
  | .q8_0 s qs => vec4ToList (vfmaq (vdupq 0) (vdupq s) (fun i => signExtendI8 (qs i)))
/-- `ND-EQ-003`: NEON lane-wise dequantization equals scalar element-for-element across `{Q4K, Q6K, Q8_0}`. -/
theorem NeonScalarEquivalence (b : QuantBlock) : dequantNeon b = dequantScalar b := by
  have hu8 : ∀ {x y : UInt8}, x.toNat = y.toNat → x = y := fun h => UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h)
  have h0f : ∀ x : UInt8, (x &&& (0x0F : UInt8)).toNat = x.toNat % 16 := fun x => by
    simpa [UInt8.toNat_and] using Nat.and_two_pow_sub_one_eq_mod x.toNat 4
  have hshr : ∀ x : UInt8, (x >>> (4 : UInt8)).toNat = x.toNat / 16 := fun x => by
    simp [UInt8.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  have hid0f : ∀ x : UInt8, (x &&& (0x0F : UInt8)) &&& (0x0F : UInt8) = x &&& (0x0F : UInt8) := fun x => hu8 (by rw [h0f, h0f]; omega)
  have hshr0f : ∀ x : UInt8, (x >>> (4 : UInt8)) &&& (0x0F : UInt8) = x >>> (4 : UInt8) := fun x => hu8 (by rw [h0f, hshr]; have := UInt8.toNat_lt x; omega)
  cases b with
  | q4k s m qs => simp only [dequantNeon, dequantScalar, dequantQ4kElem, vec4ToList, vfmaq, vdupq, vandq, vshrq, hid0f, hshr0f, Int.sub_eq_add_neg, Int.add_comm]
  | q6k s ql qh => simp only [dequantNeon, dequantScalar, extractQ6k, extractQ6kRaw, vec4ToList, vfmaq, vdupq, vorrq, vandq, vshlq, Int.zero_add]
  | q8_0 s qs => simp only [dequantNeon, dequantScalar, vec4ToList, vfmaq, vdupq, Int.zero_add]
end ProvableContracts.Theorems.Quantization.NeonDequant
