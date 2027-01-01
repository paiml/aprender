/-!
# GQA KV-Cache Dimension Fail-Closed Guard (`contracts/gqa-kv-dim-fail-closed-v1.yaml`)

Models `realizar::gguf::inference::attention_gqa::validate_gqa_kv_dims` in pure Lean 4:
- Rejects degenerate KV geometry (`head_dim = 0` or `num_kv_heads = 0`), inconsistent
  stride (`kv_dim ≠ num_kv_heads * head_dim`), non-multiple K/V cache lengths,
  K/V sequence length mismatch, short `current_k`/`current_v`, or short `q`.
- Guarantees in-bounds cache and current-position indexing whenever validation succeeds.
- Zero false positives on valid GQA, empty-cache first-token, and MHA (`num_kv_heads = num_heads`)
  configurations.

Proves both proof obligations (`GKDFC-INV-001` and `GKDFC-INV-002`).

## Not Proved
- IEEE-754 `f32` attention score arithmetic, SIMD dot/axpy numerical accuracy, and
  Rust `Result` / `RealizarError` string formatting (`test_witnessed`).
-/

namespace ProvableContracts.Theorems.Inference.GqaKvDimFailClosed

/-- Dimensions and slice lengths checked by `validate_gqa_kv_dims`. -/
structure GqaDims where
  num_heads : Nat
  num_kv_heads : Nat
  head_dim : Nat
  q_dim : Nat
  kv_dim : Nat
  q_len : Nat
  k_cache_len : Nat
  v_cache_len : Nat
  current_k_len : Nat
  current_v_len : Nat
  deriving DecidableEq, Repr

/-- Exact mathematical specification of consistent GQA KV-cache dimensions. -/
def ValidGqaDims (d : GqaDims) : Prop :=
  d.head_dim > 0 ∧
  d.num_kv_heads > 0 ∧
  d.kv_dim = d.num_kv_heads * d.head_dim ∧
  d.k_cache_len % d.kv_dim = 0 ∧
  d.v_cache_len % d.kv_dim = 0 ∧
  d.k_cache_len = d.v_cache_len ∧
  d.kv_dim ≤ d.current_k_len ∧
  d.kv_dim ≤ d.current_v_len ∧
  d.q_dim ≤ d.q_len

/-- Pure boolean model of `OwnedQuantizedModel::validate_gqa_kv_dims`. -/
def validate_gqa_kv_dims (d : GqaDims) : Bool :=
  if d.head_dim == 0 || d.num_kv_heads == 0 then
    false
  else if d.kv_dim != d.num_kv_heads * d.head_dim then
    false
  else if d.k_cache_len % d.kv_dim != 0 then
    false
  else if d.v_cache_len % d.kv_dim != 0 then
    false
  else if d.k_cache_len != d.v_cache_len then
    false
  else if d.current_k_len < d.kv_dim then
    false
  else if d.current_v_len < d.kv_dim then
    false
  else if d.q_len < d.q_dim then
    false
  else
    true

/-! ## Helper lemmas -/

private theorem validate_iff_valid (d : GqaDims) :
    validate_gqa_kv_dims d = true ↔ ValidGqaDims d := by
  unfold validate_gqa_kv_dims ValidGqaDims
  by_cases h1 : d.head_dim == 0 || d.num_kv_heads == 0
  · simp only [h1, ↓reduceIte, Bool.false_eq_true, false_iff]
    intro ⟨hhd, hkv, _⟩
    simp only [Bool.or_eq_true, beq_iff_eq] at h1
    omega
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    have hhd : d.head_dim > 0 := by
      simp only [Bool.or_eq_true, beq_iff_eq, not_or] at h1; omega
    have hkv : d.num_kv_heads > 0 := by
      simp only [Bool.or_eq_true, beq_iff_eq, not_or] at h1; omega
    by_cases h2 : d.kv_dim != d.num_kv_heads * d.head_dim
    · simp only [h2, ↓reduceIte, Bool.false_eq_true, false_iff]
      intro ⟨_, _, hEq, _⟩
      simp [bne_iff_ne] at h2
      exact h2 hEq
    · simp only [h2, Bool.false_eq_true, ↓reduceIte]
      have hEq : d.kv_dim = d.num_kv_heads * d.head_dim := by
        simpa [bne_iff_ne] using h2
      by_cases h3 : d.k_cache_len % d.kv_dim != 0
      · simp only [h3, ↓reduceIte, Bool.false_eq_true, false_iff]
        intro ⟨_, _, _, hmod, _⟩
        simp [bne_iff_ne] at h3; exact h3 hmod
      · simp only [h3, Bool.false_eq_true, ↓reduceIte]
        have hkm : d.k_cache_len % d.kv_dim = 0 := by simpa [bne_iff_ne] using h3
        by_cases h4 : d.v_cache_len % d.kv_dim != 0
        · simp only [h4, ↓reduceIte, Bool.false_eq_true, false_iff]
          intro ⟨_, _, _, _, hmod, _⟩
          simp [bne_iff_ne] at h4; exact h4 hmod
        · simp only [h4, Bool.false_eq_true, ↓reduceIte]
          have hvm : d.v_cache_len % d.kv_dim = 0 := by simpa [bne_iff_ne] using h4
          by_cases h5 : d.k_cache_len != d.v_cache_len
          · simp only [h5, ↓reduceIte, Bool.false_eq_true, false_iff]
            intro ⟨_, _, _, _, _, heq, _⟩
            simp [bne_iff_ne] at h5; exact h5 heq
          · simp only [h5, Bool.false_eq_true, ↓reduceIte]
            have hkeq : d.k_cache_len = d.v_cache_len := by simpa [bne_iff_ne] using h5
            by_cases h6 : d.current_k_len < d.kv_dim
            · simp only [h6, ↓reduceIte, Bool.false_eq_true, false_iff]
              intro ⟨_, _, _, _, _, _, hck, _⟩; omega
            · simp only [h6, ↓reduceIte]
              by_cases h7 : d.current_v_len < d.kv_dim
              · simp only [h7, ↓reduceIte, Bool.false_eq_true, false_iff]
                intro ⟨_, _, _, _, _, _, _, hcv, _⟩; omega
              · simp only [h7, ↓reduceIte]
                by_cases h8 : d.q_len < d.q_dim
                · simp only [h8, ↓reduceIte, Bool.false_eq_true, false_iff]
                  intro ⟨_, _, _, _, _, _, _, _, hq⟩; omega
                · simp only [h8, ↓reduceIte, true_iff]
                  exact ⟨hhd, hkv, hEq, hkm, hvm, hkeq, by omega, by omega, by omega⟩

private theorem head_slice_in_kv_dim {num_kv_heads head_dim kv_head : Nat}
    (hkv : kv_head < num_kv_heads) :
    kv_head * head_dim + head_dim ≤ num_kv_heads * head_dim := by
  have h1 : kv_head + 1 ≤ num_kv_heads := hkv
  calc
    kv_head * head_dim + head_dim = (kv_head + 1) * head_dim := by
      rw [Nat.add_mul, Nat.one_mul]
    _ ≤ num_kv_heads * head_dim := Nat.mul_le_mul_right head_dim h1

/-! ## Contract-bound theorems (`GKDFC-INV-001` and `GKDFC-INV-002`) -/

/-- `GKDFC-INV-001` & `kv_dim_consistency`: Fail-closed characterization — `validate_gqa_kv_dims`
    returns `true` if and only if every `ValidGqaDims` invariant holds, returns `false` on any
    violation, and guarantees in-bounds cache and current-position K/V slice indexing whenever
    valid. -/
theorem gqa_kv_dim_reject_on_violation (d : GqaDims) :
    (validate_gqa_kv_dims d = true ↔ ValidGqaDims d) ∧
    (¬ ValidGqaDims d → validate_gqa_kv_dims d = false) ∧
    (ValidGqaDims d → ∀ pos kv_head,
      pos < d.k_cache_len / d.kv_dim →
      kv_head < d.num_kv_heads →
      pos * d.kv_dim + kv_head * d.head_dim + d.head_dim ≤ d.k_cache_len ∧
      kv_head * d.head_dim + d.head_dim ≤ d.current_k_len ∧
      kv_head * d.head_dim + d.head_dim ≤ d.current_v_len) := by
  refine ⟨validate_iff_valid d, ?_, ?_⟩
  · intro hnot
    cases hv : validate_gqa_kv_dims d
    · rfl
    · exact absurd ((validate_iff_valid d).mp hv) hnot
  · intro hval pos kv_head hpos hkh
    rcases hval with ⟨_, _, hEq, hkm, _, _, hck, hcv, _⟩
    have hhead : kv_head * d.head_dim + d.head_dim ≤ d.kv_dim := by
      rw [hEq]
      exact head_slice_in_kv_dim hkh
    have hcache : (pos + 1) * d.kv_dim ≤ d.k_cache_len := by
      have h1 : pos + 1 ≤ d.k_cache_len / d.kv_dim := hpos
      calc
        (pos + 1) * d.kv_dim ≤ (d.k_cache_len / d.kv_dim) * d.kv_dim :=
          Nat.mul_le_mul_right d.kv_dim h1
        _ = d.k_cache_len := by
          have hdiv := Nat.div_add_mod d.k_cache_len d.kv_dim
          rw [hkm, Nat.add_zero, Nat.mul_comm] at hdiv
          exact hdiv
    refine ⟨?_, Nat.le_trans hhead hck, Nat.le_trans hhead hcv⟩
    have hstep : pos * d.kv_dim + d.kv_dim = (pos + 1) * d.kv_dim := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- `GKDFC-INV-002`: Zero false positives — every consistent GQA configuration passes
    `validate_gqa_kv_dims`, including the empty-cache first-token case (`cache_len = 0`)
    and the degenerate MHA case (`num_kv_heads = num_heads`). -/
theorem gqa_kv_dim_no_false_positive (d : GqaDims) :
    (ValidGqaDims d → validate_gqa_kv_dims d = true) ∧
    (∀ num_heads num_kv_heads head_dim q_dim q_len ck cv,
      head_dim > 0 → num_kv_heads > 0 →
      num_kv_heads * head_dim ≤ ck →
      num_kv_heads * head_dim ≤ cv →
      q_dim ≤ q_len →
      validate_gqa_kv_dims
        { num_heads, num_kv_heads, head_dim, q_dim,
          kv_dim := num_kv_heads * head_dim,
          q_len, k_cache_len := 0, v_cache_len := 0,
          current_k_len := ck, current_v_len := cv } = true) ∧
    (∀ num_heads head_dim seq q_len ck cv,
      head_dim > 0 → num_heads > 0 →
      num_heads * head_dim ≤ q_len →
      num_heads * head_dim ≤ ck →
      num_heads * head_dim ≤ cv →
      validate_gqa_kv_dims
        { num_heads, num_kv_heads := num_heads, head_dim,
          q_dim := num_heads * head_dim,
          kv_dim := num_heads * head_dim,
          q_len,
          k_cache_len := seq * (num_heads * head_dim),
          v_cache_len := seq * (num_heads * head_dim),
          current_k_len := ck, current_v_len := cv } = true) := by
  refine ⟨(validate_iff_valid d).mpr, ?_, ?_⟩
  · intro num_heads num_kv_heads head_dim q_dim q_len ck cv hhd hkv hck hcv hq
    rw [validate_iff_valid]
    exact ⟨hhd, hkv, rfl, Nat.zero_mod _, Nat.zero_mod _, rfl, hck, hcv, hq⟩
  · intro num_heads head_dim seq q_len ck cv hhd hnh hq hck hcv
    rw [validate_iff_valid]
    exact ⟨hhd, hnh, rfl, Nat.mul_mod_left seq _, Nat.mul_mod_left seq _, rfl, hck, hcv, hq⟩

end ProvableContracts.Theorems.Inference.GqaKvDimFailClosed
