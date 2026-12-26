/-!
# APR Model Security — AEAD Roundtrip, Tamper Rejection, Manifest Integrity, KDF Framing
Pure Lean 4 core model of `apr-model-security-v1` (`aprender-registry::crypto`, `apr_cli::commands::publish`).
-/
namespace ProvableContracts.Theorems.Security.AprModelSecurity
abbrev Bytes := List UInt8
structure AeadEnvelope where
  nonce : Bytes
  ct : Bytes
  tag : Bytes
  deriving DecidableEq
structure Argon2Params where
  memoryCostKiB : Nat
  timeCost : Nat
  parallelism : Nat
  deriving DecidableEq
def defaultArgon2Params : Argon2Params := ⟨65536, 3, 4⟩
def paramsMeetMinimum (p : Argon2Params) : Prop := p.memoryCostKiB ≥ 65536 ∧ p.timeCost ≥ 3 ∧ p.parallelism ≥ 1
def validateArgon2Params (p : Argon2Params) : Bool := decide (p.memoryCostKiB ≥ 65536 ∧ p.timeCost ≥ 3 ∧ p.parallelism ≥ 1)
def frameKdfInput (pw salt : Bytes) (p : Argon2Params) : List Nat :=
  p.memoryCostKiB :: p.timeCost :: p.parallelism :: pw.length :: (pw.map UInt8.toNat ++ (salt.length :: salt.map UInt8.toNat))
def xorStream (ks : Nat → UInt8) : Nat → Bytes → Bytes
  | _, [] => []
  | i, b :: bs => (b ^^^ ks i) :: xorStream ks (i + 1) bs
def aeadEncrypt (ks : Bytes → Bytes → Nat → UInt8) (mac : Bytes → Bytes → Bytes → Bytes) (pt key nonce : Bytes) : AeadEnvelope :=
  let ct := xorStream (ks key nonce) 0 pt; { nonce := nonce, ct := ct, tag := mac key nonce ct }
def wireLen (env : AeadEnvelope) : Nat := env.nonce.length + env.ct.length + env.tag.length
def aeadDecrypt (ks : Bytes → Bytes → Nat → UInt8) (mac : Bytes → Bytes → Bytes → Bytes) (env : AeadEnvelope) (key : Bytes) : Option Bytes :=
  if env.tag = mac key env.nonce env.ct then some (xorStream (ks key env.nonce) 0 env.ct) else none
def tamperByte : Bytes → Nat → UInt8 → Bytes
  | [], _, _ => []
  | b :: bs, 0, m => (b ^^^ m) :: bs
  | b :: bs, i + 1, m => b :: tamperByte bs i m
def publishManifest (hash : Bytes → Bytes) (tensors : List Bytes) : List Bytes := tensors.map hash
def verifyManifest (hash : Bytes → Bytes) (manifest tensors : List Bytes) : Bool := decide (manifest = tensors.map hash)
/-- AMS-RT-001: AEAD roundtrip is byte-exact, preserves payload length, and frames 12+16 bytes. -/
theorem encryption_roundtrip (ks : Bytes → Bytes → Nat → UInt8) (mac : Bytes → Bytes → Bytes → Bytes)
    (pt key nonce : Bytes) : let env := aeadEncrypt ks mac pt key nonce
    aeadDecrypt ks mac env key = some pt ∧ env.ct.length = pt.length ∧
    (nonce.length = 12 → env.tag.length = 16 → wireLen env = pt.length + 28) := by
  have hinv : ∀ (f : Nat → UInt8) i bs, xorStream f i (xorStream f i bs) = bs := by
    intro f i bs; induction bs generalizing i with
    | nil => rfl | cons b bs ih => simp only [xorStream, UInt8.xor_assoc, UInt8.xor_self, UInt8.xor_zero, ih]
  have hlen : ∀ (f : Nat → UInt8) i bs, (xorStream f i bs).length = bs.length := by
    intro f i bs; induction bs generalizing i with | nil => rfl | cons b bs ih => simp only [xorStream, List.length_cons, ih]
  intro env; refine ⟨by simp only [env, aeadDecrypt, aeadEncrypt, ite_true, hinv], hlen (ks key nonce) 0 pt,
    fun hn ht => by simp only [wireLen, ht]; simp only [env, aeadEncrypt, hn, hlen]; omega⟩
/-- AMS-INV-002: Non-vacuous 16B tag tamper rejection; ct, 12B nonce, and wrong-key tamper rejection. -/
theorem authentication_integrity (ks : Bytes → Bytes → Nat → UInt8) (mac : Bytes → Bytes → Bytes → Bytes)
    (pt key nonce : Bytes) (m : UInt8) (hm : m ≠ 0) (hnonce : nonce.length = 12)
    (htag : (mac key nonce (xorStream (ks key nonce) 0 pt)).length = 16) :
    let env := aeadEncrypt ks mac pt key nonce
    (∀ i < 16, aeadDecrypt ks mac { env with tag := tamperByte env.tag i m } key = none) ∧
    (∀ i < pt.length, let ct' := tamperByte env.ct i m
      ct' ≠ env.ct ∧ (mac key env.nonce ct' ≠ env.tag → aeadDecrypt ks mac { env with ct := ct' } key = none)) ∧
    (∀ i < 12, let n' := tamperByte env.nonce i m
      n' ≠ env.nonce ∧ (mac key n' env.ct ≠ env.tag → aeadDecrypt ks mac { env with nonce := n' } key = none)) ∧
    (∀ key', mac key' env.nonce env.ct ≠ env.tag → aeadDecrypt ks mac env key' = none) := by
  have hne : ∀ (bs : Bytes) i, i < bs.length → tamperByte bs i m ≠ bs := by
    intro bs i hi; induction bs generalizing i with
    | nil => simp at hi
    | cons b bs ih => cases i with
      | zero => intro h; have h1 : b ^^^ (b ^^^ m) = b ^^^ b := congrArg (b ^^^ ·) (List.cons.inj h).1; rw [← UInt8.xor_assoc, UInt8.xor_self, UInt8.zero_xor] at h1; exact hm h1
      | succ i => intro h; exact ih i (Nat.lt_of_succ_lt_succ hi) (List.cons.inj h).2
  have hlen : ∀ (f : Nat → UInt8) i bs, (xorStream f i bs).length = bs.length := by
    intro f i bs; induction bs generalizing i with | nil => rfl | cons b bs ih => simp only [xorStream, List.length_cons, ih]
  intro env; have hct : env.ct.length = pt.length := hlen (ks key nonce) 0 pt
  exact ⟨fun i hi => by simp only [aeadDecrypt]; exact if_neg (hne env.tag i (by simpa [env, aeadEncrypt, htag] using hi)),
         fun i hi => ⟨hne env.ct i (hct ▸ hi), fun h => by simp only [aeadDecrypt]; exact if_neg (Ne.symm h)⟩,
         fun i hi => ⟨hne env.nonce i (hnonce.symm ▸ hi), fun h => by simp only [aeadDecrypt]; exact if_neg (Ne.symm h)⟩,
         fun k' h => by simp only [aeadDecrypt]; exact if_neg (Ne.symm h)⟩
/-- AMS-POST-003: Manifest covers every tensor and rejects any differing-hash modification. -/
theorem publish_manifest_integrity (hash : Bytes → Bytes) (tensors : List Bytes) :
    let manifest := publishManifest hash tensors
    manifest.length = tensors.length ∧ verifyManifest hash manifest tensors = true ∧
    (∀ (j : Nat) (hj : j < tensors.length) (r : Bytes),
      hash r ≠ hash tensors[j] → verifyManifest hash manifest (tensors.set j r) = false) := by
  refine ⟨List.length_map .., by simp [verifyManifest, publishManifest], fun j hj r hne => ?_⟩
  simp only [verifyManifest, publishManifest, decide_eq_false_iff_not]
  intro heq; have hget := congrArg (fun l => l[j]?) heq; simp [hj] at hget; exact hne hget.symm
/-- Non-trivial KDF input-framing injectivity and Argon2id minimum parameter validation. -/
theorem kdf_framing_and_params (pw₁ pw₂ s₁ s₂ : Bytes) (p₁ p₂ : Argon2Params) :
    (frameKdfInput pw₁ s₁ p₁ = frameKdfInput pw₂ s₂ p₂ → pw₁ = pw₂ ∧ s₁ = s₂ ∧ p₁ = p₂) ∧
    (validateArgon2Params p₁ = true ↔ paramsMeetMinimum p₁) ∧ validateArgon2Params defaultArgon2Params = true := by
  have hmap : ∀ (a b : Bytes), a.map UInt8.toNat = b.map UInt8.toNat → a = b := by
    intro a; induction a with
    | nil => intro b h; cases b <;> simp at h ⊢
    | cons x xs ih =>
      intro b h; cases b with
      | nil => simp at h
      | cons y ys => simp only [List.map_cons, List.cons.injEq] at h; rw [UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h.1), ih ys h.2]
  refine ⟨fun hf => ?_, by simp [validateArgon2Params, paramsMeetMinimum], by simp [validateArgon2Params, defaultArgon2Params]⟩
  cases p₁; cases p₂; simp only [frameKdfInput, List.cons.injEq] at hf; obtain ⟨hm, ht, hp, hpl, hrest⟩ := hf
  have hpw := List.append_inj_left hrest (by simp [hpl]); have htail := List.append_inj_right hrest (by simp [hpl])
  simp only [List.cons.injEq] at htail; exact ⟨hmap pw₁ pw₂ hpw, hmap s₁ s₂ htail.2, by subst hm ht hp; rfl⟩
end ProvableContracts.Theorems.Security.AprModelSecurity
