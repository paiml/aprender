/-!
# GPU Weight Cache Key Injectivity & Non-Interference (#9793)

Contract: `contracts/apr-cpu-vs-gpu-output-parity-v1.yaml` (weight cache key
parity proof for `#9793` in `clone_layer_weights.rs` and `matmul.rs`).
Proves: (1) strict injectivity of `renderKey` across all 8 `WeightRole`s
(`attn_out`, `ffn_up`, `ffn_down`, `gate`, `qkv`, `q`, `k`, `v`), layers,
`lm_head`, and 64-bit pointers (`ptr < 2^64`) via MSD-first `{:016x}` hex
encoding, prefix-free decimal layer encoding, and left-inverse `parseKey`,
(2) unconditional separation of `l{idx}_{role}_{hex}` from `lm_head_{hex}`,
(3) concrete collision witness for old `q4k_{:016x}` on distinct `WeightSlot`s,
(4) last-write-wins `HashMap::insert` cache hit and non-interference, and
(5) insert-if-absent cache hit and non-interference matching the weight-cache
guard `!has_quantized_weights(key)` in `matmul.rs:43` and `cuda.rs:409`.
Scope: string-level weight cache key grammar (given pre-clone host pointer
stability while the model is alive) and associative cache semantics; does not
cover the generic fallback key in `cuda.rs:406`, other weight-cache writers
(`cache.rs`, `batch_weight_precache.rs`), SwiGLU FFN dispatch, or CUDA kernel
numerical parity (unit-tested in `clone_layer_weights_tests.rs`).
Fully discharged in pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.GPU.CacheKeyParity
inductive WeightRole where | attnOut | ffnUp | ffnDown | ffnGate | qkv | q | k | v deriving DecidableEq, Repr
inductive WeightSlot where
  | layer (layerIdx : Nat) (role : WeightRole) (ptr : Nat) | lmHead (ptr : Nat) deriving DecidableEq, Repr
def WeightSlot.validPtr : WeightSlot → Prop | .layer _ _ ptr => ptr < 16 ^ 16 | .lmHead ptr => ptr < 16 ^ 16
def hexChar : Nat → Char
  | 0 => '0' | 1 => '1' | 2 => '2' | 3 => '3' | 4 => '4' | 5 => '5' | 6 => '6' | 7 => '7'
  | 8 => '8' | 9 => '9' | 10 => 'a' | 11 => 'b' | 12 => 'c' | 13 => 'd' | 14 => 'e' | _ => 'f'
def hexVal : Char → Option Nat
  | '0' => some 0 | '1' => some 1 | '2' => some 2 | '3' => some 3 | '4' => some 4
  | '5' => some 5 | '6' => some 6 | '7' => some 7 | '8' => some 8 | '9' => some 9
  | 'a' => some 10 | 'b' => some 11 | 'c' => some 12 | 'd' => some 13 | 'e' => some 14 | 'f' => some 15 | _ => none
def decVal : Char → Option Nat
  | '0' => some 0 | '1' => some 1 | '2' => some 2 | '3' => some 3 | '4' => some 4
  | '5' => some 5 | '6' => some 6 | '7' => some 7 | '8' => some 8 | '9' => some 9 | _ => none
def encodeHex : Nat → Nat → List Char | 0, _ => [] | n + 1, x => encodeHex n (x / 16) ++ [hexChar (x % 16)]
def decodeHexAux (acc : Nat) : List Char → Option Nat
  | [] => some acc | c :: cs => (hexVal c).bind (fun d => decodeHexAux (acc * 16 + d) cs)
def decodeHex (cs : List Char) : Option Nat := decodeHexAux 0 cs
def encodeDec (n : Nat) : List Char := if _ : n < 10 then [hexChar n] else encodeDec (n / 10) ++ [hexChar (n % 10)]
def evalDec (acc : Nat) : List Char → Option Nat
  | [] => some acc | c :: cs => (decVal c).bind (fun d => evalDec (acc * 10 + d) cs)
def takeDecAux (acc : Nat) : List Char → Option (Nat × List Char)
  | [] => none | c :: cs => if c == '_' then some (acc, cs) else (decVal c).bind (fun d => takeDecAux (acc * 10 + d) cs)
def roleTag : WeightRole → List Char
  | .attnOut => "attn_out".toList | .ffnUp => "ffn_up".toList | .ffnDown => "ffn_down".toList
  | .ffnGate => "gate".toList | .qkv => "qkv".toList | .q => "q".toList | .k => "k".toList | .v => "v".toList
def stripRole : List Char → Option (WeightRole × List Char)
  | 'a'::'t'::'t'::'n'::'_'::'o'::'u'::'t'::'_'::r => some (.attnOut, r)
  | 'f'::'f'::'n'::'_'::'u'::'p'::'_'::r => some (.ffnUp, r)
  | 'f'::'f'::'n'::'_'::'d'::'o'::'w'::'n'::'_'::r => some (.ffnDown, r)
  | 'g'::'a'::'t'::'e'::'_'::r => some (.ffnGate, r) | 'q'::'k'::'v'::'_'::r => some (.qkv, r)
  | 'q'::'_'::r => some (.q, r) | 'k'::'_'::r => some (.k, r) | 'v'::'_'::r => some (.v, r) | _ => none
def renderKey : WeightSlot → List Char
  | .layer idx role ptr => 'l' :: (encodeDec idx ++ ('_' :: (roleTag role ++ ('_' :: encodeHex 16 ptr))))
  | .lmHead ptr => "lm_head_".toList ++ encodeHex 16 ptr
def oldKey : WeightSlot → List Char
  | .layer _ _ ptr => "q4k_".toList ++ encodeHex 16 ptr
  | .lmHead ptr => "q4k_".toList ++ encodeHex 16 ptr
def parseLayerBody (rest : List Char) : Option WeightSlot :=
  (takeDecAux 0 rest).bind fun (idx, afterIdx) =>
    (stripRole afterIdx).bind fun (role, hex) => (decodeHex hex).map (WeightSlot.layer idx role)
def parseKey : List Char → Option WeightSlot
  | 'l'::'m'::'_'::'h'::'e'::'a'::'d'::'_'::hex => (decodeHex hex).map WeightSlot.lmHead
  | 'l'::rest => parseLayerBody rest | _ => none
private def hexVal_hexChar {d : Nat} (hd : d < 16) : hexVal (hexChar d) = some d := by
  match d with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _ + 16 => omega
private def decVal_hexChar {d : Nat} (hd : d < 10) : decVal (hexChar d) = some d := by
  match d with | 0|1|2|3|4|5|6|7|8|9 => rfl | _ + 10 => omega
private def decodeHexAux_append (acc : Nat) (a b : List Char) :
    decodeHexAux acc (a ++ b) = (decodeHexAux acc a).bind (fun v => decodeHexAux v b) := by
  induction a generalizing acc with
  | nil => rfl | cons c cs ih => simp only [List.cons_append, decodeHexAux]; cases hexVal c with | none => rfl | some d => exact ih _
/-- Helper: `decodeHex` is an exact left inverse of MSD-first `encodeHex n` on `x < 16^n`. -/
private def decodeHexAux_encodeHex (n : Nat) :
    ∀ acc x, x < 16 ^ n → decodeHexAux acc (encodeHex n x) = some (acc * 16 ^ n + x) := by
  induction n with
  | zero => intro acc x hx; simp [encodeHex, decodeHexAux]; omega
  | succ n ih =>
    intro acc x hx; have hpow : 16 ^ (n + 1) = 16 ^ n * 16 := Nat.pow_succ 16 n
    rw [encodeHex, decodeHexAux_append, ih acc (x / 16) (by omega)]
    simp only [Option.bind_some, decodeHexAux, hexVal_hexChar (Nat.mod_lt x (by decide))]
    have hdm : 16 * (x / 16) + x % 16 = x := Nat.div_add_mod x 16
    congr 1; rw [hpow, Nat.add_mul, Nat.mul_assoc]; omega
private def decodeHex_encodeHex {n x : Nat} (hx : x < 16 ^ n) : decodeHex (encodeHex n x) = some x := by
  simpa [decodeHex] using decodeHexAux_encodeHex n 0 x hx
private def evalDec_append (acc : Nat) (a b : List Char) :
    evalDec acc (a ++ b) = (evalDec acc a).bind (fun v => evalDec v b) := by
  induction a generalizing acc with
  | nil => rfl | cons c cs ih => simp only [List.cons_append, evalDec]; cases decVal c with | none => rfl | some d => exact ih _
private def takeDecAux_of_evalDec (a rest : List Char) :
    ∀ acc, (∀ c ∈ a, c ≠ '_') → takeDecAux acc (a ++ '_' :: rest) = (evalDec acc a).map (·, rest) := by
  induction a with
  | nil => intro acc _; rfl
  | cons c cs ih =>
    intro acc hne; have hc : (c == '_') = false := beq_false_of_ne (hne c (by simp))
    simp only [List.cons_append, takeDecAux, hc, Bool.false_eq_true, ↓reduceIte, evalDec]
    cases decVal c with | none => rfl | some d => exact ih _ (fun x hx => hne x (by simp [hx]))
private def encodeDec_props (n : Nat) :
    encodeDec n ≠ [] ∧ (∀ c ∈ encodeDec n, c ≠ '_' ∧ c ≠ 'm') ∧
    (∀ acc, evalDec acc (encodeDec n) = some (acc * 10 ^ (encodeDec n).length + n)) := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    unfold encodeDec; split
    · next h =>
      refine ⟨by simp, fun c hc => ?_, fun acc => by simp [evalDec, decVal_hexChar h]⟩
      simp at hc; subst hc; match n with | 0|1|2|3|4|5|6|7|8|9 => decide | _ + 10 => omega
    · next h =>
      have hmod : n % 10 < 10 := Nat.mod_lt n (by decide)
      have ⟨_, hne, hev⟩ := ih (n / 10) (Nat.div_lt_self (by omega) (by decide))
      refine ⟨by simp, fun c hc => ?_, fun acc => ?_⟩
      · simp only [List.mem_append, List.mem_singleton] at hc
        rcases hc with hc | rfl
        · exact hne c hc
        · match hm : n % 10 with | 0|1|2|3|4|5|6|7|8|9 => decide | _ + 10 => omega
      · rw [evalDec_append, hev acc]
        simp only [Option.bind_some, evalDec, decVal_hexChar hmod, List.length_append, List.length_singleton]
        have hpow : 10 ^ ((encodeDec (n / 10)).length + 1) = 10 ^ (encodeDec (n / 10)).length * 10 := Nat.pow_succ 10 _
        have hdm : 10 * (n / 10) + n % 10 = n := Nat.div_add_mod n 10
        congr 1; rw [hpow, Nat.add_mul, Nat.mul_assoc]; omega
private def stripRole_roleTag (r : WeightRole) (rest : List Char) :
    stripRole (roleTag r ++ '_' :: rest) = some (r, rest) := by cases r <;> rfl
private def parseKey_layer {c : Char} (hcm : c ≠ 'm') (rest : List Char) :
    parseKey ('l' :: c :: rest) = parseLayerBody (c :: rest) := by
  unfold parseKey; split
  · rename_i h; exact absurd (List.cons.inj (List.cons.inj h).2).1 hcm
  · rename_i h; exact congrArg parseLayerBody (List.cons.inj h).2.symm
  · rename_i h; exact absurd rfl (h (c :: rest))
/-- Helper: `parseKey` is an exact left inverse of `renderKey` on valid 64-bit `WeightSlot`s. -/
private def parseKey_renderKey {s : WeightSlot} (hs : s.validPtr) : parseKey (renderKey s) = some s := by
  cases s with
  | lmHead ptr => simp [renderKey, parseKey, decodeHex_encodeHex hs]
  | layer idx role ptr =>
    have ⟨hnn, hne, hev⟩ := encodeDec_props idx
    cases hdec : encodeDec idx with
    | nil => exact absurd hdec hnn
    | cons c cs =>
      have htake := takeDecAux_of_evalDec (encodeDec idx) (roleTag role ++ '_' :: encodeHex 16 ptr) 0 (fun x hx => (hne x hx).1)
      rw [hev 0] at htake; simp only [Nat.zero_mul, Nat.zero_add, Option.map_some] at htake
      simp only [renderKey, hdec, List.cons_append]
      rw [parseKey_layer (hne c (by simp [hdec])).2, parseLayerBody, ← List.cons_append, ← hdec, htake]
      dsimp only [Option.bind_some]; rw [stripRole_roleTag]; dsimp only [Option.bind_some]; rw [decodeHex_encodeHex hs]; rfl
/-- Theorem 1: `renderKey` is strictly injective across all valid 64-bit `WeightSlot`s. -/
theorem cacheKey_injective {s₁ s₂ : WeightSlot} (h1 : s₁.validPtr) (h2 : s₂.validPtr)
    (heq : renderKey s₁ = renderKey s₂) : s₁ = s₂ := by
  have := congrArg parseKey heq; rw [parseKey_renderKey h1, parseKey_renderKey h2] at this; exact Option.some.inj this
/-- Theorem 2: No layer key ever equals an `lm_head` key (unconditional on pointer values). -/
theorem layerKey_ne_lmHeadKey {idx p₁ p₂ : Nat} {role : WeightRole} :
    renderKey (.layer idx role p₁) ≠ renderKey (.lmHead p₂) := by
  have ⟨hnn, hne, _⟩ := encodeDec_props idx
  cases hdec : encodeDec idx with
  | nil => exact absurd hdec hnn
  | cons c cs =>
    intro heq; simp only [renderKey, hdec, List.cons_append] at heq
    exact (hne c (by simp [hdec])).2 (List.cons.inj (List.cons.inj heq).2).1
/-- Theorem 3: Genuine collision witness — old `q4k_{:016x}` collided on distinct `WeightSlot`s
    sharing an address (role, layer, and `lm_head`), while `renderKey` separates all three. -/
theorem oldKey_collision_witness :
    oldKey (.layer 0 .q 0x1000) = oldKey (.layer 0 .k 0x1000) ∧
    oldKey (.layer 0 .q 0x1000) = oldKey (.layer 1 .q 0x1000) ∧
    oldKey (.layer 0 .q 0x1000) = oldKey (.lmHead 0x1000) ∧
    renderKey (.layer 0 .q 0x1000) ≠ renderKey (.layer 0 .k 0x1000) ∧
    renderKey (.layer 0 .q 0x1000) ≠ renderKey (.layer 1 .q 0x1000) ∧
    renderKey (.layer 0 .q 0x1000) ≠ renderKey (.lmHead 0x1000) := by
  refine ⟨rfl, rfl, rfl, fun h => ?_, fun h => ?_, layerKey_ne_lmHeadKey⟩
  · have := cacheKey_injective (by unfold WeightSlot.validPtr; decide) (by unfold WeightSlot.validPtr; decide) h; cases this
  · have := cacheKey_injective (by unfold WeightSlot.validPtr; decide) (by unfold WeightSlot.validPtr; decide) h; cases this
def lookupByKey {α : Type} : List (List Char × α) → List Char → Option α
  | [], _ => none | (k, v) :: rest, q => if k = q then some v else lookupByKey rest q
def insertCache {α : Type} (m : List (List Char × α)) (k : List Char) (v : α) : List (List Char × α) := (k, v) :: m
def insertCacheIfAbsent {α : Type} (m : List (List Char × α)) (k : List Char) (v : α) : List (List Char × α) :=
  match lookupByKey m k with
  | some _ => m
  | none => (k, v) :: m
/-- Theorem 4: Last-write-wins cache hit (matching Rust `HashMap::insert` overwrite semantics). -/
theorem cache_insert_hit {α : Type} (m : List (List Char × α)) (s : WeightSlot) (v : α) :
    lookupByKey (insertCache m (renderKey s) v) (renderKey s) = some v := by
  simp [insertCache, lookupByKey]
/-- Theorem 5: Cache non-interference — inserting any distinct valid `WeightSlot` `s₂ ≠ s₁`
    (with no `Pairwise` assumption on `m`) never alters lookup for `s₁`. -/
theorem cache_insert_non_interference {α : Type} (m : List (List Char × α))
    {s₁ s₂ : WeightSlot} (h1 : s₁.validPtr) (h2 : s₂.validPtr) (hne : s₂ ≠ s₁) (v₂ : α) :
    lookupByKey (insertCache m (renderKey s₂) v₂) (renderKey s₁) = lookupByKey m (renderKey s₁) := by
  have hkne : renderKey s₂ ≠ renderKey s₁ := fun hk => hne (cacheKey_injective h2 h1 hk)
  simp [insertCache, lookupByKey, hkne]
/-- Theorem 6: Insert-if-absent cache hit (matching `!has_quantized_weights(key)` in `matmul.rs:43`). -/
theorem cache_insert_if_absent_hit {α : Type} (m : List (List Char × α)) (s : WeightSlot) (v : α)
    (hmiss : lookupByKey m (renderKey s) = none) :
    lookupByKey (insertCacheIfAbsent m (renderKey s) v) (renderKey s) = some v := by
  simp [insertCacheIfAbsent, hmiss, lookupByKey]
/-- Theorem 7: Insert-if-absent non-interference — inserting any distinct valid `WeightSlot` `s₂ ≠ s₁`
    under `!has_quantized_weights(key)` never alters lookup for `s₁`. -/
theorem cache_insert_if_absent_non_interference {α : Type} (m : List (List Char × α))
    {s₁ s₂ : WeightSlot} (h1 : s₁.validPtr) (h2 : s₂.validPtr) (hne : s₂ ≠ s₁) (v₂ : α) :
    lookupByKey (insertCacheIfAbsent m (renderKey s₂) v₂) (renderKey s₁) = lookupByKey m (renderKey s₁) := by
  have hkne : renderKey s₂ ≠ renderKey s₁ := fun hk => hne (cacheKey_injective h2 h1 hk)
  unfold insertCacheIfAbsent
  cases lookupByKey m (renderKey s₂) with
  | some _ => rfl
  | none => simp [lookupByKey, hkne]
end ProvableContracts.Theorems.GPU.CacheKeyParity
