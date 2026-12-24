/-!
# GPU Weight Cache Key Injectivity & FFN Dispatch Parity (#9793)

Contract: `contracts/apr-cpu-vs-gpu-output-parity-v1.yaml` (companion proof for
`#9793` `qkv_parity` GPU nondeterminism repair in `clone_layer_weights.rs`).
Proves: (1) MSD-first `{:016x}` hex injectivity on `ptr < 2^64`, (2) prefix-free
decimal layer encoding separating `l{idx}_{role}_{hex}` from `lm_head_{hex}`,
(3) strict injectivity of `renderKey` across all 8 `WeightRole`s, layers,
`lm_head`, and 64-bit pointers via left-inverse `parseKey`, (4) concrete
collision witness for old `q4k_{:016x}`, (5) associative cache lookup uniqueness
(preserving per-slot `(bytes, qtype)`), and (6) SwiGLU FFN dispatch guard.
Scope: string-level key grammar (given pre-clone pointer stability while model is
alive), associative lookup, and FFN predicate; CUDA numerical parity is verified
empirically on RTX 4060 (`tests/qkv_parity.rs`). Zero `sorry`, pure Lean 4 core.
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
def oldKey (ptr : Nat) : List Char := "q4k_".toList ++ encodeHex 16 ptr
def parseLayerBody (rest : List Char) : Option WeightSlot :=
  (takeDecAux 0 rest).bind fun (idx, afterIdx) =>
    (stripRole afterIdx).bind fun (role, hex) => (decodeHex hex).map (WeightSlot.layer idx role)
def parseKey : List Char → Option WeightSlot
  | 'l'::'m'::'_'::'h'::'e'::'a'::'d'::'_'::hex => (decodeHex hex).map WeightSlot.lmHead
  | 'l'::rest => parseLayerBody rest | _ => none
theorem hexVal_hexChar {d : Nat} (hd : d < 16) : hexVal (hexChar d) = some d := by
  match d with | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 => rfl | _ + 16 => omega
theorem decVal_hexChar {d : Nat} (hd : d < 10) : decVal (hexChar d) = some d := by
  match d with | 0|1|2|3|4|5|6|7|8|9 => rfl | _ + 10 => omega
theorem decodeHexAux_append (acc : Nat) (a b : List Char) :
    decodeHexAux acc (a ++ b) = (decodeHexAux acc a).bind (fun v => decodeHexAux v b) := by
  induction a generalizing acc with
  | nil => rfl | cons c cs ih => simp only [List.cons_append, decodeHexAux]; cases hexVal c with | none => rfl | some d => exact ih _
/-- Theorem 1: `decodeHex` is an exact left inverse of MSD-first `encodeHex n` on `x < 16^n`. -/
theorem decodeHexAux_encodeHex (n : Nat) :
    ∀ acc x, x < 16 ^ n → decodeHexAux acc (encodeHex n x) = some (acc * 16 ^ n + x) := by
  induction n with
  | zero => intro acc x hx; simp [encodeHex, decodeHexAux]; omega
  | succ n ih =>
    intro acc x hx; have hpow : 16 ^ (n + 1) = 16 ^ n * 16 := Nat.pow_succ 16 n
    rw [encodeHex, decodeHexAux_append, ih acc (x / 16) (by omega)]
    simp only [Option.bind_some, decodeHexAux, hexVal_hexChar (Nat.mod_lt x (by decide))]
    have hdm : 16 * (x / 16) + x % 16 = x := Nat.div_add_mod x 16
    congr 1; rw [hpow, Nat.add_mul, Nat.mul_assoc]; omega
theorem decodeHex_encodeHex {n x : Nat} (hx : x < 16 ^ n) : decodeHex (encodeHex n x) = some x := by
  simpa [decodeHex] using decodeHexAux_encodeHex n 0 x hx
/-- Theorem 2: `encodeHex 16` (`{:016x}`) is injective on 64-bit pointers (`ptr < 2^64`). -/
theorem encodeHex16_injective {p₁ p₂ : Nat} (h1 : p₁ < 16 ^ 16) (h2 : p₂ < 16 ^ 16)
    (heq : encodeHex 16 p₁ = encodeHex 16 p₂) : p₁ = p₂ := by
  have := congrArg decodeHex heq; rw [decodeHex_encodeHex h1, decodeHex_encodeHex h2] at this; exact Option.some.inj this
theorem evalDec_append (acc : Nat) (a b : List Char) :
    evalDec acc (a ++ b) = (evalDec acc a).bind (fun v => evalDec v b) := by
  induction a generalizing acc with
  | nil => rfl | cons c cs ih => simp only [List.cons_append, evalDec]; cases decVal c with | none => rfl | some d => exact ih _
theorem takeDecAux_of_evalDec (a rest : List Char) :
    ∀ acc, (∀ c ∈ a, c ≠ '_') → takeDecAux acc (a ++ '_' :: rest) = (evalDec acc a).map (·, rest) := by
  induction a with
  | nil => intro acc _; rfl
  | cons c cs ih =>
    intro acc hne; have hc : (c == '_') = false := beq_false_of_ne (hne c (by simp))
    simp only [List.cons_append, takeDecAux, hc, Bool.false_eq_true, ↓reduceIte, evalDec]
    cases decVal c with | none => rfl | some d => exact ih _ (fun x hx => hne x (by simp [hx]))
theorem encodeDec_props (n : Nat) :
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
theorem stripRole_roleTag (r : WeightRole) (rest : List Char) :
    stripRole (roleTag r ++ '_' :: rest) = some (r, rest) := by cases r <;> rfl
theorem parseKey_layer {c : Char} (hcm : c ≠ 'm') (rest : List Char) :
    parseKey ('l' :: c :: rest) = parseLayerBody (c :: rest) := by
  unfold parseKey; split
  · rename_i h; exact absurd (List.cons.inj (List.cons.inj h).2).1 hcm
  · rename_i h; exact congrArg parseLayerBody (List.cons.inj h).2.symm
  · rename_i h; exact absurd rfl (h (c :: rest))
/-- Theorem 3: `parseKey` is an exact left inverse of `renderKey` on valid 64-bit `WeightSlot`s. -/
theorem parseKey_renderKey {s : WeightSlot} (hs : s.validPtr) : parseKey (renderKey s) = some s := by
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
/-- Theorem 4: `renderKey` is strictly injective across all valid 64-bit `WeightSlot`s. -/
theorem renderKey_injective {s₁ s₂ : WeightSlot} (h1 : s₁.validPtr) (h2 : s₂.validPtr)
    (heq : renderKey s₁ = renderKey s₂) : s₁ = s₂ := by
  have := congrArg parseKey heq; rw [parseKey_renderKey h1, parseKey_renderKey h2] at this; exact Option.some.inj this
/-- Theorem 5: No layer weight key ever collides with `lm_head`. -/
theorem layerKey_ne_lmHeadKey {idx p₁ p₂ : Nat} {role : WeightRole} (h1 : p₁ < 16 ^ 16) (h2 : p₂ < 16 ^ 16) :
    renderKey (.layer idx role p₁) ≠ renderKey (.lmHead p₂) := fun heq =>
  WeightSlot.noConfusion (renderKey_injective (s₁ := .layer idx role p₁) (s₂ := .lmHead p₂) h1 h2 heq)
/-- Theorem 6: Concrete collision witness — old `q4k_{:016x}` collided while `renderKey` separates. -/
theorem oldKey_collision_witness :
    oldKey 0x1000 = oldKey 0x1000 ∧
    renderKey (.layer 0 .q 0x1000) ≠ renderKey (.layer 0 .k 0x1000) ∧
    renderKey (.layer 0 .q 0x1000) ≠ renderKey (.layer 1 .q 0x1000) := by
  refine ⟨rfl, fun h => ?_, fun h => ?_⟩
  · have := renderKey_injective (by unfold WeightSlot.validPtr; decide) (by unfold WeightSlot.validPtr; decide) h; cases this
  · have := renderKey_injective (by unfold WeightSlot.validPtr; decide) (by unfold WeightSlot.validPtr; decide) h; cases this
def lookupByKey {α : Type} : List (List Char × α) → List Char → Option α
  | [], _ => none | (k, v) :: rest, q => if k = q then some v else lookupByKey rest q
/-- Theorem 7: Distinct valid `WeightSlot`s always retrieve their own cached `(bytes, qtype)`. -/
theorem cache_lookup_unique {α : Type} :
    ∀ (entries : List (WeightSlot × α)) (s : WeightSlot) (e : α),
    entries.Pairwise (fun a b => a.1 ≠ b.1) → (∀ p ∈ entries, p.1.validPtr) → (s, e) ∈ entries →
    lookupByKey (entries.map (fun p => (renderKey p.1, p.2))) (renderKey s) = some e := by
  intro entries; induction entries with
  | nil => intro _ _ _ _ hmem; cases hmem
  | cons hd tl ih =>
    intro s e hpw hval hmem; cases hpw with
    | cons hne hpw_tl =>
      simp only [List.map_cons, lookupByKey]; cases hmem with
      | head => simp
      | tail _ hmem_tl =>
        have hkne : renderKey hd.1 ≠ renderKey s := fun hk =>
          hne (s, e) hmem_tl (renderKey_injective (hval hd (by simp)) (hval (s, e) (List.mem_cons_of_mem hd hmem_tl)) hk)
        simp [hkne]; exact ih s e hpw_tl (fun p hp => hval p (List.mem_cons_of_mem hd hp)) hmem_tl
inductive FfnPath where | fusedGeluQ4K | swiglu | genericGelu deriving DecidableEq, Repr
def ffnDispatch (hasGate hasUpBias hasDownBias : Bool) (upQtype downQtype : Nat) : FfnPath :=
  if !hasGate && !hasUpBias && !hasDownBias && upQtype == 12 && downQtype == 12 then .fusedGeluQ4K
  else if hasGate then .swiglu else .genericGelu
/-- Theorem 8: SwiGLU (`hasGate = true`) never dispatches `cuda_fused_q4k_ffn`. -/
theorem swiglu_never_dispatches_fused_gelu (hasUpBias hasDownBias : Bool) (upQtype downQtype : Nat) :
    ffnDispatch true hasUpBias hasDownBias upQtype downQtype = .swiglu := by simp [ffnDispatch]
/-- Theorem 9: Exact characterization of `cuda_fused_q4k_ffn` dispatch guard. -/
theorem fused_gelu_iff (hasGate hasUpBias hasDownBias : Bool) (upQtype downQtype : Nat) :
    ffnDispatch hasGate hasUpBias hasDownBias upQtype downQtype = .fusedGeluQ4K ↔
    hasGate = false ∧ hasUpBias = false ∧ hasDownBias = false ∧ upQtype = 12 ∧ downQtype = 12 := by
  cases hasGate <;> cases hasUpBias <;> cases hasDownBias <;> simp [ffnDispatch]
end ProvableContracts.Theorems.GPU.CacheKeyParity
