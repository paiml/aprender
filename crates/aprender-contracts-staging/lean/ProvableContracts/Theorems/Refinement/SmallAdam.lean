/-!
# `SmallAdamStep::apply` gives the Adam and AdamW results of the array expressions it replaced

Models `entrenar::optim::small_tensor::SmallAdamStep::apply`, used by `Adam` and `AdamW` for
tensors below 16 elements. The old code built a new `ndarray` for every term; the new code is one
in-place loop over the index.

`α` is any type with any operations. AdamW needs no algebraic law. Adam now multiplies the old
parameter by a factor of `1.0`, so it needs `p * 1.0 - u = p - u`. In `f32`, `p * 1.0` is `p` for
every number, both zeros and both infinities. A NaN stays a NaN, and the subtraction quiets it on
either side, so the law holds for NaN too where the hardware propagates or canonicalises payloads.
The Rust test `param_factor_of_one_changes_no_bit` checks it.

A panic is `none`. Not covered: NaN payloads that Rust leaves unspecified, the SIMD path for 16
elements and up (untouched), the bias-corrected learning rate, which is an input here, the buffers
left behind after a panic, and arrays with a stride. The new code panics on a strided gradient or
parameter (`as_slice().expect(..)`), where the old small path accepted one.

`Adam` and `AdamW` reach `apply` through `apply_finite`, which calls it whenever no input exceeds
the bound below which no value of the step can overflow. Otherwise `apply_finite` computes each
element with the same f32 expressions and redoes an overflowing one in f64. That path is not
modelled here; the Rust test `apply_finite_keeps_the_bits_of_apply` compares it with `apply`.
-/

namespace ProvableContracts.Refinement.SmallAdam

variable {α : Type _}

/-- The scalar operations, with no laws. -/
structure Ops (α : Type _) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  sqrt : α → α
  zero : α
  one : α

/-- The scalars of one step. -/
structure Hyper (α : Type _) where
  beta1 : α
  beta2 : α
  lrT : α
  eps : α

/-- An `ndarray` binary operator on 1-d arrays: equal lengths pair up, an array of length one is
repeated, anything else panics. -/
def bin (f : α → α → α) (a b : List α) : Option (List α) :=
  if a.length = b.length then some (List.zipWith f a b)
  else match a, b with
    | [x], b => some (b.map fun y => f x y)
    | a, [y] => some (a.map fun x => f x y)
    | _, _ => none

/-! ## Old code: one array per term -/

/-- `m * beta + g * (1 - beta)`, or `g * (1 - beta)` when there is no buffer yet. -/
def oldMoment (o : Ops α) (beta : α) (g : List α) : Option (List α) → Option (List α)
  | some m => bin o.add (m.map fun x => o.mul x beta) (g.map fun x => o.mul x (o.sub o.one beta))
  | none => some (g.map fun x => o.mul x (o.sub o.one beta))

/-- Both moments and the update array `m_t / (sqrt(v_t) + eps) * lr_t`. -/
def oldTerms (o : Ops α) (h : Hyper α) (g : List α) (m v : Option (List α)) :
    Option (List α × List α × List α) := do
  let mt ← oldMoment o h.beta1 g m
  let gradSq ← bin o.mul g g
  let vt ← oldMoment o h.beta2 gradSq v
  let q ← bin o.div mt ((vt.map o.sqrt).map fun x => o.add x h.eps)
  return (mt, vt, q.map fun x => o.mul x h.lrT)

/-- Old `Adam::step`: `param - update`, with no factor on `param`. -/
def oldAdam (o : Ops α) (h : Hyper α) (g : List α) (m v : Option (List α)) (p : List α) :
    Option (List α × List α × List α) := do
  let (mt, vt, u) ← oldTerms o h g m v
  let p' ← bin o.sub p u
  return (mt, vt, p')

/-- Old `AdamW::step`: `param * factor - update`. -/
def oldAdamW (o : Ops α) (h : Hyper α) (factor : α) (g : List α) (m v : Option (List α))
    (p : List α) : Option (List α × List α × List α) := do
  let (mt, vt, u) ← oldTerms o h g m v
  let p' ← bin o.sub (p.map fun x => o.mul x factor) u
  return (mt, vt, p')

/-! ## New code: one loop, in place -/

/-- The loop body at index `i`. Each `[i]?` is a bounds-checked read, each `set` a write; the
moments are read back after they are written. -/
def body (o : Ops α) (h : Hyper α) (factor : α) (firstM firstV : Bool) (g : List α) (i : Nat)
    (s : List α × List α × List α) : Option (List α × List α × List α) := do
  let (m, v, p) := s
  let gi ← g[i]?
  let newM := o.mul gi (o.sub o.one h.beta1)
  let newV := o.mul (o.mul gi gi) (o.sub o.one h.beta2)
  let mi ← m[i]?
  let m := m.set i (if firstM then newM else o.add (o.mul mi h.beta1) newM)
  let vi ← v[i]?
  let v := v.set i (if firstV then newV else o.add (o.mul vi h.beta2) newV)
  let mi ← m[i]?
  let vi ← v[i]?
  let update := o.mul (o.div mi (o.add (o.sqrt vi) h.eps)) h.lrT
  let pi ← p[i]?
  return (m, v, p.set i (o.sub (o.mul pi factor) update))

/-- `for i in 0..k { body(i) }`. -/
def loop {σ : Type _} (f : Nat → σ → Option σ) : Nat → σ → Option σ
  | 0, s => some s
  | k + 1, s => (loop f k s).bind (f k)

/-- `SmallAdamStep::apply`: create missing buffers, assert the lengths, run the loop. -/
def apply (o : Ops α) (h : Hyper α) (factor : α) (g : List α) (m v : Option (List α))
    (p : List α) : Option (List α × List α × List α) :=
  let m0 := m.getD (List.replicate g.length o.zero)
  let v0 := v.getD (List.replicate g.length o.zero)
  if g.length = m0.length ∧ g.length = v0.length ∧ g.length = p.length then
    loop (body o h factor m.isNone v.isNone g) g.length (m0, v0, p)
  else none

/-! ## Proof -/

theorem set_prefix (new old : List α) (k : Nat) (x : α) (hx : new[k]? = some x)
    (hl : new.length = old.length) :
    (new.take k ++ old.drop k).set k x = new.take (k + 1) ++ old.drop (k + 1) := by
  have hk : k < new.length := (List.getElem?_eq_some_iff.mp hx).1
  have hd : old.drop k = old[k] :: old.drop (k + 1) := List.drop_eq_getElem_cons (by omega)
  have ht : (new.take k).length = k := by simp; omega
  rw [List.set_append_right _ _ (by omega), ht, Nat.sub_self, hd, List.set_cons_zero,
    List.take_add_one, hx]
  simp

theorem get_prefix (new old : List α) (k : Nat) (hk : k < new.length) :
    (new.take k ++ old.drop k)[k]? = old[k]? := by
  have ht : (new.take k).length = k := by simp; omega
  rw [List.getElem?_append_right (by omega), ht, Nat.sub_self]
  simp

/-- After `k` iterations the first `k` entries are the final ones and the rest are untouched. -/
theorem loop_prefix (o : Ops α) (h : Hyper α) (factor : α) (fm fv : Bool)
    (g m v p M V P : List α)
    (lm : m.length = g.length) (lv : v.length = g.length) (lp : p.length = g.length)
    (lM : M.length = g.length) (lV : V.length = g.length) (lP : P.length = g.length)
    (hM : ∀ i (hi : i < g.length), M[i] = if fm then o.mul g[i] (o.sub o.one h.beta1)
      else o.add (o.mul m[i] h.beta1) (o.mul g[i] (o.sub o.one h.beta1)))
    (hV : ∀ i (hi : i < g.length), V[i] = if fv then
        o.mul (o.mul g[i] g[i]) (o.sub o.one h.beta2)
      else o.add (o.mul v[i] h.beta2) (o.mul (o.mul g[i] g[i]) (o.sub o.one h.beta2)))
    (hP : ∀ i (hi : i < g.length), P[i] = o.sub (o.mul p[i] factor)
      (o.mul (o.div M[i] (o.add (o.sqrt V[i]) h.eps)) h.lrT))
    (k : Nat) (hk : k ≤ g.length) :
    loop (body o h factor fm fv g) k (m, v, p) =
      some (M.take k ++ m.drop k, V.take k ++ v.drop k, P.take k ++ p.drop k) := by
  induction k with
  | zero => simp [loop]
  | succ k ih =>
    have hk' : k < g.length := hk
    rw [loop, ih (by omega), Option.bind_some]
    have em : (M.take k ++ m.drop k)[k]? = some m[k] := by
      rw [get_prefix _ _ _ (by omega)]; simp
    have ev : (V.take k ++ v.drop k)[k]? = some v[k] := by
      rw [get_prefix _ _ _ (by omega)]; simp
    have ep : (P.take k ++ p.drop k)[k]? = some p[k] := by
      rw [get_prefix _ _ _ (by omega)]; simp
    have sm := set_prefix M m k M[k] (by simp) (by omega)
    have sv := set_prefix V v k V[k] (by simp) (by omega)
    have sp := set_prefix P p k P[k] (by simp) (by omega)
    have gm : (M.take (k + 1) ++ m.drop (k + 1))[k]? = some M[k] := by
      rw [List.getElem?_append_left (by simp; omega)]; simp
    have gv : (V.take (k + 1) ++ v.drop (k + 1))[k]? = some V[k] := by
      rw [List.getElem?_append_left (by simp; omega)]; simp
    have eg : g[k]? = some g[k] := by simp
    simp only [body, eg, em, ev, ep, Option.bind_eq_bind, Option.bind_some]
    rw [← hM k hk', ← hV k hk', sm, sv]
    simp only [gm, gv, Option.bind_some]
    rw [← hP k hk', sp]
    rfl

theorem bin_same (f : α → α → α) (a b : List α) (h : a.length = b.length) :
    bin f a b = some (List.zipWith f a b) := by simp [bin, h]

/-- The whole loop, for final moments `M` and `V`, is the old parameter expression. -/
theorem loop_full (o : Ops α) (h : Hyper α) (factor : α) (fm fv : Bool) (g m v p M V : List α)
    (lm : m.length = g.length) (lv : v.length = g.length) (lp : p.length = g.length)
    (lM : M.length = g.length) (lV : V.length = g.length)
    (hM : ∀ i (hi : i < g.length), M[i] = if fm then o.mul g[i] (o.sub o.one h.beta1)
      else o.add (o.mul m[i] h.beta1) (o.mul g[i] (o.sub o.one h.beta1)))
    (hV : ∀ i (hi : i < g.length), V[i] = if fv then
        o.mul (o.mul g[i] g[i]) (o.sub o.one h.beta2)
      else o.add (o.mul v[i] h.beta2) (o.mul (o.mul g[i] g[i]) (o.sub o.one h.beta2))) :
    loop (body o h factor fm fv g) g.length (m, v, p) =
      (do
        let q ← bin o.div M ((V.map o.sqrt).map fun x => o.add x h.eps)
        let p' ← bin o.sub (p.map fun x => o.mul x factor) (q.map fun x => o.mul x h.lrT)
        return (M, V, p')) := by
  rw [bin_same _ _ _ (by simp [lM, lV])]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [bin_same _ _ _ (by simp [lM, lV, lp]), Option.bind_some]
  rw [loop_prefix o h factor fm fv g m v p M V
    (List.zipWith o.sub (p.map fun x => o.mul x factor)
      ((List.zipWith o.div M ((V.map o.sqrt).map fun x => o.add x h.eps)).map
        fun x => o.mul x h.lrT))
    lm lv lp lM lV (by simp [lM, lV, lp]) hM hV (by intro i hi; simp) _ (Nat.le_refl _)]
  rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega),
    List.take_of_length_le (by simp [lM, lV, lp]), List.drop_eq_nil_of_le (by omega),
    List.drop_eq_nil_of_le (by omega), List.drop_eq_nil_of_le (by omega)]
  simp

/-- The assertions of `apply`: every buffer that exists, and `param`, is as long as `grad`. -/
def LengthsMatch (g : List α) (m v : Option (List α)) (p : List α) : Prop :=
  (∀ m', m = some m' → m'.length = g.length) ∧ (∀ v', v = some v' → v'.length = g.length) ∧
    p.length = g.length

/-- One old moment array, entry by entry. A missing buffer drops the first term. -/
theorem oldMoment_spec (o : Ops α) (beta : α) (g : List α) (w : Option (List α))
    (hw : ∀ w', w = some w' → w'.length = g.length) :
    ∃ r, oldMoment o beta g w = some r ∧ r.length = g.length ∧
      (w.getD (List.replicate g.length o.zero)).length = g.length ∧
      ∀ i (_ : i < g.length) (_ : i < r.length)
        (_ : i < (w.getD (List.replicate g.length o.zero)).length),
        r[i] = if w.isNone then o.mul g[i] (o.sub o.one beta)
          else o.add (o.mul (w.getD (List.replicate g.length o.zero))[i] beta)
            (o.mul g[i] (o.sub o.one beta)) := by
  cases w with
  | none => exact ⟨_, rfl, by simp, by simp, by simp⟩
  | some w =>
    have hl := hw w rfl
    exact ⟨_, bin_same _ _ _ (by simp [hl]), by simp [hl], by simp [hl], by simp⟩

/-- For equal lengths neither side panics, and they agree. -/
theorem apply_and_old (o : Ops α) (h : Hyper α) (factor : α) (g : List α)
    (m v : Option (List α)) (p : List α) (hl : LengthsMatch g m v p) :
    ∃ r, apply o h factor g m v p = some r ∧ oldAdamW o h factor g m v p = some r := by
  obtain ⟨hm, hv, hp⟩ := hl
  obtain ⟨M, eM, lM, lm, sM⟩ := oldMoment_spec o h.beta1 g m hm
  obtain ⟨V, eV, lV, lv, sV⟩ := oldMoment_spec o h.beta2 (List.zipWith o.mul g g) v
    (by simpa using hv)
  simp only [List.length_zipWith, Nat.min_self, List.getElem_zipWith] at lV lv sV
  have hdiv := bin_same o.div M ((V.map o.sqrt).map fun x => o.add x h.eps) (by simp [lM, lV])
  have hsub := bin_same o.sub (p.map fun x => o.mul x factor)
    ((List.zipWith o.div M ((V.map o.sqrt).map fun x => o.add x h.eps)).map
      fun x => o.mul x h.lrT) (by simp [lM, lV, hp])
  refine ⟨(M, V, List.zipWith o.sub (p.map fun x => o.mul x factor)
    ((List.zipWith o.div M ((V.map o.sqrt).map fun x => o.add x h.eps)).map
      fun x => o.mul x h.lrT)), ?_, ?_⟩
  rotate_left
  · simp only [oldAdamW, oldTerms, eM, bin_same o.mul g g rfl, eV, Option.bind_eq_bind,
      Option.bind_some, hdiv, Option.pure_def, hsub]
  · simp only [apply]
    rw [if_pos ⟨lm.symm, lv.symm, hp.symm⟩,
      loop_full o h factor _ _ g _ _ p M V lm lv hp lM lV
        (fun i hi => sM i hi (by omega) (by omega))
        (fun i hi => sV i hi (by omega) (by omega))]
    simp only [hdiv, hsub, Option.bind_eq_bind, Option.bind_some, Option.pure_def]

-- Status: proved
/-- AdamW: for equal lengths the in-place loop returns the old moments and the old parameters,
with or without existing buffers. No algebraic law is used. -/
theorem apply_eq_oldAdamW (o : Ops α) (h : Hyper α) (factor : α) (g : List α)
    (m v : Option (List α)) (p : List α) (hl : LengthsMatch g m v p) :
    apply o h factor g m v p = oldAdamW o h factor g m v p := by
  obtain ⟨r, h1, h2⟩ := apply_and_old o h factor g m v p hl
  rw [h1, h2]

theorem bin_mul_one (o : Ops α) (h1 : ∀ p u, o.sub (o.mul p o.one) u = o.sub p u)
    (p u : List α) : bin o.sub (p.map fun x => o.mul x o.one) u = bin o.sub p u := by
  by_cases hl : p.length = u.length
  · simp [bin, hl, List.zipWith_map_left, h1]
  · match p, u with
    | [], [] => simp at hl
    | [], [y] => simp [bin]
    | [], _ :: _ :: _ => simp [bin]
    | [x], [] => simp [bin]
    | [x], [y] => simp at hl
    | [x], _ :: _ :: _ => simp [bin, h1]
    | _ :: _ :: _, [] => simp [bin]
    | _ :: _ :: _, [y] => simp [bin, h1]
    | _ :: _ :: _, _ :: _ :: _ => simp_all [bin]

-- Status: proved
/-- Adam passes a factor of one. Given `p * 1 - u = p - u`, the in-place loop returns the old
moments and the old parameters. -/
theorem apply_one_eq_oldAdam (o : Ops α) (h : Hyper α) (g : List α) (m v : Option (List α))
    (p : List α) (hl : LengthsMatch g m v p)
    (h1 : ∀ p u, o.sub (o.mul p o.one) u = o.sub p u) :
    apply o h o.one g m v p = oldAdam o h g m v p := by
  rw [apply_eq_oldAdamW o h o.one g m v p hl]
  simp only [oldAdamW, oldAdam, bin_mul_one o h1]

-- Status: proved
/-- The new code panics exactly when a length does not match. -/
theorem apply_eq_none_iff (o : Ops α) (h : Hyper α) (factor : α) (g : List α)
    (m v : Option (List α)) (p : List α) :
    apply o h factor g m v p = none ↔ ¬ LengthsMatch g m v p := by
  constructor
  · intro hn hl
    obtain ⟨r, h1, _⟩ := apply_and_old o h factor g m v p hl
    simp [hn] at h1
  · intro hl
    unfold apply
    apply if_neg
    rintro ⟨h1, h2, h3⟩
    refine hl ⟨?_, ?_, h3.symm⟩
    · rintro m' rfl; simpa using h1.symm
    · rintro v' rfl; simpa using h2.symm

-- Status: proved
/-- A difference: for a one-element gradient on a two-element parameter the old code repeated the
update for both elements. The new code panics. -/
theorem broadcast_differs (o : Ops α) (h : Hyper α) (factor x a b : α) :
    apply o h factor [x] none none [a, b] = none ∧
      ∃ m v p, oldAdamW o h factor [x] none none [a, b] = some (m, v, p) ∧ p.length = 2 := by
  constructor
  · simp [apply]
  · exact ⟨_, _, _, rfl, rfl⟩

#check @apply_eq_oldAdamW
#check @apply_one_eq_oldAdam
#check @apply_eq_none_iff
-- Status: proved
/-- REF-12: AdamW, and Adam where multiplying by one changes nothing. -/
theorem adam_and_adamW (o : Ops α) (h : Hyper α) (g : List α) (m v : Option (List α)) (p : List α)
    (hl : LengthsMatch g m v p) (h1 : ∀ p u, o.sub (o.mul p o.one) u = o.sub p u) :
    (∀ factor, apply o h factor g m v p = oldAdamW o h factor g m v p) ∧
    apply o h o.one g m v p = oldAdam o h g m v p :=
  ⟨fun factor => apply_eq_oldAdamW o h factor g m v p hl, apply_one_eq_oldAdam o h g m v p hl h1⟩

#check @broadcast_differs

end ProvableContracts.Refinement.SmallAdam
