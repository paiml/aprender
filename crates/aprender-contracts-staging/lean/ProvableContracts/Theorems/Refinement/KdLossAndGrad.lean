/-!
# `kd_loss_and_grad` equals the old `kd_loss` and the old `kd_logit_gradient`

Models `entrenar_distill::kd_step::kd_loss_and_grad` (new) against the two functions that a
training step called before it. The old pair computed the plain softmax twice and each softened
softmax twice, and wrote the gradient into a new zero vector. The new function computes each
softmax once, reads the cross-entropy loss from the plain softmax before it subtracts the one-hot
label from that same buffer, and then mixes the gradient in place.

`α` is any type with any operations (`Ops`): no algebraic law is assumed, so the equality holds
for `f32` as it is rounded, with `-0.0`, infinities and NaN. `none` stands for a Rust panic (failed
length check or index out of bounds), so the equality also covers when the two sides panic.

Not covered: that `f32` functions such as `exp` give the same result for the same argument (they
are functions here), the panic message, and the loops of `kd_step` over a batch.
-/

namespace ProvableContracts.Refinement.KdLossAndGrad

variable {α : Type _}

/-- The `f32` operations and constants the code uses. Nothing is assumed about them. -/
structure Ops (α : Type _) where
  (add sub mul div max : α → α → α)
  (exp ln neg : α → α)
  /-- `x > 0.0` -/
  pos : α → Bool
  /-- `x >= 1.0` -/
  geOne : α → Bool
  /-- `n as f32` -/
  ofNat : Nat → α
  /-- `zero` is `0.0`, `sumStart` the start of `iter().sum()`, `floorP` is `1e-9`, `floorT` is
  `1e-6`. -/
  (zero one negInf sumStart floorP floorT : α)

/-- `for i in i..i + k`, where `none` is a panic. -/
def loop {σ : Type _} (body : Nat → σ → Option σ) : Nat → Nat → σ → Option σ
  | 0, _, s => some s
  | k + 1, i, s => (body i s).bind (loop body k (i + 1))

/-- `l[i] = v` with its bounds check. -/
def write (l : List α) (i : Nat) (v : α) : Option (List α) :=
  if i < l.length then some (l.set i v) else none

/-- `softmax`, which did not change. -/
def softmax (o : Ops α) (xs : List α) : List α :=
  let m := xs.foldl o.max o.negInf
  let exps := xs.map fun x => o.exp (o.sub x m)
  let z := exps.foldl o.add o.sumStart
  if o.pos z then exps.map fun x => o.div x z
  else List.replicate xs.length (o.div o.one (o.ofNat xs.length))

/-! ## Old code -/

/-- `kd_logit_gradient` before the change: its own three softmaxes, a new output vector. -/
def oldGrad (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) : Option (List α) :=
  if s.length ≠ t.length then none else
  let n := s.length
  let p := softmax o s
  let ce := if h : label < p.length then p.set label (o.sub p[label] o.one) else p
  if o.geOne alpha then some ce else
  let tSafe := o.max temp o.floorT
  let pS := softmax o (s.map fun x => o.div x tSafe)
  let pT := softmax o (t.map fun x => o.div x tSafe)
  loop (fun i out =>
    pS[i]?.bind fun a => pT[i]?.bind fun b => ce[i]?.bind fun c =>
      write out i (o.add (o.mul alpha c)
        (o.mul (o.sub o.one alpha) (o.mul tSafe (o.sub a b)))))
    n 0 (List.replicate n o.zero)

/-- `kd_loss` before the change: its own three softmaxes. -/
def oldLoss (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) : Option α :=
  let p := softmax o s
  let ce := if h : label < p.length then o.neg (o.ln (o.max p[label] o.floorP)) else o.zero
  if o.geOne alpha then some ce else
  let tSafe := o.max temp o.floorT
  let pS := softmax o (s.map fun x => o.div x tSafe)
  let pT := softmax o (t.map fun x => o.div x tSafe)
  (loop (fun i kl => pT[i]?.bind fun b =>
      if o.pos b then pS[i]?.bind fun a =>
        some (o.add kl (o.mul b (o.sub (o.ln (o.max b o.floorP)) (o.ln (o.max a o.floorP)))))
      else some kl) pT.length 0 o.zero).map fun kl =>
    o.add (o.mul alpha ce) (o.mul (o.mul (o.mul (o.sub o.one alpha) tSafe) tSafe) kl)

/-! ## New code -/

/-- `ce_loss` -/
def ceLoss (o : Ops α) (probs : List α) (label : Nat) : α :=
  match probs[label]? with
  | some p => o.neg (o.ln (o.max p o.floorP))
  | none => o.zero

/-- `subtract_one_hot` -/
def subtractOneHot (o : Ops α) (probs : List α) (label : Nat) : List α :=
  probs.modify label fun p => o.sub p o.one

/-- `SoftTargets` -/
structure SoftTargets (α : Type _) where
  temperature : α
  student : List α
  teacher : List α

/-- `SoftTargets::new` -/
def SoftTargets.new (o : Ops α) (s t : List α) (temp : α) : SoftTargets α :=
  let tSafe := o.max temp o.floorT
  { temperature := tSafe
    student := softmax o (s.map fun x => o.div x tSafe)
    teacher := softmax o (t.map fun x => o.div x tSafe) }

/-- `SoftTargets::forward_kl` -/
def SoftTargets.forwardKl (o : Ops α) (q : SoftTargets α) : Option α :=
  loop (fun i kl => q.teacher[i]?.bind fun b =>
      if o.pos b then q.student[i]?.bind fun a =>
        some (o.add kl (o.mul b (o.sub (o.ln (o.max b o.floorP)) (o.ln (o.max a o.floorP)))))
      else some kl) q.teacher.length 0 o.zero

/-- `SoftTargets::mix_loss` -/
def SoftTargets.mixLoss (o : Ops α) (q : SoftTargets α) (alpha ce : α) : Option α :=
  (q.forwardKl o).map fun kl => o.add (o.mul alpha ce)
    (o.mul (o.mul (o.mul (o.sub o.one alpha) q.temperature) q.temperature) kl)

/-- `SoftTargets::mix_gradient`: reads and writes the same buffer. -/
def SoftTargets.mixGradient (o : Ops α) (q : SoftTargets α) (alpha : α) (ce : List α) :
    Option (List α) :=
  loop (fun i g =>
    q.student[i]?.bind fun a => q.teacher[i]?.bind fun b => g[i]?.bind fun c =>
      write g i (o.add (o.mul alpha c)
        (o.mul (o.sub o.one alpha) (o.mul q.temperature (o.sub a b)))))
    ce.length 0 ce

/-- `kd_logit_gradient` after the change. -/
def newGrad (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) : Option (List α) :=
  if s.length ≠ t.length then none else
  let ce := subtractOneHot o (softmax o s) label
  if o.geOne alpha then some ce else (SoftTargets.new o s t temp).mixGradient o alpha ce

/-- `kd_loss` after the change. -/
def newLoss (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) : Option α :=
  let ce := ceLoss o (softmax o s) label
  if o.geOne alpha then some ce else (SoftTargets.new o s t temp).mixLoss o alpha ce

/-- `kd_loss_and_grad`: one buffer for the plain softmax, one `SoftTargets`. -/
def lossAndGrad (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) :
    Option (α × List α) :=
  if s.length ≠ t.length then none else
  let buf := softmax o s
  let ce := ceLoss o buf label
  let buf := subtractOneHot o buf label
  if o.geOne alpha then some (ce, buf) else
  let soft := SoftTargets.new o s t temp
  (soft.mixLoss o alpha ce).bind fun l => (soft.mixGradient o alpha buf).map fun g => (l, g)

/-! ## Proofs -/

-- Status: proved
/-- `softmax` keeps the length, on both branches. -/
theorem length_of_softmax (o : Ops α) (xs : List α) : (softmax o xs).length = xs.length := by
  simp only [softmax]
  split <;> simp

-- Status: proved
/-- Mixing into a new vector and mixing in place give the same vector, or panic together. The
state on the left is `out`, on the right the buffer `g` whose tail is still the input `ce`. -/
theorem in_place_eq_new_vector (f : Nat → α → Option α) (ce : List α) (k i : Nat)
    (out g : List α) (hk : i + k = ce.length) (hout : out.length = ce.length)
    (hg : g.length = ce.length) (hdone : ∀ j, j < i → out[j]? = g[j]?)
    (htodo : ∀ j, i ≤ j → g[j]? = ce[j]?) :
    loop (fun i out => (ce[i]?.bind (f i)).bind (write out i)) k i out =
      loop (fun i g => (g[i]?.bind (f i)).bind (write g i)) k i g := by
  induction k generalizing i out g with
  | zero =>
    have : out = g := by
      apply List.ext_getElem?
      intro j
      by_cases hj : j < i
      · exact hdone j hj
      · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]
    simp [loop, this]
  | succ k ih =>
    simp only [loop, htodo i (Nat.le_refl i)]
    cases ce[i]?.bind (f i) with
    | none => rfl
    | some v =>
      have ho : i < out.length := by omega
      have hi : i < g.length := by omega
      simp only [Option.bind_some, write, ho, hi, if_true]
      apply ih
      · omega
      · simpa using hout
      · simpa using hg
      · intro j hj
        by_cases hji : i = j
        · subst hji; simp [ho, hi]
        · rw [List.getElem?_set_ne hji, List.getElem?_set_ne hji]
          exact hdone j (by omega)
      · intro j hj
        rw [List.getElem?_set_ne (by omega)]
        exact htodo j (by omega)

/-- The loop bodies of both sides, with the read of the CE term moved to the front. Reads have no
effect, so the order in which two failing reads panic does not matter. -/
private theorem body_eq (a? b? c? : Option α) (v : α → α → α → α)
    (w : α → Option (List α)) :
    (a?.bind fun a => b?.bind fun b => c?.bind fun c => w (v a b c)) =
      (c?.bind fun c => a?.bind fun a => b?.map fun b => v a b c).bind w := by
  cases a? <;> cases b? <;> cases c? <;> rfl

private theorem one_hot_eq (o : Ops α) (p : List α) (label : Nat) :
    (if h : label < p.length then p.set label (o.sub p[label] o.one) else p) =
      subtractOneHot o p label := by
  split
  · rename_i h
    apply List.ext_getElem?
    intro j
    by_cases hj : label = j
    · subst hj; simp [subtractOneHot, h]
    · simp [subtractOneHot, hj]
  · rename_i h
    rw [subtractOneHot, List.modify_eq_self (by omega)]

private theorem ce_loss_eq (o : Ops α) (p : List α) (label : Nat) :
    (if h : label < p.length then o.neg (o.ln (o.max p[label] o.floorP)) else o.zero) =
      ceLoss o p label := by
  split <;> rename_i h <;> simp [ceLoss, h]

-- Status: proved
/-- `kd_logit_gradient` gives what it gave before, for every input. -/
theorem newGrad_eq_oldGrad (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) :
    newGrad o s t label temp alpha = oldGrad o s t label temp alpha := by
  simp only [newGrad, oldGrad, one_hot_eq, SoftTargets.new, SoftTargets.mixGradient, body_eq]
  have hlen : (subtractOneHot o (softmax o s) label).length = s.length := by
    simp [subtractOneHot, length_of_softmax]
  split
  · rfl
  · split
    · rfl
    · rw [hlen]
      exact (in_place_eq_new_vector _ _ _ _ _ _ (by omega) (by simp [hlen]) rfl
        (fun j hj => absurd hj (by omega)) (fun _ _ => rfl)).symm

-- Status: proved
/-- `kd_loss` gives what it gave before, for every input. -/
theorem newLoss_eq_oldLoss (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) :
    newLoss o s t label temp alpha = oldLoss o s t label temp alpha := by
  simp only [newLoss, oldLoss, ce_loss_eq]
  rfl

-- Status: proved
/-- One call of `kd_loss_and_grad` gives the old loss and the old gradient. It covers both sides
of the `alpha >= 1` test, a label outside the vocabulary, and logits of different lengths, where
the old pair of calls and the new call all fail. -/
theorem lossAndGrad_eq_old_pair (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α) :
    lossAndGrad o s t label temp alpha =
      (oldLoss o s t label temp alpha).bind fun l =>
        (oldGrad o s t label temp alpha).map fun g => (l, g) := by
  rw [← newGrad_eq_oldGrad, ← newLoss_eq_oldLoss]
  simp only [lossAndGrad, newLoss, newGrad]
  by_cases hl : s.length ≠ t.length
  · simp [hl]
  · by_cases ha : o.geOne alpha = true <;> simp [hl, ha]

-- Status: proved
/-- A label outside the vocabulary with `alpha >= 1`: the loss is `0.0` and the gradient is the
plain softmax. -/
theorem label_out_of_range (o : Ops α) (s t : List α) (label : Nat) (temp alpha : α)
    (hlen : s.length = t.length) (hlabel : s.length ≤ label) (ha : o.geOne alpha = true) :
    lossAndGrad o s t label temp alpha = some (o.zero, softmax o s) := by
  have h : (softmax o s).length ≤ label := by rw [length_of_softmax]; exact hlabel
  simp [lossAndGrad, hlen, ha, ceLoss, subtractOneHot, h, List.modify_eq_self]

#check @newGrad_eq_oldGrad
#check @newLoss_eq_oldLoss
#check @lossAndGrad_eq_old_pair
#check @label_out_of_range

end ProvableContracts.Refinement.KdLossAndGrad
