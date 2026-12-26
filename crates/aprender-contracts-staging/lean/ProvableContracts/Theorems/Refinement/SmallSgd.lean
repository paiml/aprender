/-!
# The small-tensor SGD loops give the results of the array expressions they replaced

Models `entrenar::optim::sgd::SGD::momentum_step_small` and `sub_scaled`, the update for tensors
below 16 elements. The old code built a scaled array and then combined it with another; the new code
does both operations on each element in one pass, in place.

`α` is any type with any `add`, `sub` and `mul`: no algebraic law is assumed, so the equality holds
for `f32` as it is rounded, `-0.0`, infinities and NaN included. A panic is `none`.

Not covered: the SIMD path for 16 elements and up, whose statements did not change, NaN payloads
that Rust leaves unspecified, and arrays with a stride. The new code panics on a strided gradient
or parameter (`as_slice().expect(..)`), where the old small path accepted one.
-/

namespace ProvableContracts.Refinement.SmallSgd

variable {α : Type _}

/-- An `ndarray` binary operator on 1-d arrays: equal lengths pair up, an array of length one is
repeated, anything else panics. -/
def bin (f : α → α → α) (a b : List α) : Option (List α) :=
  if a.length = b.length then some (List.zipWith f a b)
  else match a, b with
    | [x], b => some (b.map fun y => f x y)
    | a, [y] => some (a.map fun x => f x y)
    | _, _ => none

/-! ## Old code: one array per term. A step returns the velocity buffer and the parameter. -/

/-- `velocity = v * momentum + grad` (or `grad.clone()`), then `param - velocity * lr`. -/
def oldMomentum (add sub mul : α → α → α) (momentum lr : α) (g : List α) (v : Option (List α))
    (p : List α) : Option (Option (List α) × List α) := do
  let velocity ← match v with
    | some v => bin add (v.map fun x => mul x momentum) g
    | none => some g
  let p' ← bin sub p (velocity.map fun x => mul x lr)
  return (some velocity, p')

/-- `param - grad * lr`; the buffer is left alone. -/
def oldPlain (sub mul : α → α → α) (lr : α) (g : List α) (v : Option (List α)) (p : List α) :
    Option (Option (List α) × List α) := do
  let p' ← bin sub p (g.map fun x => mul x lr)
  return (v, p')

/-! ## New code: one pass per buffer, in place -/

/-- `for (p, x) in param.iter_mut().zip(x) { *p -= x * lr }`; `zip` stops at the shorter slice and
later entries of `param` stay. -/
def subScaledLoop (sub mul : α → α → α) (lr : α) : List α → List α → List α
  | p :: ps, x :: xs => sub p (mul x lr) :: subScaledLoop sub mul lr ps xs
  | ps, _ => ps

/-- `sub_scaled`: assert the lengths, then loop. -/
def subScaled (sub mul : α → α → α) (lr : α) (p x : List α) : Option (List α) :=
  if p.length = x.length then some (subScaledLoop sub mul lr p x) else none

/-- `for (v, g) in velocity.iter_mut().zip(grad) { *v = *v * momentum + g }`. -/
def velocityLoop (add mul : α → α → α) (momentum : α) : List α → List α → List α
  | v :: vs, g :: gs => add (mul v momentum) g :: velocityLoop add mul momentum vs gs
  | vs, _ => vs

/-- `momentum_step_small`: the first step copies the gradient. -/
def newMomentum (add sub mul : α → α → α) (momentum lr : α) (g : List α) (v : Option (List α))
    (p : List α) : Option (Option (List α) × List α) := do
  let velocity ← match v with
    | some v => if v.length = g.length then some (velocityLoop add mul momentum v g) else none
    | none => some g
  let p' ← subScaled sub mul lr p velocity
  return (some velocity, p')

/-- The step without momentum: `sub_scaled(param, grad, lr)`. -/
def newPlain (sub mul : α → α → α) (lr : α) (g : List α) (v : Option (List α)) (p : List α) :
    Option (Option (List α) × List α) := do
  let p' ← subScaled sub mul lr p g
  return (v, p')

/-! ## Proof -/

theorem subScaled_eq (sub mul : α → α → α) (lr : α) (p x : List α) (h : p.length = x.length) :
    subScaled sub mul lr p x = bin sub p (x.map fun a => mul a lr) := by
  simp only [subScaled, bin, List.length_map, h, if_true]
  congr 1
  induction p generalizing x with
  | nil => simp [subScaledLoop]
  | cons a p ih =>
    cases x with
    | nil => simp at h
    | cons b x => simp [subScaledLoop, ih x (by simpa using h)]

theorem velocityLoop_eq (add mul : α → α → α) (momentum : α) (v g : List α)
    (h : v.length = g.length) :
    velocityLoop add mul momentum v g = List.zipWith add (v.map fun a => mul a momentum) g := by
  induction v generalizing g with
  | nil => simp [velocityLoop]
  | cons a v ih =>
    cases g with
    | nil => simp at h
    | cons b g => simp [velocityLoop, ih g (by simpa using h)]

-- Status: proved
/-- With momentum, on the first step and on later ones: when the buffer (if any) and the parameter
are as long as the gradient, the new velocity and parameter are the old ones. -/
theorem newMomentum_eq_old (add sub mul : α → α → α) (momentum lr : α) (g : List α)
    (v : Option (List α)) (p : List α) (hv : ∀ v', v = some v' → v'.length = g.length)
    (hp : p.length = g.length) :
    newMomentum add sub mul momentum lr g v p = oldMomentum add sub mul momentum lr g v p := by
  cases v with
  | none => simp [newMomentum, oldMomentum, subScaled_eq _ _ _ _ _ hp]
  | some v =>
    have hl := hv v rfl
    simp [newMomentum, oldMomentum, bin, hl, velocityLoop_eq, subScaled_eq, hp]

-- Status: proved
/-- Without momentum the new parameter is the old one for equal lengths. -/
theorem newPlain_eq_old (sub mul : α → α → α) (lr : α) (g : List α) (v : Option (List α))
    (p : List α) (hp : p.length = g.length) :
    newPlain sub mul lr g v p = oldPlain sub mul lr g v p := by
  simp [newPlain, oldPlain, subScaled_eq _ _ _ _ _ hp]

-- Status: proved
/-- The new momentum step panics exactly when a length does not match. -/
theorem newMomentum_eq_none_iff (add sub mul : α → α → α) (momentum lr : α) (g : List α)
    (v : Option (List α)) (p : List α) :
    newMomentum add sub mul momentum lr g v p = none ↔
      ¬ ((∀ v', v = some v' → v'.length = g.length) ∧ p.length = g.length) := by
  cases v with
  | none => simp [newMomentum, subScaled]
  | some v =>
    by_cases hv : v.length = g.length
    · simp [newMomentum, subScaled, hv, velocityLoop_eq]
    · simp [newMomentum, hv]

-- Status: proved
/-- The new step without momentum panics exactly when the parameter and the gradient differ in
length. -/
theorem newPlain_eq_none_iff (sub mul : α → α → α) (lr : α) (g : List α) (v : Option (List α))
    (p : List α) : newPlain sub mul lr g v p = none ↔ p.length ≠ g.length := by
  simp [newPlain, subScaled]

-- Status: proved
/-- A difference: for a one-element gradient on a two-element parameter the old code repeated the
update for both elements. The new code panics. -/
theorem broadcast_differs (sub mul : α → α → α) (lr x a b : α) :
    newPlain sub mul lr [x] none [a, b] = none ∧
      oldPlain sub mul lr [x] none [a, b] =
        some (none, [sub a (mul x lr), sub b (mul x lr)]) := by
  constructor
  · simp [newPlain, subScaled]
  · simp [oldPlain, bin]

#check @newMomentum_eq_old
#check @newPlain_eq_old
#check @newMomentum_eq_none_iff
#check @newPlain_eq_none_iff
-- Status: proved
/-- REF-13: with momentum, on the first step (`v = none`) and later, and without. -/
theorem momentum_and_plain (add sub mul : α → α → α) (momentum lr : α) (g : List α)
    (v : Option (List α)) (p : List α) (hv : ∀ v', v = some v' → v'.length = g.length)
    (hp : p.length = g.length) :
    newMomentum add sub mul momentum lr g v p = oldMomentum add sub mul momentum lr g v p ∧
    newPlain sub mul lr g v p = oldPlain sub mul lr g v p :=
  ⟨newMomentum_eq_old add sub mul momentum lr g v p hv hp, newPlain_eq_old sub mul lr g v p hp⟩

#check @broadcast_differs

end ProvableContracts.Refinement.SmallSgd
