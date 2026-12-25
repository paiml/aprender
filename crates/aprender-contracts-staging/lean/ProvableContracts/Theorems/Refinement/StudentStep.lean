/-!
# The fixture student's per-position step on borrowed rows equals the step on copied rows

Models `entrenar_distill::student_provider::FixtureStudent::apply_kd_gradient_per_position`. The
old path was the trait default: copy every `[batch][position]` row into one list, return when the
list is empty, else call `apply_kd_gradient`. The new path keeps a list of borrows, which are
positions `(batch, position)` of rows in the caller's gradient, and reads through them. What needs
a proof is that borrow number `i` is copied row number `i`, for a ragged gradient too: the order of
the additions and the row number in the error depend on it.

`α` is any type with any `add`, `sub`, `mul` and `div`: no algebraic law is assumed, so the
equality holds for `f32` as it is rounded. `none` stands for an index panic.

Not covered: the text of the error, and other students (they keep the trait default).
-/

namespace ProvableContracts.Refinement.StudentStep

variable {α : Type _}

/-- The `f32` operations; `sumStart` is where `iter().sum()` starts. -/
structure Ops (α : Type _) where
  (add sub mul div : α → α → α)
  ofNat : Nat → α
  sumStart : α

/-- Failure of the shape check: the row number and its length. -/
abbrev Step (α : Type _) := Option (Except (Nat × Nat) (List α))

/-! ## Old code -/

/-- The shape check over copied rows: the first row whose length is not `vocab`. -/
def checkRows (vocab : Nat) : Nat → List (List α) → Option (Nat × Nat)
  | _, [] => none
  | i, row :: rest =>
    if row.length ≠ vocab then some (i, row.length) else checkRows vocab (i + 1) rest

/-- `for j in 0..vocab { mean = sum(row[j]) / batch; logits[j] -= lr * mean }` -/
def descend (o : Ops α) (rows : List (List α)) (lr : α) : Nat → Nat → List α → Option (List α)
  | 0, _, logits => some logits
  | k + 1, j, logits =>
    (rows.foldlM (fun acc row => row[j]?.map (o.add acc)) o.sumStart).bind fun sum =>
      logits[j]?.bind fun l =>
        descend o rows lr k (j + 1)
          (logits.set j (o.sub l (o.mul lr (o.div sum (o.ofNat rows.length)))))

/-- `FixtureStudent::apply_kd_gradient` before the change. -/
def oldApply (o : Ops α) (vocab : Nat) (lr : α) (logits : List α) (rows : List (List α)) :
    Step α :=
  if rows.isEmpty then some (.ok logits) else
  match checkRows vocab 0 rows with
  | some e => some (.error e)
  | none => (descend o rows lr vocab 0 logits).map .ok

/-- The trait default: copy all rows, return early when there are none, else delegate. -/
def oldPerPosition (o : Ops α) (vocab : Nat) (lr : α) (logits : List α)
    (gradient : List (List (List α))) : Step α :=
  let flat := gradient.flatMap fun rows => rows.map id
  if flat.isEmpty then some (.ok logits) else oldApply o vocab lr logits flat

/-! ## New code: rows are read through borrows of type `β` -/

/-- The shape check through borrows. -/
def checkRefs {β : Type _} (deref : β → Option (List α)) (vocab : Nat) :
    Nat → List β → Option (Option (Nat × Nat))
  | _, [] => some none
  | i, r :: rest => (deref r).bind fun row =>
    if row.length ≠ vocab then some (some (i, row.length)) else checkRefs deref vocab (i + 1) rest

/-- The update loop through borrows. -/
def descendRefs {β : Type _} (o : Ops α) (deref : β → Option (List α)) (rows : List β) (lr : α) :
    Nat → Nat → List α → Option (List α)
  | 0, _, logits => some logits
  | k + 1, j, logits =>
    (rows.foldlM (fun acc r => (deref r).bind fun row => row[j]?.map (o.add acc)) o.sumStart).bind
      fun sum => logits[j]?.bind fun l =>
        descendRefs o deref rows lr k (j + 1)
          (logits.set j (o.sub l (o.mul lr (o.div sum (o.ofNat rows.length)))))

/-- `FixtureStudent::step_on_rows` -/
def stepOnRows {β : Type _} (o : Ops α) (deref : β → Option (List α)) (vocab : Nat) (lr : α)
    (logits : List α) (rows : List β) : Step α :=
  if rows.isEmpty then some (.ok logits) else
  (checkRefs deref vocab 0 rows).bind fun
  | some e => some (.error e)
  | none => (descendRefs o deref rows lr vocab 0 logits).map .ok

/-- `gradient.iter().flatten().map(Vec::as_slice)`: borrow `(b, p)` is row `p` of batch `b`. -/
def borrows (gradient : List (List (List α))) : List (Nat × Nat) :=
  gradient.zipIdx.flatMap fun (rows, b) => (List.range rows.length).map fun p => (b, p)

/-- Read through a borrow. -/
def deref (gradient : List (List (List α))) (r : Nat × Nat) : Option (List α) :=
  gradient[r.1]?.bind fun rows => rows[r.2]?

/-- `apply_kd_gradient_per_position` after the change. -/
def newPerPosition (o : Ops α) (vocab : Nat) (lr : α) (logits : List α)
    (gradient : List (List (List α))) : Step α :=
  stepOnRows o (deref gradient) vocab lr logits (borrows gradient)

/-- `apply_kd_gradient` after the change: borrow `b` is row `b`. -/
def newApply (o : Ops α) (vocab : Nat) (lr : α) (logits : List α) (gradient : List (List α)) :
    Step α :=
  stepOnRows o (fun b => gradient[b]?) vocab lr logits (List.range gradient.length)

/-! ## Proofs -/

private theorem range_reads (rows : List α) :
    (List.range rows.length).map (fun p => rows[p]?) = rows.map some := by
  apply List.ext_getElem?
  intro i
  by_cases h : i < rows.length <;> simp [h]

-- Status: proved
/-- Borrow number `i` reads copied row number `i`, for any batch and position counts. -/
theorem borrows_read_flat_rows (gradient : List (List (List α))) :
    (borrows gradient).map (deref gradient) =
      (gradient.flatMap fun rows => rows.map id).map some := by
  have h : ∀ q ∈ gradient.zipIdx,
      ((List.range q.1.length).map fun p => (q.2, p)).map (deref gradient) = q.1.map some := by
    intro q hq
    have hb : gradient[q.2]? = some q.1 := List.mem_zipIdx_iff_getElem?.mp hq
    simpa [deref, hb, Function.comp_def] using range_reads q.1
  calc (borrows gradient).map (deref gradient)
      = gradient.zipIdx.flatMap fun q => q.1.map some := by
        rw [borrows, List.map_flatMap, List.flatMap_def, List.flatMap_def,
          List.map_congr_left h]
    _ = (gradient.zipIdx.map Prod.fst).flatMap fun rows => rows.map some := by
        rw [List.flatMap_map]
    _ = _ := by simp only [List.zipIdx_map_fst, List.map_flatMap, List.map_id]

private theorem checkRefs_eq {β : Type _} (d : β → Option (List α)) (vocab : Nat) (rs : List β)
    (rows : List (List α)) (h : rs.map d = rows.map some) (i : Nat) :
    checkRefs d vocab i rs = some (checkRows vocab i rows) := by
  induction rs generalizing rows i with
  | nil => cases rows with
    | nil => rfl
    | cons _ _ => simp at h
  | cons r rs ih => cases rows with
    | nil => simp at h
    | cons row rows =>
      simp only [List.map_cons, List.cons.injEq] at h
      simp only [checkRefs, checkRows, h.1, Option.bind_some, ih rows h.2]
      split <;> rfl

private theorem fold_refs_eq {β : Type _} (o : Ops α) (d : β → Option (List α)) (rs : List β)
    (rows : List (List α)) (h : rs.map d = rows.map some) (j : Nat) (acc : α) :
    rs.foldlM (fun acc r => (d r).bind fun row => row[j]?.map (o.add acc)) acc =
      rows.foldlM (fun acc row => row[j]?.map (o.add acc)) acc := by
  induction rs generalizing rows acc with
  | nil => cases rows with
    | nil => rfl
    | cons _ _ => simp at h
  | cons r rs ih => cases rows with
    | nil => simp at h
    | cons row rows =>
      simp only [List.map_cons, List.cons.injEq] at h
      simp only [List.foldlM_cons, h.1, Option.bind_some, ih rows h.2]

private theorem descendRefs_eq {β : Type _} (o : Ops α) (d : β → Option (List α)) (rs : List β)
    (rows : List (List α)) (h : rs.map d = rows.map some) (lr : α) (k j : Nat) (logits : List α) :
    descendRefs o d rs lr k j logits = descend o rows lr k j logits := by
  have hl : rs.length = rows.length := by simpa using congrArg List.length h
  induction k generalizing j logits with
  | zero => rfl
  | succ k ih => simp only [descendRefs, descend, fold_refs_eq o d rs rows h, hl, ih]

-- Status: proved
/-- If borrow `i` reads row `i`, the step through borrows is the old step on those rows: same
logits, same error row and length, same panics. -/
theorem stepOnRows_eq_oldApply {β : Type _} (o : Ops α) (d : β → Option (List α)) (vocab : Nat)
    (lr : α) (logits : List α) (rs : List β) (rows : List (List α))
    (h : rs.map d = rows.map some) :
    stepOnRows o d vocab lr logits rs = oldApply o vocab lr logits rows := by
  have he : rs.isEmpty = rows.isEmpty := by simpa using congrArg List.isEmpty h
  simp only [stepOnRows, oldApply, checkRefs_eq d vocab rs rows h, descendRefs_eq o d rs rows h, he,
    Option.bind_some]

-- Status: proved
/-- The new per-position step equals the trait default, for every gradient, ragged or not. -/
theorem newPerPosition_eq_oldPerPosition (o : Ops α) (vocab : Nat) (lr : α) (logits : List α)
    (gradient : List (List (List α))) :
    newPerPosition o vocab lr logits gradient = oldPerPosition o vocab lr logits gradient := by
  rw [newPerPosition,
    stepOnRows_eq_oldApply o _ vocab lr logits _ _ (borrows_read_flat_rows gradient)]
  simp only [oldPerPosition, oldApply]
  split <;> simp_all

-- Status: proved
/-- The one-row-per-batch step equals what it was before. -/
theorem newApply_eq_oldApply (o : Ops α) (vocab : Nat) (lr : α) (logits : List α)
    (gradient : List (List α)) :
    newApply o vocab lr logits gradient = oldApply o vocab lr logits gradient :=
  stepOnRows_eq_oldApply o _ vocab lr logits _ _ (range_reads gradient)

#check @borrows_read_flat_rows
#check @stepOnRows_eq_oldApply
#check @newPerPosition_eq_oldPerPosition
#check @newApply_eq_oldApply

end ProvableContracts.Refinement.StudentStep
