/-!
# A trainer built from an init file does not depend on the start values

Models `entrenar::train::pretrain_real::trainer_from_init_tensors` with
`populate_trainer_from_init_tensors`, `build_shared_trainer_with_init`, and the start values of
`entrenar::transformer::init::{rand_normal_seeded, with_zero_init}`. The old code built the model
with random weights, then read and checked the init file, then replaced the weights. The new code
reads and checks the file first, builds the model with zero weights, then replaces them.
`cuda_builder_same_result` covers the same change in
`entrenar::train::pretrain_real_cuda::build_shared_cuda_trainer_with_init`.

`α` is any type and no operation on it is used: weights are only copied, so the equality holds for
`f32` bit for bit.

Two differences are proved, not hidden (`builder_when_file_is_bad`). If the file does not load or
does not match its architecture claim, the new code leaves the global init seed as it was, where the
old code had set it. If building the model would panic as well, the old code panicked and the new
code returns the file error.

Not covered: LoRA layers, which `TransformerTrainer::new` would clone from the start weights before
the file replaces them (no caller sets `lora_rank` on this path); a parameter that has no name (the
Rust test counts them for a decoder with biases); the reset of the thread-local flag after
`with_zero_init`.
-/

namespace ProvableContracts.Refinement.ZeroStartInit

variable {α : Type _}

/-- A weight: the values and `requires_grad`. -/
structure Tensor (α : Type _) where
  data : List α
  grad : Bool

/-- The parameters in `named_parameters()` order. -/
abbrev Model (α : Type _) := List (String × Tensor α)

/-! ## The model before the init file is applied -/

/-- How `Transformer::new` starts a parameter: a random draw, or a constant (norms, biases). -/
inductive Start (α : Type _) where
  | random (seedName : String)
  | constant (v : α)

/-- `rand_normal_seeded`: `draw` is the generator; inside `with_zero_init` the result is zeros. -/
def randNormal (zeroInit : Bool) (zero : α) (draw : String → Nat → α) (n : Nat)
    (seedName : String) : List α :=
  if zeroInit then List.replicate n zero else (List.range n).map (draw seedName)

/-- `Transformer::new` for a list of parameters: name, length, start rule. -/
def build (zeroInit : Bool) (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) : Model α :=
  config.map fun (name, n, start) => (name,
    { data := match start with
        | .random seedName => randNormal zeroInit zero draw n seedName
        | .constant v => List.replicate n v
      grad := true })

/-! ## `populate_trainer_from_init_tensors` -/

/-- One line of the error report. -/
inductive Problem where
  | wrongLength (name : String) (got want : Nat)
  | rejected (name : String)
  | missing (name : String)

/-- `set_named_parameter`: replaces the parameter of that name, `none` when there is none. -/
def setNamed (name : String) (value : Tensor α) : Model α → Option (Model α)
  | [] => none
  | (k, t) :: rest =>
    if k = name then some ((k, value) :: rest)
    else (setNamed name value rest).map fun r => (k, t) :: r

/-- Names and lengths, which is all that `expected` keeps of the start values. -/
def shape (m : Model α) : List (String × Nat) := m.map fun p => (p.1, p.2.data.length)

/-- One turn of the loop: model, count, errors so far. -/
def step (file : String → Option (List α)) (s : Model α × Nat × List Problem) (q : String × Nat) :
    Model α × Nat × List Problem :=
  match file q.1 with
  | some data =>
    if data.length ≠ q.2 then (s.1, s.2.1, s.2.2 ++ [.wrongLength q.1 data.length q.2])
    else match setNamed q.1 { data := data, grad := true } s.1 with
      | some m => (m, s.2.1 + 1, s.2.2)
      | none => (s.1, s.2.1, s.2.2 ++ [.rejected q.1])
  | none => (s.1, s.2.1, s.2.2 ++ [.missing q.1])

/-- `populate_trainer_from_init_tensors`, with the model it leaves behind. -/
def populate (m : Model α) (file : String → Option (List α)) :
    Except (List Problem) (Nat × Model α) :=
  let s := (shape m).foldl (step file) (m, 0, [])
  if s.2.2.isEmpty then .ok (s.2.1, s.1) else .error s.2.2

/-! ## What `populate` computes, in terms of names, lengths and the file only -/

/-- The error of one parameter, if any. -/
def problem (file : String → Option (List α)) (q : String × Nat) : Option Problem :=
  match file q.1 with
  | some data => if data.length ≠ q.2 then some (.wrongLength q.1 data.length q.2) else none
  | none => some (.missing q.1)

/-- The parameter as the file has it. -/
def filled (file : String → Option (List α)) (q : String × Nat) : String × Tensor α :=
  (q.1, { data := (file q.1).getD [], grad := true })

private theorem setNamed_names (name : String) (v : Tensor α) (m : Model α)
    (h : name ∈ m.map Prod.fst) :
    ∃ m', setNamed name v m = some m' ∧ m'.map Prod.fst = m.map Prod.fst := by
  induction m with
  | nil => simp at h
  | cons p rest ih =>
    by_cases hk : p.1 = name
    · exact ⟨(p.1, v) :: rest, by simp [setNamed, hk], rfl⟩
    · have hr : name ∈ rest.map Prod.fst := by
        rcases List.mem_cons.mp h with h | h
        · exact absurd h.symm hk
        · exact h
      obtain ⟨r, hr1, hr2⟩ := ih hr
      exact ⟨p :: r, by simp [setNamed, hk, hr1], by simp [hr2]⟩

private theorem setNamed_append (name : String) (v t : Tensor α) (pre rest : Model α)
    (h : name ∉ pre.map Prod.fst) :
    setNamed name v (pre ++ (name, t) :: rest) = some (pre ++ (name, v) :: rest) := by
  induction pre with
  | nil => simp [setNamed]
  | cons p pre ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp [setNamed, Ne.symm h.1, ih h.2]

private theorem loop_errors (file : String → Option (List α)) (qs : List (String × Nat))
    (s : Model α × Nat × List Problem) (h : ∀ q ∈ qs, q.1 ∈ s.1.map Prod.fst) :
    (qs.foldl (step file) s).2.2 = s.2.2 ++ qs.filterMap (problem file) := by
  induction qs generalizing s with
  | nil => simp
  | cons q qs ih =>
    have hrest : ∀ r ∈ qs, r.1 ∈ s.1.map Prod.fst := fun r hr => h r (by simp [hr])
    simp only [List.foldl_cons]
    cases hf : file q.1 with
    | none =>
      rw [ih _ (by simpa [step, hf] using hrest)]
      simp [step, problem, hf]
    | some data =>
      by_cases hl : data.length = q.2
      · obtain ⟨m', hm, hn⟩ :=
          setNamed_names q.1 { data := data, grad := true } s.1 (h q (by simp))
        rw [ih _ (by simpa [step, hf, hl, hm, hn] using hrest)]
        simp [step, problem, hf, hl, hm]
      · rw [ih _ (by simpa [step, hf, hl] using hrest)]
        simp [step, problem, hf, hl]

private theorem loop_model (file : String → Option (List α)) (rest pre : Model α) (n : Nat)
    (hnodup : ((pre ++ rest).map Prod.fst).Nodup)
    (hok : ∀ q ∈ shape rest, problem file q = none) :
    (shape rest).foldl (step file) (pre ++ rest, n, []) =
      (pre ++ (shape rest).map (filled file), n + rest.length, []) := by
  induction rest generalizing pre n with
  | nil => simp [shape]
  | cons p rest ih =>
    have hp := hok (p.1, p.2.data.length) (by simp [shape])
    have hout : p.1 ∉ pre.map Prod.fst := by
      simp only [List.map_append, List.map_cons, List.nodup_append] at hnodup
      intro hmem
      exact hnodup.2.2 _ hmem _ (by simp) rfl
    cases hf : file p.1 with
    | none => simp [problem, hf] at hp
    | some data =>
      by_cases hl : data.length = p.2.data.length
      · have hs : step file (pre ++ p :: rest, n, []) (p.1, p.2.data.length) =
            (pre ++ [filled file (p.1, p.2.data.length)] ++ rest, n + 1, []) := by
          have := setNamed_append p.1 { data := data, grad := true } p.2 pre rest hout
          simp [step, hf, hl, this, filled]
        have hkeys :
            ((pre ++ [filled file (p.1, p.2.data.length)] ++ rest).map Prod.fst).Nodup := by
          simpa [filled] using hnodup
        have := ih _ (n + 1) hkeys (fun q hq => hok q (by
          simp only [shape, List.map_cons, List.mem_cons]; exact Or.inr hq))
        simp only [shape, List.map_cons, List.foldl_cons] at this ⊢
        rw [hs, this]
        simp [Nat.add_assoc, Nat.add_comm 1]
      · simp [problem, hf, hl] at hp

-- Status: proved
/-- The result of `populate`: an error list, or the file's tensors under the model's names. The
start values do not occur in it, only their names and lengths. Names must be distinct, as those of
`named_parameters()` are. -/
theorem populate_eq (m : Model α) (file : String → Option (List α))
    (hnodup : (m.map Prod.fst).Nodup) :
    populate m file =
      if ((shape m).filterMap (problem file)).isEmpty
      then .ok ((shape m).length, (shape m).map (filled file))
      else .error ((shape m).filterMap (problem file)) := by
  have herr := loop_errors file (shape m) (m, 0, []) (by
    intro q hq
    simp only [shape, List.mem_map] at hq
    obtain ⟨p, hp, rfl⟩ := hq
    exact List.mem_map.mpr ⟨p, hp, rfl⟩)
  simp only [List.nil_append] at herr
  simp only [populate, herr]
  by_cases he : (shape m).filterMap (problem file) = []
  · have hok : ∀ q ∈ shape m, problem file q = none := List.filterMap_eq_nil_iff.mp he
    have := loop_model file m [] 0 hnodup hok
    simp only [List.nil_append, Nat.zero_add] at this
    have hlen : (shape m).length = m.length := by simp [shape]
    simp [he, this, hlen]
  · simp [he]

-- Status: proved
/-- Two models with the same names and lengths come out equal, whatever their start values: the same
weights, the same `requires_grad`, the same count, or the same errors in the same order. -/
theorem populate_ignores_start (m₁ m₂ : Model α) (file : String → Option (List α))
    (hshape : shape m₁ = shape m₂) (hnodup : (m₁.map Prod.fst).Nodup) :
    populate m₁ file = populate m₂ file := by
  have hnames : m₂.map Prod.fst = m₁.map Prod.fst := by
    simpa [shape, Function.comp_def] using congrArg (List.map Prod.fst) hshape.symm
  rw [populate_eq m₁ file hnodup, populate_eq m₂ file (hnames ▸ hnodup), hshape]

-- Status: proved
/-- `with_zero_init` changes no name and no length. -/
theorem shape_build (zeroInit : Bool) (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) :
    shape (build zeroInit zero draw config) = config.map fun c => (c.1, c.2.1) := by
  simp only [shape, build, List.map_map]
  apply List.map_congr_left
  intro c _
  obtain ⟨name, n, start⟩ := c
  cases start <;> cases zeroInit <;> simp [randNormal]

-- Status: proved
/-- Populating the zero model gives what populating the random model gave. -/
theorem zero_start_eq_random_start (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) (file : String → Option (List α))
    (hnodup : (config.map Prod.fst).Nodup) :
    populate (build true zero draw config) file = populate (build false zero draw config) file := by
  apply populate_ignores_start
  · rw [shape_build, shape_build]
  · simpa [build, Function.comp_def] using hnodup

/-! ## The order of the checks in `build_shared_trainer_with_init` -/

/-- A run from the current global init seed: `none` is a panic, else the result and the seed that
the run leaves behind. -/
abbrev Run (E R : Type _) := Nat → Option (Except E R × Nat)

/-- The old builder: set the seed, build the random model (or panic), load the file, check its
architecture claim, populate. `report` formats the error list. -/
def oldBuilder {E T : Type _} (report : List Problem → E) (seed : Nat) (buildPanics : Bool)
    (zero : α) (draw : String → Nat → α) (config : List (String × Nat × Start α))
    (load : Except E T) (check : T → Except E Unit) (lookup : T → String → Option (List α)) :
    Run E (Model α) := fun _ =>
  if buildPanics then none else
  let model := build false zero draw config
  match load with
  | .error e => some (.error e, seed)
  | .ok t => match check t with
    | .error e => some (.error e, seed)
    | .ok () => match populate model (lookup t) with
      | .error es => some (.error (report es), seed)
      | .ok r => some (.ok r.2, seed)

/-- `load_checked_init_tensors` -/
def loadChecked {E T : Type _} (load : Except E T) (check : T → Except E Unit) : Except E T :=
  load.bind fun t => (check t).map fun _ => t

/-- The new builder: load and check the file, then `trainer_from_init_tensors`. -/
def newBuilder {E T : Type _} (report : List Problem → E) (seed : Nat) (buildPanics : Bool)
    (zero : α) (draw : String → Nat → α) (config : List (String × Nat × Start α))
    (load : Except E T) (check : T → Except E Unit) (lookup : T → String → Option (List α)) :
    Run E (Model α) := fun current =>
  match loadChecked load check with
  | .error e => some (.error e, current)
  | .ok t =>
    if buildPanics then none else
    match populate (build true zero draw config) (lookup t) with
    | .error es => some (.error (report es), seed)
    | .ok r => some (.ok r.2, seed)

-- Status: proved
/-- When the file loads and passes its check, the two builders agree on everything: the trainer or
the error, the seed they leave, and a panic while building. -/
theorem builder_when_file_is_good {E T : Type _} (report : List Problem → E) (seed : Nat)
    (buildPanics : Bool) (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) (load : Except E T) (check : T → Except E Unit)
    (lookup : T → String → Option (List α)) (hnodup : (config.map Prod.fst).Nodup) (t : T)
    (hgood : loadChecked load check = .ok t) :
    newBuilder report seed buildPanics zero draw config load check lookup =
      oldBuilder report seed buildPanics zero draw config load check lookup := by
  funext current
  cases load with
  | error e => simp [loadChecked, Except.bind] at hgood
  | ok t' =>
    cases hc : check t' with
    | error e => simp [loadChecked, Except.bind, Except.map, hc] at hgood
    | ok u =>
      simp [newBuilder, oldBuilder, loadChecked, Except.bind, Except.map, hc,
        zero_start_eq_random_start zero draw config _ hnodup]

-- Status: proved
/-- When the file does not load or fails its check, both builders return that same error, except that
the old one had already set the seed, and panicked first if the model could not be built. -/
theorem builder_when_file_is_bad {E T : Type _} (report : List Problem → E) (seed current : Nat)
    (buildPanics : Bool) (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) (load : Except E T) (check : T → Except E Unit)
    (lookup : T → String → Option (List α)) (e : E) (hbad : loadChecked load check = .error e) :
    newBuilder report seed buildPanics zero draw config load check lookup current =
        some (.error e, current) ∧
      oldBuilder report seed buildPanics zero draw config load check lookup current =
        if buildPanics then none else some (.error e, seed) := by
  refine ⟨by simp [newBuilder, hbad], ?_⟩
  cases load with
  | error e' =>
    simp only [loadChecked, Except.bind, Except.error.injEq] at hbad
    simp [oldBuilder, hbad]
  | ok t =>
    cases hc : check t with
    | error e' =>
      simp only [loadChecked, Except.bind, Except.map, hc, Except.error.injEq] at hbad
      simp [oldBuilder, hc, hbad]
    | ok u => simp [loadChecked, Except.bind, Except.map, hc] at hbad

-- Status: proved
/-- So the set of errors is the same: unless building the model panics, both builders return the same
trainer or the same error for every file. -/
theorem builder_same_result {E T : Type _} (report : List Problem → E) (seed current : Nat)
    (zero : α) (draw : String → Nat → α) (config : List (String × Nat × Start α))
    (load : Except E T) (check : T → Except E Unit) (lookup : T → String → Option (List α))
    (hnodup : (config.map Prod.fst).Nodup) :
    (newBuilder report seed false zero draw config load check lookup current).map Prod.fst =
      (oldBuilder report seed false zero draw config load check lookup current).map Prod.fst := by
  cases h : loadChecked load check with
  | ok t => rw [builder_when_file_is_good report seed false zero draw config load check lookup
      hnodup t h]
  | error e =>
    have := builder_when_file_is_bad report seed current false zero draw config load check lookup e h
    simp [this.1, this.2]

/-! ## `build_shared_cuda_trainer_with_init`: no architecture check, and no seed is set -/

/-- The old CUDA builder up to the finished model: build it with random weights, load, populate.
`none` is a panic; `wrap` is `Error::ConfigError`. -/
def oldCuda {E F T : Type _} (wrap : E → F) (report : List Problem → E) (buildPanics : Bool)
    (zero : α) (draw : String → Nat → α) (config : List (String × Nat × Start α))
    (load : Except E T) (lookup : T → String → Option (List α)) : Option (Except F (Model α)) :=
  if buildPanics then none else
  let model := build false zero draw config
  match load with
  | .error e => some (.error (wrap e))
  | .ok t => match populate model (lookup t) with
    | .error es => some (.error (wrap (report es)))
    | .ok r => some (.ok r.2)

/-- The new CUDA builder: load, build the model with zero weights, populate. -/
def newCuda {E F T : Type _} (wrap : E → F) (report : List Problem → E) (buildPanics : Bool)
    (zero : α) (draw : String → Nat → α) (config : List (String × Nat × Start α))
    (load : Except E T) (lookup : T → String → Option (List α)) : Option (Except F (Model α)) :=
  match load with
  | .error e => some (.error (wrap e))
  | .ok t =>
    if buildPanics then none else
    match populate (build true zero draw config) (lookup t) with
    | .error es => some (.error (wrap (report es)))
    | .ok r => some (.ok r.2)

-- Status: proved
/-- The two CUDA builders hand the GPU the same model, or return the same error, for every file. The
one exception: if the file does not load and building the model panics as well, the old code
panicked and the new code returns the file error. -/
theorem cuda_builder_same_result {E F T : Type _} (wrap : E → F) (report : List Problem → E)
    (buildPanics : Bool) (zero : α) (draw : String → Nat → α)
    (config : List (String × Nat × Start α)) (load : Except E T)
    (lookup : T → String → Option (List α)) (hnodup : (config.map Prod.fst).Nodup)
    (h : buildPanics = false ∨ ∃ t, load = .ok t) :
    newCuda wrap report buildPanics zero draw config load lookup =
      oldCuda wrap report buildPanics zero draw config load lookup := by
  cases load with
  | error e =>
    have hp : buildPanics = false := by simpa using h
    simp [newCuda, oldCuda, hp]
  | ok t => simp [newCuda, oldCuda, zero_start_eq_random_start zero draw config _ hnodup]

#check @cuda_builder_same_result
#check @populate_eq
#check @populate_ignores_start
#check @shape_build
#check @zero_start_eq_random_start
#check @builder_when_file_is_good
#check @builder_when_file_is_bad
-- Status: proved
/-- REF-19: the same weights, flags and count or the same errors, and the same result of the builder. -/
theorem populate_and_builder {E T : Type _} (report : List Problem → E) (seed current : Nat) (zero : α)
    (draw : String → Nat → α) (config : List (String × Nat × Start α)) (load : Except E T)
    (check : T → Except E Unit) (lookup : T → String → Option (List α))
    (hnodup : (config.map Prod.fst).Nodup) :
    (∀ file, populate (build true zero draw config) file = populate (build false zero draw config) file) ∧
    (newBuilder report seed false zero draw config load check lookup current).map Prod.fst =
      (oldBuilder report seed false zero draw config load check lookup current).map Prod.fst :=
  ⟨fun file => zero_start_eq_random_start zero draw config file hnodup,
   builder_same_result report seed current zero draw config load check lookup hnodup⟩

#check @builder_same_result

end ProvableContracts.Refinement.ZeroStartInit
