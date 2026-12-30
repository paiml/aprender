/-!
# A grid configuration built from its index equals that entry of the full product

Models `entrenar::optim::hpo::grid::GridAxes::configuration`, `GridSearch::configurations`, and the
one caller that now builds configurations on demand,
`entrenar::finetune::tune_searchers::GridSearcher::suggest`. The old code built the whole cartesian
product by recursion on the axes and indexed it. The new code reads the index as a number with one
digit per axis, the last axis changing fastest.

`μ` is the map type and `ins` its `insert`, with no laws: both sides insert the same pairs in the
same order, so the result does not depend on how `HashMap` treats a repeated key. `top` is
`usize::MAX`, where the count saturates.

Not covered: how the points of one axis are chosen (unchanged), the iteration order of `HashMap`
(random, as before), and the memory the old product needed.
-/

namespace ProvableContracts.Refinement.GridAxes

variable {κ ν μ : Type _}

/-! ## Old code -/

/-- `cartesian_product`: for each value of the first axis, every configuration of the rest with that
value inserted. -/
def product (ins : κ → ν → μ → μ) (empty : μ) : List (κ × List ν) → List μ
  | [] => [empty]
  | (name, values) :: rest =>
    values.flatMap fun v => (product ins empty rest).map fun config => ins name v config

/-! ## New code -/

/-- `count`: a saturating product of the axis lengths. -/
def count (top : Nat) (axes : List (κ × List ν)) : Nat :=
  axes.foldl (fun c a => min top (c * a.2.length)) 1

/-- `configuration`: walk the axes from last to first, taking a digit of `idx` for each. A panicking
read is `none`; `indexed_configuration_eq_product` shows that there is none below `count`. -/
def configuration (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (axes : List (κ × List ν))
    (idx : Nat) : Option μ :=
  if count top axes ≤ idx then none
  else
    (axes.reverse.foldlM (fun (s : μ × Nat) a =>
      (a.2[s.2 % a.2.length]?).map fun v => (ins a.1 v s.1, s.2 / a.2.length)) (empty, idx)).map
      Prod.fst

/-- New `GridSearch::configurations`. -/
def configurations (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (axes : List (κ × List ν)) :
    List μ :=
  (List.range (count top axes)).filterMap (configuration ins empty top axes)

/-! ## Proof -/

/-- The number of configurations, without saturation. -/
def size : List (κ × List ν) → Nat
  | [] => 1
  | a :: rest => a.2.length * size rest

theorem product_length (ins : κ → ν → μ → μ) (empty : μ) (axes : List (κ × List ν)) :
    (product ins empty axes).length = size axes := by
  induction axes with
  | nil => rfl
  | cons a rest ih => simp [product, size, List.length_flatMap, ih, List.map_const']

theorem min_mul_min (top c n : Nat) : min top (min top c * n) = min top (c * n) := by
  cases n with
  | zero => simp
  | succ n =>
    by_cases h : c ≤ top
    · rw [Nat.min_eq_right h]
    · have h1 : top ≤ top * (n + 1) := Nat.le_mul_of_pos_right _ (by omega)
      have h2 : c ≤ c * (n + 1) := Nat.le_mul_of_pos_right _ (by omega)
      rw [Nat.min_eq_left (by omega : top ≤ c), Nat.min_eq_left h1, Nat.min_eq_left (by omega)]

-- Status: proved
/-- The saturating count is the true number of configurations, capped at `usize::MAX`. -/
theorem count_eq (top : Nat) (h1 : 1 ≤ top) (axes : List (κ × List ν)) :
    count top axes = min top (size axes) := by
  have key : ∀ (axes : List (κ × List ν)) (c : Nat),
      axes.foldl (fun c a => min top (c * a.2.length)) (min top c) = min top (c * size axes) := by
    intro axes
    induction axes with
    | nil => intro c; simp [size]
    | cons a rest ih =>
      intro c
      rw [List.foldl_cons, min_mul_min, ih, size, Nat.mul_assoc]
  have := key axes 1
  rwa [Nat.min_eq_right h1, Nat.one_mul] at this

theorem flatMap_get {β γ : Type _} (f : β → List γ) (n : Nat) (l : List β)
    (hf : ∀ b ∈ l, (f b).length = n) (i j : Nat) (hj : j < n) :
    (l.flatMap f)[i * n + j]? = l[i]?.bind fun b => (f b)[j]? := by
  induction l generalizing i with
  | nil => simp
  | cons b l ih =>
    have hb : (f b).length = n := hf b (by simp)
    rw [List.flatMap_cons]
    cases i with
    | zero => rw [List.getElem?_append_left (by omega)]; simp
    | succ i =>
      rw [List.getElem?_append_right (by rw [hb, Nat.succ_mul]; omega), hb]
      have : (i + 1) * n + j - n = i * n + j := by rw [Nat.succ_mul]; omega
      rw [this, ih (fun q hq => hf q (by simp [hq]))]
      simp

/-- The digit loop over the axes ends at entry `idx % size` with `idx / size` left over. -/
theorem digits (ins : κ → ν → μ → μ) (empty : μ) (axes : List (κ × List ν))
    (hpos : 0 < size axes) (idx : Nat) :
    axes.reverse.foldlM (fun (s : μ × Nat) a =>
        (a.2[s.2 % a.2.length]?).map fun v => (ins a.1 v s.1, s.2 / a.2.length)) (empty, idx) =
      ((product ins empty axes)[idx % size axes]?).map fun c => (c, idx / size axes) := by
  induction axes with
  | nil => simp [product, size, Nat.mod_one]
  | cons a rest ih =>
    obtain ⟨name, values⟩ := a
    have hv : 0 < values.length := Nat.pos_of_mul_pos_right hpos
    have hr : 0 < size rest := Nat.pos_of_mul_pos_left hpos
    have hmod : idx % size rest < size rest := Nat.mod_lt _ hr
    have hsplit : idx % size ((name, values) :: rest) =
        (idx / size rest % values.length) * size rest + idx % size rest := by
      simp only [size]
      rw [Nat.mul_comm values.length, Nat.mod_mul, Nat.mul_comm, Nat.add_comm]
    rw [List.reverse_cons, List.foldlM_append, ih hr, hsplit, product,
      flatMap_get _ (size rest) values (by simp [product_length]) _ _ hmod]
    have hin : idx % size rest < (product ins empty rest).length := by
      rw [product_length]; exact hmod
    simp [List.getElem?_eq_getElem hin, List.foldlM_cons, size, Nat.div_div_eq_div_mul,
      Nat.mul_comm (size rest),
      List.getElem?_eq_getElem (Nat.mod_lt (idx / size rest) hv)]

-- Status: proved
/-- Below the saturated count, configuration `idx` is entry `idx` of the recursive product, and so
exists; from the count on it is `none`. -/
theorem indexed_configuration_eq_product (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (h1 : 1 ≤ top)
    (axes : List (κ × List ν)) (idx : Nat) :
    configuration ins empty top axes idx =
      if idx < top then (product ins empty axes)[idx]? else none := by
  unfold configuration
  rw [count_eq top h1]
  by_cases ht : idx < top
  · by_cases hs : idx < size axes
    · rw [if_neg (by omega), if_pos ht, digits ins empty axes (by omega), Nat.mod_eq_of_lt hs]
      cases (product ins empty axes)[idx]? <;> rfl
    · rw [if_pos (by omega), if_pos ht, List.getElem?_eq_none (by rw [product_length]; omega)]
  · rw [if_pos (by omega), if_neg ht]

-- Status: proved
/-- For every grid that fits in memory, the list of all configurations is the old one, in the old
order. -/
theorem configurations_eq_product (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (h1 : 1 ≤ top)
    (axes : List (κ × List ν)) (hfit : size axes ≤ top) :
    configurations ins empty top axes = product ins empty axes := by
  unfold configurations
  rw [count_eq top h1, Nat.min_eq_right hfit]
  have hlen := product_length ins empty axes
  have hall : ∀ i ∈ List.range (size axes), configuration ins empty top axes i =
      (product ins empty axes)[i]? := by
    intro i hi
    rw [indexed_configuration_eq_product ins empty top h1, if_pos (by simp at hi; omega)]
  have congr : ∀ l : List Nat, (∀ i ∈ l, configuration ins empty top axes i =
      (product ins empty axes)[i]?) → l.filterMap (configuration ins empty top axes) =
        l.filterMap fun i => (product ins empty axes)[i]? := by
    intro l hl
    induction l with
    | nil => rfl
    | cons i l ih =>
      rw [List.filterMap_cons, List.filterMap_cons, hl i (by simp),
        ih fun q hq => hl q (by simp [hq])]
  rw [congr _ hall, ← hlen]
  generalize product ins empty axes = l
  induction l with
  | nil => rfl
  | cons a l ih => simp [List.range_succ_eq_map, List.filterMap_map, Function.comp_def, ih]

/-! ## `GridSearcher::suggest` -/

/-- Old `suggest`: a copy of entry `next` of the stored list, or an error past the end. -/
def oldSuggest (configs : List μ) (next : Nat) : Option (Nat × μ) × Nat :=
  if configs.length ≤ next then (none, next)
  else match configs[next]? with
    | some c => (some (next, c), next + 1)
    | none => (none, next)

/-- New `suggest`: build configuration `next`, or an error when there is none. -/
def newSuggest (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (axes : List (κ × List ν))
    (next : Nat) : Option (Nat × μ) × Nat :=
  match configuration ins empty top axes next with
  | none => (none, next)
  | some c => (some (next, c), next + 1)

/-- The results of `n` calls in a row, starting at `next`. -/
def calls {τ : Type _} (suggest : Nat → Option τ × Nat) : Nat → Nat → List (Option τ)
  | 0, _ => []
  | n + 1, next => (suggest next).1 :: calls suggest n (suggest next).2

-- Status: proved
/-- Any number of `suggest` calls returns the same trials, and the same errors after the last one. -/
theorem suggest_calls_eq (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (h1 : 1 ≤ top)
    (axes : List (κ × List ν)) (hfit : size axes ≤ top) (n next : Nat) :
    calls (newSuggest ins empty top axes) n next =
      calls (oldSuggest (product ins empty axes)) n next := by
  have h : newSuggest ins empty top axes = oldSuggest (product ins empty axes) := by
    funext i
    have hlen := product_length ins empty axes
    unfold newSuggest oldSuggest
    rw [indexed_configuration_eq_product ins empty top h1]
    by_cases hi : (product ins empty axes).length ≤ i
    · simp [hi]
    · rw [if_pos (by omega), if_neg hi]
      cases (product ins empty axes)[i]? <;> rfl
  rw [h]

#check @count_eq
#check @indexed_configuration_eq_product
#check @configurations_eq_product
-- Status: proved
/-- REF-14: entry by entry, as a list, and as any run of `suggest` calls. -/
theorem entry_list_and_calls (ins : κ → ν → μ → μ) (empty : μ) (top : Nat) (h1 : 1 ≤ top)
    (axes : List (κ × List ν)) (hfit : size axes ≤ top) :
    (∀ idx, configuration ins empty top axes idx =
      if idx < top then (product ins empty axes)[idx]? else none) ∧
    configurations ins empty top axes = product ins empty axes ∧
    ∀ n next, calls (newSuggest ins empty top axes) n next =
      calls (oldSuggest (product ins empty axes)) n next :=
  ⟨fun idx => indexed_configuration_eq_product ins empty top h1 axes idx,
   configurations_eq_product ins empty top h1 axes hfit,
   fun n next => suggest_calls_eq ins empty top h1 axes hfit n next⟩

#check @suggest_calls_eq

end ProvableContracts.Refinement.GridAxes
