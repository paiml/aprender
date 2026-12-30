/-!
# When finding the last generator layer by index equals finding it by its weights

Models `entrenar::generative::code_gan::generator::Generator::forward_logits`, the network loop of
`Generator::generate`. ReLU follows every layer but the last. The old loop asked `w != last weights`,
the new loop asks `i + 1 < number of layers`.

These are not the same rule. `eqW` is the `PartialEq` of the weights and is not assumed reflexive,
because a matrix with a NaN is not equal to itself. The theorems give the exact condition: the last
layer's weights equal themselves (no NaN) and no earlier layer's weights equal them. The layer map,
ReLU, and the data types are arbitrary, so no law of `f32` is used.

Not covered: the arithmetic inside a layer and the argmax that follows, which did not change.
-/

namespace ProvableContracts.Refinement.GeneratorLastLayer

/-- The old loop over `weights.zip(biases)`: ReLU when `w != last`. -/
def oldLoop {W B X : Type _} (eqW : W → W → Bool) (linear : X → W → B → X) (relu : X → X)
    (last : W) (x : X) : List (W × B) → X
  | [] => x
  | (w, b) :: rest =>
    let y := linear x w b
    oldLoop eqW linear relu last (if !eqW w last then relu y else y) rest

/-- The old network. The last layer is looked up inside the loop, so an empty network returns its
input. -/
def oldForward {W B X : Type _} (eqW : W → W → Bool) (linear : X → W → B → X) (relu : X → X)
    (x : X) (weights : List W) (biases : List B) : X :=
  match weights.getLast? with
  | none => x
  | some last => oldLoop eqW linear relu last x (weights.zip biases)

/-- The new loop: `i` is the `enumerate` counter, `n` is `weights.len()`. -/
def newLoop {W B X : Type _} (linear : X → W → B → X) (relu : X → X) (n : Nat) (i : Nat) (x : X) :
    List (W × B) → X
  | [] => x
  | (w, b) :: rest =>
    let y := linear x w b
    newLoop linear relu n (i + 1) (if i + 1 < n then relu y else y) rest

/-- The new network. -/
def newForward {W B X : Type _} (linear : X → W → B → X) (relu : X → X) (x : X)
    (weights : List W) (biases : List B) : X :=
  newLoop linear relu weights.length 0 x (weights.zip biases)

/-- The condition: `last` equals itself and no earlier layer equals it. -/
def LastIsUnique {W : Type _} (eqW : W → W → Bool) (first : List W) (last : W) : Prop :=
  eqW last last = true ∧ ∀ w ∈ first, eqW w last = false

/-- Both loops agree on a suffix of the layers when they are followed by the last one. -/
theorem loops_agree {W B X : Type _} (eqW : W → W → Bool) (linear : X → W → B → X)
    (relu : X → X) (last : W) (hlast : eqW last last = true) (n : Nat) (first : List W)
    (hu : ∀ w ∈ first, eqW w last = false) (biases : List B) (i : Nat) (x : X)
    (hn : i + first.length + 1 = n) :
    newLoop linear relu n i x ((first ++ [last]).zip biases) =
      oldLoop eqW linear relu last x ((first ++ [last]).zip biases) := by
  induction first generalizing biases i x with
  | nil =>
    cases biases with
    | nil => simp [newLoop, oldLoop]
    | cons b bs =>
      have h : ¬ i + 1 < n := by simp at hn; omega
      simp [newLoop, oldLoop, hlast, h]
  | cons w ws ih =>
    cases biases with
    | nil => simp [newLoop, oldLoop]
    | cons b bs =>
      have h : i + 1 < n := by simp at hn; omega
      have hw : eqW w last = false := hu w (by simp)
      simp only [List.cons_append, List.zip_cons_cons, newLoop, oldLoop, hw, h, if_true,
        Bool.not_false]
      exact ih (fun q hq => hu q (by simp [hq])) bs (i + 1) _ (by simp at hn; omega)

-- Status: proved
/-- When the last weights equal themselves and no earlier layer has the same weights, both rules
give the same network output, for any layer map and any ReLU. -/
theorem forward_eq_of_unique {W B X : Type _} (eqW : W → W → Bool) (linear : X → W → B → X)
    (relu : X → X) (x : X) (first : List W) (last : W) (biases : List B)
    (h : LastIsUnique eqW first last) :
    newForward linear relu x (first ++ [last]) biases =
      oldForward eqW linear relu x (first ++ [last]) biases := by
  simp only [newForward, oldForward, List.getLast?_concat]
  exact loops_agree eqW linear relu last h.1 _ first h.2 biases 0 x (by simp)

/-! ## The condition is also necessary

`logLinear` and `logRelu` record per layer whether ReLU ran, so equal logs mean equal choices. -/

/-- Start a new entry: this layer has not been through ReLU. -/
def logLinear {W B : Type _} (log : List Bool) (_ : W) (_ : B) : List Bool := false :: log

/-- Mark the newest entry. -/
def logRelu : List Bool → List Bool
  | [] => []
  | _ :: log => true :: log

theorem old_log {W B : Type _} (eqW : W → W → Bool) (last : W) (layers : List (W × B))
    (log : List Bool) :
    oldLoop eqW logLinear logRelu last log layers =
      (layers.map fun l => !eqW l.1 last).reverse ++ log := by
  induction layers generalizing log with
  | nil => simp [oldLoop]
  | cons l rest ih =>
    obtain ⟨w, b⟩ := l
    cases h : eqW w last <;> simp [oldLoop, ih, h, logLinear, logRelu]

-- Status: proved
/-- The exact condition. The two rules agree for every layer map and every ReLU if and only if the
last weights equal themselves and no earlier layer has the same weights. -/
theorem forward_eq_iff_unique {W B : Type _} (eqW : W → W → Bool) (first : List W) (last : W)
    (biases : List B) (hb : biases.length = first.length + 1) :
    (∀ (X : Type) (linear : X → W → B → X) (relu : X → X) (x : X),
        newForward linear relu x (first ++ [last]) biases =
          oldForward eqW linear relu x (first ++ [last]) biases) ↔
      LastIsUnique eqW first last := by
  constructor
  · intro h
    have h1 := h (List Bool) logLinear logRelu []
    -- The new log is the old log of an equality that is right about the last layer.
    have h2 : newForward logLinear logRelu [] (first ++ [last]) biases =
        ((List.replicate first.length true) ++ [false]).reverse := by
      have key : ∀ (ws : List W) (bs : List B) (i : Nat) (log : List Bool),
          bs.length = ws.length + 1 →
          newLoop logLinear logRelu (i + ws.length + 1) i log ((ws ++ [last]).zip bs) =
            ((List.replicate ws.length true) ++ [false]).reverse ++ log := by
        intro ws
        induction ws with
        | nil =>
          intro bs i log hl
          match bs, hl with
          | [b], _ => simp [newLoop, logLinear]
        | cons w ws ih =>
          intro bs i log hl
          match bs, hl with
          | b :: bs, hl =>
            have e : i + (w :: ws).length + 1 = (i + 1) + ws.length + 1 := by simp; omega
            have hlt : i + 1 < i + 1 + ws.length + 1 := by omega
            rw [e]
            simp only [List.cons_append, List.zip_cons_cons, newLoop, hlt, if_true]
            rw [ih bs (i + 1) _ (by simpa using hl)]
            simp [logLinear, logRelu, List.replicate_succ]
      have := key first biases 0 [] hb
      simpa [newForward] using this
    rw [h2] at h1
    simp only [oldForward, List.getLast?_concat, old_log, List.append_nil, List.reverse_inj] at h1
    have h3 : ((first ++ [last]).zip biases).map (fun l => !eqW l.1 last) =
        (first ++ [last]).map fun w => !eqW w last := by
      have hz := List.map_fst_zip (l₁ := first ++ [last]) (l₂ := biases) (by simp [hb])
      conv => rhs; rw [← hz]
      simp [Function.comp_def]
    rw [h3, List.map_append] at h1
    have h4 := List.append_inj h1 (by simp)
    refine ⟨by simpa using h4.2, fun w hw => ?_⟩
    have : (!eqW w last) ∈ List.replicate first.length true := by
      rw [h4.1]; exact List.mem_map_of_mem hw
    simpa using List.eq_of_mem_replicate this
  · intro h X linear relu x
    exact forward_eq_of_unique eqW linear relu x first last biases h

#check @forward_eq_of_unique
#check @forward_eq_iff_unique

end ProvableContracts.Refinement.GeneratorLastLayer
