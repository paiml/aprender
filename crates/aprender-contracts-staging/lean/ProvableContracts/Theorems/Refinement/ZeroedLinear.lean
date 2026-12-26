/-!
# A layer that starts at zero and is then loaded equals a random-start layer that is loaded

Models `aprender::nn::linear::Linear::{with_seed, zeroed, set_weight, set_bias, forward}` and the
loaders in `aprender::models::bert::load`, which fill the layers of `BertLayer`, `CrossEncoder` and
`MultiHeadAttention`. The old constructors drew random weights; the new ones use `zeroed`.

`α` is any type and no operation on it is used, except an arbitrary `forward` arithmetic: weights
are only copied, so the equality holds for `f32` bit for bit.

**An unloaded new model is not the old one.** Before any load, a new BERT model has zero weights
that track no gradient, where the old one had random weights that did
(`unloaded_differs_from_before`). The equality is about loaded layers only, and a load that fails
half way leaves such weights behind too.

Not covered: `embeddings` and `LayerNorm`, whose constructors did not change, and the reads of the
`LayerNorm` tensors between the linear layers; tensor ids; the autograd tape, on which the old
constructor recorded one transpose per layer and the new one records nothing; the kernel that
performs the transpose (its index rule is modelled).
-/

namespace ProvableContracts.Refinement.ZeroedLinear

variable {α : Type _}

/-- A tensor of shape `[rows, cols]` (a bias has `rows = 1`), with `requires_grad`. -/
structure Tensor (α : Type _) where
  data : List α
  rows : Nat
  cols : Nat
  grad : Bool

/-- `Tensor::transpose`: entry `(j, i)` of the result is entry `(i, j)`, that is `data[i*cols + j]`.
`none` is an index panic. The result tracks a gradient when the source does
(outside `no_grad`, where it never does). -/
def Tensor.transpose (t : Tensor α) : Option (Tensor α) :=
  ((List.range (t.cols * t.rows)).mapM fun k => t.data[k % t.rows * t.cols + k / t.rows]?).map
    fun d => { data := d, rows := t.cols, cols := t.rows, grad := t.grad }

/-- `Linear`: `weightT` is the cached transpose. -/
structure Linear (α : Type _) where
  weight : Tensor α
  weightT : Option (Tensor α)
  bias : Option (Tensor α)
  inF : Nat
  outF : Nat

/-- `Linear::with_seed`: values from a generator, gradient on, transpose cached. -/
def withSeed (draw : Nat → α) (inF outF : Nat) : Option (Linear α) :=
  let w : Tensor α :=
    { data := (List.range (outF * inF)).map draw, rows := outF, cols := inF, grad := true }
  w.transpose.map fun wt =>
    { weight := w
      weightT := some wt
      bias := some { data := (List.range outF).map fun i => draw (outF * inF + i), rows := 1,
                     cols := outF, grad := true }
      inF := inF, outF := outF }

/-- A zero tensor without gradient. -/
def zeros (zero : α) (rows cols : Nat) : Tensor α :=
  { data := List.replicate (rows * cols) zero, rows := rows, cols := cols, grad := false }

/-- `Linear::zeroed`: no transpose is computed, `weight_t` is a second zero vector. -/
def zeroed (zero : α) (inF outF : Nat) : Linear α :=
  { weight := { data := List.replicate (inF * outF) zero, rows := outF, cols := inF, grad := false }
    weightT := some
      { data := List.replicate (inF * outF) zero, rows := inF, cols := outF, grad := false }
    bias := some { data := List.replicate outF zero, rows := 1, cols := outF, grad := false }
    inF := inF, outF := outF }

/-- `set_weight` -/
def setWeight (l : Linear α) (w : Tensor α) : Option (Linear α) :=
  w.transpose.map fun wt => { l with weightT := some wt, weight := w }

/-- `set_bias` -/
def setBias (l : Linear α) (b : Tensor α) : Linear α := { l with bias := some b }

/-- What a loader does to one layer once both tensors are read. -/
def load (l : Linear α) (w b : Tensor α) : Option (Linear α) :=
  (setWeight l w).map fun l => setBias l b

/-- `forward`: with a gradient it transposes the live weight, else it takes the cached transpose;
`matmul` and `addBias` are arbitrary. -/
def forward {β : Type _} (matmul : β → Tensor α → β) (addBias : β → Tensor α → β) (l : Linear α)
    (x : β) : Option β :=
  (if l.weight.grad then l.weight.transpose else l.weightT).map fun wt =>
    match l.bias with
    | some b => addBias (matmul x wt) b
    | none => matmul x wt

/-- The loaders: for each layer in turn read the weight, then the bias, then set both. An error
stops the load, and the caller drops the model; so does a panic of one layer (`.ok none`), before
the next tensor is read. `read` is `read_tensor` for layer number `i`. -/
def loadAll {E : Type _} (read : Nat → Bool → Except E (Tensor α)) :
    Nat → List (Linear α) → Except E (Option (List (Linear α)))
  | _, [] => .ok (some [])
  | i, l :: rest => do
    let w ← read i true
    let b ← read i false
    match load l w b with
    | none => return none
    | some l =>
      let tail ← loadAll read (i + 1) rest
      return tail.map fun t => l :: t

-- Status: proved
/-- `set_weight` and `set_bias` leave nothing of the start values. -/
theorem load_ignores_start (l₁ l₂ : Linear α) (w b : Tensor α) (hin : l₁.inF = l₂.inF)
    (hout : l₁.outF = l₂.outF) : load l₁ w b = load l₂ w b := by
  cases l₁; cases l₂
  simp only at hin hout
  subst hin; subst hout
  simp only [load, setWeight, setBias, Option.map_map, Function.comp_def]

private theorem mapM_const (f : Nat → Option α) (z : α) (ks : List Nat)
    (h : ∀ k ∈ ks, f k = some z) : ks.mapM f = some (List.replicate ks.length z) := by
  induction ks with
  | nil => rfl
  | cons k ks ih =>
    simp [List.mapM_cons, h k (by simp), ih (fun q hq => h q (by simp [hq])),
      List.replicate_succ]

-- Status: proved
/-- The transpose of a zero matrix is the zero matrix of the swapped shape, so `zeroed` may skip the
transpose. Every index is in bounds. -/
theorem zeros_transposed (zero : α) (r c : Nat) :
    (zeros zero r c).transpose = some (zeros zero c r) := by
  have h : ∀ k ∈ List.range (c * r),
      (List.replicate (r * c) zero)[k % r * c + k / r]? = some zero := by
    intro k hk
    have hk : k < c * r := List.mem_range.mp hk
    have hr : 0 < r := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le k) hk)
    have hdiv : k / r < c := (Nat.div_lt_iff_lt_mul hr).mpr hk
    have hmod : (k % r + 1) * c ≤ r * c := Nat.mul_le_mul_right c (Nat.mod_lt k hr)
    have hbound : k % r * c + k / r < r * c := by
      rw [Nat.add_mul, Nat.one_mul] at hmod
      omega
    simp [hbound]
  simp [Tensor.transpose, zeros, mapM_const _ zero _ h]

-- Status: proved
/-- `zeroed` is the state that loading zero tensors leaves, whatever the layer started from. -/
theorem zeroed_eq_loading_zeros (zero : α) (l : Linear α) :
    load l (zeros zero l.outF l.inF) (zeros zero 1 l.outF) = some (zeroed zero l.inF l.outF) := by
  simp only [load, setWeight, setBias, zeros_transposed, Option.map_some, zeroed]
  simp only [zeros, Nat.mul_comm l.outF l.inF, Nat.one_mul]

-- Status: proved
/-- A layer built by `with_seed` and one built by `zeroed` are equal after the same load. -/
theorem random_start_eq_zero_start (zero : α) (draw : Nat → α) (inF outF : Nat) (l : Linear α)
    (hl : withSeed draw inF outF = some l) (w b : Tensor α) :
    load (zeroed zero inF outF) w b = load l w b := by
  simp only [withSeed, Option.map_eq_some_iff] at hl
  obtain ⟨wt, _, rfl⟩ := hl
  exact load_ignores_start _ _ w b rfl rfl

-- Status: proved
/-- A whole model: if each layer has the same sizes in both, the loaders return the same layers,
the same first error, or panic together. -/
theorem loadAll_ignores_start {E : Type _} (read : Nat → Bool → Except E (Tensor α)) (i : Nat)
    (ls₁ ls₂ : List (Linear α))
    (h : ls₁.map (fun l => (l.inF, l.outF)) = ls₂.map fun l => (l.inF, l.outF)) :
    loadAll read i ls₁ = loadAll read i ls₂ := by
  induction ls₁ generalizing i ls₂ with
  | nil => cases ls₂ with
    | nil => rfl
    | cons _ _ => simp at h
  | cons l₁ ls₁ ih => cases ls₂ with
    | nil => simp at h
    | cons l₂ ls₂ =>
      simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at h
      simp only [loadAll, ih (i + 1) ls₂ h.2, load_ignores_start l₁ l₂ _ _ h.1.1 h.1.2]

-- Status: proved
/-- A layer loaded with tensors that track no gradient runs `forward` on exactly the transpose of
the loaded weight and on the loaded bias. -/
theorem forward_after_load {β : Type _} (matmul addBias : β → Tensor α → β) (l l' : Linear α)
    (w b : Tensor α) (hw : w.grad = false) (hl : load l w b = some l') (x : β) :
    forward matmul addBias l' x = w.transpose.map fun wt => addBias (matmul x wt) b := by
  simp only [load, setWeight, Option.map_map, Option.map_eq_some_iff] at hl
  obtain ⟨wt, hwt, rfl⟩ := hl
  simp [forward, setBias, hw, hwt]

-- Status: proved
/-- Without a load the two starts differ, for every size and every generator: the old
layer tracks a gradient and the new one does not; and the values differ as soon as one drawn
weight is not zero. -/
theorem unloaded_differs_from_before (zero : α) (draw : Nat → α) (inF outF : Nat) (l : Linear α)
    (hl : withSeed draw inF outF = some l) :
    l ≠ zeroed zero inF outF ∧
      ∀ k, k < outF * inF → draw k ≠ zero → l.weight.data ≠ (zeroed zero inF outF).weight.data := by
  simp only [withSeed, Option.map_eq_some_iff] at hl
  obtain ⟨wt, _, rfl⟩ := hl
  refine ⟨fun h => ?_, fun k hk hne h => ?_⟩
  · have := congrArg (fun l => l.weight.grad) h
    simp [zeroed] at this
  · have := congrArg (fun d => d[k]?) h
    simp [zeroed, hk, Nat.mul_comm inF outF] at this
    exact hne this

#check @load_ignores_start
#check @zeros_transposed
#check @zeroed_eq_loading_zeros
#check @random_start_eq_zero_start
#check @loadAll_ignores_start
#check @forward_after_load
-- Status: proved
/-- REF-20: one layer, and a list of layers with its first error or panic. -/
theorem layer_and_list (zero : α) (draw : Nat → α) :
    (∀ (inF outF : Nat) (l : Linear α), withSeed draw inF outF = some l →
      ∀ w b : Tensor α, load (zeroed zero inF outF) w b = load l w b) ∧
    ∀ {E : Type _} (read : Nat → Bool → Except E (Tensor α)) (i : Nat) (ls₁ ls₂ : List (Linear α)),
      ls₁.map (fun l => (l.inF, l.outF)) = ls₂.map (fun l => (l.inF, l.outF)) →
      loadAll read i ls₁ = loadAll read i ls₂ :=
  ⟨fun inF outF l hl w b => random_start_eq_zero_start zero draw inF outF l hl w b,
   fun read i ls₁ ls₂ h => loadAll_ignores_start read i ls₁ ls₂ h⟩

#check @unloaded_differs_from_before

end ProvableContracts.Refinement.ZeroedLinear
