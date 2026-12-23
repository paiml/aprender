import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Linear

/-! # Recurrent Row Order and Gather Backward
Models the repaired row-gather layout of GRU, LSTM, and Bidirectional RNNs on flat `List α`,
proves `[B, T, H]` row-major order, per-sample batch independence for any row-wise `Cell`,
bidirectional layout, a counterexample to the old `[T, B, H]` order, and `RightBackward` over `ℝ`
for an abstract index-map gather (`y ↦ y ∘ σ`) via `scatterAdd` (connection to `gatherRows` and
Rust `GatherBackward` is tested, not proved). -/

namespace ProvableContracts.Autograd

/-- Length of a `flatMap` whose pieces all have length `n`. -/
theorem length_flatMap_const {α β : Type*} (l : List α) (f : α → List β) (n : ℕ)
    (hlen : ∀ x ∈ l, (f x).length = n) : (l.flatMap f).length = l.length * n := by
  induction l with
  | nil => simp
  | cons a t ih =>
    rw [List.flatMap_cons, List.length_append, List.length_cons, hlen a List.mem_cons_self,
      ih (fun x hx => hlen x (List.mem_cons_of_mem a hx)), Nat.succ_mul, Nat.add_comm]

/-- Element `k * n + j` of a `flatMap` with length-`n` pieces is element `j` of piece `k`. -/
theorem getElem?_flatMap_const {α β : Type*} (l : List α) (f : α → List β) (n : ℕ)
    (hlen : ∀ x ∈ l, (f x).length = n) (k j : ℕ) (hk : k < l.length) (hj : j < n) :
    (l.flatMap f)[k * n + j]? = (f l[k])[j]? := by
  induction l generalizing k with
  | nil => cases hk
  | cons a t ih =>
    rw [List.flatMap_cons]; have ha : (f a).length = n := hlen a List.mem_cons_self
    cases k with
    | zero =>
      simp only [Nat.zero_mul, Nat.zero_add, List.getElem_cons_zero]
      rw [List.getElem?_append_left (by omega)]
    | succ k =>
      rw [List.getElem?_append_right (by rw [ha, Nat.succ_mul]; omega), List.getElem_cons_succ,
        show (k + 1) * n + j - (f a).length = k * n + j by rw [ha, Nat.succ_mul]; omega]
      exact ih (fun x hx => hlen x (List.mem_cons_of_mem a hx)) k (Nat.lt_of_succ_lt_succ hk)

/-- Contiguous row `r` of width `w` in a flat list: `(xs.drop (r * w)).take w`. -/
abbrev slice {α : Type*} (xs : List α) (w r : ℕ) : List α := (xs.drop (r * w)).take w
/-- Gather rows from flat tensors: pick `(s, r)` copies row `r` (length `row`) of source `s`. -/
def gatherRows {α : Type*} (sources : List (List α)) (picks : List (ℕ × ℕ)) (row : ℕ) : List α :=
  picks.flatMap fun p => slice ((sources[p.1]?).getD []) row p.2
/-- Extract timestep `t` across all `B` samples from a flat `[B, T, I]` sequence. -/
def sliceTimestep {α : Type*} (x : List α) (B T I t : ℕ) : List α :=
  gatherRows [x] ((List.range B).map fun b => (0, b * T + t)) I
/-- Stack `T = steps.length` flat `[B, H]` steps into `[B, T, H]` (batch outer, time inner). -/
def stackSteps {α : Type*} (steps : List (List α)) (B H : ℕ) : List α :=
  gatherRows steps
    ((List.range B).flatMap fun b => (List.range steps.length).map fun t => (t, b)) H
/-- Reverse the time axis of a flat `[B, T, F]` sequence for every sample in the batch. -/
def reverseSequence {α : Type*} (x : List α) (B T F : ℕ) : List α :=
  gatherRows [x]
    ((List.range B).flatMap fun b => (List.range T).reverse.map fun t => (0, b * T + t)) F
/-- Concatenate two flat `[B, T, H]` tensors along the last axis into `[B, T, 2*H]`. -/
def concatLastDim {α : Type*} (a b : List α) (B T H : ℕ) : List α :=
  gatherRows [a, b] ((List.range (B * T)).flatMap fun i => [(0, i), (1, i)]) H
/-- Old, buggy stack order (time outer, batch inner) that misplaces entries in `[B, T, H]`. -/
def stackStepsWrong {α : Type*} (steps : List (List α)) (B H : ℕ) : List α :=
  gatherRows steps
    ((List.range steps.length).flatMap fun t => (List.range B).map fun b => (t, b)) H

private lemma flat_lt {b B t T : ℕ} (hb : b < B) (ht : t < T) : b * T + t < B * T :=
  Nat.lt_of_lt_of_le (Nat.add_lt_add_left ht _)
    (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right T hb)
private lemma offset_eq (b T W t f : ℕ) : (b * T + t) * W + f = b * (T * W) + (t * W + f) := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
private lemma len_slice {α : Type*} (xs : List α) (w r : ℕ) (h : (r + 1) * w ≤ xs.length) :
    (slice xs w r).length = w := by
  simp only [List.length_take, List.length_drop]; rw [Nat.succ_mul] at h; omega
private lemma slice_self {α : Type*} (xs : List α) (n : ℕ) (h : xs.length = n) :
    slice xs n 0 = xs := by
  dsimp only [slice]; rw [← h, Nat.zero_mul, List.drop_zero, List.take_length]
private lemma flatMap_congr {α β : Type*} {l : List α} {f g : α → List β}
    (h : ∀ x ∈ l, f x = g x) : l.flatMap f = l.flatMap g := by
  induction l with
  | nil => rfl
  | cons a t ih => simp [h a List.mem_cons_self, ih fun x hx => h x (List.mem_cons_of_mem a hx)]
private lemma slice_flatMap_const {α β : Type*} (l : List α) (f : α → List β) (n k : ℕ)
    (h : ∀ x ∈ l, (f x).length = n) (hk : k < l.length) : slice (l.flatMap f) n k = f l[k] :=
  List.ext_getElem? fun j => by
    by_cases hj : j < n
    · simp [hj, getElem?_flatMap_const l f n h k j hk hj]
    · have hge : (f l[k]).length ≤ j := by rw [h _ (List.getElem_mem hk)]; omega
      simp [hj, List.getElem?_eq_none hge]
private lemma slice_block {α : Type*} (x : List α) (T W b t : ℕ) (ht : t < T) :
    slice (slice x (T * W) b) W t = slice x W (b * T + t) :=
  List.ext_getElem? fun j => by
    by_cases hj : j < W
    · have hlt : t * W + j < T * W := flat_lt ht hj; simp [hj, hlt, ← offset_eq]
    · simp [hj]
private lemma range_mul (B T : ℕ) :
    List.range (B * T) = (List.range B).flatMap fun b => (List.range T).map (b * T + ·) := by
  have hadd : ∀ s m, List.range (s + m) = List.range s ++ (List.range m).map (s + ·) := by
    intro s m; induction m with
    | zero => simp
    | succ m ih => simp [← Nat.add_assoc, List.range_succ, ih]
  induction B with
  | zero => simp
  | succ B ih => simp [Nat.succ_mul, hadd, List.range_succ, ih]
private lemma flatMap2_spec {α β γ : Type*} (l₁ : List α) (l₂ : List β) (g : α → β → List γ)
    (W : ℕ) (hg : ∀ a ∈ l₁, ∀ b ∈ l₂, (g a b).length = W) :
    let res := l₁.flatMap fun a => l₂.flatMap fun b => g a b
    res.length = l₁.length * l₂.length * W ∧
    (∀ i (hi : i < l₁.length), slice res (l₂.length * W) i = l₂.flatMap fun b => g l₁[i] b) ∧
    (∀ i (hi : i < l₁.length), ∀ j (hj : j < l₂.length), ∀ f < W,
      res[(i * l₂.length + j) * W + f]? = (g l₁[i] l₂[j])[f]?) := by
  have hout : ∀ a ∈ l₁, (l₂.flatMap fun b => g a b).length = l₂.length * W :=
    fun a ha => length_flatMap_const l₂ (g a) W (hg a ha)
  refine ⟨by rw [length_flatMap_const l₁ _ _ hout, Nat.mul_assoc],
    fun i hi => slice_flatMap_const l₁ _ _ i hout hi, fun i hi j hj f hf => ?_⟩
  rw [offset_eq, getElem?_flatMap_const l₁ _ _ hout i (j * W + f) hi (flat_lt hj hf),
    getElem?_flatMap_const l₂ (g l₁[i]) W (hg _ (List.getElem_mem hi)) j f hj hf]

private lemma stackSteps_spec {α : Type*} (steps : List (List α)) (B H : ℕ)
    (hs : ∀ t (ht : t < steps.length), steps[t].length = B * H) :
    (stackSteps steps B H).length = B * steps.length * H ∧
    (∀ b < B, slice (stackSteps steps B H) (steps.length * H) b =
      (List.range steps.length).flatMap fun t => slice ((steps[t]?).getD []) H b) ∧
    (∀ b < B, ∀ t (ht : t < steps.length), ∀ f < H,
      (stackSteps steps B H)[(b * steps.length + t) * H + f]? = steps[t][b * H + f]?) := by
  have h : stackSteps steps B H = (List.range B).flatMap fun b =>
      (List.range steps.length).flatMap fun t => slice ((steps[t]?).getD []) H b := by
    simp only [stackSteps, gatherRows, List.flatMap_assoc, List.flatMap_map]
  have hg := flatMap2_spec (List.range B) (List.range steps.length)
    (fun b t => slice ((steps[t]?).getD []) H b) H fun b hb t ht => by
      have ht' := List.mem_range.mp ht
      exact len_slice _ H b (by rw [List.getElem?_eq_getElem ht', Option.getD_some, hs t ht']
                                exact Nat.mul_le_mul_right H (List.mem_range.mp hb))
  refine ⟨by simpa [h] using hg.1, fun b hb => ?_, fun b hb t ht f hf => ?_⟩
  · have e := hg.2.1 b (by simp [hb])
    simp only [← h, List.length_range, List.getElem_range] at e
    exact e
  · have e := hg.2.2 b (by simp [hb]) t (by simp [ht]) f hf
    simp only [← h, List.length_range, List.getElem_range] at e
    rw [e, List.getElem?_eq_getElem ht, Option.getD_some]; simp [hf]

/-- Main row-order theorem: stacking `T = steps.length` flat `[B, H]` tensors gives length
`B * T * H`, and position `(b, t, f)` holds feature `f` of sample `b` in `steps[t]`. -/
theorem stackSteps_order {α : Type*} (steps : List (List α)) (B H : ℕ)
    (hs : ∀ t (ht : t < steps.length), steps[t].length = B * H) :
    (stackSteps steps B H).length = B * steps.length * H ∧
    ∀ b < B, ∀ t (ht : t < steps.length), ∀ f < H,
      (stackSteps steps B H)[(b * steps.length + t) * H + f]? = steps[t][b * H + f]? :=
  ⟨(stackSteps_spec steps B H hs).1, (stackSteps_spec steps B H hs).2.2⟩

private lemma sliceTimestep_row {α : Type*} (x : List α) (B T I b t : ℕ)
    (hx : x.length = B * T * I) (hb : b < B) (ht : t < T) :
    slice (sliceTimestep x B T I t) I b = slice x I (b * T + t) := by
  have h : sliceTimestep x B T I t = (List.range B).flatMap fun b' => slice x I (b' * T + t) := by
    simp only [sliceTimestep, gatherRows, List.flatMap_map]; rfl
  have e := slice_flatMap_const (List.range B) (fun b' => slice x I (b' * T + t)) I b
    (fun b' hb' => len_slice x I _ (by
      rw [hx]; exact Nat.mul_le_mul_right I (flat_lt (List.mem_range.mp hb') ht))) (by simp [hb])
  simp only [← h, List.getElem_range] at e
  exact e

private lemma reverseSequence_spec {α : Type*} (x : List α) (B T F : ℕ)
    (hx : x.length = B * T * F) :
    (reverseSequence x B T F).length = B * T * F ∧
    (∀ b < B, slice (reverseSequence x B T F) (T * F) b =
      reverseSequence (slice x (T * F) b) 1 T F) ∧
    (∀ b < B, ∀ t < T, ∀ f < F,
      (reverseSequence x B T F)[(b * T + t) * F + f]? =
        x[(b * T + (T - 1 - t)) * F + f]?) := by
  have h : ∀ (B' : ℕ) (y : List α), reverseSequence y B' T F = (List.range B').flatMap fun b =>
      (List.range T).reverse.flatMap fun t => slice y F (b * T + t) := fun B' y => by
    simp only [reverseSequence, gatherRows, List.flatMap_assoc, List.flatMap_map]; rfl
  have hg := flatMap2_spec (List.range B) (List.range T).reverse
    (fun b t => slice x F (b * T + t)) F fun b hb t ht => len_slice x F _ (by
      rw [hx]; exact Nat.mul_le_mul_right F
        (flat_lt (List.mem_range.mp hb) (List.mem_range.mp (List.mem_reverse.mp ht))))
  refine ⟨by simpa [h B x] using hg.1, fun b hb => ?_, fun b hb t ht f hf => ?_⟩
  · have hs := hg.2.1 b (by simp [hb])
    simp only [← h B x, List.length_reverse, List.length_range, List.getElem_range] at hs
    rw [hs, h 1, show List.range 1 = [0] from rfl]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_mul, Nat.zero_add]
    exact flatMap_congr fun t ht =>
      (slice_block x T F b t (List.mem_range.mp (List.mem_reverse.mp ht))).symm
  · have e := hg.2.2 b (by simp [hb]) t (by simp [ht]) f hf
    simp only [← h B x, List.length_reverse, List.length_range,
      List.getElem_reverse, List.getElem_range] at e
    rw [e]; simp [hf]

private lemma concatLastDim_spec {α : Type*} (a c : List α) (B T H : ℕ)
    (ha : a.length = B * T * H) (hc : c.length = B * T * H) :
    (concatLastDim a c B T H).length = B * T * (2 * H) ∧
    (∀ b < B, slice (concatLastDim a c B T H) (T * (2 * H)) b =
      concatLastDim (slice a (T * H) b) (slice c (T * H) b) 1 T H) ∧
    (∀ b < B, ∀ t < T, ∀ f < H,
      (concatLastDim a c B T H)[(b * T + t) * (2 * H) + f]? = a[(b * T + t) * H + f]? ∧
      (concatLastDim a c B T H)[(b * T + t) * (2 * H) + (H + f)]? =
        c[(b * T + t) * H + f]?) := by
  have h : ∀ (B' : ℕ) (u v : List α), concatLastDim u v B' T H = (List.range B').flatMap fun b =>
      (List.range T).flatMap fun t => slice u H (b * T + t) ++ slice v H (b * T + t) :=
    fun B' u v => by
      simp only [concatLastDim, gatherRows, range_mul, List.flatMap_assoc, List.flatMap_map,
        List.flatMap_cons, List.flatMap_nil, List.append_nil]; rfl
  have hA : ∀ b < B, ∀ t < T, (slice a H (b * T + t)).length = H := fun b hb t ht =>
    len_slice a H _ (by rw [ha]; exact Nat.mul_le_mul_right H (flat_lt hb ht))
  have hC : ∀ b < B, ∀ t < T, (slice c H (b * T + t)).length = H := fun b hb t ht =>
    len_slice c H _ (by rw [hc]; exact Nat.mul_le_mul_right H (flat_lt hb ht))
  have hg := flatMap2_spec (List.range B) (List.range T)
    (fun b t => slice a H (b * T + t) ++ slice c H (b * T + t)) (2 * H) fun b hb t ht => by
      rw [List.length_append, hA _ (List.mem_range.mp hb) _ (List.mem_range.mp ht),
        hC _ (List.mem_range.mp hb) _ (List.mem_range.mp ht), Nat.two_mul]
  refine ⟨by simpa [h B a c] using hg.1, fun b hb => ?_, fun b hb t ht f hf => ⟨?_, ?_⟩⟩
  · have hs := hg.2.1 b (by simp [hb])
    simp only [← h B a c, List.length_range, List.getElem_range] at hs
    rw [hs, h 1, show List.range 1 = [0] from rfl]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_mul, Nat.zero_add]
    exact flatMap_congr fun t ht => by
      rw [slice_block a T H b t (List.mem_range.mp ht),
        slice_block c T H b t (List.mem_range.mp ht)]
  · have e := hg.2.2 b (by simp [hb]) t (by simp [ht]) f (by omega)
    simp only [← h B a c, List.length_range, List.getElem_range] at e
    rw [e, List.getElem?_append_left (by rw [hA b hb t ht]; exact hf)]; simp [hf]
  · have e := hg.2.2 b (by simp [hb]) t (by simp [ht]) (H + f) (by omega)
    simp only [← h B a c, List.length_range, List.getElem_range] at e
    rw [e, List.getElem?_append_right (by rw [hA b hb t ht]; omega),
      show H + f - (slice a H (b * T + t)).length = f by rw [hA b hb t ht]; omega]; simp [hf]

/-- A per-row recurrent cell: updates row state `σ` from an input row and emits a length-`H`
output row (GRU has `σ = h`; LSTM has `σ = (h, c)` and emits `h`). -/
structure Cell (α σ : Type*) (H : ℕ) where
  step : List α → σ → σ
  out : σ → List α
  out_len : ∀ s, (out s).length = H

/-- Apply `step` independently to each row `b` of batch state `st` using row `b` of flat `xt`. -/
def batchStep {α σ : Type*} (step : List α → σ → σ) (I : ℕ) (xt : List α) (st : List σ) : List σ :=
  st.mapIdx fun b s => step (slice xt I b) s
/-- Batch state after `k` steps of the recurrent loop starting from `h0`. -/
def stepStates {α σ : Type*} (step : List α → σ → σ) (B T I : ℕ) (x : List α) (h0 : List σ) :
    ℕ → List σ
  | 0 => h0
  | t + 1 => batchStep step I (sliceTimestep x B T I t) (stepStates step B T I x h0 t)
/-- Recurrent sequence forward pass: run `T` steps via `batchStep` and stack outputs into
`[B, T, H]`. Assumes `forward_step` acts row-by-row (`batchStep c.step I`); for Rust GRU/LSTM
this holds over `ℝ` (not proved here) and is tested up to `f32` tolerance, not bit-identically
(`Tensor::matmul` dispatches `m = 1` to GEMV and `m > 1` to GEMM). -/
def forwardSequence {α σ : Type*} {H : ℕ} (c : Cell α σ H) (B T I : ℕ)
    (x : List α) (h0 : List σ) : List α :=
  stackSteps ((List.range T).map fun t => (stepStates c.step B T I x h0 (t + 1)).flatMap c.out) B H
/-- State of sample `b` alone after `k` steps (`0 .. k - 1`) starting from `s0`. -/
def rowStateAt {α σ : Type*} (step : List α → σ → σ) (T I : ℕ) (x : List α) (b : ℕ) (s0 : σ) :
    ℕ → σ
  | 0 => s0
  | k + 1 => step (slice x I (b * T + k)) (rowStateAt step T I x b s0 k)

private lemma stepStates_eq {α σ : Type*} (step : List α → σ → σ) (B T I : ℕ)
    (x : List α) (h0 : List σ) (hx : x.length = B * T * I) (hh0 : h0.length = B) :
    ∀ k ≤ T, stepStates step B T I x h0 k = h0.mapIdx fun b s => rowStateAt step T I x b s k
  | 0, _ => List.ext_getElem? fun b => by
    rw [stepStates, List.getElem?_mapIdx]; cases h0[b]? <;> rfl
  | k + 1, hk => List.ext_getElem? fun b => by
    rw [stepStates, stepStates_eq step B T I x h0 hx hh0 k (Nat.le_of_succ_le hk), batchStep,
      List.getElem?_mapIdx, List.getElem?_mapIdx, List.getElem?_mapIdx]
    by_cases hb : b < B
    · rw [List.getElem?_eq_getElem (hh0.symm ▸ hb)]; dsimp
      rw [sliceTimestep_row x B T I b k hx hb hk]; rfl
    · rw [List.getElem?_eq_none (by omega : h0.length ≤ b)]; rfl

private lemma rowStateAt_block {α σ : Type*} (step : List α → σ → σ) (T I b : ℕ)
    (x : List α) (s0 : σ) :
    ∀ k ≤ T, rowStateAt step T I x b s0 k = rowStateAt step T I (slice x (T * I) b) 0 s0 k
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [rowStateAt, Nat.zero_mul, Nat.zero_add,
      rowStateAt_block step T I b x s0 k (Nat.le_of_succ_le hk), slice_block x T I b k hk]

private lemma forwardSequence_spec {α σ : Type*} {H : ℕ} (c : Cell α σ H) (B T I : ℕ)
    (x : List α) (h0 : List σ) (hx : x.length = B * T * I) (hh0 : h0.length = B) :
    (forwardSequence c B T I x h0).length = B * T * H ∧
    (∀ b (hb : b < B), slice (forwardSequence c B T I x h0) (T * H) b =
      (List.range T).flatMap fun t =>
        c.out (rowStateAt c.step T I x b (h0[b]'(hh0.symm ▸ hb)) (t + 1))) ∧
    (∀ b (hb : b < B), ∀ t < T, ∀ f < H,
      (forwardSequence c B T I x h0)[(b * T + t) * H + f]? =
        (c.out (rowStateAt c.step T I x b (h0[b]'(hh0.symm ▸ hb)) (t + 1)))[f]?) := by
  let steps := (List.range T).map fun t => (stepStates c.step B T I x h0 (t + 1)).flatMap c.out
  have hlen : ∀ u (hu : u < steps.length), steps[u].length = B * H := fun u hu => by
    have hu' : u < T := by simpa [steps] using hu
    simp only [steps, List.getElem_map, List.getElem_range]
    rw [length_flatMap_const _ c.out H (fun s _ => c.out_len s),
      stepStates_eq c.step B T I x h0 hx hh0 (u + 1) hu', List.length_mapIdx, hh0]
  have hs := stackSteps_spec steps B H hlen
  have hstepsLen : steps.length = T := by simp [steps]
  refine ⟨by rw [forwardSequence, hs.1, hstepsLen], fun b hb => ?_, fun b hb t ht f hf => ?_⟩
  · have hbl := hs.2.1 b hb; rw [hstepsLen] at hbl; rw [forwardSequence, hbl]
    refine flatMap_congr fun t ht => ?_
    have ht' : t < T := List.mem_range.mp ht
    rw [List.getElem?_eq_getElem (hstepsLen.symm ▸ ht'), Option.getD_some]
    simp only [steps, List.getElem_map, List.getElem_range]
    rw [stepStates_eq c.step B T I x h0 hx hh0 (t + 1) ht',
      slice_flatMap_const _ c.out H b (fun s _ => c.out_len s) (by simp [hh0, hb])]; simp
  · have hst := hs.2.2 b hb t (hstepsLen.symm ▸ ht) f hf
    simp only [steps, List.length_map, List.length_range,
      List.getElem_map, List.getElem_range] at hst
    rw [forwardSequence, hst, stepStates_eq c.step B T I x h0 hx hh0 (t + 1) ht,
      getElem?_flatMap_const _ c.out H (fun s _ => c.out_len s) b f (by simp [hh0, hb]) hf]; simp

/-- Batch independence of `forwardSequence`: sample `b`'s `[T, H]` block equals running
`forwardSequence` on sample `b` alone (batch 1). Assumes `forward_step` acts row-by-row
(`batchStep c.step I`); for Rust GRU/LSTM this holds over `ℝ` (not proved here), while `f32`
batch-vs-single parity is tested within tolerance, not bit-identically (`Tensor::matmul` switches
between GEMV at `m = 1` and GEMM at `m > 1`). -/
theorem forwardSequence_sample_eq {α σ : Type*} {H : ℕ} (c : Cell α σ H) (B T I b : ℕ)
    (x : List α) (h0 : List σ) (hx : x.length = B * T * I) (hh0 : h0.length = B) (hb : b < B) :
    ((forwardSequence c B T I x h0).drop (b * (T * H))).take (T * H) =
      forwardSequence c 1 T I ((x.drop (b * (T * I))).take (T * I)) [h0[b]'(hh0.symm ▸ hb)] := by
  have hxb : (slice x (T * I) b).length = 1 * T * I := by
    rw [Nat.one_mul]
    exact len_slice x (T * I) b (by rw [hx, Nat.mul_assoc]; exact Nat.mul_le_mul_right _ hb)
  have hB := forwardSequence_spec c B T I x h0 hx hh0
  have h1 := forwardSequence_spec c 1 T I (slice x (T * I) b) [h0[b]'(hh0.symm ▸ hb)] hxb rfl
  have hs1 := h1.2.1 0 Nat.zero_lt_one
  rw [slice_self _ (T * H) (by rw [h1.1, Nat.one_mul])] at hs1
  change slice (forwardSequence c B T I x h0) (T * H) b =
    forwardSequence c 1 T I (slice x (T * I) b) [h0[b]'(hh0.symm ▸ hb)]
  rw [hB.2.1 b hb, hs1]
  exact flatMap_congr fun t ht => by
    simp only [List.getElem_cons_zero]
    rw [rowStateAt_block c.step T I b x _ (t + 1) (List.mem_range.mp ht)]

/-- Concrete cell meeting all `forwardSequence_sample_eq` hypotheses: elementwise running sum
on `ℤ` with row state `Fin H → ℤ` and output `List.ofFn`. -/
example (B T H b : ℕ) (x : List ℤ) (h0 : List (Fin H → ℤ))
    (hx : x.length = B * T * H) (hh0 : h0.length = B) (hb : b < B) :
    let c : Cell ℤ (Fin H → ℤ) H :=
      ⟨fun xt h j => h j + (xt[j.1]?).getD 0, List.ofFn, fun _ => List.length_ofFn⟩
    ((forwardSequence c B T H x h0).drop (b * (T * H))).take (T * H) =
      forwardSequence c 1 T H ((x.drop (b * (T * H))).take (T * H)) [h0[b]'(hh0.symm ▸ hb)] :=
  forwardSequence_sample_eq _ B T H b x h0 hx hh0 hb

/-- Bidirectional pass: run `fwd` on `x`, run `bwd` on reversed `x`, reverse its output back,
and concatenate along the last axis into `[B, T, 2*H]`. -/
def bidirectional {α σ₁ σ₂ : Type*} {H : ℕ} (fwd : Cell α σ₁ H) (bwd : Cell α σ₂ H)
    (B T I : ℕ) (x : List α) (hf0 : List σ₁) (hb0 : List σ₂) : List α :=
  let f := forwardSequence fwd B T I x hf0
  let br := forwardSequence bwd B T I (reverseSequence x B T I) hb0
  concatLastDim f (reverseSequence br B T H) B T H

/-- Layout of `bidirectional`: length is `B * T * (2 * H)`; at `(b, t)` the first `H` values
are the forward state after step `t` and offset `H` holds the backward run's state after
step `T - 1 - t` of the reversed sequence, both for sample `b`. -/
theorem bidirectional_order {α σ₁ σ₂ : Type*} {H : ℕ} (fwd : Cell α σ₁ H) (bwd : Cell α σ₂ H)
    (B T I : ℕ) (x : List α) (hf0 : List σ₁) (hb0 : List σ₂)
    (hx : x.length = B * T * I) (hhf : hf0.length = B) (hhb : hb0.length = B) :
    ∀ y, y = bidirectional fwd bwd B T I x hf0 hb0 →
    y.length = B * T * (2 * H) ∧
    ∀ b (hb : b < B), ∀ t < T, ∀ f < H,
      y[(b * T + t) * (2 * H) + f]? =
        (fwd.out (rowStateAt fwd.step T I x b (hf0[b]'(hhf.symm ▸ hb)) (t + 1)))[f]? ∧
      y[(b * T + t) * (2 * H) + (H + f)]? =
        (bwd.out (rowStateAt bwd.step T I (reverseSequence x B T I) b
          (hb0[b]'(hhb.symm ▸ hb)) (T - 1 - t + 1)))[f]? := by
  intro y hy; subst hy
  have hr := reverseSequence_spec x B T I hx
  have hfw := forwardSequence_spec fwd B T I x hf0 hx hhf
  have hbr := forwardSequence_spec bwd B T I _ hb0 hr.1 hhb
  have hbw := reverseSequence_spec _ B T H hbr.1
  have hc := concatLastDim_spec _ _ B T H hfw.1 hbw.1
  refine ⟨hc.1, fun b hb t ht f hf => ?_⟩
  have hci := hc.2.2 b hb t ht f hf
  exact ⟨hci.1.trans (hfw.2.2 b hb t ht f hf),
    hci.2.trans ((hbw.2.2 b hb t ht f hf).trans (hbr.2.2 b hb (T - 1 - t) (by omega) f hf))⟩

/-- Batch independence of `bidirectional`: sample `b`'s `[T, 2*H]` block equals running
`bidirectional` on sample `b` alone (batch 1), under the row-wise `Cell` model. -/
theorem bidirectional_sample_eq {α σ₁ σ₂ : Type*} {H : ℕ} (fwd : Cell α σ₁ H)
    (bwd : Cell α σ₂ H) (B T I b : ℕ) (x : List α) (hf0 : List σ₁) (hb0 : List σ₂)
    (hx : x.length = B * T * I) (hhf : hf0.length = B) (hhb : hb0.length = B) (hb : b < B) :
    ((bidirectional fwd bwd B T I x hf0 hb0).drop (b * (T * (2 * H)))).take (T * (2 * H)) =
    bidirectional fwd bwd 1 T I ((x.drop (b * (T * I))).take (T * I))
      [hf0[b]'(hhf.symm ▸ hb)] [hb0[b]'(hhb.symm ▸ hb)] := by
  have hr := reverseSequence_spec x B T I hx
  have hfw := forwardSequence_spec fwd B T I x hf0 hx hhf
  have hbr := forwardSequence_spec bwd B T I _ hb0 hr.1 hhb
  have hbw := reverseSequence_spec _ B T H hbr.1
  have hc := concatLastDim_spec _ _ B T H hfw.1 hbw.1
  change slice (bidirectional fwd bwd B T I x hf0 hb0) (T * (2 * H)) b = _
  dsimp only [bidirectional]
  rw [hc.2.1 b hb, hbw.2.1 b hb]
  have hrb := hr.2.1 b hb
  dsimp only [slice] at hrb ⊢
  rw [forwardSequence_sample_eq fwd B T I b x hf0 hx hhf hb,
    forwardSequence_sample_eq bwd B T I b _ hb0 hr.1 hhb hb, hrb]

/-- Counterexample (`B = 2, T = 2, H = 1`): the old time-outer stack puts step 0 of row 1
at `(b = 0, t = 1)` instead of step 1 of row 0. -/
theorem stackStepsWrong_mismatch :
    let steps : List (List ℕ) := [[10, 20], [30, 40]]
    (stackStepsWrong steps 2 1)[(0 * 2 + 1) * 1 + 0]? = steps[0][1 * 1 + 0]? ∧
    (stackStepsWrong steps 2 1)[(0 * 2 + 1) * 1 + 0]? ≠ steps[1][0 * 1 + 0]? := by decide

/-- Backward scatter-add fold for an index-map gather (`y ↦ y ∘ σ`): starting from zero, fold
over output positions `order` and add `g i` into source slot `σ i`. Repeated reads accumulate. -/
def scatterAdd {ι κ : Type*} [DecidableEq ι] (σ : κ → ι) (order : List κ) (g : κ → ℝ) : ι → ℝ :=
  order.foldl (fun acc i j => if j = σ i then acc j + g i else acc j) (fun _ => 0)

private lemma foldl_scatterAdd {ι κ : Type*} [DecidableEq ι] (σ : κ → ι) (g : κ → ℝ)
    (l : List κ) (hnd : l.Nodup) (init : ι → ℝ) (j : ι) :
    l.foldl (fun acc i k => if k = σ i then acc k + g i else acc k) init j =
      init j + (Finset.mk (l : Multiset κ) hnd).sum fun i => if j = σ i then g i else 0 := by
  induction l generalizing init with
  | nil =>
    have h0 : Finset.mk (([] : List κ) : Multiset κ) hnd = ∅ := by ext x; simp
    rw [List.foldl_nil, h0, Finset.sum_empty, add_zero]
  | cons a t ih =>
    have ⟨ha, ht⟩ := List.nodup_cons.mp hnd
    have hcons : Finset.mk ((a :: t : List κ) : Multiset κ) hnd =
        Finset.cons a (Finset.mk (t : Multiset κ) ht) (by simpa using ha) := by ext x; simp
    rw [List.foldl_cons, ih ht, hcons, Finset.sum_cons]
    by_cases h : j = σ a
    · rw [if_pos h, if_pos h, add_assoc]
    · rw [if_neg h, if_neg h, zero_add]

/-- The scatter-add fold is `RightBackward` for an abstract index-map gather (`F y i = y (σ i)`)
at every input `x`, including repeated reads of a source slot. (Connection to list `gatherRows`
and Rust `GatherBackward` is tested, not proved.) -/
theorem gather_rightBackward {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    (σ : κ → ι) (order : List κ) (hnd : order.Nodup) (hmem : ∀ i, i ∈ order) (x : ι → ℝ) :
    RightBackward (fun y i => y (σ i)) (scatterAdd σ order) x := by
  intro g
  have hval : ∀ j : ι, scatterAdd σ order g j = ∑ i : κ, if j = σ i then g i else 0 := fun j => by
    have huniv : Finset.mk (order : Multiset κ) hnd = Finset.univ := by ext i; simp [hmem i]
    rw [scatterAdd, foldl_scatterAdd σ g order hnd, zero_add, huniv]
  have hfun : (fun y : ι → ℝ => ∑ i : κ, g i * y (σ i)) = ⇑(asMap (scatterAdd σ order g)) := by
    funext y; symm
    calc (asMap (scatterAdd σ order g)) y
        = ∑ j : ι, scatterAdd σ order g j * y j := by simp [asMap]
      _ = ∑ j : ι, ∑ i : κ, (if j = σ i then g i else 0) * y j :=
          Finset.sum_congr rfl fun j _ => by rw [hval j, Finset.sum_mul]
      _ = ∑ i : κ, ∑ j : ι, (if j = σ i then g i else 0) * y j := Finset.sum_comm
      _ = ∑ i : κ, g i * y (σ i) := Finset.sum_congr rfl fun i _ => by
          rw [Finset.sum_eq_single (σ i)]
          · simp
          · intro j _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ (σ i)) h
  rw [hfun]; exact (asMap (scatterAdd σ order g)).hasFDerivAt

end ProvableContracts.Autograd
