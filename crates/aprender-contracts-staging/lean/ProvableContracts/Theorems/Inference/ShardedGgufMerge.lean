import Mathlib.Data.List.Nodup
/-! # Sharded GGUF Merge (`contracts/sharded-gguf-merge-v1.yaml` / `format/gguf/merge.rs`) -/
namespace ProvableContracts.Theorems.Inference.ShardedGgufMerge

inductive MetaKey where
  | splitCount | splitIndex | generalAlignment | generalArch | archConfig (archId keyId : ℕ)
  deriving DecidableEq
def isDroppedMeta : MetaKey → Bool
  | .splitCount | .splitIndex | .generalAlignment => true
  | _ => false
structure TensorRec where
  nameId : ℕ
  payload : List UInt8
structure GgufPart where
  metadata : List (MetaKey × ℕ)
  tensors : List TensorRec
inductive MergeError where
  | tooFewParts | duplicateTensor (nameId : ℕ)
  deriving DecidableEq
def align32 (n : ℕ) : ℕ := ((n + 31) / 32) * 32
def computeOffsets (acc : ℕ) : List TensorRec → List (TensorRec × ℕ)
  | [] => [] | t :: ts => (t, acc) :: computeOffsets (acc + align32 t.payload.length) ts
def firstDup? : List ℕ → Option ℕ
  | [] => none | x :: xs => if x ∈ xs then some x else firstDup? xs
def allTensors (parts : List GgufPart) : List TensorRec := (parts.map (·.tensors)).flatten
def part0Meta : List GgufPart → List (MetaKey × ℕ) | p0 :: _ => p0.metadata | [] => []
def partBytes (p : GgufPart) : ℕ := (p.tensors.map (fun t => t.payload.length)).sum
def maxPartBytes : List GgufPart → ℕ | [] => 0 | p :: ps => max (partBytes p) (maxPartBytes ps)
def totalPartBytes : List GgufPart → ℕ | [] => 0 | p :: ps => partBytes p + totalPartBytes ps

structure StreamState where
  writtenTensors : List TensorRec
  peakBytes : ℕ

def streamStep (st : StreamState) (p : GgufPart) : StreamState :=
  { writtenTensors := st.writtenTensors ++ p.tensors, peakBytes := max st.peakBytes (partBytes p) }

def runStream (parts : List GgufPart) : StreamState :=
  parts.foldl streamStep { writtenTensors := [], peakBytes := 0 }

structure MergedGguf where
  metadata : List (MetaKey × ℕ)
  tensors : List TensorRec
  offsets : List (TensorRec × ℕ)
  alignment : ℕ
  peakBytes : ℕ

def mergeShards (parts : List GgufPart) : Except MergeError MergedGguf :=
  if parts.length < 2 then .error .tooFewParts
  else match firstDup? ((allTensors parts).map (·.nameId)) with
    | some dup => .error (.duplicateTensor dup)
    | none =>
      let st := runStream parts
      .ok { metadata := (part0Meta parts).filter (fun kv => !isDroppedMeta kv.1),
            tensors := st.writtenTensors, offsets := computeOffsets 0 st.writtenTensors,
            alignment := 32, peakBytes := st.peakBytes }

def offsetsMonotonic : List (TensorRec × ℕ) → Prop
  | [] | [_] => True
  | (t, off) :: (t', off') :: rest =>
      off' = off + align32 t.payload.length ∧ off + t.payload.length ≤ off' ∧
      offsetsMonotonic ((t', off') :: rest)

def realizarLoaderValid (m : MergedGguf) : Prop :=
  m.alignment = 32 ∧ (m.tensors.map (·.nameId)).Nodup ∧
  (∀ kv ∈ m.metadata, isDroppedMeta kv.1 = false) ∧
  (∀ e ∈ m.offsets, e.2 % 32 = 0) ∧ offsetsMonotonic m.offsets

lemma sgm_align32_props (n : ℕ) : n ≤ align32 n ∧ align32 n % 32 = 0 := by unfold align32; omega
lemma sgm_firstDup_none_iff_nodup (xs : List ℕ) : firstDup? xs = none ↔ xs.Nodup := by
  induction xs with
  | nil => simp [firstDup?]
  | cons x xs ih => simp only [firstDup?, List.nodup_cons]; by_cases hx : x ∈ xs <;> simp [hx, ih]
lemma sgm_computeOffsets_aligned (ts : List TensorRec) (acc : ℕ) (hacc : acc % 32 = 0) :
    ∀ e ∈ computeOffsets acc ts, e.2 % 32 = 0 := by
  induction ts generalizing acc with
  | nil => simp [computeOffsets]
  | cons t ts ih =>
    intro e he; simp only [computeOffsets, List.mem_cons] at he
    rcases he with rfl | he <;> [exact hacc;
      exact ih _ (by have := (sgm_align32_props t.payload.length).2; omega) e he]
lemma sgm_computeOffsets_monotonic (ts : List TensorRec) (acc : ℕ) :
    offsetsMonotonic (computeOffsets acc ts) := by
  induction ts generalizing acc with
  | nil => trivial
  | cons t ts ih => cases ts with
    | nil => trivial
    | cons t' rest => exact ⟨rfl, by have := (sgm_align32_props t.payload.length).1; omega, ih _⟩
lemma sgm_maxPartBytes_le_total (parts : List GgufPart) :
    maxPartBytes parts ≤ totalPartBytes parts := by
  induction parts with
  | nil => simp [maxPartBytes, totalPartBytes]
  | cons p ps ih => simp only [maxPartBytes, totalPartBytes]; omega
lemma sgm_partBytes_le_max (parts : List GgufPart) (p : GgufPart) (hp : p ∈ parts) :
    partBytes p ≤ maxPartBytes parts := by
  induction parts with
  | nil => cases hp
  | cons q qs ih =>
    simp only [List.mem_cons] at hp; simp only [maxPartBytes]
    rcases hp with rfl | hp <;> [omega; (have := ih hp; omega)]
lemma sgm_foldl_stream_peak (parts : List GgufPart) (st : StreamState) :
    (parts.foldl streamStep st).peakBytes = max st.peakBytes (maxPartBytes parts) := by
  induction parts generalizing st with
  | nil => simp [maxPartBytes]
  | cons p ps ih =>
    simp only [List.foldl_cons, maxPartBytes, ih, streamStep]; omega
lemma sgm_foldl_stream_tensors (parts : List GgufPart) (st : StreamState) :
    (parts.foldl streamStep st).writtenTensors = st.writtenTensors ++ allTensors parts := by
  induction parts generalizing st with
  | nil => simp [allTensors]
  | cons p ps ih =>
    simp only [List.foldl_cons, ih, streamStep, allTensors, List.map_cons, List.flatten_cons,
      List.append_assoc]
lemma sgm_runStream_props (parts : List GgufPart) :
    (runStream parts).writtenTensors = allTensors parts ∧
    (runStream parts).peakBytes = maxPartBytes parts := by
  unfold runStream
  refine ⟨by simpa using sgm_foldl_stream_tensors parts _,
    by simpa using sgm_foldl_stream_peak parts _⟩
lemma sgm_mergeShards_ok (parts : List GgufPart) (m : MergedGguf) (h : mergeShards parts = .ok m) :
    2 ≤ parts.length ∧ ((allTensors parts).map (·.nameId)).Nodup ∧
    m = { metadata := (part0Meta parts).filter (fun kv => !isDroppedMeta kv.1),
          tensors := allTensors parts, offsets := computeOffsets 0 (allTensors parts),
          alignment := 32, peakBytes := maxPartBytes parts } := by
  unfold mergeShards at h; split at h
  · cases h
  · split at h <;> [cases h;
      (rename_i hge hfd; cases h
       have hst := sgm_runStream_props parts
       exact ⟨by omega, (sgm_firstDup_none_iff_nodup _).mp hfd, by simp [hst.1, hst.2]⟩)]

/-- `KANI-MERGE-002`: fewer than 2 parts returns `.error .tooFewParts`. -/
lemma sgm_too_few_parts_rejected (parts : List GgufPart) (h : parts.length < 2) :
    mergeShards parts = .error .tooFewParts := by simp [mergeShards, h]
/-- `SGM-INV-001` & `equations.lossless_merge`: tensors unioned, bytes preserved, metadata cleaned. -/
theorem sgm_tensors_unioned_bytes_preserved (parts : List GgufPart) (m : MergedGguf)
    (h : mergeShards parts = .ok m) :
    m.tensors = (parts.map (·.tensors)).flatten ∧
    (∀ p ∈ parts, ∀ t ∈ p.tensors, t ∈ m.tensors) ∧
    (∀ kv ∈ m.metadata, isDroppedMeta kv.1 = false) := by
  rcases sgm_mergeShards_ok parts m h with ⟨_, _, rfl⟩
  refine ⟨rfl, fun p hp t ht => List.mem_flatten.mpr ⟨p.tensors, List.mem_map_of_mem hp, ht⟩, ?_⟩
  intro kv hkv; simpa using (List.mem_filter.mp hkv).2
/-- `SGM-INV-002`: non-whitelisted `<arch>.*` metadata from part 0 survives verbatim. -/
theorem sgm_lossless_nonwhitelisted_metadata (p0 : GgufPart) (rest : List GgufPart)
    (m : MergedGguf) (archId keyId v : ℕ) (h : mergeShards (p0 :: rest) = .ok m)
    (hmem : (MetaKey.archConfig archId keyId, v) ∈ p0.metadata) :
    (MetaKey.archConfig archId keyId, v) ∈ m.metadata := by
  rcases sgm_mergeShards_ok (p0 :: rest) m h with ⟨_, _, rfl⟩
  exact List.mem_filter.mpr ⟨hmem, rfl⟩
/-- `SGM-INV-003`: duplicate tensor names across shards are rejected, never merged. -/
theorem sgm_duplicate_tensor_rejected (parts : List GgufPart)
    (hdup : ¬ ((parts.map (·.tensors)).flatten.map (·.nameId)).Nodup) :
    (∀ m, mergeShards parts ≠ .ok m) ∧
    (2 ≤ parts.length → ∃ dup, mergeShards parts = .error (.duplicateTensor dup)) := by
  have hne : firstDup? ((allTensors parts).map (·.nameId)) ≠ none :=
    fun h0 => hdup ((sgm_firstDup_none_iff_nodup _).mp h0)
  obtain ⟨dup, hfd⟩ := Option.ne_none_iff_exists'.mp hne
  exact ⟨fun m hm => hdup (sgm_mergeShards_ok parts m hm).2.1,
    fun hlen => ⟨dup, by unfold mergeShards; rw [if_neg (by omega), hfd]⟩⟩
/-- `SGM-CLS-004` & `KANI-MERGE-001`: merged output satisfies all real-loader invariants. -/
theorem sgm_merged_loader_accepts (parts : List GgufPart) (m : MergedGguf)
    (h : mergeShards parts = .ok m) : realizarLoaderValid m := by
  rcases sgm_mergeShards_ok parts m h with ⟨_, hnodup, rfl⟩
  refine ⟨rfl, hnodup, fun kv hkv => by simpa using (List.mem_filter.mp hkv).2,
    sgm_computeOffsets_aligned _ 0 rfl, sgm_computeOffsets_monotonic _ 0⟩
/-- `equations.bounded_memory`: streaming peak memory is largest single part, `≤` total. -/
theorem sgm_bounded_memory (parts : List GgufPart) (m : MergedGguf)
    (h : mergeShards parts = .ok m) :
    m.peakBytes = maxPartBytes parts ∧ m.peakBytes ≤ totalPartBytes parts ∧
    ∀ p ∈ parts, partBytes p ≤ m.peakBytes := by
  rcases sgm_mergeShards_ok parts m h with ⟨_, _, rfl⟩
  exact ⟨rfl, sgm_maxPartBytes_le_total parts, sgm_partBytes_le_max parts⟩
end ProvableContracts.Theorems.Inference.ShardedGgufMerge
