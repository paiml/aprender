import ProvableContracts.Basic

/-! # Language-Model Batch Layout, Slicing, and Special Token IDs
Models `LMBatch` flat buffers (`crates/aprender-train/src/train/transformer_trainer/batch.rs`:
`LMBatch::from_sequences`, `get_input`, `get_target`, `valid_len`), trainer slice selection
(`crates/aprender-train/src/train/transformer_trainer/trainer.rs`:
`TransformerTrainer::compute_batch_gradients`), and tokenizer special-token lookup
(`crates/aprender-train/src/config/train/loader/data.rs`: `tokenizer_special_ids`,
`create_lm_batches_from_sequences`).
-/

namespace ProvableContracts.Autograd

/-- Model of `LMBatch` (`crates/aprender-train/src/train/transformer_trainer/batch.rs`). -/
structure LmBatch where
  tokens : List ℕ
  batchSize : ℕ
  seqLen : ℕ
  stride : ℕ
  validLens : List ℕ

/-- Longest length in `texts`, or `0` (`train/transformer_trainer/batch.rs`, `from_sequences`). -/
def maxLen : List (List ℕ) → ℕ
  | [] => 0
  | s :: rest => max s.length (maxLen rest)

/-- Split-layout input row (`train/transformer_trainer/batch.rs`, `LMBatch::from_sequences`). -/
def splitInputRow (L pad : ℕ) (seq : List ℕ) : List ℕ :=
  (List.range L).map fun j => if j < seq.length - 1 then seq[j]?.getD 0 else pad
/-- Split-layout target row (`train/transformer_trainer/batch.rs`, `LMBatch::from_sequences`). -/
def splitTargetRow (L pad eos : ℕ) (seq : List ℕ) : List ℕ :=
  (List.range L).map fun j =>
    if j + 1 < seq.length then seq[j + 1]?.getD 0
    else if j + 1 = seq.length then eos else pad
/-- Empty-buffer batch (`M ≤ 1`; `train/transformer_trainer/batch.rs`, `from_sequences`). -/
def mkEmpty (B : ℕ) : LmBatch :=
  { tokens := [], batchSize := B, seqLen := 0, stride := 0, validLens := List.replicate B 0 }
/-- Shared-layout buffer (`train/transformer_trainer/batch.rs`, `LMBatch::from_sequences`). -/
def mkShared (texts : List (List ℕ)) (L : ℕ) : LmBatch :=
  { tokens := texts.flatten, batchSize := texts.length, seqLen := L, stride := L + 1,
    validLens := List.replicate texts.length L }
/-- Split-layout buffer (`train/transformer_trainer/batch.rs`, `LMBatch::from_sequences`). -/
def mkSplit (texts : List (List ℕ)) (L pad eos : ℕ) (vLens : List ℕ) : LmBatch :=
  { tokens := (texts.map (splitInputRow L pad)).flatten ++
      (texts.map (splitTargetRow L pad eos)).flatten,
    batchSize := texts.length, seqLen := L, stride := 0, validLens := vLens }

/-- Repaired `LMBatch::from_sequences` (`train/transformer_trainer/batch.rs`): empty buffer when
    `M ≤ 1`, shared layout when uniform, split layout with `valid_len i = texts[i].length - 1`. -/
def LmBatch.fromSequences (texts : List (List ℕ)) (pad eos : ℕ) : LmBatch :=
  let M := maxLen texts
  if M ≤ 1 then mkEmpty texts.length
  else if texts.all (fun s => s.length == M) then mkShared texts (M - 1)
  else mkSplit texts (M - 1) pad eos (texts.map (fun s => s.length - 1))

/-- Old `LMBatch::from_sequences` (`train/transformer_trainer/batch.rs`, before repair): uses
    `seqLen = max (M - 1) 1` and counts all `seqLen` positions. On an empty text in a mixed
    batch the old Rust panicked (length underflow), which this model does not show; use it
    only for equal lengths and the one-token case. -/
def LmBatch.oldFromSequences (texts : List (List ℕ)) (pad eos : ℕ) : LmBatch :=
  if texts.isEmpty then mkEmpty 0
  else
    let M := maxLen texts
    let L := max (M - 1) 1
    if texts.all (fun s => s.length == M) then mkShared texts L
    else mkSplit texts L pad eos (List.replicate texts.length L)

/-- Model of `LMBatch::valid_len` (`train/transformer_trainer/batch.rs`). -/
def LmBatch.validLen (b : LmBatch) (i : ℕ) : Option ℕ := b.validLens[i]?
/-- Model of `LMBatch::get_input` (`train/transformer_trainer/batch.rs`). -/
def LmBatch.getInput (b : LmBatch) (i : ℕ) : Option (List ℕ) :=
  if i ≥ b.batchSize then none
  else some ((b.tokens.drop (if b.stride > 0 then i * b.stride else i * b.seqLen)).take b.seqLen)
/-- Model of `LMBatch::get_target` (`train/transformer_trainer/batch.rs`). -/
def LmBatch.getTarget (b : LmBatch) (i : ℕ) : Option (List ℕ) :=
  if i ≥ b.batchSize then none
  else
    let start :=
      if b.stride > 0 then i * b.stride + 1 else b.batchSize * b.seqLen + i * b.seqLen
    some ((b.tokens.drop start).take b.seqLen)
/-- Slice pair taken by `TransformerTrainer::compute_batch_gradients`
    (`train/transformer_trainer/trainer.rs`): `none` if out of range or `valid_len = 0`. -/
def trainerItem (b : LmBatch) (i : ℕ) : Option (List ℕ × List ℕ) :=
  match b.validLen i, b.getInput i, b.getTarget i with
  | some n, some inp, some tgt => if n > 0 then some (inp.take n, tgt.take n) else none
  | _, _, _ => none
/-- Model of `tokenizer_special_ids` (`config/train/loader/data.rs`): `(pad, eos.getD pad)`. -/
def tokenizerSpecialIds (pad : ℕ) (eos : Option ℕ) : ℕ × ℕ := (pad, eos.getD pad)
/-- Old `(0, 2)` in `create_lm_batches_from_sequences` (`config/train/loader/data.rs`). -/
def oldLoaderSpecialIds : ℕ × ℕ := (0, 2)

private lemma le_maxLen {texts : List (List ℕ)} {s : List ℕ} (hs : s ∈ texts) :
    s.length ≤ maxLen texts := by
  induction texts with
  | nil => cases hs
  | cons _ _ ih =>
    simp only [maxLen]; cases hs with | head => omega | tail _ h => have := ih h; omega

private lemma all_len_eq {texts : List (List ℕ)} {M : ℕ}
    (h : texts.all (fun s => s.length == M) = true) : ∀ s ∈ texts, s.length = M :=
  fun s hs => beq_iff_eq.mp (List.all_eq_true.mp h s hs)

private lemma maxLen_eq_of_all_eq {texts : List (List ℕ)} {M : ℕ}
    (hne : texts ≠ []) (hall : ∀ s ∈ texts, s.length = M) : maxLen texts = M := by
  induction texts with
  | nil => exact absurd rfl hne
  | cons a rest ih =>
    have ha : a.length = M := hall a (List.Mem.head _)
    cases rest with
    | nil => simp only [maxLen, ha]; omega
    | cons b rest' =>
      have hr := ih (List.cons_ne_nil _ _) fun s hs => hall s (List.Mem.tail _ hs)
      rw [maxLen, ha, hr]; omega

private lemma take_append_left {a b : List ℕ} {n : ℕ} (h : n ≤ a.length) :
    (a ++ b).take n = a.take n := by
  rw [List.take_append, Nat.sub_eq_zero_of_le h, List.take_zero, List.append_nil]
private lemma drop_append_right {a b : List ℕ} {n : ℕ} (h : a.length ≤ n) :
    (a ++ b).drop n = b.drop (n - a.length) := by
  rw [List.drop_append, List.drop_eq_nil_of_le h, List.nil_append]
private lemma drop_succ_eq (xs : List ℕ) (k : ℕ) : xs.drop (k + 1) = (xs.drop k).drop 1 := by
  induction k generalizing xs with
  | zero => simp
  | succ _ ih => cases xs with | nil => simp | cons _ rest => exact ih rest
private lemma drop_one_take (xs : List ℕ) (n : ℕ) :
    (xs.drop 1).take n = (xs.take (n + 1)).drop 1 := by cases xs <;> simp
private lemma drop_one_eq_tail (s : List ℕ) : s.drop 1 = s.tail := by cases s <;> rfl
private lemma take_length_sub_one (s : List ℕ) : s.take (s.length - 1) = s.dropLast := by
  induction s with
  | nil => rfl
  | cons a rest ih =>
    cases rest with
    | nil => rfl
    | cons _ _ =>
      simp only [List.length_cons, Nat.add_sub_cancel] at ih ⊢; exact congrArg (a :: ·) ih

private lemma replicate_eq_map_getElem? {texts : List (List ℕ)} {c i : ℕ}
    (hc : ∀ h : i < texts.length, c = (texts[i]'h).length - 1) :
    (List.replicate texts.length c)[i]? = (texts[i]?).map (fun s => s.length - 1) := by
  by_cases hi : i < texts.length
  · rw [List.getElem?_eq_getElem (by rw [List.length_replicate]; exact hi),
      List.getElem_replicate, List.getElem?_eq_getElem hi, hc hi]; rfl
  · rw [List.getElem?_eq_none (by rw [List.length_replicate]; omega),
      List.getElem?_eq_none (by omega)]; rfl

private lemma length_flatten_uniform {rows : List (List ℕ)} {stride : ℕ}
    (hlen : ∀ r ∈ rows, r.length = stride) : rows.flatten.length = rows.length * stride := by
  induction rows with
  | nil => simp
  | cons r rest ih =>
    have hr := hlen r (List.Mem.head _)
    have hrest := ih fun s hs => hlen s (List.Mem.tail _ hs)
    simp only [List.flatten_cons, List.length_append, List.length_cons, hr, hrest]
    rw [Nat.succ_mul, Nat.add_comm]

private lemma drop_take_flatten {rows : List (List ℕ)} {stride i : ℕ}
    (hlen : ∀ r ∈ rows, r.length = stride) (hi : i < rows.length) :
    ((rows.flatten).drop (i * stride)).take stride = rows[i] := by
  induction rows generalizing i with
  | nil => simp at hi
  | cons r rest ih =>
    have hr := hlen r (List.Mem.head _)
    cases i with
    | zero =>
      simp only [Nat.zero_mul, List.drop_zero, List.flatten_cons, List.getElem_cons_zero]
      rw [← hr, take_append_left (Nat.le_refl _), List.take_of_length_le (Nat.le_refl _)]
    | succ j =>
      have hj : j < rest.length := by simpa using hi
      have h1 : r.length ≤ (j + 1) * stride := by
        rw [hr]; exact Nat.le_mul_of_pos_left stride (Nat.succ_pos j)
      simp only [List.flatten_cons, List.getElem_cons_succ]
      rw [drop_append_right h1, hr, Nat.succ_mul, Nat.add_sub_cancel]
      exact ih (fun s hs => hlen s (List.Mem.tail _ hs)) hj

private lemma split_rows_len {L : ℕ} {f : List ℕ → List ℕ} {texts : List (List ℕ)}
    (hf : ∀ s, (f s).length = L) : ∀ r ∈ texts.map f, r.length = L := by
  intro r hr; rcases List.mem_map.mp hr with ⟨s, _, rfl⟩; exact hf s

private lemma splitTargetRow_getElem? {L pad eos j : ℕ} {seq : List ℕ} (hj : j < L) :
    (splitTargetRow L pad eos seq)[j]? =
      some (if j + 1 < seq.length then seq[j + 1]?.getD 0
            else if j + 1 = seq.length then eos else pad) := by
  have hlen : j < (splitTargetRow L pad eos seq).length := by
    simp only [splitTargetRow, List.length_map, List.length_range]; exact hj
  rw [List.getElem?_eq_getElem hlen]
  simp only [splitTargetRow, List.getElem_map, List.getElem_range]

private lemma splitInputRow_take {L pad : ℕ} {seq : List ℕ} (hL : seq.length - 1 ≤ L) :
    (splitInputRow L pad seq).take (seq.length - 1) = seq.dropLast := by
  rw [← take_length_sub_one]
  refine List.ext_getElem ?_ fun j _ hj2 => ?_
  · simp only [splitInputRow, List.length_take, List.length_map, List.length_range]; omega
  · have hj : j < seq.length - 1 := by simp only [List.length_take] at hj2; omega
    have hjS : j < seq.length := by omega
    simp only [splitInputRow, List.getElem_take, List.getElem_map, List.getElem_range,
      if_pos hj, List.getElem?_eq_getElem hjS, Option.getD_some]

private lemma splitTargetRow_take {L pad eos : ℕ} {seq : List ℕ} (hL : seq.length - 1 ≤ L) :
    (splitTargetRow L pad eos seq).take (seq.length - 1) = seq.tail := by
  rw [← drop_one_eq_tail]
  refine List.ext_getElem ?_ fun j _ hj2 => ?_
  · simp only [splitTargetRow, List.length_take, List.length_map, List.length_range,
      List.length_drop]; omega
  · have hj : j + 1 < seq.length := by simp only [List.length_drop] at hj2; omega
    simp only [splitTargetRow, List.getElem_take, List.getElem_map, List.getElem_range,
      List.getElem_drop, if_pos hj, List.getElem?_eq_getElem hj, Option.getD_some,
      Nat.add_comm 1 j]

private lemma fromSequences_short (texts : List (List ℕ)) (pad eos : ℕ) (hM : maxLen texts ≤ 1) :
    LmBatch.fromSequences texts pad eos = mkEmpty texts.length := by
  unfold LmBatch.fromSequences; dsimp only; rw [if_pos hM]
private lemma fromSequences_shared (texts : List (List ℕ)) (pad eos : ℕ)
    (hM : ¬ maxLen texts ≤ 1) (hunif : texts.all (fun s => s.length == maxLen texts) = true) :
    LmBatch.fromSequences texts pad eos = mkShared texts (maxLen texts - 1) := by
  unfold LmBatch.fromSequences; dsimp only; rw [if_neg hM, if_pos hunif]
private lemma fromSequences_split (texts : List (List ℕ)) (pad eos : ℕ)
    (hM : ¬ maxLen texts ≤ 1) (hsplit : texts.all (fun s => s.length == maxLen texts) = false) :
    LmBatch.fromSequences texts pad eos =
      mkSplit texts (maxLen texts - 1) pad eos (texts.map (fun s => s.length - 1)) := by
  unfold LmBatch.fromSequences; dsimp only; rw [if_neg hM, hsplit]
  exact if_neg Bool.false_ne_true

private lemma mkShared_slices {texts : List (List ℕ)} {M i : ℕ}
    (hM : ¬ M ≤ 1) (hlen : ∀ s ∈ texts, s.length = M) (hi : i < texts.length) :
    (mkShared texts (M - 1)).getInput i = some texts[i].dropLast ∧
      (mkShared texts (M - 1)).getTarget i = some texts[i].tail := by
  have hLM : M - 1 + 1 = M := by omega
  have hsi : texts[i].length = M := hlen texts[i] (List.getElem_mem hi)
  refine ⟨?_, ?_⟩
  · simp only [mkShared, LmBatch.getInput, if_neg (Nat.not_le.mpr hi),
      if_pos (Nat.succ_pos (M - 1))]
    congr 1
    have htake : (texts.flatten.drop (i * M)).take (M - 1) =
        ((texts.flatten.drop (i * M)).take M).take (M - 1) := by
      rw [List.take_take]; congr 1; omega
    rw [hLM, htake, drop_take_flatten hlen hi, ← take_length_sub_one, hsi]
  · simp only [mkShared, LmBatch.getTarget, if_neg (Nat.not_le.mpr hi),
      if_pos (Nat.succ_pos (M - 1))]
    congr 1; rw [drop_succ_eq, drop_one_take, hLM, drop_take_flatten hlen hi, drop_one_eq_tail]

private lemma mkSplit_slices {texts : List (List ℕ)} {L pad eos i : ℕ} {vLens : List ℕ}
    (hi : i < texts.length) :
    (mkSplit texts L pad eos vLens).getInput i = some (splitInputRow L pad texts[i]) ∧
      (mkSplit texts L pad eos vLens).getTarget i = some (splitTargetRow L pad eos texts[i]) := by
  have hinLen := split_rows_len (L := L) (texts := texts) (f := splitInputRow L pad) fun _ => by
    simp [splitInputRow]
  have htgtLen := split_rows_len (L := L) (texts := texts) (f := splitTargetRow L pad eos)
    fun _ => by simp [splitTargetRow]
  have hflat : (texts.map (splitInputRow L pad)).flatten.length = texts.length * L := by
    rw [length_flatten_uniform hinLen, List.length_map]
  have hle : i * L + L ≤ (texts.map (splitInputRow L pad)).flatten.length := by
    rw [hflat, ← Nat.succ_mul]; exact Nat.mul_le_mul_right L hi
  refine ⟨?_, ?_⟩
  · simp only [mkSplit, LmBatch.getInput, if_neg (Nat.not_le.mpr hi), if_neg (Nat.lt_irrefl 0)]
    congr 1
    rw [List.drop_append, take_append_left (by rw [List.length_drop]; omega),
      drop_take_flatten hinLen (by simp [hi]), List.getElem_map]
  · simp only [mkSplit, LmBatch.getTarget, if_neg (Nat.not_le.mpr hi), if_neg (Nat.lt_irrefl 0)]
    congr 1
    rw [drop_append_right (by rw [hflat]; exact Nat.le_add_right _ _), hflat,
      Nat.add_sub_cancel_left, drop_take_flatten htgtLen (by simp [hi]), List.getElem_map]

private lemma fromSequences_validLen (texts : List (List ℕ)) (pad eos i : ℕ) :
    (LmBatch.fromSequences texts pad eos).validLen i = (texts[i]?).map (fun s => s.length - 1) := by
  by_cases hM : maxLen texts ≤ 1
  · rw [fromSequences_short _ _ _ hM]; simp only [mkEmpty, LmBatch.validLen]
    exact replicate_eq_map_getElem? fun hi => by have := le_maxLen (List.getElem_mem hi); omega
  · cases hunif : texts.all (fun s => s.length == maxLen texts) with
    | true =>
      rw [fromSequences_shared _ _ _ hM hunif]; simp only [mkShared, LmBatch.validLen]
      exact replicate_eq_map_getElem? fun hi => by
        rw [all_len_eq hunif texts[i] (List.getElem_mem hi)]
    | false =>
      rw [fromSequences_split _ _ _ hM hunif]
      simp only [mkSplit, LmBatch.validLen, List.getElem?_map]

/-- For every list of texts (empty list, empty texts, one-token texts included), every `pad` and
    `eos`, and every `i`, `TransformerTrainer::compute_batch_gradients`
    (`crates/aprender-train/src/train/transformer_trainer/trainer.rs`) on `LMBatch::from_sequences`
    (`crates/aprender-train/src/train/transformer_trainer/batch.rs`) skips items of length `≤ 1`
    and otherwise takes `(texts[i].dropLast, texts[i].tail)`. Neither `pad` nor `eos` is counted. -/
theorem trainer_takes_exact_shift (texts : List (List ℕ)) (pad eos i : ℕ) :
    trainerItem (LmBatch.fromSequences texts pad eos) i =
      (texts[i]?).bind fun s => if 1 < s.length then some (s.dropLast, s.tail) else none := by
  by_cases hi : i < texts.length
  · have hget : texts[i]? = some texts[i] := List.getElem?_eq_getElem hi
    have hval : (LmBatch.fromSequences texts pad eos).validLen i = some (texts[i].length - 1) := by
      rw [fromSequences_validLen, hget]; rfl
    rw [hget]; dsimp only [Option.bind]
    by_cases hlen : 1 < texts[i].length
    · have hmax := le_maxLen (List.getElem_mem hi)
      have hM : ¬ maxLen texts ≤ 1 := by omega
      have hpos : texts[i].length - 1 > 0 := by omega
      have hL : texts[i].length - 1 ≤ maxLen texts - 1 := by omega
      cases hunif : texts.all (fun s => s.length == maxLen texts) with
      | true =>
        have hsh := mkShared_slices hM (all_len_eq hunif) hi
        unfold trainerItem; rw [hval, fromSequences_shared _ _ _ hM hunif, hsh.1, hsh.2]
        dsimp only; rw [if_pos hpos, if_pos hlen]
        have h1 : texts[i].dropLast.length ≤ texts[i].length - 1 := by
          rw [← take_length_sub_one, List.length_take]; omega
        have h2 : texts[i].tail.length ≤ texts[i].length - 1 := by
          rw [← drop_one_eq_tail, List.length_drop]
        rw [List.take_of_length_le h1, List.take_of_length_le h2]
      | false =>
        have hsp := mkSplit_slices (L := maxLen texts - 1) (pad := pad) (eos := eos)
          (vLens := texts.map (fun s => s.length - 1)) hi
        unfold trainerItem; rw [hval, fromSequences_split _ _ _ hM hunif, hsp.1, hsp.2]
        dsimp only; rw [if_pos hpos, if_pos hlen, splitInputRow_take hL, splitTargetRow_take hL]
    · have h0 : ¬ texts[i].length - 1 > 0 := by omega
      unfold trainerItem; rw [hval, if_neg hlen]
      cases (LmBatch.fromSequences texts pad eos).getInput i <;>
        cases (LmBatch.fromSequences texts pad eos).getTarget i <;> simp [h0]
  · have hnone : texts[i]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hi)
    have hval : (LmBatch.fromSequences texts pad eos).validLen i = none := by
      rw [fromSequences_validLen, hnone]; rfl
    rw [hnone]; dsimp only [Option.bind]
    unfold trainerItem; rw [hval]

/-- In `LMBatch::from_sequences` (`crates/aprender-train/src/train/transformer_trainer/batch.rs`),
    a nonempty short text has `eos` at target index `length - 1` and `pad` at later indices
    `< maxLen - 1`; since `valid_len = length - 1`, that `eos` entry lies outside the slice taken
    by `TransformerTrainer::compute_batch_gradients` (`trainer.rs`). Hypotheses: `hi` in-range
    (else `none`); `hne` nonempty (empty rows are all `pad`); `hlt` shorter than longest (longest
    rows have no `eos`). -/
theorem split_short_target_eos_and_pad (texts : List (List ℕ)) (pad eos i : ℕ)
    (hi : i < texts.length) (hne : 0 < texts[i].length)
    (hlt : texts[i].length < maxLen texts) :
    ((LmBatch.fromSequences texts pad eos).getTarget i).bind (·[texts[i].length - 1]?) =
        some eos ∧
      (∀ j, texts[i].length ≤ j → j < maxLen texts - 1 →
        ((LmBatch.fromSequences texts pad eos).getTarget i).bind (·[j]?) = some pad) ∧
      (LmBatch.fromSequences texts pad eos).validLen i = some (texts[i].length - 1) ∧
      (((LmBatch.fromSequences texts pad eos).getTarget i).map
        (·.take (texts[i].length - 1))).bind (·[texts[i].length - 1]?) = none := by
  let b := LmBatch.fromSequences texts pad eos
  let k := texts[i].length
  change (b.getTarget i).bind (·[k - 1]?) = some eos ∧
    (∀ j, k ≤ j → j < maxLen texts - 1 → (b.getTarget i).bind (·[j]?) = some pad) ∧
    b.validLen i = some (k - 1) ∧
    ((b.getTarget i).map (·.take (k - 1))).bind (·[k - 1]?) = none
  have hM : ¬ maxLen texts ≤ 1 := by omega
  have hsplit : texts.all (fun s => s.length == maxLen texts) = false := by
    cases h : texts.all (fun s => s.length == maxLen texts) with
    | false => rfl
    | true => have := all_len_eq h texts[i] (List.getElem_mem hi); omega
  have htgt : b.getTarget i = some (splitTargetRow (maxLen texts - 1) pad eos texts[i]) := by
    dsimp only [b]; rw [fromSequences_split _ _ _ hM hsplit]; exact (mkSplit_slices hi).2
  have hval : b.validLen i = some (k - 1) := by
    dsimp only [b]; rw [fromSequences_validLen, List.getElem?_eq_getElem hi]; rfl
  refine ⟨?_, ?_, hval, ?_⟩
  · rw [htgt]; dsimp only [Option.bind]
    rw [splitTargetRow_getElem? (by omega),
      if_neg (by omega : ¬ (k - 1 + 1 < k)), if_pos (by omega : k - 1 + 1 = k)]
  · intro j hkj hjL; rw [htgt]; dsimp only [Option.bind]
    rw [splitTargetRow_getElem? hjL,
      if_neg (by omega : ¬ (j + 1 < k)), if_neg (by omega : ¬ (j + 1 = k))]
  · rw [htgt]; dsimp only [Option.map, Option.bind]
    apply List.getElem?_eq_none; rw [List.length_take]; omega

example :
    let b := LmBatch.fromSequences [[10, 11], [10, 11, 12, 13]] 0 99
    (b.getTarget 0).bind (·[1]?) = some 99 ∧
      (∀ j, 2 ≤ j → j < 3 → (b.getTarget 0).bind (·[j]?) = some 0) ∧
      b.validLen 0 = some 1 ∧ ((b.getTarget 0).map (·.take 1)).bind (·[1]?) = none :=
  split_short_target_eos_and_pad [[10, 11], [10, 11, 12, 13]] 0 99 0
    (by decide) (by decide) (by decide)

/-- In `LMBatch::from_sequences` (`crates/aprender-train/src/train/transformer_trainer/batch.rs`),
    any longest text has target row `texts[i].tail`, with no `eos` or `pad` entry. Hypotheses:
    `hi` in-range (else `none`); `hmax` longest (shorter rows get `eos`/`pad`). -/
theorem longest_target_no_eos (texts : List (List ℕ)) (pad eos i : ℕ)
    (hi : i < texts.length) (hmax : texts[i].length = maxLen texts) :
    (LmBatch.fromSequences texts pad eos).getTarget i = some texts[i].tail := by
  by_cases hM : maxLen texts ≤ 1
  · have htail : texts[i].tail = [] := by
      rw [← drop_one_eq_tail]; exact List.drop_eq_nil_of_le (by omega)
    rw [fromSequences_short texts pad eos hM]
    simp only [mkEmpty, LmBatch.getTarget, if_neg (Nat.not_le.mpr hi), if_neg (Nat.lt_irrefl 0),
      htail, List.take_zero]
  · cases hunif : texts.all (fun s => s.length == maxLen texts) with
    | true =>
      rw [fromSequences_shared _ _ _ hM hunif]; exact (mkShared_slices hM (all_len_eq hunif) hi).2
    | false =>
      rw [fromSequences_split _ _ _ hM hunif, (mkSplit_slices hi).2]; congr 1
      have hlen : (splitTargetRow (maxLen texts - 1) pad eos texts[i]).length ≤
          texts[i].length - 1 := by
        simp only [splitTargetRow, List.length_map, List.length_range]; omega
      rw [← List.take_of_length_le hlen]; exact splitTargetRow_take (by omega)

example : (LmBatch.fromSequences [[10, 11], [10, 11, 12]] 0 99).getTarget 1 = some [11, 12] :=
  longest_target_no_eos [[10, 11], [10, 11, 12]] 0 99 1 (by decide) (by decide)

/-- `tokenizer_special_ids` (`crates/aprender-train/src/config/train/loader/data.rs`) passed to
    `LMBatch::from_sequences` (`crates/aprender-train/src/train/transformer_trainer/batch.rs`)
    puts EOS `e` (or `pad` when unknown) at target index `length - 1` of any nonempty short text,
    while the old `(0, 2)` loader (`create_lm_batches_from_sequences`) put `2`. Hypotheses:
    `hi`, `hne`, `hlt` select a nonempty short text (else there is no EOS entry). -/
theorem tokenizer_special_ids_target_eos (texts : List (List ℕ)) (pad e i : ℕ)
    (hi : i < texts.length) (hne : 0 < texts[i].length)
    (hlt : texts[i].length < maxLen texts) :
    ((LmBatch.fromSequences texts (tokenizerSpecialIds pad (some e)).1
        (tokenizerSpecialIds pad (some e)).2).getTarget i).bind (·[texts[i].length - 1]?) =
        some e ∧
      ((LmBatch.fromSequences texts (tokenizerSpecialIds pad none).1
        (tokenizerSpecialIds pad none).2).getTarget i).bind (·[texts[i].length - 1]?) =
        some pad ∧
      ((LmBatch.fromSequences texts oldLoaderSpecialIds.1
        oldLoaderSpecialIds.2).getTarget i).bind (·[texts[i].length - 1]?) = some 2 :=
  ⟨(split_short_target_eos_and_pad texts pad e i hi hne hlt).1,
   (split_short_target_eos_and_pad texts pad pad i hi hne hlt).1,
   (split_short_target_eos_and_pad texts 0 2 i hi hne hlt).1⟩

example :
    let t : List (List ℕ) := [[10, 11], [10, 11, 12]]
    let sp := tokenizerSpecialIds 0 (some 7)
    let spN := tokenizerSpecialIds 0 none
    let oldSp := oldLoaderSpecialIds
    ((LmBatch.fromSequences t sp.1 sp.2).getTarget 0).bind (·[1]?) = some 7 ∧
      ((LmBatch.fromSequences t spN.1 spN.2).getTarget 0).bind (·[1]?) = some 0 ∧
      ((LmBatch.fromSequences t oldSp.1 oldSp.2).getTarget 0).bind (·[1]?) = some 2 :=
  tokenizer_special_ids_target_eos [[10, 11], [10, 11, 12]] 0 7 0
    (by decide) (by decide) (by decide)

/-- Concrete mismatch for `e = 7` on `[[10, 11], [10, 11, 12]]`: `tokenizer_special_ids`
    (`crates/aprender-train/src/config/train/loader/data.rs`) gives `7` at target index `1` of
    item `0` (`LMBatch::from_sequences`, `batch.rs`), while `create_lm_batches_from_sequences`
    gave `2 ≠ 7`. -/
theorem old_loader_eos_wrong_at_7 :
    ((LmBatch.fromSequences [[10, 11], [10, 11, 12]]
        (tokenizerSpecialIds 0 (some 7)).1 (tokenizerSpecialIds 0 (some 7)).2).getTarget 0).bind
        (·[1]?) = some 7 ∧
      ((LmBatch.fromSequences [[10, 11], [10, 11, 12]]
        oldLoaderSpecialIds.1 oldLoaderSpecialIds.2).getTarget 0).bind (·[1]?) = some 2 ∧
      ((LmBatch.fromSequences [[10, 11], [10, 11, 12]]
        oldLoaderSpecialIds.1 oldLoaderSpecialIds.2).getTarget 0).bind (·[1]?) ≠
        ((LmBatch.fromSequences [[10, 11], [10, 11, 12]]
          (tokenizerSpecialIds 0 (some 7)).1 (tokenizerSpecialIds 0 (some 7)).2).getTarget 0).bind
          (·[1]?) := by
  let t : List (List ℕ) := [[10, 11], [10, 11, 12]]
  let sp := tokenizerSpecialIds 0 (some 7)
  let oldSp := oldLoaderSpecialIds
  change ((LmBatch.fromSequences t sp.1 sp.2).getTarget 0).bind (·[1]?) = some 7 ∧
    ((LmBatch.fromSequences t oldSp.1 oldSp.2).getTarget 0).bind (·[1]?) = some 2 ∧
    ((LmBatch.fromSequences t oldSp.1 oldSp.2).getTarget 0).bind (·[1]?) ≠
      ((LmBatch.fromSequences t sp.1 sp.2).getTarget 0).bind (·[1]?)
  have h := tokenizer_special_ids_target_eos [[10, 11], [10, 11, 12]] 0 7 0
    (by decide) (by decide) (by decide)
  have h1 : ((LmBatch.fromSequences t sp.1 sp.2).getTarget 0).bind (·[1]?) = some 7 := h.1
  have h2 : ((LmBatch.fromSequences t oldSp.1 oldSp.2).getTarget 0).bind (·[1]?) = some 2 := h.2.2
  refine ⟨h1, h2, ?_⟩; rw [h2, h1]; decide

/-- For equal-length texts of length `M ≥ 2`, repaired `LMBatch::from_sequences` matches old
    `LMBatch::from_sequences` (`crates/aprender-train/src/train/transformer_trainer/batch.rs`) on
    all inputs and targets and marks all `M - 1` positions valid (`LMBatch::valid_len`; f32 bit
    equality in the loss is tested, not proved). Hypotheses: `hM : 2 ≤ M` excludes short batches
    where old code mis-sliced (`old_batch_one_token_wrong`); `hunif` excludes mixed lengths where
    old code counted filler. -/
theorem uniform_ge_two_eq_old (texts : List (List ℕ)) (M pad eos : ℕ)
    (hM : 2 ≤ M) (hunif : ∀ s ∈ texts, s.length = M) :
    (∀ i, (LmBatch.fromSequences texts pad eos).getInput i =
        (LmBatch.oldFromSequences texts pad eos).getInput i) ∧
      (∀ i, (LmBatch.fromSequences texts pad eos).getTarget i =
        (LmBatch.oldFromSequences texts pad eos).getTarget i) ∧
      (∀ i, i < texts.length →
        (LmBatch.fromSequences texts pad eos).validLen i = some (M - 1)) := by
  let bNew := LmBatch.fromSequences texts pad eos
  let bOld := LmBatch.oldFromSequences texts pad eos
  change (∀ i, bNew.getInput i = bOld.getInput i) ∧
    (∀ i, bNew.getTarget i = bOld.getTarget i) ∧
    (∀ i, i < texts.length → bNew.validLen i = some (M - 1))
  have hb : bNew = bOld := by
    dsimp only [bNew, bOld]
    cases texts with
    | nil => rfl
    | cons a rest =>
      have hmax : maxLen (a :: rest) = M := maxLen_eq_of_all_eq (List.cons_ne_nil _ _) hunif
      have hall : (a :: rest).all (fun s => s.length == maxLen (a :: rest)) = true :=
        List.all_eq_true.mpr fun s hs => beq_iff_eq.mpr (by rw [hmax]; exact hunif s hs)
      have hnotle : ¬ maxLen (a :: rest) ≤ 1 := by omega
      have hL : max (M - 1) 1 = M - 1 := by omega
      rw [fromSequences_shared _ _ _ hnotle hall]
      unfold LmBatch.oldFromSequences; dsimp only [List.isEmpty]
      rw [if_neg Bool.false_ne_true, if_pos hall, hmax, hL]
  refine ⟨fun _ => by rw [hb], fun _ => by rw [hb], fun i hi => ?_⟩
  dsimp only [bNew]; rw [fromSequences_validLen, List.getElem?_eq_getElem hi]
  dsimp only [Option.map]; rw [hunif texts[i] (List.getElem_mem hi)]

example :
    let bNew := LmBatch.fromSequences [[1, 2, 3], [4, 5, 6]] 0 2
    let bOld := LmBatch.oldFromSequences [[1, 2, 3], [4, 5, 6]] 0 2
    (∀ i, bNew.getInput i = bOld.getInput i) ∧ (∀ i, bNew.getTarget i = bOld.getTarget i) ∧
      (∀ i, i < 2 → bNew.validLen i = some 2) :=
  uniform_ge_two_eq_old [[1, 2, 3], [4, 5, 6]] 3 0 2 (by decide) fun _ hs => by
    cases hs with | head => rfl | tail _ hs => cases hs with | head => rfl | tail _ hs => cases hs

/-- On one-token texts `[[5], [7]]`, old `LMBatch::from_sequences`
    (`crates/aprender-train/src/train/transformer_trainer/batch.rs`) sets `seq_len = 1` and
    `stride = 2` on `[5, 7]`, so `get_target 0` reads `[7]` (the other text's token); repaired
    `LMBatch::from_sequences` gives empty slices and `valid_len = 0`, so
    `TransformerTrainer::compute_batch_gradients` (`trainer.rs`) takes nothing. -/
theorem old_batch_one_token_wrong (pad eos : ℕ) :
    (LmBatch.oldFromSequences [[5], [7]] pad eos).getTarget 0 = some [7] ∧
      (LmBatch.fromSequences [[5], [7]] pad eos).getTarget 0 = some [] ∧
      (LmBatch.oldFromSequences [[5], [7]] pad eos).getTarget 0 ≠
        (LmBatch.fromSequences [[5], [7]] pad eos).getTarget 0 ∧
      trainerItem (LmBatch.fromSequences [[5], [7]] pad eos) 0 = none ∧
      trainerItem (LmBatch.fromSequences [[5], [7]] pad eos) 1 = none := by
  have h1 : (LmBatch.oldFromSequences [[5], [7]] pad eos).getTarget 0 = some [7] := rfl
  have h2 : (LmBatch.fromSequences [[5], [7]] pad eos).getTarget 0 = some [] := rfl
  refine ⟨h1, h2, ?_, rfl, rfl⟩; rw [h1, h2]; decide

end ProvableContracts.Autograd
