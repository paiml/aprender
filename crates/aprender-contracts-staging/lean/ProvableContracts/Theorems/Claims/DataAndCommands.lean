import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Perm.Subperm

/-!
# Splitting a data set, exit codes, merging models

Three promises of the `apr` command, about whole numbers and lists only, so nothing is rounded here.

1. `apr data split` (`DatasetSplit::stratified`, `crates/aprender-data/src/split.rs`) uses no row
   twice and loses exactly the rows whose label is empty. `DatasetSplit::from_ratios` loses none.
2. `CliError::exit_code_value` (`crates/apr-cli/src/error.rs`) is never 0, and two kinds of error
   share a code only when they are the same failure.
3. `apr merge` (`apr_merge`, `crates/aprender-core/src/format/converter/ties_merge.rs`) gives
   exactly the tensors of every input model. `weighted_average_merge` (`crates/aprender-train/src/
   merge/ensemble/weighted.rs`) gives those of the first model only.

The definitions are written by hand after the Rust code. That the code follows them is tested.
-/

namespace ProvableContracts.Claims

/-! ## 1. Splitting rows -/

/-- The next random number in `shuffle_indices`: `wrapping_mul`, then `wrapping_add(1)`. -/
def shuffleRng (rng : UInt64) : UInt64 := rng * 6364136223846793005 + 1

/-- The loop `for i in (1..len).rev()` of `shuffle_indices`, entered with `len - 1`: position `i`
is swapped with `j = rng % (i + 1)`. Both are below `len`, so Rust's `swap` does not panic. -/
def shuffleLoop : ℕ → UInt64 → Array ℕ → Array ℕ
  | 0, _, a => a
  | i + 1, rng, a =>
    shuffleLoop i (shuffleRng rng) (a.swapIfInBounds (i + 1) ((shuffleRng rng).toNat % (i + 2)))

/-- `shuffle_indices(indices, seed)` on a machine with 64-bit `usize`. -/
def shuffleRows (seed : UInt64) (rows : List ℕ) : List ℕ :=
  (shuffleLoop (rows.length - 1) seed rows.toArray).toList

/-- `groups.entry(key).or_default().push(row)`. -/
def pushRow (key : Int64) (row : ℕ) : List (Int64 × List ℕ) → List (Int64 × List ℕ)
  | [] => [(key, [row])]
  | (k, rows) :: gs => if k = key then (k, rows ++ [row]) :: gs else (k, rows) :: pushRow key row gs

/-- `collect_groups`: every row is pushed into the group of its label. A row with an empty label
(`none`, a null in the column) is skipped: that is where rows get lost. -/
def collectGroups (labels : List (Option Int64)) : List (Int64 × List ℕ) :=
  labels.zipIdx.foldl (fun gs e => match e.1 with
    | some key => pushRow key e.2 gs
    | none => gs) []

/-- The row numbers of the three parts. An empty `val` is what Rust returns as `None`. -/
structure SplitRows where
  train : List ℕ
  test : List ℕ
  val : List ℕ
deriving DecidableEq, Repr

/-- All rows of the three parts, one after the other. -/
def SplitRows.all (p : SplitRows) : List ℕ := p.train ++ p.test ++ p.val

/-- Each part has the same rows in both, in any order. -/
def SplitRows.SameRows (p q : SplitRows) : Prop :=
  p.train.Perm q.train ∧ p.test.Perm q.test ∧ p.val.Perm q.val

/-- `group_train`: the rounded number, at least 1, at most the group. `trainOf n` stands for
`((n as f64) * train_ratio).round() as usize`; the theorems hold for every such function, so for
every ratio and every rounding, NaN and infinity included. -/
def groupTrain (trainOf : ℕ → ℕ) (n : ℕ) : ℕ := min (max (trainOf n) 1) n

/-- `group_test` with a validation part: the rounded number, at most what is left. -/
def groupTest (trainOf testOf : ℕ → ℕ) (n : ℕ) : ℕ := min (testOf n) (n - groupTrain trainOf n)

/-- The three slices taken from one shuffled group. -/
def splitGroup (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (rows : List ℕ) : SplitRows :=
  let a := groupTrain trainOf rows.length
  let b := groupTest trainOf testOf rows.length
  if hasVal then ⟨rows.take a, (rows.drop a).take b, rows.drop (a + b)⟩
  else ⟨rows.take a, rows.drop a, []⟩

/-- One group, shuffled with `base_seed.wrapping_add(label as u64)` when a seed is given. -/
def shuffleGroup (seed : Option UInt64) (g : Int64 × List ℕ) : List ℕ :=
  match seed with
  | some s => shuffleRows (s + g.1.toUInt64) g.2
  | none => g.2

/-- `take_indices`: a row number goes through `as u32`. -/
def takeIndices (rows : List ℕ) : List ℕ := rows.map (· % 2 ^ 32)

/-- `DatasetSplit::stratified` after its checks, for the groups `gs` in the order in which the
`HashMap` gives them. -/
def stratifiedRows (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64)
    (gs : List (Int64 × List ℕ)) : SplitRows :=
  let p := gs.foldl (fun p g =>
    let c := splitGroup trainOf testOf hasVal (shuffleGroup seed g)
    ⟨p.train ++ c.train, p.test ++ c.test, p.val ++ c.val⟩) (⟨[], [], []⟩ : SplitRows)
  ⟨takeIndices p.train, takeIndices p.test, takeIndices p.val⟩

/-- `DatasetSplit::from_ratios` after its checks, for `n` rows. -/
def ratioRows (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64) (n : ℕ) :
    SplitRows :=
  let rows := match seed with
    | some s => takeIndices (shuffleRows s (List.range n))
    | none => List.range n
  let rest := rows.drop (max (trainOf n) 1)
  if hasVal then ⟨rows.take (max (trainOf n) 1), rest.take (max (testOf n) 1),
    rest.drop (max (testOf n) 1)⟩
  else ⟨rows.take (max (trainOf n) 1), rest, []⟩

private lemma shuffleLoop_perm (i : ℕ) (rng : UInt64) (a : Array ℕ) :
    (shuffleLoop i rng a).toList.Perm a.toList := by
  induction i generalizing rng a with
  | zero => exact .refl _
  | succ i ih =>
    refine (ih _ _).trans ?_
    unfold Array.swapIfInBounds
    split
    · split
      · exact Array.perm_iff_toList_perm.mp (Array.swap_perm _ _)
      · exact .refl _
    · exact .refl _

private lemma shuffleRows_perm (seed : UInt64) (rows : List ℕ) :
    (shuffleRows seed rows).Perm rows := shuffleLoop_perm _ _ _

private lemma pushRow_perm (key : Int64) (row : ℕ) (gs : List (Int64 × List ℕ)) :
    ((pushRow key row gs).flatMap Prod.snd).Perm (row :: gs.flatMap Prod.snd) := by
  induction gs with
  | nil => simp [pushRow]
  | cons g gs ih =>
    unfold pushRow
    split
    · simp [List.perm_middle]
    · simpa using (ih.append_left g.2).trans List.perm_middle

/-- The rows that have a label, in order. -/
private def labelled (es : List (Option Int64 × ℕ)) : List ℕ :=
  (es.filter (·.1.isSome)).map Prod.snd

private lemma collect_perm (es : List (Option Int64 × ℕ)) (gs : List (Int64 × List ℕ)) :
    ((es.foldl (fun gs e => match e.1 with
      | some key => pushRow key e.2 gs
      | none => gs) gs).flatMap Prod.snd).Perm (labelled es ++ gs.flatMap Prod.snd) := by
  induction es generalizing gs with
  | nil => simp [labelled]
  | cons e es ih =>
    obtain ⟨_ | key, row⟩ := e
    · simpa [labelled] using ih gs
    · refine (ih _).trans (((pushRow_perm key row gs).append_left _).trans ?_)
      simp [labelled, List.perm_middle]

private lemma splitGroup_perm (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (rows : List ℕ) :
    (splitGroup trainOf testOf hasVal rows).all.Perm rows := by
  unfold splitGroup SplitRows.all
  cases hasVal
  · simp
  · simp [← List.drop_drop]

private lemma shuffleGroup_perm (seed : Option UInt64) (g : Int64 × List ℕ) :
    (shuffleGroup seed g).Perm g.2 := by
  cases seed
  · exact .refl _
  · exact shuffleRows_perm _ _

private lemma append_parts (a b c x y z : List ℕ) :
    ((a ++ x) ++ (b ++ y) ++ (c ++ z)).Perm ((a ++ b ++ c) ++ (x ++ y ++ z)) := by
  rw [List.perm_iff_count]
  intro r
  simp only [List.count_append]
  omega

private lemma stratified_perm (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64)
    (gs : List (Int64 × List ℕ)) (p : SplitRows) :
    (gs.foldl (fun p g =>
      let c := splitGroup trainOf testOf hasVal (shuffleGroup seed g)
      (⟨p.train ++ c.train, p.test ++ c.test, p.val ++ c.val⟩ : SplitRows)) p).all.Perm
      (p.all ++ gs.flatMap Prod.snd) := by
  induction gs generalizing p with
  | nil => simp
  | cons g gs ih =>
    refine (ih _).trans ?_
    rw [List.flatMap_cons, ← List.append_assoc]
    refine List.Perm.append_right _ ((append_parts _ _ _ _ _ _).trans ?_)
    exact ((splitGroup_perm _ _ _ _).trans (shuffleGroup_perm seed g)).append_left _

private lemma takeIndices_eq (rows : List ℕ) (h : ∀ r ∈ rows, r < 2 ^ 32) :
    takeIndices rows = rows :=
  (List.map_congr_left fun r hr => Nat.mod_eq_of_lt (h r hr)).trans (List.map_id' rows)

private lemma labelled_mem (labels : List (Option Int64)) (i : ℕ) :
    i ∈ labelled labels.zipIdx ↔ ∃ key, labels[i]? = some (some key) := by
  simp [labelled, List.mem_zipIdx_iff_getElem?, Option.isSome_iff_exists]

private lemma labelled_nodup (labels : List (Option Int64)) : (labelled labels.zipIdx).Nodup := by
  have h : (labelled labels.zipIdx).Sublist (labels.zipIdx.map Prod.snd) :=
    List.filter_sublist.map _
  exact h.nodup (by rw [List.zipIdx_map_snd]; exact List.nodup_range')

private lemma labelled_length (labels : List (Option Int64)) (k : ℕ) :
    (labelled (labels.zipIdx k)).length + labels.count none = labels.length := by
  induction labels generalizing k with
  | nil => simp [labelled]
  | cons l ls ih =>
    have h := ih (k + 1)
    simp only [labelled, List.length_map] at h
    cases l <;> simp [labelled] <;> omega

private lemma stratified_labelled (labels : List (Option Int64)) (gs : List (Int64 × List ℕ))
    (hgs : gs.Perm (collectGroups labels)) (h32 : labels.length ≤ 2 ^ 32)
    (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64) :
    (stratifiedRows trainOf testOf hasVal seed gs).all.Perm (labelled labels.zipIdx) := by
  have h := stratified_perm trainOf testOf hasVal seed gs ⟨[], [], []⟩
  have hc := (hgs.flatMap_right Prod.snd).trans (collect_perm labels.zipIdx [])
  have h' := h.trans ((List.Perm.refl _).trans (by simpa [SplitRows.all] using hc))
  have hb := takeIndices_eq _ (fun r hr => ?_ : ∀ r ∈ labelled labels.zipIdx, r < 2 ^ 32)
  · have := (h'.map (· % 2 ^ 32)).trans (.of_eq hb)
    simpa [stratifiedRows, SplitRows.all, takeIndices] using this
  · obtain ⟨key, hk⟩ := (labelled_mem labels r).mp hr
    exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hk).1 h32

/-- **A stratified split uses every row with a label exactly once, and loses exactly the rows
without one** (claims 42 and 89). For every label column, every order `gs` of the groups in the
`HashMap`, every ratio and rounding (`trainOf`, `testOf`), with or without validation part, with or
without seed: no row number stands twice in train, test and validation together; a row is in one of
them exactly when its label is not empty; and the rows used plus the empty labels are all rows.
The rows `p` are those of the parts.
`h32`: `take_indices` narrows row numbers to 32 bits, see `takeIndices_reads_row_twice`. -/
theorem split_uses_labelled_rows_once (labels : List (Option Int64))
    (gs : List (Int64 × List ℕ)) (hgs : gs.Perm (collectGroups labels))
    (h32 : labels.length ≤ 2 ^ 32) (trainOf testOf : ℕ → ℕ) (hasVal : Bool)
    (seed : Option UInt64) (p : SplitRows) (hp : p = stratifiedRows trainOf testOf hasVal seed gs) :
    p.all.Nodup ∧ (∀ i, i ∈ p.all ↔ ∃ key, labels[i]? = some (some key)) ∧
      p.all.length + labels.count none = labels.length := by
  subst hp
  have h := stratified_labelled labels gs hgs h32 trainOf testOf hasVal seed
  refine ⟨h.nodup_iff.mpr (labelled_nodup labels), fun i => ?_, ?_⟩
  · rw [h.mem_iff, labelled_mem]
  · rw [h.length_eq]; exact labelled_length labels 0

/-- **When no label is empty, no row is lost**: the three parts together are the rows
`0 .. n-1`, each once. -/
theorem split_uses_all_rows_once (labels : List (Option Int64)) (hlab : none ∉ labels)
    (gs : List (Int64 × List ℕ)) (hgs : gs.Perm (collectGroups labels))
    (h32 : labels.length ≤ 2 ^ 32) (trainOf testOf : ℕ → ℕ) (hasVal : Bool)
    (seed : Option UInt64) :
    (stratifiedRows trainOf testOf hasVal seed gs).all.Perm (List.range labels.length) := by
  obtain ⟨hn, hmem, hl⟩ :=
    split_uses_labelled_rows_once labels gs hgs h32 trainOf testOf hasVal seed _ rfl
  have hc := List.count_eq_zero_of_not_mem hlab
  refine (hn.subperm fun i hi => ?_).perm_of_length_le (by simp; omega)
  obtain ⟨key, hk⟩ := (hmem i).mp hi
  exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp hk).1

/-- **Empty labels do lose rows.** A file with the labels 0, 0, null, as measured with
`apr data split`: rows 0 and 1 come out, row 2 is in no part, and no error is raised. -/
theorem split_loses_row_with_empty_label :
    stratifiedRows (fun _ => 1) (fun _ => 1) true none (collectGroups [some 0, some 0, none]) =
      ⟨[0], [1], []⟩ := by decide

/-- A run of the real command: 20 rows with label `row % 4`, train 0.8, test 0.2, seed 42, groups
in the order 3, 1, 0, 2. `apr data split` wrote just these rows in this order. -/
example :
    let gs : List (Int64 × List ℕ) := [(3, [3, 7, 11, 15, 19]), (1, [1, 5, 9, 13, 17]),
      (0, [0, 4, 8, 12, 16]), (2, [2, 6, 10, 14, 18])]
    let labels := (List.range 20).map fun i => some (Int64.ofNat (i % 4))
    none ∉ labels ∧ gs.Perm (collectGroups labels) ∧
      stratifiedRows (fun _ => 4) (fun _ => 1) true (some 42) gs =
        ⟨[11, 19, 3, 15, 1, 17, 13, 5, 4, 16, 12, 0, 18, 2, 14, 10], [7, 9, 8, 6], []⟩ := by
  decide

private lemma stratified_parts (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64)
    (gs : List (Int64 × List ℕ)) (p : SplitRows) :
    let c := fun g => splitGroup trainOf testOf hasVal (shuffleGroup seed g)
    gs.foldl (fun p g => (⟨p.train ++ (c g).train, p.test ++ (c g).test, p.val ++ (c g).val⟩ :
      SplitRows)) p = ⟨p.train ++ gs.flatMap fun g => (c g).train,
        p.test ++ gs.flatMap fun g => (c g).test, p.val ++ gs.flatMap fun g => (c g).val⟩ := by
  induction gs generalizing p with
  | nil => simp
  | cons g gs ih => simp only [List.foldl_cons, List.flatMap_cons, ← List.append_assoc]; exact ih _

/-- **The same seed gives the same rows in each part**, in whatever orders `gs` and `gs'` two runs
walk over the groups of the `HashMap`. Only the rows are the same, not their order in the part:
see `split_row_order_not_fixed`. -/
theorem split_same_seed_same_rows (trainOf testOf : ℕ → ℕ) (hasVal : Bool) (seed : Option UInt64)
    (gs gs' : List (Int64 × List ℕ)) (h : gs.Perm gs') :
    (stratifiedRows trainOf testOf hasVal seed gs).SameRows
      (stratifiedRows trainOf testOf hasVal seed gs') := by
  unfold SplitRows.SameRows stratifiedRows takeIndices
  simp only [stratified_parts trainOf testOf hasVal seed, List.nil_append]
  exact ⟨(h.flatMap_right _).map _, (h.flatMap_right _).map _, (h.flatMap_right _).map _⟩

/-- **The order of the rows is not fixed by the seed**: the same two groups, walked over in the two
possible orders, give two different training files. Rust's `HashMap` changes this order from run
to run, and three runs of `apr data split --seed 42` did write three different files. -/
theorem split_row_order_not_fixed :
    let run := stratifiedRows (fun _ => 1) (fun _ => 1) true (some 42)
    (run [(0, [0, 2]), (1, [1, 3])]).train ≠ (run [(1, [1, 3]), (0, [0, 2])]).train := by
  decide

/-- **The slices of a group exist and training gets a row of every label**: with `n > 0` rows in
the group, `group_train` is at least 1 and `group_train + group_test` is at most `n`, so
`indices[a..a + b]` does not panic. -/
theorem split_slices_in_range (trainOf testOf : ℕ → ℕ) (n : ℕ) (hn : 0 < n) :
    1 ≤ groupTrain trainOf n ∧ groupTrain trainOf n + groupTest trainOf testOf n ≤ n := by
  unfold groupTest groupTrain
  omega

example : 1 ≤ groupTrain (fun _ => 0) 7 ∧
    groupTrain (fun _ => 0) 7 + groupTest (fun _ => 0) (fun _ => 9) 7 ≤ 7 :=
  split_slices_in_range _ _ 7 (by decide)

/-- **A split by ratios alone loses no row and uses none twice** (`DatasetSplit::from_ratios`): the
three parts together are the rows `0 .. n-1`, each once, for every ratio, rounding and seed.
The labels play no part here, so rows with an empty label stay. -/
theorem ratio_split_uses_all_rows_once (trainOf testOf : ℕ → ℕ) (hasVal : Bool)
    (seed : Option UInt64) (n : ℕ) (h32 : n ≤ 2 ^ 32) :
    (ratioRows trainOf testOf hasVal seed n).all.Perm (List.range n) := by
  have hr : (ratioRows trainOf testOf hasVal seed n).all = (match seed with
      | some s => takeIndices (shuffleRows s (List.range n))
      | none => List.range n) := by
    unfold ratioRows SplitRows.all
    cases hasVal <;> simp only [Bool.false_eq_true, if_true, if_false, List.append_assoc,
      List.append_nil, List.take_append_drop]
  rw [hr]
  cases seed with
  | none => exact .refl _
  | some s =>
    have hp := shuffleRows_perm s (List.range n)
    show (takeIndices (shuffleRows s (List.range n))).Perm _
    rw [takeIndices_eq _ fun r h =>
      Nat.lt_of_lt_of_le (List.mem_range.mp (hp.mem_iff.mp h)) h32]
    exact hp

example : (ratioRows (fun _ => 7) (fun _ => 2) true (some 42) 10).all.Perm (List.range 10) :=
  ratio_split_uses_all_rows_once _ _ _ _ 10 (by decide)

/-- **Past 2^32 rows the split is wrong**: row 2^32 is read as row 0, so with one row more than
the 32-bit limit row 0 is used twice (and the last row never). The code does not check this. -/
theorem takeIndices_reads_row_twice : ¬ (takeIndices (List.range (2 ^ 32 + 1))).Nodup := by
  intro h
  have := List.inj_on_of_nodup_map h (List.mem_range.mpr (by decide : 0 < 2 ^ 32 + 1))
    (List.mem_range.mpr (by decide : 2 ^ 32 < 2 ^ 32 + 1)) (by decide)
  exact absurd this (by decide)

/-! ## 2. Exit codes -/

/-- The kinds of `CliError`, in the order of the Rust enum. -/
inductive ErrorKind
  | fileNotFound | notAFile | invalidFormat | invalidInput | invalidModelFile
  | missingCompanionFile | io | validationFailed | aprender | modelLoadFailed | inferenceFailed
  | featureDisabled | networkError | httpNotFound | notImplemented | parityFailed
  | backendUnavailable | constraintRefused | refused
deriving DecidableEq, Repr

/-- `CliError::exit_code_value`. -/
def ErrorKind.exitCode : ErrorKind → UInt8
  | fileNotFound | notAFile | missingCompanionFile => 3
  | invalidFormat | invalidInput | invalidModelFile => 4
  | io => 7
  | validationFailed => 5
  | aprender => 1
  | modelLoadFailed => 6
  | inferenceFailed => 8
  | featureDisabled => 9
  | networkError => 10
  | httpNotFound => 11
  | notImplemented => 12
  | parityFailed => 13
  | backendUnavailable => 14
  | constraintRefused => 15
  | refused => 12

/-- What went wrong, seen by a user. Three groups of kinds are one failure each: a file that is
not there, input that cannot be read, and a request that this program does not do. -/
inductive Failure
  | fileMissing | inputUnreadable | notDone | other (kind : ErrorKind)
deriving DecidableEq, Repr

/-- The failure a kind of error belongs to. -/
def ErrorKind.failure : ErrorKind → Failure
  | fileNotFound | notAFile | missingCompanionFile => .fileMissing
  | invalidFormat | invalidInput | invalidModelFile => .inputUnreadable
  | notImplemented | refused => .notDone
  | kind => .other kind

/-- The last lines of `cli_main`: `Ok(())` ends with 0, an error with its code. -/
def processExit : Except ErrorKind Unit → UInt8
  | .ok _ => 0
  | .error kind => kind.exitCode

/-- **The command ends with 0 exactly when it succeeded** (claim 86): no kind of error is reported
to a script as success. -/
theorem exit_zero_iff_ok (r : Except ErrorKind Unit) : processExit r = 0 ↔ r = .ok () := by
  rcases r with kind | _
  · cases kind <;> simp [processExit, ErrorKind.exitCode]
  · simp [processExit]

/-- **The code tells which failure it was**: two kinds of error have the same exit code exactly
when they are the same failure. -/
theorem exitCode_eq_iff (a b : ErrorKind) : a.exitCode = b.exitCode ↔ a.failure = b.failure := by
  cases a <;> cases b <;> decide

/-- **A code is never taken for something else**: 2 is a command line that clap refuses, 101 a
panic, 128 and more a signal. Every error code is between 1 and 15 and is not 2. -/
theorem exitCode_range (kind : ErrorKind) :
    1 ≤ kind.exitCode ∧ kind.exitCode ≤ 15 ∧ kind.exitCode ≠ 2 := by
  cases kind <;> decide

/-- **The old claim "every kind has its own code" is false**: a missing file and a folder given
instead of a file both end with 3, an option that is not implemented and a refusal both with 12. -/
theorem exitCode_not_injective : ¬ Function.Injective ErrorKind.exitCode := by
  intro h
  exact absurd (@h .fileNotFound .notAFile rfl) (by decide)

/-! ## 3. Merging models -/

variable {V : Type*}

/-- One tensor of a model: the numbers and the shape. In `aprender-train` the shape is `[len]`. -/
structure MergeTensor (V : Type*) where
  data : List V
  shape : List ℕ
deriving DecidableEq, Repr

/-- A loaded model, a map from names to tensors, as the list of its entries in the order of the
walk. A map holds each name once; the theorems ask for that (`Nodup`). -/
abbrev TensorMap (V : Type*) := List (String × MergeTensor V)

/-- The names of a model. -/
def TensorMap.names (m : TensorMap V) : List String := m.map Prod.fst

/-- What must survive a merge: every tensor with its name and shape. -/
def TensorMap.tensors (m : TensorMap V) : List (String × List ℕ) := m.map fun e => (e.1, e.2.shape)

/-- `map.insert(name, tensor)`: replaces the entry of that name or adds one. -/
def mapInsert (name : String) (t : MergeTensor V) : TensorMap V → TensorMap V
  | [] => [(name, t)]
  | e :: m => if e.1 = name then (name, t) :: m else e :: mapInsert name t m

/-- The loop every strategy has: walk over the entries of `ref` and insert one tensor of the same
name and shape. `f` stands for the formula of the strategy, whatever numbers it gives. -/
def mergeLoop (f : String → MergeTensor V → List V) (ref : TensorMap V) : TensorMap V :=
  ref.foldl (fun out e => mapInsert e.1 ⟨f e.1 e.2, e.2.shape⟩ out) []

/-- `verify_tensor_compatibility` for one model `m` against `ref`: the same number of tensors, and
every tensor of `ref` is in `m` with the same shape. -/
def compatible (ref m : TensorMap V) : Bool :=
  m.length == ref.length && ref.all fun e => match m.lookup e.1 with
    | some t => t.shape == e.2.shape
    | none => false

/-- Over which model a strategy walks. -/
inductive MergeWalk (V : Type*)
  /-- Average, Weighted, Slerp, NuSlerp, Sce: over the first model. -/
  | first (f : String → MergeTensor V → List V)
  /-- MultiSlerp: a copy of the first model, then once over the result for each further model. -/
  | chain (fs : List (String → MergeTensor V → List V))
  /-- Ties, Dare, TaskArithmetic, Della, Breadcrumbs: over the base model. -/
  | base (b : TensorMap V) (f : String → MergeTensor V → List V)

/-- `apr_merge` from the loaded models `first :: rest` to the map that is saved; `none` is an
error. Passthrough (it stacks chosen layers and is not a merge) is left out. The loader skips
integer buffers such as `position_ids` and names that begin with `__`; that happens before. -/
def aprMerge (walk : MergeWalk V) (first : TensorMap V) (rest : List (TensorMap V)) :
    Option (TensorMap V) :=
  if rest.all (compatible first) then
    match walk with
    | .first f => some (mergeLoop f first)
    | .chain fs => some (fs.foldl (fun out f => mergeLoop f out) first)
    | .base b f => if compatible b first then some (mergeLoop f b) else none
  else none

/-- `weighted_sum_param`: an error (`none`) when a model has no tensor of that name or one of
another length. -/
def weightedSum (f : String → MergeTensor V → List V) (models : List (TensorMap V))
    (e : String × MergeTensor V) : Option (MergeTensor V) :=
  if models.all fun m => match m.lookup e.1 with
    | some t => t.shape == e.2.shape
    | none => false
  then some ⟨f e.1 e.2, e.2.shape⟩ else none

/-- `weighted_average_merge` of `aprender-train`: walks over the first model, `?` ends the walk. -/
def weightedAverage (f : String → MergeTensor V → List V) (first : TensorMap V)
    (rest : List (TensorMap V)) : Option (TensorMap V) :=
  first.foldlM (fun out e => (weightedSum f (first :: rest) e).map fun t => mapInsert e.1 t out) []

private lemma mapInsert_new (name : String) (t : MergeTensor V) (m : TensorMap V)
    (h : name ∉ m.names) : mapInsert name t m = m ++ [(name, t)] := by
  induction m with
  | nil => rfl
  | cons e m ih =>
    simp only [TensorMap.names, List.map_cons, List.mem_cons, not_or] at h
    rw [mapInsert, if_neg (Ne.symm h.1), ih h.2, List.cons_append]

private lemma mergeLoop_eq (f : String → MergeTensor V → List V) (ref : TensorMap V)
    (h : ref.names.Nodup) :
    mergeLoop f ref = ref.map fun e => (e.1, ⟨f e.1 e.2, e.2.shape⟩) := by
  suffices H : ∀ (es out : TensorMap V), (out.names ++ es.names).Nodup →
      es.foldl (fun out e => mapInsert e.1 ⟨f e.1 e.2, e.2.shape⟩ out) out =
        out ++ es.map fun e => (e.1, ⟨f e.1 e.2, e.2.shape⟩) by
    simpa using H ref [] (by simpa [TensorMap.names] using h)
  intro es
  induction es with
  | nil => simp
  | cons e es ih =>
    intro out hd
    have hnew : e.1 ∉ out.names := fun hm =>
      (List.nodup_append.mp hd).2.2 _ hm _ (by simp [TensorMap.names]) rfl
    rw [List.foldl_cons, mapInsert_new _ _ _ hnew, ih]
    · simp
    · simpa [TensorMap.names] using hd

private lemma mergeLoop_tensors (f : String → MergeTensor V → List V) (ref : TensorMap V)
    (h : ref.names.Nodup) : (mergeLoop f ref).tensors = ref.tensors := by
  rw [mergeLoop_eq f ref h]; simp [TensorMap.tensors]

private lemma names_eq (m : TensorMap V) : m.names = m.tensors.map Prod.fst := by
  simp [TensorMap.names, TensorMap.tensors]

private lemma chain_tensors (fs : List (String → MergeTensor V → List V)) (m : TensorMap V)
    (h : m.names.Nodup) : (fs.foldl (fun out f => mergeLoop f out) m).tensors = m.tensors := by
  induction fs generalizing m with
  | nil => rfl
  | cons f fs ih =>
    have ht := mergeLoop_tensors f m h
    rw [List.foldl_cons, ih _ (by rw [names_eq, ht, ← names_eq]; exact h), ht]

private lemma mem_of_lookup {m : TensorMap V} {name : String} {t : MergeTensor V}
    (h : m.lookup name = some t) : (name, t.shape) ∈ m.tensors := by
  induction m with
  | nil => simp at h
  | cons e m ih =>
    rw [List.lookup_cons] at h
    split at h
    · next hn => simp_all [TensorMap.tensors]
    · exact List.mem_cons_of_mem _ (ih h)

private lemma tensors_subset {ref m : TensorMap V}
    (h : ∀ e ∈ ref, (match m.lookup e.1 with
      | some t => t.shape == e.2.shape
      | none => false) = true) : ref.tensors ⊆ m.tensors := by
  intro x hx
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
  have := h e he
  split at this
  · next t ht => rw [← beq_iff_eq.mp this]; exact mem_of_lookup ht
  · simp at this

private lemma tensors_perm {ref m : TensorMap V} (hr : ref.names.Nodup)
    (hl : m.length = ref.length) (hs : ref.tensors ⊆ m.tensors) :
    ref.tensors.Perm m.tensors := by
  have hn : ref.tensors.Nodup := List.Nodup.of_map Prod.fst (names_eq ref ▸ hr)
  exact (hn.subperm hs).perm_of_length_le (by simp [TensorMap.tensors, hl])

private lemma compatible_perm {ref m : TensorMap V} (hr : ref.names.Nodup)
    (h : compatible ref m = true) : ref.tensors.Perm m.tensors := by
  simp only [compatible, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  exact tensors_perm hr h.1 (tensors_subset h.2)

/-- The model a strategy walks over is a map too. -/
def MergeWalk.namesOnce : MergeWalk V → Prop
  | .base b _ => b.names.Nodup
  | _ => True

/-- **A merged model has exactly the tensors of every model that went in** (claims 116 and 165):
when `apr_merge` does not refuse, then for each input model, not only for the first, the tensors
of the result (names with shapes) are those of that model, none lost and none twice. This holds
for the eleven strategies other than Passthrough and for any numbers they compute. -/
theorem merge_keeps_all_tensors (walk : MergeWalk V) (first : TensorMap V)
    (rest : List (TensorMap V)) (out : TensorMap V) (hf : first.names.Nodup)
    (hw : walk.namesOnce) (h : aprMerge walk first rest = some out) :
    out.names.Nodup ∧ ∀ m ∈ first :: rest, out.tensors.Perm m.tensors := by
  unfold aprMerge at h
  split at h
  · next hc =>
    have hfirst : out.tensors.Perm first.tensors := by
      cases walk with
      | first f => cases h; exact .of_eq (mergeLoop_tensors f first hf)
      | chain fs => cases h; exact .of_eq (chain_tensors fs first hf)
      | base b f =>
        simp only [Option.ite_none_right_eq_some, Option.some.injEq] at h
        obtain ⟨hb, rfl⟩ := h
        exact (List.Perm.of_eq (mergeLoop_tensors f b hw)).trans (compatible_perm hw hb)
    refine ⟨?_, fun m hm => ?_⟩
    · rw [names_eq, (hfirst.map Prod.fst).nodup_iff, ← names_eq]; exact hf
    · rcases List.mem_cons.mp hm with rfl | hm
      · exact hfirst
      · exact hfirst.trans (compatible_perm hf (List.all_eq_true.mp hc m hm))
  · simp at h

/-- The same as a number, the wording of the old claim: as many tensors as each input model. -/
theorem merge_keeps_tensor_count (walk : MergeWalk V) (first : TensorMap V)
    (rest : List (TensorMap V)) (out : TensorMap V) (hf : first.names.Nodup)
    (hw : walk.namesOnce) (h : aprMerge walk first rest = some out) :
    ∀ m ∈ first :: rest, out.length = m.length := fun m hm => by
  simpa [TensorMap.tensors] using
    ((merge_keeps_all_tensors walk first rest out hf hw h).2 m hm).length_eq

/-- **A model with other tensors is refused**: if one input model has a tensor (name and shape)
that the first one lacks, or lacks one of the first, there is no result. -/
theorem merge_refuses_other_tensors (walk : MergeWalk V) (first : TensorMap V)
    (rest : List (TensorMap V)) (hf : first.names.Nodup) (hw : walk.namesOnce)
    (m : TensorMap V) (hm : m ∈ rest) (hne : ¬ first.tensors.Perm m.tensors) :
    aprMerge walk first rest = none := by
  cases h : aprMerge walk first rest with
  | none => rfl
  | some out =>
    have := (merge_keeps_all_tensors walk first rest out hf hw h).2
    exact absurd ((this first (by simp)).symm.trans (this m (by simp [hm]))) hne

/-- Two small models with the tensors `w` (2) and `b` (1), averaged; the second in another order.
The same over a base model. Then with a third tensor in the second model: refused. -/
example :
    let m1 : TensorMap Int := [("b", ⟨[1], [1]⟩), ("w", ⟨[2, 4], [2]⟩)]
    let m2 : TensorMap Int := [("w", ⟨[4, 8], [2]⟩), ("b", ⟨[3], [1]⟩)]
    let mean : MergeWalk Int := .first fun _ t => t.data
    let onBase : MergeWalk Int := .base m2 fun _ t => t.data
    m1.names.Nodup ∧ mean.namesOnce ∧ aprMerge mean m1 [m2] = some m1 ∧
      onBase.namesOnce ∧ aprMerge onBase m1 [m2] = some m2 ∧
      aprMerge mean m1 [("x", ⟨[0], [1]⟩) :: m2] = none := by
  refine ⟨by decide, trivial, by decide, ?_, by decide, by decide⟩
  unfold MergeWalk.namesOnce; decide

/-- **`weighted_average_merge` keeps the tensors of the first model** (claim 165, the function in
`aprender-train`): on success the result has just those, none lost and none twice, and every other
model has them too. It says nothing about further tensors of the other models: see
`weightedAverage_loses_extra_tensor`. -/
theorem weightedAverage_keeps_first (f : String → MergeTensor V → List V) (first : TensorMap V)
    (rest : List (TensorMap V)) (out : TensorMap V) (hf : first.names.Nodup)
    (h : weightedAverage f first rest = some out) :
    out.names.Nodup ∧ out.tensors = first.tensors ∧ ∀ m ∈ rest, first.tensors ⊆ m.tensors := by
  have key : ∀ (es acc : TensorMap V), es.foldlM (fun out e =>
      (weightedSum f (first :: rest) e).map fun t => mapInsert e.1 t out) acc = some out →
      out = es.foldl (fun out e => mapInsert e.1 ⟨f e.1 e.2, e.2.shape⟩ out) acc ∧
        ∀ e ∈ es, ∀ m ∈ first :: rest, (match m.lookup e.1 with
          | some t => t.shape == e.2.shape
          | none => false) = true := by
    intro es
    induction es with
    | nil => intro acc h; simp at h; simp [h]
    | cons e es ih =>
      intro acc h
      rw [List.foldlM_cons] at h
      unfold weightedSum at h
      split at h
      · next hc =>
        obtain ⟨h1, h2⟩ := ih _ h
        refine ⟨h1, fun e' he' => ?_⟩
        rcases List.mem_cons.mp he' with rfl | he'
        · exact List.all_eq_true.mp hc
        · exact h2 e' he'
      · simp at h
  obtain ⟨h1, h2⟩ := key first [] h
  have ht : out.tensors = first.tensors := h1 ▸ mergeLoop_tensors f first hf
  exact ⟨by rw [names_eq, ht, ← names_eq]; exact hf, ht,
    fun m hm => tensors_subset fun e he => h2 e he m (by simp [hm])⟩

/-- **With equally many tensors in each model none is lost at all**: the check that `apr merge`
has and `weighted_average_merge` lacks. -/
theorem weightedAverage_keeps_all (f : String → MergeTensor V → List V) (first : TensorMap V)
    (rest : List (TensorMap V)) (out : TensorMap V) (hf : first.names.Nodup)
    (h : weightedAverage f first rest = some out) (hl : ∀ m ∈ rest, m.length = first.length) :
    ∀ m ∈ first :: rest, out.tensors.Perm m.tensors := by
  obtain ⟨_, ht, hs⟩ := weightedAverage_keeps_first f first rest out hf h
  intro m hm
  rw [ht]
  rcases List.mem_cons.mp hm with rfl | hm
  · exact .refl _
  · exact tensors_perm hf (hl m hm) (hs m hm)

/-- **`weighted_average_merge` drops a tensor that only a later model has**, without an error:
first model `{w}`, second `{w, bias}`, result `{w}`. -/
theorem weightedAverage_loses_extra_tensor :
    weightedAverage (fun _ t => t.data) [("w", ⟨[1], [1]⟩)]
      [[("w", ⟨[1], [1]⟩), ("bias", ⟨[5], [1]⟩)]] =
        some ([("w", ⟨[1], [1]⟩)] : TensorMap Int) := by decide

/-- Real numbers for `weightedAverage_keeps_all`: equally many tensors, in another order. -/
example :
    let m1 : TensorMap Int := [("b", ⟨[1], [1]⟩), ("w", ⟨[2, 4], [2]⟩)]
    let m2 : TensorMap Int := [("w", ⟨[4, 8], [2]⟩), ("b", ⟨[3], [1]⟩)]
    m1.names.Nodup ∧ weightedAverage (fun _ t => t.data) m1 [m2] = some m1 ∧
      m2.length = m1.length := by decide

end ProvableContracts.Claims
