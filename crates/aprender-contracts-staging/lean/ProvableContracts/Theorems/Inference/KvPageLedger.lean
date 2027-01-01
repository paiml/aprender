/-!
# KV Page Capacity Ledger (`contracts/kv-page-ledger-v1.yaml`)

Models `realizar::paged_kv::ledger::KvPageLedger` in pure Lean 4:
- Physical-page reference counting (`refs : Nat → Nat`) with capacity bound, `pinned`,
  and `committed` counters (`occupied(refs) = pinned ≤ committed ≤ capacity`).
- Admission (`reserve`), single-page suffix growth (`grow`), private-only suffix
  retraction (`retract`), and four-state row lifecycle (`close` / `discharge`).

Proves all 5 proof obligations (`KVL-INV-001`..`KVL-INV-005`).

## Not Proved
- Rust `Vec<u16>` heap representation, `SEEN_BIT` MSB scratch-mask encoding,
  `u16`/`usize` machine integer overflow beyond `MAX_REFS = 32767`, and
  multi-row scheduler orchestration (`test_witnessed`).
-/

namespace ProvableContracts.Theorems.Inference.KvPageLedger

/-- Maximum reference count permitted on a single physical page (`u16::MAX >> 1`). -/
def MAX_REFS : Nat := 32767

/-- Four-state lifecycle for a ledger row, matching `paged_kv::ledger::RowState`. -/
inductive RowState where
  | openIdle
  | openIssued (t : Nat)
  | stoppedIssued (t : Nat)
  | closedSpent
  deriving DecidableEq, Repr

/-- Outcome of `KvPageLedger.close`, matching `paged_kv::ledger::CloseDecision`. -/
inductive CloseDecision where
  | discharged
  | deferred (t : Nat)
  | pending (t : Nat)
  | completedToIdle
  | noOp
  | rejectedStale
  | rejectedSpent
  | rejectedInvalid
  deriving DecidableEq, Repr

/-- Pure KV physical-page reference and suffix-demand ledger. -/
structure KvPageLedger where
  capacity : Nat
  refs : Nat → Nat
  pinned : Nat
  committed : Nat

/-- Number of physical pages in `[0, cap)` with strictly positive reference count. -/
def occupied (cap : Nat) (refs : Nat → Nat) : Nat :=
  (List.range cap).countP (fun p => decide (refs p > 0))

/-- Reachable capacity-conservation invariant for `KvPageLedger`. -/
def ValidLedger (s : KvPageLedger) : Prop :=
  (∀ p, s.capacity ≤ p → s.refs p = 0) ∧
  occupied s.capacity s.refs = s.pinned ∧
  s.pinned ≤ s.committed ∧
  s.committed ≤ s.capacity

/-- Point update on a reference-count map. -/
def updateRef (refs : Nat → Nat) (p v : Nat) : Nat → Nat :=
  fun q => if q == p then v else refs q

/-- Increment reference count by 1 for each page in `table`. -/
def incRefs : List Nat → (Nat → Nat) → (Nat → Nat)
  | [], refs => refs
  | p :: ps, refs => incRefs ps (updateRef refs p (refs p + 1))

/-- Set reference count to 0 for each page in `table`. -/
def clearRefs : List Nat → (Nat → Nat) → (Nat → Nat)
  | [], refs => refs
  | p :: ps, refs => clearRefs ps (updateRef refs p 0)

/-- Decrement reference count by 1 for each page in `table`. -/
def decRefs : List Nat → (Nat → Nat) → (Nat → Nat)
  | [], refs => refs
  | p :: ps, refs => decRefs ps (updateRef refs p (refs p - 1))

/-- Decidable duplicate-free check on a page list. -/
def allDistinct : List Nat → Bool
  | [] => true
  | p :: ps => !ps.contains p && allDistinct ps

/-- Count of pages in `table` that are already pinned (`refs p > 0`). -/
def sharedCount (table : List Nat) (refs : Nat → Nat) : Nat :=
  table.countP (fun p => decide (refs p > 0))

/-- Count of pages in `table` with `refs p == 1` (last pin being released). -/
def releasedCount (table : List Nat) (refs : Nat → Nat) : Nat :=
  table.countP (fun p => decide (refs p == 1))

namespace KvPageLedger

/-- Create a fresh empty ledger managing `cap` physical pages. -/
def new (cap : Nat) : KvPageLedger :=
  { capacity := cap, refs := fun _ => 0, pinned := 0, committed := 0 }

/-- Reserve prefix pages `table` and total budget `demand`, matching `KvPageLedger::reserve`. -/
def reserve (s : KvPageLedger) (table : List Nat) (demand : Nat) : KvPageLedger × Bool :=
  let shared := sharedCount table s.refs
  let validPages := table.all (fun p => decide (p < s.capacity ∧ s.refs p < MAX_REFS))
  if demand < table.length || !allDistinct table || !validPages ||
      demand - shared > s.capacity - s.committed then
    (s, false)
  else
    ({ s with
        refs := incRefs table s.refs
        pinned := s.pinned + (table.length - shared)
        committed := s.committed + (demand - shared) }, true)

/-- Claim one unpinned page trading 1 suffix demand for 1 pin, matching `KvPageLedger::grow`. -/
def grow
    (s : KvPageLedger)
    (tableLen demand : Nat)
    (state : RowState)
    (page : Nat) : KvPageLedger × Bool :=
  let isOpen := match state with
    | .openIdle | .openIssued _ => true
    | .stoppedIssued _ | .closedSpent => false
  if !isOpen || tableLen ≥ demand || page ≥ s.capacity ||
      s.refs page != 0 || s.pinned ≥ s.committed then
    (s, false)
  else
    ({ s with
        refs := updateRef s.refs page 1
        pinned := s.pinned + 1 }, true)

/-- Retract single-reader suffix pages `table[clear_from..]`, matching `KvPageLedger::retract`. -/
def retract
    (s : KvPageLedger)
    (table : List Nat)
    (demand : Nat)
    (state : RowState)
    (issued completed clear_from : Nat) : KvPageLedger × Bool :=
  let prefixPages := table.take clear_from
  let suffixPages := table.drop clear_from
  let prefixOk := prefixPages.all (fun p => decide (p < s.capacity ∧ s.refs p > 0))
  let suffixOk := suffixPages.all (fun p => decide (p < s.capacity ∧ s.refs p = 1))
  if state != .openIdle || issued != completed ||
      clear_from > table.length || demand < table.length ||
      !allDistinct table || !prefixOk || !suffixOk then
    (s, false)
  else
    ({ s with
        refs := clearRefs suffixPages s.refs
        pinned := s.pinned - (table.length - clear_from) }, true)

/-- Release a row's pins and suffix demand, matching `KvPageLedger::discharge`. -/
def discharge
    (s : KvPageLedger)
    (table : List Nat)
    (demand : Nat)
    (state : RowState) : CloseDecision × KvPageLedger × RowState :=
  let released := releasedCount table s.refs
  let total := released + (demand - table.length)
  let validPages := table.all (fun p => decide (p < s.capacity ∧ s.refs p > 0))
  if demand < table.length || !allDistinct table || !validPages ||
      total > s.committed || released > s.pinned then
    (.rejectedInvalid, s, state)
  else
    (.discharged,
      { s with
          refs := decRefs table s.refs
          pinned := s.pinned - released
          committed := s.committed - total },
      .closedSpent)

/-- Advance the four-state row lifecycle, matching `KvPageLedger::close`. -/
def close
    (s : KvPageLedger)
    (table : List Nat)
    (demand : Nat)
    (state : RowState)
    (stop : Bool)
    (completed : Option Nat) : CloseDecision × KvPageLedger × RowState :=
  match state, stop, completed with
  | .closedSpent, _, _ => (.rejectedSpent, s, .closedSpent)
  | .openIdle, true, _ => s.discharge table demand .openIdle
  | .openIssued t, true, some c =>
      if c == t then s.discharge table demand (.openIssued t)
      else (.deferred t, s, .stoppedIssued t)
  | .stoppedIssued t, _, some c =>
      if c == t then s.discharge table demand (.stoppedIssued t)
      else (.rejectedStale, s, .stoppedIssued t)
  | .openIssued t, true, none => (.deferred t, s, .stoppedIssued t)
  | .openIssued t, false, some c =>
      if c == t then (.completedToIdle, s, .openIdle)
      else (.rejectedStale, s, .openIssued t)
  | .stoppedIssued t, _, none => (.pending t, s, .stoppedIssued t)
  | .openIdle, false, none => (.noOp, s, .openIdle)
  | .openIssued t, false, none => (.noOp, s, .openIssued t)
  | .openIdle, false, some _ => (.rejectedStale, s, .openIdle)

end KvPageLedger

/-! ## Helper lemmas -/

private theorem contains_eq_false_iff (p : Nat) :
    ∀ l : List Nat, l.contains p = false ↔ p ∉ l
  | [] => by simp
  | a :: t => by simp

private theorem allDistinct_iff_nodup : ∀ l : List Nat, allDistinct l = true ↔ l.Nodup
  | [] => by simp [allDistinct]
  | p :: ps => by
    simp only [allDistinct, Bool.and_eq_true, Bool.not_eq_true',
      contains_eq_false_iff, List.nodup_cons, allDistinct_iff_nodup ps]

private theorem countP_congr_mem {l : List Nat} {f g : Nat → Bool}
    (h : ∀ x ∈ l, f x = g x) : l.countP f = l.countP g := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.countP_cons, h a (by simp), ih (fun x hx => h x (by simp [hx]))]

private theorem countP_update_pos {l : List Nat} {f : Nat → Bool} {p : Nat}
    (hnd : l.Nodup) (hmem : p ∈ l) (hfp : f p = false) :
    l.countP (fun q => if q == p then true else f q) = l.countP f + 1 := by
  induction l with
  | nil => cases hmem
  | cons a t ih =>
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hanot, hndt⟩
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | hmt
    · have hcongr : t.countP (fun q => if q == p then true else f q) = t.countP f :=
        countP_congr_mem fun q hq => by
          have hne : (q == p) = false := beq_false_of_ne (fun h => hanot (h ▸ hq))
          simp [hne]
      rw [List.countP_cons, List.countP_cons, hcongr]
      simp [hfp]
    · have hne : (a == p) = false := beq_false_of_ne (fun h => hanot (h ▸ hmt))
      rw [List.countP_cons, List.countP_cons, ih hndt hmt]
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      omega

private theorem countP_update_neg {l : List Nat} {f : Nat → Bool} {p : Nat}
    (hnd : l.Nodup) (hmem : p ∈ l) (hfp : f p = true) :
    l.countP (fun q => if q == p then false else f q) + 1 = l.countP f := by
  induction l with
  | nil => cases hmem
  | cons a t ih =>
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hanot, hndt⟩
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | hmt
    · have hcongr : t.countP (fun q => if q == p then false else f q) = t.countP f :=
        countP_congr_mem fun q hq => by
          have hne : (q == p) = false := beq_false_of_ne (fun h => hanot (h ▸ hq))
          simp [hne]
      rw [List.countP_cons, List.countP_cons, hcongr]
      simp [hfp]
    · have hne : (a == p) = false := beq_false_of_ne (fun h => hanot (h ▸ hmt))
      have hih := ih hndt hmt
      rw [List.countP_cons, List.countP_cons]
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      omega

private theorem occupied_updateRef_inc {cap p : Nat} {refs : Nat → Nat} (hp : p < cap) :
    occupied cap (updateRef refs p (refs p + 1)) =
      occupied cap refs + (if refs p > 0 then 0 else 1) := by
  unfold occupied
  by_cases hpos : refs p > 0
  · simp only [hpos, ↓reduceIte, Nat.add_zero]
    exact countP_congr_mem fun q _ => by
      unfold updateRef
      by_cases hqp : q = p
      · subst hqp; simp [hpos]
      · have hne : (q == p) = false := beq_false_of_ne hqp
        simp [hne]
  · simp only [hpos, ↓reduceIte]
    have h0 : decide (refs p > 0) = false := by simp [hpos]
    have hEq : (fun q => decide (updateRef refs p (refs p + 1) q > 0)) =
        (fun q => if q == p then true else decide (refs q > 0)) := by
      funext q
      unfold updateRef
      by_cases hqp : q = p
      · subst hqp; simp
      · have hne : (q == p) = false := beq_false_of_ne hqp
        simp [hne]
    rw [hEq]
    exact countP_update_pos List.nodup_range (List.mem_range.mpr hp) h0

private theorem occupied_updateRef_zero {cap p : Nat} {refs : Nat → Nat}
    (hp : p < cap) (hpos : refs p > 0) :
    occupied cap (updateRef refs p 0) + 1 = occupied cap refs := by
  unfold occupied
  have ht : decide (refs p > 0) = true := by simp [hpos]
  have hEq : (fun q => decide (updateRef refs p 0 q > 0)) =
      (fun q => if q == p then false else decide (refs q > 0)) := by
    funext q
    unfold updateRef
    by_cases hqp : q = p
    · subst hqp; simp
    · have hne : (q == p) = false := beq_false_of_ne hqp
      simp [hne]
  rw [hEq]
  exact countP_update_neg List.nodup_range (List.mem_range.mpr hp) ht

private theorem occupied_updateRef_dec {cap p : Nat} {refs : Nat → Nat}
    (hp : p < cap) (hpos : refs p > 0) :
    occupied cap (updateRef refs p (refs p - 1)) + (if refs p == 1 then 1 else 0) =
      occupied cap refs := by
  by_cases h1 : refs p = 1
  · simp only [h1, beq_self_eq_true, ↓reduceIte, Nat.sub_self]
    exact occupied_updateRef_zero hp hpos
  · have hne1 : (refs p == 1) = false := beq_false_of_ne h1
    simp only [hne1, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    unfold occupied
    exact countP_congr_mem fun q _ => by
      unfold updateRef
      by_cases hqp : q = p
      · subst hqp
        have hgt : refs q - 1 > 0 := by omega
        simp [hpos, hgt]
      · have hne : (q == p) = false := beq_false_of_ne hqp
        simp [hne]

private theorem incRefs_outside {table : List Nat} {refs : Nat → Nat} {cap q : Nat}
    (htab : ∀ p ∈ table, p < cap) (hq : cap ≤ q) :
    incRefs table refs q = refs q := by
  induction table generalizing refs with
  | nil => rfl
  | cons p ps ih =>
    have hp : p < cap := htab p (by simp)
    have hne : (q == p) = false := beq_false_of_ne (by omega)
    rw [incRefs, ih (fun x hx => htab x (by simp [hx]))]
    simp [updateRef, hne]

private theorem clearRefs_outside {table : List Nat} {refs : Nat → Nat} {cap q : Nat}
    (htab : ∀ p ∈ table, p < cap) (hq : cap ≤ q) :
    clearRefs table refs q = refs q := by
  induction table generalizing refs with
  | nil => rfl
  | cons p ps ih =>
    have hp : p < cap := htab p (by simp)
    have hne : (q == p) = false := beq_false_of_ne (by omega)
    rw [clearRefs, ih (fun x hx => htab x (by simp [hx]))]
    simp [updateRef, hne]

private theorem decRefs_outside {table : List Nat} {refs : Nat → Nat} {cap q : Nat}
    (htab : ∀ p ∈ table, p < cap) (hq : cap ≤ q) :
    decRefs table refs q = refs q := by
  induction table generalizing refs with
  | nil => rfl
  | cons p ps ih =>
    have hp : p < cap := htab p (by simp)
    have hne : (q == p) = false := beq_false_of_ne (by omega)
    rw [decRefs, ih (fun x hx => htab x (by simp [hx]))]
    simp [updateRef, hne]

private theorem occupied_incRefs {cap : Nat} :
    ∀ (table : List Nat) (refs : Nat → Nat),
      table.Nodup → (∀ p ∈ table, p < cap) →
      occupied cap (incRefs table refs) =
        occupied cap refs + (table.length - sharedCount table refs)
  | [], _, _, _ => by simp [incRefs, sharedCount]
  | p :: ps, refs, hnd, hlt => by
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hpnot, hndps⟩
    have hp : p < cap := hlt p (by simp)
    have hltps : ∀ x ∈ ps, x < cap := fun x hx => hlt x (by simp [hx])
    have hih := occupied_incRefs ps (updateRef refs p (refs p + 1)) hndps hltps
    have hsh_ps : sharedCount ps (updateRef refs p (refs p + 1)) = sharedCount ps refs := by
      unfold sharedCount
      exact countP_congr_mem fun q hq => by
        have hne : (q == p) = false := beq_false_of_ne (fun h => hpnot (h ▸ hq))
        simp [updateRef, hne]
    have hsh_le : sharedCount ps refs ≤ ps.length := List.countP_le_length
    rw [incRefs, hih, hsh_ps, occupied_updateRef_inc hp]
    have hcons : sharedCount (p :: ps) refs = sharedCount ps refs + (if refs p > 0 then 1 else 0) := by
      unfold sharedCount
      rw [List.countP_cons]
      by_cases hpos : refs p > 0 <;> simp [hpos]
    rw [hcons, List.length_cons]
    by_cases hpos : refs p > 0 <;> simp only [hpos, ↓reduceIte] <;> omega

private theorem occupied_clearRefs {cap : Nat} :
    ∀ (table : List Nat) (refs : Nat → Nat),
      table.Nodup → (∀ p ∈ table, p < cap ∧ refs p = 1) →
      occupied cap (clearRefs table refs) + table.length = occupied cap refs
  | [], _, _, _ => by simp [clearRefs]
  | p :: ps, refs, hnd, hall => by
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hpnot, hndps⟩
    have ⟨hp, hp1⟩ := hall p (by simp)
    have hallps : ∀ x ∈ ps, x < cap ∧ updateRef refs p 0 x = 1 := fun x hx => by
      have ⟨hxlt, hx1⟩ := hall x (by simp [hx])
      have hne : (x == p) = false := beq_false_of_ne (fun h => hpnot (h ▸ hx))
      exact ⟨hxlt, by simp [updateRef, hne, hx1]⟩
    have hih := occupied_clearRefs ps (updateRef refs p 0) hndps hallps
    have h0 := occupied_updateRef_zero hp (by omega : refs p > 0)
    rw [clearRefs]
    simp only [List.length_cons]
    omega

private theorem clearRefs_mem_zero :
    ∀ (table : List Nat) (refs : Nat → Nat) (p : Nat),
      p ∈ table → clearRefs table refs p = 0
  | [], _, _, h => nomatch h
  | a :: t, refs, p, h => by
    simp only [List.mem_cons] at h
    rcases h with rfl | hmt
    · rw [clearRefs]
      by_cases hmem : p ∈ t
      · exact clearRefs_mem_zero t (updateRef refs p 0) p hmem
      · have hkeep : ∀ (l : List Nat) (r : Nat → Nat), p ∉ l → clearRefs l r p = r p := by
          intro l
          induction l with
          | nil => intro r _; rfl
          | cons b bs ih =>
            intro r hnot
            simp only [List.mem_cons, not_or] at hnot
            rw [clearRefs, ih _ hnot.2]
            have hne : (p == b) = false := beq_false_of_ne hnot.1
            simp [updateRef, hne]
        rw [hkeep t (updateRef refs p 0) hmem]
        simp [updateRef]
    · rw [clearRefs]
      exact clearRefs_mem_zero t (updateRef refs a 0) p hmt

private theorem occupied_decRefs {cap : Nat} :
    ∀ (table : List Nat) (refs : Nat → Nat),
      table.Nodup → (∀ p ∈ table, p < cap ∧ refs p > 0) →
      occupied cap (decRefs table refs) + releasedCount table refs = occupied cap refs
  | [], _, _, _ => by simp [decRefs, releasedCount]
  | p :: ps, refs, hnd, hall => by
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hpnot, hndps⟩
    have ⟨hp, hppos⟩ := hall p (by simp)
    have hallps : ∀ x ∈ ps, x < cap ∧ updateRef refs p (refs p - 1) x > 0 := fun x hx => by
      have ⟨hxlt, hxpos⟩ := hall x (by simp [hx])
      have hne : (x == p) = false := beq_false_of_ne (fun h => hpnot (h ▸ hx))
      exact ⟨hxlt, by simp [updateRef, hne, hxpos]⟩
    have hih := occupied_decRefs ps (updateRef refs p (refs p - 1)) hndps hallps
    have hrel_ps : releasedCount ps (updateRef refs p (refs p - 1)) = releasedCount ps refs := by
      unfold releasedCount
      exact countP_congr_mem fun q hq => by
        have hne : (q == p) = false := beq_false_of_ne (fun h => hpnot (h ▸ hq))
        simp [updateRef, hne]
    have hdec := occupied_updateRef_dec hp hppos
    have hcons : releasedCount (p :: ps) refs = releasedCount ps refs + (if refs p == 1 then 1 else 0) := by
      unfold releasedCount
      rw [List.countP_cons]
      by_cases h1 : refs p = 1
      · simp [h1]
      · have hne1 : (refs p == 1) = false := beq_false_of_ne h1
        simp [hne1]
    rw [decRefs, hcons]
    rw [hrel_ps] at hih
    omega

private theorem valid_reserve (s : KvPageLedger) (table : List Nat) (demand : Nat)
    (h : ValidLedger s) : ValidLedger (s.reserve table demand).1 := by
  unfold KvPageLedger.reserve
  dsimp only
  by_cases hcond : (decide (demand < table.length) || !allDistinct table ||
      !table.all (fun p => decide (p < s.capacity ∧ s.refs p < MAX_REFS)) ||
      decide (demand - sharedCount table s.refs > s.capacity - s.committed)) = true
  · simp only [hcond, ↓reduceIte]; exact h
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, not_or] at hcond
    rcases hcond with ⟨⟨⟨hdem, hdist_f⟩, hvalid_f⟩, hcap⟩
    have hdist : allDistinct table = true := by
      cases hd : allDistinct table
      · exact absurd hd hdist_f
      · rfl
    have hvalid : table.all (fun p => decide (p < s.capacity ∧ s.refs p < MAX_REFS)) = true := by
      cases hv : table.all (fun p => decide (p < s.capacity ∧ s.refs p < MAX_REFS))
      · exact absurd hv hvalid_f
      · rfl
    rcases h with ⟨hout, hocc, hpc, hcc⟩
    have hnd : table.Nodup := (allDistinct_iff_nodup table).mp hdist
    have hlt : ∀ p ∈ table, p < s.capacity := fun p hp => by
      have := (List.all_eq_true.mp hvalid) p hp
      simp only [decide_eq_true_eq] at this
      exact this.1
    have hsh_le : sharedCount table s.refs ≤ table.length := List.countP_le_length
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro p hp
      dsimp only at hp ⊢
      rw [incRefs_outside hlt hp]
      exact hout p hp
    · dsimp only
      rw [occupied_incRefs table s.refs hnd hlt, hocc]
    · dsimp only; omega
    · dsimp only; omega

private theorem valid_grow (s : KvPageLedger) (tableLen demand : Nat)
    (state : RowState) (page : Nat) (h : ValidLedger s) :
    ValidLedger (s.grow tableLen demand state page).1 := by
  unfold KvPageLedger.grow
  dsimp only
  by_cases hcond : (!(match state with
      | .openIdle | .openIssued _ => true
      | .stoppedIssued _ | .closedSpent => false) ||
      decide (tableLen ≥ demand) || decide (page ≥ s.capacity) ||
      s.refs page != 0 || decide (s.pinned ≥ s.committed)) = true
  · simp only [hcond, ↓reduceIte]; exact h
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, bne_iff_ne, not_or] at hcond
    rcases hcond with ⟨⟨⟨⟨_, _⟩, hlt_n⟩, hzero_n⟩, hpc_n⟩
    have hlt : page < s.capacity := by omega
    have hzero : s.refs page = 0 := Decidable.byContradiction hzero_n
    rcases h with ⟨hout, hocc, hpc, hcc⟩
    refine ⟨?_, ?_, ?_, hcc⟩
    · intro q hq
      dsimp only at hq ⊢
      have hne : (q == page) = false := beq_false_of_ne (by omega)
      simp [updateRef, hne, hout q hq]
    · dsimp only
      have h1 : updateRef s.refs page 1 = updateRef s.refs page (s.refs page + 1) := by
        rw [hzero]
      rw [h1, occupied_updateRef_inc hlt, hzero]
      simp [hocc]
    · dsimp only; omega

private theorem valid_retract (s : KvPageLedger) (table : List Nat) (demand : Nat)
    (state : RowState) (issued completed clear_from : Nat) (h : ValidLedger s) :
    ValidLedger (s.retract table demand state issued completed clear_from).1 := by
  unfold KvPageLedger.retract
  dsimp only
  by_cases hcond : (state != .openIdle || issued != completed ||
      decide (clear_from > table.length) || decide (demand < table.length) ||
      !allDistinct table ||
      !(table.take clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p > 0)) ||
      !(table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1))) = true
  · simp only [hcond, ↓reduceIte]; exact h
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, bne_iff_ne, not_or] at hcond
    rcases hcond with ⟨⟨⟨⟨⟨⟨_, _⟩, hcf⟩, _⟩, hdist_f⟩, _⟩, hsuf_f⟩
    have hdist : allDistinct table = true := by
      cases hd : allDistinct table
      · exact absurd hd hdist_f
      · rfl
    have hsufOk : (table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1)) = true := by
      cases hs : (table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1))
      · exact absurd hs hsuf_f
      · rfl
    rcases h with ⟨hout, hocc, hpc, hcc⟩
    have hnd : table.Nodup := (allDistinct_iff_nodup table).mp hdist
    have hnd_suf : (table.drop clear_from).Nodup := hnd.sublist (List.drop_sublist clear_from table)
    have hall_suf : ∀ p ∈ table.drop clear_from, p < s.capacity ∧ s.refs p = 1 := fun p hp => by
      have := (List.all_eq_true.mp hsufOk) p hp
      simpa [decide_eq_true_eq] using this
    have hclear := occupied_clearRefs (table.drop clear_from) s.refs hnd_suf hall_suf
    have hlen : (table.drop clear_from).length = table.length - clear_from := List.length_drop
    refine ⟨?_, ?_, ?_, hcc⟩
    · intro p hp
      dsimp only at hp ⊢
      rw [clearRefs_outside (fun x hx => (hall_suf x hx).1) hp]
      exact hout p hp
    · dsimp only
      rw [hlen] at hclear
      omega
    · dsimp only; omega

private theorem valid_discharge (s : KvPageLedger) (table : List Nat) (demand : Nat)
    (state : RowState) (h : ValidLedger s)
    (hsuf : demand - table.length ≤ s.committed - s.pinned) :
    ValidLedger (s.discharge table demand state).2.1 := by
  unfold KvPageLedger.discharge
  dsimp only
  by_cases hcond : (decide (demand < table.length) || !allDistinct table ||
      !table.all (fun p => decide (p < s.capacity ∧ s.refs p > 0)) ||
      decide (releasedCount table s.refs + (demand - table.length) > s.committed) ||
      decide (releasedCount table s.refs > s.pinned)) = true
  · simp only [hcond, ↓reduceIte]; exact h
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, not_or] at hcond
    rcases hcond with ⟨⟨⟨⟨hdem, hdist_f⟩, hvalid_f⟩, htot⟩, hrel⟩
    have hdist : allDistinct table = true := by
      cases hd : allDistinct table
      · exact absurd hd hdist_f
      · rfl
    have hvalid : table.all (fun p => decide (p < s.capacity ∧ s.refs p > 0)) = true := by
      cases hv : table.all (fun p => decide (p < s.capacity ∧ s.refs p > 0))
      · exact absurd hv hvalid_f
      · rfl
    rcases h with ⟨hout, hocc, hpc, hcc⟩
    have hnd : table.Nodup := (allDistinct_iff_nodup table).mp hdist
    have hall : ∀ p ∈ table, p < s.capacity ∧ s.refs p > 0 := fun p hp => by
      have := (List.all_eq_true.mp hvalid) p hp
      simpa [decide_eq_true_eq] using this
    have hdec := occupied_decRefs table s.refs hnd hall
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro p hp
      dsimp only at hp ⊢
      rw [decRefs_outside (fun x hx => (hall x hx).1) hp]
      exact hout p hp
    · dsimp only; omega
    · dsimp only; omega
    · dsimp only; omega

private theorem valid_close (s : KvPageLedger) (table : List Nat) (demand : Nat)
    (state : RowState) (stop : Bool) (completed : Option Nat) (h : ValidLedger s)
    (hsuf : demand - table.length ≤ s.committed - s.pinned) :
    ValidLedger (s.close table demand state stop completed).2.1 := by
  unfold KvPageLedger.close
  cases state with
  | closedSpent => exact h
  | openIdle =>
    cases stop with
    | true => exact valid_discharge s table demand .openIdle h hsuf
    | false => cases completed <;> exact h
  | openIssued t =>
    cases stop with
    | true =>
      cases completed with
      | none => exact h
      | some c =>
        by_cases hct : (c == t) = true
        · simp only [hct, ↓reduceIte]
          exact valid_discharge s table demand (.openIssued t) h hsuf
        · simp [hct, h]
    | false =>
      cases completed with
      | none => exact h
      | some c =>
        by_cases hct : (c == t) = true <;> simp [hct, h]
  | stoppedIssued t =>
    cases completed with
    | none => exact h
    | some c =>
      by_cases hct : (c == t) = true
      · simp only [hct, ↓reduceIte]
        exact valid_discharge s table demand (.stoppedIssued t) h hsuf
      · simp [hct, h]

/-! ## Contract-bound theorems (`KVL-INV-001` .. `KVL-INV-005`) -/

/-- `KVL-INV-001` & `capacity_conservation`: `occupied(refs) = pinned ≤ committed ≤ capacity`
    holds initially for `KvPageLedger.new` and is preserved by every operation (`reserve`,
    `grow`, `retract`, `discharge`, and `close` for any live row whose reserved suffix demand
    `demand - table.length` is accounted for in `s.committed - s.pinned`). -/
theorem kvl_capacity_conservation (cap : Nat) (s : KvPageLedger) (h : ValidLedger s) :
    ValidLedger (KvPageLedger.new cap) ∧
    (occupied s.capacity s.refs = s.pinned ∧ s.pinned ≤ s.committed ∧ s.committed ≤ s.capacity) ∧
    (∀ table demand, ValidLedger (s.reserve table demand).1) ∧
    (∀ tableLen demand st page, ValidLedger (s.grow tableLen demand st page).1) ∧
    (∀ table demand st issued completed cf,
      ValidLedger (s.retract table demand st issued completed cf).1) ∧
    (∀ table demand st stop completed,
      demand - table.length ≤ s.committed - s.pinned →
      ValidLedger (s.close table demand st stop completed).2.1) := by
  refine ⟨?_, ⟨h.2.1, h.2.2.1, h.2.2.2⟩,
    fun t d => valid_reserve s t d h,
    fun tl d st p => valid_grow s tl d st p h,
    fun t d st i c cf => valid_retract s t d st i c cf h,
    fun t d st stp comp hsuf => valid_close s t d st stp comp h hsuf⟩
  refine ⟨fun _ _ => rfl, ?_, Nat.le_refl 0, Nat.zero_le cap⟩
  simp [occupied, KvPageLedger.new]

/-- `KVL-INV-002` & `rejection_atomicity`: Any rejected `reserve`, `grow`, `retract`, or
    `close` leaves the ledger identically unchanged (`s' = s`), and rejected `close` also
    leaves the row state unchanged. -/
theorem kvl_rejection_atomicity (s : KvPageLedger) :
    (∀ table demand, (s.reserve table demand).2 = false →
      (s.reserve table demand).1 = s) ∧
    (∀ tableLen demand st page, (s.grow tableLen demand st page).2 = false →
      (s.grow tableLen demand st page).1 = s) ∧
    (∀ table demand st issued completed cf,
      (s.retract table demand st issued completed cf).2 = false →
      (s.retract table demand st issued completed cf).1 = s) ∧
    (∀ table demand st stop completed,
      ((s.close table demand st stop completed).1 = .rejectedSpent ∨
       (s.close table demand st stop completed).1 = .rejectedStale ∨
       (s.close table demand st stop completed).1 = .rejectedInvalid) →
      (s.close table demand st stop completed).2.1 = s ∧
      (s.close table demand st stop completed).2.2 = st) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro table demand hrej
    unfold KvPageLedger.reserve at hrej ⊢
    dsimp only at hrej ⊢
    split at hrej <;> simp_all
  · intro tableLen demand st page hrej
    cases st <;> (unfold KvPageLedger.grow at hrej ⊢; dsimp only at hrej ⊢; split at hrej <;> simp_all)
  · intro table demand st issued completed cf hrej
    unfold KvPageLedger.retract at hrej ⊢
    dsimp only at hrej ⊢
    split at hrej <;> simp_all
  · intro table demand st stop completed hrej
    have hdisch : ∀ st',
        ((s.discharge table demand st').1 = .rejectedSpent ∨
         (s.discharge table demand st').1 = .rejectedStale ∨
         (s.discharge table demand st').1 = .rejectedInvalid) →
        (s.discharge table demand st').2.1 = s ∧ (s.discharge table demand st').2.2 = st' := by
      intro st' hr
      unfold KvPageLedger.discharge at hr ⊢
      dsimp only at hr ⊢
      by_cases hcond : (decide (demand < table.length) || !allDistinct table ||
          !table.all (fun p => decide (p < s.capacity ∧ s.refs p > 0)) ||
          decide (releasedCount table s.refs + (demand - table.length) > s.committed) ||
          decide (releasedCount table s.refs > s.pinned)) = true
      · simp only [hcond, ↓reduceIte]
        exact ⟨trivial, trivial⟩
      · simp only [hcond, Bool.false_eq_true, ↓reduceIte] at hr
        rcases hr with h | h | h <;> cases h
    unfold KvPageLedger.close at hrej ⊢
    cases st with
    | closedSpent => exact ⟨rfl, rfl⟩
    | openIdle =>
      cases stop with
      | true => exact hdisch .openIdle hrej
      | false => cases completed <;> simp_all
    | openIssued t =>
      cases stop with
      | true =>
        cases completed with
        | none => simp at hrej
        | some c =>
          by_cases hct : (c == t) = true
          · simp only [hct, ↓reduceIte] at hrej ⊢
            exact hdisch (.openIssued t) hrej
          · simp [hct] at hrej
      | false =>
        cases completed with
        | none => simp at hrej
        | some c =>
          by_cases hct : (c == t) = true <;> simp_all
    | stoppedIssued t =>
      cases completed with
      | none => simp at hrej
      | some c =>
        by_cases hct : (c == t) = true
        · simp only [hct, ↓reduceIte] at hrej ⊢
          exact hdisch (.stoppedIssued t) hrej
        · simp [hct]

/-- `KVL-SND-003` & `shared_pin_non_theft`: `closedSpent` always rejects `close` with
    `rejectedSpent` and zero ledger mutation, rejects `grow` and `retract`, and a
    `stoppedIssued t` row discharges only when `completed = some t`. -/
theorem kvl_shared_pin_non_theft (s : KvPageLedger) :
    (∀ table demand stop completed,
      s.close table demand .closedSpent stop completed = (.rejectedSpent, s, .closedSpent)) ∧
    (∀ tableLen demand page,
      s.grow tableLen demand .closedSpent page = (s, false)) ∧
    (∀ table demand issued completed cf,
      s.retract table demand .closedSpent issued completed cf = (s, false)) ∧
    (∀ table demand t stop completed,
      (s.close table demand (.stoppedIssued t) stop completed).1 = .discharged →
      completed = some t) := by
  refine ⟨fun _ _ _ _ => rfl, ?_, ?_, ?_⟩
  · intro tableLen demand page
    simp [KvPageLedger.grow]
  · intro table demand issued completed cf
    simp [KvPageLedger.retract]
  · intro table demand t stop completed hdis
    unfold KvPageLedger.close at hdis
    cases completed with
    | none => cases hdis
    | some c =>
      by_cases hct : (c == t) = true
      · simp only [beq_iff_eq] at hct
        exact congrArg some hct
      · simp [hct] at hdis

/-- `KVL-INV-004` & `growth_debt_preservation`: Every accepted `grow` sets `refs[page] = 1`,
    preserves all other page counts, increments `pinned` by 1, leaves `committed` strictly
    unchanged, and requires the row to be `openIdle` or `openIssued`. -/
theorem kvl_growth_debt_preservation
    (s : KvPageLedger) (tableLen demand : Nat) (state : RowState) (page : Nat)
    (hok : (s.grow tableLen demand state page).2 = true) :
    (s.grow tableLen demand state page).1.refs page = 1 ∧
    (∀ q, q ≠ page → (s.grow tableLen demand state page).1.refs q = s.refs q) ∧
    (s.grow tableLen demand state page).1.pinned = s.pinned + 1 ∧
    (s.grow tableLen demand state page).1.committed = s.committed ∧
    (state = .openIdle ∨ ∃ t, state = .openIssued t) := by
  cases state with
  | stoppedIssued _ => simp [KvPageLedger.grow] at hok
  | closedSpent => simp [KvPageLedger.grow] at hok
  | openIdle =>
    unfold KvPageLedger.grow at hok ⊢
    dsimp only at hok ⊢
    by_cases hcond : (!true || decide (tableLen ≥ demand) || decide (page ≥ s.capacity) ||
        s.refs page != 0 || decide (s.pinned ≥ s.committed)) = true
    · simp only [hcond, ↓reduceIte] at hok; cases hok
    · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      refine ⟨by simp [updateRef], ?_, trivial, trivial, Or.inl trivial⟩
      intro q hne
      have hbf : (q == page) = false := beq_false_of_ne hne
      simp [updateRef, hbf]
  | openIssued t =>
    unfold KvPageLedger.grow at hok ⊢
    dsimp only at hok ⊢
    by_cases hcond : (!true || decide (tableLen ≥ demand) || decide (page ≥ s.capacity) ||
        s.refs page != 0 || decide (s.pinned ≥ s.committed)) = true
    · simp only [hcond, ↓reduceIte] at hok; cases hok
    · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      refine ⟨by simp [updateRef], ?_, trivial, trivial, Or.inr ⟨t, rfl⟩⟩
      intro q hne
      have hbf : (q == page) = false := beq_false_of_ne hne
      simp [updateRef, hbf]

/-- `KVL-INV-005` & `retraction_private_only_release`: Every accepted `retract` requires
    `state = openIdle` and `issued = completed`, ensures every retracted suffix page had
    `refs[p] = 1` and now has `refs'[p] = 0`, lowers `pinned` by `table.length - clear_from`,
    and preserves `committed`. -/
theorem kvl_retraction_private_only_release
    (s : KvPageLedger) (table : List Nat) (demand : Nat)
    (state : RowState) (issued completed clear_from : Nat)
    (hok : (s.retract table demand state issued completed clear_from).2 = true) :
    state = .openIdle ∧
    issued = completed ∧
    (∀ p ∈ table.drop clear_from,
      s.refs p = 1 ∧ (s.retract table demand state issued completed clear_from).1.refs p = 0) ∧
    (s.retract table demand state issued completed clear_from).1.pinned =
      s.pinned - (table.length - clear_from) ∧
    (s.retract table demand state issued completed clear_from).1.committed = s.committed := by
  unfold KvPageLedger.retract at hok ⊢
  dsimp only at hok ⊢
  by_cases hcond : (state != .openIdle || issued != completed ||
      decide (clear_from > table.length) || decide (demand < table.length) ||
      !allDistinct table ||
      !(table.take clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p > 0)) ||
      !(table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1))) = true
  · simp only [hcond, ↓reduceIte] at hok; cases hok
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, bne_iff_ne, not_or] at hcond
    rcases hcond with ⟨⟨⟨⟨⟨⟨hst_n, hic_n⟩, _⟩, _⟩, _⟩, _⟩, hsuf_f⟩
    have hst : state = .openIdle := Decidable.byContradiction hst_n
    have hic : issued = completed := Decidable.byContradiction hic_n
    have hsufOk : (table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1)) = true := by
      cases hs : (table.drop clear_from).all (fun p => decide (p < s.capacity ∧ s.refs p = 1))
      · exact absurd hs hsuf_f
      · rfl
    refine ⟨hst, hic, ?_, trivial, trivial⟩
    intro p hp
    have h1 : s.refs p = 1 := by
      have := (List.all_eq_true.mp hsufOk) p hp
      simp only [decide_eq_true_eq] at this
      exact this.2
    exact ⟨h1, clearRefs_mem_zero (table.drop clear_from) s.refs p hp⟩

end ProvableContracts.Theorems.Inference.KvPageLedger
