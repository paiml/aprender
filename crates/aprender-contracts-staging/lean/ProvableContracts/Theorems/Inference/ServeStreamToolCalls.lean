/-!
# Streaming Tool Calls State Machine (`serve-stream-tool-calls-v1.yaml`)
Formal model of `crates/aprender-serve/src/api/stream_tool_calls.rs` (`ToolCallDetector`,
`StreamTools::from_request`, `detect_all`, `finish_reason`, `MAX_HELD_BYTES`). Pure Lean 4 core.
-/
namespace ProvableContracts.Theorems.Inference.ServeStreamToolCalls
inductive FinishReason where | stop | length | toolCalls deriving DecidableEq, Repr
inductive ToolChoice where | auto | none | required deriving DecidableEq, Repr
structure StreamRequest where
  hasTools : Bool
  toolChoice : Option ToolChoice
  deriving DecidableEq, Repr
structure DetectorState where
  emitted : List (List Nat)
  held : List Nat
  captured : Option (List Nat)
structure StreamOutcome (α : Type) where
  content : List (List Nat)
  calls : List α
  finish : FinishReason
def streamToolsEnabled (req : StreamRequest) : Bool := req.hasTools && (req.toolChoice != some .none)
def finishReason {α : Type} (calls : List α) (g : FinishReason) : FinishReason := if calls.isEmpty then g else .toolCalls
def toolCallMarkers : List (List Nat) := [[60, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62], [60, 102, 117, 110, 99, 116, 105, 111, 110, 61]]
def maxMarkerLen (ms : List (List Nat)) : Nat := ms.foldl (fun acc m => max acc m.length) 0
def maxHeldBytes (ms : List (List Nat)) : Nat := maxMarkerLen ms - 1
def isProperMarkerPrefix (ms : List (List Nat)) (s : List Nat) : Bool := ms.any (fun m => s.length < m.length && s.isPrefixOf m)
def hasMarkerAt (ms : List (List Nat)) (t : List Nat) (i : Nat) : Bool := ms.any (fun m => 0 < m.length && m.isPrefixOf (t.drop i))
def firstMarkerAux (ms : List (List Nat)) (t : List Nat) (i : Nat) : Option Nat :=
  if _h : i < t.length then if hasMarkerAt ms t i then some i else firstMarkerAux ms t (i + 1) else none
termination_by t.length - i
def firstMarker (ms : List (List Nat)) (t : List Nat) : Option Nat := firstMarkerAux ms t 0
def markerPrefixLenAux (ms : List (List Nat)) (buf : List Nat) : Nat → Nat
  | 0 => 0 | k + 1 => if isProperMarkerPrefix ms (buf.drop (buf.length - (k + 1))) then k + 1 else markerPrefixLenAux ms buf k
def markerPrefixLen (ms : List (List Nat)) (buf : List Nat) : Nat := markerPrefixLenAux ms buf (min (maxHeldBytes ms) buf.length)
def pushEmit (es : List (List Nat)) (e : List Nat) : List (List Nat) := if e.isEmpty then es else es ++ [e]
def DetectorState.init : DetectorState := ⟨[], [], none⟩
def pushChunk (ms : List (List Nat)) (st : DetectorState) (chunk : List Nat) : DetectorState :=
  match st.captured with
  | some cap => { st with captured := some (cap ++ chunk) }
  | none => let buf := st.held ++ chunk; match firstMarker ms buf with
    | some atIdx => { emitted := pushEmit st.emitted (buf.take atIdx), held := [], captured := some (buf.drop atIdx) }
    | none => let keep := markerPrefixLen ms buf; { emitted := pushEmit st.emitted (buf.take (buf.length - keep)), held := buf.drop (buf.length - keep), captured := none }
def runChunks (ms : List (List Nat)) (chunks : List (List Nat)) : DetectorState := chunks.foldl (pushChunk ms) DetectorState.init
def finishDetector {α : Type} (parse : List Nat → List α) (g : FinishReason) (st : DetectorState) : StreamOutcome α :=
  match st.captured with | none => ⟨pushEmit st.emitted st.held, [], finishReason ([] : List α) g⟩ | some cap => let calls := parse cap; if calls.isEmpty then ⟨st.emitted ++ [cap], [], finishReason ([] : List α) g⟩ else ⟨st.emitted, calls, finishReason calls g⟩
def detectAll {α : Type} (ms : List (List Nat)) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) : StreamOutcome α := if streamToolsEnabled req then finishDetector parse g (runChunks ms chunks) else ⟨chunks, [], g⟩
def passthroughBaseline {α : Type} (g : FinishReason) (chunks : List (List Nat)) : StreamOutcome α := ⟨chunks, [], g⟩
def nonStreamCalls {α : Type} (ms : List (List Nat)) (parse : List Nat → List α) (t : List Nat) : List α := match firstMarker ms t with | some m => parse (t.drop m) | none => []
def nonStreamFinish {α : Type} (ms : List (List Nat)) (parse : List Nat → List α) (g : FinishReason) (t : List Nat) : FinishReason := finishReason (nonStreamCalls ms parse t) g
def specContent {α : Type} (ms : List (List Nat)) (parse : List Nat → List α) (t : List Nat) : List Nat := match firstMarker ms t with | some m => if (parse (t.drop m)).isEmpty then t else t.take m | none => t
def NoNestedMarker (ms : List (List Nat)) : Prop := ∀ m₁ ∈ ms, ∀ m₂ ∈ ms, ∀ k, 0 < k → k + m₂.length < m₁.length → m₂.isPrefixOf (m₁.drop k) = false
def DetectorInv (ms : List (List Nat)) (t : List Nat) (st : DetectorState) : Prop :=
  st.held.length ≤ maxHeldBytes ms ∧ match firstMarker ms t with
  | none => st.captured = none ∧ st.emitted.flatten ++ st.held = t ∧ ∀ i, i < st.emitted.flatten.length → isProperMarkerPrefix ms (t.drop i) = false
  | some m => st.captured = some (t.drop m) ∧ st.held = [] ∧ st.emitted.flatten = t.take m
theorem detectAll_spec {α : Type} (ms : List (List Nat)) (hno : NoNestedMarker ms) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) (hen : streamToolsEnabled req = true) :
    let r := detectAll ms parse g req chunks; r.calls = nonStreamCalls ms parse chunks.flatten ∧ r.finish = nonStreamFinish ms parse g chunks.flatten ∧ r.content.flatten = specContent ms parse chunks.flatten := by
  have pushEmit_flatten : ∀ (es : List (List Nat)) (e : List Nat), (pushEmit es e).flatten = es.flatten ++ e := fun es e => by unfold pushEmit; split <;> simp_all [List.isEmpty_iff]
  have foldl_max_ge : ∀ (l : List (List Nat)) (a : Nat), a ≤ l.foldl (fun acc m => max acc m.length) a ∧ ∀ m ∈ l, m.length ≤ l.foldl (fun acc m => max acc m.length) a := by
    intro l; induction l with | nil => intro a; simp | cons x xs ih => intro a; simp only [List.foldl_cons, List.mem_cons]; have ⟨h1, h2⟩ := ih (max a x.length); exact ⟨Nat.le_trans (Nat.le_max_left _ _) h1, fun m hm => by rcases hm with rfl | hm; exact Nat.le_trans (Nat.le_max_right _ _) h1; exact h2 m hm⟩
  have markerPrefixLenAux_le : ∀ (buf : List Nat) (n : Nat), markerPrefixLenAux ms buf n ≤ n := by
    intro buf n; induction n with | zero => exact Nat.le_refl 0 | succ k ih => unfold markerPrefixLenAux; split <;> omega
  have markerPrefixLen_max : ∀ (buf : List Nat) (i : Nat), i < buf.length - markerPrefixLen ms buf → isProperMarkerPrefix ms (buf.drop i) = false := by
    intro buf i hi
    have aux : ∀ n k, markerPrefixLenAux ms buf n < k → k ≤ n → isProperMarkerPrefix ms (buf.drop (buf.length - k)) = false := by
      intro n; induction n with | zero => intro k _ _; omega | succ j ih => intro k hlt hle; unfold markerPrefixLenAux at hlt; split at hlt; omega; next hne => by_cases hkj : k = j + 1; subst hkj; simpa using hne; exact ih k hlt (by omega)
    by_cases hsmall : buf.length - i ≤ maxHeldBytes ms
    · simpa [show buf.length - (buf.length - i) = i by omega] using aux (min (maxHeldBytes ms) buf.length) (buf.length - i) (by unfold markerPrefixLen at hi; omega) (by omega)
    · rw [Bool.eq_false_iff]; intro h; simp only [isProperMarkerPrefix, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h; obtain ⟨m, hm, hlen, _⟩ := h; have := (foldl_max_ge ms 0).2 m hm; simp only [List.length_drop, maxHeldBytes, maxMarkerLen] at hlen hsmall; omega
  have firstMarkerAux_none : ∀ (t : List Nat) (i : Nat), firstMarkerAux ms t i = none ↔ ∀ j, i ≤ j → j < t.length → hasMarkerAt ms t j = false := fun t i => by
    fun_induction firstMarkerAux ms t i with | case1 i hi hhas => exact ⟨by simp, fun h => by have := h i (Nat.le_refl _) hi; simp [hhas] at this⟩ | case2 i hi hhas ih => rw [ih]; exact ⟨fun h j hij hjt => by by_cases hji : j = i; subst hji; simpa using hhas; exact h j (by omega) hjt, fun h j hij hjt => h j (by omega) hjt⟩ | case3 i hi => exact ⟨fun _ j hij hjt => by omega, fun _ => rfl⟩
  have firstMarkerAux_some : ∀ (t : List Nat) (i m : Nat), firstMarkerAux ms t i = some m ↔ i ≤ m ∧ m < t.length ∧ hasMarkerAt ms t m = true ∧ ∀ j, i ≤ j → j < m → hasMarkerAt ms t j = false := fun t i m => by
    fun_induction firstMarkerAux ms t i with | case1 i hi hhas => simp only [Option.some.injEq]; exact ⟨fun h => h ▸ ⟨Nat.le_refl _, hi, hhas, fun j _ _ => by omega⟩, fun ⟨him, _, _, hlt⟩ => by by_cases h : i = m; exact h; have := hlt i (Nat.le_refl _) (by omega); simp [hhas] at this⟩ | case2 i hi hhas ih => rw [ih]; exact ⟨fun ⟨him, hmt, hhm, hlt⟩ => ⟨by omega, hmt, hhm, fun j hij hjm => by by_cases hji : j = i; subst hji; simpa using hhas; exact hlt j (by omega) hjm⟩, fun ⟨him, hmt, hhm, hlt⟩ => ⟨by have hne : m ≠ i := (by rintro rfl; simp [hhm] at hhas); omega, hmt, hhm, fun j hij hjm => hlt j (by omega) hjm⟩⟩ | case3 i hi => exact ⟨by simp, fun ⟨him, hmt, _⟩ => by omega⟩
  have prefix_cross : ∀ {p a b : List Nat}, p.isPrefixOf (a ++ b) = true → p.isPrefixOf a = false → a.length < p.length ∧ a.isPrefixOf p = true := by
    intro p a b hab ha; rw [List.isPrefixOf_iff_prefix] at hab ⊢; obtain ⟨s, hs⟩ := hab; by_cases hle : p.length ≤ a.length
    · exfalso; rw [Bool.eq_false_iff] at ha; apply ha; rw [List.isPrefixOf_iff_prefix]; refine ⟨a.drop p.length, ?_⟩; have h1 := congrArg (List.take p.length) hs; simp only [List.take_append_of_le_length hle, List.take_left] at h1; exact (congrArg (· ++ a.drop p.length) h1).trans (List.take_append_drop p.length a)
    · refine ⟨by omega, ⟨p.drop a.length, ?_⟩⟩; have h1 := congrArg (List.take a.length) hs; simp only [List.take_append_of_le_length (show a.length ≤ p.length by omega), List.take_left] at h1; exact (congrArg (· ++ p.drop a.length) h1.symm).trans (List.take_append_drop a.length p)
  have firstMarker_append_some : ∀ {t d : List Nat} {m : Nat}, firstMarker ms t = some m → firstMarker ms (t ++ d) = some m := by
    intro t d m hm; unfold firstMarker at hm ⊢; rw [firstMarkerAux_some] at hm ⊢; obtain ⟨_, hmt, hhm, hlt⟩ := hm
    refine ⟨Nat.zero_le _, by simp only [List.length_append]; omega, ?_, fun j _ hjm => ?_⟩
    · simp only [hasMarkerAt, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.isPrefixOf_iff_prefix] at hhm ⊢; obtain ⟨m₂, hm₂, hpos, s, hs⟩ := hhm; exact ⟨m₂, hm₂, hpos, s ++ d, by rw [List.drop_append_of_le_length (by omega), ← hs, List.append_assoc]⟩
    · rw [Bool.eq_false_iff]; intro hj; have hjf := hlt j (Nat.zero_le _) hjm; simp only [hasMarkerAt, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hj hhm; obtain ⟨m₁, hm₁, hpos₁, hp₁⟩ := hj; obtain ⟨m₂, hm₂, _, hp₂⟩ := hhm
      have hnf : m₁.isPrefixOf (t.drop j) = false := by rw [Bool.eq_false_iff]; intro hp; rw [Bool.eq_false_iff] at hjf; exact hjf (by simp only [hasMarkerAt, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨m₁, hm₁, hpos₁, hp⟩)
      rw [List.drop_append_of_le_length (by omega)] at hp₁; have ⟨hlen, hpr⟩ := prefix_cross hp₁ hnf; rw [List.isPrefixOf_iff_prefix] at hpr hp₂; obtain ⟨r, hr⟩ := hpr; obtain ⟨s₂, hs₂⟩ := hp₂
      have hlen2 : m - j + m₂.length < m₁.length := by have h2 : m₂.length ≤ (t.drop m).length := (by rw [← hs₂]; simp); simp only [List.length_drop] at hlen h2; omega
      exact Bool.false_ne_true (hno m₁ hm₁ m₂ hm₂ (m - j) (by omega) hlen2 ▸ (by rw [List.isPrefixOf_iff_prefix]; exact ⟨s₂ ++ r, by rw [← hr, List.drop_append_of_le_length (by simp only [List.length_drop]; omega), List.drop_drop, show j + (m - j) = m by omega, ← hs₂, List.append_assoc]⟩ : m₂.isPrefixOf (m₁.drop (m - j)) = true))
  have pushChunk_inv : ∀ {t d : List Nat} {st : DetectorState}, DetectorInv ms t st → DetectorInv ms (t ++ d) (pushChunk ms st d) := by
    intro t d st hinv; obtain ⟨hheld, hcase⟩ := hinv; cases hfm : firstMarker ms t with
    | some m => rw [hfm] at hcase; obtain ⟨hcap, hhe, hem⟩ := hcase; have hmt : m < t.length := ((firstMarkerAux_some t 0 m).mp hfm).2.1; refine ⟨by simp [pushChunk, hcap, hhe], ?_⟩; rw [firstMarker_append_some hfm]; simp [pushChunk, hcap, hhe, hem, List.drop_append_of_le_length (Nat.le_of_lt hmt), List.take_append_of_le_length (Nat.le_of_lt hmt)]
    | none =>
      rw [hfm] at hcase; obtain ⟨hcap, hcat, hnp⟩ := hcase; let buf := st.held ++ d; let e := st.emitted.flatten.length
      have htl : t.length = e + st.held.length := by rw [← hcat, List.length_append]
      have htd : t ++ d = st.emitted.flatten ++ buf := by simp [buf, ← List.append_assoc, hcat]
      have htdl : (t ++ d).length = e + buf.length := by rw [htd, List.length_append]
      have hnoPre : ∀ i, i < e → hasMarkerAt ms (t ++ d) i = false := by
        intro i hi; rw [Bool.eq_false_iff]; intro hm; simp only [hasMarkerAt, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hm; obtain ⟨m, hmem, hpos, hp⟩ := hm
        have hnf : m.isPrefixOf (t.drop i) = false := by have h0 := (firstMarkerAux_none t 0).mp hfm i (Nat.zero_le _) (by omega); rw [Bool.eq_false_iff]; intro hpi; rw [Bool.eq_false_iff] at h0; exact h0 (by simp only [hasMarkerAt, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨m, hmem, hpos, hpi⟩)
        rw [List.drop_append_of_le_length (by omega)] at hp; have ⟨hlen, hpr⟩ := prefix_cross hp hnf; exact Bool.false_ne_true (hnp i hi ▸ (by simp only [isProperMarkerPrefix, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨m, hmem, hlen, hpr⟩ : isProperMarkerPrefix ms (t.drop i) = true))
      have hshift : ∀ j, hasMarkerAt ms (t ++ d) (e + j) = hasMarkerAt ms buf j := fun j => by have hd : (t ++ d).drop (e + j) = buf.drop j := (by rw [htd, List.drop_append]; simp [e]); simp only [hasMarkerAt, hd]
      cases hfb : firstMarker ms buf with
      | some atIdx =>
        have hbuf := (firstMarkerAux_some buf 0 atIdx).mp hfb; have hfb' : firstMarker ms (st.held ++ d) = some atIdx := hfb
        have hfm' : firstMarker ms (t ++ d) = some (e + atIdx) := by unfold firstMarker; rw [firstMarkerAux_some]; refine ⟨Nat.zero_le _, by omega, by rw [hshift]; exact hbuf.2.2.1, fun j _ hje => ?_⟩; by_cases hj : j < e; exact hnoPre j hj; rw [show j = e + (j - e) by omega, hshift]; exact hbuf.2.2.2 (j - e) (Nat.zero_le _) (by omega)
        refine ⟨by simp [pushChunk, hcap, hfb'], ?_⟩; rw [hfm']; simp only [pushChunk, hcap, hfb', pushEmit_flatten]
        exact ⟨congrArg some (by rw [htd, List.drop_append, List.drop_eq_nil_of_le (Nat.le_add_right e atIdx), List.nil_append, Nat.add_sub_cancel_left] : (t ++ d).drop (e + atIdx) = buf.drop atIdx).symm, trivial, (by rw [htd, List.take_append, List.take_of_length_le (Nat.le_add_right e atIdx), Nat.add_sub_cancel_left] : (t ++ d).take (e + atIdx) = st.emitted.flatten ++ buf.take atIdx).symm⟩
      | none =>
        have hfb' : firstMarker ms (st.held ++ d) = none := hfb; have hkle := markerPrefixLenAux_le buf (min (maxHeldBytes ms) buf.length)
        have hfm' : firstMarker ms (t ++ d) = none := by unfold firstMarker; rw [firstMarkerAux_none]; intro j _ hjt; by_cases hj : j < e; exact hnoPre j hj; rw [show j = e + (j - e) by omega, hshift]; exact (firstMarkerAux_none buf 0).mp hfb (j - e) (Nat.zero_le _) (by omega)
        have hkeep : markerPrefixLen ms buf ≤ maxHeldBytes ms ∧ markerPrefixLen ms buf ≤ buf.length := by unfold markerPrefixLen; omega
        refine ⟨by simp only [pushChunk, hcap, hfb']; change (buf.drop (buf.length - markerPrefixLen ms buf)).length ≤ maxHeldBytes ms; rw [List.length_drop]; omega, ?_⟩
        rw [hfm']; simp only [pushChunk, hcap, hfb', pushEmit_flatten]; refine ⟨trivial, by rw [List.append_assoc, List.take_append_drop, ← htd], fun i hi => ?_⟩
        change i < (st.emitted.flatten ++ buf.take (buf.length - markerPrefixLen ms buf)).length at hi; rw [List.length_append, List.length_take] at hi
        by_cases hie : i < e
        · rw [Bool.eq_false_iff]; intro hpr; simp only [isProperMarkerPrefix, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.isPrefixOf_iff_prefix] at hpr; obtain ⟨m, hmem, hlen, s, hs⟩ := hpr; rw [List.drop_append_of_le_length (by omega)] at hs hlen
          exact Bool.false_ne_true (hnp i hie ▸ (by simp only [isProperMarkerPrefix, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.isPrefixOf_iff_prefix]; exact ⟨m, hmem, by simp only [List.length_append] at hlen; omega, d ++ s, by rw [← List.append_assoc, hs]⟩ : isProperMarkerPrefix ms (t.drop i) = true))
        · rw [show (t ++ d).drop i = buf.drop (i - e) by rw [htd, List.drop_append, List.drop_eq_nil_of_le (show e ≤ i by omega), List.nil_append]]; exact markerPrefixLen_max buf (i - e) (by omega)
  have runChunks_inv : DetectorInv ms chunks.flatten (runChunks ms chunks) := by
    suffices ∀ (cs : List (List Nat)) (t : List Nat) (st : DetectorState), DetectorInv ms t st → DetectorInv ms (t ++ cs.flatten) (cs.foldl (pushChunk ms) st) by simpa [runChunks] using this chunks [] DetectorState.init ⟨by simp [DetectorState.init], by simp [DetectorState.init, firstMarker, firstMarkerAux]⟩
    intro cs; induction cs with | nil => intro t st h; simpa using h | cons c cs ih => intro t st h; simpa [List.append_assoc] using ih (t ++ c) (pushChunk ms st c) (pushChunk_inv h)
  have ⟨_, hcase⟩ := runChunks_inv; simp only [detectAll, hen, ↓reduceIte, nonStreamCalls, nonStreamFinish, specContent]
  cases hfm : firstMarker ms chunks.flatten with | none => rw [hfm] at hcase; simp [finishDetector, hcase.1, pushEmit_flatten, hcase.2.1] | some m => rw [hfm] at hcase; simp only [finishDetector, hcase.1]; split <;> rename_i he; rw [List.isEmpty_iff] at he; simp [he, hcase.2.2, List.take_append_drop]; simp [hcase.2.2]
theorem parsed_call_never_in_content {α : Type} (ms : List (List Nat)) (hno : NoNestedMarker ms) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) (m : Nat) (hm : firstMarker ms chunks.flatten = some m) (hcalls : (detectAll ms parse g req chunks).calls ≠ []) : (detectAll ms parse g req chunks).content.flatten = chunks.flatten.take m := by
  cases hen : streamToolsEnabled req with
  | false => simp [detectAll, hen] at hcalls
  | true => have ⟨hc, _, hct⟩ := detectAll_spec ms hno parse g req chunks hen; simp only [specContent, nonStreamCalls, hm] at hc hct; rw [hc] at hcalls; simpa [show (parse (chunks.flatten.drop m)).isEmpty = false by cases h : parse (chunks.flatten.drop m) <;> simp_all] using hct
theorem stream_nonstream_parity {α : Type} (ms : List (List Nat)) (hno : NoNestedMarker ms) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) (hen : streamToolsEnabled req = true) : (detectAll ms parse g req chunks).calls = nonStreamCalls ms parse chunks.flatten ∧ (detectAll ms parse g req chunks).finish = nonStreamFinish ms parse g chunks.flatten := let ⟨hc, hf, _⟩ := detectAll_spec ms hno parse g req chunks hen; ⟨hc, hf⟩
theorem split_independence {α : Type} (ms : List (List Nat)) (hno : NoNestedMarker ms) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (P Q : List (List Nat)) (hflat : P.flatten = Q.flatten) : let rP := detectAll ms parse g req P; let rQ := detectAll ms parse g req Q; rP.content.flatten = rQ.content.flatten ∧ rP.calls = rQ.calls ∧ rP.finish = rQ.finish := by
  cases hen : streamToolsEnabled req with | false => simp [detectAll, hen, hflat] | true => have ⟨cP, fP, tP⟩ := detectAll_spec ms hno parse g req P hen; have ⟨cQ, fQ, tQ⟩ := detectAll_spec ms hno parse g req Q hen; exact ⟨by rw [tP, tQ, hflat], by rw [cP, cQ, hflat], by rw [fP, fQ, hflat]⟩
theorem no_text_lost_without_calls {α : Type} (ms : List (List Nat)) (hno : NoNestedMarker ms) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) (hcalls : (detectAll ms parse g req chunks).calls = []) : (detectAll ms parse g req chunks).content.flatten = chunks.flatten := by
  cases hen : streamToolsEnabled req with | false => simp [detectAll, hen] | true => have ⟨hc, _, hct⟩ := detectAll_spec ms hno parse g req chunks hen; cases hfm : firstMarker ms chunks.flatten with | none => simpa [specContent, hfm] using hct | some m => simp only [nonStreamCalls, hfm] at hc; rw [hc] at hcalls; simpa [specContent, hfm, hcalls] using hct
theorem holdback_bounded (ms : List (List Nat)) (chunks : List (List Nat)) : (runChunks ms chunks).held.length ≤ maxMarkerLen ms - 1 ∧ maxHeldBytes toolCallMarkers = 10 ∧ NoNestedMarker toolCallMarkers := by
  have markerPrefixLenAux_le : ∀ (buf : List Nat) (n : Nat), markerPrefixLenAux ms buf n ≤ n := by
    intro buf n; induction n with | zero => exact Nat.le_refl 0 | succ k ih => unfold markerPrefixLenAux; split <;> omega
  refine ⟨?_, rfl, fun m₁ h₁ m₂ h₂ k hk hlt => by simp only [toolCallMarkers, List.mem_cons, List.not_mem_nil, or_false] at h₁ h₂; rcases h₁ with rfl | rfl <;> rcases h₂ with rfl | rfl <;> simp at hlt <;> omega⟩
  suffices ∀ (cs : List (List Nat)) (st : DetectorState), st.held.length ≤ maxHeldBytes ms → (cs.foldl (pushChunk ms) st).held.length ≤ maxHeldBytes ms from this chunks DetectorState.init (by simp [DetectorState.init])
  intro cs; induction cs with | nil => intro st h; exact h | cons c cs ih => intro st h; apply ih; unfold pushChunk; cases st.captured with | some _ => exact h | none => dsimp only; split; simp; simp only [List.length_drop]; have := markerPrefixLenAux_le (st.held ++ c) (min (maxHeldBytes ms) (st.held ++ c).length); unfold markerPrefixLen; omega
theorem no_tools_or_none_passthrough {α : Type} (ms : List (List Nat)) (parse : List Nat → List α) (g : FinishReason) (req : StreamRequest) (chunks : List (List Nat)) (hdis : req.hasTools = false ∨ req.toolChoice = some .none) : detectAll ms parse g req chunks = passthroughBaseline g chunks := by unfold detectAll passthroughBaseline streamToolsEnabled; rcases hdis with h | h <;> simp [h]
end ProvableContracts.Theorems.Inference.ServeStreamToolCalls
