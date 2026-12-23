import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Ring
/-! # Self-Supervised Views, Coreset Selection, and Progressive Distillation -/
namespace ProvableContracts.Autograd
/-! ## 3. Rotation -/
def rotH (h w r : ℕ) : ℕ := if r % 2 = 1 then w else h
def rotW (h w r : ℕ) : ℕ := if r % 2 = 1 then h else w
def rotXY (h w r y x : ℕ) : ℕ × ℕ := match r % 4 with
  | 0 => (y, x) | 1 => (x, h - 1 - y) | 2 => (h - 1 - y, w - 1 - x) | _ => (w - 1 - x, y)
def rotIdx (h w r c y x : ℕ) := let p := rotXY h w r y x; c * h * w + p.1 * rotW h w r + p.2
def oldRotIdx (h w r c y x : ℕ) := let p := rotXY h w r y x; c * h * w + p.1 * w + p.2
def rotTurn {h w : ℕ} : Fin h × Fin w ≃ Fin w × Fin h where
  toFun p := (p.2, ⟨h - 1 - p.1.val, by have := p.1.isLt; omega⟩)
  invFun q := (⟨h - 1 - q.2.val, by have := q.2.isLt; omega⟩, q.1)
  left_inv p := Prod.ext (Fin.ext (by dsimp; have := p.1.isLt; omega)) rfl
  right_inv q := Prod.ext rfl (Fin.ext (by dsimp; have := q.2.isLt; omega))
private lemma b2_lt {a b y x : ℕ} (hy : y < a) (hx : x < b) : y * b + x < a * b :=
  Nat.lt_of_lt_of_le (by rw [Nat.succ_mul]; omega) (Nat.mul_le_mul_right b hy)
private lemma divmod_inj {b q₁ q₂ r₁ r₂ : ℕ} (h₁ : r₁ < b) (h₂ : r₂ < b)
    (e : q₁ * b + r₁ = q₂ * b + r₂) : q₁ = q₂ ∧ r₁ = r₂ :=
  have hq := le_antisymm (not_lt.mp fun h => by have := b2_lt h h₂; omega)
    (not_lt.mp fun h => by have := b2_lt h h₁; omega)
  ⟨hq, by subst hq; omega⟩
/-- `self_supervised.rs` (`RotationPrediction::rotate`): four clockwise quarter turns (swapping
`h × w ↔ w × h` each time) return every pixel to its place. No hypotheses. -/
theorem rotTurn_four {h w : ℕ} : ∀ p : Fin h × Fin w, rotTurn (rotTurn (rotTurn (rotTurn p))) = p
  | ⟨⟨y, hy⟩, ⟨x, hx⟩⟩ => by refine Prod.ext (Fin.ext ?_) (Fin.ext ?_) <;> dsimp [rotTurn] <;> omega
def rotTurnN : ℕ → ℕ → ℕ → ℕ → ℕ → ℕ × ℕ
  | 0, _, _, y, x => (y, x)
  | k + 1, h, w, y, x => let p := rotXY h w 1 y x; rotTurnN k w h p.1 p.2
private lemma rotTurnN_eq_rotXY :
    ∀ r h w y x, y < h → x < w → rotXY h w r y x = rotTurnN r h w y x
  | 0, _, _, _, _, _, _ => rfl
  | 1, _, _, _, _, _, _ => rfl
  | 2, _, _, _, _, _, _ => rfl
  | 3, _, _, _, _, hy, _ => by simp [rotTurnN, rotXY]; omega
  | r + 4, h, w, y, x, hy, hx => by
    have h4 : rotTurnN (r + 4) h w y x =
        rotTurnN r h w (rotTurnN 4 h w y x).1 (rotTurnN 4 h w y x).2 := rfl
    have h4id : rotTurnN 4 h w y x = (y, x) := by
      simp [rotTurnN, rotXY]; exact ⟨by omega, by omega⟩
    rw [h4, h4id]; dsimp only; rw [← rotTurnN_eq_rotXY r h w y x hy hx]
    simp only [rotXY, show (r + 4) % 4 = r % 4 by omega]
/-- `self_supervised.rs` (`RotationPrediction::rotate`): for all `h, w, r` and in-bounds `(y, x)`
(`hy : y < h`, `hx : x < w`; OOB saturates `ℕ` subtraction), `rotXY h w r y x` equals `r` clockwise
quarter turns (`rotTurnN r`, swapping `(h,w)↔(w,h)` each time, covering `r = 0` and `% 4` wrap),
one quarter turn matches `rotTurn`, and four quarter turns return `(y, x)`. -/
theorem rotXY_quarter_turns (h w r y x : ℕ) (hy : y < h) (hx : x < w) :
    rotXY h w r y x = rotTurnN r h w y x ∧
    rotXY h w 1 y x =
      ((rotTurn (Fin.mk y hy, Fin.mk x hx)).1.val, (rotTurn (Fin.mk y hy, Fin.mk x hx)).2.val) ∧
    rotTurnN 4 h w y x = (y, x) := by
  refine ⟨rotTurnN_eq_rotXY r h w y x hy hx, rfl, ?_⟩
  simp [rotTurnN, rotXY]; exact ⟨by omega, by omega⟩
example : rotXY 2 3 5 0 1 = rotTurnN 5 2 3 0 1 ∧ rotTurnN 4 2 3 0 1 = (0, 1) :=
  let h := rotXY_quarter_turns 2 3 5 0 1 (by decide) (by decide)
  ⟨h.1, h.2.2⟩
/-- `self_supervised.rs` (`RotationPrediction::rotate`): for all `h, w, c, r` (`image.len() ==
c*h*w`; shorter panics), odd turns swap to `w × h`, `(ny, nx)` stays in-bounds, `rotIdx < c*(h*w)`
(`if dst_idx < len` always holds), and flat indexing is a bijection on `Fin (c * (h * w))`. -/
theorem rotFlat_spec (h w c r : ℕ) : (r % 2 = 1 → rotH h w r = w ∧ rotW h w r = h) ∧
    (∀ y < h, ∀ x < w, (rotXY h w r y x).1 < rotH h w r ∧ (rotXY h w r y x).2 < rotW h w r) ∧
    (∀ ch < c, ∀ y < h, ∀ x < w, rotIdx h w r ch y x < c * (h * w)) ∧
    ∃ f : Fin (c * (h * w)) ≃ Fin (c * (h * w)), ∀ (ch : Fin c) (y : Fin h) (x : Fin w)
      (hsrc : ch.val * h * w + y.val * w + x.val < c * (h * w)),
      (f ⟨ch.val * h * w + y.val * w + x.val, hsrc⟩).val = rotIdx h w r ch.val y.val x.val := by
  have hr : r % 4 = 0 ∨ r % 4 = 1 ∨ r % 4 = 2 ∨ r % 4 = 3 := by omega
  have hdhw : rotH h w r * rotW h w r = h * w :=
    if h1 : r % 2 = 1 then by simp [rotH, rotW, h1, Nat.mul_comm] else by simp [rotH, rotW, h1]
  have hxy : ∀ {y x : ℕ}, y < h → x < w →
      (rotXY h w r y x).1 < rotH h w r ∧ (rotXY h w r y x).2 < rotW h w r := fun hy hx => by
    have h2 : r % 2 = (r % 4) % 2 := by omega
    rcases hr with h4 | h4 | h4 | h4 <;> simp [rotXY, rotH, rotW, h2, h4] <;> omega
  have mkE : ∀ a b (hab : a * b = h * w) (g : Fin h × Fin w → Fin a × Fin b),
      Function.Injective g → ∃ e : Fin c × Fin h × Fin w ≃ Fin (c * (h * w)),
        ∀ p, (e p).val = p.1.val * h * w + (g p.2).1.val * b + (g p.2).2.val := fun a b hab g hg =>
      let m : Fin c × Fin h × Fin w → Fin (c * (h * w)) := fun p =>
        ⟨p.1.val * h * w + (g p.2).1.val * b + (g p.2).2.val, by
          rw [Nat.mul_assoc, Nat.add_assoc, ← hab]
          exact b2_lt p.1.isLt (b2_lt (g p.2).1.isLt (g p.2).2.isLt)⟩
      ⟨Equiv.ofBijective m ((Fintype.bijective_iff_injective_and_card m).mpr ⟨fun p₁ p₂ e => by
        have hv := congrArg Fin.val e; dsimp only [m] at hv
        rw [Nat.mul_assoc, Nat.add_assoc, Nat.mul_assoc, Nat.add_assoc, ← hab] at hv
        obtain ⟨hc, hr'⟩ := divmod_inj (b2_lt (g p₁.2).1.isLt (g p₁.2).2.isLt)
          (b2_lt (g p₂.2).1.isLt (g p₂.2).2.isLt) hv
        obtain ⟨h1, h2⟩ := divmod_inj (g p₁.2).2.isLt (g p₂.2).2.isLt hr'
        exact Prod.ext (Fin.ext hc) (hg (Prod.ext (Fin.ext h1) (Fin.ext h2))), by simp⟩),
       fun _ => rfl⟩
  obtain ⟨eS, hS⟩ := mkE h w rfl id fun _ _ h => h
  obtain ⟨eD, hD⟩ := mkE (rotH h w r) (rotW h w r) hdhw
    (fun p => (⟨_, (hxy p.1.isLt p.2.isLt).1⟩, ⟨_, (hxy p.1.isLt p.2.isLt).2⟩)) fun p₁ p₂ e => by
      have hrc : rotXY h w r p₁.1.val p₁.2.val = rotXY h w r p₂.1.val p₂.2.val :=
        Prod.ext (congrArg (fun q => q.1.val) e) (congrArg (fun q => q.2.val) e)
      have := p₁.1.isLt; have := p₁.2.isLt; have := p₂.1.isLt; have := p₂.2.isLt
      rcases hr with h4 | h4 | h4 | h4 <;> simp only [rotXY, h4, Prod.mk.injEq] at hrc <;>
        exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
  exact ⟨fun h1 => by simp [rotH, rotW, h1], fun _ hy _ hx => hxy hy hx,
    fun ch hc y hy x hx => by
      dsimp only [rotIdx]; rw [Nat.mul_assoc, Nat.add_assoc, ← hdhw]
      exact b2_lt hc (b2_lt (hxy hy hx).1 (hxy hy hx).2),
    eS.symm.trans eD, fun ch y x hsrc => by
      rw [show (⟨_, hsrc⟩ : Fin _) = eS (ch, y, x) from Fin.ext (hS (ch, y, x)).symm,
        Equiv.trans_apply, Equiv.symm_apply_apply, hD]; rfl⟩
/-- Old `RotationPrediction::rotate` (`self_supervised.rs`) used `ny*w+nx`: `h=2,w=3,r=1,c=2`
collides `(0,1,2)` & `(1,1,0)` at `6<12` (`c=1` drops `6≥6`; `h=3,w=2,c=1` collides at `2`). -/
theorem oldRotIdx_collision : oldRotIdx 2 3 1 0 1 2 = 6 ∧ oldRotIdx 2 3 1 1 1 0 = 6 ∧
    oldRotIdx 3 2 1 0 0 0 = 2 ∧ oldRotIdx 3 2 1 0 2 1 = 2 := by decide
/-! ## 4. Jigsaw -/
def lSwap (l : List ℕ) (i j : ℕ) : List ℕ :=
  if hi : i < l.length then if hj : j < l.length then (l.set i l[j]).set j l[i] else l else l
def fyLoop (pick : ℕ → ℕ) : ℕ → List ℕ → List ℕ
  | i + 2, l => fyLoop pick (i + 1) (lSwap l (i + 1) (pick (i + 1))) | _, l => l
def fy (n : ℕ) (pick : ℕ → ℕ) : List ℕ := fyLoop pick n (List.range n)
def dedup {α : Type*} [DecidableEq α] (cs : List α) : List α :=
  cs.foldl (fun a x => if x ∈ a then a else a ++ [x]) []
def apPerm {α : Type*} (patches : ℕ → α) (p : List ℕ) : List α := p.map patches
def recPatch {α : Type*} (p : List ℕ) (sh : List α) (k : ℕ) : Option α :=
  ((p.zip sh).find? fun q => q.1 == k).map Prod.snd
private lemma count_set_add : ∀ (l : List ℕ) k v a (hk : k < l.length),
    (l.set k v).count a + (if l[k] = a then 1 else 0) = l.count a + (if v = a then 1 else 0)
  | [], _, _, _, hk => by simp at hk
  | x :: xs, 0, v, a, _ => by
    simp only [List.set_cons_zero, List.getElem_cons_zero, List.count_cons]
    by_cases hx : x = a <;> by_cases hv : v = a <;> simp [hx, hv]
  | x :: xs, k + 1, v, a, hk => by
    simp only [List.set_cons_succ, List.count_cons, List.getElem_cons_succ]
    have ih := count_set_add xs k v a (Nat.lt_of_succ_lt_succ hk)
    by_cases hka : xs[k]'(Nat.lt_of_succ_lt_succ hk) = a
    · simp only [if_pos hka] at ih ⊢; omega
    · simp only [if_neg hka] at ih ⊢; omega
private lemma lSwap_perm (xs : List ℕ) (i j : ℕ) : (lSwap xs i j).Perm xs := by
  unfold lSwap; by_cases hi : i < xs.length
  · by_cases hj : j < xs.length
    · rw [dif_pos hi, dif_pos hj, List.perm_iff_count]; intro a
      have h1 := count_set_add xs i xs[j] a hi
      have h2 := count_set_add (xs.set i xs[j]) j xs[i] a (by simpa using hj)
      rw [show (xs.set i xs[j])[j]'(by simpa using hj) = xs[j] from
        if h : i = j then by subst h; simp else by rw [List.getElem_set_ne h]] at h2; omega
    · rw [dif_pos hi, dif_neg hj]
  · rw [dif_neg hi]
private lemma fyLoop_perm (pick : ℕ → ℕ) : ∀ m xs, (fyLoop pick m xs).Perm xs
  | 0, _ => List.Perm.refl _
  | 1, _ => List.Perm.refl _
  | m + 2, xs => (fyLoop_perm pick (m + 1) _).trans (lSwap_perm xs (m + 1) (pick (m + 1)))
/-- `self_supervised.rs` (`build_permutations`): any choice function `pick` gives a permutation of
`List.range n`. No hypotheses (outer `while` termination not covered). -/
theorem fisherYates_perm (n : ℕ) (pick : ℕ → ℕ) : (fy n pick).Perm (List.range n) :=
  fyLoop_perm pick n (List.range n)
private lemma nodup_snoc {α : Type*} {x : α} :
    ∀ {l : List α}, l.Nodup → x ∉ l → (l ++ [x]).Nodup
  | [], _, _ => List.nodup_cons.mpr ⟨by simp, List.nodup_nil⟩
  | y :: ys, hnd, hxn => by
    obtain ⟨hy, hys⟩ := List.nodup_cons.mp hnd
    have hne : y ≠ x := fun e => by subst e; exact hxn List.mem_cons_self
    refine List.nodup_cons.mpr ⟨by simp [hy, hne],
      nodup_snoc hys fun h => hxn (List.mem_cons_of_mem y h)⟩
private lemma dedup_aux {α : Type*} [DecidableEq α] : ∀ (l acc : List α), acc.Nodup →
    (l.foldl (fun a x => if x ∈ a then a else a ++ [x]) acc).Nodup
  | [], _, h => h
  | x :: l, acc, h => by
    simp only [List.foldl_cons]; by_cases hx : x ∈ acc
    · rw [if_pos hx]; exact dedup_aux l acc h
    · rw [if_neg hx]; exact dedup_aux l _ (nodup_snoc h hx)
/-- `self_supervised.rs` (`build_permutations`): `seen.insert` dedup keeps `Nodup` over any
candidates (`while` termination & `num_permutations == 0` panic not covered). -/
theorem dedup_nodup {α : Type*} [DecidableEq α] (cs : List α) : (dedup cs).Nodup :=
  dedup_aux cs [] List.nodup_nil
private lemma dedup_aux_mem {α : Type*} [DecidableEq α] {P : α → Prop} :
    ∀ (l acc : List α), (∀ y ∈ l, P y) → (∀ y ∈ acc, P y) →
      ∀ y ∈ l.foldl (fun a x => if x ∈ a then a else a ++ [x]) acc, P y
  | [], _, _, ha, y, hy => ha y hy
  | x :: l, acc, hl, ha, y, hy => by
    simp only [List.foldl_cons] at hy
    by_cases hx : x ∈ acc
    · rw [if_pos hx] at hy
      exact dedup_aux_mem l acc (fun z hz => hl z (List.mem_cons_of_mem x hz)) ha y hy
    · rw [if_neg hx] at hy
      refine dedup_aux_mem l (acc ++ [x]) (fun z hz => hl z (List.mem_cons_of_mem x hz)) ?_ y hy
      intro z hz; rcases List.mem_append.mp hz with h | h
      · exact ha z h
      · rw [List.mem_singleton.mp h]; exact hl x List.mem_cons_self
/-- `self_supervised.rs` (`build_permutations`): for any list of choice functions `picks`,
`dedup (picks.map (fy n))` is `Nodup` and every member is a `Perm` of `List.range n`, so
`jigsaw_label_spec` applies to every permutation in the list. No hypotheses. -/
theorem buildPerms_spec (n : ℕ) (picks : List (ℕ → ℕ)) :
    (dedup (picks.map (fy n))).Nodup ∧ ∀ p ∈ dedup (picks.map (fy n)), p.Perm (List.range n) :=
  ⟨dedup_nodup _, fun p hp => dedup_aux_mem (P := fun q => q.Perm (List.range n))
    (picks.map (fy n)) [] (fun q hq => by
      obtain ⟨f, _, rfl⟩ := List.mem_map.mp hq; exact fisherYates_perm n f)
    (fun _ h => by simp at h) p hp⟩
private lemma recPatch_mem {α : Type*} (patches : ℕ → α) (k : ℕ) :
    ∀ p : List ℕ, k ∈ p → recPatch p (apPerm patches p) k = some (patches k)
  | [], hm => by simp at hm
  | x :: xs, hm => by
    by_cases hxk : x = k
    · subst hxk; simp [recPatch, apPerm]
    · simpa [recPatch, apPerm, beq_eq_false_iff_ne.mpr hxk] using
        recPatch_mem patches k xs ((List.mem_cons.mp hm).resolve_left (Ne.symm hxk))
private lemma map_inj_on {α : Type*} {n : ℕ} {f : ℕ → α}
    (hf : ∀ a < n, ∀ b < n, f a = f b → a = b) : ∀ {xs ys : List ℕ},
    (∀ x ∈ xs, x < n) → (∀ y ∈ ys, y < n) → xs.map f = ys.map f → xs = ys
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h
  | x :: xs, y :: ys, hx, hy, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    exact congrArg₂ List.cons (hf x (hx x List.mem_cons_self) y (hy y List.mem_cons_self) h.1)
      (map_inj_on hf (fun a ha => hx a (List.mem_cons_of_mem x ha))
        (fun b hb => hy b (List.mem_cons_of_mem y hb)) h.2)
private lemma nodup_getElem_inj {α : Type*} : ∀ {l : List α}, l.Nodup →
    ∀ {i j} (hi : i < l.length) (hj : j < l.length), l[i] = l[j] → i = j
  | [], _, _, _, hi, _, _ => by simp at hi
  | _ :: _, _, 0, 0, _, _, _ => rfl
  | _ :: _, hnd, 0, j + 1, _, hj, h => by
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at h
    exact absurd (by rw [h]; exact List.getElem_mem (Nat.lt_of_succ_lt_succ hj))
      (List.nodup_cons.mp hnd).1
  | _ :: _, hnd, i + 1, 0, hi, _, h => by
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at h
    exact absurd (by rw [← h]; exact List.getElem_mem (Nat.lt_of_succ_lt_succ hi))
      (List.nodup_cons.mp hnd).1
  | _ :: _, hnd, i + 1, j + 1, hi, hj, h =>
    congrArg Nat.succ (nodup_getElem_inj (List.nodup_cons.mp hnd).2
      (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj) (by simpa using h))
/-- `self_supervised.rs` (`JigsawPuzzle::generate_task`, `permutation`): for `Nodup` perms of `0..n`
(`hnodup`, `hperm`; `[]` panics, dupes/equal patches fail), recovers patches & separates labels. -/
theorem jigsaw_label_spec {α : Type*} {n : ℕ} (perms : List (List ℕ)) (patches : ℕ → α)
    (hnodup : perms.Nodup) (hperm : ∀ p ∈ perms, p.Perm (List.range n)) :
    (∀ l (hl : l < perms.length) k, k < n →
      recPatch perms[l] (apPerm patches perms[l]) k = some (patches k)) ∧
    ((∀ a < n, ∀ b < n, patches a = patches b → a = b) → ∀ l₁ l₂ (h₁ : l₁ < perms.length)
      (h₂ : l₂ < perms.length), l₁ ≠ l₂ → apPerm patches perms[l₁] ≠ apPerm patches perms[l₂]) :=
  ⟨fun l hl k hk => recPatch_mem patches k perms[l]
      ((hperm _ (List.getElem_mem hl)).mem_iff.mpr (List.mem_range.mpr hk)),
   fun hinj l₁ l₂ h₁ h₂ hne heq =>
    have hlt : ∀ {l} (hl : l < perms.length), ∀ x ∈ perms[l], x < n := fun hl _ hx =>
      List.mem_range.mp ((hperm _ (List.getElem_mem hl)).mem_iff.mp hx)
    hne (nodup_getElem_inj hnodup h₁ h₂ (map_inj_on hinj (hlt h₁) (hlt h₂) heq))⟩
example : recPatch [[0, 1], [1, 0]][1] (apPerm (· + 10) [[0, 1], [1, 0]][1]) 0 = some 10 ∧
    apPerm (· + 10) [[0, 1], [1, 0]][0] ≠ apPerm (· + 10) [[0, 1], [1, 0]][1] :=
  let h := jigsaw_label_spec (n := 2) [[0, 1], [1, 0]] (· + 10) (by decide) fun p hp =>
    (List.mem_cons.mp hp).elim (fun e => by subst e; rfl) fun h => by
      rw [List.mem_singleton.mp h]; exact .swap 0 1 []
  ⟨h.1 1 (by decide) 0 (by decide), h.2 (fun _ _ _ _ => Nat.add_right_cancel) 0 1
    (by decide) (by decide) (by decide)⟩
/-- Old `JigsawPuzzle::generate_task` (`self_supervised.rs`) drew `label` independently of the
shuffle: for `grid_size = 2` (`4 = 2 * 2` patches), valid draws (`∀ i < 4, pick i ≤ i`) yield
distinct shuffles `[0, 1, 2, 3]` and `[1, 2, 3, 0]`, so for every `perm` and `label` some valid
`pick` disagrees with `perm label` (and no `perm` matches all valid draws). No hypotheses. -/
theorem oldJigsaw_ambiguous : apPerm id (fy 4 fun i => i) = [0, 1, 2, 3] ∧
    apPerm id (fy 4 fun _ => 0) = [1, 2, 3, 0] ∧
    (∀ (perm : ℕ → List ℕ) (label : ℕ),
      ∃ pick : ℕ → ℕ, (∀ i < 4, pick i ≤ i) ∧ apPerm id (fy 4 pick) ≠ perm label) ∧
    ¬ ∃ perm : ℕ → List ℕ, ∀ (label : ℕ) (pick : ℕ → ℕ),
      (∀ i < 4, pick i ≤ i) → apPerm id (fy 4 pick) = perm label := by
  have h1 : apPerm id (fy 4 fun i => i) = [0, 1, 2, 3] := by decide
  have h2 : apPerm id (fy 4 fun _ => 0) = [1, 2, 3, 0] := by decide
  have hne : ([0, 1, 2, 3] : List ℕ) ≠ [1, 2, 3, 0] := by decide
  have hex : ∀ (perm : ℕ → List ℕ) (label : ℕ),
      ∃ pick : ℕ → ℕ, (∀ i < 4, pick i ≤ i) ∧ apPerm id (fy 4 pick) ≠ perm label := by
    intro perm label
    by_cases he : perm label = [0, 1, 2, 3]
    · exact ⟨fun _ => 0, fun _ _ => Nat.zero_le _, by rw [h2, he]; exact hne.symm⟩
    · exact ⟨fun i => i, fun _ _ => le_rfl, by rw [h1]; exact Ne.symm he⟩
  refine ⟨h1, h2, hex, fun ⟨perm, hp⟩ => ?_⟩
  obtain ⟨pick, hbd, hdiff⟩ := hex perm 0
  exact hdiff (hp 0 pick hbd)
/-! ## 5. Coreset -/
def rmAt : List ℕ → ℕ → Option (ℕ × List ℕ)
  | [], _ => none | x :: xs, 0 => some (x, xs)
  | x :: xs, i + 1 => (rmAt xs i).map fun p => (p.1, x :: p.2)
def csAvail (n : ℕ) (lab : List ℕ) := (List.range n).filter fun i => decide (i ∉ lab)
def csLoop (pick : List ℕ → List ℕ → ℕ) : ℕ → List ℕ → List ℕ → List ℕ
  | 0, _, s => s | r + 1, av, s => match rmAt av (pick av s) with
    | none => s | some (ch, av') => csLoop pick r av' (s ++ [ch])
def csRun (dec : Bool) (n k : ℕ) (lab : List ℕ) (pick : List ℕ → List ℕ → ℕ) :=
  if n = 0 ∨ k = 0 then [] else match csAvail n lab with
  | [] => [] | a :: rest =>
    (if lab = [] then csLoop pick
        (match dec with | true => min k (a :: rest).length - 1 | false => min k (a :: rest).length)
        rest [a]
     else csLoop pick (min k (a :: rest).length) (a :: rest) lab).filter fun i => decide (i ∉ lab)
private lemma filter_keep (p : ℕ → Bool) : ∀ l : List ℕ, (∀ x ∈ l, p x = true) → l.filter p = l
  | [], _ => rfl
  | x :: xs, h => by
    simp [h x List.mem_cons_self, filter_keep p xs fun y hy => h y (List.mem_cons_of_mem x hy)]
private lemma filter_drop (p : ℕ → Bool) : ∀ l : List ℕ, (∀ x ∈ l, p x = false) → l.filter p = []
  | [], _ => rfl
  | x :: xs, h => by
    simp [h x List.mem_cons_self, filter_drop p xs fun y hy => h y (List.mem_cons_of_mem x hy)]
private lemma rmAt_spec : ∀ (l : List ℕ) i, i < l.length → l.Nodup →
    ∃ a r, rmAt l i = some (a, r) ∧ r.length + 1 = l.length ∧
      r.Nodup ∧ a ∈ l ∧ a ∉ r ∧ ∀ y ∈ r, y ∈ l
  | [], _, hi, _ => by simp at hi
  | x :: xs, 0, _, hnd => by
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hnd
    exact ⟨x, xs, rfl, rfl, hxs, List.mem_cons_self, hx, fun _ => List.mem_cons_of_mem x⟩
  | x :: xs, i + 1, hi, hnd => by
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hnd
    obtain ⟨a, r, hm, hl, hr, ha, har, hs⟩ := rmAt_spec xs i (by simpa using hi) hxs
    refine ⟨a, x :: r, by simp [rmAt, hm], by simp [hl],
      List.nodup_cons.mpr ⟨fun h => hx (hs x h), hr⟩, List.mem_cons_of_mem x ha, ?_, ?_⟩
    · intro h; rcases List.mem_cons.mp h with rfl | h'
      · exact hx ha
      · exact har h'
    · intro y hy; rcases List.mem_cons.mp hy with rfl | h'
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem x (hs y h')
private lemma csLoop_spec (pick : List ℕ → List ℕ → ℕ)
    (hpick : ∀ a s, 0 < a.length → pick a s < a.length) :
    ∀ r av sel, r ≤ av.length → av.Nodup → ∃ ex, csLoop pick r av sel = sel ++ ex ∧
      ex.length = r ∧ ex.Nodup ∧ ∀ x ∈ ex, x ∈ av
  | 0, _, s, _, _ => ⟨[], by simp [csLoop], rfl, List.nodup_nil, by simp⟩
  | r + 1, av, sel, hle, hnd => by
    obtain ⟨ch, av', hm, hl, hnd', hch, hch', hsub⟩ :=
      rmAt_spec av (pick av sel) (hpick av sel (by omega)) hnd
    obtain ⟨ex, he, hxl, hxnd, hxs⟩ := csLoop_spec pick hpick r av' (sel ++ [ch]) (by omega) hnd'
    exact ⟨ch :: ex, by simp [csLoop, hm, he], by simp [hxl],
      List.nodup_cons.mpr ⟨fun h => hch' (hxs ch h), hxnd⟩, fun x hx =>
        (List.mem_cons.mp hx).elim (fun e => by subst e; exact hch) fun h => hsub x (hxs x h)⟩
/-- `active_learning.rs` (`CoreSetSelection::select`): for in-bounds `pick` (`hpick`; OOB panics),
gives `Nodup` unlabeled `< n`, len `min k |avail|` (`[]` if `n=0∨k=0`; `min k n` if `lab=[]`). -/
theorem coresetSelect_spec (n k : ℕ) (lab : List ℕ) (pick : List ℕ → List ℕ → ℕ)
    (hpick : ∀ a s, 0 < a.length → pick a s < a.length) :
    (csRun true n k lab pick).length = min k (csAvail n lab).length ∧
      (csRun true n k lab pick).Nodup ∧
      (∀ x ∈ csRun true n k lab pick, x < n ∧ x ∉ lab) ∧
      (lab = [] → (csRun true n k lab pick).length = min k n) := by
  have hnil : lab = [] → (csAvail n lab).length = n := by rintro rfl; simp [csAvail]
  have hnd : (csAvail n lab).Nodup :=
    List.Nodup.sublist List.filter_sublist (by simp [List.nodup_range])
  have hmem : ∀ x ∈ csAvail n lab, x < n ∧ x ∉ lab := fun _ h => by simpa [csAvail] using h
  unfold csRun; by_cases hnk : n = 0 ∨ k = 0
  · rw [if_pos hnk]; have hm : min k (csAvail n lab).length = 0 :=
      hnk.elim (fun h => by simp [h, csAvail]) (fun h => by simp [h])
    exact ⟨hm.symm, List.nodup_nil, fun _ h => by simp at h, fun hl => by rw [← hnil hl, hm]; rfl⟩
  · rw [if_neg hnk]; have hk0 : k ≠ 0 := fun h => hnk (Or.inr h)
    cases hav : csAvail n lab with
    | nil => refine ⟨by simp, List.nodup_nil, fun _ h => by simp at h, fun hl => ?_⟩
             rw [show n = 0 by rw [← hnil hl, hav]; rfl]; simp
    | cons a rest =>
      dsimp only
      rw [hav] at hnd; obtain ⟨hanr, hrnd⟩ := List.nodup_cons.mp hnd
      by_cases hlab : lab = []
      · rw [if_pos hlab]; simp only [List.length_cons]
        have := Nat.le_min.mpr (⟨Nat.pos_of_ne_zero hk0, Nat.succ_pos _⟩ :
          1 ≤ k ∧ 1 ≤ rest.length + 1)
        obtain ⟨x, e, l, d, s⟩ := csLoop_spec pick hpick (min k (rest.length + 1) - 1) rest [a]
          (by have := Nat.min_le_right k (rest.length + 1); omega) hrnd
        rw [e, filter_keep (fun i => decide (i ∉ lab)) ([a] ++ x) fun _ _ => by simp [hlab]]
        refine ⟨by simp [l]; omega, List.nodup_cons.mpr ⟨fun h => hanr (s a h), d⟩, ?_, ?_⟩
        · intro y hy; apply hmem y; rw [hav]
          rcases List.mem_cons.mp hy with rfl | h
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem a (s y h)
        · intro h; rw [← hnil h, hav]; simp [l]; omega
      · rw [if_neg hlab]
        obtain ⟨ex, he, hxl, hxnd, hxs⟩ := csLoop_spec pick hpick (min k (a :: rest).length)
          (a :: rest) lab (Nat.min_le_right _ _) (List.nodup_cons.mpr ⟨hanr, hrnd⟩)
        rw [he, List.filter_append,
          filter_drop (fun i => decide (i ∉ lab)) lab fun _ h => by simp [h],
          List.nil_append, filter_keep (fun i => decide (i ∉ lab)) ex fun x hx =>
            decide_eq_true (hmem x (by rw [hav]; exact hxs x hx)).2]
        exact ⟨hxl, hxnd, fun x hx => hmem x (by rw [hav]; exact hxs x hx), fun h => absurd h hlab⟩
example : (csRun true 5 2 [1] fun _ _ => 0).length = 2 ∧
    (csRun true 5 2 [] fun _ _ => 0).length = 2 :=
  ⟨by rw [(coresetSelect_spec 5 2 [1] (fun _ _ => 0) fun _ _ h => h).1]; decide,
   by rw [(coresetSelect_spec 5 2 [] (fun _ _ => 0) fun _ _ h => h).2.2.2 rfl]; decide⟩
/-- Old `CoreSetSelection::select` (`active_learning.rs`) forgot to decrement `remaining` after
seeding (`lab = []`): `n = 5, k = 2` gives `3 = k + 1` (old) vs `2` (repaired). -/
theorem oldCoreset_extra : (csRun false 5 2 [] fun _ _ => 0).length = 3 ∧
    (csRun true 5 2 [] fun _ _ => 0).length = 2 := by decide
/-! ## 6. Progressive distillation -/
def canHalve (t cur : ℕ) : Bool := decide (t < cur)
def hStep (t cur : ℕ) : ℕ := if t < cur then max (cur / 2) t else cur
def hRounds (t cur : ℕ) : ℕ → ℕ | 0 => cur | r + 1 => hRounds t (hStep t cur) r
def oldCanHalve (t cur : ℕ) : Bool := decide (t * 2 < cur)
def oldHStep (t cur : ℕ) : ℕ := if t < cur then cur / 2 else cur
/-- `distillation.rs` (`halve_steps`): `hgt : t < cur` (`new()` checks; else no-op) lowers `cur`,
keeps `≥ t`, and is 2:1 iff `cur` even & `2*t≤cur` (`6→4`,`5→2` not 2:1; `compute_loss` is MSE). -/
theorem halveStep_spec (t cur : ℕ) (hgt : t < cur) : t ≤ hStep t cur ∧ hStep t cur < cur ∧
    (2 * hStep t cur = cur ↔ cur % 2 = 0 ∧ 2 * t ≤ cur) := by
  rw [hStep, if_pos hgt]; by_cases h : cur / 2 ≤ t
  · rw [Nat.max_eq_right h]
    exact ⟨le_rfl, hgt, ⟨fun _ => ⟨by omega, by omega⟩, fun ⟨_, _⟩ => by omega⟩⟩
  · rw [Nat.max_eq_left (by omega)]
    exact ⟨by omega, by omega, ⟨fun _ => ⟨by omega, by omega⟩, fun ⟨_, _⟩ => by omega⟩⟩
example : 4 ≤ hStep 4 8 ∧ hStep 4 8 < 8 ∧ 2 * hStep 4 8 = 8 :=
  let h := halveStep_spec 4 8 (by decide); ⟨h.1, h.2.1, h.2.2.mpr (by decide)⟩
private lemma hRounds_fix (t : ℕ) : ∀ m, hRounds t t m = t
  | 0 => rfl | m + 1 => by simpa [hRounds, hStep] using hRounds_fix t m
private lemma hRounds_reach (t : ℕ) : ∀ d c, t ≤ c → c - t ≤ d → ∀ m, d ≤ m → hRounds t c m = t
  | 0, c, hc, hd, m, _ => by rw [show c = t by omega]; exact hRounds_fix t m
  | d + 1, c, hc, hd, m, hm => by
    by_cases he : c = t
    · rw [he]; exact hRounds_fix t m
    · obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      obtain ⟨h1, h2, _⟩ := halveStep_spec t c (by omega)
      exact hRounds_reach t d (hStep t c) h1 (by omega) m' (by omega)
/-- `distillation.rs` (`should_halve`, `halve_steps`): for `t ≤ cur`, `should_halve = false` iff
`cur = t`, and finitely many rounds reach `t` and stay (`cur < t` stays below). -/
theorem halveRounds_terminates (t cur : ℕ) (hle : t ≤ cur) : (canHalve t cur = false ↔ cur = t) ∧
    ∃ r, ∀ m, r ≤ m → hRounds t cur m = t ∧ canHalve t (hRounds t cur m) = false := by
  refine ⟨by simp [canHalve]; constructor <;> intro _ <;> omega, cur - t, fun m hm => ?_⟩
  have h := hRounds_reach t (cur - t) cur hle le_rfl m hm; exact ⟨h, by simp [h, canHalve]⟩
example : canHalve 4 4 = false ∧ ∃ r, ∀ m, r ≤ m →
    hRounds 4 10 m = 4 ∧ canHalve 4 (hRounds 4 10 m) = false :=
  ⟨(halveRounds_terminates 4 4 le_rfl).1.mpr rfl, (halveRounds_terminates 4 10 (by decide)).2⟩
private lemma one_le_two_pow : ∀ k, 1 ≤ 2 ^ k
  | 0 => le_rfl | k + 1 => by rw [Nat.pow_succ]; have := one_le_two_pow k; omega
private lemma hStep_pow_two (t : ℕ) (ht : 0 < t) (k : ℕ) :
    hStep t (2 ^ (k + 1) * t) = 2 ^ k * t := by
  have hm : 2 ^ (k + 1) * t = 2 * (2 ^ k * t) := by rw [Nat.pow_succ]; ring
  have hg : t ≤ 2 ^ k * t := by simpa using Nat.mul_le_mul_right t (one_le_two_pow k)
  rw [hStep, if_pos (by omega : t < 2 ^ (k + 1) * t),
    show 2 ^ (k + 1) * t / 2 = 2 ^ k * t by rw [hm]; omega, Nat.max_eq_left hg]
private lemma hRounds_pow_two_aux (t : ℕ) (ht : 0 < t) :
    ∀ k i, i ≤ k → hRounds t (2 ^ k * t) i = 2 ^ (k - i) * t
  | 0, i, hi => by rw [show i = 0 by omega]; rfl
  | _ + 1, 0, _ => rfl
  | k + 1, i + 1, hi => by
    simpa [hRounds, hStep_pow_two t ht k] using hRounds_pow_two_aux t ht k i (by omega)
/-- `distillation.rs` (`halve_steps`): for `cur = 2 ^ j * t`, `ht : 0 < t` (`new()` checks; `t = 0`
does nothing), all `j` rounds are exact 2:1 halvings and round `j` reaches `t`. -/
theorem halveRounds_pow_two (t j : ℕ) (ht : 0 < t) :
    (∀ i < j, 2 * hStep t (hRounds t (2 ^ j * t) i) = hRounds t (2 ^ j * t) i) ∧
    hRounds t (2 ^ j * t) j = t :=
  ⟨fun i hi => by rw [hRounds_pow_two_aux t ht j i (Nat.le_of_lt hi),
    show j - i = (j - i - 1) + 1 by omega, hStep_pow_two t ht, Nat.pow_succ]; ring,
   by simpa using hRounds_pow_two_aux t ht j j le_rfl⟩
example : (∀ i < 3, 2 * hStep 4 (hRounds 4 (2 ^ 3 * 4) i) = hRounds 4 (2 ^ 3 * 4) i) ∧
    hRounds 4 (2 ^ 3 * 4) 3 = 4 := halveRounds_pow_two 4 3 (by decide)
/-- Old `ProgressiveDistillation` (`distillation.rs`): `should_halve` checked `current > 2 * t`
(stopped at `8` for `4`) & `halve_steps` lacked clamping (`6→3`). Also non-2:1 (`6→4`, `5→2`). -/
theorem oldDistill_bugs : oldCanHalve 4 8 = false ∧ canHalve 4 8 = true ∧
    oldHStep 4 6 = 3 ∧ hStep 4 6 = 4 ∧ 2 * hStep 4 6 ≠ 6 ∧ 2 * hStep 2 5 ≠ 5 := by decide
end ProvableContracts.Autograd
