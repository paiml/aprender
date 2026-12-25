/-!
# `AprCpuForward::forward` projects the last token only

Models `realizar::apr_transformer::AprCpuForward::forward`
(`crates/aprender-serve/src/apr_transformer/apr_cpu_forward.rs`) against the loop that called
`forward_with_cache` for every token.

`hidden` is `forward_hidden_with_cache`. It takes the KV cache and gives back a new one, also when
it returns `Err`, because it appends layer by layer. `project` is `project_lm_head`: it takes
`&self` and the hidden state, never the cache, so it is a function of the hidden state alone.
`forward_with_cache` is the one followed by the other, in the old and in the new code.

The two versions are NOT equal in every case: a projection that returns `Err` for a token before
the last stopped the old code there. `forward_new_eq_old` therefore asks that the projection does
not fail for those tokens. `ok_agrees` needs no such hypothesis: whenever the old code returned
logits, the new code returns the same and leaves the same cache. `same_error` treats a projection
that fails for every input, as a weight of the wrong size does: the result is the same `Err`, but
the old code stopped with only the first token in the cache.

NOT covered: panics (a full cache), the trace output on stderr, and a change of the environment
variable `APR_FORCE_F32` during the call.
-/

namespace ProvableContracts.Refinement.ForwardLastToken

variable {σ τ η ℓ ε : Type _}

/-- `forward_with_cache`: the hidden state, then its projection. The cache is that of the first. -/
def withCache (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (token : τ) (cache : σ) (pos : Nat) : Except ε ℓ × σ :=
  match hidden token cache pos with
  | (.error e, cache) => (.error e, cache)
  | (.ok h, cache) => (project h, cache)

/-- The old loop from position `pos`: `logits = forward_with_cache(token, cache, pos)?`. -/
def oldLoop (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ) :
    List τ → Nat → σ → ℓ → Except ε ℓ × σ
  | [], _, cache, logits => (.ok logits, cache)
  | token :: rest, pos, cache, _ =>
    match withCache hidden project token cache pos with
    | (.error e, cache) => (.error e, cache)
    | (.ok logits, cache) => oldLoop hidden project rest (pos + 1) cache logits

/-- The new loop over the tokens before the last: `forward_hidden_with_cache(..)?`. -/
def hiddenLoop (hidden : τ → σ → Nat → Except ε η × σ) :
    List τ → Nat → σ → Except ε Unit × σ
  | [], _, cache => (.ok (), cache)
  | token :: rest, pos, cache =>
    match hidden token cache pos with
    | (.error e, cache) => (.error e, cache)
    | (.ok _, cache) => hiddenLoop hidden rest (pos + 1) cache

/-- `slice.split_last()`: the last element and those before it. -/
def splitLast (l : List τ) : Option (τ × List τ) := l.getLast?.map fun t => (t, l.dropLast)

/-- `tokens.get(start..)`: `None` when `start` is past the end. -/
def getFrom (tokens : List τ) (start : Nat) : Option (List τ) :=
  if start ≤ tokens.length then some (tokens.drop start) else none

/-- The old `forward`. `empty` is `Vec::new()`; `clear` empties the cache. -/
def oldForward (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ) (empty : ℓ)
    (clear : σ → σ) (tokens : List τ) (start : Nat) (cache : σ) : Except ε ℓ × σ :=
  let cache := if start = 0 then clear cache else cache
  oldLoop hidden project (tokens.drop start) start cache empty

/-- The new `forward`. -/
def newForward (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ) (empty : ℓ)
    (clear : σ → σ) (tokens : List τ) (start : Nat) (cache : σ) : Except ε ℓ × σ :=
  let cache := if start = 0 then clear cache else cache
  match (getFrom tokens start).bind splitLast with
  | none => (.ok empty, cache)
  | some (last, before) =>
    match hiddenLoop hidden before start cache with
    | (.error e, cache) => (.error e, cache)
    | (.ok _, cache) => withCache hidden project last cache (start + before.length)

/-- The new code after `split_last`. -/
def newTail (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (before : List τ) (last : τ) (pos : Nat) (cache : σ) : Except ε ℓ × σ :=
  match hiddenLoop hidden before pos cache with
  | (.error e, cache) => (.error e, cache)
  | (.ok _, cache) => withCache hidden project last cache (pos + before.length)

-- Status: proved
/-- `forward` is the empty result when no token is left, and `newTail` otherwise. -/
theorem newForward_cases (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (empty : ℓ) (clear : σ → σ) (tokens : List τ) (start : Nat) (cache : σ) :
    (tokens.drop start = [] ∧ newForward hidden project empty clear tokens start cache =
        (.ok empty, if start = 0 then clear cache else cache)) ∨
      ∃ before last, tokens.drop start = before ++ [last] ∧
        newForward hidden project empty clear tokens start cache =
          newTail hidden project before last start (if start = 0 then clear cache else cache) := by
  by_cases h : tokens.drop start = []
  · refine Or.inl ⟨h, ?_⟩
    by_cases hs : start ≤ tokens.length <;> simp [newForward, getFrom, hs, h, splitLast]
  · refine Or.inr ⟨(tokens.drop start).dropLast, (tokens.drop start).getLast h,
      (List.dropLast_concat_getLast h).symm, ?_⟩
    have hs : start ≤ tokens.length := by
      by_cases hs : start ≤ tokens.length
      · exact hs
      · exact absurd (List.drop_eq_nil_of_le (by omega)) h
    simp only [newForward, getFrom, hs, if_true, Option.bind_some, splitLast,
      List.getLast?_eq_some_getLast h, Option.map_some]
    rfl

-- Status: proved
/-- When the projection does not fail for the tokens before the last, the two loops agree: the same
logits or the same error, and the same cache. -/
theorem tail_new_eq_old (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (before : List τ) (last : τ) (pos : Nat) (cache : σ) (logits : ℓ)
    (hproj : ∀ t ∈ before, ∀ c p h, (hidden t c p).1 = .ok h → ∃ l, project h = .ok l) :
    newTail hidden project before last pos cache =
      oldLoop hidden project (before ++ [last]) pos cache logits := by
  induction before generalizing pos cache logits with
  | nil =>
    simp only [newTail, hiddenLoop, List.length_nil, Nat.add_zero, List.nil_append, oldLoop]
    split <;> simp_all
  | cons t rest ih =>
    have hrest := fun p c l => ih p c l fun t ht => hproj t (List.mem_cons_of_mem _ ht)
    have ht := hproj t (List.mem_cons_self ..) cache pos
    cases hh : hidden t cache pos with
    | mk r c =>
      cases r with
      | error e => simp [newTail, hiddenLoop, oldLoop, withCache, hh]
      | ok h =>
        obtain ⟨l, hl⟩ := ht h (by rw [hh])
        simp only [List.cons_append, oldLoop, withCache, hh, hl]
        rw [← hrest (pos + 1) c l]
        simp only [newTail, hiddenLoop, hh, List.length_cons]
        rw [show pos + (rest.length + 1) = pos + 1 + rest.length by omega]

-- Status: proved
/-- `forward`: the same result and the same cache, if the projection does not fail for a token
before the last. An error of `forward_hidden_with_cache` is covered: both stop at that token. -/
theorem forward_new_eq_old (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (empty : ℓ) (clear : σ → σ) (tokens : List τ) (start : Nat) (cache : σ)
    (hproj : ∀ t ∈ (tokens.drop start).dropLast, ∀ c p h,
      (hidden t c p).1 = .ok h → ∃ l, project h = .ok l) :
    newForward hidden project empty clear tokens start cache =
      oldForward hidden project empty clear tokens start cache := by
  rcases newForward_cases hidden project empty clear tokens start cache with
    ⟨h, hn⟩ | ⟨before, last, h, hn⟩
  · rw [hn, oldForward, h]; rfl
  · rw [hn, oldForward, h]
    rw [h, List.dropLast_concat] at hproj
    exact tail_new_eq_old hidden project before last start _ empty hproj

-- Status: proved
/-- With no hypothesis at all: logits that the old code returned are the logits of the new code,
and the cache is the same. -/
theorem ok_agrees (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (empty : ℓ) (clear : σ → σ) (tokens : List τ) (start : Nat) (cache cache' : σ) (logits : ℓ)
    (hok : oldForward hidden project empty clear tokens start cache = (.ok logits, cache')) :
    newForward hidden project empty clear tokens start cache = (.ok logits, cache') := by
  have tail : ∀ (before : List τ) (last : τ) (pos : Nat) (cache : σ) (l₀ : ℓ),
      oldLoop hidden project (before ++ [last]) pos cache l₀ = (.ok logits, cache') →
        newTail hidden project before last pos cache = (.ok logits, cache') := by
    intro before last
    induction before with
    | nil =>
      intro pos cache l₀ h
      rw [← h]
      exact tail_new_eq_old hidden project [] last pos cache l₀ (by simp)
    | cons t rest ih =>
      intro pos cache l₀ h
      cases hh : hidden t cache pos with
      | mk r c =>
        cases r with
        | error e => simp [oldLoop, withCache, hh] at h
        | ok hid =>
          cases hl : project hid with
          | error e => simp [oldLoop, withCache, hh, hl] at h
          | ok l =>
            simp only [List.cons_append, oldLoop, withCache, hh, hl] at h
            have := ih (pos + 1) c l h
            simp only [newTail, hiddenLoop, hh, List.length_cons]
            rw [show pos + (rest.length + 1) = pos + 1 + rest.length by omega]
            exact this
  rcases newForward_cases hidden project empty clear tokens start cache with
    ⟨h, hn⟩ | ⟨before, last, h, hn⟩
  · rw [hn, ← hok, oldForward, h]; rfl
  · rw [hn]
    rw [oldForward, h] at hok
    exact tail before last start _ empty hok

-- Status: proved
/-- A projection that fails for every input with the same error: both versions return that error,
if no token fails before the projection. The caches can differ (see `caches_can_differ`). -/
theorem same_error (hidden : τ → σ → Nat → Except ε η × σ) (project : η → Except ε ℓ)
    (empty : ℓ) (clear : σ → σ) (tokens : List τ) (start : Nat) (cache : σ) (e : ε)
    (hproj : ∀ h, project h = .error e) (hhid : ∀ t c p, ∃ h, (hidden t c p).1 = .ok h) :
    (newForward hidden project empty clear tokens start cache).1 =
      (oldForward hidden project empty clear tokens start cache).1 := by
  have one : ∀ t c p, (withCache hidden project t c p).1 = .error e := by
    intro t c p
    obtain ⟨h, hh⟩ := hhid t c p
    cases hx : hidden t c p with
    | mk r c' => rw [hx] at hh; simp only at hh; subst hh; simp [withCache, hx, hproj]
  have old : ∀ t rest p c l, (oldLoop hidden project (t :: rest) p c l).1 = .error e := by
    intro t rest p c l
    have := one t c p
    simp only [oldLoop]
    split <;> simp_all
  have loop : ∀ (l : List τ) p c, (hiddenLoop hidden l p c).1 = .ok () := by
    intro l
    induction l with
    | nil => intro p c; rfl
    | cons t rest ih =>
      intro p c
      obtain ⟨h, hh⟩ := hhid t c p
      cases hx : hidden t c p with
      | mk r c' => rw [hx] at hh; simp only at hh; subst hh; simp [hiddenLoop, hx, ih]
  rcases newForward_cases hidden project empty clear tokens start cache with
    ⟨h, hn⟩ | ⟨before, last, h, hn⟩
  · rw [hn, oldForward, h]; rfl
  · rw [hn, oldForward, h]
    have hnew : (newTail hidden project before last start
        (if start = 0 then clear cache else cache)).1 = .error e := by
      have hl := loop before start (if start = 0 then clear cache else cache)
      simp only [newTail]
      split <;> simp_all
    rw [hnew]
    cases before with
    | nil => exact (old _ _ _ _ _).symm
    | cons t rest => exact (old _ _ _ _ _).symm

-- Status: proved
/-- The hypothesis of `forward_new_eq_old` is needed for the cache. Here the cache counts the
forwarded tokens and the projection always fails: the old code left 1, the new code leaves 2. -/
theorem caches_can_differ :
    (oldForward (fun _ c _ => (.ok (), c + 1)) (fun _ => (.error () : Except Unit Unit)) ()
        (fun _ => 0) [(), ()] 0 7).2 = 1 ∧
      (newForward (fun _ c _ => (.ok (), c + 1)) (fun _ => (.error () : Except Unit Unit)) ()
        (fun _ => 0) [(), ()] 0 7).2 = 2 := by decide

#check @forward_new_eq_old
#check @ok_agrees
#check @same_error
#check @caches_can_differ

end ProvableContracts.Refinement.ForwardLastToken
