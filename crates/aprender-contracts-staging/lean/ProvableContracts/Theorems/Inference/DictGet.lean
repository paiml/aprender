import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# What `dict.get` answers in a chat template

The chat template in a Qwen4 GGUF reads its messages with Python's `dict.get(key[, default])`. The
renderer looks a key up in two steps, `Lookup`: a missing key is `undefined`, which prints as empty
text, and a stored `none` is a value. `get` tells the two apart.

Most of this is the definition written out. The part with content is that no simpler rule gives the
same answers: not the lookup alone, and not "the default where the value is `none`".
-/

namespace ProvableContracts.Inference.DictGet

/-- What a template can hold: `none`, or some text (any other value behaves like a text here) -/
inductive Value
  | none | text (s : String)
  deriving DecidableEq

/-- What the renderer's own lookup gives -/
inductive Lookup
  | undefined | found (v : Value)
  deriving DecidableEq

abbrev Dict := List (String × Value)

/-- `map.get_item(key)`. The first entry counts; the keys of a dict are all different. -/
def lookup (d : Dict) (key : String) : Lookup :=
  match d.find? (·.1 = key) with
  | some e => .found e.2
  | none => .undefined

/-- `dict_get`: `default` is there or not -/
def get (d : Dict) (key : String) (default : Option Value) : Value :=
  match lookup d key with
  | .found v => v
  | .undefined => default.getD .none

/-- The rule that takes a stored `none` for a missing key -/
def getOrDefault (d : Dict) (key : String) (default : Option Value) : Value :=
  match lookup d key with
  | .found (.text s) => .text s
  | _ => default.getD .none

/-- For a dict whose keys are all different: an entry gives its own value, `none` included, whatever
the default is and wherever the entry stands; a key without an entry gives the default, else `none`.
-/
theorem get_gives_the_entry_or_the_default {d : Dict} (h : (d.map Prod.fst).Nodup) (key : String)
    (default : Option Value) :
    (∀ v, (key, v) ∈ d → get d key default = v) ∧
      (key ∉ d.map Prod.fst → get d key default = default.getD .none) := by
  constructor
  · intro v hv
    have : d.find? (·.1 = key) = some (key, v) := by
      induction d with
      | nil => simp at hv
      | cons e d ih =>
        simp only [List.map_cons, List.nodup_cons] at h
        rcases List.mem_cons.1 hv with rfl | hv'
        · simp
        · have : e.1 ≠ key := fun he => h.1 (he ▸ List.mem_map.2 ⟨_, hv', rfl⟩)
          rw [List.find?_cons_of_neg (by simpa using this)]
          exact ih h.2 hv'
    simp [get, lookup, this]
  · intro hk
    have : d.find? (·.1 = key) = none := by
      rw [List.find?_eq_none]
      intro e he hc
      exact hk (List.mem_map.2 ⟨e, he, by simpa using hc⟩)
    simp [get, lookup, this]

/-- The two rules differ exactly where a `none` is stored and the default is something else -/
theorem differs_where_none_is_stored (d : Dict) (key : String) (default : Option Value) :
    get d key default ≠ getOrDefault d key default ↔
      lookup d key = .found .none ∧ default.getD .none ≠ .none := by
  unfold get getOrDefault
  cases hl : lookup d key with
  | undefined => simp
  | found v => cases v <;> simp [eq_comm]

/-- The lookup alone is not enough either: a missing key is `undefined`, which is no value at all -/
theorem lookup_alone_gives_no_value {d : Dict} {key : String} (h : key ∉ d.map Prod.fst) :
    lookup d key = .undefined ∧ get d key .none = .none := by
  have : d.find? (·.1 = key) = none := by
    rw [List.find?_eq_none]
    intro e he hc
    exact h (List.mem_map.2 ⟨e, he, by simpa using hc⟩)
  simp [get, lookup, this]

/-- A named case: a message whose `content` is stored as `none`, read with a default -/
theorem content_none :
    get [("role", .text "assistant"), ("content", .none)] "content" (some (.text "d")) = .none ∧
    getOrDefault [("role", .text "assistant"), ("content", .none)] "content" (some (.text "d")) =
      .text "d" := by
  decide

/-! ### The table of cases that the Rust test reads too -/

/-- A value as the table writes it: `[]` is `none`, `[s]` the text `s` -/
def valueOf : List String → Value
  | [] => .none
  | s :: _ => .text s

/-- Entries of the dict, key, default if there is one, and what `get` gives -/
def cases : List (List (String × List String) × String × List (List String) × List String) :=
  [([], "a", [], []),
   ([], "a", [[]], []),
   ([], "a", [["d"]], ["d"]),
   ([("a", ["x"])], "a", [], ["x"]),
   ([("a", ["x"])], "a", [[]], ["x"]),
   ([("a", ["x"])], "a", [["d"]], ["x"]),
   ([("a", [])], "a", [], []),
   ([("a", [])], "a", [[]], []),
   ([("a", [])], "a", [["d"]], []),
   ([("b", ["y"]), ("a", ["x"])], "a", [], ["x"]),
   ([("b", ["y"]), ("a", ["x"])], "a", [[]], ["x"]),
   ([("b", ["y"]), ("a", ["x"])], "a", [["d"]], ["x"]),
   ([("b", ["y"]), ("a", [])], "a", [], []),
   ([("b", ["y"]), ("a", [])], "a", [[]], []),
   ([("b", ["y"]), ("a", [])], "a", [["d"]], []),
   ([("a", [""])], "a", [], [""]),
   ([("a", [""])], "a", [[]], [""]),
   ([("a", [""])], "a", [["d"]], [""]),
   ([("b", []), ("c", ["z"])], "a", [], []),
   ([("b", []), ("c", ["z"])], "a", [[]], []),
   ([("b", []), ("c", ["z"])], "a", [["d"]], ["d"])]

theorem cases_hold : ∀ c ∈ cases,
    get (c.1.map fun e => (e.1, valueOf e.2)) c.2.1 (c.2.2.1.head?.map valueOf) =
      valueOf c.2.2.2 := by
  decide +kernel

end ProvableContracts.Inference.DictGet
