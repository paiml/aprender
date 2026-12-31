import ProvableContracts.Theorems.Text.MessageSearch

/-!
# Message text is encoded as text: the table of cases

Each `row` is read twice. Here `decide` runs the model on it, and the test
`the_cases_of_the_model_hold` of `control_marks.rs` reads the same line and runs the program.

- `row [marks, messages, tool text, verdict]`: a message is its fields, the role first. The verdict
  is `fine`, `tools` or the number of the message that is refused.
- `row [marks, reply, what is left of it]`.

`marks` is the list of the listed marks, or `unread` where no vocabulary was read. The marks here
are short words. A trim takes space and newline only.
-/

namespace ProvableContracts.MessageText.Cases

def blank (x : ℕ) : Bool := x == 32 || x == 10

def trim (t : List ℕ) : List ℕ := ((t.dropWhile blank).reverse.dropWhile blank).reverse

/-- Where the end that is read starts -/
def start (marks : List (List ℕ)) (unread : Bool) (j : List ℕ) : ℕ :=
  j.length - if unread then j.length else longest marks - 1

open Lean

/-- The letters of a word, as their numbers -/
def codes (word : TSyntax `str) : MacroM Term := do
  let numbers : Array Term := (word.getString.toList.map fun c => quote c.toNat).toArray
  `(([$numbers,*] : List ℕ))

def markSet (m : Term) : MacroM (Term × Term) := do
  match m with
  | `([$words:str,*]) =>
    let marks ← words.getElems.mapM codes
    return (← `([$marks,*]), ← `(false))
  | _ => return (← `(([] : List (List ℕ))), ← `(true))

def oneMessage (m : Term) : MacroM Term := do
  match m with
  | `([$words:str,*]) =>
    let fields ← words.getElems.mapM codes
    `([$fields,*])
  | _ => Macro.throwUnsupported

def wanted (v : TSyntax `str) : MacroM Term :=
  match v.getString with
  | "fine" => `(Verdict.fine)
  | "tools" => `(Verdict.tools)
  | n => `(Verdict.message $(quote n.toNat!))

/-- One line of the table: 60, 124 and 62 are `<`, `|` and `>` -/
syntax "row " term : command

macro_rules
  | `(row [$m, [$msgs,*], $tools:str, $v:str]) => do
    let (marks, unread) ← markSet m
    let messages ← msgs.getElems.mapM oneMessage
    let tools ← codes tools
    let want ← wanted v
    `(example : verdict (spelledIn blank 60 124 62 $marks $unread) trim (start $marks $unread)
        [$messages,*] $tools = $want := by decide)
  | `(row [$m, $reply:str, $left:str]) => do
    let (marks, unread) ← markSet m
    let reply ← codes reply
    let left ← codes left
    `(example : removedFrom blank 60 124 62 $marks $unread ($reply).length $reply = $left := by
        decide)

-- one field
row [["<x>"], [["u", "a <x b"]], "", "fine"]
row [["<x>"], [["u", "a<x>b"]], "", "1"]
row [["<x>"], [["<x>", "a"]], "", "1"]
row [["<x>"], [["u", "a"], ["t", "a", "<x>"]], "", "2"]
-- the fields of one message
row [["<x>"], [["u", "<", "x>"]], "", "1"]
row [["<x>"], [["u", "<  \n", " x>"]], "", "1"]
row [["a b"], [["u", "a ", "b"]], "", "1"]
-- across messages, the role left out
row [["abcd"], [["u", "xxabc"], ["u", "d"]], "", "2"]
row [["abcd"], [["u", "ab \n"], ["u", " cd"]], "", "2"]
row [["a b"], [["u", "x a "], ["u", "b"]], "", "2"]
row [["abc"], [["u", "a"], ["u", "b"], ["u", "c"]], "", "3"]
row [["abc"], [["u", "ab"], ["u", "x"], ["u", "c"]], "", "fine"]
-- tool text
row [["<x>"], [["u", "a"]], "<x>", "tools"]
row [["<x>"], [["u", "<x>"]], "<x>", "1"]
-- no vocabulary
row ["unread", [["u", "<|a<|>"]], "", "1"]
row ["unread", [["u", "<|a<||>"]], "", "1"]
row ["unread", [["u", "<||>x|>"]], "", "1"]
row ["unread", [["u", "<|a b|>c|> <||>"]], "", "fine"]
row ["unread", [["u", "<|ab"], ["u", "cd|>"]], "", "2"]
-- a reply that is remembered
row [["<x>"], "a <x b", "a <x b"]
row [["ab"], "aabb", ""]
row [["cd", "ab"], "acdbe", "e"]
row ["unread", "<<|x|>|y|>", ""]
row ["unread", "a <|b|> c", "a  c"]

end ProvableContracts.MessageText.Cases
