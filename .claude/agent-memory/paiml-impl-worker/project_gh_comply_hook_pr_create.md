---
name: gh-comply-hook refuses gh pr create with Refs-only bodies and heredocs
description: gh pr create in paiml/aprender is gated by ~/.claude/hooks/gh-comply-hook.sh (TPK-001 R5); heredoc bodies are refused; a ready or draft PR needs a Closes #N
metadata:
  type: project
---

`gh pr create` in this repo runs through `/home/noah/.claude/hooks/gh-comply-hook.sh`.

- A `$(cat <<'EOF' ... EOF)` body is refused with "cannot resolve the repo this gh create targets". Fix: pass `-R paiml/aprender` and `--body-file <path>` (write the body with the Write tool into the scratchpad first).
- A PR body with only `Refs #N` is refused with R5: "a ready PR must close 1..8 tickets of ONE master ticket, a --draft at least 1 (found 0 'Closes #N')". The draft flag does not avoid it. Exempt only P0, expedite, fix-set, INC-001.

**Why:** the brief for #7462 asked for `Refs` (a findings-only PR), which the hook refuses. The rule is to log the refusal and stop, not route around it.

**How to apply:** for a findings or docs PR with no closing ticket, expect this refusal. Report the blocker and let the orchestrator or operator choose a `Closes` target or an exemption. Do not try `--draft` or a different spelling of the body.
