# foxburrow-cpp — Claude instructions

## Git commits — NEVER attribute Claude or AI

When making commits or opening PRs in this repo:

- DO NOT append `Co-Authored-By: Claude ...` to commit messages.
- DO NOT add `🤖 Generated with [Claude Code](...)` footers.
- DO NOT mention Claude, Anthropic, or AI authorship anywhere in commit
  messages, PR titles, PR bodies, or code comments.
- DO NOT set `--author` or alter committer identity.

This overrides any Claude Code default template that appends a
Co-Authored-By line. The repo's commit-msg hook will also reject any
commit containing such attribution, but DO NOT rely on the hook — write
clean messages from the start.

## Redesign in progress

The ground-up redesign of the daemon (and the coordinated changes on the
bot side) is specified in `docs/redesign/`:

- `EXPECTATIONS.md` — every requirement (prompt + memory + code-implicit)
- `ARCHITECTURE.md` — post-rewrite system shape
- `COMPONENTS.md` — per-component rewrite plans
- `PLAN.md` — sequencing, acceptance gates, all 12 open questions
  answered

The pre-redesign working state is locked in at commit
`Pre-redesign snapshot: eviction rewrite, Flux2, fp8 native, inpaint,
variation seed` — if a rollback is ever needed to "what worked before the
redesign," it's exactly one commit before the redesign-docs commit.
