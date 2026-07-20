# foxburrow-cpp — Claude instructions

## The code is GOD

The source is the ONLY authoritative specification for this project.
There is no design document. Read the code.

- NEVER trust any other source of documentation about how foxburrow
  works: not `.md` files, not memory/notes from previous sessions, not
  comments citing specs (`ARCHITECTURE.md §1.6`, `§S.1.6`, `§7.4.1`,
  `COMPONENTS.md §C` and friends — **those documents do not exist**),
  not prior conversation summaries, not your own recollection.
- Any such source may be stale, aspirational, or describe a design that
  was never built or has since been rewritten. Several demonstrably are.
- Before asserting how something works, OPEN THE FILE AND READ IT.
  Cite `file:line`. If you cannot cite it, you do not know it.
- When code and any other source disagree, the code wins. Always. Fix or
  delete the stale source rather than reconciling to it.
- This applies equally to the bot side (`~/dev/bot`) when reasoning about
  the daemon/bot contract — read `cs/*.cs`, not `docs/`.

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
