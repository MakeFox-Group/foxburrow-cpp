# Repository instructions

Read [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) before working in this
repository. It is the durable owner specification and supersedes conflicting
historical design documents and memory notes.

Current work and reading progress: `docs/VRAM_REDESIGN.md`. Verified server
access and operating boundaries: `docs/OPERATIONS.md`.

- Preserve project-only attribution in all project artifacts and Git metadata.
- All settings use INI or API/WebSocket interfaces, never environment variables.
- Commit and push progress frequently, even before it compiles; document the
  actual validation status and remaining work honestly.
- Use the existing primary branch and normal checkout. Avoid additional
  branches and worktrees. Keep continuation context in the repository.
- Parallel implementation is authorized. Coordinate file ownership and serialize
  commits in the shared checkout; read the relevant source and comments directly.
- Local test-bot and local burrow restarts are authorized. All other machines
  and the production database are read-only until specifically authorized.
- Remove replaced implementations and compatibility paths during redesign;
  do not retain an old path alongside its replacement.
