# Git and pull requests

Use `master` as the default base. Reuse the user's in-scope branch when
appropriate. When a new branch is needed, honor the user's naming choice
and the active client's convention, such as `codex/<slug>`.

1. Inspect the working tree, staged changes, and target branch. Stage only
   the authorized scope. Check `git diff --cached --name-status` and
   `git diff --cached --check` before committing. Exclude credentials,
   build artifacts, benchmark output, and unrelated changes.
2. For an authorized commit, use an imperative summary under 72 characters.
   Add the rationale when needed and include attribution only when requested.
3. Push and create or update a PR within the user's authorized scope. Choose
   the intended repository, base and head. Use a short title with an applicable
   prefix such as `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`,
   `perf:`, `style:`, or `ci:`. Describe the behavior under `## Summary` and
   the executed checks and any skips under `## Test plan`.
4. Report local results and relevant CI status. For an authorized merge,
   verify required checks and unresolved review threads against the current
   PR head and use a head match, such as
   `gh pr merge <number> --match-head-commit <sha>`. Re-check if the head moves.

Use a temporary body file with `gh pr create` or `gh pr edit` so Markdown
and newlines are preserved. A request to draft a PR description calls for a
draft in chat. Treat publication, submission of review comments, and merge
as distinct operations whose scope comes from the request.

For requested releases, use the calendar-version, annotated-tag, and
PyPI workflow documented in [Development](../../docs/development.md).
