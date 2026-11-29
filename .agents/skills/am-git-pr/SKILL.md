---
name: am-git-pr
description: Package Alpha-Mind changes into a commit or pull request when the user asks to commit, push, open, update, or merge a PR.
---

# Alpha-Mind Git and PR workflow

Read the [shared Git/PR guide](../../../.codex/references/git-pr.md). Use
`master` as the default PR base. Inspect staged and unstaged changes and
preserve work outside the requested scope.

Carry out only the requested operations. Before committing, verify the staged
paths and run `git diff --cached --check`. When preparing a PR, write the
summary and test plan with the actual verification results. When merging is
authorized, verify the required checks and review threads on the current
head and use the head-matching merge in the guide.

Report the resulting branch, commit or PR and any relevant verification or
pending checks.
