# Alpha-Mind Claude Code team

The ten files in this directory are project subagent registrations. Use the
[shared roster and routing guide](../../.codex/README.md) for role selection.
Mirror each Codex TOML's description and instructions here, retaining the
native Claude metadata.

Start from the repository root with `claude --agent am-orchestrator` for a
multi-stage task, or ask Claude to use a named role such as `am-tester`.
Use `/agents` in Claude Code to inspect the registrations.

| Slash command | Workflow |
| --- | --- |
| [`/am-code-style-review`](../skills/am-code-style-review/SKILL.md) | Review Python, Arrow, test, and documentation style |
| [`/am-unit-test-skill`](../skills/am-unit-test-skill/SKILL.md) | Run targeted or explicitly requested full pytest verification |
| [`/am-unit-test-write`](../skills/am-unit-test-write/SKILL.md) | Write or repair tests with observable assertions |
| [`/am-commit-and-pr`](../skills/am-commit-and-pr/SKILL.md) | Package authorized changes into commits and PRs |

The [repository guidance](../../AGENTS.md) and
[active artifacts](../../.codex/artifacts/README.md) apply in both clients.
