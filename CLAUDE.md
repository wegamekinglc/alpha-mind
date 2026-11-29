# Claude Code guidance

@AGENTS.md

Project subagents are registered in [`.claude/agents/`](.claude/agents/README.md).
Use those registrations for authorized delegation. Run
`claude --agent am-orchestrator` from the repository root to start directly
in the coordinator role, or name a specialist in a regular chat. If the
current client cannot delegate from a nested agent, let the parent session
dispatch the specialists.

The [Claude team guide](.claude/agents/README.md) lists slash commands for
style review, pytest execution, test writing, and Git/PR delivery.
