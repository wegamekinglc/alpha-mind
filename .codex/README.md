# Alpha-Mind development team

Both clients register the same ten specialists. Treat the TOML descriptions and
`developer_instructions` below as canonical and mirror them into the
[Claude registrations](../.claude/agents/README.md). Preserve Claude frontmatter
such as `model: inherit` and color when keeping them in sync.

| Agent | Responsibility |
| --- | --- |
| [`am-orchestrator`](agents/am-orchestrator.toml) | Select roles, assign scopes, and collect evidence |
| [`am-spec-writer`](agents/am-spec-writer.toml) | Turn ambiguous requirements into testable acceptance criteria |
| [`am-api-designer`](agents/am-api-designer.toml) | Design public Python, Arrow, CLI, and configuration contracts |
| [`am-critic`](agents/am-critic.toml) | Challenge a proposal before implementation |
| [`am-implementer`](agents/am-implementer.toml) | Deliver scoped behavior changes and regression coverage |
| [`am-tester`](agents/am-tester.toml) | Run, write, or repair focused tests |
| [`am-reviewer`](agents/am-reviewer.toml) | Review changes and verify acceptance evidence |
| [`am-doc-writer`](agents/am-doc-writer.toml) | Reconcile published docs and runnable examples with source |
| [`am-performancer`](agents/am-performancer.toml) | Measure runtime or memory changes and diagnose benchmark results |
| [`am-simplifier`](agents/am-simplifier.toml) | Identify redundant code and apply scoped simplifications when requested |

## Routing

- Clear behavior change → implementer → reviewer.
- Ambiguous or high-risk semantics → spec writer → critic → implementer.
  Add API designer before the critic when the public contract changes.
  A clear public API change can start with API design.
- Tests or coverage → tester → reviewer. Add tester to other routes when
  independent coverage or failure diagnosis is needed.
- Documentation only → doc writer → reviewer. Route user-visible changes
  through doc writer when examples or guides need alignment, then include
  those changes in the final review.
- Use performancer or simplifier when the request or changed paths call for
  their expertise. Apply final review to the current diff after fixes.

Every handoff names the input, owned paths, upstream decisions, acceptance
criteria, and evidence to return. Run dependent stages in order and keep
parallel work independent. Reuse existing specs or decisions. Store durable
work records only when they control active work. Use
[the shared artifact conventions](artifacts/README.md).

## Invocation

From the repository in a Codex chat or CLI session, ask “Use
`am-orchestrator` to implement and review issue #NN” or “Use `am-reviewer`
to review the current diff.” The top-level session can follow the
orchestrator contract and dispatch the specialists directly.

Use [`$am-git-pr`](../.agents/skills/am-git-pr/SKILL.md) for requested Git
and pull-request operations and
[`$am-code-style-review`](../.agents/skills/am-code-style-review/SKILL.md) for
style reviews. Load the [style](references/code-style.md),
[testing](references/testing.md), and [performance](references/performance.md)
guides as needed.
