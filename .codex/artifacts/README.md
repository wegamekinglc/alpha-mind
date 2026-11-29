# Active team artifacts

Codex and Claude use this directory for decisions and evidence that still
control active work. Create a subdirectory only when there is something to
record. Use one kebab-case slug per work item across roles.

| Path pattern | Owner and contents |
| --- | --- |
| `specs/<slug>.md` | Spec writer. Behavior, boundaries, and executable acceptance criteria |
| `api-notes/<slug>.md` | API designer. Contract, compatibility, and example |
| `critiques/<slug>.md` | Critic. Findings and a verdict that informs implementation |
| `reviews/<slug>.md` | Reviewer. Findings and verification for a specific diff or commit |
| `performance/<slug>.md` | Performancer. Scope, workload, provenance, samples, and conclusion |

Brief work can use a handoff in chat. Keep applicable current behavior in
published documentation and completed delivery history in Git or the PR.
Reference local benchmark output and keep credentials, datasets, and generated
reports out of tracked artifacts.
