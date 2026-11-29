---
name: am-code-style-review
description: Review Alpha-Mind Python or documentation changes for repository conventions, including Arrow boundaries, deterministic tests, and Python 3.9 compatibility.
---

# Alpha-Mind style review

Read [Python and Arrow conventions](../../../.codex/references/code-style.md)
and use the [testing guide](../../../.codex/references/testing.md) for changed
tests. Inspect touched definitions and their direct callers. Check applicable
contracts in addition to Ruff lint and formatting.

Lead with findings by file and line, and report the commands and scope
checked. Apply changes when the user asks for a fix.
