---
name: am-unit-test-write
description: Write or repair deterministic Alpha-Mind pytest tests for Arrow, quantitative behavior, or release and CLI contracts.
user-invocable: true
---

# Write Alpha-Mind tests

Follow the [regression test guide](../../../.codex/references/testing.md#write-a-regression-test).
Choose the nearest pytest module and test the behavior through the affected
entry point. Verify a new regression check fails for the expected reason
when the old behavior is available, then run the affected tests after the fix.
Report the observable assertions and the test results.
