# Alpha-Mind performance verification

Use [Benchmarks](../../docs/benchmarks.md) for the CLI, available workloads,
and result schema. The scheduled benchmark workflow provides trend data.

1. Identify the changed hot path and its callers. Map each to an existing
   workload or a focused measurement through the relevant public entry
   point. Describe omissions that matter, such as database latency, large
   groups, or a repeated optimizer call absent from the benchmark registry.
2. Verify correctness before timing. Compare the same inputs, parameters,
   Python/dependency versions, CPU and thread settings, and I/O conditions
   on baseline and candidate. Record both revisions and any working-tree
   changes. Keep baseline and candidate environments isolated.
3. Use repeated samples with appropriate warmup. Separate Numba compilation
   from steady-state execution, and compare first solve from cached DPP
   re-solves when touching optimizers. Interleave baseline and candidate
   measurements when timing drift matters. Keep the raw samples and compare
   medians and spread. Measure memory separately if the task concerns
   allocation or peak RSS.
4. Report the invocation, environment, workload sizes, sampled results,
   and whether the observed effect exceeds noise or meets the requested
   threshold. State when evidence is inconclusive.

```bash
uv run --frozen alphamind-benchmarks --case calc_flow --size 10000 --samples 10 --warmup 2 --output benchmark-results/current
```

Change the workload and size to match the affected path. Keep JSON and
Markdown outputs in the ignored `benchmark-results/` directory. Include a
concise active report when the findings guide a decision.
