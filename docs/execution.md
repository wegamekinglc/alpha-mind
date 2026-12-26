# Executors and Execution Pipelines

Executors accept an Arrow table with one `weight` per `code` and return
`(turn_over, executed)`, a float and an Arrow table. Turnover sums absolute
weight changes over all codes, treating absent holdings as zero. Run the
examples in order to reuse the same target.

## NaiveExecutor

```python
import pyarrow as pa

from alphamind.execution.naiveexecutor import NaiveExecutor

target = pa.table({"code": ["A", "B"], "weight": [0.6, 0.4]})
executor = NaiveExecutor()
turn_over, executed = executor.execute(target)
assert turn_over == 1.0
assert executor.execute(target)[0] == 0.0
```

`NaiveExecutor.execute` accepts the complete target and records it as the
baseline for the next call. Use `set_current` to seed or replace that baseline.
The other two executors below rely on the caller or pipeline to record holdings.

## ThresholdExecutor

```python
from alphamind.execution.thresholdexecutor import ThresholdExecutor

executor = ThresholdExecutor(turn_over_threshold=0.1, is_relative=False)
turn_over, executed = executor.execute(target)
executor.set_current(executed)
```

- `is_relative=False`: trade only when turnover reaches the absolute threshold.
- `is_relative=True`: trade only when turnover reaches `threshold * sum(current_weight)`.
- Below the threshold, return `(0.0, current_pos)` without updating to the new target.
- Initial execution returns the target and initial turnover; current holdings are set by the pipeline or caller.

The relative threshold uses the signed sum of current weights. For a
zero-net portfolio that threshold is zero, so even zero turnover meets it.
Use an absolute threshold to suppress small trades in that case.

## TargetVolExecutor

```python
from alphamind.execution.targetvolexecutor import TargetVolExecutor

executor = TargetVolExecutor(window=30, target_vol=0.01)
turn_over, executed = executor.execute(target)
executor.set_current(executed)
realized_return = 0.005  # Simple portfolio return after settlement.
executor.update({"return": realized_return})
```

No scaling is applied until the return window is full. Afterward, the executor multiplies target weights by `target_vol / volatility * average_leverage`, using the sample standard deviation of returns and the mean gross leverage of the positions that generated those returns. The multiplier is 1.0 when volatility is zero.

Each `set_current` records the gross leverage of the executed holdings. By
default, `update` pairs the return with the latest recorded leverage, or 1.0
before any holdings are recorded. For delayed settlement use
`executor.update({"return": realized_return, "leverage": original_gross})`.
The database [strategy](strategy-backtesting.md#return-feedback) supplies both
values for each completed window.

## ExecutionPipeline

```python
from alphamind.execution.pipeline import ExecutionPipeline

pipeline = ExecutionPipeline(
    [
        TargetVolExecutor(window=30, target_vol=0.01),
        ThresholdExecutor(turn_over_threshold=0.02, is_relative=False),
    ]
)

turn_over, executed = pipeline.execute(target)
pipeline.update({"return": realized_return})
```

Execution proceeds as follows:

1. The first executor receives target holdings, and each subsequent executor receives the previous result.
2. Final planned holdings become the shared current holdings of every executor.
3. The pipeline returns the turnover reported by the final executor and the final holdings.
4. `update` broadcasts the same data dictionary to every executor.

The pipeline calls `set_current` uniformly, so multi-executor scenarios should always run through the pipeline.

## Connecting to a portfolio builder

```python
# Replace these with the codes and weights in the builder's asset order.
codes = ["A", "B"]
optimized_weights = [0.3, 0.7]
target = pa.table({"code": codes, "weight": optimized_weights})
turn_over, executed = pipeline.execute(target)
weights = executed["weight"].to_numpy(zero_copy_only=False)
```

Production applications should also model trading status, suspensions, price limits, minimum order sizes, and fees. Current executors implement only the weight-level rules above and do not simulate order matching.

See [`run_file_backtest` in the Parquet demo](../examples/parquet_demo/demo.py) for a complete daily-execution example.
