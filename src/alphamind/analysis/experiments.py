"""Paired prediction comparisons and fold-local feature diagnostics."""

import copy
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import as_arrow, column_values, validate_unique_keys, with_column
from alphamind.model.evaluation import _fit_fold, _validate_features, daily_ic
from alphamind.model.linearmodel import ConstLinearModel
from alphamind.model.modelbase import _vector
from alphamind.model.validation import _count, walk_forward_splits


def compare_predictions(baseline, candidate):
    """Pair by day and code, scoring both sides on the same finite subset."""
    keys = ["trade_date", "code"]
    order = [(k, "ascending") for k in keys]
    a, b = (as_arrow(t).sort_by(order) for t in (baseline, candidate))
    if not a.num_rows or not a.select(keys).equals(b.select(keys)):
        raise ValueError("Prediction keys must match")
    for field in ("target", "dx", "label_start", "label_end_date"):
        if field == "target" or field in a.column_names or field in b.column_names:
            if field not in a.column_names or field not in b.column_names:
                raise ValueError(f"Missing {field}")
            equal = (
                np.array_equal(a[field].to_numpy(), b[field].to_numpy(), equal_nan=True)
                if field in ("target", "dx")
                else a[field].equals(b[field])
            )
            if not equal:
                raise ValueError(f"Prediction {field} values must match")
    valid = np.isfinite(column_values(a, "prediction")) & np.isfinite(
        column_values(b, "prediction")
    )

    def score(t):
        return daily_ic(with_column(t, "prediction", pc.if_else(valid, t["prediction"], None)))

    base, other = score(a), score(b)
    result = base.select(["trade_date", "rows", "valid", "coverage"])
    for metric in ("ic", "rank_ic"):
        result = (
            result.append_column("baseline_" + metric, base[metric])
            .append_column("candidate_" + metric, other[metric])
            .append_column(metric + "_delta", pc.subtract(other[metric], base[metric]))
        )
    return result


def _group_values(column):
    if not pa.types.is_timestamp(column.type):
        return column.to_pylist()
    # Convert each instant once, retaining Python equality for local times and nulls.
    encoded = pc.dictionary_encode(column.combine_chunks())
    values = encoded.dictionary.to_pylist()
    return (values[i] if i is not None else None for i in encoded.indices.to_pylist())


def _permutation(test, strata, rng):
    groups = {}
    columns = [_group_values(test[name]) for name in ["trade_date"] + list(strata)]
    for i, row in enumerate(zip(*columns)):
        groups.setdefault(row, []).append(i)
    indices = np.empty(test.num_rows, dtype=np.int64)
    for positions in groups.values():
        indices[positions] = rng.permutation(positions)
    return indices


def out_of_sample_importance(
    panel,
    model,
    *,
    min_train_dates,
    seed,
    repeats=1,
    groups=None,
    strata=(),
    test_dates=1,
    train_dates=None,
    target="dx",
    sample_weight=None,
    observations=None,
):
    """Measure held-out MSE for joint permutations, isolated groups and refitted ablations."""
    repeats = _count(repeats, "repeats")
    table = as_arrow(panel)
    if observations is not None:
        observations = as_arrow(observations)
    _validate_features(model, target, sample_weight)
    if isinstance(model, ConstLinearModel):
        raise ValueError("Importance requires a trainable model")
    if groups is None:
        groups = {f: [f] for f in model.features}
    if not groups or any(
        not cols or not set(cols) <= set(model.features) for cols in groups.values()
    ):
        raise ValueError("Each group must contain known features")
    if set(strata) & {target, "dx", "label_end_date", "label_start", "label_available_at"}:
        raise ValueError("Permutation strata must be known at decision time")
    rows = []
    rng = np.random.default_rng(seed)
    for fold in walk_forward_splits(
        table, min_train_dates=min_train_dates, train_dates=train_dates, test_dates=test_dates
    ):
        train, test = table.take(fold.train), table.take(fold.test)
        y = column_values(test, target).astype(float)
        valid = np.isfinite(y)
        if not valid.any():
            raise ValueError("Importance requires held-out targets")
        start = test["trade_date"][0].as_py()

        def fit(features):
            template = copy.copy(model)
            template.features = features
            return _fit_fold(template, train, target, sample_weight, start, observations)[0]

        def loss(fitted, data):
            pred = _vector(fitted.predict(data.select(fitted.features)), len(y), "prediction")
            if not np.isfinite(pred[valid]).all():
                raise ValueError("Importance requires finite predictions")
            return np.mean((pred[valid] - y[valid]) ** 2)

        full = fit(model.features)
        base = loss(full, test)
        losses = {name: [] for name in groups}
        for _ in range(repeats):
            indices = _permutation(test, strata, rng)
            for name, cols in groups.items():
                shuffled = test
                for field in cols:
                    shuffled = with_column(shuffled, field, pc.take(test[field], indices))
                losses[name].append(loss(full, shuffled) - base)
        for name, cols in groups.items():
            remaining = [f for f in model.features if f not in cols]
            single = [f for f in model.features if f in cols]
            rows.append(
                dict(
                    fold_id=fold.fold_id,
                    test_start=start,
                    test_end=test["trade_date"][-1].as_py(),
                    valid=int(valid.sum()),
                    seed=seed,
                    group=name,
                    features=json.dumps(single),
                    baseline_mse=base,
                    repeats=repeats,
                    permutation_increase=np.mean(losses[name]),
                    permutation_std=np.std(losses[name]),
                    single_mse=loss(fit(single), test) if remaining else base,
                    drop_increase=loss(fit(remaining), test) - base if remaining else None,
                )
            )
    return pa.Table.from_pylist(rows)


def block_mean_interval(daily, *, column, block_size, seed, draws=1000, confidence=0.95):
    """Percentile interval for a daily mean using circular blocks of observed dates."""
    table = as_arrow(daily).sort_by("trade_date")
    validate_unique_keys(table, ["trade_date"], "Daily observations")
    values = column_values(table, column).astype(float)
    size = _count(block_size, "block_size")
    draws = _count(draws, "draws", 2)
    if size >= len(table) or not 0 < confidence < 1:
        raise ValueError("Choose a block smaller than the sample and confidence in (0,1)")
    if not np.isfinite(values).all():
        raise ValueError("Daily observations must be finite")
    rng = np.random.default_rng(seed)
    n = len(values)
    offsets = np.arange(size)
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(n, size=(n + size - 1) // size)
        indices = (starts[:, None] + offsets).ravel()[:n] % n
        means[i] = values[indices].mean()
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return pa.Table.from_pylist(
        [
            dict(
                metric=column,
                days=n,
                mean=values.mean(),
                lower=lower,
                upper=upper,
                confidence=confidence,
                block_size=size,
                draws=draws,
                seed=seed,
            )
        ]
    )
