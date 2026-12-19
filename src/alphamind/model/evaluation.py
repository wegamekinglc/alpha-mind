"""Out-of-sample evaluation of daily research panels."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression as Calibrator

from alphamind.data.arrow import (
    as_arrow,
    column_values,
    validate_unique_keys,
    with_column,
    write_parquet,
)
from alphamind.model.composer import train_model
from alphamind.model.modelbase import _vector
from alphamind.model.sampling import sample_uniqueness
from alphamind.model.validation import (
    _TIMESTAMP,
    _count,
    _date_offsets,
    _holdout,
    _time,
    combinatorial_purged_splits,
    walk_forward_splits,
)


def daily_ic(panel, *, probabilities=False) -> pa.Table:
    """Pearson IC and average-tie Rank IC for one prediction per date and code."""
    table = as_arrow(panel)
    validate_unique_keys(table, ["trade_date", "code"], "Predictions")
    dates = _time(table, "trade_date")
    if pc.any(pc.not_equal(dates, pc.floor_temporal(dates, unit="day"))).as_py():
        raise ValueError("Daily IC requires trade_date at UTC midnight")
    table = table.sort_by([("trade_date", "ascending"), ("code", "ascending")])
    _, offsets = _date_offsets(table)
    x, y = (pc.cast(table[name], pa.float64()).to_numpy() for name in ("prediction", "target"))
    metrics = []
    for left, right in zip(offsets[:-1], offsets[1:]):
        pred, actual = x[left:right], y[left:right]
        valid = np.isfinite(pred) & np.isfinite(actual)
        pred, actual = pred[valid], actual[valid]
        count = len(pred)
        ic = rank_ic = None
        if count < 2:
            status = "insufficient"
        elif np.all(pred == pred[0]) or np.all(actual == actual[0]):
            status = "constant"
        else:
            status = "ok"
            ic = np.corrcoef(pred, actual)[0, 1]
            rank_ic = np.corrcoef(rankdata(pred), rankdata(actual))[0, 1]
        record = dict(
            trade_date=table["trade_date"][int(left)].as_py(),
            rows=right - left,
            valid=count,
            coverage=count / (right - left),
            ic=ic,
            rank_ic=rank_ic,
            status=status,
        )
        if probabilities:
            if not np.isin(actual, [0, 1]).all() or np.any((pred < 0) | (pred > 1)):
                raise ValueError("Probability evaluation requires binary labels and probabilities")
            p = np.clip(pred, 1.0e-15, 1.0 - 1.0e-15)
            record.update(
                brier=np.mean((actual - pred) ** 2) if count else None,
                log_loss=-np.mean(actual * np.log(p) + (1 - actual) * np.log1p(-p))
                if count
                else None,
            )
        metrics.append(record)
    return pa.Table.from_pylist(
        metrics,
        schema=pa.schema(
            [
                ("trade_date", _TIMESTAMP),
                ("rows", pa.int64()),
                ("valid", pa.int64()),
                ("coverage", pa.float64()),
                ("ic", pa.float64()),
                ("rank_ic", pa.float64()),
                ("status", pa.string()),
            ]
            + ([("brier", pa.float64()), ("log_loss", pa.float64())] if probabilities else [])
        ),
    )


_FOLDS = pa.schema(
    [
        ("trial_id", pa.string()),
        ("fold_id", pa.int64()),
        ("model_id", pa.string()),
        ("train_start", _TIMESTAMP),
        ("train_end", _TIMESTAMP),
        ("latest_label_available_at", _TIMESTAMP),
        ("validation_start", _TIMESTAMP),
        ("validation_end", _TIMESTAMP),
        ("calibration_start", _TIMESTAMP),
        ("calibration_end", _TIMESTAMP),
        ("calibration_rows", pa.int64()),
        ("calibration_immature", pa.int64()),
        ("test_start", _TIMESTAMP),
        ("test_end", _TIMESTAMP),
        ("train_rows", pa.int64()),
        ("validation_rows", pa.int64()),
        ("test_rows", pa.int64()),
        ("immature", pa.int64()),
        ("purged", pa.int64()),
        ("embargoed", pa.int64()),
        ("test_groups", pa.list_(pa.int64())),
        ("path_ids", pa.list_(pa.int64())),
        ("effective_samples", pa.float64()),
        ("weight_min", pa.float64()),
        ("weight_max", pa.float64()),
        ("max_date_weight_share", pa.float64()),
        ("invalid_targets", pa.int64()),
        ("inner_immature", pa.int64()),
        ("best_iteration", pa.int64()),
        ("prediction_rounds", pa.int64()),
    ]
)


def _trial_table(trial):
    return pa.table({name: pa.array([value], type=pa.string()) for name, value in trial.items()})


def _model_parameters(model):
    if hasattr(model, "params"):
        params = dict(
            model.params,
            num_boost_round=model.num_boost_round,
            eval_sample=model.eval_sample,
            early_stopping_rounds=model.early_stopping_rounds,
        )
    elif hasattr(model.impl, "get_params"):
        params = model.impl.get_params(deep=False)
    else:
        params = {"weights": model.weights}
    return json.dumps(params, sort_keys=True, default=str)


def _sample_weights(table, weight, observations):
    if weight == "uniqueness":
        return sample_uniqueness(table, observations=observations)["sample_weight"].to_numpy()
    return column_values(table, weight) if weight else None


def _fit_fold(model, training, target, weight, ref_date, observations=None):
    y = pc.cast(training[target], pa.float64()).to_numpy()
    finite = np.isfinite(y)
    if not finite.any():
        raise ValueError(f"No finite training targets before {ref_date}")
    training = training.filter(pa.array(finite))
    fields = list(model.features)
    inner_immature = validation_rows = 0
    options = {}
    template = copy.copy(model)
    if hasattr(model.impl, "get_params"):
        # A deep copy of a warm-start estimator would retain its fitted trees.
        template.impl = clone(model.impl)
    if getattr(model, "eval_sample", None):
        fields += [
            name
            for name in ("trade_date", "label_end_date", "label_available_at")
            if name in training.column_names
        ]
        fit_rows, valid_rows = _holdout(training, model.eval_sample)
        validation_rows = len(valid_rows)
        inner_immature = training.num_rows - len(fit_rows) - validation_rows
        validation = training.take(valid_rows)
        training = training.take(fit_rows)
        template.eval_sample = None
        options["eval_set"] = (validation.select(fields), column_values(validation, target))
        options["eval_sample_weight"] = _sample_weights(validation, weight, observations)
    weights = _sample_weights(training, weight, observations)
    fitted, _, _ = train_model(
        ref_date,
        template,
        x_values=training.select(fields),
        y_values=column_values(training, target),
        sample_weight=weights,
        **options,
    )
    if validation_rows:
        fitted.eval_sample = model.eval_sample
    _, offsets = _date_offsets(training)
    effective = float(training.num_rows)
    minimum = maximum = 1.0
    day_weights = np.diff(offsets)
    if weights is not None:
        minimum, maximum = float(np.min(weights)), float(np.max(weights))
        normalized = np.asarray(weights, dtype=float) / maximum
        effective = normalized.sum() ** 2 / np.dot(normalized, normalized)
        day_weights = np.add.reduceat(normalized, offsets[:-1])
    availability = (
        "label_available_at" if "label_available_at" in training.column_names else "label_end_date"
    )
    details = dict(
        train_start=training["trade_date"][0].as_py(),
        train_end=training["trade_date"][-1].as_py(),
        latest_label_available_at=pc.max(training[availability]).as_py(),
        train_rows=training.num_rows,
        effective_samples=effective,
        weight_min=minimum,
        weight_max=maximum,
        max_date_weight_share=day_weights.max() / day_weights.sum(),
        validation_rows=validation_rows,
        inner_immature=inner_immature,
        invalid_targets=int((~finite).sum()),
        validation_start=getattr(fitted, "validation_start", None),
        validation_end=getattr(fitted, "validation_end", None),
        best_iteration=getattr(fitted.impl, "best_iteration", None),
        prediction_rounds=getattr(fitted, "prediction_rounds", None),
    )
    return fitted, details


def _validate_features(model, target, sample_weight):
    reserved = {
        "dx",
        "target",
        "exit_price",
        "touch",
        "net_return",
        target,
        "trade_date",
        "code",
        "label_start",
        "label_end_date",
        "label_available_at",
        sample_weight,
    }
    if not model.features or reserved.intersection(model.features):
        raise ValueError("Model features must exclude targets, label times and sample weights")


def run_walk_forward(
    panel, model, *, trial_id, min_train_dates, train_dates=None, test_dates=1, **options
):
    """Refit a fresh estimator per forward fold and optionally keep a Parquet trial record."""
    split = dict(min_train_dates=min_train_dates, train_dates=train_dates, test_dates=test_dates)
    return _run(panel, model, trial_id, "walk_forward", split, **options)


def run_cpcv(panel, model, *, trial_id, n_groups=6, test_groups=2, embargo=0, **options):
    """Refit on purged complements and reconstruct complete research paths."""
    split = dict(n_groups=n_groups, test_groups=test_groups, embargo=embargo)
    return _run(panel, model, trial_id, "cpcv", split, **options)


def _check_classes(fitted, actual):
    # Native binary:logistic uses the fixed labels 0 and 1.
    classes = getattr(fitted.impl, "classes_", (0, 1))
    values = pc.cast(actual, pa.float64()).to_numpy()
    if not np.isin(values[np.isfinite(values)], classes).all():
        raise ValueError("Unexpected class outside the fitted binary labels")


def _probabilities(fitted, features, positive_class, calibration, target):
    def probability(table):
        values = fitted.predict_probability(table, positive_class=positive_class)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Expected finite probabilities in [0,1]")
        return values

    p = probability(features)
    if calibration is None:
        return p

    def logits(values):
        return logit(np.clip(values, 1.0e-12, 1.0 - 1.0e-12)).reshape((-1, 1))

    _check_classes(fitted, calibration[target])
    y = column_values(calibration, target)
    if not np.isfinite(y).all() or len(np.unique(y)) != 2:
        raise ValueError("Calibration requires both classes and complete labels")
    calibrator = Calibrator().fit(
        logits(probability(calibration.select(fitted.features))), y == positive_class
    )
    return calibrator.predict_proba(logits(p))[:, 1]


def _run(
    panel,
    model,
    trial_id,
    validation,
    split,
    *,
    target="dx",
    sample_weight=None,
    positive_class=None,
    calibration_dates=None,
    observations=None,
    output_dir=None,
    data_version=None,
    code_version=None,
    hypothesis=None,
    metadata=None,
):
    if not isinstance(trial_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", trial_id):
        raise ValueError("trial_id must be a simple identifier")
    directory = Path(output_dir) / trial_id if output_dir is not None else None
    trial = dict(
        trial_id=trial_id,
        status="running",
        error=None,
        hypothesis=hypothesis,
        data_version=data_version,
        code_version=code_version,
        model=type(model).__name__,
        features=json.dumps(model.features),
        parameters=_model_parameters(model),
        validation=validation,
        positive_class=json.dumps(positive_class, default=str),
        calibration_dates=json.dumps(calibration_dates, default=str),
        metadata=json.dumps(metadata, sort_keys=True, default=str),
        split=json.dumps(split, default=str),
        target=target,
        sample_weight=sample_weight,
    )
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
        write_parquet(_trial_table(trial), directory / "trials.parquet")
    folds, predictions = [], []
    stage = "panel validation"
    try:
        table = as_arrow(panel)
        if observations is not None:
            observations = as_arrow(observations)
        for name in ("feature_available_at", "decision_at", "label_start", "label_available_at"):
            if name in table.column_names:
                table = with_column(table, name, _time(table, name))
        _validate_features(model, target, sample_weight)
        probabilities = positive_class is not None
        if calibration_dates is not None:
            _count(calibration_dates, "calibration_dates")
            if not probabilities:
                raise ValueError("calibration_dates requires positive_class")
        splitter = (
            walk_forward_splits if validation == "walk_forward" else combinatorial_purged_splits
        )
        stage = "date split"
        for fold in splitter(table, **split):
            test = table.take(fold.test)
            start = test["trade_date"][0].as_py()
            stage = f"fit for {start.date()}"
            train = table.take(fold.train)
            calibration = None
            skipped = 0
            if calibration_dates is not None:
                fit_rows, cal_rows = _holdout(train, calibration_dates)
                skipped = len(train) - len(fit_rows) - len(cal_rows)
                train, calibration = train.take(fit_rows), train.take(cal_rows)
            fitted, details = _fit_fold(model, train, target, sample_weight, start, observations)
            details.update(
                calibration_start=calibration["trade_date"][0].as_py()
                if calibration is not None
                else None,
                calibration_end=calibration["trade_date"][-1].as_py()
                if calibration is not None
                else None,
                calibration_rows=len(calibration) if calibration is not None else 0,
                calibration_immature=skipped,
            )
            stage = f"prediction for {start.date()}"
            identity = dict(
                trial_id=trial_id, fold_id=fold.fold_id, model_id=f"{trial_id}/{fold.fold_id}"
            )
            features = test.select(model.features)
            actual = test[target]
            if probabilities:
                values = _probabilities(fitted, features, positive_class, calibration, target)
                _check_classes(fitted, actual)
                actual = pc.if_else(
                    pc.is_finite(actual), pc.cast(pc.equal(actual, positive_class), pa.int8()), None
                )
            else:
                values = _vector(fitted.predict(features), test.num_rows, "prediction")
            keys = [
                "trade_date",
                "code",
                "feature_available_at",
                "decision_at",
                "label_start",
                "label_end_date",
                "label_available_at",
                "dx",
            ]
            output = test.select([name for name in keys if name in table.column_names])
            output = output.append_column("target", actual).append_column(
                "prediction", pa.array(values)
            )
            for name, value in identity.items():
                output = output.append_column(name, pa.repeat(value, test.num_rows))
            if fold.path_ids:
                output = output.append_column(
                    "path_id", pa.array(np.repeat(fold.path_ids, fold.group_sizes))
                )
            predictions.append(output)
            folds.append(
                dict(
                    **identity,
                    **details,
                    test_start=start,
                    test_end=test["trade_date"][-1].as_py(),
                    test_rows=test.num_rows,
                    immature=fold.immature,
                    purged=fold.purged,
                    embargoed=fold.embargoed,
                    test_groups=fold.test_groups,
                    path_ids=fold.path_ids,
                )
            )
            stage = "date split"
        stage = "daily metrics"
        scores = pa.concat_tables(predictions)
        if validation == "cpcv":
            scores = scores.sort_by(
                [(key, "ascending") for key in ("path_id", "trade_date", "code")]
            )
            paths = []
            for left in range(0, scores.num_rows, table.num_rows):
                part = scores.slice(left, table.num_rows)
                daily = daily_ic(part, probabilities=probabilities)
                paths.append(
                    daily.append_column("path_id", pa.repeat(part["path_id"][0], daily.num_rows))
                )
            metrics = pa.concat_tables(paths)
        else:
            metrics = daily_ic(scores, probabilities=probabilities)
        result = dict(
            folds=pa.Table.from_pylist(folds, schema=_FOLDS),
            predictions=scores,
            metrics=metrics.append_column("trial_id", pa.repeat(trial_id, metrics.num_rows)),
        )
        if directory is not None:
            stage = "Parquet output"
            for name, table in result.items():
                write_parquet(table, directory / f"{name}.parquet")
    except Exception as exc:
        if directory is not None:
            trial.update(
                status="failed",
                error=f"{type(exc).__name__} during {stage} after {len(folds)} completed folds",
            )
            write_parquet(pa.Table.from_pylist(folds, schema=_FOLDS), directory / "folds.parquet")
            write_parquet(_trial_table(trial), directory / "trials.parquet")
        raise
    trial["status"] = "completed"
    result["trials"] = _trial_table(trial)
    if directory is not None:
        write_parquet(result["trials"], directory / "trials.parquet")
    return result
