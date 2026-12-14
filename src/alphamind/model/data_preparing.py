from __future__ import annotations

import bisect
from inspect import signature
from numbers import Integral
from typing import Iterable, Literal, Optional, Union

import calc_flow as cf
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import (
    as_arrow,
    column_values,
    drop_nulls,
    from_numpy,
    timestamp_scalar,
    to_numpy,
    validate_unique_keys,
    with_column,
)
from alphamind.data.calendar import (
    BizDayConventions,
    DateGeneration,
    Period,
    advanceDateByCalendar,
    makeSchedule,
)
from alphamind.data.engines.sqlengine import SqlEngine, total_risk_factors
from alphamind.data.engines.universe import Universe
from alphamind.data.processing import factor_processing
from alphamind.data.transformer import Transformer
from alphamind.utilities import alpha_logger, map_freq


def _ordered_input(table):
    schema = pa.schema(
        [
            pa.field(
                field.name,
                field.type,
                nullable=False if field.name in ("trade_date", "code") else field.nullable,
            )
            for field in table.schema
        ]
    )
    table = pa.Table.from_arrays(table.columns, schema=schema)
    source = cf.table_input(
        "input",
        schema=schema,
        entity_by=("code",),
        event_time="trade_date",
        sequence_by=("trade_date",),
    )
    return table, source


def _forward_fill(table, columns):
    table = as_arrow(table).sort_by([("code", "ascending"), ("trade_date", "ascending")])
    table, source = _ordered_input(table)
    temporary = {f"__fill_{index}": name for index, name in enumerate(columns)}
    result = source.with_columns(
        {temporary_name: cf.ts.last(source[name]) for temporary_name, name in temporary.items()}
    ).collect(table)
    for temporary_name, name in temporary.items():
        result = with_column(result, name, result[temporary_name])
    return result.drop(list(temporary))


def _median_fill(table, columns):
    table = as_arrow(table)
    projections = []
    for name in table.column_names:
        quoted = name.replace('"', '""')
        if name in columns:
            projections.append(
                f'COALESCE("{quoted}", MEDIAN("{quoted}") OVER (PARTITION BY trade_date)) '
                f'AS "{quoted}"'
            )
        else:
            projections.append(f'"{quoted}"')
    query = "SELECT " + ", ".join(projections) + " FROM input"
    return cf.compute(table, lambda input_table: input_table.sql(query))


def _merge_df(engine, names, factor_df, target_df, universe, dates, risk_model, neutralized_risk):
    risk_df = engine.fetch_risk_model_range(universe, dates=dates, risk_model=risk_model)[1]
    used_risks = sorted(set(total_risk_factors).difference(names))
    risk_df = drop_nulls(risk_df.select(["trade_date", "code"] + used_risks))
    target_df = drop_nulls(target_df.join(risk_df, keys=["trade_date", "code"], join_type="inner"))
    if neutralized_risk:
        train_x = factor_df.join(risk_df, keys=["trade_date", "code"], join_type="inner")
        train_y = target_df
    else:
        train_x = factor_df
        train_y = target_df
    order = [("trade_date", "ascending"), ("code", "ascending")]
    train_x = train_x.sort_by(order)
    train_y = train_y.sort_by(order)
    target_df = target_df.sort_by(order)
    risk_exp = to_numpy(train_x, neutralized_risk, dtype=float) if neutralized_risk else None
    x_values = to_numpy(train_x, names, dtype=float)
    y_values = to_numpy(train_y, ["dx"], dtype=float)
    codes = column_values(train_x, "code")
    date_label = pc.cast(
        pc.cast(train_x["trade_date"], pa.timestamp("us", tz="UTC")), pa.int64()
    ).to_numpy(zero_copy_only=False)
    dates = np.unique(date_label)
    return target_df, dates, date_label, risk_exp, x_values, y_values, train_x, train_y, codes


def _fit_target(engine, universe, dates, fit_target, horizon, frequency):
    if fit_target is None:
        return engine.fetch_dx_return_range(universe, dates=dates, horizon=horizon)
    one_more = advanceDateByCalendar("china.sse", dates[-1], frequency).strftime("%Y-%m-%d")
    target = engine.fetch_factor_range_forward(
        universe, factors=fit_target, dates=list(dates) + [one_more]
    )
    values = pa.array(
        [timestamp_scalar(value).value for value in dates], type=pa.timestamp("us", tz="UTC")
    )
    target = target.filter(pc.is_in(target["trade_date"], value_set=values))
    return _forward_fill(target, ["dx"])


def prepare_data(
    engine: SqlEngine,
    factors: Union[Transformer, Iterable[object]],
    start_date: str,
    end_date: str,
    frequency: str,
    universe: Universe,
    benchmark: int,
    warm_start: int = 0,
    fit_target: Union[Transformer, object] = None,
):
    if warm_start > 0:
        period = Period(frequency)
        period = Period(length=-warm_start * period.length(), units=period.units())
        start_date = advanceDateByCalendar("china.sse", start_date, period).strftime("%Y-%m-%d")
    dates = [
        value.strftime("%Y-%m-%d")
        for value in makeSchedule(
            start_date,
            end_date,
            frequency,
            calendar="china.sse",
            dateRule=BizDayConventions.Following,
            dateGenerationRule=DateGeneration.Forward,
        )
    ]
    horizon = map_freq(frequency)
    transformer = factors if isinstance(factors, Transformer) else Transformer(factors)
    factor_df = engine.fetch_factor_range(universe, factors=transformer, dates=dates)
    target_df = _fit_target(engine, universe, dates, fit_target, horizon, frequency)
    industry_df = engine.fetch_industry_range(universe, dates=dates)
    benchmark_df = engine.fetch_benchmark_range(benchmark, dates=dates)
    keys = ["trade_date", "code"]
    data = drop_nulls(factor_df.join(target_df, keys=keys, join_type="inner"))
    data = data.join(benchmark_df, keys=keys, join_type="left outer")
    data = with_column(data, "weight", pc.fill_null(data["weight"], 0.0))
    data = drop_nulls(data.join(industry_df, keys=keys, join_type="inner"))
    return (
        dates,
        data.select(keys + ["dx"]),
        data.select(keys + ["weight", "industry_code", "industry"] + transformer.names),
    )


def batch_processing(
    names,
    x_values,
    y_values,
    groups,
    group_label,
    batch,
    risk_exp,
    pre_process,
    post_process,
    codes,
):
    train_x_buckets, train_y_buckets, train_risk_buckets = {}, {}, {}
    predict_x_buckets, predict_y_buckets, predict_risk_buckets = {}, {}, {}
    predict_codes_bucket = {}
    for index, start in enumerate(groups[:-batch]):
        end = groups[index + batch]
        left = bisect.bisect_left(group_label, start)
        right = bisect.bisect_left(group_label, end)
        raw_x = x_values[left:right]
        raw_y = y_values[left:right]
        risks = risk_exp[left:right] if risk_exp is not None else None
        train_x_buckets[end] = from_numpy(
            factor_processing(
                raw_x, pre_process=pre_process, risk_factors=risks, post_process=post_process
            ),
            names,
        )
        train_y_buckets[end] = factor_processing(
            raw_y, pre_process=pre_process, risk_factors=risks, post_process=post_process
        )
        train_risk_buckets[end] = risks
        left = bisect.bisect_right(group_label, start)
        right = bisect.bisect_right(group_label, end)
        sub_dates = group_label[left:right]
        raw_x = x_values[left:right]
        sub_codes = codes[left:right]
        risks = risk_exp[left:right] if risk_exp is not None else None
        processed = factor_processing(
            raw_x, pre_process=pre_process, risk_factors=risks, post_process=post_process
        )
        inner_left = bisect.bisect_left(sub_dates, end)
        inner_right = bisect.bisect_right(sub_dates, end)
        predict_x_buckets[end] = from_numpy(processed[inner_left:inner_right], names)
        if risks is not None:
            predict_risk_buckets[end] = risks[inner_left:inner_right]
        predict_codes_bucket[end] = sub_codes[inner_left:inner_right]
        raw_y = y_values[left:right]
        if len(raw_y) > 0:
            processed_y = factor_processing(
                raw_y, pre_process=pre_process, risk_factors=risks, post_process=post_process
            )
            predict_y_buckets[end] = processed_y[inner_left:inner_right]
    return (
        train_x_buckets,
        train_y_buckets,
        train_risk_buckets,
        predict_x_buckets,
        predict_y_buckets,
        predict_risk_buckets if risk_exp is not None else None,
        predict_codes_bucket,
    )


def fetch_data_package(
    engine: SqlEngine,
    alpha_factors: Iterable[object],
    start_date: str,
    end_date: str,
    frequency: str,
    universe: Universe,
    benchmark: int,
    warm_start: int = 0,
    batch: int = 1,
    neutralized_risk: Iterable[str] = None,
    risk_model: str = "short",
    pre_process: Iterable[object] = None,
    post_process: Iterable[object] = None,
    fit_target: Union[Transformer, object] = None,
) -> dict:
    transformer = Transformer(alpha_factors)
    dates, target_df, factor_df = prepare_data(
        engine,
        transformer,
        start_date,
        end_date,
        frequency,
        universe,
        benchmark,
        warm_start + batch,
        fit_target=fit_target,
    )
    target_df, dates, date_label, risk_exp, x_values, y_values, train_x, _, codes = _merge_df(
        engine,
        transformer.names,
        factor_df,
        target_df,
        universe,
        dates,
        risk_model,
        neutralized_risk,
    )
    for name in ("weight", "industry", "industry_code"):
        target_df = with_column(target_df, name, train_x[name])
    if neutralized_risk:
        for index, name in enumerate(neutralized_risk):
            target_df = with_column(target_df, name, risk_exp[:, index])
    buckets = batch_processing(
        transformer.names,
        x_values,
        y_values,
        dates,
        date_label,
        batch,
        risk_exp,
        pre_process,
        post_process,
        codes,
    )
    (train_x, train_y, train_risk, predict_x, predict_y, predict_risk, predict_codes) = buckets

    start_timestamp = timestamp_scalar(start_date)

    def recent(mapping):
        return {
            pa.scalar(int(key), type=start_timestamp.type).as_py(): value
            for key, value in mapping.items()
            if key >= start_timestamp.value
        }

    train_x, train_y, train_risk = recent(train_x), recent(train_y), recent(train_risk)
    predict_x, predict_y, predict_codes = (
        recent(predict_x),
        recent(predict_y),
        recent(predict_codes),
    )
    predict_risk = recent(predict_risk) if predict_risk is not None else None
    return {
        "x_names": transformer.names,
        "settlement": target_df.filter(pc.greater_equal(target_df["trade_date"], start_timestamp)),
        "train": {"x": train_x, "y": train_y, "risk": train_risk},
        "predict": {"x": predict_x, "y": predict_y, "risk": predict_risk, "code": predict_codes},
    }


def _training_dates(ref_date, frequency, batch, warm_start):
    period = Period(frequency)
    period = Period(length=-(warm_start + batch) * period.length(), units=period.units())
    start = advanceDateByCalendar("china.sse", ref_date, period, BizDayConventions.Following)
    dates = makeSchedule(
        start,
        ref_date,
        frequency,
        calendar="china.sse",
        dateRule=BizDayConventions.Following,
        dateGenerationRule=DateGeneration.Backward,
    )
    return [value.strftime("%Y-%m-%d") for value in dates]


def _training_window(
    engine, transformer, ref_date, frequency, universe, batch, warm_start, fit_target
):
    date_strings = _training_dates(ref_date, frequency, batch, warm_start)
    factor_df = engine.fetch_factor_range(universe, factors=transformer, dates=date_strings)
    target_df = _fit_target(
        engine, universe, date_strings, fit_target, map_freq(frequency), frequency
    )
    return factor_df, target_df, date_strings


def _validate_label_cutoff(label_cutoff, batch):
    if label_cutoff not in (None, "prior_session"):
        raise ValueError(f"Unknown label_cutoff: {label_cutoff!r}")
    if label_cutoff is not None and (
        isinstance(batch, bool) or not isinstance(batch, Integral) or batch <= 0
    ):
        raise ValueError("label_cutoff='prior_session' requires a positive integer batch")


def _prior_session_dates(decision, frequency, batch, warm_start):
    period = Period(frequency)
    if period.length() <= 0:
        raise ValueError(f"Training frequency must be positive for {decision}")
    previous = Period(length=-period.length(), units=period.units())
    convention = BizDayConventions.Preceding
    day = advanceDateByCalendar("china.sse", decision, "0b", convention)
    dates = [day.strftime("%Y-%m-%d")]
    # Count backward from the decision anchor to retain each scheduled slot
    # when month-end adjustment moves the dates earlier than the initial anchor.
    for _ in range(batch + max(warm_start, 0) - (day.date() < decision)):
        day = advanceDateByCalendar("china.sse", day, previous, convention)
        dates.append(day.strftime("%Y-%m-%d"))
    return dates[::-1]


def _scheduled_rows(table, columns, dates, source):
    missing = [name for name in columns if table.schema.get_field_index(name) < 0]
    if missing:
        raise ValueError(f"{source} requires exactly one of each column: {missing}")
    try:
        table = as_arrow(table.select(columns))
        if table["trade_date"].null_count:
            raise ValueError(f"{source} has a null key in trade_date")
        table = table.filter(pc.is_in(table["trade_date"], value_set=dates))
    except pa.ArrowException as exc:
        raise ValueError(f"{source}: {exc}") from exc
    validate_unique_keys(table, ["trade_date", "code"], source)
    return table


def _available_labels(factors, targets, ref, ref_date):
    ends = targets["label_end_date"]
    malformed = targets.filter(
        pc.or_kleene(
            pc.not_equal(ends, pc.floor_temporal(ends, unit="day")),
            pc.less_equal(ends, targets["trade_date"]),
        )
    )
    if malformed.num_rows:
        label = (
            malformed.select(["trade_date", "code", "label_end_date"]).slice(0, 1).to_pylist()[0]
        )
        raise ValueError(f"Malformed label_end_date for training on {ref_date}: {label!r}")
    keys = ["trade_date", "code"]
    labels = factors.select(keys).join(targets, keys=keys, join_type="left outer")
    valid = pc.fill_null(
        pc.and_kleene(
            pc.is_finite(pc.cast(labels["dx"], pa.float64())), pc.is_valid(labels["label_end_date"])
        ),
        False,
    )
    known = labels.filter(valid)
    eligible = known.filter(pc.less(known["label_end_date"], ref))
    alpha_logger.info(
        "Training on %s with label_cutoff=prior_session: missing_or_invalid=%d immature=%d",
        ref_date,
        labels.num_rows - known.num_rows,
        known.num_rows - eligible.num_rows,
    )
    return eligible.drop(["label_end_date"])


def _prior_session_training(
    engine,
    transformer,
    ref_date,
    frequency,
    universe,
    batch,
    warm_start,
    risk_model,
    neutralized_risk,
    pre_process,
    post_process,
):
    decision = timestamp_scalar(ref_date).as_py().date()
    ref = timestamp_scalar(decision)
    dates = _prior_session_dates(decision, frequency, batch, warm_start)
    sample_dates = [day for day in dates if day < decision.isoformat()][-batch:]
    fetch_labels = getattr(engine, "fetch_dx_return_range", None)
    options = dict(dates=dates, horizon=map_freq(frequency), include_label_end_date=True)
    try:
        signature(fetch_labels).bind(universe, **options)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Engine does not support label_end_date for training on {ref_date}"
        ) from exc
    try:
        targets = fetch_labels(universe, **options)
    except NotImplementedError as exc:
        raise ValueError(
            f"Engine does not support label_end_date for training on {ref_date}"
        ) from exc
    if "label_end_date" not in targets.column_names:
        raise ValueError(f"Missing label_end_date for training on {ref_date}")

    dates_array = pa.array([timestamp_scalar(day).value for day in sample_dates], type=ref.type)
    keys = ["trade_date", "code"]
    names = transformer.names
    risk_names = list(neutralized_risk) if neutralized_risk is not None else []
    risk_columns = sorted(set(total_risk_factors).difference(names).union(risk_names))
    factors = _scheduled_rows(
        engine.fetch_factor_range(universe, factors=transformer, dates=dates),
        keys + names,
        dates_array,
        f"Factors for {ref_date}",
    )
    targets = _scheduled_rows(
        targets,
        keys + ["dx", "label_end_date"],
        dates_array,
        f"Labels for {ref_date}",
    )
    risks = _scheduled_rows(
        engine.fetch_risk_model_range(universe, dates=sample_dates, risk_model=risk_model)[1],
        keys + risk_columns,
        dates_array,
        f"Risk exposures for {ref_date}",
    )
    try:
        labels = _available_labels(factors, targets, ref, ref_date)
    except pa.ArrowException as exc:
        raise ValueError(f"Invalid labels for training on {ref_date}: {exc}") from exc
    risk_prefix = "__risk_"
    while any(name.startswith(risk_prefix) for name in names):
        risk_prefix = "_" + risk_prefix
    exposure_columns = [risk_prefix + name for name in risk_columns]
    label_column = "dx"
    while label_column in names:
        label_column = "_" + label_column
    rows = (
        factors.join(risks.rename_columns(keys + exposure_columns), keys=keys, join_type="inner")
        .join(labels.rename_columns(keys + [label_column]), keys=keys, join_type="inner")
        .sort_by([(key, "ascending") for key in keys])
    )
    x_values = to_numpy(rows, names, dtype=float)
    risk_values = to_numpy(rows, exposure_columns, dtype=float)
    usable = np.isfinite(x_values).all(axis=1) & np.isfinite(risk_values).all(axis=1)
    if not usable.any():
        raise ValueError(f"No eligible samples for training on {ref_date}")

    neutralized_columns = [risk_columns.index(name) for name in risk_names]
    risk_exp = risk_values[usable][:, neutralized_columns] if risk_names else None
    processing = dict(pre_process=pre_process, risk_factors=risk_exp, post_process=post_process)
    return {
        "x_names": names,
        "train": {
            "x": from_numpy(factor_processing(x_values[usable], **processing), names),
            "y": factor_processing(
                to_numpy(rows, [label_column], dtype=float)[usable], **processing
            ),
            "code": column_values(rows, "code")[usable],
        },
    }


def fetch_train_phase(
    engine,
    alpha_factors,
    ref_date,
    frequency,
    universe,
    batch=1,
    neutralized_risk=None,
    risk_model="short",
    pre_process=None,
    post_process=None,
    warm_start=0,
    fit_target=None,
    *,
    label_cutoff: Optional[Literal["prior_session"]] = None,
) -> dict:
    _validate_label_cutoff(label_cutoff, batch)
    if label_cutoff is not None and fit_target is not None:
        raise ValueError(
            f"Custom fit_target is unsupported with label_cutoff for training on {ref_date}"
        )
    transformer = (
        alpha_factors if isinstance(alpha_factors, Transformer) else Transformer(alpha_factors)
    )
    if label_cutoff is not None:
        return _prior_session_training(
            engine,
            transformer,
            ref_date,
            frequency,
            universe,
            int(batch),
            warm_start,
            risk_model,
            neutralized_risk,
            pre_process,
            post_process,
        )
    factor_df, target_df, date_strings = _training_window(
        engine, transformer, ref_date, frequency, universe, batch, warm_start, fit_target
    )
    keys = ["trade_date", "code"]
    data = drop_nulls(factor_df.join(target_df, keys=keys, join_type="inner"))
    target = data.select(keys + ["dx"])
    factors = data.select(keys + transformer.names)
    target, dates, date_label, risk_exp, x_values, y_values, _, _, codes = _merge_df(
        engine,
        transformer.names,
        factors,
        target,
        universe,
        date_strings,
        risk_model,
        neutralized_risk,
    )
    ref_timestamp = timestamp_scalar(ref_date).value
    if dates[-1] == ref_timestamp:
        if len(dates) < 2:
            raise ValueError(f"No previous data for training for the date {ref_date}")
        end = dates[-2]
        start = dates[-batch - 1] if batch <= len(dates) - 1 else dates[0]
    else:
        end = dates[-1]
        start = dates[-batch] if batch <= len(dates) else dates[0]
    index = (date_label >= start) & (date_label <= end)
    risks = risk_exp[index] if risk_exp is not None else None
    processed_x = factor_processing(
        x_values[index], pre_process=pre_process, risk_factors=risks, post_process=post_process
    )
    processed_y = factor_processing(
        y_values[index], pre_process=pre_process, risk_factors=risks, post_process=post_process
    )
    return {
        "x_names": transformer.names,
        "train": {
            "x": from_numpy(processed_x, transformer.names),
            "y": processed_y,
            "code": codes[index],
        },
    }


def fetch_predict_phase(
    engine,
    alpha_factors,
    ref_date,
    frequency,
    universe,
    batch=1,
    neutralized_risk=None,
    risk_model="short",
    pre_process=None,
    post_process=None,
    warm_start=0,
    fillna=None,
    fit_target=None,
):
    transformer = (
        alpha_factors if isinstance(alpha_factors, Transformer) else Transformer(alpha_factors)
    )
    factor_df, target_df, date_strings = _training_window(
        engine, transformer, ref_date, frequency, universe, batch, warm_start, fit_target
    )
    factor_df = _median_fill(factor_df, transformer.names) if fillna else drop_nulls(factor_df)
    keys = ["trade_date", "code"]
    if neutralized_risk:
        risk_df = engine.fetch_risk_model_range(
            universe, dates=sorted(set(factor_df["trade_date"].to_pylist())), risk_model=risk_model
        )[1]
        used = sorted(set(neutralized_risk).difference(transformer.names))
        risk_df = drop_nulls(risk_df.select(keys + used))
        factor_df = factor_df.join(risk_df, keys=keys, join_type="inner")
    train_x = factor_df.join(target_df, keys=keys, join_type="left outer")
    train_x = drop_nulls(train_x, [name for name in train_x.column_names if name != "dx"])
    train_x = train_x.sort_by([("trade_date", "ascending")])
    risk_exp = to_numpy(train_x, neutralized_risk, dtype=float) if neutralized_risk else None
    x_values = to_numpy(train_x, transformer.names, dtype=float)
    y_values = to_numpy(train_x, ["dx"], dtype=float)
    date_label = pc.cast(train_x["trade_date"], pa.int64()).to_numpy(zero_copy_only=False)
    dates = np.unique(date_label)
    if not len(dates) or dates[-1] != timestamp_scalar(ref_date).value:
        return {
            "x_names": transformer.names,
            "predict": {
                "x": from_numpy(None, transformer.names),
                "code": np.array([]),
                "y": np.array([]),
            },
        }
    end = dates[-1]
    start = dates[-batch] if batch <= len(dates) else dates[0]
    left = bisect.bisect_left(date_label, start)
    right = bisect.bisect_right(date_label, end)
    risks = risk_exp[left:right] if risk_exp is not None else None
    processed_x = factor_processing(
        x_values[left:right], pre_process=pre_process, risk_factors=risks, post_process=post_process
    )
    processed_y = factor_processing(
        y_values[left:right], pre_process=pre_process, risk_factors=risks, post_process=post_process
    )
    sub_dates = date_label[left:right]
    inner_left = bisect.bisect_left(sub_dates, end)
    inner_right = bisect.bisect_right(sub_dates, end)
    processed_x = processed_x[inner_left:inner_right]
    processed_y = processed_y[inner_left:inner_right]
    codes = column_values(train_x, "code")[left:right][inner_left:inner_right]
    return {
        "x_names": transformer.names,
        "predict": {
            "x": from_numpy(processed_x, transformer.names),
            "code": codes,
            "y": processed_y.flatten(),
        },
    }
