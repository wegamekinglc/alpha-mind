"""An offline model comparison on a small, balanced slice of the synthetic generator."""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from demo import CODES, FEATURES, calculate_features, create_inputs, sections

import alphamind.api as am
from alphamind.data.arrow import column_values, to_numpy, with_column
from alphamind.portfolio.linearbuilder import linear_builder

INDUSTRIES = ["Auto", "Bank", "Health"]
KEYS = ["trade_date", "code"]
COST = 10.0
TOP = 12
SETTINGS = dict(min_train_dates=32, test_dates=8)
SEED = 20261123


def save(root, **tables):
    for name, table in tables.items():
        am.write_parquet(table, root / f"{name}.parquet")


def panel_for_study(root):
    create_inputs(root, codes=CODES[:60], backtest_days=72)
    panel = calculate_features(root)
    for industry in INDUSTRIES:
        panel = panel.append_column(
            industry, pc.cast(pc.equal(panel["industry"], industry), pa.float64())
        )
    parts = []
    for _, day in sections(panel):
        values = am.factor_processing(
            to_numpy(day, FEATURES, dtype=float),
            pre_process=[am.winsorize_normal, am.standardize],
            risk_factors=to_numpy(day, INDUSTRIES + ["SIZE"], dtype=float),
            post_process=[am.standardize],
        )
        for i, name in enumerate(FEATURES):
            day = with_column(day, name, values[:, i])
        parts.append(day)
    panel = pa.concat_tables(parts)
    dates = pc.unique(panel["trade_date"]).sort()
    last = am.advanceDateByCalendar("china.sse", dates[-1].as_py(), "1b")
    ends = pa.concat_arrays([dates.slice(1), pa.array([last], type=dates.type)])
    labels = pc.take(ends, pc.index_in(panel["trade_date"], value_set=dates))
    panel = panel.append_column("label_start", labels).append_column("label_end_date", labels)
    panel = panel.append_column(
        "noise", pa.array(np.random.default_rng(SEED + 2).normal(size=len(panel)))
    )
    save(root, panel=panel)
    return panel, dates


def model_set():
    return dict(
        baseline=am.LinearRegression(features=["value"]),
        linear=am.LinearRegression(features=FEATURES),
        forest=am.RandomForestRegressor(
            features=FEATURES, n_estimators=20, max_depth=4, random_state=SEED, n_jobs=1
        ),
        fixed=am.ConstLinearModel(features=FEATURES, weights={"momentum": 0.6, "value": 0.4}),
        noise=am.LinearRegression(features=["noise"]),
    )


def portfolios(predictions, panel, output):
    fields = INDUSTRIES + ["SIZE", "industry"]
    scored = predictions.join(panel.select(KEYS + fields), keys=KEYS, join_type="inner")
    ranked, constrained, checks = [], [], []
    budget = np.full(len(INDUSTRIES), 1.0 / len(INDUSTRIES))
    for date, day in sections(scored):
        score = column_values(day, "prediction")
        exposure = to_numpy(day, INDUSTRIES, dtype=float)
        status, _, weights = linear_builder(
            score,
            lbound=0.0,
            ubound=1.0 / TOP,
            risk_constraints=exposure,
            risk_target=(budget, budget),
        )
        constrained.append(day.select(KEYS).append_column("weight", pa.array(weights)))
        order = np.argsort(-score, kind="stable")
        w = np.zeros(len(day))
        w[order[:TOP]] = 1.0 / TOP
        ranked.append(day.select(KEYS).append_column("weight", pa.array(w)))
        simple = np.expm1(column_values(day, "dx"))
        spreads = []
        for mask in exposure.T:
            rows = order[mask[order] > 0]
            k = len(rows) // 5
            spreads.append(simple[rows[:k]].mean() - simple[rows[-k:]].mean())
        checks.append(
            dict(
                trade_date=date,
                status=status,
                industry_spread=np.mean(spreads),
                max_industry_deviation=np.max(np.abs(exposure.T @ weights - budget)),
            )
        )
    save(output, checks=pa.Table.from_pylist(checks))
    reports = {}
    for name, positions in (("rank", ranked), ("constrained", constrained)):
        report = am.portfolio_report(
            pa.concat_tables(positions),
            scored,
            risk_table=scored.select(KEYS + INDUSTRIES + ["SIZE"]),
            transaction_cost_bps=COST,
        )
        save(output / name, **report)
        reports[name] = report["performance"]
    return reports


def stress_test(predictions, panel):
    # The synthetic universe is balanced. Shift the score only, retaining realization dates.
    predictions = predictions.sort_by([("trade_date", "ascending"), ("code", "ascending")])
    width = len(pc.unique(predictions["code"]))
    current = predictions.slice(width)
    previous = predictions.slice(0, len(current))
    if not previous["code"].equals(current["code"]):
        raise ValueError("Delay comparison requires a balanced panel")
    delayed = with_column(current, "prediction", previous["prediction"])
    other = current.join(panel.select(KEYS + ["industry"]), keys=KEYS, join_type="inner")
    other = other.filter(pc.not_equal(other["industry"], "Auto"))
    results = []
    for scenario, table, bps in (
        ("base", current, COST),
        ("double_cost", current, 2 * COST),
        ("delay", delayed, COST),
        ("exclude_auto", other, COST),
    ):
        r = am.replay_predictions(table, top_n=TOP, transaction_cost_bps=bps)["performance"]
        results.append(r.append_column("scenario", pa.repeat(scenario, len(r))))
    return pa.concat_tables(results)


def diagnostics(panel, output, runs, rank, options):
    linear = runs["linear"]
    importance = am.out_of_sample_importance(
        panel, model_set()["linear"], seed=SEED, repeats=5, strata=["industry"], **SETTINGS
    )
    selection = am.probability_of_backtest_overfitting(rank, n_blocks=4)
    save(
        output,
        importance=importance,
        stress=stress_test(linear["predictions"], panel),
        selection=pa.table({"pbo": [selection["pbo"]], "n_blocks": [4]}),
        splits=selection["splits"],
        sensitivity=pa.concat_tables(
            [am.compare_returns(rank, effective_trials=n) for n in (2, 5)]
        ),
    )
    save(output / "allocation", **am.rolling_allocations(rank, lookback=10))
    # Only the CPCV replay models intraday availability. The target is dx itself,
    # published at the next synthetic close, one minute before that day's decision.
    close = timedelta(hours=7)  # 15:00 UTC+08
    features_at = pc.add(panel["trade_date"], close)
    cpcv_panel = panel.append_column("feature_available_at", features_at)
    cpcv_panel = cpcv_panel.append_column("decision_at", pc.add(features_at, timedelta(minutes=1)))
    cpcv_panel = cpcv_panel.append_column(
        "label_available_at", pc.add(panel["label_end_date"], close)
    )
    paths = am.run_cpcv(
        cpcv_panel,
        model_set()["linear"],
        trial_id="cpcv",
        n_groups=6,
        test_groups=2,
        embargo=1,
        **options,
    )
    # Replay whole paths so a fold boundary never resets holdings to cash.
    replay = dict(top_n=TOP, transaction_cost_bps=COST)
    snapshot = am.replay_predictions(paths["predictions"], **replay)
    drifted = am.replay_predictions(
        paths["predictions"],
        turnover_basis="drifted",
        return_available_at_col="label_available_at",
        **replay,
    )
    save(output / "cpcv", **snapshot, drifted=drifted["performance"])
    events = am.meta_labels(linear, transaction_cost_bps=2 * COST)
    meta = am.run_walk_forward(
        events,
        am.LogisticRegression(features=["primary_score", "side"]),
        trial_id="meta",
        min_train_dates=12,
        test_dates=4,
        target="target",
        positive_class=1,
        calibration_dates=3,
        **options,
    )
    scores = meta["predictions"]
    joined = scores.select(KEYS + ["prediction"]).join(
        events.select(KEYS + ["side", "dx", "label_end_date"]), keys=KEYS
    )
    # Equal gross budgets per signal. Rejected signals stay in cash.
    for name, accept in (
        ("all", np.ones(len(joined))),
        ("filtered", column_values(joined, "prediction") > 0.5),
    ):
        weights = column_values(joined, "side") * accept / len(pc.unique(joined["code"]))
        save(
            output / "meta" / name,
            **am.portfolio_report(
                joined.append_column("weight", pa.array(weights)), transaction_cost_bps=COST
            ),
        )
    return [paths["trials"], meta["trials"]]


def compare(panel, output, settings, holdout):
    options = dict(
        output_dir=output,
        code_version="research-v2",
        data_version="synthetic-20261123",
        hypothesis="Does momentum add information to value after industry and size controls?",
        metadata=dict(
            holdout=holdout,
            universe="60 fixed synthetic codes",
            signal="same close",
            costs_bps=COST,
            top_n=TOP,
            seed=SEED,
            controls=INDUSTRIES + ["SIZE"],
        ),
    )
    runs = {}
    reports = {"rank": {}, "constrained": {}}
    for name, model in model_set().items():
        runs[name] = am.run_walk_forward(panel, model, trial_id=name, **settings, **options)
        pred = runs[name]["predictions"]
        paired = am.compare_predictions(runs["baseline"]["predictions"], pred)
        interval = am.block_mean_interval(paired, column="rank_ic_delta", block_size=4, seed=SEED)
        save(output / name, paired=paired, interval=interval)
        for method, perf in portfolios(pred, panel, output / name).items():
            reports[method][name] = perf
    for method, books in reports.items():
        save(output, **{method + "-summary": am.compare_returns(books)})
    trials = [run["trials"] for run in runs.values()]
    if not holdout:
        trials += diagnostics(panel, output, runs, reports["rank"], options)
    save(output, trials=pa.concat_tables(trials))


def run_study(output):
    output.mkdir(parents=True, exist_ok=False)
    panel, dates = panel_for_study(output)
    development = panel.filter(pc.less(panel["label_end_date"], dates[57]))
    compare(development, output / "development", SETTINGS, False)
    compare(panel, output / "holdout", dict(min_train_dates=57, test_dates=15), True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run_study(parser.parse_args().output)
