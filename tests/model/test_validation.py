import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as api


def day(n):
    return dt.datetime(2026, 1, n, tzinfo=dt.timezone.utc)


def samples():
    t = [i for i in range(1, 9) for _ in range(2)]
    return pa.table(
        {
            "trade_date": [day(i) for i in t],
            "code": pa.array([1, 2] * 8, type=pa.int32()),
            "label_start": [day(i + 1) for i in t],
            "label_end_date": [day(i + 1) for i in t],
            "x": [1.0, 2.0] * 8,
            "dx": [3.0, 6.0] * 7 + [None, None],
        }
    )


def test_index_and_walk_forward_use_original_positions_and_publication_times():
    raw = samples().append_column(
        "label_available_at",
        pa.array([day(5), day(2)] + [day(i + 1) for i in range(2, 9) for _ in range(2)]),
    )
    raw = raw.take(np.arange(15, -1, -1))
    index = api.sample_index(raw)
    assert index["code"].type == pa.int32()
    assert index["trade_date"].type == pa.timestamp("us", "UTC")
    assert index["row_index"].to_pylist() == list(range(15, -1, -1))
    folds = list(api.walk_forward_splits(raw, min_train_dates=3, test_dates=2))
    assert len(folds) == 3
    assert folds[0].train.to_pylist() == [14, 13, 12]
    assert folds[0].test.to_pylist() == [9, 8, 7, 6]
    assert folds[0].immature == 3
    assert folds[-1].test.to_pylist() == [1, 0]
    assert raw.take(folds[-1].test)["dx"].null_count == 2
    for fold in folds:
        assert max(raw.take(fold.train)["label_available_at"].to_pylist()) < min(
            raw.take(fold.test)["trade_date"].to_pylist()
        )
    rolling = list(api.walk_forward_splits(raw, min_train_dates=3, train_dates=3))
    assert len(rolling[-1].train) == 4


def test_purging_closed_windows_union_and_embargo():
    rows = samples().take([0, 2, 4, 6, 8, 10, 12, 14]).to_pylist()
    # Test labels cover day 4 and day 6. Day 5 remains usable.
    for row, start, end in zip(rows, [2, 3, 4, 6, 7, 8, 9, 10], [4, 3, 4, 6, 7, 8, 9, 10]):
        row.update(label_start=day(start), label_end_date=day(end))
    rows[1].update(label_start=day(5), label_end_date=day(5))
    fold = list(api.purged_kfold_splits(pa.Table.from_pylist(rows), n_splits=4, embargo=1))[1]
    assert fold.test.to_pylist() == [2, 3]
    assert fold.train.to_pylist() == [1, 4, 5, 7]
    assert (fold.purged, fold.embargoed) == (1, 1)
    for f in api.purged_kfold_splits(samples(), n_splits=3):
        dates = samples()["trade_date"]
        assert set(dates.take(f.test).to_pylist()).isdisjoint(dates.take(f.train).to_pylist())


@pytest.mark.parametrize(
    "field,value",
    [
        ("label_end_date", day(1)),
        ("label_start", day(3)),
        ("feature_available_at", day(2)),
        ("label_available_at", day(1)),
        ("code", None),
    ],
)
def test_rejects_invalid_sample_times_and_keys(field, value):
    rows = samples().to_pylist()
    rows[0][field] = value
    with pytest.raises(ValueError, match=field):
        api.sample_index(pa.Table.from_pylist(rows))


def test_validation_requires_real_intervals_and_nonempty_training():
    with pytest.raises(ValueError, match="duplicate"):
        api.sample_index(samples().take([0, 0]))
    with pytest.raises(ValueError, match="label_start"):
        list(api.purged_kfold_splits(samples().drop(["label_start"]), n_splits=2))
    with pytest.raises(ValueError, match="eligible"):
        list(api.walk_forward_splits(samples(), min_train_dates=1))
    with pytest.raises(ValueError, match="n_splits"):
        list(api.purged_kfold_splits(samples(), n_splits=9))


def test_walk_forward_outputs_are_traceable_and_do_not_depend_on_future(tmp_path):
    panel = samples().append_column("weight", pa.array([1.0, 2.0] * 8))
    model = api.LinearRegression(features=["x"])
    result = api.run_walk_forward(
        panel,
        model,
        trial_id="baseline",
        min_train_dates=3,
        sample_weight="weight",
        output_dir=tmp_path,
        data_version="demo-1",
        code_version="abc",
    )
    assert model.trained_time is None
    assert set(result) == {"trials", "folds", "predictions", "metrics"}
    for name, table in result.items():
        assert api.read_parquet(tmp_path / "baseline" / f"{name}.parquet").equals(table)
    assert result["trials"]["status"].to_pylist() == ["completed"]
    folds = result["folds"]
    assert folds["train_rows"].to_pylist() == [4, 6, 8, 10, 12]
    assert folds["latest_label_available_at"][0].as_py() == day(3)
    predictions = result["predictions"]
    assert predictions["code"].type == pa.int32()
    assert predictions["target"].null_count == 2
    np.testing.assert_allclose(predictions["prediction"].to_numpy(), [3.0, 6.0] * 5)
    assert predictions["model_id"][0] == folds["model_id"][0]
    assert result["metrics"]["coverage"].to_pylist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert result["metrics"]["status"][-1].as_py() == "insufficient"
    revised = panel.set_column(
        panel.schema.get_field_index("dx"), "dx", pa.array([3.0, 6.0] * 2 + [500.0] * 12)
    )
    other = api.run_walk_forward(
        revised.take(np.arange(15, -1, -1)), model, trial_id="later", min_train_dates=3
    )
    np.testing.assert_allclose(other["predictions"]["prediction"].to_numpy()[:2], [3.0, 6.0])
    with pytest.raises(FileExistsError):
        api.run_walk_forward(
            panel, model, trial_id="baseline", min_train_dates=3, output_dir=tmp_path
        )


def test_failed_trial_is_recorded_and_target_is_never_a_feature(tmp_path):
    with pytest.raises(ValueError, match="feature"):
        api.run_walk_forward(
            samples(),
            api.LinearRegression(features=["dx"]),
            trial_id="bad",
            min_train_dates=3,
            output_dir=tmp_path,
        )
    trial = api.read_parquet(tmp_path / "bad" / "trials.parquet").to_pylist()[0]
    assert trial["status"] == "failed" and "ValueError" in trial["error"]
    with pytest.raises(ValueError, match="trial_id"):
        api.run_walk_forward(
            samples(),
            api.LinearRegression(features=["x"]),
            trial_id="../outside",
            min_train_dates=3,
            output_dir=tmp_path,
        )


def test_inner_validation_stays_inside_outer_training_window():
    model = api.XGBTrainer(
        features=["x"],
        objective="reg:squarederror",
        n_estimators=5,
        eval_sample=1,
        early_stopping_rounds=2,
    )
    result = api.run_walk_forward(samples(), model, trial_id="trees", min_train_dates=5)
    first = result["folds"].to_pylist()[0]
    assert first["train_end"] == day(2)
    assert first["train_rows"] == 4 and first["validation_rows"] == 2
    assert first["latest_label_available_at"] < first["validation_start"] == day(4)
    assert first["validation_end"] < first["test_start"] == day(6)
    assert first["prediction_rounds"] == first["best_iteration"] + 1


def test_daily_ic_uses_pairwise_coverage_and_average_ties():
    table = pa.table(
        {
            "trade_date": [day(1)] * 4 + [day(2)] * 2,
            "code": list("ABCDAB"),
            "prediction": [1.0, 1.0, 4.0, np.nan, 2.0, 2.0],
            "target": [1.0, 2.0, 3.0, 5.0, 1.0, 3.0],
        }
    )
    metrics = api.daily_ic(table.take([4, 2, 0, 1, 5, 3]))
    assert metrics["coverage"].to_pylist() == [0.75, 1.0]
    assert metrics["rank_ic"][0].as_py() == pytest.approx(np.sqrt(3) / 2)
    assert metrics["ic"][1].as_py() is None and metrics["status"][1].as_py() == "constant"


def test_date_only_windows_do_not_assume_a_midnight_publication():
    data = samples().append_column(
        "decision_at", pa.array([day(i).replace(hour=12) for i in range(1, 9) for _ in range(2)])
    )
    fold = next(api.walk_forward_splits(data, min_train_dates=3))
    assert fold.train.to_pylist() == [0, 1, 2, 3]
    exact = data.append_column(
        "label_available_at",
        pa.array([day(i + 1).replace(hour=11) for i in range(1, 9) for _ in range(2)]),
    )
    assert len(next(api.walk_forward_splits(exact, min_train_dates=3)).train) == 6


def test_run_canonicalizes_availability_and_preserves_prediction_keys():
    table = samples().append_column(
        "label_available_at",
        pa.array([day(i + 1).strftime("%Y-%m-%d") for i in range(1, 9) for _ in range(2)]),
    )
    result = api.run_walk_forward(
        table, api.LinearRegression(features=["x"]), trial_id="dates", min_train_dates=3
    )
    assert result["predictions"]["label_available_at"].type == pa.timestamp("us", "UTC")


def test_bad_publication_time_never_enters_training():
    table = samples().append_column("label_available_at", pa.nulls(16))
    with pytest.raises(ValueError, match="eligible"):
        list(api.walk_forward_splits(table, min_train_dates=3))


def test_purge_matches_brute_force_on_variable_length_labels():
    rng = np.random.default_rng(42)
    rows = []
    for d in range(1, 19):
        for code in ["A", "B", "C"]:
            start = d + int(rng.integers(1, 4))
            rows.append(
                dict(
                    trade_date=day(d),
                    code=code,
                    label_start=day(start),
                    label_end_date=day(start + int(rng.integers(0, 4))),
                )
            )
    rng.shuffle(rows)
    data = pa.Table.from_pylist(rows)
    for f in api.purged_kfold_splits(data, n_splits=6):
        test = data.take(f.test).to_pylist()
        expected = {
            i
            for i, row in enumerate(rows)
            if all(
                row["trade_date"] != t["trade_date"]
                and (
                    row["label_end_date"] < t["label_start"]
                    or t["label_end_date"] < row["label_start"]
                )
                for t in test
            )
        }
        assert set(f.train.to_pylist()) == expected


def test_right_censored_observation_is_only_eligible_for_prediction():
    rows = samples().to_pylist()
    rows[0]["label_end_date"] = None
    table = pa.Table.from_pylist(rows)
    first = next(api.walk_forward_splits(table, min_train_dates=3))
    assert first.train.to_pylist() == [1, 2, 3]
    with pytest.raises(ValueError, match="label_end_date"):
        list(api.purged_kfold_splits(table, n_splits=2))


def test_metrics_cannot_split_a_day_by_intraday_timestamps():
    table = pa.table(
        {
            "trade_date": [day(1), day(1).replace(hour=12)],
            "code": [1, 2],
            "target": [3.0, 4.0],
            "prediction": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="trade_date"):
        api.daily_ic(table)


def test_failed_fit_identifies_date_and_preserves_prior_folds(tmp_path):
    data = samples().append_column("w", pa.array([1.0] * 4 + [-1.0] * 12))
    with pytest.raises(ValueError, match="sample_weight"):
        api.run_walk_forward(
            data,
            api.LinearRegression(features=["x"]),
            trial_id="weight-error",
            output_dir=tmp_path,
            min_train_dates=3,
            sample_weight="w",
        )
    path = tmp_path / "weight-error"
    assert api.read_parquet(path / "folds.parquet").num_rows == 1
    trial = api.read_parquet(path / "trials.parquet").to_pylist()[0]
    assert "fit" in trial["error"] and "2026-01-05" in trial["error"]


@pytest.mark.parametrize("kw", [{"test_dates": False}, {"min_train_dates": 9}, {"train_dates": 2}])
def test_invalid_date_counts(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        list(api.walk_forward_splits(samples(), **{"min_train_dates": 3, **kw}))


def test_forward_fits_do_not_reuse_prefitted_warm_start_trees():
    raw = samples()
    cfg = dict(features=["x"], n_estimators=4, warm_start=True, random_state=1)
    contaminated = api.RandomForestRegressor(**cfg)
    contaminated.fit(raw, np.full(len(raw), 999.0))
    settings = dict(trial_id="fresh", min_train_dates=4, test_dates=2)
    actual = api.run_walk_forward(raw, contaminated, **settings)
    clean = api.run_walk_forward(raw, api.RandomForestRegressor(**cfg), **settings)
    assert actual["predictions"].equals(clean["predictions"])
    np.testing.assert_allclose(contaminated.predict(raw), 999.0)


def test_fold_weight_dispersion_and_day_concentration_follow_fitted_rows():
    table = samples().append_column("w", pa.array([1.0, 1.0, 1.0, 0.0, 2.0, 3.0] + [0.0] * 10))
    result = api.run_walk_forward(
        table,
        api.LinearRegression(features=["x"]),
        trial_id="stats",
        sample_weight="w",
        min_train_dates=4,
        test_dates=4,
    )
    row = result["folds"].to_pylist()[0]
    assert row["weight_min"] == 0.0 and row["weight_max"] == 3.0
    assert row["max_date_weight_share"] == pytest.approx(5 / 8)
