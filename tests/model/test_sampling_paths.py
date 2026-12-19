import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as api


def d(i):
    return dt.date(2026, 1, 1) + dt.timedelta(days=i - 1)


def panel(length=12, horizon=1):
    days = [i for i in range(1, length + 1) for _ in range(3)]
    return pa.table(
        {
            "trade_date": [d(i) for i in days],
            "code": list("ABC") * length,
            "x": [1.0, 2.0, 3.0] * length,
            "dx": [0.01, 0.02, 0.03] * length,
            "label_start": [d(i + 1) for i in days],
            "label_end_date": [d(i + horizon) for i in days],
        }
    )


def test_uniqueness_counts_only_the_same_security_and_actual_observations():
    events = pa.table(
        {
            "trade_date": [d(3), d(1), d(1)],
            "code": ["A", "B", "A"],
            "label_start": [d(4), d(2), d(2)],
            "label_end_date": [d(5), d(5), d(4)],
        }
    )
    grid = pa.table({"trade_date": [d(i) for i in range(2, 6)] * 2, "code": ["A"] * 4 + ["B"] * 4})
    weights = api.sample_uniqueness(events, observations=grid)
    assert weights["code"].equals(events["code"])
    np.testing.assert_allclose(weights["uniqueness"], [3 / 4, 1.0, 5 / 6])
    assert np.mean(weights["sample_weight"].to_numpy()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="endpoint"):
        api.sample_uniqueness(events, observations=grid.slice(1))
    a = api.sequential_bootstrap(events, observations=grid, seed=7, draws=50)
    b = api.sequential_bootstrap(events, observations=grid, seed=7, draws=50)
    assert a.equals(b) and a.num_rows == 50
    assert events.take(a["row_index"])["code"].equals(a["code"])


def test_fold_weights_are_recomputed_inside_the_early_stopping_split(monkeypatch):
    from alphamind.model.treemodel import XGBTrainer

    seen = []
    original = XGBTrainer.fit

    def observe(self, x, y, **options):
        seen.append((options["sample_weight"], options["eval_sample_weight"]))
        original(self, x, y, **options)

    monkeypatch.setattr(XGBTrainer, "fit", observe)
    model = XGBTrainer(features=["x"], objective="reg:squarederror", eval_sample=2, n_estimators=2)
    run = api.run_walk_forward(
        panel(12, 2), model, trial_id="u", min_train_dates=11, sample_weight="uniqueness"
    )
    train, valid = seen[0]
    assert len(train) == 15 and len(valid) == 6
    np.testing.assert_allclose(train, api.sample_uniqueness(panel(5, 2))["sample_weight"])
    np.testing.assert_allclose(valid, 1.0)
    assert run["folds"]["effective_samples"][0].as_py() < 15


def test_combinations_keep_test_groups_and_purge_each_segment():
    raw = panel(18, 2)
    folds = list(api.combinatorial_purged_splits(raw, n_groups=6, test_groups=2, embargo=1))
    assert len(folds) == 15
    separated = next(f for f in folds if f.test_groups == (0, 3))
    assert set(raw.take(separated.train)["trade_date"].to_pylist()) == {
        d(i) for i in [5, 7, 8, 14, 16, 17, 18]
    }
    for f in folds:
        held = raw.take(f.test).to_pylist()
        for row in raw.take(f.train).to_pylist():
            assert all(
                row["label_end_date"] < t["label_start"] or row["label_start"] > t["label_end_date"]
                for t in held
            )


def test_cpcv_refits_and_replays_complete_paths_without_restarting_holdings():
    raw = panel().take(np.random.default_rng(3).permutation(36))
    model = api.LinearRegression(features=["x"])
    run = api.run_cpcv(raw, model, trial_id="paths", n_groups=6, test_groups=2)
    assert run["folds"].num_rows == 15
    assert run["predictions"].num_rows == 5 * 36
    assert run["trials"]["validation"][0].as_py() == "cpcv"
    for i in range(5):
        pred = run["predictions"].filter(pa.compute.equal(run["predictions"]["path_id"], i))
        assert pred["code"].to_pylist() == list("ABC") * 12
        np.testing.assert_allclose(pred["prediction"].to_numpy(), pred["dx"].to_numpy())
    path = api.replay_predictions(run["predictions"], top_n=1, transaction_cost_bps=10)
    assert path["performance"].num_rows == 60
    np.testing.assert_allclose(
        path["performance"]["turn_over"].to_numpy(), ([1.0] + [0.0] * 11) * 5
    )
    assert path["positions"]["code"].to_pylist() == ["C"] * 60
    with pytest.raises(ValueError, match="test_groups"):
        list(api.combinatorial_purged_splits(raw, n_groups=3, test_groups=3))


@pytest.mark.parametrize("method", ["forward", "importance"])
def test_observation_reader_is_reusable_across_refits(method):
    raw = panel(16, 2)
    grid = panel(18).select(["trade_date", "code"])
    model = api.LinearRegression(features=["x"])
    options = dict(min_train_dates=8, test_dates=4, sample_weight="uniqueness")

    def evaluate(observations):
        if method == "forward":
            return api.run_walk_forward(
                raw, model, trial_id=method, observations=observations, **options
            )["folds"]
        return api.out_of_sample_importance(
            raw, model, seed=3, observations=observations, **options
        )

    reader = pa.RecordBatchReader.from_batches(grid.schema, grid.to_batches(max_chunksize=7))
    assert evaluate(reader).equals(evaluate(grid))


def test_cpcv_complements_cover_uneven_groups_with_variable_windows_and_sparse_codes():
    rows = panel(23, 2).to_pylist()
    for i, row in enumerate(rows):
        row["label_end_date"] = row["label_start"] + dt.timedelta(days=i % 3)
    raw = pa.Table.from_pylist([row for i, row in enumerate(rows) if i % 5 != 1])
    raw = raw.take(np.random.default_rng(321).permutation(len(raw)))
    covered = {i: [] for i in range(4)}
    for fold in api.combinatorial_purged_splits(raw, n_groups=5, test_groups=2, embargo=1):
        test = raw.take(fold.test).to_pylist()
        train = raw.take(fold.train).to_pylist()
        for row in train:
            assert all(
                row["trade_date"] != t["trade_date"]
                and (
                    row["label_end_date"] < t["label_start"]
                    or t["label_end_date"] < row["label_start"]
                )
                for t in test
            )
        assert len(train) + len(test) + fold.purged + fold.embargoed == len(raw)
        for path, idx in zip(np.repeat(fold.path_ids, fold.group_sizes), fold.test.to_pylist()):
            covered[path].append(idx)
    assert all(sorted(rows) == list(range(len(raw))) for rows in covered.values())


def test_bootstrap_matches_direct_incremental_counts():
    events = panel(6, 3)
    grid = panel(9).select(["trade_date", "code"])
    bars = grid.to_pylist()
    ids = [
        [
            i
            for i, b in enumerate(bars)
            if b["code"] == e["code"] and e["label_start"] <= b["trade_date"] <= e["label_end_date"]
        ]
        for e in events.to_pylist()
    ]
    rng = np.random.default_rng(11)
    concurrency = np.zeros(len(bars))
    expected = []
    for _ in range(20):
        scores = np.array([np.mean(1.0 / (1 + concurrency[idx])) for idx in ids])
        index = rng.choice(len(events), p=scores / scores.sum())
        expected.append(index)
        concurrency[ids[index]] += 1
    result = api.sequential_bootstrap(events, observations=grid, draws=20, seed=11)
    assert result["row_index"].to_pylist() == expected
