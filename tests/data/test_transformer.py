import datetime as dt

import calc_flow as cf
import numpy as np
import pyarrow as pa
import pytest

from alphamind.data import join_point_in_time
from alphamind.data.transformer import Transformer
from alphamind.formula import LAST, MA, SHIFT, CSBottomN, CSQuantiles, CSRank, CSRes
from alphamind.utilities import decode, encode


def sample_table():
    return pa.table(
        {
            "trade_date": [
                dt.date(2026, 1, 5),
                dt.date(2026, 1, 5),
                dt.date(2026, 1, 6),
                dt.date(2026, 1, 6),
            ],
            "code": ["A", "B", "A", "B"],
            "x": [1.0, 3.0, 2.0, 4.0],
        }
    )


def test_row_expressions_preserve_input_order_and_column_types():
    table = pa.table({"code": ["B", None, "A"], "x": pa.array([3, 1, None], type=pa.int32())})

    result = Transformer({"x": LAST("x"), "code": "code"}).transform("code", table)

    assert result.equals(table)


@pytest.mark.parametrize("revision", [1.0, 20.0])
def test_group_cutoff_keeps_early_rank_independent_of_later_revisions(revision):
    day = dt.date(2026, 1, 5)
    morning = dt.datetime(2026, 1, 5, 9, tzinfo=dt.timezone.utc)
    decisions = pa.table(
        {
            "trade_date": [day, day],
            "code": ["B", "A"],
            "sector": ["S", "S"],
            "decision_at": [morning.replace(hour=15), morning.replace(minute=30)],
        }
    )
    versions = pa.table(
        {
            "observation_date": [day] * 3,
            "code": ["A", "B", "B"],
            "available_at": [morning, morning, morning.replace(hour=14)],
            "x": [10.0, 5.0, revision],
        }
    )
    joined = join_point_in_time(
        decisions, versions, feature_columns=["x"], cutoff_by=["trade_date", "sector"]
    )
    panel = joined.select(["trade_date", "code", "sector", "x"]).sort_by("code")
    result = Transformer({"rank": CSRank("x", groups="sector")}).transform("code", panel)
    assert result["rank"].to_pylist() == [2, 1]


@pytest.mark.parametrize(
    "missing, existing_row_id",
    [
        (LAST("__alpha_row_id"), False),
        (CSRank("__alpha_row_id", "sector"), False),
        ("___alpha_row_id", True),
    ],
    ids=["column", "rank", "fallback-name"],
)
def test_grouped_row_id_does_not_supply_a_missing_dependency(missing, existing_row_id):
    table = sample_table().append_column("sector", pa.array(["Y", "X"] * 2))
    if existing_row_id:
        table = table.append_column("__alpha_row_id", pa.array([10, 20, 30, 40]))
    transformer = Transformer({"rank": CSRank("x", "sector"), "missing": missing})

    with pytest.raises(cf.CompileError, match="unknown field"):
        transformer.transform("code", table)


def test_grouped_factors_follow_date_and_entity_order_across_sectors():
    first, second = dt.date(2026, 1, 5), dt.date(2026, 1, 6)
    table = pa.table(
        {
            "trade_date": [first] * 3 + [second] * 3,
            "code": ["A", "B", "C"] * 2,
            "sector": ["Y", "X", "X"] * 2,
            "x": [1.0, 3.0, 2.0, 2.0, 4.0, 6.0],
            "__alpha_row_id": [10, 20, 30, 40, 50, 60],
        }
    )
    transformer = Transformer(
        {
            "code": "code",
            "original": "__alpha_row_id",
            "raw": LAST("x"),
            "rank": CSRank("x", groups="sector"),
            "mean": MA(2, "x"),
            "lag": SHIFT("x", 1),
        }
    )

    result = transformer.transform("code", table.take([3, 0, 5, 2, 4, 1]))

    assert result.to_pydict() == {
        "code": ["A", "B", "C"] * 2,
        "original": [10, 20, 30, 40, 50, 60],
        "raw": [1.0, 3.0, 2.0, 2.0, 4.0, 6.0],
        "rank": [1.0, 2.0, 1.0, 1.0, 1.0, 2.0],
        "mean": [None, None, None, 1.5, 3.5, 4.0],
        "lag": [None, None, None, 1.0, 3.0, 2.0],
    }


def test_ordered_expressions_align_shifts_and_windows_after_dropping_null_keys():
    first, second, third = [dt.date(2026, 1, day) for day in (5, 6, 7)]
    table = pa.table(
        {
            "trade_date": [third, second, first, first, None, third, second, first, second],
            "code": ["B", "A", "B", "A", "A", "A", "B", None, "C"],
            "sector": ["X"] * 8 + [None],
            "x": pa.array([3, None, 4, np.nan, 10, 6, 5, 5, 9], type=pa.float32()),
        }
    )
    transformer = Transformer(
        {
            "raw": LAST("x"),
            "code": "code",
            "lag": SHIFT("x", 1),
            "mean": MA(2, "x"),
            "rank": CSRank("x", groups="sector"),
            "trade_date": "trade_date",
        }
    )

    result = transformer.transform("code", table)

    assert result.schema == pa.schema(
        [
            ("code", pa.string()),
            ("lag", pa.float32()),
            ("mean", pa.float64()),
            ("rank", pa.float64()),
            ("raw", pa.float32()),
            ("trade_date", pa.timestamp("us", tz="UTC")),
        ]
    )
    assert result["code"].to_pylist() == ["A", "B"] * 3
    assert (
        result["trade_date"].cast(pa.date32()).to_pylist()
        == [first] * 2 + [second] * 2 + [third] * 2
    )
    np.testing.assert_equal(result["raw"].to_pylist(), [np.nan, 4.0, None, 5.0, 6.0, 3.0])
    np.testing.assert_equal(result["lag"].to_pylist(), [None, None, np.nan, 4.0, None, 5.0])
    np.testing.assert_equal(result["rank"].to_pylist(), [np.nan, 1.0, None, 1.0, 2.0, 1.0])
    assert result["mean"].to_pylist() == [None, None, None, 4.5, None, 4.0]


def test_calc_flow_row_and_cross_section_expressions():
    transformer = Transformer(
        {
            "raw": LAST("x"),
            "rank": CSRank("x"),
            "quantile": CSQuantiles(LAST("x")),
        }
    )

    result = transformer.transform("code", sample_table())

    assert isinstance(result, pa.Table)
    assert result.column_names == ["quantile", "rank", "raw"]
    assert result["raw"].to_pylist() == [1.0, 3.0, 2.0, 4.0]
    assert result["rank"].to_pylist() == [1.0, 2.0, 1.0, 2.0]
    assert result["quantile"].to_pylist() == [0.0, 1.0, 0.0, 1.0]


def test_calc_flow_temporal_expressions_and_serialization():
    transformer = Transformer(
        {
            "lag": SHIFT(LAST("x"), 1),
            "mean": MA(2, LAST("x")),
        }
    )

    restored = decode(encode(transformer))
    result = restored.transform("code", sample_table())

    assert result["lag"].to_pylist() == [None, None, 1.0, 3.0]
    assert result["mean"].to_pylist() == [None, None, 1.5, 3.5]
    np.testing.assert_array_equal(transformer.dependency, ["x"])


@pytest.mark.parametrize("mixed_groups", [False, True])
def test_membership_masks_cross_sections_but_preserves_raw_panel(mixed_groups):
    day = dt.date(2026, 1, 5)
    panel = pa.table(
        {
            "trade_date": [day] * 4,
            "code": ["C", "B", "A", "D"],
            "sector": ["Bank", "Bank", "Bank", "Auto"],
            "x": [-10.0, 4.0, 2.0, 1.0],
            "risk": [3.0, 2.0, 1.0, 0.5],
            "is_member": [False, True, True, True],
        }
    )
    factors = {"raw": "x", "bottom": CSBottomN("x", 1, groups="sector")}
    if mixed_groups:
        factors["residual"] = CSRes("x", "risk")
        factors["difference"] = CSRank("x") - CSRank("x", groups="sector")
    result = Transformer(factors).transform("code", panel, membership="is_member")
    assert result["raw"].to_pylist() == [2.0, 4.0, -10.0, 1.0]
    assert result["bottom"].to_pylist() == [True, False, None, True]
    if mixed_groups:
        assert result["difference"].to_pylist() == [1.0, 1.0, None, 0.0]
        assert result["residual"][2].as_py() is None
        np.testing.assert_allclose(result["residual"].drop_null().to_numpy(), 0.0, atol=1e-12)


def test_nested_rank_must_not_satisfy_a_missing_history_field():
    factors = {"nested": SHIFT(CSRank("x"), 1), "unavailable": "__alpha_history_0"}
    with pytest.raises(cf.CompileError, match="unknown field"):
        Transformer(factors).transform("code", sample_table())
