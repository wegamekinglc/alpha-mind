import math
from datetime import date, datetime, timezone
from decimal import Decimal
from itertools import permutations

import numpy as np
import pyarrow as pa
import pytest

import alphamind.data as data

T = 1_796_720_400_000_000_000  # 2026-12-08 09:00 UTC, in nanoseconds
UTC_NS = pa.timestamp("ns", "UTC")
MIDNIGHT = T - 9 * 3600 * 10**9


def _day(day):
    return date(2026, 12, day)


def _instant(day, hour=8):
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


def test_visible_revisions_and_inclusive_calendar_age():
    days = [7, 8, 9, 10, 7]
    decisions = pa.table(
        {
            "trade_date": [_day(day) for day in days],
            "code": ["A"] * 4 + ["B"],
            "decision_at": [_instant(day) for day in days],
        }
    )
    versions = pa.table(
        {
            "code": ["A"] * 4,
            "observation_date": [_day(4), _day(7), _day(4), _day(4)],
            "available_at": [_instant(9, 10), _instant(9), _instant(7), _instant(8, 9)],
            "value": [100, 20, 10, 99],
        }
    )

    result = data.join_point_in_time(decisions, versions.to_reader(), feature_columns=["value"])

    assert "join_point_in_time" in data.__all__
    assert result.select(decisions.column_names).equals(decisions, check_metadata=True)
    assert result.column_names == decisions.column_names + [
        "value",
        "observation_date",
        "available_at",
    ]
    assert result["value"].to_pylist() == [10, 10, 20, 20, None]
    assert result["observation_date"].to_pylist() == [_day(4), _day(4), _day(7), _day(7), None]
    assert result["available_at"].type == UTC_NS
    assert result["available_at"].to_pylist() == [
        _instant(7),
        _instant(7),
        _instant(9),
        _instant(9),
        None,
    ]
    aged = data.join_point_in_time(decisions, versions, feature_columns=["value"], max_age_days=2)
    assert aged["value"].to_pylist() == [None, None, 20, None, None]

    revised = versions.set_column(3, "value", pa.array([100, 20, 10, 999]))
    early = data.join_point_in_time(decisions.slice(0, 2), revised, feature_columns=["value"])
    assert early.equals(result.slice(0, 2))
    cutoff = decisions.slice(1, 1).set_column(2, "decision_at", pa.array([_instant(8, 9)]))
    at_release = data.join_point_in_time(cutoff, versions, feature_columns=["value"])
    assert at_release["value"].to_pylist() == [99]


def test_selection_is_independent_of_input_order_at_nanosecond_cutoff():
    decisions = pa.table(
        {
            "trade_date": [_day(9), _day(8), _day(10), _day(8)],
            "code": pa.array(["A", "B", "A", "A"], type=pa.large_string()),
            "decision_at": pa.array([T + 2, T, T - 1, T], type=UTC_NS),
        }
    )
    versions = pa.table(
        {
            "code": ["A"] * 5,
            "observation_date": [_day(7), _day(7), _day(7), _day(4), _day(11)],
            "available_at": pa.array(
                [T - 3, T, T + 1, T + 2, T - 4], type=pa.timestamp("ns", "Asia/Shanghai")
            ),
            "value": [10, 20, 21, 100, 80],
        }
    )

    for order in permutations(range(5)):
        shuffled = versions.take(pa.array(order)).to_reader(max_chunksize=2)
        result = data.join_point_in_time(decisions, shuffled, feature_columns=["value"])
        assert result["value"].to_pylist() == [21, None, 10, 20]
        assert result["observation_date"].to_pylist() == [_day(7), None, _day(7), _day(7)]
        assert result["available_at"].cast(pa.int64()).to_pylist() == [T + 1, None, T - 3, T]

    aged = data.join_point_in_time(decisions, versions, feature_columns=["value"], max_age_days=2)
    assert aged["value"].to_pylist() == [21, None, None, 20]


@pytest.fixture
def inputs():
    return (
        pa.table({"trade_date": [_day(8)], "code": ["A"], "decision_at": [_instant(8, 9)]}),
        pa.table(
            {
                "code": ["A"],
                "observation_date": [_day(8)],
                "available_at": [_instant(8, 9)],
                "value": [1],
            }
        ),
    )


@pytest.mark.parametrize("missing", [None, math.nan])
def test_winning_version_preserves_missing_values_and_arrow_schema(missing):
    decisions = pa.table(
        {
            "trade_date": [_day(9), _day(8)],
            "code": pa.array(["A", "B"], type=pa.large_string()),
            "decision_at": pa.array([T + 2, T], type=UTC_NS),
        },
        metadata={"market": "test"},
    ).append_column(
        pa.field("weight", pa.decimal128(5, 2), nullable=False, metadata={"unit": "percent"}),
        pa.array([Decimal("1.25"), Decimal("2.50")], type=pa.decimal128(5, 2)),
    )
    sector = pa.field("sector", pa.large_string(), nullable=False)
    versions = pa.table(
        {
            "code": ["A", "A"],
            "observation_date": [_day(7), _day(7)],
            "available_at": pa.array([T, T + 1], type=UTC_NS),
            "value": pa.array([20, missing], type=pa.float32()),
        }
    ).append_column(sector, pa.array(["old", "new"], type=sector.type))

    class Convertible:
        def to_pyarrow(self):
            return versions.to_batches()[0]

    result = data.join_point_in_time(
        decisions.to_reader(max_chunksize=1), Convertible(), feature_columns=("sector", "value")
    )

    assert result.select(decisions.column_names).equals(decisions, check_metadata=True)
    assert list(result.schema)[-4:] == [
        sector.with_nullable(True),
        pa.field("value", pa.float32()),
        pa.field("observation_date", pa.date32()),
        pa.field("available_at", UTC_NS),
    ]
    assert result["sector"].to_pylist() == ["new", None]
    value = result["value"][0].as_py()
    assert value is None if missing is None else math.isnan(value)
    assert result["value"][1].as_py() is None
    assert result["observation_date"].to_pylist() == [_day(7), None]
    assert result["available_at"].cast(pa.int64()).to_pylist() == [T + 1, None]


def test_zero_age_and_exact_codes_with_utc_midnight_labels():
    codes = ["01", "1", " A", "a", "A", "B"]
    decisions = pa.table(
        {
            "trade_date": pa.array([MIDNIGHT] * 6, type=pa.timestamp("ns")),
            "code": codes,
            "decision_at": pa.array([T] * 6, type=pa.timestamp("ns", "Asia/Shanghai")),
        }
    )
    versions = pa.table(
        {
            "code": pa.array(["A", "01", "B", "01", "1"], type=pa.large_string()),
            "observation_date": pa.array(
                [_instant(day, 0) for day in [8, 7, 7, 8, 8]],
                type=pa.timestamp("s", "Asia/Shanghai"),
            ),
            "available_at": pa.array([T, T, T, T - 1, T + 1], type=UTC_NS),
            "value": [1, 2, 3, 4, 5],
        }
    )

    result = data.join_point_in_time(decisions, versions, feature_columns=["value"], max_age_days=0)

    assert result.select(decisions.column_names).equals(decisions)
    assert result["value"].to_pylist() == [4, None, None, None, 1, None]
    assert result["observation_date"].to_pylist() == [_day(8), None, None, None, _day(8), None]


def test_empty_tables_preserve_complete_schema(inputs):
    decisions, versions = inputs
    empty = data.join_point_in_time(decisions.slice(0, 0), versions, feature_columns=["value"])
    misses = data.join_point_in_time(
        decisions, versions.slice(0, 0).to_reader(), feature_columns=["value"]
    )
    assert empty.num_rows == 0
    expected = (
        decisions.schema.append(pa.field("value", pa.int64()))
        .append(pa.field("observation_date", pa.date32()))
        .append(pa.field("available_at", UTC_NS))
    )
    assert empty.schema == misses.schema == expected
    assert misses.select(decisions.column_names).equals(decisions)
    assert all(col.null_count == 1 for col in misses.columns[-3:])


def test_group_cutoff_includes_unmatched_members_and_decodes_keys_at_nanosecond_precision():
    decisions = pa.table(
        {
            "trade_date": [_day(8)] * 3 + [_day(9)],
            "code": list("BCAB"),
            "sector": pa.DictionaryArray.from_arrays([0, 1, 2, 0], ["S", "Z", "S"]),
            "decision_at": pa.array([T + i for i in (3, 3, 1, 4)], type=UTC_NS),
        },
        metadata={"market": "test"},
    )
    versions = pa.table(
        {
            "code": list("BCBB"),
            "observation_date": [_day(8)] * 4,
            "available_at": pa.array([T + i for i in (2, 2, 0, 1)], type=UTC_NS),
            "value": [20, 30, 0, 5],
        }
    )
    result = data.join_point_in_time(
        decisions.to_reader(max_chunksize=2),
        versions.to_batches()[0],
        feature_columns=["value"],
        cutoff_by=("sector", "trade_date"),
        max_age_days=1,
    )
    assert result.select(decisions.column_names).equals(decisions, check_metadata=True)
    assert result.schema[-1] == pa.field("cutoff_at", UTC_NS)
    assert result["cutoff_at"].cast(pa.int64()).to_pylist() == [T + i for i in (1, 3, 1, 4)]
    assert result["value"].to_pylist() == [5, 30, None, 20]
    assert result["available_at"].cast(pa.int64()).to_pylist() == [T + 1, T + 2, None, T + 2]
    assert result["observation_date"].to_pylist() == [_day(8), _day(8), None, _day(8)]
    market = data.join_point_in_time(
        decisions, versions, feature_columns=["value"], cutoff_by=["trade_date"], max_age_days=0
    )
    assert market["value"].to_pylist() == [5, None, None, None]


def test_group_cutoff_empty_inputs_and_opt_in_output_name(inputs):
    decisions, versions = inputs
    old = decisions.append_column("cutoff_at", pa.array(["keep"]))
    default = data.join_point_in_time(old, versions, feature_columns=["value"])
    assert default["cutoff_at"].equals(old["cutoff_at"])
    assert default.equals(
        data.join_point_in_time(old, versions, feature_columns=["value"], cutoff_by=None)
    )
    options = dict(feature_columns=["value"], cutoff_by=["trade_date"])
    empty = data.join_point_in_time(decisions.slice(0, 0), versions, **options)
    misses = data.join_point_in_time(decisions, versions.slice(0, 0), **options)
    assert empty.schema == misses.schema and not empty.num_rows
    assert misses["cutoff_at"].to_pylist() == [_instant(8, 9)]
    assert all(col.null_count == 1 for col in misses.columns[-4:-1])
    with pytest.raises(ValueError, match="cutoff_at"):
        data.join_point_in_time(old, versions, **options)
    with pytest.raises(ValueError, match="cutoff_at"):
        data.join_point_in_time(
            decisions,
            versions.rename_columns([*versions.column_names[:-1], "cutoff_at"]),
            feature_columns=["cutoff_at"],
            cutoff_by=["trade_date"],
        )
    ambiguous = decisions.append_column("sector", pa.array([1])).append_column(
        "sector", pa.array([2])
    )
    with pytest.raises(ValueError, match="sector"):
        data.join_point_in_time(
            ambiguous, versions, feature_columns=["value"], cutoff_by=["trade_date", "sector"]
        )


@pytest.mark.parametrize(
    "keys",
    ["trade_date", [], ["code"], ["trade_date"] * 2, ["trade_date", ""], ["trade_date", "missing"]],
)
def test_group_cutoff_rejects_invalid_keys(inputs, keys):
    with pytest.raises(ValueError, match="cutoff_by"):
        data.join_point_in_time(*inputs, feature_columns=["value"], cutoff_by=keys)


@pytest.mark.parametrize(
    "values",
    [
        pa.array([""]),
        pa.array([np.nan]),
        pa.array([[1]]),
        pa.DictionaryArray.from_arrays([1], ["S", None]),
    ],
)
def test_group_cutoff_rejects_invalid_sector_values(inputs, values):
    decisions, versions = inputs
    with pytest.raises(ValueError, match="sector"):
        data.join_point_in_time(
            decisions.append_column("sector", values),
            versions,
            feature_columns=["value"],
            cutoff_by=["trade_date", "sector"],
        )


@pytest.mark.parametrize("nested", [False, True], ids=["dictionary", "struct"])
def test_dictionary_features_keep_independent_batch_dictionaries(nested):
    codes = [f"A{i}" for i in range(65)]
    batches = []
    for release in (T, T + 1):
        sector = pa.DictionaryArray.from_arrays(
            pa.array(range(65), type=pa.int8()), [f"{release}-{code}" for code in codes]
        )
        if nested:
            sector = pa.StructArray.from_arrays([sector], names=["name"])
        batches.append(
            pa.table(
                {
                    "code": codes,
                    "observation_date": [_day(7)] * 65,
                    "available_at": pa.array([release] * 65, type=UTC_NS),
                    "sector": sector,
                }
            )
        )
    versions = pa.concat_tables(batches)
    # Each dictionary fits int8, but all 130 distinct values cannot share one.
    rows = [(8, codes[-1], T), (9, codes[0], T + 1), (8, "missing", None), (9, "missing", None)]
    rows.extend((day, code, time) for code in codes[1:-1] for day, time in [(9, T + 1), (8, T)])
    rows.extend([(8, codes[0], T), (9, codes[-1], T + 1)])
    decisions = pa.table(
        {
            "trade_date": [_day(day) for day, _, _ in rows],
            "code": [code for _, code, _ in rows],
            "decision_at": pa.array(
                [time if time is not None else T for _, _, time in rows], type=UTC_NS
            ),
        }
    )
    result = data.join_point_in_time(decisions, versions.to_reader(), feature_columns=["sector"])
    result.validate(full=True)
    assert result["sector"].type == versions["sector"].type
    expected = [None if time is None else f"{time}-{code}" for _, code, time in rows]
    if nested:
        expected = [{"name": name} if name is not None else None for name in expected]
    assert result["sector"].to_pylist() == expected
    assert result["available_at"].cast(pa.int64()).to_pylist() == [time for _, _, time in rows]
    # The second dictionary is irrelevant to both an early cutoff and empty decisions.
    for count in (0, 1):
        early = decisions.slice(0, count)
        actual = data.join_point_in_time(early, versions, feature_columns=["sector"])
        expected = data.join_point_in_time(early, batches[0], feature_columns=["sector"])
        assert actual.equals(expected)


@pytest.mark.skipif(not hasattr(pa, "string_view"), reason="Requires Arrow string views")
@pytest.mark.parametrize("count", [0, 2])
def test_view_features_keep_type_nulls_and_provenance(count):
    decisions = pa.table(
        {
            "trade_date": [_day(8)] * 3,
            "code": ["B", "C", "A"],
            "decision_at": [_instant(8)] * 3,
        }
    )
    versions = pa.table(
        {
            "code": ["A", "B"],
            "observation_date": [_day(7)] * 2,
            "available_at": [_instant(7), _instant(8)],
            "sector": pa.array([None, "Technology services"], type=pa.string_view()),
            "value": [1, 2],
        }
    ).slice(0, count)
    result = data.join_point_in_time(
        decisions, versions.to_reader(max_chunksize=1), feature_columns=["sector", "value"]
    )
    assert result["sector"].type == pa.string_view()
    assert result["sector"].to_pylist() == (
        ["Technology services", None, None] if count else [None] * 3
    )
    assert result["value"].to_pylist() == ([2, None, 1] if count else [None] * 3)
    assert result["available_at"].to_pylist() == (
        [_instant(8), None, _instant(7)] if count else [None] * 3
    )
    empty = data.join_point_in_time(
        decisions.slice(0, 0), versions, feature_columns=["sector", "value"]
    )
    assert empty.num_rows == 0 and empty.schema == result.schema


@pytest.mark.skipif(not hasattr(pa, "string_view"), reason="Requires Arrow string views")
@pytest.mark.parametrize("cutoff", [T - 1, T + 62])
def test_shuffled_view_features_keep_schema_and_bounded_chunks(cutoff):
    codes = [f"C{i}" for i in range(64)]
    names = [None, "短", "", "Technology services"] * 16
    sector = pa.field("sector", pa.string_view(), metadata={"source": "catalog"})
    versions = pa.table(
        {
            "code": codes,
            "observation_date": [_day(7)] * len(codes),
            "available_at": pa.array([T + i for i in range(64)], type=UTC_NS),
        }
    ).append_column(sector, pa.array(names, type=sector.type))
    order = np.random.default_rng(42).permutation(len(codes))
    decisions = pa.table(
        {
            "trade_date": [_day(8)] * len(codes),
            "code": [codes[i] for i in order],
            "decision_at": pa.array([cutoff] * len(codes), type=UTC_NS),
        },
        metadata={"market": "test"},
    )
    result = data.join_point_in_time(
        decisions, versions.to_reader(max_chunksize=8), feature_columns=["sector"]
    )
    result.validate(full=True)
    expected_schema = (
        decisions.schema.append(sector)
        .append(pa.field("observation_date", pa.date32()))
        .append(pa.field("available_at", UTC_NS))
    )
    assert result.schema.equals(expected_schema, check_metadata=True)
    assert result.select(decisions.column_names).equals(decisions)
    assert result["sector"].to_pylist() == [names[i] if T + i <= cutoff else None for i in order]
    assert result["available_at"].cast(pa.int64()).to_pylist() == [
        T + i if T + i <= cutoff else None for i in order
    ]
    assert result["observation_date"].to_pylist() == [
        _day(7) if T + i <= cutoff else None for i in order
    ]
    assert result["sector"].num_chunks <= 8


def test_duplicate_keys_are_rejected_even_without_matches(inputs):
    decisions, versions = inputs
    later = decisions.set_column(2, "decision_at", pa.array([_instant(8, 10)]))
    with pytest.raises(ValueError, match="decisions.*duplicate"):
        data.join_point_in_time(
            pa.concat_tables([decisions, later]), versions, feature_columns=["value"]
        )
    other = versions.set_column(0, "code", pa.array(["B"]))
    duplicates = pa.concat_tables([other, other]).to_reader(max_chunksize=1)
    with pytest.raises(ValueError, match="versions.*duplicate"):
        data.join_point_in_time(decisions, duplicates, feature_columns=["value"])


@pytest.mark.parametrize(
    "side, name, column",
    [
        (0, "trade_date", pa.array([MIDNIGHT + 1], type=UTC_NS)),
        (1, "observation_date", pa.array([MIDNIGHT - 1], type=pa.timestamp("ns"))),
        (0, "trade_date", pa.array([-(2**63)], type=UTC_NS)),
        (0, "trade_date", pa.array([_day(8)], type=pa.date64())),
        (1, "observation_date", pa.array(["2026-12-08"])),
        (1, "observation_date", pa.array([None], type=pa.date32())),
        (0, "trade_date", pa.array([None], type=pa.date32())),
        (0, "decision_at", pa.array([T], type=pa.timestamp("ns"))),
        (1, "available_at", pa.array([_day(8)])),
        (0, "decision_at", pa.array([None], type=UTC_NS)),
        (1, "available_at", pa.array([None], type=UTC_NS)),
        (1, "available_at", pa.array([2**63 - 1], type=pa.timestamp("us", "UTC"))),
        (0, "code", pa.array([""])),
        (1, "code", pa.array([None], type=pa.string())),
        (1, "code", pa.array([b"A"])),
    ],
)
def test_invalid_keys_identify_the_field(inputs, side, name, column):
    tables = list(inputs)
    table = tables[side]
    tables[side] = table.set_column(table.schema.get_field_index(name), name, column)
    with pytest.raises(ValueError, match=name):
        data.join_point_in_time(*tables, feature_columns=["value"])


@pytest.mark.parametrize(
    "age",
    [
        True,
        False,
        -1,
        1.5,
        "1",
        np.timedelta64(2, "D"),
        np.timedelta64(48, "h"),
        np.timedelta64("NaT", "D"),
    ],
)
def test_invalid_age(inputs, age):
    with pytest.raises(ValueError, match="max_age_days"):
        data.join_point_in_time(*inputs, feature_columns=["value"], max_age_days=age)


def test_numpy_integer_age(inputs):
    result = data.join_point_in_time(*inputs, feature_columns=["value"], max_age_days=np.int64(0))
    assert result["value"].to_pylist() == [1]


@pytest.mark.parametrize(
    "names",
    [
        None,
        "value",
        [],
        {"value"},
        [""],
        [1],
        ["value", "value"],
        ["code"],
        ["observation_date"],
        ["available_at"],
    ],
)
def test_invalid_feature_columns(inputs, names):
    with pytest.raises(ValueError, match="feature_columns"):
        data.join_point_in_time(*inputs, feature_columns=names)


def test_missing_ambiguous_and_colliding_columns(inputs):
    decisions, versions = inputs
    for name in ("decision_at", "trade_date", "code"):
        with pytest.raises(ValueError, match=name):
            data.join_point_in_time(decisions.drop([name]), versions, feature_columns=["value"])
    for name in ("value", "code", "observation_date", "available_at"):
        with pytest.raises(ValueError, match=name):
            data.join_point_in_time(
                decisions, versions.append_column(name, versions[name]), feature_columns=["value"]
            )
        if name != "code":
            with pytest.raises(ValueError, match=name):
                data.join_point_in_time(
                    decisions.append_column(name, versions[name]),
                    versions,
                    feature_columns=["value"],
                )
    with pytest.raises(ValueError, match="missing"):
        data.join_point_in_time(decisions, versions, feature_columns=["missing"])
    with pytest.raises(TypeError, match="Arrow"):
        data.join_point_in_time(decisions, [], feature_columns=["value"])
