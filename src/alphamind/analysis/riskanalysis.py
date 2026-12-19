import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import as_arrow, column_values, to_numpy, validate_unique_keys
from alphamind.data.neutralize import neutralize


def _aligned(base, values, source):
    keys = ["trade_date", "code"]
    if not set(keys).issubset(values.column_names) or "code" not in base.column_names:
        return values
    validate_unique_keys(values, keys, source)
    if all(base[key].equals(values[key]) for key in keys):
        return values
    left = base.select(keys).append_column("_row", pa.array(np.arange(base.num_rows)))
    right = values.select(keys).append_column("_value", pa.array(np.arange(values.num_rows)))
    matches = left.join(right, keys=keys, join_type="inner").sort_by("_row")
    if matches.num_rows != base.num_rows:
        raise ValueError(f"{source} keys do not match holdings")
    return values.take(matches["_value"])


def risk_analysis(
    net_weights: pa.Table,
    next_bar_returns: pa.Table,
    risk_table: pa.Table,
    *,
    return_factor_returns=False,
):
    net_table = as_arrow(net_weights)
    return_table = as_arrow(next_bar_returns)
    risks = as_arrow(risk_table)
    if not (net_table.num_rows == return_table.num_rows == risks.num_rows):
        raise ValueError("weight, return and risk tables must have the same rows")
    if "trade_date" not in net_table.column_names:
        raise ValueError("net_weights requires a trade_date column")
    if "code" in net_table.column_names:
        validate_unique_keys(net_table, ["trade_date", "code"], "Holdings")
        return_table = _aligned(net_table, return_table, "Returns")
        risks = _aligned(net_table, risks, "Risks")
    dates = pc.cast(net_table["trade_date"].combine_chunks(), pa.int64())
    _, group_idx = np.unique(dates.to_numpy(zero_copy_only=False), return_inverse=True)
    net_pos = column_values(net_table, "weight").reshape((-1, 1))
    returns = column_values(return_table, "return")
    factor_names = [name for name in risks.column_names if name not in ("trade_date", "code")]
    loadings = to_numpy(risks, factor_names, dtype=float)
    idiosyncratic, stats = neutralize(loadings, returns, group_idx, detail=True)
    explained = np.hstack((idiosyncratic, stats["explained"][:, :, 0])) * net_pos
    key_data = {
        name: net_table[name] for name in ("trade_date", "code") if name in net_table.column_names
    }
    explained_table = pa.table(
        {
            **key_data,
            **{
                name: explained[:, index]
                for index, name in enumerate(["idiosyncratic"] + factor_names)
            },
        }
    )
    _, first_rows = np.unique(group_idx, return_index=True)
    exposure = np.zeros((len(first_rows), len(factor_names)))
    np.add.at(exposure, group_idx, loadings * net_pos)

    def daily(values):
        return pa.table(
            {
                "trade_date": net_table["trade_date"].take(pa.array(first_rows)),
                **{name: values[:, i] for i, name in enumerate(factor_names)},
            }
        )

    exposure_table = daily(exposure)
    if return_factor_returns:
        return explained_table, exposure_table, daily(stats["exposure"][first_rows, :, 0])
    return explained_table, exposure_table
