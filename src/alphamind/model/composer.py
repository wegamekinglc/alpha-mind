# -*- coding: utf-8 -*-
"""
Created on 2017-9-27

@author: cheng.li
"""

import bisect
import copy
from typing import Iterable, Literal, Optional, Tuple

import numpy as np
import pyarrow as pa

from alphamind.data.arrow import as_arrow, as_arrow_array
from alphamind.data.engines.sqlengine import SqlEngine
from alphamind.data.engines.universe import Universe, load_universe
from alphamind.data.rank import rank
from alphamind.data.standardize import standardize
from alphamind.data.winsorize import winsorize_normal
from alphamind.model.data_preparing import (
    _validate_label_cutoff,
    fetch_predict_phase,
    fetch_train_phase,
)
from alphamind.model.linearmodel import ConstLinearModel
from alphamind.model.loader import load_model
from alphamind.model.modelbase import ModelBase
from alphamind.utilities import list_eq

PROCESS_MAPPING = {
    "winsorize_normal": winsorize_normal,
    "standardize": standardize,
    "rank": rank,
}


def _map_process(processes):
    if processes:
        return [p if hasattr(p, "__call__") else PROCESS_MAPPING[p] for p in processes]
    else:
        return None


class DataMeta(object):
    def __init__(
        self,
        freq: str,
        universe: Universe,
        batch: int,
        neutralized_risk: Iterable[str] = None,
        risk_model: str = "short",
        pre_process: Iterable[object] = None,
        post_process: Iterable[object] = None,
        warm_start: int = 0,
        data_source: str = None,
        *,
        label_cutoff: Optional[Literal["prior_session"]] = None,
    ):
        _validate_label_cutoff(label_cutoff, batch)
        self.label_cutoff = label_cutoff
        self.data_source = data_source
        self.freq = freq
        self.universe = universe
        self.batch = batch
        self.neutralized_risk = neutralized_risk
        self.risk_model = risk_model
        self.pre_process = _map_process(pre_process)
        self.post_process = _map_process(post_process)
        self.warm_start = warm_start

    def __eq__(self, rhs):
        return (
            self.data_source == rhs.data_source
            and self.freq == rhs.freq
            and self.universe == rhs.universe
            and self.batch == rhs.batch
            and list_eq(self.neutralized_risk, rhs.neutralized_risk)
            and self.risk_model == rhs.risk_model
            and list_eq(self.pre_process, rhs.pre_process)
            and list_eq(self.post_process, rhs.post_process)
            and self.warm_start == rhs.warm_start
            and self.label_cutoff == rhs.label_cutoff
        )

    def save(self) -> dict:
        payload = dict(
            freq=self.freq,
            universe=self.universe.save(),
            batch=self.batch,
            neutralized_risk=self.neutralized_risk,
            risk_model=self.risk_model,
            pre_process=[p.__name__ for p in self.pre_process] if self.pre_process else None,
            post_process=[p.__name__ for p in self.post_process] if self.post_process else None,
            warm_start=self.warm_start,
            data_source=self.data_source,
        )
        if self.label_cutoff is not None:
            payload["label_cutoff"] = self.label_cutoff
        return payload

    @classmethod
    def load(cls, data_desc: dict):
        freq = data_desc["freq"]
        universe = load_universe(data_desc["universe"])
        batch = data_desc["batch"]
        neutralized_risk = data_desc["neutralized_risk"]
        risk_model = data_desc["risk_model"]
        pre_process = data_desc["pre_process"]
        post_process = data_desc["post_process"]
        warm_start = data_desc["warm_start"]
        data_source = data_desc["data_source"]

        return cls(
            freq=freq,
            universe=universe,
            batch=batch,
            neutralized_risk=neutralized_risk,
            risk_model=risk_model,
            pre_process=pre_process,
            post_process=post_process,
            warm_start=warm_start,
            data_source=data_source,
            label_cutoff=data_desc.get("label_cutoff"),
        )

    def fetch_train_data(self, ref_date, alpha_model: ModelBase):
        return fetch_train_phase(
            SqlEngine(self.data_source),
            alpha_model.formulas,
            ref_date,
            self.freq,
            self.universe,
            self.batch,
            self.neutralized_risk,
            self.risk_model,
            self.pre_process,
            self.post_process,
            self.warm_start,
            fit_target=alpha_model.fit_target,
            label_cutoff=self.label_cutoff,
            validation_size=getattr(alpha_model, "eval_sample", None),
        )

    def fetch_predict_data(self, ref_date: str, alpha_model: ModelBase):
        return fetch_predict_phase(
            SqlEngine(self.data_source),
            alpha_model.formulas,
            ref_date,
            self.freq,
            self.universe,
            self.batch,
            self.neutralized_risk,
            self.risk_model,
            self.pre_process,
            self.post_process,
            self.warm_start,
            fillna=True,
            fit_target=alpha_model.fit_target,
        )


def train_model(
    ref_date: str,
    alpha_model: ModelBase,
    data_meta: DataMeta = None,
    x_values: pa.Table = None,
    y_values: pa.Table = None,
    *,
    sample_weight=None,
    eval_set=None,
    eval_sample_weight=None,
):
    base_model = copy.deepcopy(alpha_model)
    options = {
        name: value
        for name, value in (
            ("sample_weight", sample_weight),
            ("eval_set", eval_set),
            ("eval_sample_weight", eval_sample_weight),
        )
        if value is not None
    }
    if options and isinstance(alpha_model, ConstLinearModel):
        raise ValueError("Fixed weights do not support fit options")

    if not isinstance(alpha_model, ConstLinearModel):
        training_input = x_values
        if x_values is None:
            if options:
                raise ValueError("Explicit weights and validation require explicit x_values")
            train_data = data_meta.fetch_train_data(ref_date, alpha_model)
            x_values = train_data["train"]["x"]
            y_values = train_data["train"]["y"]
            training_input = x_values
            if "validation" in train_data:

                def dated(part):
                    table = part["x"]
                    for name in ("trade_date", "label_end_date"):
                        if name in part["index"].column_names:
                            table = table.append_column(name, part["index"][name])
                    return table

                validation = train_data["validation"]
                training_input = dated(train_data["train"])
                options["eval_set"] = (dated(validation), validation["y"])
                base_model.eval_sample = None
        base_model.fit(training_input, y_values, **options)
        if "eval_set" in options and hasattr(alpha_model, "eval_sample"):
            base_model.eval_sample = alpha_model.eval_sample
    return base_model, x_values, y_values


def predict_by_model(
    ref_date: str,
    alpha_model: ModelBase,
    data_meta: DataMeta = None,
    x_values: pa.Table = None,
    codes: Iterable[int] = None,
):
    if x_values is None:
        predict_data = data_meta.fetch_predict_data(ref_date, alpha_model)
        codes, x_values = predict_data["predict"]["code"], predict_data["predict"]["x"]

    predictions = pa.table(
        {"code": as_arrow_array(codes), "prediction": alpha_model.predict(x_values).flatten()}
    )
    return predictions, as_arrow(x_values)


class Composer:
    def __init__(self, alpha_model: ModelBase, data_meta: DataMeta):
        self.alpha_model = alpha_model
        self.data_meta = data_meta

        self.models = {}
        self.is_updated = False
        self.sorted_keys = None

    def train(self, ref_date: str, x=None, y=None) -> Tuple[ModelBase, pa.Table, pa.Table]:
        model, x, y = train_model(ref_date, self.alpha_model, self.data_meta, x, y)
        self.models[ref_date] = model
        self.is_updated = False
        return model, x, y

    def predict(self, ref_date: str, x: pa.Table = None) -> Tuple[pa.Table, pa.Table]:
        model = self._fetch_latest_model(ref_date)
        if x is None:
            return predict_by_model(ref_date, model, self.data_meta)
        else:
            table = as_arrow(x)
            codes = (
                table["code"]
                if "code" in table.column_names
                else pa.array(range(table.num_rows), type=pa.int64())
            )
            predictions = pa.table({"code": codes, "prediction": model.predict(table).flatten()})
            return predictions, table

    def score(
        self, ref_date: str, x: pa.Table = None, y: np.ndarray = None, d_type: str = "test"
    ) -> Tuple[float, pa.Table, pa.Table]:
        model = self._fetch_latest_model(ref_date)
        if x is None or y is None:
            if d_type == "test":
                test_data = self.data_meta.fetch_predict_data(ref_date, model)
                x = test_data["predict"]["x"]
                y = test_data["predict"]["y"]
            else:
                test_data = self.data_meta.fetch_train_data(ref_date, model)
                x = test_data["train"]["x"]
                y = test_data["train"]["y"]
        return model.score(x, y), x, y

    def ic(self, ref_date, x=None, y=None) -> Tuple[float, pa.Table, pa.Table]:
        model = self._fetch_latest_model(ref_date)
        if x is None or y is None:
            test_data = self.data_meta.fetch_predict_data(ref_date, model)
            x = test_data["predict"]["x"]
            y = test_data["predict"]["y"]

        return model.ic(x, y), x, y

    def _fetch_latest_model(self, ref_date) -> ModelBase:
        if self.is_updated:
            sorted_keys = self.sorted_keys
        else:
            sorted_keys = sorted(self.models.keys())
            self.sorted_keys = sorted_keys
            self.is_updated = True

        latest_index = bisect.bisect_left(sorted_keys, ref_date) - 1
        if latest_index < 0:
            raise ValueError(f"No model trained strictly before {ref_date}")
        return self.models[sorted_keys[latest_index]]

    def __getitem__(self, ref_date) -> ModelBase:
        return self.models[ref_date]

    def save(self) -> dict:
        return dict(alpha_model=self.alpha_model.save(), data_meta=self.data_meta.save())

    @classmethod
    def load(cls, comp_desc):
        alpha_model = load_model(comp_desc["alpha_model"])
        data_meta = DataMeta.load(comp_desc["data_meta"])
        return cls(alpha_model, data_meta)


if __name__ == "__main__":
    from alphamind.api import (
        DataMeta,
        LinearRegression,
        fetch_data_package,
        industry_styles,
        map_freq,
        standardize,
        winsorize_normal,
    )
    from alphamind.formula import LAST, SHIFT

    freq = "60b"
    universe = Universe("custom", ["ashare_ex"])
    batch = 1
    neutralized_risk = industry_styles
    risk_model = "short"
    pre_process = [winsorize_normal, standardize]
    post_process = [standardize]
    warm_start = 3
    data_source = None
    horizon = map_freq(freq)

    engine = SqlEngine(data_source)

    fit_intercept = True
    kernal_feature = "roe_q"
    regress_features = {
        kernal_feature: LAST(kernal_feature),
        kernal_feature + "_l1": SHIFT(kernal_feature, 1),
        kernal_feature + "_l2": SHIFT(kernal_feature, 2),
        kernal_feature + "_l3": SHIFT(kernal_feature, 3),
    }
    const_features = {kernal_feature: LAST(kernal_feature)}
    fit_target = [kernal_feature]

    data_meta = DataMeta(
        freq=freq,
        universe=universe,
        batch=batch,
        neutralized_risk=neutralized_risk,
        risk_model=risk_model,
        pre_process=pre_process,
        post_process=post_process,
        warm_start=warm_start,
        data_source=data_source,
    )

    alpha_model = LinearRegression(
        features=regress_features, fit_intercept=True, fit_target=fit_target
    )
    composer = Composer(alpha_model=alpha_model, data_meta=data_meta)

    start_date = "2014-01-01"
    end_date = "2016-01-01"

    regression_model = LinearRegression(
        features=regress_features, fit_intercept=fit_intercept, fit_target=fit_target
    )
    regression_composer = Composer(alpha_model=regression_model, data_meta=data_meta)

    data_package1 = fetch_data_package(
        engine,
        alpha_factors=[kernal_feature],
        start_date=start_date,
        end_date=end_date,
        frequency=freq,
        universe=universe,
        benchmark=906,
        warm_start=warm_start,
        batch=1,
        neutralized_risk=neutralized_risk,
        pre_process=pre_process,
        post_process=post_process,
        fit_target=fit_target,
    )
