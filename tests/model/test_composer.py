"""
Created on 2018-2-9

@author: cheng.li
"""

import numpy as np
import pyarrow as pa
import pytest

from alphamind.data.engines.universe import Universe
from alphamind.model.composer import Composer, DataMeta
from alphamind.model.treemodel import XGBClassifier


class TestComposer:
    def _assert_composer_equal(self, lhs: Composer, rhs: Composer):

        assert type(lhs.alpha_model) is type(rhs.alpha_model)

        assert lhs.data_meta == rhs.data_meta

    def test_data_meta_persistence(self):
        freq = "5b"
        universe = Universe("zz800")
        batch = 4
        neutralized_risk = ["SIZE"]
        risk_model = "long"
        pre_process = ["standardize", "winsorize_normal"]
        post_process = ["standardize", "winsorize_normal"]
        warm_start = 2
        data_source = "postgresql://user:pwd@server/dummy"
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
        data_desc = data_meta.save()
        loaded_data = DataMeta.load(data_desc)

        assert data_meta.freq == loaded_data.freq

        assert data_meta.universe == loaded_data.universe

        assert data_meta.batch == loaded_data.batch

        assert data_meta.neutralized_risk == loaded_data.neutralized_risk

        assert data_meta.risk_model == loaded_data.risk_model

        assert data_meta.pre_process == loaded_data.pre_process

        assert data_meta.post_process == loaded_data.post_process

        assert data_meta.warm_start == loaded_data.warm_start

        assert data_meta.data_source == loaded_data.data_source

    def test_composer_persistence(self):
        freq = "5b"
        universe = Universe("zz800")
        batch = 4
        neutralized_risk = ["SIZE"]
        risk_model = "long"
        pre_process = ["standardize", "winsorize_normal"]
        post_process = ["standardize", "winsorize_normal"]
        warm_start = 2
        data_source = "postgresql://user:pwd@server/dummy"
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
        features = {"f1": "closePrice", "f2": "openPrice"}
        alpha_model = XGBClassifier(features=features)
        composer = Composer(alpha_model=alpha_model, data_meta=data_meta)
        comp_desc = composer.save()
        loaded_comp = Composer.load(comp_desc)
        self._assert_composer_equal(composer, loaded_comp)


def test_label_cutoff_persistence():
    model = XGBClassifier(features={"f1": "closePrice"})
    universe = Universe("zz800")
    baseline = Composer(model, DataMeta("1b", universe, 2)).save()
    assert "label_cutoff" not in baseline["data_meta"]
    assert Composer.load(baseline).data_meta.label_cutoff is None
    from_null = Composer.load(
        {**baseline, "data_meta": {**baseline["data_meta"], "label_cutoff": None}}
    )
    assert from_null.save() == baseline

    for options in ({"pre_process": ["standardize"]}, {"post_process": ["standardize"]}):
        strict = DataMeta("1b", universe, 2, label_cutoff="prior_session", **options)
        assert DataMeta("1b", universe, 2, **options) != strict
        assert strict.save()["label_cutoff"] == "prior_session"
        assert DataMeta.load(strict.save()) == strict
        assert Composer.load(Composer(model, strict).save()).data_meta == strict


class TaggedModel:
    def __init__(self, tag):
        self.tag = tag

    def predict(self, table):
        return np.full(table.num_rows, self.tag, dtype=float)


@pytest.mark.parametrize("ref_date", ["2026-01-14", "2026-01-15"])
def test_composer_rejects_evaluation_without_a_prior_model(ref_date):
    composer = Composer(alpha_model=None, data_meta=None)
    composer.models = {
        "2026-01-15": TaggedModel(15),
        "2026-01-16": TaggedModel(16),
    }

    with pytest.raises(ValueError, match="strictly before"):
        composer.predict(ref_date, x=pa.table({"x": [1.0]}))


def test_composer_uses_latest_strictly_prior_model():
    composer = Composer(alpha_model=None, data_meta=None)
    composer.models = {
        "2026-01-15": TaggedModel(15),
        "2026-01-16": TaggedModel(16),
    }

    predictions, _ = composer.predict("2026-01-16", x=pa.table({"x": [1.0]}))

    assert predictions["prediction"].to_pylist() == [15.0]
