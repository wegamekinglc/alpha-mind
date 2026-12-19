# -*- coding: utf-8 -*-
"""
Created on 2017-12-4

@author: cheng.li
"""

import datetime as dt
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier as RandomForestClassifierImpl
from sklearn.ensemble import RandomForestRegressor as RandomForestRegressorImpl
from sklearn.metrics import accuracy_score, r2_score
from xgboost import XGBClassifier as XGBClassifierImpl
from xgboost import XGBRegressor as XGBRegressorImpl

from alphamind.data.arrow import as_arrow, to_numpy
from alphamind.model.modelbase import _vector, _weights, create_model_base
from alphamind.model.validation import _dates, _holdout, _mature, _time


class RandomForestRegressor(create_model_base("sklearn")):
    def __init__(
        self, n_estimators: int = 100, max_features=1.0, features=None, fit_target=None, **kwargs
    ):
        super().__init__(features=features, fit_target=fit_target)
        self.impl = RandomForestRegressorImpl(
            n_estimators=n_estimators, max_features=max_features, **kwargs
        )

    @property
    def importances(self):
        return self.impl.feature_importances_.tolist()


class RandomForestClassifier(create_model_base("sklearn")):
    def __init__(
        self, n_estimators: int = 100, max_features="sqrt", features=None, fit_target=None, **kwargs
    ):
        super().__init__(features=features, fit_target=fit_target)
        self.impl = RandomForestClassifierImpl(
            n_estimators=n_estimators, max_features=max_features, **kwargs
        )

    @property
    def importances(self):
        return self.impl.feature_importances_.tolist()


class XGBRegressor(create_model_base("xgboost")):
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        features=None,
        fit_target=None,
        n_jobs: int = 1,
        missing: float = np.nan,
        **kwargs,
    ):
        super().__init__(features=features, fit_target=fit_target)
        self.impl = XGBRegressorImpl(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            n_jobs=n_jobs,
            missing=missing,
            **kwargs,
        )

    @property
    def importances(self):
        return self.impl.feature_importances_.tolist()


class XGBClassifier(create_model_base("xgboost")):
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        features=None,
        fit_target=None,
        n_jobs: int = 1,
        missing: float = np.nan,
        **kwargs,
    ):
        super().__init__(features=features, fit_target=fit_target)
        self.impl = XGBClassifierImpl(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            n_jobs=n_jobs,
            missing=missing,
            **kwargs,
        )
        self.impl = XGBClassifier.model_decode(self.model_encode())

    @property
    def importances(self):
        return self.impl.feature_importances_.tolist()


class XGBTrainer(create_model_base("xgboost")):
    def __init__(
        self,
        objective="binary:logistic",
        booster="gbtree",
        tree_method="hist",
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth=3,
        eval_sample=None,
        early_stopping_rounds=None,
        subsample=1.0,
        colsample_bytree=1.0,
        features=None,
        fit_target=None,
        random_state: int = 0,
        n_jobs: int = 1,
        eval_metric=None,
        **kwargs,
    ):
        super().__init__(features=features, fit_target=fit_target)
        self.params = {
            "objective": objective,
            "max_depth": max_depth,
            "eta": learning_rate,
            "booster": booster,
            "tree_method": tree_method,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "nthread": n_jobs,
            "seed": random_state,
        }
        if eval_metric is not None:
            self.params["eval_metric"] = eval_metric

        self.eval_sample = eval_sample
        self.num_boost_round = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.impl = None
        self.kwargs = kwargs
        self.trained_time = None

        self.validation_start = self.validation_end = None
        self._rounds = None

    def _matrix(self, x, y, weights):
        if not x.num_rows:
            raise ValueError("Training and validation samples must be nonempty")
        return xgb.DMatrix(
            to_numpy(x, self.features, dtype=float),
            label=_vector(y, x.num_rows, "y"),
            weight=None if weights is None else _weights(weights, x.num_rows),
            nthread=self.params["nthread"],
        )

    def fit(self, x, y, *, sample_weight=None, eval_set=None, eval_sample_weight=None):
        """Use an explicit validation pair or reserve the latest complete dates."""
        x = as_arrow(x)
        y = _vector(y, x.num_rows, "y")
        if eval_sample_weight is not None and eval_set is None:
            raise ValueError("eval_sample_weight requires an explicit eval_set")
        if self.eval_sample:
            if eval_set is not None:
                raise ValueError("Use only one of eval_sample and eval_set")
            train, valid = _holdout(x, self.eval_sample)
            eval_set = (x.take(valid), y[valid])
            if sample_weight is not None:
                weights = _weights(sample_weight, x.num_rows)
                sample_weight, eval_sample_weight = weights[train], weights[valid]
            x, y = x.take(train), y[train]
        options = dict(self.kwargs)
        validation_start = validation_end = None
        if eval_set is not None:
            valid_x, valid_y = eval_set
            valid_x = as_arrow(valid_x)
            train_dates, valid_dates = _dates(x), _dates(valid_x)
            if (train_dates is None) != (valid_dates is None):
                raise ValueError("Training and validation tables must both supply trade_date")
            if valid_dates is not None and len(valid_dates):
                if not _mature(x, train_dates, valid_dates.min()).all():
                    raise ValueError("Training dates and known labels must precede validation")
                dates = _time(valid_x, "trade_date")
                validation_start, validation_end = pc.min(dates).as_py(), pc.max(dates).as_py()
            options["evals"] = [(self._matrix(valid_x, valid_y, eval_sample_weight), "eval")]
            options["early_stopping_rounds"] = self.early_stopping_rounds
            options.setdefault("verbose_eval", False)
        elif self.early_stopping_rounds is not None:
            raise ValueError("early_stopping_rounds requires eval_sample or eval_set")
        booster = xgb.train(
            params=self.params,
            dtrain=self._matrix(x, y, sample_weight),
            num_boost_round=self.num_boost_round,
            **options,
        )
        best = getattr(booster, "best_iteration", None)
        self._rounds = None if best is None else best + 1
        self.impl = booster
        self.validation_start, self.validation_end = validation_start, validation_end
        self.trained_time = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @property
    def prediction_rounds(self):
        return self._rounds if self._rounds is not None else self.impl.num_boosted_rounds()

    def predict(self, x) -> np.ndarray:
        d_predict = xgb.DMatrix(
            to_numpy(x, self.features, dtype=float), nthread=self.params["nthread"]
        )
        return self.impl.predict(d_predict, iteration_range=(0, self._rounds or 0))

    def predict_probability(self, x, *, positive_class):
        if self.params["objective"] != "binary:logistic" or positive_class not in (0, 1):
            raise ValueError("binary:logistic requires positive_class 0 or 1")
        probability = self.predict(x)
        return probability if positive_class == 1 else 1.0 - probability

    def score(self, x, y):
        prediction = self.predict(x)
        target = _vector(y, len(prediction), "y")
        objective = self.params["objective"]
        if objective.startswith("reg:"):
            return float(r2_score(target, prediction))
        if objective.startswith("binary:"):
            threshold = 0.0 if objective == "binary:logitraw" else 0.5
            return float(accuracy_score(target, prediction > threshold))
        if objective.startswith("multi:"):
            labels = prediction.argmax(axis=1) if prediction.ndim == 2 else prediction
            return float(accuracy_score(target, labels))
        raise ValueError(f"No default score for objective {objective}")

    def feature_importance(self, method="weight"):
        booster = self.impl
        if self._rounds and self._rounds < booster.num_boosted_rounds():
            booster = booster[: self._rounds]
        scores = booster.get_score(importance_type=method)
        values = [float(scores.get(f"f{i}", 0.0)) for i in range(len(self.features))]
        return pa.table(
            {"feature": self.features, "method": [method] * len(values), "value": values}
        )

    @property
    def importances(self):
        return self.feature_importance()["value"].to_pylist()

    def save(self):
        desc = super().save()
        desc["trainer"] = {
            "params": dict(self.params),
            "eval_sample": self.eval_sample,
            "num_boost_round": self.num_boost_round,
            "early_stopping_rounds": self.early_stopping_rounds,
            "rounds": self._rounds,
            "validation_start": self.validation_start.isoformat()
            if self.validation_start
            else None,
            "validation_end": self.validation_end.isoformat() if self.validation_end else None,
        }
        return desc

    @classmethod
    def load(cls, model_desc):
        model = super().load(model_desc)
        saved = model_desc.get("trainer")
        if saved is not None:
            model.params = dict(saved["params"])
            model.eval_sample = saved["eval_sample"]
            model.num_boost_round = saved["num_boost_round"]
            model.early_stopping_rounds = saved["early_stopping_rounds"]
            model._rounds = saved["rounds"]
            for key in ("validation_start", "validation_end"):
                if saved[key]:
                    setattr(model, key, dt.datetime.fromisoformat(saved[key]))
        elif model.impl is not None:
            model.params["objective"] = json.loads(model.impl.save_config())["learner"][
                "objective"
            ]["name"]
        return model
