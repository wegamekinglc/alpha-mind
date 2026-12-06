# -*- coding: utf-8 -*-
"""
Created on 2017-12-4

@author: cheng.li
"""

import datetime as dt

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier as RandomForestClassifierImpl
from sklearn.ensemble import RandomForestRegressor as RandomForestRegressorImpl
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier as XGBClassifierImpl
from xgboost import XGBRegressor as XGBRegressorImpl

from alphamind.data.arrow import to_numpy
from alphamind.model.modelbase import create_model_base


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

        self.eval_sample = eval_sample
        self.num_boost_round = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.impl = None
        self.kwargs = kwargs
        self.trained_time = None

    def fit(self, x, y: np.ndarray):
        values = to_numpy(x, self.features, dtype=float)
        if self.eval_sample:
            x_train, x_eval, y_train, y_eval = train_test_split(
                values, y, test_size=self.eval_sample, random_state=42
            )
            d_train = xgb.DMatrix(x_train, y_train)
            d_eval = xgb.DMatrix(x_eval, y_eval)
            self.impl = xgb.train(
                params=self.params,
                dtrain=d_train,
                num_boost_round=self.num_boost_round,
                evals=[(d_eval, "eval")],
                early_stopping_rounds=self.early_stopping_rounds,
                verbose_eval=False,
                **self.kwargs,
            )
        else:
            d_train = xgb.DMatrix(values, y)
            self.impl = xgb.train(
                params=self.params,
                dtrain=d_train,
                num_boost_round=self.num_boost_round,
                **self.kwargs,
            )

        self.trained_time = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def predict(self, x) -> np.ndarray:
        d_predict = xgb.DMatrix(to_numpy(x, self.features, dtype=float))
        return self.impl.predict(d_predict)

    @property
    def importances(self):
        imps = self.impl.get_fscore().items()
        imps = sorted(imps, key=lambda x: x[0])
        return list(zip(*imps))[1]
