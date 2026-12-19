# -*- coding: utf-8 -*-
"""
Created on 2017-9-4

@author: cheng.li
"""

import abc
import datetime as dt

import numpy as np
from packaging.version import Version
from sklearn import __version__ as sklearn_version

from alphamind.data.arrow import to_numpy
from alphamind.data.transformer import Transformer
from alphamind.utilities import alpha_logger, decode, encode, list_eq


def _vector(values, length, name):
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"{name} must have shape ({length},) or ({length}, 1)")
    return array


def _weights(sample_weight, length):
    weights = np.asarray(sample_weight, dtype=float)
    if (
        weights.shape != (length,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("sample_weight must be a finite nonnegative vector with positive total")
    return weights


class ModelBase(metaclass=abc.ABCMeta):
    def __init__(self, features=None, fit_target=None):
        if features is not None:
            self.formulas = Transformer(features)
            self.features = self.formulas.names
        else:
            self.features = None

        if fit_target is not None:
            self.fit_target = Transformer(fit_target)
        else:
            self.fit_target = None
        self.impl = None
        self.trained_time = None

    def model_encode(self):
        return encode(self.impl)

    @classmethod
    def model_decode(cls, model_desc):
        return decode(model_desc)

    def __eq__(self, rhs):
        return (
            self.model_encode() == rhs.model_encode()
            and self.trained_time == rhs.trained_time
            and list_eq(self.features, rhs.features)
            and encode(self.formulas) == encode(rhs.formulas)
            and encode(self.fit_target) == encode(rhs.fit_target)
        )

    def fit(self, x, y: np.ndarray, *, sample_weight=None):
        values = to_numpy(x, self.features, dtype=float)
        options = {}
        if sample_weight is not None:
            options["sample_weight"] = _weights(sample_weight, len(values))
        self.impl.fit(values, _vector(y, len(values), "y"), **options)
        self.trained_time = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def predict(self, x) -> np.ndarray:
        return self.impl.predict(to_numpy(x, self.features, dtype=float))

    def predict_probability(self, x, *, positive_class) -> np.ndarray:
        """Select the requested class by its fitted label, independent of column order."""
        if not hasattr(self.impl, "predict_proba"):
            raise ValueError("A fitted probability classifier is required")
        classes = self.impl.classes_
        matches = np.flatnonzero(classes == positive_class)
        if len(classes) != 2 or len(matches) != 1:
            raise ValueError("positive_class must identify one of two fitted classes")
        return self.impl.predict_proba(to_numpy(x, self.features, dtype=float))[:, matches[0]]

    def score(self, x, y: np.ndarray) -> float:
        values = to_numpy(x, self.features, dtype=float)
        return self.impl.score(values, _vector(y, len(values), "y"))

    def ic(self, x, y: np.ndarray) -> float:
        prediction = self.predict(x)
        prediction = _vector(prediction, len(prediction), "prediction")
        target = _vector(y, len(prediction), "y")
        if len(target) < 2 or any(
            not np.isfinite(v).all() or np.all(v == v[0]) for v in (target, prediction)
        ):
            return np.nan
        return float(np.corrcoef(prediction, target)[0, 1])

    @abc.abstractmethod
    def save(self) -> dict:

        if self.__class__.__module__ == "__main__":
            alpha_logger.warning(
                "model is defined in a main module. The model_name may not be correct."
            )

        model_desc = dict(
            model_name=self.__class__.__module__ + "." + self.__class__.__name__,
            language="python",
            saved_time=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            features=list(self.features),
            trained_time=self.trained_time,
            desc=self.model_encode(),
            formulas=encode(self.formulas),
            fit_target=encode(self.fit_target),
            internal_model=self.impl.__class__.__module__ + "." + self.impl.__class__.__name__,
        )
        return model_desc

    @classmethod
    @abc.abstractmethod
    def load(cls, model_desc: dict):
        obj_layout = cls()
        obj_layout.features = model_desc["features"]
        obj_layout.formulas = decode(model_desc["formulas"])
        obj_layout.trained_time = model_desc["trained_time"]
        obj_layout.impl = cls.model_decode(model_desc["desc"])
        if "fit_target" in model_desc:
            obj_layout.fit_target = decode(model_desc["fit_target"])
        else:
            obj_layout.fit_target = None
        return obj_layout


def create_model_base(party_name=None):
    if not party_name:
        return ModelBase
    else:

        class ExternalLibBase(ModelBase):
            _lib_name = party_name

            def save(self) -> dict:
                model_desc = super().save()
                if self._lib_name == "sklearn":
                    model_desc[self._lib_name + "_version"] = sklearn_version
                elif self._lib_name == "xgboost":
                    from xgboost import __version__ as xgboost_version

                    model_desc[self._lib_name + "_version"] = xgboost_version
                else:
                    raise ValueError(
                        "3rd party lib name ({0}) is not recognized".format(self._lib_name)
                    )
                return model_desc

            @classmethod
            def load(cls, model_desc: dict):
                obj_layout = super().load(model_desc)

                if cls._lib_name == "sklearn":
                    current_version = sklearn_version
                elif cls._lib_name == "xgboost":
                    from xgboost import __version__ as xgboost_version

                    current_version = xgboost_version
                else:
                    raise ValueError(
                        "3rd party lib name ({0}) is not recognized".format(cls._lib_name)
                    )

                model_version = model_desc[cls._lib_name + "_version"]
                if Version(current_version) < Version(model_version):
                    alpha_logger.warning(
                        "Current {2} version {0} is lower than the model version {1}. "
                        "Loaded model may work incorrectly.".format(
                            current_version, model_version, cls._lib_name
                        )
                    )
                return obj_layout

        return ExternalLibBase
