# -*- coding: utf-8 -*-
"""
Created on 2017-8-16

@author: cheng.li
"""

from alphamind.analysis.experiments import (
    block_mean_interval,
    compare_predictions,
    out_of_sample_importance,
)
from alphamind.analysis.factoranalysis import er_portfolio_analysis, factor_analysis
from alphamind.analysis.quantileanalysis import er_quantile_analysis, quantile_analysis
from alphamind.analysis.reporting import (
    intraday_period_report,
    portfolio_report,
    replay_predictions,
    return_report,
)
from alphamind.analysis.selection import (
    compare_returns,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
)
from alphamind.data.arrow import read_parquet, read_table, write_parquet, write_table
from alphamind.data.calendar import advanceDateByCalendar, bizDatesList, makeSchedule
from alphamind.data.engines.sqlengine import SqlEngine, industry_styles, macro_styles, risk_styles
from alphamind.data.engines.sqlengine.repository import ArrowSQLRepository
from alphamind.data.engines.universe import Universe
from alphamind.data.engines.utilities import industry_list
from alphamind.data.neutralize import neutralize
from alphamind.data.processing import factor_processing
from alphamind.data.rank import percentile, rank
from alphamind.data.standardize import Standardizer, projection, standardize
from alphamind.data.winsorize import NormalWinsorizer, winsorize_normal
from alphamind.execution.naiveexecutor import NaiveExecutor
from alphamind.execution.pipeline import ExecutionPipeline
from alphamind.execution.targetvolexecutor import TargetVolExecutor
from alphamind.execution.thresholdexecutor import ThresholdExecutor
from alphamind.formula import LAST, MA, SHIFT, CSQuantiles, CSRank
from alphamind.model import (
    ConstLinearModel,
    LassoRegression,
    LinearRegression,
    LogisticRegression,
    NvSVRModel,
    RandomForestClassifier,
    RandomForestRegressor,
    XGBClassifier,
    XGBRegressor,
    XGBTrainer,
    load_model,
)
from alphamind.model.composer import Composer, DataMeta, predict_by_model, train_model
from alphamind.model.data_preparing import (
    fetch_data_package,
    fetch_predict_phase,
    fetch_train_phase,
)
from alphamind.model.evaluation import daily_ic, run_cpcv, run_walk_forward
from alphamind.model.labeling import meta_labels, triple_barrier_labels
from alphamind.model.sampling import sample_uniqueness, sequential_bootstrap
from alphamind.model.validation import (
    combinatorial_purged_splits,
    purged_kfold_splits,
    sample_index,
    walk_forward_splits,
)
from alphamind.portfolio.constraints import (
    BoundaryDirection,
    BoundaryType,
    Constraints,
    LinearConstraints,
    create_box_bounds,
)
from alphamind.portfolio.evolver import evolve_positions
from alphamind.portfolio.hrp import hierarchical_risk_parity, rolling_allocations
from alphamind.strategy import run_rank_backtest
from alphamind.strategy.intraday import run_intraday_backtest, run_sql_intraday_backtest
from alphamind.utilities import alpha_logger, map_freq

__all__ = [
    "block_mean_interval",
    "triple_barrier_labels",
    "meta_labels",
    "hierarchical_risk_parity",
    "rolling_allocations",
    "compare_predictions",
    "out_of_sample_importance",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "compare_returns",
    "probability_of_backtest_overfitting",
    "replay_predictions",
    "run_cpcv",
    "combinatorial_purged_splits",
    "sample_uniqueness",
    "sequential_bootstrap",
    "SqlEngine",
    "factor_analysis",
    "portfolio_report",
    "return_report",
    "intraday_period_report",
    "er_portfolio_analysis",
    "quantile_analysis",
    "er_quantile_analysis",
    "Universe",
    "factor_processing",
    "Constraints",
    "LinearConstraints",
    "BoundaryType",
    "BoundaryDirection",
    "create_box_bounds",
    "evolve_positions",
    "risk_styles",
    "industry_styles",
    "macro_styles",
    "winsorize_normal",
    "NormalWinsorizer",
    "standardize",
    "Standardizer",
    "projection",
    "neutralize",
    "rank",
    "percentile",
    "industry_list",
    "fetch_data_package",
    "fetch_train_phase",
    "fetch_predict_phase",
    "sample_index",
    "walk_forward_splits",
    "purged_kfold_splits",
    "daily_ic",
    "run_walk_forward",
    "Composer",
    "DataMeta",
    "train_model",
    "predict_by_model",
    "LinearRegression",
    "LassoRegression",
    "ConstLinearModel",
    "LogisticRegression",
    "RandomForestRegressor",
    "RandomForestClassifier",
    "XGBRegressor",
    "XGBClassifier",
    "XGBTrainer",
    "NvSVRModel",
    "load_model",
    "NaiveExecutor",
    "ThresholdExecutor",
    "TargetVolExecutor",
    "ExecutionPipeline",
    "run_intraday_backtest",
    "run_sql_intraday_backtest",
    "alpha_logger",
    "map_freq",
]

__all__ += [
    "ArrowSQLRepository",
    "read_table",
    "write_table",
    "read_parquet",
    "run_rank_backtest",
    "write_parquet",
    "advanceDateByCalendar",
    "bizDatesList",
    "makeSchedule",
    "LAST",
    "SHIFT",
    "MA",
    "CSRank",
    "CSQuantiles",
]
