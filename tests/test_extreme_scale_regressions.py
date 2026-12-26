"""Regression tests for extreme-scale targets in `jasp_machine_learning`."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_machine_learning as jml


def test_rf_and_regularized_regression_wide_target_no_overflow_warnings(tmp_path: Path) -> None:
    """`mlRegressionRandomForest` and `mlRegressionRegularized` must handle ~1e99 targets cleanly."""
    rng = np.random.default_rng(19)
    n = 80
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y_wide = (2.0 * x1 - x2 + rng.normal(0.0, 0.5, size=n)) * 5e99
    ds = jt.make_dataset(pl.DataFrame({"y_wide": y_wide, "x1": x1, "x2": x2}), tmp_path / "ml_ext.arrow")

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", RuntimeWarning)
        out_rf = jt.run_analysis(
            jml.MODULE.analyses["mlRegressionRandomForest"],
            ds,
            {
                "target": "y_wide",
                "predictors": ["x1", "x2"],
                "model_optimization": "manual",
                "no_of_trees": 10,
                "set_seed": True,
                "seed": 1,
            },
        )
        out_reg = jt.run_analysis(
            jml.MODULE.analyses["mlRegressionRegularized"],
            ds,
            {
                "target": "y_wide",
                "predictors": ["x1", "x2"],
                "model_optimization": "opt1SE",
                "set_seed": True,
                "seed": 1,
            },
        )
    rt_warns = [w for w in ws if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns[:3]]}"
    jt.assert_valid_document(out_rf.document)
    jt.assert_valid_document(out_reg.document)
