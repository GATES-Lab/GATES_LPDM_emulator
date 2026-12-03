"""Error statistics of predicted background mole fractions (bias, RMSE, spread, by season)."""

import numpy as np
import pandas as pd

# the seasons of Table 1 of the GATES-Background paper
SEASONS = {"JFM": (1, 2, 3), "AMJ": (4, 5, 6), "JAS": (7, 8, 9), "OND": (10, 11, 12)}


def error_statistics(pred, true):
    """Statistics of ``pred - true`` in the units of the inputs.

    Returns:
        dict: ``n``; ``bias`` (mean error); ``rmse``; ``sigma`` (standard deviation of the error,
        so ``rmse**2 = bias**2 + sigma**2``); ``mae``; ``r2`` (1 - SSE / SST, NaN when the truth is
        constant); ``true_mean`` and ``true_sd``. All NaN (``n`` = 0) for empty inputs.
    """
    pred = np.asarray(pred, dtype=np.float64).ravel()
    true = np.asarray(true, dtype=np.float64).ravel()
    if pred.shape != true.shape:
        raise ValueError(f"pred and true differ in size: {pred.shape} and {true.shape}")
    if len(true) == 0:
        return {"n": 0, **{k: float("nan") for k in ("bias", "rmse", "sigma", "mae", "r2", "true_mean", "true_sd")}}
    if not (np.isfinite(pred).all() and np.isfinite(true).all()):
        raise ValueError("pred or true contains NaN or infinite values")
    err = pred - true
    sst = float(np.sum((true - true.mean()) ** 2))
    return {
        "n": int(len(true)),
        "bias": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "sigma": float(err.std()),
        "mae": float(np.abs(err).mean()),
        "r2": float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
        "true_mean": float(true.mean()),
        "true_sd": float(true.std()),
    }


def seasonal_statistics(times, pred, true):
    """:func:`error_statistics` over all samples (``"annual"``) and for each of :data:`SEASONS`."""
    months = pd.DatetimeIndex(np.asarray(times)).month.values
    pred, true = np.asarray(pred), np.asarray(true)
    if not (len(months) == len(pred) == len(true)):
        raise ValueError(f"times, pred and true differ in length: {len(months)}, {len(pred)}, {len(true)}")
    out = {"annual": error_statistics(pred, true)}
    for name, season_months in SEASONS.items():
        keep = np.isin(months, season_months)
        out[name] = error_statistics(pred[keep], true[keep])
    return out
