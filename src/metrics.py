"""Forecast error metrics, written from scratch with NumPy.

All functions take two array-likes of the same length:
    y_true: what actually happened
    y_pred: what we forecast
"""
import numpy as np


def _as_arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return y_true, y_pred


def mae(y_true, y_pred):
    """Mean absolute error: on average, how many units the forecast misses by."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    """Root mean squared error: like MAE, but big misses count extra (they are squared)."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def bias(y_true, y_pred):
    """Mean error (forecast - actual). Positive = forecasts too high on average, negative = too low."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return np.mean(y_pred - y_true)


def mape(y_true, y_pred):
    """Mean absolute percentage error. Included only to show why it breaks when actual sales are 0."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100


def score(y_true, y_pred):
    """All the metrics we report, as a dict."""
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "bias": bias(y_true, y_pred)}
