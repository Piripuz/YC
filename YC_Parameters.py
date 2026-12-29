import numpy as np
import pandas as pd
import scipy.optimize as sco
from PyCurve.svensson_nelson_siegel import NelsonSiegelAugmented


def days_input():
    # How far back from the last trade to pull data (days).
    return 360


def long_curve_days_input():
    return 15 * 365


def trade_date_input():
    # How far back from the last trade date to place the bond date (days).
    return 10

#Weighted Rate
def aggregate(g):
    # Notes:
    # A trade with a larger quantity contributes more than a small trade.
    # Invalid quantities and rates are ignored. If no positive weight remains,
    # the calculation stops instead of inventing a yield.
    rates = pd.to_numeric(g["rate"], errors="coerce")
    weights = pd.to_numeric(g["notional"], errors="coerce")
    valid = rates.notna() & weights.notna() & (weights >= 0)
    rates = rates[valid]
    weights = weights[valid]
    if rates.empty or weights.sum() <= 0:
        raise ValueError("Cannot calculate weighted rate with empty or zero weights.")
    return np.average(rates, weights=weights)


def aggregate_group(g):
    return pd.Series(
        {
            "weighted_rate": aggregate(g),
            "notional": g["notional"].sum(),
        }
    )


#Age of transaction in days
def age_factor(age, a=0.2):
    return 100 * np.exp(-a * age / 100)

#Age Weight 
def age_weighting(g, a=0.2):
    # Notes:
    # The age factor gradually reduces the influence of older trade dates.
    # This prevents a stale observation from having the same influence as a
    # recent observation when both refer to the same maturity.
    rates = pd.to_numeric(g["weighted_rate"], errors="coerce")
    notional = pd.to_numeric(g["notional"], errors="coerce")
    days_passed = pd.to_numeric(g["days_passed"], errors="coerce")
    weights = age_factor(days_passed, a) * notional
    valid = rates.notna() & weights.notna() & (weights >= 0)
    rates = rates[valid]
    weights = weights[valid]
    if rates.empty or weights.sum() <= 0:
        raise ValueError("Cannot calculate age-weighted rate with empty or zero weights.")
    return np.average(rates, weights=weights)

def NSS_variables():
    return NelsonSiegelAugmented(0.01,0.01,0.01,0.01,1.0,1.0)

#Scipy External Library Fix
def calibrate_safe(self, curve) -> sco.OptimizeResult:
    # Notes:
    # The optimizer searches for six model parameters within safe bounds.
    # The returned object records success, final error, and an explanation.
    self._is_valid_curve(curve)
    x0 = np.array([1, 0, 0, 0, 1, 1])
    boundaries = ((1e-6, np.inf), (-30, 30), (-30, 30), (-30, 30), (1e-6, 30), (1e-6, 30))
    calibration_result = sco.minimize(self._calibration_func, x0, method='L-BFGS-B', args=curve, bounds=boundaries)
    for attr, value in zip(self.attr_list, calibration_result.x):
        self.set_attr(attr, value)
    return calibration_result


def nss_fit_statistics(model, curve, optimization_result):
    # Notes:
    # Residual standard error and RMSE measure typical model error; smaller
    # values generally mean the model is closer to observed yields.
    # R-squared measures the proportion of observed variation explained by the
    # model. Optimizer fields indicate whether calibration completed normally.
    observed = np.asarray(curve.get_rate, dtype=float)
    fitted = np.asarray(model.d_rate(np.asarray(curve.get_time, dtype=float)), dtype=float)
    valid = np.isfinite(observed) & np.isfinite(fitted)
    observed = observed[valid]
    fitted = fitted[valid]

    if observed.size == 0:
        raise ValueError("NSS diagnostics require finite observed and fitted rates.")

    residuals = observed - fitted
    sse = float(np.sum(residuals**2))
    mean_observed = float(np.mean(observed))
    total_sum_squares = float(np.sum((observed - mean_observed) ** 2))
    r_squared = (
        float(1 - sse / total_sum_squares)
        if total_sum_squares > 0
        else float("nan")
    )
    parameter_count = len(getattr(optimization_result, "x", []))
    degrees_of_freedom = observed.size - parameter_count
    residual_standard_error = (
        float(np.sqrt(sse / degrees_of_freedom))
        if degrees_of_freedom > 0
        else float("nan")
    )

    return {
        "Observations": int(observed.size),
        "Parameters": int(parameter_count),
        "Residual standard error": residual_standard_error,
        "RMSE": float(np.sqrt(np.mean(residuals**2))),
        "R-squared": r_squared,
        "SSE": sse,
        "Optimization objective": float(getattr(optimization_result, "fun", np.nan)),
        "Optimization successful": bool(getattr(optimization_result, "success", False)),
        "Optimization status": int(getattr(optimization_result, "status", -1)),
        "Optimization message": str(getattr(optimization_result, "message", "")),
    }
