"""Phillips–Perron Z-tau unit-root test with an intercept."""

import math

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp


def phillips_perron(values):
    """Return Z-tau, MacKinnon p-value and Newey–West bandwidth.

    The auxiliary regression is y[t] = rho*y[t-1] + intercept + error.
    The Bartlett long-run variance uses the conventional automatic bandwidth.
    """
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) < 10 or not np.isfinite(y).all():
        raise ValueError("PP requires a finite one-dimensional series of length >= 10.")
    if np.ptp(y) == 0:
        raise ValueError("PP cannot be computed for a constant series.")
    bandwidth = math.ceil(12 * (len(y) / 100) ** 0.25)
    x = sm.add_constant(y[:-1], prepend=False)
    fit = sm.OLS(y[1:], x).fit()
    errors = np.asarray(fit.resid)
    n = len(errors)
    if bandwidth >= n:
        raise ValueError("Series is too short for the selected bandwidth.")

    gamma0 = np.dot(errors, errors) / n
    long_run_variance = gamma0
    for lag in range(1, bandwidth + 1):
        covariance = np.dot(errors[lag:], errors[:-lag]) / n
        long_run_variance += 2 * (1 - lag / (bandwidth + 1)) * covariance
    residual_variance = np.dot(errors, errors) / fit.df_resid
    standard_error = fit.bse[0]
    if min(gamma0, long_run_variance, residual_variance, standard_error) <= 0:
        raise ValueError("PP cannot be computed from a constant or degenerate series.")

    sigma = math.sqrt(residual_variance)
    long_run_std = math.sqrt(long_run_variance)
    tau = (fit.params[0] - 1) / standard_error
    statistic = math.sqrt(gamma0 / long_run_variance) * tau
    statistic -= 0.5 * (long_run_variance - gamma0) * n * standard_error / (
        long_run_std * sigma
    )
    return {
        "statistic": statistic,
        "pvalue": mackinnonp(statistic, regression="c"),
        "bandwidth": bandwidth,
        "critical_values": mackinnoncrit(N=1, regression="c", nobs=n),
    }
