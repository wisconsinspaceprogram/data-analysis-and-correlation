"""Least squares fit of T(t) = T0 + C * (1 - exp(-a * t)).

For a fixed a the model is linear in T0 and C, so those two have a closed-form best value (linear least
squares) and only a is searched for: first on a log-spaced grid over a wide range, then refined with a
bounded 1-D minimization around the best grid point. That finds the global best fit without a starting guess
and without taking logs of the data (which would need C to be known first, and weighs the points wrongly).
The standard errors come from the Jacobian at the best fit.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

GRID_POINTS = 400
GRID_DECADES = 3  # a * (fit window length) from 10^-3 to 10^3


@dataclass
class ExpFit:
    T0: float
    C: float
    a: float
    se_T0: float  # standard errors, nan when not available. se_T0 is 0 when T0 was given.
    se_C: float
    se_a: float
    r2: float
    rmse: float
    n: int
    T0_fitted: bool
    warning: str = ""

    @property
    def tau(self):
        """Time constant 1/a [s], the time to reach 63% of the rise"""
        return 1.0 / self.a

    @property
    def T_inf(self):
        """The temperature it levels off at, T0 + C"""
        return self.T0 + self.C

    def __call__(self, t):
        return self.T0 + self.C * -np.expm1(-self.a * np.asarray(t, dtype=float))


def _linear_part(t, y, a, T0):
    """Best (T0, C) for this a, and the sum of squared residuals"""
    g = -np.expm1(-a * t)
    if T0 is not None:
        r = y - T0
        gg = g @ g
        C = (g @ r) / gg if gg > 0 else 0.0
        resid = r - C * g
        return T0, C, resid @ resid
    n = len(t)
    sg, sgg, sy, sgy = g.sum(), g @ g, y.sum(), g @ y
    det = n * sgg - sg * sg
    if det <= 1e-12 * max(1.0, n * sgg):
        return float(np.mean(y)), 0.0, float(((y - np.mean(y)) ** 2).sum())
    C = (n * sgy - sg * sy) / det
    T0_fit = (sy - C * sg) / n
    resid = y - T0_fit - C * g
    return T0_fit, C, resid @ resid


def fit_exponential_rise(t, y, T0=None):
    """Fit T0 + C (1 - exp(-a t)) to the points (t, y). t is in seconds from the start of the rise.

    T0=None fits T0 too, otherwise T0 is held at the given value. Points that aren't finite are left out."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    params = 2 if T0 is not None else 3
    if len(t) < params + 1:
        raise ValueError(f"need at least {params + 1} points to fit, there are {len(t)}")
    span = t.max() - min(0.0, t.min())
    if span <= 0:
        raise ValueError("the points all have the same time")

    grid = np.logspace(-GRID_DECADES, GRID_DECADES, GRID_POINTS) / span
    sse = np.array([_linear_part(t, y, a, T0)[2] for a in grid])
    best = int(np.argmin(sse))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, len(grid) - 1)]
    found: Any = minimize_scalar(lambda la: _linear_part(t, y, np.exp(la), T0)[2], bounds=(np.log(low), np.log(high)),
                            method="bounded", options={"xatol": 1e-10})
    a = float(np.exp(found.x)) if found.success and found.fun <= sse[best] else float(grid[best])
    T0_fit, C, sse_best = _linear_part(t, y, a, T0)

    warning = ""
    if best == 0:
        warning = ("The time constant is much longer than the fit window, so the curve is nearly a straight line. "
                   "Only the starting slope C*a means much, C and a on their own don't.")
    elif best == len(grid) - 1:
        warning = "The time constant is much shorter than the time between samples, so the rise looks like a step."

    n = len(t)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - sse_best / sst if sst > 0 else float("nan")
    rmse = float(np.sqrt(sse_best / n))

    # Standard errors from the Jacobian: d/dT0 = 1, d/dC = g, d/da = C t exp(-a t)
    se = [np.nan] * 3
    dof = n - params
    if dof > 0:
        g = -np.expm1(-a * t)
        columns = ([np.ones(n)] if T0 is None else []) + [g, C * t * np.exp(-a * t)]
        J = np.column_stack(columns)
        try:
            cov = np.linalg.inv(J.T @ J) * (sse_best / dof)
            errors = np.sqrt(np.clip(np.diag(cov), 0, None))
            se = list(errors) if T0 is None else [0.0] + list(errors)
        except np.linalg.LinAlgError:
            pass
    return ExpFit(float(T0_fit), float(C), a, float(se[0]), float(se[1]), float(se[2]), float(r2), rmse, n, T0 is None, warning)
