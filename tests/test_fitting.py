import numpy as np
import pytest

from core.fitting import fit_exponential_rise


def model(t, T0, C, a):
    return T0 + C * (1 - np.exp(-a * t))


@pytest.mark.parametrize("T0, C, a", [(20.0, 300.0, 0.8), (25.0, -40.0, 0.2), (15.0, 600.0, 5.0), (0.0, 10.0, 0.05)])
def test_exact_data_gives_the_constants_back(T0, C, a):
    t = np.linspace(0, 8, 300)
    fit = fit_exponential_rise(t, model(t, T0, C, a))
    assert fit.T0 == pytest.approx(T0, abs=1e-6)
    assert fit.C == pytest.approx(C, rel=1e-6)
    assert fit.a == pytest.approx(a, rel=1e-6)
    assert fit.tau == pytest.approx(1 / a, rel=1e-6)
    assert fit.T_inf == pytest.approx(T0 + C, rel=1e-6)
    assert fit.r2 == pytest.approx(1.0, abs=1e-9)


def test_held_T0():
    t = np.linspace(0, 5, 200)
    fit = fit_exponential_rise(t, model(t, 21.5, 150.0, 1.3), T0=21.5)
    assert not fit.T0_fitted and fit.T0 == 21.5 and fit.se_T0 == 0
    assert fit.C == pytest.approx(150.0, rel=1e-6)
    assert fit.a == pytest.approx(1.3, rel=1e-6)


def test_noisy_data_and_standard_errors():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 7.4, 372)  # like a 7.4 s burn at 50 Hz
    estimates = []
    for _ in range(200):
        y = model(t, 20.0, 250.0, 0.6) + rng.normal(0, 2.0, len(t))
        fit = fit_exponential_rise(t, y)
        estimates.append((fit.C, fit.a, fit.se_C, fit.se_a))
    C, a, se_C, se_a = np.array(estimates).T
    assert np.mean(C) == pytest.approx(250, rel=0.01)
    assert np.mean(a) == pytest.approx(0.6, rel=0.01)
    # The standard errors match the scatter of the estimates
    assert np.mean(se_C) == pytest.approx(np.std(C), rel=0.2)
    assert np.mean(se_a) == pytest.approx(np.std(a), rel=0.2)


def test_nan_points_are_left_out():
    t = np.linspace(0, 5, 100)
    y = model(t, 20, 100, 1)
    y[::7] = np.nan
    fit = fit_exponential_rise(t, y)
    assert fit.n == 100 - len(y[::7])
    assert fit.C == pytest.approx(100, rel=1e-6)


def test_a_straight_line_says_so():
    t = np.linspace(0, 5, 100)
    fit = fit_exponential_rise(t, 20 + 3 * t)  # the time constant is far longer than the window
    assert "straight line" in fit.warning
    assert fit.C * fit.a == pytest.approx(3, rel=0.01)  # the starting slope is still right


def test_too_few_points():
    with pytest.raises(ValueError):
        fit_exponential_rise([0, 1, 2], [1, 2, 3])


def test_speed():
    import time

    t = np.linspace(0, 10, 5000)
    y = model(t, 20, 300, 0.5) + np.random.default_rng(0).normal(0, 1, len(t))
    start = time.perf_counter()
    fit_exponential_rise(t, y)
    assert time.perf_counter() - start < 1.0
