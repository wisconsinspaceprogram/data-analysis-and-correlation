"""Fits the system model's cold flow calibration (core/coldflow_model.Calibration) to cold flow logs.

    python tools/fit_cold_flow.py data/cold_flow/10-24-26 --water-tests 7-11
    python tools/fit_cold_flow.py data/cold_flow/10-24-26 --droop-tests Test08 Test09 Test10 Test11
    python tools/fit_cold_flow.py data/cold_flow/10-24-26 --steady-only

1. Steady (straight from the measurements, no model runs): over every steady flow above 0.9 kg/s with the manifold
   above 20 psig, the injector Cd scale (measured CdA / the model's), and the K the model is missing upstream
   (tank -> venturi inlet) and downstream (venturi inlet -> manifold), weighted by flow squared.
2. Press side: the regulator droop (psi per L/s of N2 out of the regulator) shared by all the tests, and each test's
   LOX and IPA water fill, by least squares of model runs against the tank, venturi inlet and manifold pressures
   from 3 s before each test's first flow to 10 s after it. Runs the tests in parallel; takes several minutes.

Prints the numbers for CALIBRATED in core/analyses/cold_flow.py, and each test's fills.
"""

import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import coldflow_model as cm  # noqa: E402
from core import dataset  # noqa: E402
from core.analyses.base import parse_values  # noqa: E402
from core.analyses.cold_flow import CALIBRATED, ColdFlow, parse_test_numbers  # noqa: E402

ANALYSIS = ColdFlow()


def measure(path):
    data = dataset.load(path)
    params = ANALYSIS.params(data)
    values = parse_values(params, {p.key: p.default for p in params})
    m = ANALYSIS.measure(data, values)
    return m, values, ANALYSIS.flow_table(m, values)


def steady_fit(files):
    nominal = cm.nominal_losses()
    by_leg = {"LOX": [], "IPA": []}
    for f in files:
        m, values, rows = measure(f)
        for r in rows:
            if r["blowdown"] or r["mdot"] < 0.9 or r["manifold"] < 20:
                continue
            n = nominal[r["leg"].lower()]
            by_leg[r["leg"]].append(dict(test=f.name[:6], t=r["t0"], mdot=r["mdot"], cd=r["cda"] / n["cda"],
                                         k_up=r["k_up"] - n["k_up"](r["mdot"]), k_down=r["k_down"] - n["k_down"](r["mdot"])))
    out = {}
    for leg, rows in by_leg.items():
        p = leg.lower()
        print(f"\n{leg} steady flows (extra K = measured - the model's own):")
        for r in rows:
            print(f"  {r['test']} {r['t']:7.2f} s  {r['mdot']:.3f} kg/s  Cd x {r['cd']:.3f}  extra K up {r['k_up']:+.2f}  down {r['k_down']:+.2f}")
        w = np.array([r["mdot"] ** 2 for r in rows])
        for key, name in (("cd", f"{p}_injector_cd"), ("k_up", f"{p}_k_up"), ("k_down", f"{p}_k_down")):
            vals = np.array([r[key] for r in rows])
            ok = np.isfinite(vals)
            out[name] = round(float(np.average(vals[ok], weights=w[ok])), 3 if key == "cd" else 2)
    return out


# ---------------------------------------------------------------- press side
_PREPARED = {}


def _prepare(path):
    m, values, _ = measure(path)
    t, flows = m["t"], m["flows"]
    t0 = flows[0][1]
    t1 = max(f[2] for f in flows if f[1] < t0 + 1.0)
    ws, we = t0 - 3.0, min(t1 + 10.0, m["t_end"])
    events = [(ws, "open", "LOX press"), (ws, "open", "IPA press")] + [e for e in m["events"] if ws < e[0] < we and "main" in e[2]]
    return m, events, ws, we


def residual(args):
    path, steady, droop, lox_fill, ipa_fill = args
    if path not in _PREPARED:
        _PREPARED[path] = _prepare(path)
    m, events, ws, we = _PREPARED[path]
    t, g, tank = m["t"], m["g"], m["tank"]
    i0 = int(np.searchsorted(t, ws))
    setup = cm.ColdFlowSetup(events=events, t_start=ws, t_end=we, setpoint_psig=float(np.mean(tank["LOX"][(t > ws) & (t < ws + 2.5)])),
                             bottle_psig=2000.0, lox_fill=lox_fill, ipa_fill=ipa_fill, lox_tank_psig=float(tank["LOX"][i0]),
                             ipa_tank_psig=float(tank["IPA"][i0]), calibration=cm.Calibration(**steady, regulator_droop=droop))
    pred = cm.predict(setup)
    w = (t >= ws + 0.5) & (t <= we)
    for e in events:
        if "main" in e[2]:
            w &= np.abs(t - e[0]) > 0.25        # the model's valves move instantly
    return np.concatenate([np.interp(t[w], pred.t, pred.channels[name]) - g[key][w] for key, name in
                           (("lox_tank", "LOX tank"), ("lox_inlet", "LOX venturi inlet"), ("ipa_inlet", "IPA venturi inlet"),
                            ("lox_manifold", "LOX manifold"), ("ipa_manifold", "IPA manifold"))])


def droop_fit(files, steady, x0_droop=67.0):
    from scipy.optimize import least_squares
    names = [str(f) for f in files]
    with Pool(min(len(names), 8)) as pool:
        def res(x):
            parts = pool.map(residual, [(n, steady, x[0], x[1 + 2 * i], x[2 + 2 * i]) for i, n in enumerate(names)])
            return np.concatenate(parts)
        x0 = [x0_droop] + [0.75, 0.6] * len(names)
        lo, hi = [5.0] + [0.2, 0.05] * len(names), [500.0] + [0.97, 0.97] * len(names)
        r = least_squares(res, x0, bounds=(lo, hi), x_scale=[20.0] + [0.1] * 2 * len(names), diff_step=0.02, max_nfev=60)
        parts = pool.map(residual, [(n, steady, r.x[0], r.x[1 + 2 * i], r.x[2 + 2 * i]) for i, n in enumerate(names)])
    cov = np.linalg.pinv(r.jac.T @ r.jac) * np.mean(r.fun ** 2)
    print(f"\nRegulator droop {r.x[0]:.1f} +- {np.sqrt(cov[0, 0]):.1f} psi per L/s, rms {np.sqrt(np.mean(r.fun ** 2)):.2f} psi")
    for i, (n, part) in enumerate(zip(files, parts)):
        print(f"  {n.name[:6]}: LOX fill {r.x[1 + 2 * i] * 100:.0f} %, IPA fill {r.x[2 + 2 * i] * 100:.0f} %, rms {np.sqrt(np.mean(part ** 2)):.2f} psi")
    return round(float(r.x[0]), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--droop-tests", nargs="*", help="test name prefixes for the press-side fit (default: all with a flow)")
    ap.add_argument("--steady-only", action="store_true")
    ap.add_argument("--water-tests", default="", help="tests that flowed water, like 7-11 (leak checks and N2 flows "
                                                       "look like flows too). Default: every file")
    a = ap.parse_args()
    files = sorted(a.folder.glob("*_DAQ_T7_Pro.csv")) or sorted(a.folder.glob("*.csv"))
    wanted = parse_test_numbers(a.water_tests)
    if wanted is not None:
        files = [f for f in files if (n := re.match(r"\D*(\d+)", f.name)) and int(n[1]) in wanted]
    steady = steady_fit(files)
    print("\nSteady:", steady)
    if a.steady_only:
        return
    picked = [f for f in files if not a.droop_tests or any(f.name.startswith(p) for p in a.droop_tests)]
    picked = [f for f in picked if measure(f)[0]["flows"]]
    droop = droop_fit(picked, steady, CALIBRATED.get("regulator_droop", 67.0))
    print("\nCALIBRATED =", {**steady, "regulator_droop": droop})


if __name__ == "__main__":
    main()
