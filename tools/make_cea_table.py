"""Builds core/data/cea_lox_ipa.json, the LOX / isopropanol CEA table the Hotfire analysis uses.

The app runs on Python 3.14, which rocketcea has no wheels for, so the table is made once here and shipped.
Run it with a Python that has rocketcea (3.12 works):

    py -3.12 -m venv cea312
    cea312\\Scripts\\python -m pip install rocketcea numpy scipy
    cea312\\Scripts\\python tools\\make_cea_table.py

The table is shifting-equilibrium CEA (rocketcea defaults) for the Flamingo engines: expansion ratio 5 and
contraction ratio (3.5 / 1.314)^2 (finite-area combustor), over chamber pressure x mixture ratio. It
stores c*, vacuum C_F, vacuum Isp, chamber temperature and throat gamma. C_F at an ambient pressure is
C_F,vac - eps * p_amb / p_c (checked against CEA below). Change the geometry here if an engine changes.
"""

import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

with contextlib.redirect_stdout(io.StringIO()):
    from rocketcea.cea_obj_w_units import CEA_Obj  # pyright: ignore[reportMissingImports]  (run with a Python that has rocketcea)

G0 = 9.80665
PA_PER_PSI = 6894.757293168
OUT = Path(__file__).resolve().parents[1] / "core" / "data" / "cea_lox_ipa.json"

OX, FUEL = "LOX", "Isopropanol"
EPS = 5.0
CR = (3.5 / 1.314) ** 2
PC = np.round(np.arange(0.2e6, 4.6e6 + 1, 0.1e6))      # [Pa abs], about 29 to 667 psia
MR = np.round(np.arange(0.5, 2.5 + 1e-9, 0.05), 4)


def cea():
    return CEA_Obj(oxName=OX, fuelName=FUEL, fac_CR=CR, isp_units="sec", cstar_units="m/sec", pressure_units="Pa",
                   temperature_units="K", sonic_velocity_units="m/sec", enthalpy_units="kJ/kg", density_units="kg/m^3",
                   specific_heat_units="kJ/kg-K")


def point(c, pc, mr):
    isp_vac, cstar, t_comb, _, gamma = c.get_IvacCstrTc_ThtMwGam(Pc=pc, MR=mr, eps=EPS)
    return {"cstar": cstar, "cf_vac": isp_vac * G0 / cstar, "isp_vac": isp_vac, "t_comb": t_comb, "gamma_t": gamma,
            "pc_over_pe": c.get_PcOvPe(Pc=pc, MR=mr, eps=EPS)}


def main():
    c = cea()
    keys = ["cstar", "cf_vac", "isp_vac", "t_comb", "gamma_t", "pc_over_pe"]
    tables = {k: np.empty((len(PC), len(MR))) for k in keys}
    for i, pc in enumerate(PC):
        for j, mr in enumerate(MR):
            for k, v in point(c, pc, mr).items():
                tables[k][i, j] = v
        print(f"\r{i + 1}/{len(PC)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    # Check the interpolation and the ambient C_F formula against CEA between the grid points, over the range
    # the app trusts. Below MR ~0.85 condensed carbon puts kinks in CEA's curves, so the app warns there.
    # get_PambCf returns (C_F optimally expanded, C_F of this nozzle at p_amb, mode): the second one is compared.
    splines = {k: RectBivariateSpline(PC, MR, tables[k]) for k in keys}
    rng = np.random.default_rng(0)
    worst = {k: 0.0 for k in keys}
    worst_cf = 0.0
    for pc, mr in zip(rng.uniform(1.0e6, 4.5e6, 300), rng.uniform(0.9, 2.4, 300)):
        exact = point(c, pc, mr)
        for k in keys:
            worst[k] = max(worst[k], abs(splines[k](pc, mr)[0, 0] / exact[k] - 1))
        p_amb = 101325.0
        _, cf_amb, mode = c.get_PambCf(Pamb=p_amb, Pc=pc, MR=mr, eps=EPS)
        if mode.startswith("Separated"):
            continue
        worst_cf = max(worst_cf, abs((exact["cf_vac"] - EPS * p_amb / pc) / cf_amb - 1))
    print("largest interpolation error:", {k: f"{v:.1e}" for k, v in worst.items()})
    print(f"largest error of C_F,vac - eps p_amb / p_c against CEA's ambient C_F: {worst_cf:.1e}")
    assert max(worst.values()) < 1e-3 and worst_cf < 1e-3

    OUT.parent.mkdir(exist_ok=True)
    data = {
        "about": "LOX / isopropanol shifting-equilibrium CEA (rocketcea), made by tools/make_cea_table.py. "
                 "C_F at ambient = cf_vac - expansion_ratio * p_amb / p_c (no flow separation).",
        "made": date.today().isoformat(),
        "oxidizer": OX, "fuel": FUEL, "expansion_ratio": EPS, "contraction_ratio": CR,
        "pc_pa": PC.tolist(), "mr": MR.tolist(),
        "trusted_mr": [0.85, 2.5],
        "units": {"cstar": "m/s", "cf_vac": "-", "isp_vac": "s", "t_comb": "K", "gamma_t": "-", "pc_over_pe": "-"},
        **{k: np.round(tables[k], 6).tolist() for k in keys},
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print("wrote", OUT, f"({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
