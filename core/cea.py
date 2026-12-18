"""LOX / isopropanol CEA performance from the table in core/data/cea_lox_ipa.json.

The table (shifting equilibrium, made with rocketcea by tools/make_cea_table.py) is over chamber pressure
and mixture ratio for one nozzle: expansion ratio 5, contraction ratio (3.5 / 1.314)^2. It is read with
bicubic splines, which are within 0.1 % of CEA inside the table.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

TABLE = Path(__file__).resolve().parent / "data" / "cea_lox_ipa.json"
SEPARATION_RATIO = 0.4  # nozzle flow may separate when the exit pressure is below this x ambient (Summerfield)


class Cea:
    def __init__(self, path=TABLE):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.pc = np.array(data["pc_pa"])
        self.mr = np.array(data["mr"])
        self.expansion_ratio = data["expansion_ratio"]
        self.contraction_ratio = data["contraction_ratio"]
        self.trusted_mr = tuple(data["trusted_mr"])
        self.about = data["about"]
        self._splines = {k: RectBivariateSpline(self.pc, self.mr, np.array(data[k]))
                         for k in ("cstar", "cf_vac", "isp_vac", "t_comb", "gamma_t", "pc_over_pe")}

    def _get(self, key, pc, mr):
        return self._splines[key].ev(pc, mr)

    def check(self, pc, mr):
        """Problems with looking up (pc [Pa abs], mr): a list of strings, empty if none"""
        problems = []
        if not self.pc[0] <= pc <= self.pc[-1]:
            problems.append(f"chamber pressure {pc / 6894.757:.0f} psia is outside the CEA table "
                            f"({self.pc[0] / 6894.757:.0f}-{self.pc[-1] / 6894.757:.0f} psia)")
        if not self.trusted_mr[0] <= mr <= self.trusted_mr[1]:
            problems.append(f"O/F {mr:.3f} is outside {self.trusted_mr[0]}-{self.trusted_mr[1]}, where the CEA table is trusted")
        return problems

    def cstar(self, pc, mr):
        """Ideal c* [m/s]"""
        return float(self._get("cstar", pc, mr))

    def cf(self, pc, mr, p_amb):
        """Ideal thrust coefficient of the table's nozzle at ambient pressure p_amb [Pa]"""
        return float(self._get("cf_vac", pc, mr) - self.expansion_ratio * p_amb / pc)

    def exit_pressure(self, pc, mr):
        """[Pa]"""
        return float(pc / self._get("pc_over_pe", pc, mr))

    def t_comb(self, pc, mr):
        """[K]"""
        return float(self._get("t_comb", pc, mr))

    def may_separate(self, pc, mr, p_amb):
        return self.exit_pressure(pc, mr) < SEPARATION_RATIO * p_amb


@cache
def table():
    return Cea()
