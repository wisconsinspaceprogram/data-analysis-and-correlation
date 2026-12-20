"""Venturi water flow: discharge coefficient against Reynolds number. From 'legacy/Venturi Water Flow Analysis.ipynb'.

One run is one venturi (one folder of logs). Points can be kept on the Cd-Re plot to compare venturis, like
the notebook's plot of the LOX and IPA venturis together.
"""

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Param, Plot, Result, Series, Test, number, window
from core.dataset import find_channel
from core.log_reader import thin

PA_PER_PSI = 6894.75729
M_PER_IN = 0.0254

# The notebook's measured mass flows: m = 5 / t_eff x [catch weights], t_eff = 5 + pi 0.4 / 2 s
T_EFF = 5 + (np.pi * 0.40 * 1) / 2
LOX_FLOWS = 5 / T_EFF * np.array([1.09, 1.11, 1.22, 1.26, 1.34, 1.46])
IPA_FLOWS = 5 / T_EFF * np.array([1.15, 1.24])


def flows_text(flows):
    return ", ".join(f"{v:.6f}" for v in flows)


def split_venturi_tests(time, p_inlet, p_throat, p_outlet, min_start_pressure=180.0, knockdown_factor=0.4, min_duration=2.0,
                        max_duration=30.0, critical_pressure=60.0, min_delta_p=5.0, throat_jump_factor=2.0, padding=100):
    """[dict(core=(start, end), padded=(start, end), peak)], same as the notebook's split_tests.

    Once the inlet has been above min_start_pressure, a flow starts when the inlet drops below
    (1 - knockdown_factor) x its peak, and ends when the throat pressure rises to throat_jump_factor x its
    lowest value during the flow (or after max_duration, or at the end of the data). It is kept if the padded
    duration is between min_duration and max_duration, the inlet never dropped below critical_pressure, the
    mean pressures are in the order inlet > outlet > throat, and inlet - throat is at least min_delta_p."""
    t = np.asarray(time, dtype=float)
    pin_all = np.asarray(p_inlet, dtype=float)
    pth_all = np.asarray(p_throat, dtype=float)
    pout_all = np.asarray(p_outlet, dtype=float)
    pin_list, pth_list = pin_all.tolist(), pth_all.tolist()
    n = len(pin_list)
    tests = []
    in_test = False
    peak = None
    core_start, throat_min, min_pressure = 0, 0.0, 0.0     # set when a flow starts
    for i in range(n):
        pin, pth = pin_list[i], pth_list[i]
        if peak is None:
            if pin >= min_start_pressure:
                peak = pin
            continue
        if not in_test and pin > peak:
            peak = pin
        drop_threshold = peak * (1 - knockdown_factor)
        if not in_test and pin < drop_threshold:
            in_test = True
            core_start = i
            throat_min = pth
            min_pressure = pin
        elif in_test:
            min_pressure = min(min_pressure, pin)
            throat_min = min(throat_min, pth)
            elapsed = t[i] - t[core_start]
            if pth >= throat_jump_factor * throat_min or elapsed > max_duration or i == n - 1:
                core_end = i
                start_idx = max(0, core_start - padding)
                end_idx = min(n - 1, core_end + padding)
                duration = t[end_idx] - t[start_idx]
                core = slice(core_start, core_end + 1)
                inlet, throat, outlet = np.mean(pin_all[core]), np.mean(pth_all[core]), np.mean(pout_all[core])
                if (min_duration <= duration <= max_duration and min_pressure >= critical_pressure
                        and inlet > outlet > throat and inlet - throat >= min_delta_p):
                    tests.append({"core": (core_start, core_end), "padded": (start_idx, end_idx), "peak": peak})
                in_test = False
                peak = None
    return tests


def cd_and_re(p_inlet, p_throat, core, mass_flow, d_inlet, d_throat, rho, mu, edge_trim):
    """(Cd, Re, inlet [Pa], throat [Pa]) of one flow, from the mean pressures of the core without its first and
    last edge_trim samples. Cd = measured / ideal mass flow, ideal = A1 A2 sqrt(2 rho dP / (A1^2 - A2^2))."""
    a, b = core
    idx = np.arange(a, b + 1)
    if edge_trim and len(idx) > 2 * edge_trim:
        idx = idx[edge_trim:-edge_trim]
    p_in = np.mean(p_inlet[idx]) * PA_PER_PSI
    p_th = np.mean(p_throat[idx]) * PA_PER_PSI
    a_in = np.pi / 4 * d_inlet ** 2
    a_th = np.pi / 4 * d_throat ** 2
    with np.errstate(invalid="ignore"):
        ideal = a_in * a_th * np.sqrt(2 * rho * (p_in - p_th)) / np.sqrt(a_in ** 2 - a_th ** 2)
    cd = mass_flow / ideal
    re = mass_flow / mu * (d_throat / a_th)
    return cd, re, p_in, p_th


class Venturi(Analysis):
    name = "Venturi water flow"
    uses_tests = True
    description = (
        "Finds each water flow through the venturi and computes the discharge coefficient and Reynolds number "
        "from the mean inlet and throat pressures and the measured mass flow of each flow. One run is one "
        "venturi; use 'Keep these points' to compare venturis on the Cd-Re plot."
    )

    def params(self, dataset):
        labels = dataset.labels
        name = dataset.path.parent.name if dataset.path.parent.name.lower().endswith("venturi") else dataset.path.stem
        return [
            Param("inlet", "Inlet pressure", find_channel(labels, "psi", ["inlet"]), "channel", units="psi", group="Channels"),
            Param("throat", "Throat pressure", find_channel(labels, "psi", ["throat"]), "channel", units="psi", group="Channels"),
            Param("outlet", "Outlet pressure", find_channel(labels, "psi", ["outlet"]), "channel", units="psi", group="Channels"),
            Param("zero_samples", "Zero the pressures on the first samples", 10000, "int",
                  help="Subtracts the mean of the first N samples from the three pressures (the notebook did this while combining). 0 = off.",
                  group="Finding flows"),
            Param("min_start_pressure", "Pressurized above [psi]", 180.0, group="Finding flows"),
            Param("knockdown", "Inlet drop to start a flow (fraction of peak)", 0.4, group="Finding flows"),
            Param("min_duration", "Shortest flow [s]", 2.0, group="Finding flows"),
            Param("max_duration", "Longest flow [s]", 30.0, group="Finding flows"),
            Param("critical_pressure", "Lowest inlet pressure allowed [psi]", 60.0, group="Finding flows"),
            Param("min_delta_p", "Smallest inlet - throat [psi]", 5.0, group="Finding flows"),
            Param("throat_jump", "Throat rise that ends a flow (x its lowest)", 2.0, group="Finding flows"),
            Param("padding", "Samples shown around a flow", 100, "int", group="Finding flows"),
            Param("edge_trim", "Samples left out at each end of a flow", 10, "int", group="Cd and Re"),
            Param("flows", "Measured mass flow per flow [kg/s]", flows_text(LOX_FLOWS), "text",
                  help="One per flow found, in order, separated by commas. The default is the notebook's 02-09-26 LOX venturi "
                       f"(5 / t_eff x catch weights); its IPA venturi was {flows_text(IPA_FLOWS)}.", group="Cd and Re", per_file=True),
            Param("d_inlet_in", "Inlet diameter [in]", 0.5, group="Cd and Re"),
            Param("d_throat_in", "Throat diameter [in]", 9 / 32, help="The LOX venturi is 9/32 in (0.28125), the IPA venturi 5/16 in (0.3125)", group="Cd and Re", per_file=True),
            Param("rho", "Water density [kg/m^3]", 998.2, group="Cd and Re"),
            Param("mu", "Water viscosity [Pa s]", 1.002e-3, group="Cd and Re"),
            Param("label", "Name on the Cd-Re plot", name, "text", group="Cd and Re", per_file=True),
        ]

    def _pressures(self, dataset, values):
        out = []
        for key in ("inlet", "throat", "outlet"):
            p = dataset.column(values[key]).astype(float)
            n = values["zero_samples"]
            if n > 0:
                p = p - np.mean(p[:n])
            out.append(p)
        return out

    def find_tests(self, dataset, values):
        t = dataset.t
        pin, pth, pout = self._pressures(dataset, values)
        found = split_venturi_tests(t, pin, pth, pout, values["min_start_pressure"], values["knockdown"], values["min_duration"],
                                    values["max_duration"], values["critical_pressure"], values["min_delta_p"], values["throat_jump"],
                                    values["padding"])
        tests = []
        for n, test in enumerate(found):
            a, b = test["core"]
            tests.append(Test(f"Flow {n + 1}: {t[a]:,.1f} s, {t[b] - t[a]:.2f} s long, inlet peak {test['peak']:,.0f} psi", test))
        return tests

    def run(self, dataset, values, test_index=0):
        from core.analyses.base import parse_floats

        tests = self.tests_for(dataset, values)
        if not tests:
            raise AnalysisError("no flows found, check the channels and the 'Finding flows' inputs")
        t = dataset.t
        pin, pth, pout = self._pressures(dataset, values)
        flows = parse_floats(values["flows"])
        d_in, d_th = values["d_inlet_in"] * M_PER_IN, values["d_throat_in"] * M_PER_IN

        table = [["Flow", "Start [s]", "Length [s]", "Inlet [psi]", "Throat [psi]", "dP [psi]", "Mass flow [kg/s]", "Cd", "Re"]]
        cds, res = [], []
        for n, test in enumerate(tests):
            a, b = test.info["core"]
            if n < len(flows):
                cd, re, p_in, p_th = cd_and_re(pin, pth, (a, b), flows[n], d_in, d_th, values["rho"], values["mu"], values["edge_trim"])
                cds.append(cd)
                res.append(re)
                table.append([str(n + 1), f"{t[a]:,.1f}", f"{t[b] - t[a]:.2f}", f"{p_in / PA_PER_PSI:.2f}", f"{p_th / PA_PER_PSI:.2f}",
                              f"{(p_in - p_th) / PA_PER_PSI:.2f}", f"{flows[n]:.4f}", number(cd), number(re)])
            else:
                table.append([str(n + 1), f"{t[a]:,.1f}", f"{t[b] - t[a]:.2f}", "", "", "", "no mass flow given", "", ""])

        notes = []
        if len(flows) != len(tests):
            notes.append(f"{len(tests)} flows were found and {len(flows)} mass flows were given: Cd and Re are only computed for the first "
                         f"{min(len(flows), len(tests))}. The mass flows have to be in the same order as the flows found.")

        test = tests[test_index].info
        a, b = test["core"]
        shown = window(len(t), *test["padded"])
        trim = values["edge_trim"]
        tt, overview = thin(t, np.column_stack([pin, pth, pout]), t[0], t[-1], 6000)
        plots = [
            Plot(f"{values['label']}: Pressures", "Time (s)", "Pressure (psi)",
                 [Series("inlet", tt, overview[:, 0]), Series("throat", tt, overview[:, 1]), Series("outlet", tt, overview[:, 2]),
                  Series("flows found", np.array([t[x["core"][0]] for x in (s.info for s in tests)]), style="vline", color=(150, 150, 150))]),
            Plot(f"{values['label']}: Flow {test_index + 1}", "Time (s)", "Pressure (psi)",
                 [Series("inlet", t[shown], pin[shown]), Series("throat", t[shown], pth[shown]), Series("outlet", t[shown], pout[shown]),
                  Series("averaged part", np.array([t[min(a + trim, b)], t[max(b - trim, a)]]), style="vline", color=(150, 150, 150))]),
            Plot("Cd vs Re", "Reynolds Number [-]", "Cd [-]", [Series(values["label"], np.array(res), np.array(cds), style="scatter")],
                 compare_key="venturi_cd_re"),
        ]
        summary = [
            ("Flows found", str(len(tests))),
            ("Selected flow", f"{test_index + 1}: {t[a]:,.1f} s to {t[b]:,.1f} s"),
            ("Throat / inlet diameter", f"{values['d_throat_in']:.5g} in / {values['d_inlet_in']:.5g} in (beta {d_th / d_in:.4f})"),
            ("Mean Cd", number(float(np.nanmean(cds))) if cds else "-"),
            ("Cd range", f"{number(np.nanmin(cds))} to {number(np.nanmax(cds))}" if cds else "-"),
            ("Re range", f"{number(np.min(res))} to {number(np.max(res))}" if res else "-"),
        ]
        return Result(summary=summary, plots=plots, notes=notes, table=table)
