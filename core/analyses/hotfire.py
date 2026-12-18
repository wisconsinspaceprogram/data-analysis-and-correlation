"""Hotfire: thrust, pressures, LOX mass flow, impulse and Isp of each burn. From 'Hotfire Analysis/Hotfire Analysis.ipynb'.

The burns are found from the load cell (split_hotfire_tests), which the engine thermal correlation uses too.
"""

import re
from datetime import datetime

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Export, Param, Plot, Result, Series, Test, baseline, number, window
from core.dataset import find_channel

N_PER_LBF = 4.44822162
PA_PER_PSI = 6894.757293168
M_PER_IN = 0.0254
MM_PER_IN = 25.4
G0 = 9.80665  # standard gravity, the one Isp is defined with [m/s^2]


def split_hotfire_tests(time, load_cell, threshold=200.0, min_duration=0.5, max_duration=15.0, hysteresis=150.0,
                        consecutive=10, padding_s=1.0):
    """[dict(core=(start, end), padded=(start, end), peak)] for each burn, same as the notebook's split_tests.

    A burn starts at the first of `consecutive` samples in a row at or above the threshold, and ends at the
    first sample below (threshold - hysteresis), or at the end of the data. Burns shorter than min_duration
    or longer than max_duration seconds are left out. The padded range adds padding_s seconds on each side
    (the notebook used 1 s, as a number of samples at the burn's sample rate)."""
    time = np.asarray(time, dtype=float)
    lc = np.asarray(load_cell, dtype=float).tolist()
    n = len(lc)
    tests = []
    in_test = False
    core_start = potential_start = None
    count = 0
    peak = None
    for i, value in enumerate(lc):
        if not in_test:
            if value >= threshold:
                if count == 0:
                    potential_start = i
                count += 1
                if count == consecutive:
                    in_test = True
                    core_start = potential_start
                    peak = value
            else:
                count = 0
                potential_start = None
        else:
            peak = max(peak, value)
            if value < threshold - hysteresis or i == n - 1:
                core_end = i
                elapsed = time[core_end] - time[core_start]
                rate = (core_end - core_start) / elapsed if elapsed > 0 else 0.0
                pad = round(rate * padding_s)
                if min_duration <= elapsed <= max_duration:
                    tests.append({
                        "core": (core_start, core_end),
                        "padded": (max(0, core_start - pad), min(n - 1, core_end + pad)),
                        "peak": peak,
                    })
                in_test = False
                count = 0
                potential_start = None
                peak = None
    return tests


def hotfire_params(labels):
    """The channel and burn-finding inputs, shared with the engine thermal correlation"""
    return [
        Param("thrust", "Thrust (load cell)", find_channel(labels, ["lbs", "lbf"], ["chamber"], ["load"], ["thrust"], []), "channel",
              units=["lbs", "lbf"], group="Channels"),
        Param("threshold", "Load cell threshold [lbs]", 200.0, help="On the raw load cell reading, before the thrust multiplier", group="Finding burns"),
        Param("hysteresis", "Hysteresis [lbs]", 150.0, help="A burn ends below threshold - hysteresis", group="Finding burns"),
        Param("consecutive", "Samples in a row above threshold", 10, "int", group="Finding burns"),
        Param("min_duration", "Shortest burn [s]", 0.5, group="Finding burns"),
        Param("max_duration", "Longest burn [s]", 15.0, group="Finding burns"),
        Param("padding_s", "Time shown around the burn [s]", 1.0, group="Finding burns"),
        Param("baseline_samples", "Baseline samples", 1000, "int", help="Samples before the burn averaged for the baselines", group="Finding burns"),
    ]


def find_hotfire_tests(dataset, values):
    lc = dataset.column(values["thrust"])
    t = dataset.t
    found = split_hotfire_tests(t, lc, values["threshold"], values["min_duration"], values["max_duration"],
                                values["hysteresis"], values["consecutive"], values["padding_s"])
    tests = []
    for n, test in enumerate(found):
        a, b = test["core"]
        tests.append(Test(f"Burn {n + 1}: {t[a]:,.1f} s, {t[b] - t[a]:.2f} s long, peak {test['peak']:,.0f} lbs raw", test))
    return tests


class Hotfire(Analysis):
    name = "Hotfire"
    uses_tests = True
    description = (
        "Finds each burn from the load cell and computes thrust, impulse, the LOX mass flow from the venturi "
        "(m = Cd A sqrt(2 rho dP)), total mass flow from the O/F ratio, and Isp. Exports the thrust curve as a "
        "RASP .eng file (OpenRocket) and as a CSV."
    )

    def params(self, dataset):
        labels = dataset.labels
        psi = ["psi"]
        return [
            *hotfire_params(labels)[:1],
            Param("chamber", "Chamber pressure", find_channel(labels, psi, ["combustion", "chamber"], ["chamber"]), "channel", units=psi, group="Channels"),
            Param("lox_manifold", "LOX manifold", find_channel(labels, psi, ["lox", "manifold"]), "channel", units=psi, optional=True, group="Channels"),
            Param("lox_tank", "LOX tank", find_channel(labels, psi, ["lox", "tank"]), "channel", units=psi, optional=True, group="Channels"),
            Param("ipa_manifold", "IPA manifold", find_channel(labels, psi, ["ipa", "manifold"], ["ipa", "tank"]), "channel", units=psi, optional=True,
                  help="The notebook plotted this column as 'IPA tank'", group="Channels"),
            Param("venturi_inlet", "LOX venturi inlet", find_channel(labels, psi, ["lox", "venturi", "inlet"]), "channel", units=psi, group="Channels"),
            Param("venturi_throat", "LOX venturi throat", find_channel(labels, psi, ["lox", "venturi", "throat"]), "channel", units=psi, group="Channels"),
            *hotfire_params(labels)[1:],
            Param("thrust_multiplier", "Thrust multiplier", 1.0,
                  help="Multiplies the load cell thrust everywhere (plots, impulse, Isp, exports). The notebook doubled the "
                       "thrust for its average thrust, impulse and Isp only (not the plots or the .eng file): set 2 to get its numbers.",
                  group="Performance"),
            Param("throat_in", "LOX venturi throat diameter [in]", 9 / 32, group="Performance"),
            Param("rho_lox", "LOX density [kg/m^3]", 1152.0, group="Performance"),
            Param("cd", "Venturi discharge coefficient", 0.97, group="Performance"),
            Param("of_ratio", "O/F ratio", 1.0, help="Total mass flow = LOX mass flow x (1 + 1/OF). The notebook used 2 x LOX, which is OF = 1.",
                  group="Performance"),
            Param("title_note", "Plot title note", "", "text", help="Put in the plot titles, like 'Hotfire Attempt #5'. Empty = burn number.", group="Plot", per_file=True),
            Param("motor_name", "Motor name", "Flamingo-1", "text", group=".eng export"),
            Param("diameter_in", "Motor diameter [in]", 4.0, group=".eng export"),
            Param("length_in", "Motor length [in]", 3.0, group=".eng export"),
            Param("hardware_kg", "Hardware mass [kg]", 20.0, help="Total mass = propellant + this (the notebook's rough 20 kg)", group=".eng export"),
            Param("delays", "Ejection delays", "P", "text", help="P = plugged (no ejection charge). The notebook wrote 0, which is an ejection at burnout.",
                  group=".eng export"),
            Param("manufacturer", "Manufacturer", "WISP", "text", group=".eng export"),
        ]

    def find_tests(self, dataset, values):
        return find_hotfire_tests(dataset, values)

    def run(self, dataset, values, test_index=0):
        tests = self.tests_for(dataset, values)
        if not tests:
            raise AnalysisError(f"no burns found: the load cell is never above {values['threshold']} lbs for {values['consecutive']} samples in a row "
                                f"for {values['min_duration']}-{values['max_duration']} s")
        test = tests[test_index].info
        a, b = test["core"]
        pa, pb = test["padded"]
        t = dataset.t
        core = slice(a, b + 1)
        shown = window(len(t), pa, pb)

        lc = dataset.column(values["thrust"])
        thrust = lc * N_PER_LBF * values["thrust_multiplier"]  # [N]
        chamber = dataset.column(values["chamber"])
        dp = (dataset.column(values["venturi_inlet"]) - dataset.column(values["venturi_throat"])) * PA_PER_PSI
        area = np.pi * (values["throat_in"] * M_PER_IN / 2) ** 2
        with np.errstate(invalid="ignore"):
            mdot_lox = values["cd"] * area * np.sqrt(2 * values["rho_lox"] * dp)  # nan where the pressure drop is negative
        mdot_total = mdot_lox * (1 + 1 / values["of_ratio"])

        tc = t[core]
        burn_time = tc[-1] - tc[0]
        impulse = float(np.trapezoid(thrust[core], tc))
        flow = np.nan_to_num(mdot_total[core], nan=0.0)  # no flow where the pressure drop is negative
        propellant = float(np.trapezoid(flow, tc))
        lox_used = float(np.trapezoid(np.nan_to_num(mdot_lox[core], nan=0.0), tc))
        isp = impulse / (propellant * G0) if propellant > 0 else float("nan")
        negative = int(np.sum(~(dp[core] >= 0)))

        note = values["title_note"] or f"Burn {test_index + 1}"
        date = dataset.date()
        suffix = f" - {note}" + (f" - {date}" if date else "")
        xlabel = "Time since dataset start [s]"

        summary = [
            ("Burn", f"{test_index + 1} of {len(tests)}"),
            ("Start", f"{tc[0]:,.2f} s" + (f" ({dataset.clock(tc[0])})" if dataset.has_clock else "")),
            ("Burn time", f"{burn_time:.3f} s"),
            ("Average thrust", f"{impulse / burn_time:,.1f} N ({impulse / burn_time / N_PER_LBF:,.1f} lbf)"),
            ("Peak thrust", f"{np.nanmax(thrust[core]):,.1f} N"),
            ("Total impulse", f"{impulse:,.0f} N-s"),
            ("Average chamber pressure", f"{np.nanmean(chamber[core]):,.1f} psi"),
            ("Peak chamber pressure", f"{np.nanmax(chamber[core]):,.1f} psi"),
            ("Average LOX mass flow", f"{lox_used / burn_time:.4f} kg/s"),
            ("Average total mass flow", f"{propellant / burn_time:.4f} kg/s"),
            ("Propellant used", f"{propellant:.3f} kg"),
            ("Specific impulse", f"{number(isp, 4)} s"),
            ("Load cell before burn", f"{number(baseline(lc, a, values['baseline_samples']))} lbs (not subtracted)"),
            ("Chamber pressure before burn", f"{number(baseline(chamber, a, values['baseline_samples']))} psi"),
        ]
        notes = []
        if negative:
            notes.append(f"The venturi pressure drop is negative for {negative} samples of the burn; the mass flow is taken as 0 there.")
        if values["thrust_multiplier"] != 1:
            notes.append(f"Thrust is the load cell reading x {values['thrust_multiplier']:g}.")

        pressures = [Series("Combustion Chamber", t[shown], chamber[shown])]
        for key, name in (("lox_manifold", "LOX manifold"), ("lox_tank", "LOX tank"), ("venturi_inlet", "LOX venturi inlet"),
                          ("venturi_throat", "LOX venturi throat"), ("ipa_manifold", "IPA manifold")):
            if values.get(key):
                pressures.append(Series(name, t[shown], dataset.column(values[key])[shown]))
        plots = [
            Plot("Thrust vs Time" + suffix, xlabel, "Thrust [N]", [Series("Thrust", t[shown], thrust[shown], color=(20, 20, 20))]),
            Plot("Pressure vs Time" + suffix, xlabel, "Pressure [psi]", pressures),
            Plot("LOX Mass Flow Rate vs Time" + suffix, xlabel, "Mass Flow Rate [kg/s]",
                 [Series("LOX mass flow", t[shown], mdot_lox[shown]), Series("Total mass flow", t[shown], mdot_total[shown], style="dashed")]),
        ]

        curve_t = tc - tc[0]
        used = np.concatenate([[0.0], np.cumsum(np.diff(curve_t) * (flow[1:] + flow[:-1]) / 2)])
        name = re.sub(r"\s+", "-", values["motor_name"].strip()) or "Motor"
        file_name = f"{name}_{note}".replace(" ", "_").replace("#", "")

        def write_eng(path):
            write_eng_file(path, curve_t, thrust[core], name, values["diameter_in"] * MM_PER_IN, values["length_in"] * MM_PER_IN,
                           values["delays"], propellant, propellant + values["hardware_kg"], values["manufacturer"],
                           comments=[f"{name} {note}, {dataset.path.name}" + (f", {dataset.clock(tc[0])}" if dataset.has_clock else ""),
                                     f"Burn time {burn_time:.3f} s, total impulse {impulse:.1f} N-s, Isp {number(isp, 4)} s",
                                     f"Written by data-analysis-and-correlation on {datetime.now():%Y-%m-%d}"])

        def write_curve(path):
            columns = {
                "Time (s)": curve_t,
                "Thrust [N]": thrust[core],
                "Chamber Pressure [psi]": chamber[core],
                "LOX Mass Flow [kg/s]": mdot_lox[core],
                "Total Mass Flow [kg/s]": mdot_total[core],
                "Propellant Used [kg]": used,
            }
            write_plain_csv(path, columns)

        exports = [
            Export("Export .eng (RASP / OpenRocket)", file_name + ".eng", ".eng", write_eng),
            Export("Export thrust curve CSV", file_name + "_thrust_curve.csv", ".csv", write_curve),
        ]
        return Result(summary=summary, plots=plots, notes=notes, exports=exports)


def write_plain_csv(path, columns):
    """A plain CSV: one header row ('Name [unit]'), then the numbers. The first column is the time."""
    names = list(columns)
    data = np.column_stack([np.asarray(columns[n], dtype=float) for n in names])
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(",".join(names) + "\n")
        for row in data:
            f.write(",".join("" if not np.isfinite(v) else repr(float(v)) for v in row) + "\n")


def write_eng_file(path, t, thrust, name, diameter_mm, length_mm, delays, propellant_kg, total_kg, manufacturer, comments=()):
    """A RASP .eng motor file, as OpenRocket reads it.

    The header is: name, diameter [mm], length [mm], delays, propellant mass [kg], total mass [kg],
    manufacturer, separated by spaces (so none of them can have spaces). The thrust points [s, N] start
    after t = 0, go up in time, and end at zero thrust."""
    name = re.sub(r"\s+", "-", str(name).strip()) or "Motor"
    manufacturer = re.sub(r"\s+", "-", str(manufacturer).strip()) or "Unknown"
    delays = re.sub(r"\s+", "", str(delays)) or "P"
    t = np.asarray(t, dtype=float)
    thrust = np.clip(np.nan_to_num(np.asarray(thrust, dtype=float), nan=0.0), 0, None)
    if len(t) < 2:
        raise ValueError("the thrust curve needs at least 2 points")
    points = []
    last = 0.0
    for time, force in zip(t, thrust):
        if time > last + 1e-9:
            points.append((time, force))
            last = time
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    points.append((last + step, 0.0))
    with open(path, "w", newline="\n", encoding="ascii", errors="replace") as f:
        for line in comments:
            f.write(f"; {line}\n")
        f.write(f"{name} {diameter_mm:.1f} {length_mm:.1f} {delays} {propellant_kg:.4f} {total_kg:.4f} {manufacturer}\n")
        for time, force in points:
            f.write(f"   {time:.4f} {force:.2f}\n")
