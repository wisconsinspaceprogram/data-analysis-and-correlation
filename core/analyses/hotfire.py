"""Hotfire: thrust, pressures, mass flows, impulse, Isp and the c* / C_F efficiencies of each burn.
From 'legacy/Hotfire Analysis.ipynb', without its thrust x 2 (the load cell reads the full thrust).

The burns are found from the load cell (split_hotfire_tests), which the engine thermal correlation uses too.
"""

import re
from datetime import datetime

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Export, Param, Plot, Result, Series, Test, number, window
from core.cea import SEPARATION_RATIO
from core.cea import table as cea_table
from core.dataset import find_channel
from core.engines import DEFAULT_ENGINE, ENGINES

N_PER_LBF = 4.44822162
MODEL_CHOICES = ["Calibrated (10-24-26 cold flows)", "Calibrated and as it is", "As it is"]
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
    core_start = potential_start = 0     # set when a burn starts
    count = 0
    peak = 0.0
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
                potential_start = 0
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
                potential_start = 0
                peak = None
    return tests


def hotfire_params(labels):
    """The channel and burn-finding inputs, shared with the engine thermal correlation"""
    return [
        Param("thrust", "Thrust (load cell)", find_channel(labels, ["lbs", "lbf"], ["chamber"], ["load"], ["thrust"], []), "channel",
              units=["lbs", "lbf"], group="Channels"),
        Param("threshold", "Load cell threshold [lbs]", 200.0, help="On the load cell reading as recorded (not zeroed)", group="Finding burns"),
        Param("hysteresis", "Hysteresis [lbs]", 150.0, help="A burn ends below threshold - hysteresis", group="Finding burns"),
        Param("consecutive", "Samples in a row above threshold", 10, "int", group="Finding burns"),
        Param("min_duration", "Shortest burn [s]", 0.5, group="Finding burns"),
        Param("max_duration", "Longest burn [s]", 15.0, group="Finding burns"),
        Param("padding_s", "Time shown around the burn [s]", 1.0, group="Finding burns"),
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


THRUST_SOURCES = ["Load cell", "Chamber pressure x C_F"]
MR_BASES = ["Total (core + film IPA)", "Core only (film IPA taken out)"]


def venturi_flow(inlet, throat, offset, throat_in, inlet_in, cd, rho):
    """Mass flow [kg/s] from a venturi's inlet and throat pressures [psi]:

        m = Cd A_t sqrt(2 rho dP / (1 - beta^4)),  beta = throat / inlet diameter

    the same Cd definition as the venturi water-flow analysis (ideal = A1 A2 sqrt(2 rho dP / (A1^2 - A2^2))),
    so its Cd values can be used here. inlet_in = 0 leaves out the 1 / sqrt(1 - beta^4) term, as the old hotfire
    notebook did. The zero offset of dP [psi] is taken out. NaN where the pressure drop is negative."""
    dp = (inlet - throat - offset) * PA_PER_PSI
    area = np.pi * (throat_in * M_PER_IN / 2) ** 2
    beta4 = (throat_in / inlet_in) ** 4 if inlet_in else 0.0
    if beta4 >= 1:
        raise AnalysisError(f"the venturi throat ({throat_in:g} in) must be smaller than its inlet ({inlet_in:g} in)")
    with np.errstate(invalid="ignore"):
        return cd * area * np.sqrt(2 * rho * dp / (1 - beta4)), dp


class Hotfire(Analysis):
    name = "Hotfire"
    uses_tests = True
    description = (
        "Finds each burn from the load cell. Computes thrust, impulse, the LOX and IPA mass flows from the venturis "
        "(m = Cd A sqrt(2 rho dP / (1 - beta^4))), the measured O/F, Isp, and the c*, C_F and Isp efficiencies against CEA for the "
        "chosen engine. Compares the burn with the system model: the whole stand at the burn's lock-up, and its feed side "
        "solved from the measured tank pressures. Exports the thrust curve as a RASP .eng file (OpenRocket) and as a CSV."
    )

    def params(self, dataset):
        labels = dataset.labels
        psi = ["psi"]
        return [
            *hotfire_params(labels)[:1],
            Param("chamber", "Chamber pressure", find_channel(labels, psi, ["combustion", "chamber"], ["chamber"]), "channel", units=psi, group="Channels"),
            Param("venturi_inlet", "LOX venturi inlet", find_channel(labels, psi, ["lox", "venturi", "inlet"]), "channel", units=psi, group="Channels"),
            Param("venturi_throat", "LOX venturi throat", find_channel(labels, psi, ["lox", "venturi", "throat"]), "channel", units=psi, group="Channels"),
            Param("ipa_venturi_inlet", "IPA venturi inlet", find_channel(labels, psi, ["ipa", "venturi", "inlet"]), "channel", units=psi, optional=True,
                  help="Leave both IPA venturi channels empty to use the assumed O/F instead", group="Channels"),
            Param("ipa_venturi_throat", "IPA venturi throat", find_channel(labels, psi, ["ipa", "venturi", "throat"]), "channel", units=psi, optional=True,
                  group="Channels"),
            Param("lox_manifold", "LOX manifold", find_channel(labels, psi, ["lox", "manifold"]), "channel", units=psi, optional=True, group="Channels"),
            Param("ipa_manifold", "IPA manifold", find_channel(labels, psi, ["ipa", "manifold"], ["ipa", "tank"]), "channel", units=psi, optional=True,
                  help="The notebook plotted this column as 'IPA tank'", group="Channels"),
            Param("lox_tank", "LOX tank", find_channel(labels, psi, ["lox", "tank"]), "channel", units=psi, optional=True, group="Channels"),
            Param("ipa_tank", "IPA tank", find_channel(labels, psi, ["ipa", "tank"]), "channel", units=psi, optional=True, group="Channels",
                  help="Used for the lock-up and the model comparison. Make sure it isn't the IPA manifold."),
            *hotfire_params(labels)[1:],
            Param("engine", "Engine", DEFAULT_ENGINE, "choice", choices=list(ENGINES), per_file=True, group="Engine",
                  help="Gives the throat area and nozzle for c* and C_F. Flamingo-1 was fired on 3-29-26."),
            Param("ambient_psia", "Ambient pressure [psia]", 14.696, group="Engine",
                  help="Added to the (gauge) chamber pressure, and the back-pressure for C_F"),
            Param("mr_basis", "O/F for the CEA lookup", MR_BASES[0], "choice", choices=MR_BASES, group="Engine",
                  help="Core only takes the film cooling flow out of the IPA venturi flow, split by the injector's "
                       "core and film hole CdA (same manifold pressure)"),
            Param("zero_offsets", "Zero the sensors before the burn", True, "bool", group="Zeroing",
                  help="Subtracts what the load cell, chamber pressure and venturi pressure drops read before the burn "
                       "(lines pressurized, nothing flowing). Tank, manifold and venturi pressures are plotted as read."),
            Param("zero_from_s", "Zero window starts [s before the burn]", 5.0, group="Zeroing"),
            Param("zero_to_s", "Zero window ends [s before the burn]", 1.0, group="Zeroing",
                  help="End it before the valves open"),
            Param("skip_start", "Leave out at the burn start [s]", 1.0, group="Averaging",
                  help="The O/F, c*, C_F and Isp efficiencies are averaged over the steady part of the burn"),
            Param("skip_end", "Leave out at the burn end [s]", 0.75, group="Averaging"),
            Param("thrust_source", "Thrust used for impulse, Isp and exports", THRUST_SOURCES[0], "choice", choices=THRUST_SOURCES,
                  group="Thrust from chamber pressure",
                  help="Chamber pressure: F = nozzle efficiency x CEA C_F x Pc x A_t, for when the load cell can't be trusted"),
            Param("nozzle_eff", "Nozzle (C_F) efficiency for it", 0.97, group="Thrust from chamber pressure",
                  help="Typically 0.95-0.98. The divergence loss of a 15 deg conical nozzle alone is 0.983. The estimate is "
                       "always computed and compared with the load cell."),
            Param("throat_in", "LOX venturi throat diameter [in]", 9 / 32, group="Mass flow"),
            Param("inlet_in", "LOX venturi inlet diameter [in]", 0.5, group="Mass flow",
                  help="For the 1 / sqrt(1 - beta^4) term, as in the water flow Cd. 0 leaves it out (the old notebook)."),
            Param("cd", "LOX venturi Cd", 0.964, group="Mass flow",
                  help="Mean of the 6 LOX venturi water flows of 02-09-26 (0.93-0.99). The notebook used 0.97."),
            Param("rho_lox", "LOX density [kg/m^3]", 1152.0, group="Mass flow"),
            Param("ipa_throat_in", "IPA venturi throat diameter [in]", 5 / 16, group="Mass flow"),
            Param("ipa_inlet_in", "IPA venturi inlet diameter [in]", 0.5, group="Mass flow"),
            Param("ipa_cd", "IPA venturi Cd", 0.989, group="Mass flow",
                  help="Mean of the 2 IPA venturi water flows of 02-09-26 (0.96-1.02)"),
            Param("rho_ipa", "IPA density [kg/m^3]", 786.0, group="Mass flow"),
            Param("assumed_of", "Assumed O/F without an IPA venturi", 1.0, group="Mass flow",
                  help="Only used when the IPA venturi channels are left empty: IPA flow = LOX flow / O/F"),
            Param("run_model", "Compare with the system model", True, "bool", group="System model",
                  help="Runs the stand model (external/system-model) at this burn's lock-up and length, and solves its feed side "
                       "from the measured tank pressures. Offline; about 10-60 s."),
            Param("model_choice", "Model", MODEL_CHOICES[0], "choice", choices=MODEL_CHOICES, group="System model"),
            Param("bottle_l", "N2 bottle volume [L]", 49.0, per_file=True, group="System model",
                  help="Water volume. Size 300 k-bottle about 49-50 L, size 200 about 44 L"),
            Param("bottle_psig", "N2 bottle at the start [psig]", 2700.0, per_file=True, group="System model",
                  help="Before the tanks are pre-pressed"),
            Param("setpoint_psig", "Regulator lock-up [psig] (0 = from the data)", 0.0, per_file=True, group="System model",
                  help="0 = the tank pressures in the zero window before the burn"),
            Param("lox_fill", "LOX tank fill [%]", 66.7, per_file=True, group="System model", help="Of the 30.5 L tank"),
            Param("ipa_fill", "IPA tank fill [%]", 98.0, per_file=True, group="System model", help="Of the 14 L tank"),
            Param("model_eta_cstar", "Model c* efficiency (0 = the model's own)", 0.0, group="System model",
                  help="The model's own is the 3-29-26 measurement. Put this burn's measured value here to see the feed side with it."),
            Param("title_note", "Plot title note", "", "text", help="Put in the plot titles, like 'Hotfire Attempt #5'. Empty = burn number.", group="Plot", per_file=True),
            Param("motor_name", "Motor name", "", "text", help="Empty = the engine's name", group=".eng export"),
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
        if values["engine"] not in ENGINES:
            raise AnalysisError(f"unknown engine {values['engine']!r}")
        engine = ENGINES[values["engine"]]
        cea = cea_table()
        test = tests[test_index].info
        a, b = test["core"]
        pa, pb = test["padded"]
        t = dataset.t
        core = slice(a, b + 1)
        shown = window(len(t), pa, pb)
        notes = []

        lc = dataset.column(values["thrust"]).astype(float)
        chamber = dataset.column(values["chamber"]).astype(float)
        lox_in, lox_th = dataset.column(values["venturi_inlet"]), dataset.column(values["venturi_throat"])
        has_ipa = bool(values.get("ipa_venturi_inlet") and values.get("ipa_venturi_throat"))
        if bool(values.get("ipa_venturi_inlet")) != bool(values.get("ipa_venturi_throat")):
            notes.append("Only one of the IPA venturi channels is picked, so the assumed O/F is used for the IPA flow.")
        ipa_in = ipa_th = None
        if has_ipa:
            ipa_in, ipa_th = dataset.column(values["ipa_venturi_inlet"]), dataset.column(values["ipa_venturi_throat"])

        # Zero offsets: what the sensors read with nothing burning or flowing, just before the burn
        offsets = {"lc": 0.0, "pc": 0.0, "lox_dp": 0.0, "ipa_dp": 0.0}
        zero = (t >= t[a] - values["zero_from_s"]) & (t <= t[a] - values["zero_to_s"])
        if values["zero_offsets"]:
            if values["zero_from_s"] <= values["zero_to_s"] or np.count_nonzero(zero) < 5:
                notes.append(f"The zero window ({values['zero_from_s']:g} s to {values['zero_to_s']:g} s before the burn) has fewer than 5 samples, "
                             "so the sensors are not zeroed.")
            else:
                offsets["lc"] = float(np.nanmean(lc[zero]))
                offsets["pc"] = float(np.nanmean(chamber[zero]))
                offsets["lox_dp"] = float(np.nanmean(lox_in[zero] - lox_th[zero]))
                if ipa_in is not None and ipa_th is not None:
                    offsets["ipa_dp"] = float(np.nanmean(ipa_in[zero] - ipa_th[zero]))

        lc_thrust = (lc - offsets["lc"]) * N_PER_LBF  # [N]
        pc_gauge = chamber - offsets["pc"]  # [psig]
        pc_abs = (pc_gauge + values["ambient_psia"]) * PA_PER_PSI  # [Pa]
        p_amb = values["ambient_psia"] * PA_PER_PSI
        mdot_lox, dp_lox = venturi_flow(lox_in, lox_th, offsets["lox_dp"], values["throat_in"], values["inlet_in"], values["cd"], values["rho_lox"])
        if ipa_in is not None and ipa_th is not None:
            mdot_ipa, dp_ipa = venturi_flow(ipa_in, ipa_th, offsets["ipa_dp"], values["ipa_throat_in"], values["ipa_inlet_in"], values["ipa_cd"], values["rho_ipa"])
        else:
            if values["assumed_of"] <= 0:
                raise AnalysisError("the assumed O/F must be above 0")
            mdot_ipa, dp_ipa = mdot_lox / values["assumed_of"], None
            notes.append(f"No IPA venturi: the IPA flow is the LOX flow / {values['assumed_of']:g} (assumed O/F), so the O/F and efficiencies "
                         "depend on that guess.")
        mdot_total = mdot_lox + mdot_ipa
        tc = t[core]
        burn_time = tc[-1] - tc[0]

        # Steady part of the burn: the averages the performance numbers use
        s0, s1 = tc[0] + values["skip_start"], tc[-1] - values["skip_end"]
        steady = (t >= s0) & (t <= s1)
        steady[:a] = steady[b + 1:] = False
        if np.count_nonzero(steady) < 3:
            raise AnalysisError(f"the averaging window is empty: the burn is {burn_time:.2f} s long, and {values['skip_start']:g} s + "
                                f"{values['skip_end']:g} s are left out")
        pc = float(np.nanmean(pc_abs[steady]))
        m_lox = float(np.nanmean(mdot_lox[steady]))
        m_ipa = float(np.nanmean(mdot_ipa[steady]))
        m_total = m_lox + m_ipa
        of_total = m_lox / m_ipa
        core_only = values["mr_basis"] == MR_BASES[1]
        of_core = m_lox / (m_ipa * (1 - engine.film_fraction))
        of_cea = of_core if core_only else of_total
        At = engine.throat_area

        # Thrust from chamber pressure: F = eta_CF C_F(Pc, O/F) Pc A_t, at the steady O/F (C_F hardly changes with O/F).
        # Below the CEA table (about 29 psia) the engine isn't running, so it is 0 there.
        if not 0 < values["nozzle_eff"] <= 1.2:
            raise AnalysisError("the nozzle efficiency must be between 0 and 1.2")
        with np.errstate(invalid="ignore"):
            pc_l = np.clip(np.nan_to_num(pc_abs, nan=0.0), cea.pc[0], cea.pc[-1])
            cf_t = cea._get("cf_vac", pc_l, np.full_like(pc_l, min(max(of_cea, cea.mr[0]), cea.mr[-1]))) - cea.expansion_ratio * p_amb / pc_l
            pc_thrust = np.where(pc_abs >= cea.pc[0], np.clip(values["nozzle_eff"] * cf_t * pc_abs * At, 0, None), 0.0)
        from_pc = values["thrust_source"] == THRUST_SOURCES[1]
        thrust = pc_thrust if from_pc else lc_thrust

        # Whole burn
        impulse = float(np.trapezoid(thrust[core], tc))
        flow = np.nan_to_num(mdot_total[core], nan=0.0)  # no flow where a pressure drop is negative
        propellant = float(np.trapezoid(flow, tc))
        lox_used = float(np.trapezoid(np.nan_to_num(mdot_lox[core], nan=0.0), tc))
        ipa_used = float(np.trapezoid(np.nan_to_num(mdot_ipa[core], nan=0.0), tc))
        isp_burn = impulse / (propellant * G0) if propellant > 0 else float("nan")
        for name, dp in (("LOX", dp_lox), ("IPA", dp_ipa)):
            if dp is not None and (negative := int(np.sum(~(dp[core] >= 0)))):
                notes.append(f"The {name} venturi pressure drop is negative for {negative} samples of the burn; its mass flow is taken as 0 there.".replace("1 samples", "1 sample"))

        # Efficiencies
        F_lc = float(np.nanmean(lc_thrust[steady]))
        F_pc = float(np.nanmean(pc_thrust[steady]))
        F = F_pc if from_pc else F_lc
        cstar = pc * At / m_total
        cf = F / (pc * At)
        isp = F / (m_total * G0)
        cstar_ideal = cea.cstar(pc, of_cea)
        cf_ideal = cea.cf(pc, of_cea, p_amb)
        isp_ideal = cstar_ideal * cf_ideal / G0
        eta_cstar, eta_cf = cstar / cstar_ideal, cf / cf_ideal
        if from_pc:
            eta_cf = values["nozzle_eff"]  # by construction (up to the averaging), so show exactly what was assumed
        eta_cf_lc = F_lc / (pc * At) / cf_ideal
        load_cell_factor = F_pc / F_lc if F_lc > 0 else float("nan")
        notes += [f"CEA: {problem}." for problem in cea.check(pc, of_cea)]
        if abs(engine.contraction_ratio - cea.contraction_ratio) > 0.01 or engine.expansion_ratio != cea.expansion_ratio:
            notes.append(f"The CEA table is for expansion ratio {cea.expansion_ratio:g} and contraction ratio {cea.contraction_ratio:.2f}, but "
                         f"{engine.name} has {engine.expansion_ratio:g} and {engine.contraction_ratio:.2f}: remake it with tools/make_cea_table.py.")
        if cea.may_separate(pc, of_cea, p_amb):
            notes.append(f"The ideal nozzle exit pressure ({cea.exit_pressure(pc, of_cea) / PA_PER_PSI:.1f} psia) is below "
                         f"{SEPARATION_RATIO:g} x ambient: the flow may separate in the nozzle, so the ideal C_F is not reliable.")
        if eta_cstar > 1 or eta_cf > 1:
            notes.append("An efficiency is above 1: check the sensor zeroing, the venturi Cd values and the engine.")
        if from_pc:
            notes.append(f"The thrust is computed from the chamber pressure with a nozzle efficiency of {values['nozzle_eff']:g}, so the C_F "
                         "efficiency is that assumed value, not a measurement. It is only as good as the chamber pressure reading, and "
                         "not right during start-up and shutdown, when the nozzle flow may separate.")
        elif not 0.85 <= load_cell_factor <= 1.15:
            notes.append(f"The load cell reads {1 / load_cell_factor:.0%} of the thrust the chamber pressure gives (nozzle efficiency "
                         f"{values['nozzle_eff']:g}). Either the load cell or the chamber pressure is off; 'Chamber pressure x C_F' uses the "
                         "chamber pressure instead.")

        # Efficiencies sample by sample, over the burn (noisy, mostly to see whether they hold steady)
        with np.errstate(invalid="ignore", divide="ignore"):
            of_t = mdot_lox[core] / mdot_ipa[core] / ((1 - engine.film_fraction) if core_only else 1)
            pc_t = pc_abs[core]
            ok = np.isfinite(of_t) & np.isfinite(pc_t) & (mdot_total[core] > 0)
            pc_l = np.clip(pc_t, cea.pc[0], cea.pc[-1])
            of_l = np.clip(np.nan_to_num(of_t, nan=1.0), cea.mr[0], cea.mr[-1])
            eta_cstar_t = np.where(ok, pc_t * At / mdot_total[core] / cea._get("cstar", pc_l, of_l), np.nan)
            eta_cf_t = np.where(ok, lc_thrust[core] / (pc_t * At) / (cea._get("cf_vac", pc_l, of_l) - cea.expansion_ratio * p_amb / pc_l), np.nan)

        motor = re.sub(r"\s+", "-", (values["motor_name"] or engine.name).strip()) or "Motor"
        note = values["title_note"] or f"Burn {test_index + 1}"
        date = dataset.date()
        suffix = f" - {engine.name} {note}" + (f" - {date}" if date else "")
        xlabel = "Time since dataset start [s]"

        summary = [
            ("Engine", f"{engine.name} (throat {engine.throat_d_in:g} in, expansion ratio {engine.expansion_ratio:g})"),
            ("Burn", f"{test_index + 1} of {len(tests)}"),
            ("Start", f"{tc[0]:,.2f} s" + (f" ({dataset.clock(tc[0])})" if dataset.has_clock else "")),
            ("Burn time", f"{burn_time:.3f} s"),
            ("Total impulse", f"{impulse:,.0f} N-s"),
            ("Average thrust (whole burn)", f"{impulse / burn_time:,.1f} N ({impulse / burn_time / N_PER_LBF:,.1f} lbf)"),
            ("Peak thrust", f"{np.nanmax(thrust[core]):,.1f} N ({np.nanmax(thrust[core]) / N_PER_LBF:,.1f} lbf)"),
            ("Propellant used", f"{propellant:.3f} kg (LOX {lox_used:.3f}, IPA {ipa_used:.3f})"),
            ("Isp (whole burn)", f"{number(isp_burn, 4)} s"),
            ("Thrust from", "chamber pressure x C_F" if from_pc else "the load cell"),
            ("Averaged over", f"{s0 - tc[0]:.2f} s to {s1 - tc[0]:.2f} s into the burn"),
            ("Thrust", f"{F:,.1f} N ({F / N_PER_LBF:,.1f} lbf)"),
            ("Thrust, load cell", f"{F_lc:,.1f} N ({F_lc / N_PER_LBF:,.1f} lbf)"),
            ("Thrust, chamber pressure", f"{F_pc:,.1f} N ({F_pc / N_PER_LBF:,.1f} lbf), nozzle efficiency {values['nozzle_eff']:g}"),
            ("Load cell factor", f"{load_cell_factor:.3f} (chamber pressure thrust / load cell)"),
            ("Chamber pressure", f"{pc / PA_PER_PSI - values['ambient_psia']:,.1f} psig ({pc / PA_PER_PSI:,.1f} psia)"),
            ("LOX mass flow", f"{m_lox:.4f} kg/s"),
            ("IPA mass flow", f"{m_ipa:.4f} kg/s" + ("" if has_ipa else " (assumed O/F)")),
            ("Total mass flow", f"{m_total:.4f} kg/s"),
            ("O/F (total IPA)", f"{of_total:.3f}"),
            ("O/F (core IPA)", f"{of_core:.3f} (film {engine.film_fraction:.1%} of the IPA, from the injector holes)"),
            ("c* efficiency", f"{eta_cstar:.3f}" + (f" (system-model uses {engine.model_eta_cstar:g})" if engine.model_eta_cstar else "")),
            ("C_F efficiency", f"{eta_cf:.3f}" + (" (assumed)" if from_pc else "")),
            ("C_F efficiency, load cell", f"{eta_cf_lc:.3f}"),
            ("Isp efficiency", f"{eta_cstar * eta_cf:.3f}"),
        ]
        if values["zero_offsets"]:
            summary.append(("Zero offsets taken out", f"load cell {offsets['lc']:.2f} lbs, chamber {offsets['pc']:.2f} psi, "
                                                      f"LOX venturi dP {offsets['lox_dp']:.2f} psi"
                                                      + (f", IPA venturi dP {offsets['ipa_dp']:.2f} psi" if has_ipa else "")))
        table = [
            ["", "Measured", f"CEA ideal (O/F {of_cea:.3f})", "Efficiency"],
            ["c* [m/s]", f"{cstar:,.1f}", f"{cstar_ideal:,.1f}", f"{eta_cstar:.3f}"],
            ["C_F" + (" (assumed)" if from_pc else ""), f"{cf:.4f}", f"{cf_ideal:.4f}", f"{eta_cf:.3f}"],
            ["Isp [s]", f"{isp:.1f}", f"{isp_ideal:.1f}", f"{eta_cstar * eta_cf:.3f}"],
        ]

        window_lines = Series("averaging window", np.array([s0, s1]), style="vline", color=(150, 150, 150))
        pressures = [Series("Combustion Chamber" + (" (zeroed)" if offsets["pc"] else ""), t[shown], pc_gauge[shown])]
        for key, name in (("venturi_inlet", "LOX venturi inlet"), ("venturi_throat", "LOX venturi throat"),
                          ("ipa_venturi_inlet", "IPA venturi inlet"), ("ipa_venturi_throat", "IPA venturi throat"),
                          ("lox_manifold", "LOX manifold"), ("ipa_manifold", "IPA manifold"), ("lox_tank", "LOX tank")):
            if values.get(key):
                pressures.append(Series(name, t[shown], dataset.column(values[key])[shown]))
        with np.errstate(invalid="ignore", divide="ignore"):
            of_shown = mdot_lox[shown] / mdot_ipa[shown]
        of_shown[~np.isfinite(of_shown) | (mdot_total[shown] < 0.05 * m_total)] = np.nan  # O/F means nothing with almost no flow
        plots = [
            Plot("Thrust vs Time" + suffix, xlabel, "Thrust [N]",
                 [Series("Load cell" + (" (used)" if not from_pc else ""), t[shown], lc_thrust[shown], color=(20, 20, 20)),
                  Series(f"From chamber pressure, nozzle eff. {values['nozzle_eff']:g}" + (" (used)" if from_pc else ""), t[shown],
                         pc_thrust[shown], color=(214, 39, 40)), window_lines]),
            Plot("Pressure vs Time" + suffix, xlabel, "Pressure [psig]", pressures + [window_lines]),
            Plot("Mass Flow Rate vs Time" + suffix, xlabel, "Mass Flow Rate [kg/s]",
                 [Series("LOX", t[shown], mdot_lox[shown]), Series("IPA" + ("" if has_ipa else " (assumed O/F)"), t[shown], mdot_ipa[shown]),
                  Series("Total", t[shown], mdot_total[shown]), Series("O/F (total)", t[shown], of_shown, right_axis=True, color=(230, 200, 40)),
                  window_lines], y2label="O/F"),
            Plot("Efficiencies vs Time" + suffix, xlabel, "Efficiency",
                 [Series("c* efficiency", tc, eta_cstar_t), Series("C_F efficiency (load cell)", tc, eta_cf_t), window_lines]),
        ]

        curve_t = tc - tc[0]
        used = np.concatenate([[0.0], np.cumsum(np.diff(curve_t) * (flow[1:] + flow[:-1]) / 2)])
        file_name = f"{motor}_{note}".replace(" ", "_").replace("#", "")

        def write_eng(path):
            write_eng_file(path, curve_t, thrust[core], motor, values["diameter_in"] * MM_PER_IN, values["length_in"] * MM_PER_IN,
                           values["delays"], propellant, propellant + values["hardware_kg"], values["manufacturer"],
                           comments=[f"{engine.name} {note}, {dataset.path.name}" + (f", {dataset.clock(tc[0])}" if dataset.has_clock else ""),
                                     f"Burn time {burn_time:.3f} s, total impulse {impulse:.1f} N-s, Isp {number(isp_burn, 4)} s",
                                     "Thrust from " + (f"chamber pressure x C_F, nozzle efficiency {values['nozzle_eff']:g}" if from_pc else "the load cell"),
                                     f"Written by data-analysis-and-correlation on {datetime.now():%Y-%m-%d}"])

        def write_curve(path):
            write_plain_csv(path, {
                "Time (s)": curve_t,
                "Thrust [N]": thrust[core],
                "Load Cell Thrust [N]": lc_thrust[core],
                "Chamber Pressure Thrust [N]": pc_thrust[core],
                "Chamber Pressure [psig]": pc_gauge[core],
                "LOX Mass Flow [kg/s]": mdot_lox[core],
                "IPA Mass Flow [kg/s]": mdot_ipa[core],
                "Total Mass Flow [kg/s]": mdot_total[core],
                "Propellant Used [kg]": used,
                "C-star Efficiency [-]": eta_cstar_t,
                "C_F Efficiency [-]": eta_cf_t,
            })

        def write_performance(path):
            row = {
                "Engine": engine.name, "Source": dataset.path.name, "Burn": test_index + 1,
                "Burn Start": dataset.clock(tc[0]) if dataset.has_clock else f"{tc[0]:.3f} s",
                "Burn Time [s]": burn_time, "Total Impulse [N-s]": impulse, "Propellant [kg]": propellant, "Isp Whole Burn [s]": isp_burn,
                "Window Start [s]": s0 - tc[0], "Window End [s]": s1 - tc[0], "Thrust Source": values["thrust_source"], "Thrust [N]": F,
                "Load Cell Thrust [N]": F_lc, "Chamber Pressure Thrust [N]": F_pc, "Nozzle Efficiency For It": values["nozzle_eff"],
                "Load Cell Factor": load_cell_factor, "C_F Efficiency Load Cell": eta_cf_lc, "Chamber Pressure [psia]": pc / PA_PER_PSI,
                "LOX Mass Flow [kg/s]": m_lox, "IPA Mass Flow [kg/s]": m_ipa, "IPA Measured": has_ipa, "O/F Total": of_total, "O/F Core": of_core,
                "O/F Used For CEA": of_cea, "c* [m/s]": cstar, "c* CEA [m/s]": cstar_ideal, "c* Efficiency": eta_cstar,
                "C_F": cf, "C_F CEA": cf_ideal, "C_F Efficiency": eta_cf, "C_F Assumed": from_pc, "Isp [s]": isp, "Isp CEA [s]": isp_ideal,
                "Isp Efficiency": eta_cstar * eta_cf, "Ambient [psia]": values["ambient_psia"], "Throat Diameter [in]": engine.throat_d_in,
                "LOX Venturi Cd": values["cd"], "IPA Venturi Cd": values["ipa_cd"], "Zeroed": bool(values["zero_offsets"]),
            }
            import csv

            with open(path, "w", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                out.writerow(row)
                out.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row.values()])

        exports = [
            Export("Export .eng (RASP / OpenRocket)", file_name + ".eng", ".eng", write_eng),
            Export("Export thrust curve CSV", file_name + "_thrust_curve.csv", ".csv", write_curve),
            Export("Export performance CSV", file_name + "_performance.csv", ".csv", write_performance),
        ]
        tables = []
        if values["run_model"]:
            self.model_compare(dataset, values, t, shown, a, b, s0 - tc[0], tc[-1] - s1, pc_gauge, steady, zero, F, m_lox,
                               m_ipa if has_ipa else None, suffix, xlabel, summary, plots, notes, tables)
        return Result(summary=summary, plots=plots, notes=notes, exports=exports, table=table, tables=tables)

    # ------------------------------------------------------------------ system model
    def model_compare(self, dataset, values, t, shown, a, b, skip_start, skip_end, pc_gauge, steady, zero, F, m_lox, m_ipa,
                      suffix, xlabel, summary, plots, notes, tables):
        from core import coldflow_model as cm
        from core import hotfire_model as hm
        from core.analyses.cold_flow import CALIBRATED

        def col(key):
            return dataset.column(values[key]).astype(float) if values.get(key) else None

        # lock-up: the tanks just before the burn
        setpoint = values["setpoint_psig"]
        if setpoint <= 0:
            tanks = [float(np.nanmean(c[zero])) for c in (col("lox_tank"), col("ipa_tank")) if c is not None and np.count_nonzero(zero)]
            setpoint = max(tanks) if tanks else 0.0
        if setpoint < 50:
            notes.append("System model not run: no tank pressure before the burn to take the regulator lock-up from. Type it in.")
            return
        # burn length the way the model counts it: chamber above 100 psig
        ts, pcs = t[shown], pc_gauge[shown]
        on = np.flatnonzero(pcs > 100)
        if not len(on):
            notes.append("System model not run: the chamber pressure never rose above 100 psig.")
            return
        t_on, burn = float(ts[on[0]]), float(ts[on[-1]] - ts[on[0]])
        # measured burn means
        meas = {key: float(np.nanmean(pc_gauge[steady])) if key == "chamber" else float(np.nanmean(c[steady]))
                for key in hm.CHANNELS if (c := (pc_gauge if key == "chamber" else col(key))) is not None}
        choice = values["model_choice"]
        which = [w for w, on_ in (("calibrated", choice != MODEL_CHOICES[2]), ("as it is", choice != MODEL_CHOICES[0])) if on_]
        eta = values["model_eta_cstar"]
        runs, feeds = {}, {}
        for w in which:
            cal = cm.Calibration(**CALIBRATED) if w == "calibrated" else cm.Calibration()
            try:
                runs[w] = hm.run_stand(setpoint, burn, values["bottle_l"], values["bottle_psig"], values["lox_fill"] / 100,
                                       values["ipa_fill"] / 100, cal, eta)
            except cm.ModelUnavailable as e:
                notes.append(f"System model not run: {e}")
                return
            except Exception as e:  # noqa: BLE001 - a model failure shouldn't hide the measurements
                notes.append(f"System model ({w}) failed: {e}")
                continue
            if "lox_tank" in meas:
                try:
                    feeds[w] = hm.feed_from_tanks(meas["lox_tank"], cal, meas.get("ipa_tank"), meas.get("ipa_venturi_inlet"), eta)
                except Exception as e:  # noqa: BLE001
                    notes.append(f"Feed side from the measured tanks ({w}) failed: {e}")
        if not runs:
            return
        first = next(iter(runs.values()))
        notes.append(f"System model {cm.model_version()}: stand hotfire, today's sequence (IPA lead), lock-up {setpoint:.0f} psig"
                     f"{' (from the data)' if values['setpoint_psig'] <= 0 else ''}, {values['bottle_l']:g} L bottle at "
                     f"{values['bottle_psig']:.0f} psig ({first['prepress_bottle']:.0f} after pre-press), LOX {values['lox_fill']:g} % / "
                     f"IPA {values['ipa_fill']:g} % full, c* efficiency {first['eta']:g}, burn {burn:.2f} s (chamber above 100 psig). "
                     "'From measured tanks' solves only the liquid side at the measured burn-mean tank pressures"
                     + ("" if "ipa_tank" in meas else (", with the IPA tank set to match the IPA venturi inlet" if "ipa_venturi_inlet" in meas
                                                        else ", with the IPA tank taken equal to the LOX tank")) + ".")
        for w, r in runs.items():
            for warning in r["warnings"]:
                notes.append(f"Model ({w}): {warning}")
        # table: measured vs model burn means
        mm = {w: hm.means(r, skip_start, skip_end) for w, r in runs.items()}
        header = ["Burn mean", "Measured"] + [f"Model, {w}" for w in runs] + [f"From measured tanks, {w}" for w in feeds]
        names = {"chamber": "Chamber [psig]", "lox_tank": "LOX tank [psig]", "ipa_tank": "IPA tank [psig]",
                 "venturi_inlet": "LOX venturi inlet [psig]", "venturi_throat": "LOX venturi throat [psig]",
                 "ipa_venturi_inlet": "IPA venturi inlet [psig]", "ipa_venturi_throat": "IPA venturi throat [psig]",
                 "lox_manifold": "LOX manifold [psig]", "ipa_manifold": "IPA manifold [psig]"}
        rows = []
        for key, name in names.items():
            mk = hm.CHANNELS[key]
            rows.append([name, f"{meas[key]:.0f}" if key in meas else "-"] + [f"{mm[w].get(mk, np.nan):.0f}" for w in runs]
                        + [f"{feeds[w][mk]:.0f}" if mk in feeds[w] else "-" for w in feeds])
        for leg, m_meas in (("lox", m_lox), ("ipa", m_ipa)):
            mk = hm.FLOWS[leg]
            rows.append([f"{leg.upper()} flow [kg/s]", f"{m_meas:.3f}" if m_meas is not None else "-"] + [f"{mm[w][mk]:.3f}" for w in runs]
                        + [f"{feeds[w][mk]:.3f}" for w in feeds])
        rows.append(["Thrust [lbf]", f"{F / N_PER_LBF:.0f}"] + [f"{mm[w]['thrust']:.0f}" for w in runs] + [f"{feeds[w]['thrust']:.0f}" for w in feeds])
        tables.append([header] + rows)
        if "lox_tank" in meas:
            for w in runs:
                summary.append((f"Tank drop below lock-up, model {w}", f"{setpoint - mm[w]['p:lox_ullage']:.0f} psi (measured {setpoint - meas['lox_tank']:.0f})"))
        for w in runs:
            summary.append((f"Bottle, model {w}", f"{float(np.interp(0, runs[w]['t'], runs[w]['p:copv'])):.0f} psig at ignition, "
                                                  f"{float(np.interp(runs[w]['burn'], runs[w]['t'], runs[w]['p:copv'])):.0f} at shutdown"))
        # plots: data and model on the data's time axis
        dash = {"calibrated": "dashed", "as it is": "dotted"}
        colors = {"chamber": (20, 20, 20), "lox_tank": (60, 140, 230), "ipa_tank": (230, 120, 40), "lox_manifold": (40, 90, 170),
                  "ipa_manifold": (190, 80, 20)}
        series = []
        for key in ("chamber", "lox_tank", "ipa_tank", "lox_manifold", "ipa_manifold"):
            c = pc_gauge if key == "chamber" else col(key)
            if c is not None:
                series.append(Series(f"{names[key][:-7]}, measured", ts, c[shown], color=colors[key]))
            for w, r in runs.items():
                if hm.CHANNELS[key] in r:
                    series.append(Series(f"{names[key][:-7]}, model {w}", r["t"] + t_on, r[hm.CHANNELS[key]], style=dash[w], color=colors[key]))
        plots.append(Plot("Measured vs System Model" + suffix, xlabel, "Pressure [psig]", series, height=430))
        flows = []
        for w, r in runs.items():
            flows += [Series(f"LOX, model {w}", r["t"] + t_on, r[hm.FLOWS['lox']], style=dash[w], color=(60, 140, 230)),
                      Series(f"IPA, model {w}", r["t"] + t_on, r[hm.FLOWS['ipa']], style=dash[w], color=(230, 120, 40))]
        plots.append(Plot("Model Mass Flow" + suffix, xlabel, "Mass Flow Rate [kg/s]", flows))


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
