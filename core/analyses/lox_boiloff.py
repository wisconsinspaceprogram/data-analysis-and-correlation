"""LOX / LN2 boiloff: heat leak and boiloff rate of the tank. From 'legacy/LOX Boiloff.ipynb'.

This keeps the notebook's equations so its numbers can be reproduced, with two fixes that are listed in the
notes (the height loss per hour, and the units of dP/dT). The notes also list what in the method is
questionable; that should be looked at before the numbers are used for anything.
"""

import numpy as np
from scipy import interpolate

from core.analyses.base import Analysis, AnalysisError, Param, Plot, Result, Series, number
from core.dataset import find_channel

KPA_PER_PSI = 6.89476
M_PER_IN = 0.0254

# Saturation pressure of nitrogen against temperature, from the notebook ("NIST and standard cryogenic tables")
T_SAT_C = np.array([-196, -180, -160, -140, -120, -100, -90, -77])
P_SAT_KPA = np.array([0.1, 0.5, 5, 22, 75, 200, 350, 770])

NOTES = [
    "Fixed from the notebook: the height loss per hour is boiloff / (rho A); the notebook multiplied by rho A (it printed "
    "0.65 mm/h where its own 45-hour numbers give 4.1 mm/h). dP/dT (theory) is L / (T dv) in Pa/K; the notebook labelled "
    "the same number kPa/C.",
    "To check: the pressure transducer reads gauge pressure, but it is used as absolute pressure for the vapor density "
    "(P / RT) and the vent pressure difference (P - 101.325 kPa).",
    "To check: dm/dt = (dP/dt) T dv / L comes out in K/s, not kg/s (Clausius-Clapeyron relates P and T, it doesn't give "
    "a mass rate), and dP/dt is in kPa/s, not Pa/s.",
    "To check: the sensible heat assumes the tank is full of liquid the whole time (m = rho_liquid x V).",
]


def moving_average(x, n):
    return np.convolve(x, np.ones(n) / n, mode="valid")


class LoxBoiloff(Analysis):
    name = "LOX boiloff"
    description = (
        "Boiloff rate and heat leak of the LOX tank filled with LN2, from the tank top temperature and pressure: "
        "Clausius-Clapeyron boiloff estimate, sensible heat, vent flow, and a storage time projection. Uses the "
        "readings below the temperature cut-off. See the notes under the results before using the numbers."
    )

    def params(self, dataset):
        labels = dataset.labels
        return [
            Param("temperature", "Tank temperature", find_channel(labels, "C", ["lox", "tank", "top"], ["lox", "tank"], ["tank"]), "channel", units="C", group="Channels"),
            Param("pressure", "Tank pressure", find_channel(labels, "psi", ["lox", "tank", "top"], ["lox", "tank"], ["tank"]), "channel", units="psi", group="Channels"),
            Param("overview_max_c", "Overview plot: below [C]", 10.0, group="Data used"),
            Param("overview_points", "Overview plot: first points", 15000, "int", group="Data used"),
            Param("max_c", "Use readings below [C]", -77.0, help="Only readings colder than this are used (LN2 in the tank)", group="Data used"),
            Param("max_points", "Use the first points", 10000, "int", help="Of the readings below the cut-off", group="Data used"),
            Param("window", "Smoothing window [points]", 500, "int", group="Data used"),
            Param("d_tank_in", "Tank inner diameter [in]", 7.633, group="Tank"),
            Param("v_tank", "Tank volume [m^3]", 0.008519, group="Tank"),
            Param("d_vent_in", "Vent hole diameter [in]", 0.5, group="Tank"),
            Param("vent_cd", "Vent discharge coefficient", 0.61, group="Tank"),
            Param("rho_liq", "Liquid density [kg/m^3]", 806.0, group="Fluid (LN2)"),
            Param("rho_vap", "Vapor density [kg/m^3]", 4.5, group="Fluid (LN2)"),
            Param("latent", "Latent heat [J/kg]", 198000.0, group="Fluid (LN2)"),
            Param("cp", "Liquid specific heat [J/kg/K]", 2040.0, group="Fluid (LN2)"),
            Param("r_gas", "Gas constant [J/kg/K]", 296.8, group="Fluid (LN2)"),
            Param("p_amb", "Ambient pressure [kPa]", 101.325, group="Fluid (LN2)"),
            Param("storage_h", "Storage time to project [h]", 45.0, group="Projection"),
        ]

    def run(self, dataset, values, test_index=0):
        t = dataset.t
        temp = dataset.column(values["temperature"])
        p_psi = dataset.column(values["pressure"])
        w = values["window"]

        cold = np.flatnonzero(temp < values["overview_max_c"])[: values["overview_points"]]
        used = np.flatnonzero(temp < values["max_c"])[: values["max_points"]]
        if len(used) <= max(w, 2):
            raise AnalysisError(f"only {len(used)} readings are below {values['max_c']} C, need more than the smoothing window ({w})")
        if w < 1:
            raise AnalysisError("the smoothing window has to be at least 1 point")

        n2_time, n2_temp = t[used], temp[used]
        n2_p = p_psi[used] * KPA_PER_PSI  # [kPa]
        sat_curve = interpolate.interp1d(T_SAT_C, P_SAT_KPA, kind="cubic",
                                         fill_value="extrapolate")  # pyright: ignore[reportArgumentType]  (scipy takes "extrapolate")
        p_sat = np.asarray(sat_curve(n2_temp))

        a_tank = np.pi * (values["d_tank_in"] * M_PER_IN / 2) ** 2
        a_vent = np.pi * (values["d_vent_in"] * M_PER_IN / 2) ** 2
        m_liq = values["rho_liq"] * values["v_tank"]
        t_abs = n2_temp + 273.15
        delta_v = 1 / values["rho_vap"] - 1 / values["rho_liq"]

        with np.errstate(divide="ignore", invalid="ignore"):
            dp_dt = np.gradient(n2_p, n2_time)  # [kPa/s]
            dp_dtemp = moving_average(np.gradient(n2_p, n2_temp), w)  # the same temperature twice divides by 0
            dt = np.gradient(n2_time)
            dtemp = np.gradient(n2_temp)
            dtemp_dt = dtemp / dt
        finite = dp_dtemp[np.isfinite(dp_dtemp)]
        dp_dtemp_theory = values["latent"] / (t_abs * delta_v)  # [Pa/K]

        dp_vent = np.maximum(n2_p - values["p_amb"], 0)
        rho_vapor = n2_p * 1000 / (values["r_gas"] * t_abs)
        with np.errstate(invalid="ignore"):
            mdot_vent = values["vent_cd"] * a_vent * np.sqrt(rho_vapor * 2 * dp_vent * 1000)

        dtemp_dt_smooth = np.maximum(moving_average(dtemp_dt, w), 0)
        q_sensible = m_liq * values["cp"] * dtemp_dt_smooth
        dp_dt_smooth = np.maximum(moving_average(dp_dt, w), 0)
        dm_dt = dp_dt_smooth * t_abs[: len(dp_dt_smooth)] * delta_v / values["latent"]
        q_latent = dm_dt * values["latent"]
        q_total = q_sensible[: len(q_latent)] + q_latent
        time_smooth = n2_time[: len(dm_dt)]

        rate = float(np.mean(dm_dt))  # [kg/s]
        hours = values["storage_h"]
        boiloff = rate * 3600 * hours
        boiloff_max = float(np.max(dm_dt)) * 3600 * hours
        q_mean = float(np.mean(q_total))

        summary = [
            ("Readings used", f"{len(used):,} (below {values['max_c']:g} C)"),
            ("Time span", f"{n2_time[0]:,.0f} s to {n2_time[-1]:,.0f} s ({n2_time[-1] - n2_time[0]:,.0f} s)"),
            ("Temperature range", f"{n2_temp.min():.2f} C to {n2_temp.max():.2f} C"),
            ("Pressure range", f"{n2_p.min():.2f} kPa to {n2_p.max():.2f} kPa ({n2_p.min() / KPA_PER_PSI:.2f} to {n2_p.max() / KPA_PER_PSI:.2f} psi)"),
            ("dP/dT measured", f"{number(np.mean(finite)) if len(finite) else '-'} +- {number(np.std(finite)) if len(finite) else '-'} kPa/C"
                               f" ({len(dp_dtemp) - len(finite)} of {len(dp_dtemp)} smoothed values not finite, left out)"),
            ("dP/dT theory (L / T dv)", f"{np.mean(dp_dtemp_theory):,.2f} +- {np.std(dp_dtemp_theory):,.2f} Pa/K"),
            ("Vent hole area", f"{a_vent * 1e6:.2f} mm^2"),
            ("Average vent pressure difference", f"{np.mean(dp_vent):.2f} kPa"),
            ("Average vapor density", f"{np.mean(rho_vapor):.4f} kg/m^3"),
            ("Average vent mass flow", f"{np.mean(mdot_vent):.6f} kg/s ({np.mean(mdot_vent) * 3600:.4f} kg/h)"),
            ("Max vent mass flow", f"{np.max(mdot_vent):.6f} kg/s"),
            ("Boiloff rate (Clausius-Clapeyron)", f"{rate * 1000:.4f} +- {np.std(dm_dt) * 1000:.4f} g/s ({rate * 3600:.4f} kg/h)"),
            ("Max boiloff rate", f"{np.max(dm_dt):.6f} kg/s"),
            ("Liquid height loss", f"{rate * 3600 / (values['rho_liq'] * a_tank) * 1000:.2f} mm/h"),
            ("Sensible heat", f"{np.mean(q_sensible):.2f} W ({100 * np.mean(q_sensible) / q_mean:.1f}%)"),
            ("Latent heat", f"{np.mean(q_latent):.2f} W ({100 * np.mean(q_latent) / q_mean:.1f}%)"),
            ("Total heat leak", f"{q_mean:.2f} +- {np.std(q_total):.2f} W ({q_mean * 3.6:.2f} kJ/h), max {np.max(q_total):.1f} W"),
            ("Tank", f"{values['v_tank'] * 1000:.2f} L, {values['d_tank_in'] * M_PER_IN * 1000:.2f} mm diameter, {m_liq:.2f} kg of liquid when full"),
            (f"Boiloff in {hours:g} h (average rate)", f"{boiloff:.2f} kg ({100 * boiloff / m_liq:.1f}% of the tank), "
                                                      f"{boiloff / values['rho_liq'] / a_tank * 1000:.1f} mm height, {m_liq - boiloff:.2f} kg left"),
            (f"Boiloff in {hours:g} h (max rate)", f"{boiloff_max:.2f} kg ({100 * boiloff_max / m_liq:.1f}% of the tank), worst case"),
        ]

        blue, red, green, orange = (60, 130, 255), (235, 70, 70), (60, 190, 90), (255, 165, 0)
        plots = [
            Plot(f"Tank Top Temperature and Pressure (below {values['overview_max_c']:g} C)", "Time [s]", "Temperature [C]",
                 [Series("T", t[cold], temp[cold], color=blue), Series("P", t[cold], p_psi[cold], style="dashed", color=red, right_axis=True)],
                 y2label="Pressure [psi]"),
            Plot("Nitrogen Tank Temperature Evolution", "Time [s]", "Temperature [C]", [Series("Measured temperature", n2_time, n2_temp, color=blue)]),
            Plot("Pressure Comparison: Measured vs Saturation", "Time [s]", "Pressure [kPa]",
                 [Series("Measured pressure", n2_time, n2_p, color=red), Series("Saturation pressure at T", n2_time, p_sat, style="dashed", color=blue)]),
            Plot("Liquid Nitrogen Tank - Boiloff Analysis", "Time [s]", "Temperature [C]",
                 [Series("Temperature", n2_time, n2_temp, color=blue),
                  Series("Boiloff rate", time_smooth, dm_dt * 1000, color=red, right_axis=True),
                  Series("Mean boiloff", time_smooth[[0, -1]], np.full(2, rate * 1000), style="dashed", color=red, right_axis=True)],
                 y2label="Boiloff Rate [g/s]"),
            Plot("Tank Pressure and Heat Leak", "Time [s]", "Pressure [kPa]",
                 [Series("Tank pressure", n2_time, n2_p, color=green),
                  Series("Heat leak rate", time_smooth, q_total, color=orange, right_axis=True),
                  Series("Mean heat leak", time_smooth[[0, -1]], np.full(2, q_mean), style="dashed", color=orange, right_axis=True)],
                 y2label="Heat Leak [W]"),
            Plot("Heat Leak Breakdown: Sensible vs Latent", "Time [s]", "Heat Rate [W]",
                 [Series("Sensible heat (warm liquid)", time_smooth, q_sensible[: len(time_smooth)], style="shade", y2=np.zeros(len(time_smooth)), color=blue),
                  Series("Latent heat (evaporation)", time_smooth, q_sensible[: len(time_smooth)] + q_latent, style="shade",
                         y2=q_sensible[: len(time_smooth)], color=red),
                  Series("Total heat leak", time_smooth, q_total, color=(230, 230, 230))]),
            Plot("Pressure Derivative dP/dt (raw and smoothed)", "Time [s]", "dP/dt [kPa/s]",
                 [Series("Raw dP/dt", n2_time, dp_dt, color=(235, 120, 120)), Series("Smoothed dP/dt (used)", time_smooth, dp_dt_smooth, color=green)]),
        ]
        return Result(summary=summary, plots=plots, notes=list(NOTES))
