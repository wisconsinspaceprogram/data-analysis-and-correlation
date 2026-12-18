"""Engine thermal correlation: fits T = T0 + C (1 - exp(-a t)) to engine temperatures during a burn.

The burns are found from the load cell the same way as in the Hotfire analysis, and t = 0 is the start of the
burn (the first of the samples in a row above the load cell threshold).
"""

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Export, Param, Plot, Result, Series, number, window
from core.analyses.hotfire import find_hotfire_tests, hotfire_params, write_plain_csv
from core.fitting import fit_exponential_rise
from core.log_reader import POSSIBLE

T0_CHOICES = ["Mean before the burn", "Fit it"]
COLORS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (23, 190, 207), (227, 119, 194), (140, 86, 75)]
MIN_R2 = 0.5  # below this the fit is hidden and the sensor is flagged
ENGINE_WORDS = (["chamber"], ["nozzle"], ["engine"], ["throat"], ["injector"], ["tca"], ["wall"])


class EngineThermal(Analysis):
    name = "Engine thermal correlation"
    uses_tests = True
    description = (
        "Fits T = T0 + C (1 - exp(-a t)) to each picked temperature channel during a burn. t = 0 is the start of "
        "the burn, found from the load cell like in the Hotfire analysis. T0 is either the mean temperature "
        "before the burn or fitted too. Gives T0, C, a, the time constant 1/a and T0 + C, the temperature it "
        "levels off at."
    )

    def params(self, dataset):
        labels = dataset.labels
        temperatures = [l for l in labels if l.endswith("[C]")]
        engine = [l for l in temperatures if any(all(w in l.lower() for w in words) for words in ENGINE_WORDS)]
        shared = hotfire_params(labels)
        return [
            shared[0],
            Param("channels", "Temperatures to fit", engine, "channels", units="C", group="Channels",
                  help="Engine thermocouples are picked to start with"),
            *shared[1:],
            Param("t0_mode", "T0", T0_CHOICES[0], "choice", choices=T0_CHOICES, group="Fit",
                  help="Mean before the burn uses the 'Baseline samples' before t = 0"),
            Param("baseline_samples", "Baseline samples", 1000, "int", help="Samples before the burn averaged for T0", group="Fit"),
            Param("start_offset", "Fit from t = [s]", 0.0, group="Fit", help="Leave out the start of the burn, like an ignition spike"),
            Param("extra_after", "Fit until [s] after the burn ends", 0.0, group="Fit",
                  help="0 = the end of the burn. More keeps fitting while the engine soaks after shutdown."),
            Param("min_r2", "Lowest R^2 to show a fit", MIN_R2, group="Fit",
                  help="A fit below this is not shown: the sensor is most likely broken and reading noise"),
            Param("title_note", "Plot title note", "", "text", group="Plot", per_file=True),
        ]

    def find_tests(self, dataset, values):
        return find_hotfire_tests(dataset, values)

    def run(self, dataset, values, test_index=0):
        if not values["channels"]:
            raise AnalysisError("pick at least one temperature to fit")
        tests = self.tests_for(dataset, values)
        if not tests:
            raise AnalysisError(f"no burns found: the load cell is never above {values['threshold']} lbs for {values['consecutive']} samples in a row "
                                f"for {values['min_duration']}-{values['max_duration']} s")
        test = tests[test_index].info
        a, b = test["core"]
        t = dataset.t
        t_burn = t - t[a]  # t = 0 at the start of the burn
        fit_from = values["start_offset"]
        fit_to = t_burn[b] + values["extra_after"]
        if fit_to <= fit_from:
            raise AnalysisError(f"the fit window is empty: from {fit_from} s to {fit_to:.3f} s")
        in_fit = (t_burn >= fit_from) & (t_burn <= fit_to)
        pa, pb = test["padded"]
        shown_end = max(pb, int(np.searchsorted(t_burn, fit_to, side="right")))
        shown = window(len(t), pa, shown_end)
        low, high = POSSIBLE["C"]

        fits = {}
        notes = []
        bad = []  # channels whose fit is too poor to show: most likely a broken sensor
        for channel in values["channels"]:
            y = dataset.column(channel).astype(float)
            y = np.where((y < low) | (y > high), np.nan, y)  # unplugged thermocouples read far outside this
            T0 = None
            if values["t0_mode"] == T0_CHOICES[0]:
                before = y[max(0, a - values["baseline_samples"]):a]
                before = before[np.isfinite(before)]
                if len(before) == 0:
                    notes.append(f"{channel}: no readings before the burn to take T0 from, T0 is fitted instead.")
                else:
                    T0 = float(np.mean(before))
            try:
                fits[channel] = fit_exponential_rise(t_burn[in_fit], y[in_fit], T0)
            except ValueError as e:
                notes.append(f"{channel}: not fitted, {e}.")
                continue
            if fits[channel].r2 < values["min_r2"]:
                bad.append(channel)
            elif fits[channel].warning:
                notes.append(f"{channel}: {fits[channel].warning}")
        if not fits:
            raise AnalysisError("none of the channels could be fitted: " + " ".join(notes))
        notes[:0] = [f"WARNING: {channel.removesuffix(' [C]')} is most likely outputting garbage (broken or disconnected sensor): "
                     f"R^2 of the fit is only {fits[channel].r2:.3f} (lowest shown: {values['min_r2']:g}), so no fit is shown for it."
                     for channel in bad]

        note = values["title_note"] or f"Burn {test_index + 1}"
        date = dataset.date()
        suffix = f" - {note}" + (f" - {date}" if date else "")
        table = [["Channel", "T0 [C]", "C [C]", "a [1/s]", "tau = 1/a [s]", "T0 + C [C]", "R^2", "RMSE [C]", "Points"]]
        data_series, residual_series = [], []
        tf = np.linspace(fit_from, fit_to, 400)
        for n, (channel, fit) in enumerate(fits.items()):
            y = dataset.column(channel).astype(float)
            y = np.where((y < low) | (y > high), np.nan, y)
            name = channel.removesuffix(" [C]")
            color = COLORS[n % len(COLORS)]
            data_series.append(Series(name, t_burn[shown], y[shown], color=color))
            if channel in bad:
                table.append([name, "Likely bad sensor", "-", "-", "-", "-", f"{fit.r2:.4f}", "-", str(fit.n)])
                continue
            table.append([name, f"{number(fit.T0)} +- {number(fit.se_T0, 2)}" if fit.T0_fitted else f"{number(fit.T0)} (held)",
                          f"{number(fit.C)} +- {number(fit.se_C, 2)}", f"{number(fit.a)} +- {number(fit.se_a, 2)}", number(fit.tau),
                          number(fit.T_inf), f"{fit.r2:.4f}", number(fit.rmse, 3), str(fit.n)])
            data_series.append(Series(f"{name} fit", tf, fit(tf), style="dashed", color=tuple(int(c * 0.6) + 100 for c in color)))
            residual_series.append(Series(name, t_burn[in_fit], y[in_fit] - fit(t_burn[in_fit]), color=color))

        plots = [
            Plot("Engine Temperatures and Fits" + suffix, "Time since burn start [s]", "Temperature [C]",
                 data_series + [Series("fit window", np.array([fit_from, fit_to]), style="vline", color=(150, 150, 150))]),
        ]
        if residual_series:
            plots.append(Plot("Fit Residuals (measured - fit)" + suffix, "Time since burn start [s]", "Residual [C]", residual_series))
        first = next(iter(fits.values()))
        summary = [
            ("Burn", f"{test_index + 1} of {len(tests)}"),
            ("Burn start", f"{t[a]:,.2f} s" + (f" ({dataset.clock(t[a])})" if dataset.has_clock else "")),
            ("Burn time", f"{t[b] - t[a]:.3f} s"),
            ("Fit window", f"{fit_from:g} s to {fit_to:.3f} s after the burn start"),
            ("Model", "T = T0 + C (1 - exp(-a t))"),
            ("T0", values["t0_mode"]),
        ]
        if bad:
            summary.append(("Likely bad sensors", ", ".join(c.removesuffix(" [C]") for c in bad)))
        if len(fits) == 1 and not bad:
            summary += [("T0", f"{number(first.T0)} C"), ("C", f"{number(first.C)} C"), ("a", f"{number(first.a)} 1/s"),
                        ("Time constant 1/a", f"{number(first.tau)} s"), ("Levels off at T0 + C", f"{number(first.T_inf)} C"),
                        ("R^2", f"{first.r2:.4f}")]

        file_name = f"engine_thermal_{note}".replace(" ", "_").replace("#", "")

        def write_fits(path):
            import csv

            with open(path, "w", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                out.writerow(["Channel", "Burn", "Burn Start (s since dataset start)", "Fit From (s)", "Fit To (s)", "T0 [C]", "T0 Fitted",
                              "C [C]", "a [1/s]", "tau [s]", "T0 + C [C]", "SE T0 [C]", "SE C [C]", "SE a [1/s]", "R^2", "RMSE [C]", "Points",
                              "Source"])
                for channel, fit in fits.items():
                    if channel in bad:
                        out.writerow([channel.removesuffix(" [C]"), test_index + 1, repr(float(t[a])), fit_from, repr(float(fit_to)),
                                      *["LIKELY BAD SENSOR"] + [""] * 8, repr(fit.r2), "", fit.n, dataset.path.name])
                        continue
                    out.writerow([channel.removesuffix(" [C]"), test_index + 1, repr(float(t[a])), fit_from, repr(float(fit_to)), repr(fit.T0),
                                  fit.T0_fitted, repr(fit.C), repr(fit.a), repr(fit.tau), repr(fit.T_inf), repr(fit.se_T0), repr(fit.se_C),
                                  repr(fit.se_a), repr(fit.r2), repr(fit.rmse), fit.n, dataset.path.name])

        def write_curves(path):
            columns = {"Time (s)": t_burn[shown]}
            for channel, fit in fits.items():
                y = dataset.column(channel)[shown].astype(float)
                name = channel.removesuffix(" [C]")
                columns[f"{name} [C]"] = y
                if channel in bad:
                    continue
                fitted = fit(t_burn[shown])
                fitted[(t_burn[shown] < fit_from) | (t_burn[shown] > fit_to)] = np.nan
                columns[f"{name} Fit [C]"] = fitted
            write_plain_csv(path, columns)

        exports = [
            Export("Export fit results CSV", file_name + "_fits.csv", ".csv", write_fits),
            Export("Export data and fit curves CSV", file_name + "_curves.csv", ".csv", write_curves),
        ]
        return Result(summary=summary, plots=plots, notes=notes, exports=exports, table=table)
