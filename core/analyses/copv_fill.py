"""COPV fill: COPV pressure and temperature during each fill. From 'COPV Fill Thermal Analysis/COPV Fill Correlation.ipynb'."""

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Param, Plot, Result, Series, Test, baseline, number, window
from core.dataset import find_channel


def split_copv_tests(p_copv, pressure_threshold=50.0):
    """[(core_start, core_end)]: a fill starts when the COPV pressure rises above the threshold and ends when
    it drops below it again. A fill still going at the end of the data ends at the last sample (the
    notebook left those out)."""
    tests = []
    start = None
    for i, p in enumerate(np.asarray(p_copv, dtype=float).tolist()):
        if start is None and p > pressure_threshold:
            start = i
        elif start is not None and p < pressure_threshold:
            tests.append((start, i))
            start = None
    if start is not None and start < len(p_copv) - 1:
        tests.append((start, len(p_copv) - 1))
    return tests


class CopvFill(Analysis):
    name = "COPV fill"
    uses_tests = True
    description = (
        "Finds each COPV fill (COPV pressure above the threshold) and plots the COPV pressure and temperature "
        "through it."
    )

    def params(self, dataset):
        labels = dataset.labels
        return [
            Param("p_copv", "COPV pressure", find_channel(labels, "psi", ["copv"]), "channel", units="psi", group="Channels"),
            Param("t_copv", "COPV temperature", find_channel(labels, "C", ["copv"]), "channel", units="C", group="Channels"),
            Param("threshold", "Fill pressure threshold [psi]", 50.0, help="A fill is when the COPV pressure is above this", group="Finding fills"),
            Param("baseline_samples", "Baseline samples", 1000, "int", help="Samples before the fill that are averaged for the starting pressure", group="Finding fills"),
            Param("padding", "Samples shown around the fill", 100, "int", group="Plot"),
            Param("title_note", "Plot title note", "", "text", help="Put in the plot titles, like 'Fill Attempt #1'. Empty = test number.", group="Plot", per_file=True),
        ]

    def find_tests(self, dataset, values):
        p = dataset.column(values["p_copv"])
        t = dataset.t
        tests = []
        for n, (a, b) in enumerate(split_copv_tests(p, values["threshold"])):
            tests.append(Test(f"Fill {n + 1}: {t[a]:,.1f} s to {t[b]:,.1f} s ({t[b] - t[a]:,.1f} s), max {np.max(p[a:b + 1]):,.0f} psi", {"core": (a, b)}))
        return tests

    def run(self, dataset, values, test_index=0):
        tests = self.tests_for(dataset, values)
        if not tests:
            raise AnalysisError(f"no fills found: the COPV pressure is never above {values['threshold']} psi")
        a, b = tests[test_index].info["core"]
        t = dataset.t
        p = dataset.column(values["p_copv"])
        temp = dataset.column(values["t_copv"])
        shown = window(len(t), a - values["padding"], b + values["padding"])
        core = slice(a, b + 1)
        note = values["title_note"] or f"Fill {test_index + 1}"
        date = dataset.date()
        title = f"COPV P, T vs Time - {note}" + (f" - {date}" if date else "")

        summary = [
            ("Fill", f"{test_index + 1} of {len(tests)}"),
            ("Start", f"{t[a]:,.2f} s" + (f" ({dataset.clock(t[a])})" if dataset.has_clock else "")),
            ("Duration", f"{t[b] - t[a]:,.2f} s"),
            ("Max pressure", f"{np.max(p[core]):,.1f} psi"),
            ("Baseline pressure", f"{number(baseline(p, a, values['baseline_samples']))} psi"),
            ("Temperature at start", f"{temp[a]:.2f} C"),
            ("Max temperature", f"{np.nanmax(temp[core]):.2f} C"),
            ("Temperature rise", f"{np.nanmax(temp[core]) - temp[a]:.2f} C"),
            ("Temperature at end", f"{temp[b]:.2f} C"),
        ]
        plot = Plot(
            title, "Time since dataset start [s]", "Pressure [psi]",
            [
                Series("Pressure", t[shown], p[shown], color=(20, 20, 20)),
                Series("Temperature", t[shown], temp[shown], color=(220, 40, 40), right_axis=True),
            ],
            y2label="Temperature [C]",
        )
        return Result(summary=summary, plots=[plot])
