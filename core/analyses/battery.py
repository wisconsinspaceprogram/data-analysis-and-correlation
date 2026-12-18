"""Battery depletion: the ECU battery voltage over a day. From 'Battery Depletion Analysis/Battery_Depletion.py'."""

import numpy as np

from core.analyses.base import Analysis, AnalysisError, Plot, Result, Series, number


class BatteryDepletion(Analysis):
    name = "Battery depletion"
    input = "ecu"
    description = (
        "ECU battery voltage against time, from the ECU's battery messages ({3,volts}) in an ECU_RX log. "
        "Lines where two messages ran together are skipped (the old script read some of them as a cut-off "
        "voltage like '8.', which showed as spikes)."
    )

    def run(self, dataset, values, test_index=0):
        sensors = dataset.ecu.sensors if dataset.ecu else {}
        if ("ECU Battery", "V") not in sensors:
            raise AnalysisError(f"{dataset.path.name} has no battery voltage messages")
        t, v = sensors[("ECU Battery", "V")]
        elapsed = t - t[0]
        hours = elapsed[-1] / 3600
        slope = np.polyfit(elapsed / 3600, v, 1)[0] if len(t) > 2 and hours > 0 else float("nan")
        from datetime import datetime

        summary = [
            ("Samples", f"{len(v):,}"),
            ("Start", datetime.fromtimestamp(t[0]).strftime("%Y-%m-%d %H:%M:%S")),
            ("Duration", f"{elapsed[-1]:,.1f} s ({hours:.2f} h)"),
            ("Start voltage", f"{v[0]:.3f} V"),
            ("End voltage", f"{v[-1]:.3f} V"),
            ("Lowest voltage", f"{np.min(v):.3f} V"),
            ("Drop (start - end)", f"{v[0] - v[-1]:.3f} V"),
            ("Average rate (straight line fit)", f"{number(slope, 3)} V/h"),
        ]
        plot = Plot(
            "Battery Voltage vs Elapsed Time", "Elapsed Time (s)", "Battery Voltage (V)",
            [Series("Battery voltage", elapsed, v)],
        )
        return Result(summary=summary, plots=[plot])
