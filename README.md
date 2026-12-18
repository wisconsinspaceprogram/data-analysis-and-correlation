# Data Analysis and Correlation

A desktop tool for looking at WISP test stand data and running the standard analyses on it.
It brings together the data viewer from the Half Badger test stand app (V4.5) and the
analysis scripts and notebooks that used to live in this folder.

Test data is **not** stored in this repository. Keep your CSVs locally; `.gitignore`
excludes `*.csv`, `*.png` and `*.eng`.

## Running it

Python 3.14 (3.12 or newer should work).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Run the tests with `python -m pytest`. `tests/test_regression_local.py` compares the new code
with the original notebooks using the local data; it skips itself when that data isn't there.

## Data tab

This is the V4.5 viewer with a few additions:

- **Log folder...** finds every DAQ and ECU log in a folder and its subfolders, and lets you pick
  a day, a sequence run or a pyro fire. Valve states and sequence events are drawn as in V4.5.
- **Open file...** opens a single CSV:
  - a DAQ log (sensor table, `Start Time`, column row);
  - a combined log;
  - an ECU_RX log (battery, ECU PTs and TCs, valve states);
  - any plain CSV with a header row and numeric rows (for example the exports from the
    Analysis tab). Plain files have no clock, so they are shown in seconds.
- **Combine logs...** joins rolled-over DAQ logs into one file. The logs must come from the same
  DAQ and have identical sensor tables and column rows, and their times can't overlap. The
  combined file keeps the V4.5 header and adds `DAQ:`, `Combined From:` and `Gaps Closed:`
  lines, so it opens like any other log.

## Analysis tab

Pick an analysis, choose a file or folder (a folder's DAQ logs are combined first), set the
inputs and press **Run**. Every hardcoded value from the old scripts is now an input that
defaults to its old value. Inputs are remembered for each analysis. Inputs that only make sense
for one dataset, such as plot titles and venturi catch weights, are remembered for each file.

Plots are drawn in the app. Each one has **Save PNG...** (matplotlib), and there is
**Save all plots as PNG...**.

| Analysis | Source | Notes |
|---|---|---|
| Hotfire | `Hotfire Analysis.ipynb` | Burn splitting, thrust, impulse, mass flow, Isp. Exports a RASP `.eng` file and a thrust curve CSV. |
| Engine thermal correlation | new | Fits `T = T0 + C(1 - exp(-a t))` to each chosen thermocouple. t = 0 is the start of the burn found by the hotfire splitting. |
| COPV fill | `COPV Fill Correlation.ipynb` | Fill splitting, COPV pressure and temperature. |
| LOX boiloff | `LOX Boiloff.ipynb` | A faithful port; see the notes below. |
| Venturi water flow | `Venturi Water Flow Analysis.ipynb` | Finds each flow and computes Cd and Re. Enter the measured mass flows for each dataset. Use **Keep these points** to compare venturis on one Cd–Re plot. |
| Battery depletion | `Battery_Depletion.py` | ECU battery voltage from an ECU_RX log. |

### Exponential fit

The fit is linear in `T0` and `C` for a fixed `a`. For each `a`, `T0` and `C` are solved
exactly by least squares. `a` is then found by a log-spaced grid search followed by a bounded
1-D minimization. This is fast and has no starting-guess problems. The results give standard
errors, R², RMSE and the time constant `tau = 1/a`. A warning appears when `a` runs into the
edge of the search range, which means the data doesn't look like an exponential rise.
You can either fix `T0` to the mean before the burn or fit it.

If a fit's R² is below **Lowest R^2 to show a fit** (default 0.5), the app doesn't show that fit.
Instead it warns that the sensor is most likely outputting garbage, for example a broken thermocouple.
The raw data is still plotted.

## Differences from the old scripts

- **Hotfire**
  - The `.eng` diameter and length are in millimetres, as RASP requires.
  - The `.eng` name has no spaces and its delay is `P`.
  - The `.eng` points start after t = 0 and end at zero thrust.
  - Impulse uses the trapezoid rule.
  - `g0 = 9.80665`.
  - The thrust multiplier defaults to 1. The notebook effectively doubled the thrust. Check
    this input against your load cell setup.
- **Battery**: garbled ECU lines, where two messages ran together, are rejected. The old parser
  read some of them as 8.0 V.
- **COPV fill**: a fill still in progress at the end of the data is kept as a test.
- **LOX boiloff**:
  - Height loss is labelled mm/h.
  - The theoretical dP/dT is labelled Pa/K.
  - These are flagged in the app's notes to check: gauge vs absolute pressure, the units of the
    dm/dt expression, and the full-tank assumption. The numbers otherwise match the notebook.
- **Venturi**: the plot titles name the venturi.

The original scripts and notebooks are kept unchanged in their analysis folders for reference.

## Layout

```
main.py                 window and tabs
gui/data_tab.py         data viewer (from V4.5)
gui/analysis_tab.py     analysis form, results and plots
core/log_reader.py      reads DAQ, combined, ECU and plain CSVs
core/combine.py         combines rolled-over DAQ logs
core/dataset.py         loads a file or folder for an analysis
core/fitting.py         exponential rise fit
core/plot_export.py     matplotlib PNG export
core/analyses/          one module per analysis
tests/                  pytest suite
```

To add an analysis, subclass `core.analyses.base.Analysis`, declare its `params` and
implement `run`. Then add it to `ANALYSES` in `core/analyses/__init__.py`. The form is built
from the params.
