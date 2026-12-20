# Data Analysis and Correlation

A desktop tool for looking at WISP test stand data and running the standard analyses on it.
It brings together the data viewer from the Half Badger test stand app (V4.5) and the
analysis scripts and notebooks that used to live in this folder (now in `legacy/`).

Test data is **not** stored in this repository. Keep it locally in `data/`, one folder per analysis
(`data/hotfire/3-29-26/...`, `data/venturi_water_flow/...` and so on). `.gitignore` excludes `data/`,
`*.csv`, `*.png` and `*.eng`.

## Running it

Python 3.14 (3.12 or newer should work). The WISP system model is a git submodule in
`external/system-model`; clone with `--recurse-submodules`, or run `git submodule update --init` once
(only the cold flow analysis needs it).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Run the tests with `python -m pytest`. `tests/test_regression_local.py` compares the new code
with the original notebooks in `legacy/` using the data in `data/`; it skips itself when that data isn't there.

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
  DAQ and have identical sensor tables and column rows. Their times can only overlap if they're
  from the same logging session (the same `Start Time`), like the stand app's per-test exports,
  which keep 30 s before each test: the shared rows are the same samples and are written once,
  from the later file (they're the next test's lead-in). The combined file keeps the V4.5 header and adds `DAQ:`, `Combined From:` and `Gaps Closed:`
  lines, so it opens like any other log.

## Analysis tab

Pick an analysis, choose a file or folder (a folder's DAQ logs are combined first), set the
inputs and press **Run**. A folder with logs from several DAQs gives one combined file per DAQ;
the one with every channel the analysis needs is used (for cold flow, the T7 Pro logs). Every hardcoded value from the old scripts is now an input that
defaults to its old value. Inputs are remembered for each analysis. Inputs that only make sense
for one dataset, such as plot titles and venturi catch weights, are remembered for each file.

Plots are drawn in the app. Each one has **Save PNG...** (matplotlib), and there is
**Save all plots as PNG...**.

| Analysis | Source | Notes |
|---|---|---|
| Hotfire | `Hotfire Analysis.ipynb` | Burn splitting, thrust, impulse, LOX and IPA mass flows, measured O/F, Isp, and c*, C_F and Isp efficiencies for the chosen engine, and the system model's prediction of the burn. Exports a RASP `.eng` file, a thrust curve CSV and a performance CSV. |
| Cold flow | new | Water through the feed system with the nozzle off. Measured flows, injector CdA, feed-line losses and jet force for each flow, with the system model's prediction of the same test drawn on top, and optionally the hotfire regulator setpoint. See below. |
| Engine thermal correlation | new | Fits `T = T0 + C(1 - exp(-a t))` to each chosen thermocouple. t = 0 is the start of the burn found by the hotfire splitting. |
| COPV fill | `COPV Fill Correlation.ipynb` | Fill splitting, COPV pressure and temperature. |
| LOX boiloff | `LOX Boiloff.ipynb` | A faithful port; see the notes below. |
| Venturi water flow | `Venturi Water Flow Analysis.ipynb` | Finds each flow and computes Cd and Re. Enter the measured mass flows for each dataset. Use **Keep these points** to compare venturis on one Cd–Re plot. |
| Battery depletion | `Battery_Depletion.py` | ECU battery voltage from an ECU_RX log. |

### Hotfire performance

Pick the engine the data came from (Flamingo-1 was fired on 3-29-26; Flamingo-2 is next). The engines and
their geometry are in `core/engines.py`, taken from the system-model repo. Flamingo-1 has the same throat,
chamber diameter and nozzle as Flamingo-2; its chamber is 0.25 in longer.

- **Zeroing:** the load cell, the chamber pressure and both venturi pressure drops are zeroed. The offset is
  what each one reads between 5 s and 1 s before the burn, while the lines are pressurized and nothing is
  flowing. On 3-29-26 these offsets were -9.8 lbs, -0.8 psi, -3.8 psi and -4.2 psi. The venturi offsets alone
  change the mass flows by 6-8 %. The venturi Cd values were found from the water flows with zeroed
  pressures too.
- **Mass flows:** both venturis use `m = Cd A_t sqrt(2 rho dP / (1 - beta^4))`, the same Cd definition as
  the water-flow analysis (beta = throat / inlet diameter, inlets 0.5 in). The Cd defaults are the means from the
  02-09-26 water flows: 0.964 for LOX and 0.989 for IPA. If there is no IPA venturi, an assumed O/F is used.
- **Averaging:** the performance numbers are averages over the steady part of the burn. By default that
  leaves out the first 1 s and the last 0.75 s.
- **Efficiencies:** the chamber PT is gauge, so the ambient pressure is added. Then:
  - measured `c* = Pc A_t / mdot` and measured `C_F = F / (Pc A_t)`;
  - c* efficiency = measured c* / CEA c*, and C_F efficiency = measured C_F / CEA C_F;
  - Isp efficiency is the product of the two.
  CEA is looked up at the measured O/F: either the total O/F, or with the film cooling IPA taken out, using
  the injector's core and film hole areas.
- **System model:** on by default. Runs the model's stand hotfire (external/system-model, today's
  sequence with IPA lead) with the 10-24-26 cold-flow calibration, or as it is, or both. It uses this burn's
  regulator lock-up (the tank pressures in the zero window, or typed in) and length (chamber above
  100 psig), the bottle volume and starting pressure, and the tank fills; these aren't logged, so set them.
  It also solves the model's liquid side alone at the measured burn-mean tank pressures ('From measured
  tanks'), which takes the bottle, regulator and press lines out of the comparison. Without an IPA tank PT,
  the IPA tank is set so the model's IPA venturi inlet matches the measured one. The results are a table of
  burn means (measured, model, from measured tanks) and plots of the model on the data. Everything runs
  offline. On 3-29-26 Run 2 the calibrated feed side from measured tanks gives 352 psig against 351 measured.
- **Thrust from chamber pressure:** `F = nozzle efficiency x CEA C_F x Pc x A_t`. The nozzle efficiency is an
  input (default 0.97). This estimate is always computed and plotted next to the load cell, and the summary
  gives the **load cell factor** (chamber-pressure thrust / load cell). Set **Thrust used for impulse, Isp and
  exports** to `Chamber pressure x C_F` when the load cell can't be trusted. The C_F efficiency is then the
  assumed value, not a measurement. On 3-29-26 the factor is about 1.3 for both burns. The load cell's
  Wheatstone bridge box runs on its own 6 D cells, unregulated and not logged, so a low pack or a gain error
  would make it read low by a constant factor.
- **CEA table:** `core/data/cea_lox_ipa.json` holds shifting-equilibrium values for expansion ratio 5 and
  contraction ratio 7.09. It was made by `tools/make_cea_table.py`, which needs rocketcea, so Python 3.12.
  Interpolated values are within 0.1 % of CEA. Remake it if an engine's nozzle changes.

### Cold flow and the system model

Open a `*_DAQ_T7_Pro.csv` cold flow log, or the folder of a day's per-test exports (the stand
logs from Oct 2026 on have a `Test Time (s)` column, which is used as the time axis). In a
combined file the Test Time starts again at each test, so the tests are listed by their file
name to pick from.

- **Zeroing:** each PT's zero is the median of its lowest readings (vented, or before pressurizing).
  Each venturi's dP zero is taken while its line is pressurized with no flow.
- **Flows:** `m = Cd A_t sqrt(2 rho dP / (1 - beta^4))` with water density and the water-test Cd values.
- **Per flow (table):** injector `CdA = m / sqrt(2 rho p_manifold)` (the holes spray into ambient), and the
  tank -> venturi inlet and venturi inlet -> manifold drops as K on the feed tube velocity (0.442 in).
  Without an IPA tank PT, the IPA venturi inlet just after the IPA main shuts stands in for the IPA tank.
  Jet force `sum(m sqrt(2 dP / rho))` is compared with the load cell.
- **Valve timeline:** press valves open where a tank pressurizes. A main valve is open while its manifold is
  above 5 psi, widened to where its venturi dP is still above 3 psi. The two press valves move together: they
  shut before a blowdown (a flow longer than 6 s) or a flow after which no tank climbs back, and open again
  where a tank rises for good. On 10-24-26 this gives the valve states the ECU log shows for all 13 water
  flows. The detected timeline is in the notes and can be typed into the form instead.
- **System model:** `core/coldflow_model.py` runs the model's own stand network (`model/stand.py`) with
  water in both legs and the chamber held at ambient, through that timeline, and draws its predicted tank,
  venturi inlet and manifold pressures, flows and jet force over the data (dotted: the model's design values;
  dashed: calibrated). The bottle pressure and the water fill of each tank weren't logged; they are inputs.
- **Calibration:** `CALIBRATED` in `core/analyses/cold_flow.py`, from the 10-24-26 cold flows. It changes only
  the inputs of the model's existing elements: injector Cd scale, extra K upstream and downstream of each
  venturi inlet PT and the regulator droop. The system model carries the same values as its stand default
  (`StandCalibration` in `config/stand.py`, system-model 009ab63); this program always builds the stand from
  the design values (`design_spec()`, `StandCalibration.none()`) and applies `Calibration` on top, so
  `CALIBRATED` here reproduces the model's own calibrated stand exactly (a test checks it). The LOX tank volume
  (30.5 L, from the blowdowns) is a measured input, not a calibration: uncalibrated runs use it too.
  `Calibration.regulator_droop_form` picks the
  droop: `volume` (psi per L/s of N2 out of the regulator, the one fitted), `mass` (psi per g/s) or `chart`
  (the Aqua 873 chart's quadratic droop scaled). `tools/fit_cold_flow.py` refits the liquid side; copy new
  values into the system model's `StandCalibration` too.
- **Hotfire setpoint:** optional. Runs the model's stand hotfire (Flamingo-2, LOX/IPA, fresh bottle) with
  the same calibration and searches the regulator setpoint that gives the target mean chamber pressure.

**Status (10-24-26).** Tests 7-11 flowed water; 1-6 were leak checks and N2 flows (put `7-11` in "Tests that
flowed water"). The 13 water flows were split into events (7.1 to 11.2) and the model run event by event:

- Liquid side, from the quasi-steady windows of Tests 8-11 (flow²-weighted): injector Cd 0.650 LOX (model
  0.61), 0.659 IPA (model 0.58); K tank -> venturi inlet 5.17 LOX, 4.96 IPA (model ~2.96); K venturi inlet ->
  manifold 8.34 LOX, 5.88 IPA (model 4.25, 3.25).
- Press side: one linear droop, 73.5 psi per L/s of N2, fitted to full runs of the press-open flows of Tests
  8-11 (rms 2.8-9.4 psi), checked on Test07 (3.9-8.3 psi). No PT sits between bottle and tanks, so regulator
  and press lines are one droop. It leaves the LOX tank ~22 psi high in Tests 10-11 (lowest bottle).
- LOX tank about 30.5 L, not 45 L: only that volume runs the tank dry in the model when gas reached the
  venturi in both blowdowns (9.2 needs 30.1 L, 11.2 needs 30.9 L). Uncalibrated hotfire runs now use it too.
- Fills: the tanks were refilled after Test09 (both ran dry in 9.2), and IPA topped up ~2 kg between 08 and 09.
- Calibrated model: manifold pressures within 0-9 psi in Tests 8-11 (uncalibrated: 40-106 psi high).
- Hotfire, 500 psig mean Pc over 7 s: regulator 812 psig calibrated (653 uncalibrated). The droop follows N2
  volume flow. Predicted burn means: regulator inlet ~1900 psig, outlet ~681 psig, tanks 681/676 psig
  (LOX/IPA); the hotfire's regulator inlet and outlet PTs check the droop directly.
- Test07 IPA fill: event 7.1 (press valves shut) puts it at 13.3-13.8 kg (95-99 %). No fill matches both IPA
  PTs: the venturi inlet matches at 13.26 kg, the manifold only at 13.83 kg, where the model flows 0.17 kg/s
  against 0.50 kg/s on the venturi. The IPA manifold PT likely reads a few psi low near zero.
- Open: the lock-up creep in Test08 (274 -> 291 psig with no flow) isn't modeled; the droop seems to grow as
  the bottle empties (LOX tank ~22 psi high in Tests 10-11).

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
  - No thrust x 2. The notebook doubled the average thrust, impulse and Isp; the load cell reads the full thrust.
  - The IPA flow is measured with the IPA venturi. The notebook assumed it equals the LOX flow.
  - The sensors are zeroed before the burn, and the venturi Cd values come from the water flows.
- **Battery**: garbled ECU lines, where two messages ran together, are rejected. The old parser
  read some of them as 8.0 V.
- **COPV fill**: a fill still in progress at the end of the data is kept as a test.
- **LOX boiloff**:
  - Height loss is labelled mm/h.
  - The theoretical dP/dT is labelled Pa/K.
  - These are flagged in the app's notes to check: gauge vs absolute pressure, the units of the
    dm/dt expression, and the full-tank assumption. The numbers otherwise match the notebook.
- **Venturi**: the plot titles name the venturi.

The original scripts and notebooks are kept unchanged in `legacy/` for reference. The app doesn't run them;
the regression tests take their functions out to check the new code against.

## Layout

```
main.py                 window and tabs
gui/data_tab.py         data viewer (from V4.5)
gui/analysis_tab.py     analysis form, results and plots
core/log_reader.py      reads DAQ, combined, ECU and plain CSVs
core/combine.py         combines rolled-over DAQ logs
core/dataset.py         loads a file or folder for an analysis
core/fitting.py         exponential rise fit
core/engines.py         engine geometry (Flamingo-1, Flamingo-2)
core/cea.py             LOX/IPA CEA table lookup (core/data/cea_lox_ipa.json)
core/plot_export.py     matplotlib PNG export
core/coldflow_model.py  runs the system model for cold flows and hotfire setpoints
core/hotfire_model.py   runs the system model against a hotfire (whole stand, and feed side from measured tanks)
core/analyses/          one module per analysis
tests/                  pytest suite
tools/make_cea_table.py rebuilds the CEA table (Python 3.12 + rocketcea)
tools/fit_cold_flow.py  fits the system model's cold flow calibration
external/system-model/  the WISP system model (git submodule)
legacy/                 the original notebooks and scripts (reference only)
data/                   local test data, one folder per analysis (not in the repo)
```

To add an analysis, subclass `core.analyses.base.Analysis`, declare its `params` and
implement `run`. Then add it to `ANALYSES` in `core/analyses/__init__.py`. The form is built
from the params.
