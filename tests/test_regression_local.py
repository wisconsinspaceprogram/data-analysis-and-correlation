"""Checks the analyses against the original notebooks and scripts, on the real test data.

The data isn't in the repo, so these are skipped unless the analysis folders with their CSVs are next to the
code (as on the computer they were written on). The original functions are taken out of the notebooks and
scripts in the repo (only the function definitions are run, not the notebooks' top-level code).
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import combine, dataset
from core.analyses import BY_NAME
from core.analyses.base import parse_values
from core.analyses.copv_fill import split_copv_tests
from core.analyses.hotfire import split_hotfire_tests
from core.analyses.venturi import split_venturi_tests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEGACY = ROOT / "legacy"
HOTFIRE_RUN2 = DATA / "hotfire" / "3-29-26" / "Run 2"
LOX_BOILOFF = DATA / "lox_boiloff"
COPV = DATA / "copv_fill"
VENTURI = DATA / "venturi_water_flow" / "02-09-26"
BATTERY = DATA / "battery_depletion" / "2026-04-23_10-12-25_ECU_RX.csv"


def needs(*paths):
    missing = [p for p in paths if not p.exists() or (p.is_dir() and not any(p.glob("*.csv")))]
    return pytest.mark.skipif(bool(missing), reason=f"test data not here: {missing}")


def original_functions(path):
    """The function definitions (and nothing else) of a notebook or script, as a dict of name -> function"""
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    else:
        source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    defs: list[ast.stmt] = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {"np": np, "pd": pd, "rho": 998.2, "mu": 1.002e-3, "c_psiPa": 6894.75729}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def run(name, path, overrides=None, test=0):
    analysis = BY_NAME[name]
    data = dataset.load(path)
    params = analysis.params(data)
    raw = {p.key: p.default for p in params}
    raw.update(overrides or {})
    values = parse_values(params, raw)
    return data, values, analysis.run(data, values, test)


def summary_number(result, key):
    text = dict(result.summary)[key]
    match = re.match(r"-?[\d,]*\.?\d+", text)
    assert match, f"no number in {text!r}"
    return float(match[0].replace(",", ""))


@pytest.fixture(scope="module")
def tmp_out(tmp_path_factory):
    return tmp_path_factory.mktemp("combined")


@needs(HOTFIRE_RUN2)
def test_hotfire_matches_notebook(tmp_out):
    combined = combine.combine_logs(combine.daq_logs_in(HOTFIRE_RUN2), tmp_out / "run2.csv")
    # Set up like the notebook: nothing zeroed, its venturi Cd without the beta term, and the IPA flow = the LOX flow (O/F 1)
    data, values, result = run("Hotfire", combined, {"zero_offsets": False, "cd": 0.97, "inlet_in": 0, "ipa_venturi_inlet": "",
                                                    "ipa_venturi_throat": "", "assumed_of": 1.0})

    # Burns found the same way as the notebook's split_tests
    original = original_functions(LEGACY / "Hotfire Analysis.ipynb")
    thrust = data.column(values["thrust"])
    zeros = np.zeros_like(thrust)
    theirs = original["split_tests"](data.t, thrust, zeros, zeros, zeros, zeros, zeros)
    ours = split_hotfire_tests(data.t, thrust)
    assert [(t["core_indices"][0], t["core_indices"][-1]) for t in theirs] == [t["core"] for t in ours]
    assert [(t["padded_indices"][0], t["padded_indices"][-1]) for t in theirs] == [t["padded"] for t in ours]

    # The notebook printed: burn time 7.380 s, average thrust 4533.4 N, total impulse 33456 N-s, Isp 274 s, all with
    # the thrust doubled, which was a mistake (the load cell reads the full thrust). We integrate the thrust
    # (trapezoid rule) instead of mean x time, so 0.5 % is allowed.
    assert summary_number(result, "Burn time") == pytest.approx(7.380, abs=0.001)
    assert summary_number(result, "Average thrust (whole burn)") == pytest.approx(4533.4 / 2, rel=0.005)
    assert summary_number(result, "Total impulse") == pytest.approx(33456 / 2, rel=0.005)
    assert summary_number(result, "Isp (whole burn)") == pytest.approx(274 / 2, abs=1)


@needs(LOX_BOILOFF)
def test_lox_boiloff_matches_notebook(tmp_out):
    combined = combine.combine_logs(combine.daq_logs_in(LOX_BOILOFF), tmp_out / "boiloff.csv")
    _, _, result = run("LOX boiloff", combined)
    s = dict(result.summary)
    # Printed by the notebook
    assert "-161.86 C to -77.05 C" in s["Temperature range"]
    assert "-63.87 kPa to 184.53 kPa" in s["Pressure range"]
    assert s["dP/dT theory (L / T dv)"].startswith("7,035.50 +- 1,007.88")
    assert s["Average vent pressure difference"] == "9.48 kPa"
    assert s["Average vapor density"] == "2.0770 kg/m^3"
    assert s["Average vent mass flow"].startswith("0.010764 kg/s")
    assert s["Max vent mass flow"] == "0.058630 kg/s"
    assert s["Boiloff rate (Clausius-Clapeyron)"].startswith("0.0272")
    assert s["Max boiloff rate"] == "0.000274 kg/s"
    assert s["Sensible heat"].startswith("204.83 W (97.4%)")
    assert s["Latent heat"].startswith("5.38 W (2.6%)")
    assert s["Total heat leak"].startswith("210.21 +- 649.96 W (756.76 kJ/h)")
    assert s["Boiloff in 45 h (average rate)"].startswith("4.41 kg (64.2% of the tank), 185.1 mm height, 2.46 kg left")
    # The fixed height loss: 185.1 mm in 45 h
    assert summary_number(result, "Liquid height loss") == pytest.approx(185.1 / 45, abs=0.01)


@needs(COPV)
def test_copv_fill_matches_notebook():
    data, values, result = run("COPV fill", next(COPV.glob("*_DAQ_*.csv")))
    original = original_functions(LEGACY / "COPV Fill Correlation.ipynb")
    p = data.column(values["p_copv"])
    theirs = original["split_tests"](data.t, p)
    ours = split_copv_tests(p)
    assert [(t["core_indices"][0], t["core_indices"][-1]) for t in theirs] == ours[: len(theirs)]
    assert summary_number(result, "Max pressure") == pytest.approx(theirs[0]["max_pressure"], abs=0.05)


@needs(VENTURI / "LOX Venturi", VENTURI / "IPA Venturi")
@pytest.mark.parametrize("folder, flows, throat", [("LOX Venturi", "lox", 9 / 32), ("IPA Venturi", "ipa", 5 / 16)])
def test_venturi_matches_notebook(tmp_out, folder, flows, throat):
    from core.analyses.venturi import IPA_FLOWS, LOX_FLOWS, cd_and_re, flows_text

    flows = LOX_FLOWS if flows == "lox" else IPA_FLOWS
    combined = combine.combine_logs(combine.daq_logs_in(VENTURI / folder), tmp_out / f"{folder}.csv")
    data, values, result = run("Venturi water flow", combined, {"flows": flows_text(flows), "d_throat_in": throat})

    # The notebook zeroed the pressures on the first 10000 samples, then split and computed Cd and Re
    original = original_functions(LEGACY / "Venturi_Water_Flow_Analysis.py")
    p = [data.column(values[k]) - np.mean(data.column(values[k])[:10000]) for k in ("inlet", "throat", "outlet")]
    theirs = original["split_tests"](data.t, *p)
    ours = split_venturi_tests(data.t, p[0], p[1], p[2])
    assert [(t["core_indices"][0], t["core_indices"][-1]) for t in theirs] == [t["core"] for t in ours]
    cds, res = original["compute_cd_Re_venturi"](theirs, p[0], p[1], flows, np.pi / 4 * (0.5 * 0.0254) ** 2, throat * 0.0254)
    for n, test in enumerate(ours[: len(flows)]):
        cd, re_, _, _ = cd_and_re(p[0], p[1], test["core"], flows[n], 0.5 * 0.0254, throat * 0.0254, 998.2, 1.002e-3, 10)
        assert cd == pytest.approx(cds[n], rel=1e-9)
        assert re_ == pytest.approx(res[n], rel=1e-9)
    assert len(result.table) == len(ours) + 1


@needs(BATTERY)
def test_battery_matches_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("battery_script", LEGACY / "Battery_Depletion.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)  # only defines functions, main() is behind __name__ == "__main__"
    records = script.parse_battery_voltage(BATTERY)
    _, _, result = run("Battery depletion", BATTERY)
    s = dict(result.summary)
    assert s["Start voltage"] == f"{records[0][1]:.3f} V"
    assert s["End voltage"] == f"{records[-1][1]:.3f} V"
    assert summary_number(result, "Duration") == pytest.approx(records[-1][0], abs=0.051)  # shown to 0.1 s
    # The script also read lines where two messages ran together ('{3,8.{5,...') as 8.0 V, those are left out now
    assert int(s["Samples"].replace(",", "")) < len(records)
