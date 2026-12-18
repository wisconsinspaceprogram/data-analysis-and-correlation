"""The analyses on made-up data where the answers are known"""

from pathlib import Path

import numpy as np
import pytest

from core import log_reader
from core.analyses import BY_NAME
from core.analyses.base import AnalysisError, parse_values
from core.analyses.hotfire import G0, N_PER_LBF, PA_PER_PSI
from core.dataset import Dataset

START = 1774820137.0


def make(columns, t, **series):
    values = np.column_stack([series[k] for k in series])
    cols = [c.rsplit(" [", 1) for c in columns]
    return Dataset(Path("synthetic.csv"), "DAQ", START + t, [(n, u.rstrip("]")) for n, u in cols], values, True)


def values_for(analysis, data, **overrides):
    params = analysis.params(data)
    raw = {p.key: p.default for p in params}
    raw.update(overrides)
    return parse_values(params, raw)


def hotfire_data(rate=50.0, burn=(20.0, 27.0), thrust_lbs=500.0, dp_psi=40.0):
    t = np.arange(0, 40, 1 / rate)
    on = (t >= burn[0]) & (t < burn[1])
    lbs = np.where(on, thrust_lbs, 0.0)
    chamber = np.where(on, 350.0, 0.0)
    inlet = np.where(on, 300.0 + dp_psi, 50.0)
    throat = np.where(on, 300.0, 50.0)
    temp = 20 + np.where(t >= burn[0], 300 * (1 - np.exp(-0.5 * (t - burn[0]))), 0.0)
    return make(["Combustion Chamber [lbs]", "Combustion Chamber [psi]", "LOX Venturi Inlet [psi]", "LOX Venturi Throat [psi]",
                 "LOX Tank Top [psi]", "Combustion Chamber [C]"],
                t, lbs=lbs, chamber=chamber, inlet=inlet, throat=throat, tank=np.full_like(t, 400.0), temp=temp)


def test_hotfire_numbers_and_exports(tmp_path):
    analysis = BY_NAME["Hotfire"]
    data = hotfire_data()
    values = values_for(analysis, data)
    assert values["thrust"] == "Combustion Chamber [lbs]" and values["chamber"] == "Combustion Chamber [psi]"
    tests = analysis.find_tests(data, values)
    assert len(tests) == 1
    result = analysis.run(data, values)
    s = dict(result.summary)
    # The burn ends at the first sample below threshold - hysteresis, the first one after the thrust stops,
    # so it is 7.00 s long and the thrust (and flow) ramps to 0 over its last sample step
    assert s["Burn time"] == "7.000 s"
    on_time = 7.0 - 1 / 50 / 2  # trapezoid rule over the last step
    impulse = 500 * N_PER_LBF * on_time
    assert s["Total impulse"] == f"{impulse:,.0f} N-s"
    mdot_lox = 0.97 * np.pi * (9 / 32 * 0.0254 / 2) ** 2 * np.sqrt(2 * 1152 * 40 * PA_PER_PSI)
    assert s["Average LOX mass flow"] == f"{mdot_lox * on_time / 7:.4f} kg/s"
    assert s["Average total mass flow"] == f"{2 * mdot_lox * on_time / 7:.4f} kg/s"  # O/F = 1
    burn = on_time
    isp = impulse / (2 * mdot_lox * burn * G0)
    assert float(s["Specific impulse"].split()[0]) == pytest.approx(isp, rel=1e-3)

    eng, curve = result.exports
    eng.write(tmp_path / "m.eng")
    lines = (tmp_path / "m.eng").read_text().splitlines()
    header = next(l for l in lines if not l.startswith(";")).split()
    assert header[0] == "Flamingo-1"
    assert header[1:4] == ["101.6", "76.2", "P"]  # 4 in and 3 in in millimetres
    propellant = 2 * mdot_lox * burn
    assert float(header[4]) == pytest.approx(propellant, abs=1e-3)
    assert float(header[5]) == pytest.approx(propellant + 20, abs=1e-3)
    points = np.array([[float(x) for x in l.split()] for l in lines[lines.index(" ".join(header)) + 1:]])
    assert points[0, 0] > 0 and np.all(np.diff(points[:, 0]) > 0)
    assert points[-1, 1] == 0
    assert points[0, 1] == pytest.approx(500 * N_PER_LBF, abs=0.01)

    curve.write(tmp_path / "curve.csv")
    f = log_reader.open_file(tmp_path / "curve.csv")  # the Data tab reads it like any other file
    assert f.ok and f.kind == "PLAIN"
    assert ("Thrust", "N") in f.columns and ("Propellant Used", "kg") in f.columns
    t, v = log_reader.read_table(f)
    assert t[0] == 0 and v[-1, -1] == pytest.approx(propellant, rel=1e-6)


def test_thrust_multiplier_is_used_everywhere(tmp_path):
    analysis = BY_NAME["Hotfire"]
    data = hotfire_data()
    one = dict(analysis.run(data, values_for(analysis, data)).summary)
    two = analysis.run(data, values_for(analysis, data, thrust_multiplier=2.0))
    s = dict(two.summary)
    assert float(s["Total impulse"].split()[0].replace(",", "")) == pytest.approx(2 * float(one["Total impulse"].split()[0].replace(",", "")), rel=1e-3)
    two.exports[0].write(tmp_path / "m.eng")
    first_point = [l for l in (tmp_path / "m.eng").read_text().splitlines() if l.startswith("   ")][0]
    assert float(first_point.split()[1]) == pytest.approx(1000 * N_PER_LBF, abs=0.01)


def test_engine_thermal_finds_the_constants():
    analysis = BY_NAME["Engine thermal correlation"]
    data = hotfire_data()
    values = values_for(analysis, data)
    assert values["channels"] == ["Combustion Chamber [C]"]
    result = analysis.run(data, values)
    row = result.table[1]
    assert row[1].startswith("20.00") and "(held)" in row[1]  # T0 = mean before the burn
    assert row[2].startswith("300.0")
    assert row[3].startswith("0.5000")
    assert row[4] == "2.000"
    fitted = analysis.run(data, values_for(analysis, data, t0_mode="Fit it"))
    assert fitted.table[1][1].startswith("20.00 +-")


def test_engine_thermal_hides_the_fit_of_a_broken_sensor(tmp_path):
    analysis = BY_NAME["Engine thermal correlation"]
    good = hotfire_data()
    noise = np.random.default_rng(1).normal(20, 5, len(good.time))  # a broken thermocouple: noise, no rise
    data = make([f"{n} [{u}]" for n, u in good.columns] + ["Nozzle [C]"], good.time - START,
                **{str(i): good.values[:, i] for i in range(good.values.shape[1])}, noise=noise)
    values = values_for(analysis, data)
    assert values["channels"] == ["Combustion Chamber [C]", "Nozzle [C]"]
    result = analysis.run(data, values)

    assert result.notes[0].startswith("WARNING: Nozzle is most likely outputting garbage")
    assert dict(result.summary)["Likely bad sensors"] == "Nozzle"
    nozzle = result.table[2]
    assert nozzle[0] == "Nozzle" and nozzle[1] == "Likely bad sensor" and float(nozzle[6]) < 0.5
    assert result.table[1][2].startswith("300.0")  # the good channel is still fitted
    labels = [s.label for s in result.plots[0].series]
    assert "Nozzle" in labels and "Nozzle fit" not in labels and "Combustion Chamber fit" in labels
    assert [s.label for s in result.plots[1].series] == ["Combustion Chamber"]

    fits, curves = result.exports
    fits.write(tmp_path / "fits.csv")
    rows = [l.split(",") for l in (tmp_path / "fits.csv").read_text().splitlines()]
    assert all(len(r) == len(rows[0]) for r in rows)
    assert rows[2][5] == "LIKELY BAD SENSOR"
    curves.write(tmp_path / "curves.csv")
    header = (tmp_path / "curves.csv").read_text().splitlines()[0]
    assert "Nozzle [C]" in header and "Nozzle Fit" not in header

    # With the limit at 0 the fit is shown anyway
    shown = analysis.run(data, values_for(analysis, data, min_r2=-1.0))
    assert "Nozzle fit" in [s.label for s in shown.plots[0].series]


def test_copv_fill():
    analysis = BY_NAME["COPV fill"]
    t = np.arange(0, 100, 0.1)
    p = np.where((t > 30) & (t < 60), 500.0, 0.0)
    temp = 25 + np.where((t > 30) & (t < 60), (t - 30) * 0.5, 0.0)
    data = make(["COPV [psi]", "COPV Bottom [C]"], t, p=p, temp=temp)
    values = values_for(analysis, data)
    tests = analysis.find_tests(data, values)
    assert len(tests) == 1
    s = dict(analysis.run(data, values).summary)
    assert s["Max pressure"] == "500.0 psi"
    assert s["Temperature rise"] == f"{0.5 * (59.9 - 30.1):.2f} C"


def test_venturi_cd_of_an_ideal_flow():
    analysis = BY_NAME["Venturi water flow"]
    t = np.arange(0, 60, 0.01)
    flowing = (t > 20) & (t < 25)
    inlet = np.where(t < 10, 0.0, np.where(flowing, 100.0, 200.0))
    throat = np.where(flowing, 40.0, np.where(t < 10, 0.0, 200.0))
    outlet = np.where(flowing, 80.0, np.where(t < 10, 0.0, 200.0))
    data = make(["Venturi Inlet [psi]", "Venturi Throat [psi]", "Venturi Outlet [psi]"], t, i=inlet, th=throat, o=outlet)
    d_in, d_th, rho = 0.5 * 0.0254, 9 / 32 * 0.0254, 998.2
    a_in, a_th = np.pi / 4 * d_in ** 2, np.pi / 4 * d_th ** 2
    ideal = a_in * a_th * np.sqrt(2 * rho * 60 * 6894.75729) / np.sqrt(a_in ** 2 - a_th ** 2)
    values = values_for(analysis, data, zero_samples=0, flows=f"{0.95 * ideal}")
    result = analysis.run(data, values)
    assert result.table[1][7] == "0.9500"
    assert not result.notes


def test_mass_flow_count_mismatch_is_reported():
    analysis = BY_NAME["Venturi water flow"]
    t = np.arange(0, 60, 0.01)
    flowing = (t > 20) & (t < 25)
    inlet = np.where(flowing, 100.0, 200.0)
    data = make(["Venturi Inlet [psi]", "Venturi Throat [psi]", "Venturi Outlet [psi]"], t, i=inlet,
                th=np.where(flowing, 40.0, 200.0), o=np.where(flowing, 80.0, 200.0))
    result = analysis.run(data, values_for(analysis, data, zero_samples=0, flows="1.0, 1.1"))
    assert "2 mass flows were given" in result.notes[0]


def test_missing_channel_is_an_error():
    analysis = BY_NAME["COPV fill"]
    t = np.arange(0, 10, 0.1)
    data = make(["Something [psi]"], t, x=t)
    params = analysis.params(data)
    with pytest.raises(AnalysisError, match="pick a channel"):
        parse_values(params, {p.key: p.default for p in params})
