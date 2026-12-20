"""The analyses on made-up data where the answers are known"""

import csv
from pathlib import Path

import numpy as np
import pytest

from core import log_reader
from core.analyses import BY_NAME
from core.analyses.base import AnalysisError, parse_values
from core.analyses.hotfire import G0, N_PER_LBF, PA_PER_PSI
from core.cea import table as cea_table
from core.dataset import Dataset
from core.engines import ENGINES

START = 1774820137.0


def make(columns, t, **series):
    values = np.column_stack([series[k] for k in series])
    cols = [c.rsplit(" [", 1) for c in columns]
    return Dataset(Path("synthetic.csv"), "DAQ", START + t, [(n, u.rstrip("]")) for n, u in cols], values, True)


def values_for(analysis, data, **overrides):
    params = analysis.params(data)
    raw = {p.key: p.default for p in params}
    if analysis.name == "Hotfire":
        raw["run_model"] = False  # the system model comparison has its own test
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


def engine_data(rate=50.0, burn=(20.0, 27.0), thrust_lbs=500.0, pc_psig=350.0, dp_lox=40.0, dp_ipa=30.0,
                offsets=(-10.0, -1.0, -3.0, -4.0)):
    """A burn with both venturis, where every sensor reads off by a constant (load cell, chamber, LOX dP, IPA dP)"""
    lc0, pc0, lox0, ipa0 = offsets
    t = np.arange(0, 40, 1 / rate)
    on = (t >= burn[0]) & (t < burn[1])
    feed = np.where(t > 5, 800.0, 0.0)  # lines pressurized a while before the burn
    lox_in = np.where(on, 500.0, feed)
    ipa_in = np.where(on, 480.0, feed)
    return make(["Load Cell [lbs]", "Combustion Chamber [psi]", "LOX Venturi Inlet [psi]", "LOX Venturi Throat [psi]",
                 "IPA Venturi Inlet [psi]", "IPA Venturi Throat [psi]"], t,
                lbs=np.where(on, thrust_lbs, 0.0) + lc0, pc=np.where(on, pc_psig, 0.0) + pc0,
                li=lox_in, lt=lox_in - np.where(on, dp_lox, 0.0) - lox0, ii=ipa_in, it=ipa_in - np.where(on, dp_ipa, 0.0) - ipa0)


def test_hotfire_efficiencies_and_exports(tmp_path):
    analysis = BY_NAME["Hotfire"]
    data = engine_data()
    values = values_for(analysis, data, engine="Flamingo-1")
    assert values["thrust"] == "Load Cell [lbs]" and values["chamber"] == "Combustion Chamber [psi]"
    assert values["ipa_venturi_inlet"] == "IPA Venturi Inlet [psi]" and values["zero_offsets"]
    result = analysis.run(data, values)
    s = dict(result.summary)

    # The burn ends at the first sample below threshold - hysteresis, the first one after the thrust stops, so it
    # is 7.00 s long and the thrust (and flow) ramps to 0 over its last sample step
    assert s["Burn time"] == "7.000 s"
    on_time = 7.0 - 1 / 50 / 2
    F = 500 * N_PER_LBF  # the -10 lbs offset is taken out
    assert s["Total impulse"] == f"{F * on_time:,.0f} N-s"
    assert s["Zero offsets taken out"] == "load cell -10.00 lbs, chamber -1.00 psi, LOX venturi dP -3.00 psi, IPA venturi dP -4.00 psi"

    m_lox = 0.964 * np.pi * (9 / 32 * 0.0254 / 2) ** 2 * np.sqrt(2 * 1152 * 40 * PA_PER_PSI / (1 - (0.28125 / 0.5) ** 4))
    m_ipa = 0.989 * np.pi * (5 / 16 * 0.0254 / 2) ** 2 * np.sqrt(2 * 786 * 30 * PA_PER_PSI / (1 - (0.3125 / 0.5) ** 4))
    assert s["LOX mass flow"] == f"{m_lox:.4f} kg/s" and s["IPA mass flow"] == f"{m_ipa:.4f} kg/s"
    assert s["O/F (total IPA)"] == f"{m_lox / m_ipa:.3f}"
    engine = ENGINES["Flamingo-1"]
    assert s["O/F (core IPA)"].startswith(f"{m_lox / (m_ipa * (1 - engine.film_fraction)):.3f}")
    assert s["Chamber pressure"] == f"350.0 psig ({350 + 14.696:.1f} psia)"

    pc = (350 + 14.696) * PA_PER_PSI
    At = np.pi / 4 * (1.314 * 0.0254) ** 2
    m = m_lox + m_ipa
    cea = cea_table()
    eta_cstar = pc * At / m / cea.cstar(pc, m_lox / m_ipa)
    eta_cf = F / (pc * At) / cea.cf(pc, m_lox / m_ipa, 14.696 * PA_PER_PSI)
    assert s["c* efficiency"] == f"{eta_cstar:.3f}"
    assert s["C_F efficiency"] == f"{eta_cf:.3f}"
    assert s["Isp efficiency"] == f"{eta_cstar * eta_cf:.3f}"
    assert result.table[1][1] == f"{pc * At / m:,.1f}" and result.table[3][1] == f"{F / (m * G0):.1f}"
    # 500 lbf at 350 psig is the 3-29-26 mismatch, so the load cell is flagged against the chamber pressure thrust
    F_pc = 0.97 * cea.cf(pc, m_lox / m_ipa, 14.696 * PA_PER_PSI) * pc * At
    assert s["Load cell factor"].startswith(f"{F_pc / F:.3f}")
    assert s["C_F efficiency, load cell"] == f"{eta_cf:.3f}"
    assert len(result.notes) == 1 and result.notes[0].startswith(f"The load cell reads {F / F_pc:.0%}")

    # The efficiency sample by sample is the same number through the steady burn
    eff = next(p for p in result.plots if p.title.startswith("Efficiencies"))
    cstar_t = eff.series[0].y
    assert np.nanmedian(cstar_t) == pytest.approx(eta_cstar, rel=1e-6)

    # Taking the film out of the IPA for the CEA lookup changes the ideal c*, not the measured one
    core = dict(analysis.run(data, values_for(analysis, data, engine="Flamingo-1", mr_basis="Core only (film IPA taken out)")).summary)
    of_core = m_lox / (m_ipa * (1 - engine.film_fraction))
    assert core["c* efficiency"] == f"{pc * At / m / cea.cstar(pc, of_core):.3f}"

    eng, curve, performance = result.exports
    eng.write(tmp_path / "m.eng")
    lines = (tmp_path / "m.eng").read_text().splitlines()
    header = next(l for l in lines if not l.startswith(";")).split()
    assert header[0] == "Flamingo-1"  # the engine's name when no motor name is given
    assert header[1:4] == ["101.6", "76.2", "P"]  # 4 in and 3 in in millimetres
    propellant = m * on_time
    assert float(header[4]) == pytest.approx(propellant, abs=1e-3)
    assert float(header[5]) == pytest.approx(propellant + 20, abs=1e-3)
    points = np.array([[float(x) for x in l.split()] for l in lines[lines.index(" ".join(header)) + 1:]])
    assert points[0, 0] > 0 and np.all(np.diff(points[:, 0]) > 0)
    assert points[-1, 1] == 0
    assert points[0, 1] == pytest.approx(F, abs=0.01)

    curve.write(tmp_path / "curve.csv")
    f = log_reader.open_file(tmp_path / "curve.csv")  # the Data tab reads it like any other file
    assert f.ok and f.kind == "PLAIN"
    assert ("Thrust", "N") in f.columns and ("IPA Mass Flow", "kg/s") in f.columns and ("Propellant Used", "kg") in f.columns
    t, v = log_reader.read_table(f)
    assert t[0] == 0 and v[-1, f.columns.index(("Propellant Used", "kg"))] == pytest.approx(propellant, rel=1e-6)

    performance.write(tmp_path / "performance.csv")
    rows = list(csv.DictReader(open(tmp_path / "performance.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["Engine"] == "Flamingo-1"
    assert float(rows[0]["c* Efficiency"]) == pytest.approx(eta_cstar, rel=1e-9)
    assert float(rows[0]["O/F Total"]) == pytest.approx(m_lox / m_ipa, rel=1e-9)


def test_hotfire_thrust_from_chamber_pressure(tmp_path):
    analysis = BY_NAME["Hotfire"]
    data = engine_data()
    values = values_for(analysis, data, engine="Flamingo-1", thrust_source="Chamber pressure x C_F", nozzle_eff=0.95)
    result = analysis.run(data, values)
    s = dict(result.summary)
    pc = (350 + 14.696) * PA_PER_PSI
    At = np.pi / 4 * (1.314 * 0.0254) ** 2
    m_lox = 0.964 * np.pi * (9 / 32 * 0.0254 / 2) ** 2 * np.sqrt(2 * 1152 * 40 * PA_PER_PSI / (1 - (0.28125 / 0.5) ** 4))
    m_ipa = 0.989 * np.pi * (5 / 16 * 0.0254 / 2) ** 2 * np.sqrt(2 * 786 * 30 * PA_PER_PSI / (1 - (0.3125 / 0.5) ** 4))
    cea = cea_table()
    F_pc = 0.95 * cea.cf(pc, m_lox / m_ipa, 14.696 * PA_PER_PSI) * pc * At
    on_time = 7.0 - 1 / 50 / 2  # Pc is 0 (zeroed) at the last burn sample, so the same ramp as the load cell
    assert s["Thrust"].startswith(f"{F_pc:,.1f} N")
    assert s["Total impulse"] == f"{F_pc * on_time:,.0f} N-s"
    assert s["C_F efficiency"] == "0.950 (assumed)"
    m = m_lox + m_ipa
    assert s["Isp efficiency"] == f"{pc * At / m / cea.cstar(pc, m_lox / m_ipa) * 0.95:.3f}"
    assert any("nozzle efficiency of 0.95" in n for n in result.notes)
    # Before the burn (chamber at ambient) the estimate is 0, not a negative overexpanded C_F
    estimate = next(x for x in result.plots[0].series if x.label.startswith("From chamber pressure"))
    assert np.nanmin(estimate.y) == 0 and np.nanmax(estimate.y) == pytest.approx(F_pc, rel=1e-6)
    result.exports[0].write(tmp_path / "m.eng")
    first = [l for l in (tmp_path / "m.eng").read_text().splitlines() if l.startswith("   ")][0]
    assert float(first.split()[1]) == pytest.approx(F_pc, abs=0.01)


def test_hotfire_without_zeroing_or_an_ipa_venturi():
    analysis = BY_NAME["Hotfire"]
    data = engine_data()
    s = dict(analysis.run(data, values_for(analysis, data, zero_offsets=False)).summary)
    assert s["Thrust"] == f"{490 * N_PER_LBF:,.1f} N (490.0 lbf)"  # read as is
    m_lox = 0.964 * np.pi * (9 / 32 * 0.0254 / 2) ** 2 * np.sqrt(2 * 1152 * 37 * PA_PER_PSI / (1 - (0.28125 / 0.5) ** 4))  # the -3 psi offset left in
    assert s["LOX mass flow"] == f"{m_lox:.4f} kg/s"

    no_ipa = analysis.run(data, values_for(analysis, data, ipa_venturi_inlet="", ipa_venturi_throat="", assumed_of=1.25))
    s = dict(no_ipa.summary)
    assert s["O/F (total IPA)"] == "1.250" and s["IPA mass flow"].endswith("(assumed O/F)")
    assert any("assumed O/F" in n for n in no_ipa.notes)


def test_cea_table_matches_rocketcea():
    # Straight from rocketcea (shifting equilibrium, eps 5, contraction ratio (3.5/1.314)^2), on and off the grid
    cea = cea_table()
    for pc, mr, cstar, cf_sea, cf_97kpa in [(2.5e6, 1.1, 1619.242867053041, 1.4229834555623266, 1.4316334555623267),
                                            (2.43e6, 1.137, 1638.7150562341399, 1.4184217296427244, 1.4273209065974568),
                                            (3.71e6, 1.62, 1762.456811655491, 1.5184972638196363, 1.5243261047899868)]:
        assert cea.cstar(pc, mr) == pytest.approx(cstar, rel=1e-4)
        assert cea.cf(pc, mr, 101325.0) == pytest.approx(cf_sea, rel=1e-3)
        assert cea.cf(pc, mr, 97000.0) == pytest.approx(cf_97kpa, rel=1e-3)
        assert not cea.check(pc, mr)
    assert cea.check(2.5e6, 0.6) and cea.check(6e6, 1.1)
    engine = ENGINES["Flamingo-2"]
    assert engine.contraction_ratio == pytest.approx(cea.contraction_ratio) and engine.expansion_ratio == cea.expansion_ratio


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


def test_hotfire_model_comparison():
    """The stand model at the burn's lock-up, and its feed side at the measured tank pressures"""
    pytest.importorskip("scipy")
    from core import coldflow_model as cm
    try:
        cm._import_model()
    except cm.ModelUnavailable:
        pytest.skip("system model not checked out")
    analysis = BY_NAME["Hotfire"]
    t = np.arange(0, 40, 0.02)
    on = (t >= 20) & (t < 27)  # the burn of engine_data
    tank = np.where(t > 5, np.where(on, 600.0, 800.0), 0.0)
    base = engine_data(offsets=(0.0, 0.0, 0.0, 0.0))
    cols = {label: base.column(label) for label in base.labels}
    series = {f"c{i}": v for i, v in enumerate(cols.values())}
    data = make([*cols, "LOX Tank Top [psi]", "IPA Tank [psi]"], t, **series, lox_tank=tank, ipa_tank=tank)
    values = values_for(analysis, data, run_model=True, model_choice="Calibrated (10-24-26 cold flows)")
    assert values["lox_tank"] == "LOX Tank Top [psi]" and values["ipa_tank"] == "IPA Tank [psi]"
    result = analysis.run(data, values)
    header, *rows = result.tables[0]
    assert header == ["Burn mean", "Measured", "Model, calibrated", "From measured tanks, calibrated"]
    table = {r[0]: r for r in rows}
    assert table["LOX tank [psig]"][1] == "600" and table["LOX tank [psig]"][3] == "600"
    assert 300 < float(table["Chamber [psig]"][2]) < 600 and 300 < float(table["Chamber [psig]"][3]) < 600
    assert any(n.startswith("System model") and "lock-up 800 psig (from the data)" in n for n in result.notes)
    assert any(p.title.startswith("Measured vs System Model") for p in result.plots)
