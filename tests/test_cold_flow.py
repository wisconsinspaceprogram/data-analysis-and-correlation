"""The cold flow analysis on made-up data, the new log format (clock column), and the system model hookup"""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from core import coldflow_model as cm
from core import dataset, log_reader
from core.analyses import BY_NAME
from core.analyses.cold_flow import CALIBRATED, PSI, detect_timeline, format_timeline, parse_timeline
from tests.helpers import write_daq_log
from tests.test_analyses import make, values_for

START = 1792883311.5
RHO = 998.0
A_TUBE = np.pi / 4 * (0.442 * 0.0254) ** 2
HAS_MODEL = (cm.SYSTEM_MODEL / "model" / "stand.py").exists()


def venturi_dp(mdot, throat_in, cd):
    """dP [psi] that gives mdot through a venturi with a 0.5 in inlet"""
    area = np.pi / 4 * (throat_in * 0.0254) ** 2
    beta4 = (throat_in / 0.5) ** 4
    return (mdot / (cd * area)) ** 2 * (1 - beta4) / (2 * RHO) / PSI


def cold_flow_data(rate=10.0) -> tuple[dataset.Dataset, dict[str, Any]]:
    """IPA pressed at 0 s, LOX at 5 s, both mains open 30-32.5 s at known flows, vent at 50 s. Every PT reads
    off by a constant, and each venturi's dP by a bit more (as the real ones do)."""
    t = np.arange(-30, 60, 1 / rate)
    flowing = (t >= 30) & (t < 32.5)
    mdot = {"LOX": 1.5, "IPA": 1.7}
    tank = np.where(t >= 0, 400.0, 0.0)
    sagged = (t >= 30) & (t < 34)       # the tanks are still down just after the valves shut
    lox_tank = np.where(t >= 5, np.where(sagged, 360.0, 400.0), 0.0)
    ipa_tank = np.where(sagged, 360.0, tank)
    lox_tank[t >= 50] = ipa_tank[t >= 50] = 0.0
    q = {leg: m ** 2 / (2 * RHO * A_TUBE ** 2) / PSI for leg, m in mdot.items()}
    k_up, k_dn = {"LOX": 3.0, "IPA": 2.5}, {"LOX": 5.0, "IPA": 4.0}
    cda = {"LOX": 3.5e-5, "IPA": 4.8e-5}
    man = {leg: np.where(flowing, (mdot[leg] / cda[leg]) ** 2 / (2 * RHO) / PSI, 0.0) for leg in mdot}
    inlet = {"LOX": lox_tank - np.where(flowing, k_up["LOX"] * q["LOX"], 0.0),
             "IPA": ipa_tank - np.where(flowing, k_up["IPA"] * q["IPA"], 0.0)}
    for leg in mdot:      # the manifold reads the inlet minus the downstream loss, which sets k_down
        man[leg] = np.where(flowing, inlet[leg] - k_dn[leg] * q[leg], 0.0)
    dp = {"LOX": np.where(flowing, venturi_dp(1.5, 9 / 32, 0.964), 0.0), "IPA": np.where(flowing, venturi_dp(1.7, 5 / 16, 0.989), 0.0)}
    off = dict(lt=4.0, li=-3.0, lth=1.0, ii=-1.0, ith=3.0, lm=-1.5, im=-4.0)
    jet = sum(mdot[leg] * np.sqrt(2 * np.clip(man[leg], 0, None) * PSI / RHO) for leg in mdot) / 4.448
    data = make(["LOX Tank Top [psi]", "LOX Venturi Inlet [psi]", "LOX Venturi Throat [psi]", "IPA Venturi Inlet [psi]",
                 "IPA Venturi Throat [psi]", "LOX Manifold [psi]", "IPA Manifold [psi]", "Combustion Chamber [lbs]", "Test Time [s]"], t,
                lt=lox_tank + off["lt"], li=inlet["LOX"] + off["li"], lth=inlet["LOX"] - dp["LOX"] + off["lth"],
                ii=inlet["IPA"] + off["ii"], ith=inlet["IPA"] - dp["IPA"] + off["ith"], lm=man["LOX"] + off["lm"],
                im=man["IPA"] + off["im"], lc=jet + 7.0, tt=t)
    return data, dict(mdot=mdot, man=man, cda=cda, k_up=k_up, k_dn=k_dn, jet=jet)


def test_cold_flow_measures_each_flow():
    analysis = BY_NAME["Cold flow"]
    data, truth = cold_flow_data()
    values = values_for(analysis, data, run_model=False)
    m = analysis.measure(data, values)
    kinds = sorted((round(t, 2), a, v) for t, a, v in m["events"])
    assert kinds == [(-0.05, "open", "IPA press"), (4.95, "open", "LOX press"), (29.95, "open", "IPA main"),
                     (29.95, "open", "LOX main"), (32.45, "close", "IPA main"), (32.45, "close", "LOX main")]
    assert m["t_end"] == pytest.approx(49.95)
    rows = {r["leg"]: r for r in analysis.flow_table(m, values)}
    for leg in ("LOX", "IPA"):
        r = rows[leg]
        assert r["mdot"] == pytest.approx(truth["mdot"][leg], rel=1e-6)
        assert r["k_up"] == pytest.approx(truth["k_up"][leg], rel=1e-3)
        assert r["k_down"] == pytest.approx(truth["k_dn"][leg], rel=1e-3)
        assert r["cda"] == pytest.approx(truth["mdot"][leg] / np.sqrt(2 * RHO * r["manifold"] * PSI), rel=1e-9)
    assert rows["LOX"]["load_cell"] == pytest.approx(rows["LOX"]["jet"] + rows["IPA"]["jet"], rel=1e-3)
    result = analysis.run(data, values)
    assert len(result.table) == 3
    assert any("Valve timeline found" in n for n in result.notes)


def test_press_valves_shut_when_no_tank_climbs_back():
    """A flow with the press valves shut: the tanks stay down after the mains shut, until the press opens at 45 s"""
    analysis = BY_NAME["Cold flow"]
    data, _ = cold_flow_data()
    t = data.t - 30
    for col in ("LOX Tank Top [psi]", "IPA Venturi Inlet [psi]"):
        i = data.labels.index(col)
        down = (t >= 34) & (t < 45)       # the made-up data already sags 30-34 s
        data.values[down, i] -= 40.0        # held at the sagged pressure
        rise = (t >= 45) & (t < 50)
        data.values[rise, i] -= 40.0 * (1 - (t[rise] - 45) / 5)
    values = values_for(analysis, data, run_model=False)
    events = analysis.measure(data, values)["events"]
    press = [(round(e[0], 1), e[1]) for e in events if e[2] == "LOX press"]
    assert press[1] == (29.9, "close") and press[2][1] == "open" and 44.0 < press[2][0] < 46.0


def test_a_file_with_several_tests_is_split_on_test_time():
    """A folder of per-test exports, combined: the Test Time starts again at each test"""
    from dataclasses import replace
    analysis = BY_NAME["Cold flow"]
    one, truth = cold_flow_data()
    second = replace(one, time=one.time + (one.time[-1] - one.time[0]) + 0.1)
    both = replace(one, time=np.concatenate([one.time, second.time]), values=np.vstack([one.values, second.values]))
    values = values_for(analysis, both, run_model=False)
    tests = analysis.tests_for(both, values)
    assert [t.info["rows"] for t in tests] == [(0, len(one.time)), (len(one.time), 2 * len(one.time))]
    for i in range(2):
        result = analysis.run(both, values, i)
        assert result.summary[0][0] == "Test"
        flows = {row[0]: float(row[3]) for row in result.table[1:]}
        assert flows == pytest.approx(truth["mdot"], rel=1e-3)
    assert len(analysis.tests_for(one, values_for(analysis, one, run_model=False))) == 1


def test_timeline_text_round_trip_and_blowdowns():
    events = [(0.0, "open", "IPA press"), (8.5, "open", "LOX press"), (59.0, "open", "LOX main"), (61.5, "close", "LOX main")]
    assert parse_timeline(format_timeline(events)) == events
    with pytest.raises(Exception, match="can't read"):
        parse_timeline("10 opne LOX main")
    # a long flow is a blowdown: both press valves shut when it starts
    t = np.arange(0, 60, 0.1)
    tank = {"LOX": np.where(t > 2, 300.0, 0.0), "IPA": np.where(t > 1, 300.0, 0.0)}
    man = {"LOX": np.where((t > 20) & (t < 40), 50.0, 0.0), "IPA": np.zeros_like(t)}
    events, flows, _, _ = detect_timeline(t, tank, man)
    assert (20.05, "close", "LOX press") in [(round(a, 2), b, c) for a, b, c in events]


def test_log_with_a_clock_column_and_test_time(tmp_path):
    """Stand logs from Oct 2026 on have 'Local Time CDT (UTC-5)' (text) and 'Test Time (s)' columns"""
    path = tmp_path / "Test01_2026-10-24_16-38-23_DAQ_T7_Pro.csv"
    t = np.arange(0, 3, 0.1)
    write_daq_log(path, START, t, ["LOX Tank Top [psi]", "Combustion Chamber [lbs]"], np.column_stack([t, 2 * t]))
    text = path.read_text().splitlines()
    text[-len(t) - 1] += ",Local Time CDT (UTC-5),Test Time (s)"
    for i in range(len(t)):
        text[-len(t) + i] += f",2026-10-24 16:37:53.{i:03d},{t[i] - 30:.4f}"
    path.write_text("\r\n".join(text) + "\r\n")
    f = log_reader.open_file(path)
    assert f.ok and f.daq == "T7 Pro"
    assert f.columns == [("LOX Tank Top", "psi"), ("Combustion Chamber", "lbs"), ("Test Time", "s")]
    times, values = log_reader.read_table(f)
    np.testing.assert_allclose(times, START + t)
    np.testing.assert_allclose(values[:, 2], t - 30)
    assert dataset.load(path).labels[-1] == "Test Time [s]"


@pytest.mark.skipif(not HAS_MODEL, reason="external/system-model isn't checked out (git submodule update --init)")
def test_system_model_runs_the_cold_flow():
    analysis = BY_NAME["Cold flow"]
    data, truth = cold_flow_data()
    values = values_for(analysis, data, calibration="Both")
    result = analysis.run(data, values)
    assert not any("failed" in n or "not run" in n for n in result.notes), result.notes
    names = [s.label for p in result.plots for s in p.series]
    assert "LOX flow, model (calibrated)" in names and "LOX flow, model (nominal)" in names
    # the calibrated model, held at the synthetic tank pressures, flows in the right range (not a fit: the data is made up)
    setup = analysis.model_setup(analysis.measure(data, values), values, analysis.measure(data, values)["events"],
                                 cm.Calibration(**cm_calibrated()))
    pred = cm.predict(setup)
    flowing = (pred.t > 30.5) & (pred.t < 32.3)
    assert 0.8 < pred.channels["LOX flow"][flowing].mean() < 2.0
    assert pred.channels["LOX flow"][pred.t < 29].max() < 0.01


def cm_calibrated():
    from core.analyses.cold_flow import CALIBRATED
    return CALIBRATED


@pytest.mark.skipif(not HAS_MODEL, reason="external/system-model isn't checked out (git submodule update --init)")
def test_droop_forms():
    r = 296.8
    assert cm.droop_for(cm.Calibration(), r) is None                    # the model's own chart droop
    vol = cm.droop_for(cm.Calibration(regulator_droop=70.0), r)
    mass = cm.droop_for(cm.Calibration(regulator_droop=2.0, regulator_droop_form="mass"), r)
    chart = cm.droop_for(cm.Calibration(regulator_droop=0.3, regulator_droop_form="chart"), r)
    assert isinstance(vol, cm.VolumeFlowDroop) and isinstance(mass, cm.MassFlowDroop) and chart is not None
    p_in, p_set = (1500.0 + 14.7) * PSI, (300.0 + 14.7) * PSI
    assert mass(p_in, 0.005, p_set) == pytest.approx(10.0 * PSI)        # 2 psi per g/s x 5 g/s
    # the same mass flow is a bigger volume flow at a lower setpoint, so the volume droop is bigger there
    assert vol(p_in, 0.005, p_set) > vol(p_in, 0.005, 2 * p_set) > 0
    assert 0 < chart(p_in, 0.005, p_set) < chart(p_in, 0.05, p_set)


@pytest.mark.skipif(not HAS_MODEL, reason="external/system-model isn't checked out (git submodule update --init)")
def test_hotfire_with_no_calibration_is_the_model_itself():
    m = cm._import_model()
    sp = m.stand_cfg.to_psig(m.stand_cfg.StandSpec().regulator_setpoint)     # the model's default setpoint
    ours, s_ours = cm.run_hotfire(sp, cm.Calibration(), burn_time=3.0)
    spec = replace(m.stand_cfg.StandSpec(), calibration=m.stand_cfg.StandCalibration.none())
    theirs = m.stand.run_hotfire(m.ENGINES["Flamingo-2"], m.stand_cfg.HotfireTest("3 s burn", 3.0), spec)
    assert s_ours["pc_mean"] == pytest.approx(m.stand.stats(theirs)["pc_mean"], rel=1e-9)


@pytest.mark.skipif(not HAS_MODEL, reason="external/system-model isn't checked out (git submodule update --init)")
def test_calibrated_matches_the_models_own_calibrated_stand():
    """CALIBRATED on the design values is the stand calibration the system model carries by default"""
    m = cm._import_model()
    spec = m.stand_cfg.StandSpec()
    assert m.stand_cfg.to_psig(spec.regulator_setpoint) == pytest.approx(812.0)      # the calibrated setpoint
    ours, s_ours = cm.run_hotfire(m.stand_cfg.to_psig(spec.regulator_setpoint), cm.Calibration(**CALIBRATED),
                                  burn_time=3.0)
    theirs = m.stand.run_hotfire(m.ENGINES["Flamingo-2"], m.stand_cfg.HotfireTest("3 s burn", 3.0), spec)
    s_theirs = m.stand.stats(theirs)
    for k in ("pc_mean", "lox_tank", "ipa_tank", "mdot_lox", "mdot_ipa"):
        assert s_ours[k] == pytest.approx(s_theirs[k], rel=1e-9), k
