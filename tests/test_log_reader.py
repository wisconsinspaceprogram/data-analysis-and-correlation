import numpy as np
import pytest

from core import log_reader
from tests.helpers import write_daq_log, write_ecu_rx

START = 1774820137.6717515


def test_daq_log_is_read_with_its_clock(tmp_path):
    t = np.arange(0, 10, 0.1) + 0.05
    v = np.column_stack([t * 2, t * 3, -t])
    path = write_daq_log(tmp_path / "2026-03-29_16-35-37_DAQ_T7.csv", START, t,
                         ["Combustion Chamber [C]", "Combustion Chamber [C]", "LOX Tank Top [psi]"], v)
    f = log_reader.open_file(path)
    assert f.ok and f.kind == "DAQ" and f.daq == "T7" and f.has_clock
    # Two sensors with the same name and unit get told apart, like V4.5 does
    assert f.columns == [("Combustion Chamber", "C"), ("Combustion Chamber #2", "C"), ("LOX Tank Top", "psi")]
    assert f.start == pytest.approx(START + 0.05)
    assert f.end == pytest.approx(START + t[-1])
    times, values = log_reader.read_table(f)
    np.testing.assert_allclose(times, START + t)
    np.testing.assert_allclose(values, v)


def test_any_file_name_works_and_a_cut_off_last_line_is_left_out(tmp_path):
    t = np.arange(0, 5, 0.5)
    path = write_daq_log(tmp_path / "my test.csv", START, t, ["A [psi]"], t[:, None], cut_last_line=True)
    f = log_reader.open_file(path)
    assert f.ok and f.kind == "DAQ" and f.daq == "DAQ"
    times, _ = log_reader.read_table(f)
    np.testing.assert_allclose(times, START + t[:-1])


def test_plain_csv_like_the_old_combined_files(tmp_path):
    path = tmp_path / "Combined Hotfire Data.csv"
    path.write_text("time (s),lox tank top [c],combustion chamber [lbs],ipa manifold [psi]\n"
                    "0.0,20.5,1.0,3.0\n0.1,20.6,1.5,3.5\n0.2,20.7,2.0,4.0\n")
    f = log_reader.open_file(path)
    assert f.ok and f.kind == "PLAIN" and not f.has_clock
    # Lower case names and units from pandas are tidied up so they match the logs
    assert f.columns == [("LOX Tank Top", "C"), ("Combustion Chamber", "lbs"), ("IPA Manifold", "psi")]
    t, v = log_reader.read_table(f)
    np.testing.assert_allclose(t, [0.0, 0.1, 0.2])
    np.testing.assert_allclose(v[:, 0], [20.5, 20.6, 20.7])


def test_plain_csv_with_empty_cells_and_rows_out_of_order(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text("Time (s),Thrust [N],Fit [C]\n1.0,10,\n0.0,5,1.5\n2.0,20,2.5\n")
    f = log_reader.open_file(path)
    assert f.ok and f.kind == "PLAIN"
    t, v = log_reader.read_table(f)
    np.testing.assert_allclose(t, [0.0, 1.0, 2.0])
    assert np.isnan(v[1, 1]) and v[2, 0] == 20


def test_not_a_data_file(tmp_path):
    path = tmp_path / "notes.csv"
    path.write_text("name,comment\nvalve,sticky\n")
    assert not log_reader.open_file(path).ok


def ecu_rows():
    states36 = ",".join(["0"] * 36)
    states24 = ",".join(["1"] + ["0"] * 23)
    return [
        ("10:12:26.91", "{4,-5,1,0,0,1,1,-50,0,0,0,-50,0,-50,-50,-50,-50,-50,-50,-50,-50,-50,-50,-50,{1," + states36 + "}"),  # ran together
        ("10:12:27.12", "{5,873.29,77.61,74.98,73.90}"),
        ("10:12:27.18", "{6,20.56,21.62,20.06,21.50,19.75,21.19,19.87,21.56}"),
        ("10:12:29.05", "{1," + states36 + "}"),
        ("10:12:29.12", "{2," + states36 + "}"),
        ("10:12:29.14", "{3,8.15}"),
        ("10:12:29.20", "{4," + states24 + "}"),
        ("10:16:19.34", "{3,8.{5,878.18,78.89,76.93,75.56}"),  # ran together, the old script read 8.0 V
        ("10:16:20.00", "{2,0,0,0}"),  # cut short
        ("10:16:21.13", "{3,8.10}"),
        ("10:16:22.00", "{{3,8.05}"),
    ]


def test_ecu_rx_with_36_valves_and_its_own_sensors(tmp_path):
    names = [f"Valve_{i}" for i in range(21)] + ["LOX Main"] + [f"Valve_{i}" for i in range(22, 36)]
    path = write_ecu_rx(tmp_path / "2026-04-23_10-12-25_ECU_RX.csv", names, ecu_rows())
    f = log_reader.open_file(path)
    assert f.ok and f.kind == "ECU_RX" and len(f.valve_names) == 36
    data = log_reader.read_ecu(f)
    t, volts = data.sensors[("ECU Battery", "V")]
    np.testing.assert_allclose(volts, [8.15, 8.10, 8.05])
    assert data.sensors[("ECU PT 0", "psi")][1][0] == pytest.approx(873.29)
    assert data.sensors[("ECU TC 1", "C")][1][0] == pytest.approx(20.06)
    assert data.sensors[("ECU TC 1 Cold Junction", "C")][1][0] == pytest.approx(21.50)
    assert len(data.commanded) == 36  # the V4.5 reader only took exactly 24 valves
    assert data.position[0] == [(pytest.approx(f.clock_time("10:12:29.20")), 1)]


def test_scan_folder_leaves_out_plain_files_and_combined_files_next_to_their_sources(tmp_path):
    from core import combine

    t = np.arange(0, 3, 0.5)
    a = write_daq_log(tmp_path / "2026-03-29_16-35-37_DAQ_T7.csv", START, t, ["A [psi]"], t[:, None])
    b = write_daq_log(tmp_path / "2026-03-29_16-48-06_DAQ_T7.csv", START, t + 3, ["A [psi]"], t[:, None])
    (tmp_path / "old.csv").write_text("time (s),a [psi]\n0,1\n1,2\n")
    combined = combine.combine_logs([a, b])
    found = {f.path.name for f in log_reader.scan_folder(tmp_path)}
    assert found == {a.name, b.name}
    a.unlink()
    b.unlink()
    assert {f.path.name for f in log_reader.scan_folder(tmp_path)} == {combined.name}
