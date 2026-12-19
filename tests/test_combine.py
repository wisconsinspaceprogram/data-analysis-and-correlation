import numpy as np
import pytest

from core import combine, log_reader
from tests.helpers import write_daq_log

START = 1770680791.6524289
COLUMNS = ["LOX Venturi Inlet [psi]", "LOX Venturi Throat [psi]"]


def session(tmp_path, start, pieces, step=0.1, prefix="2026-02-09"):
    """Log files of one logging session: the time carries on from file to file"""
    paths = []
    t0 = 0.08
    for n, length in enumerate(pieces):
        t = t0 + np.arange(int(round(length / step))) * step
        name = f"{prefix}_{17 + len(list(tmp_path.glob('*.csv'))):02d}-00-00_DAQ_T7.csv"
        paths.append(write_daq_log(tmp_path / name, start, t, COLUMNS, np.column_stack([t, -t])))
        t0 = t[-1] + step
    return paths


def test_combined_file_keeps_the_header_and_real_times(tmp_path):
    first = session(tmp_path, START, [10, 10])
    second = session(tmp_path, START + 100, [5])  # logging restarted 100 s later, times start at 0 again
    out = combine.combine_logs(first + second)
    f = log_reader.open_file(out)
    assert f.ok and f.kind == "DAQ" and f.daq == "T7"
    assert f.unix_start == START
    assert [c for c in f.columns] == [("LOX Venturi Inlet", "psi"), ("LOX Venturi Throat", "psi")]
    assert f.combined_from == [p.name for p in first + second]
    assert not f.gaps_closed
    t, v = log_reader.read_table(f)
    expected = np.concatenate([log_reader.read_table(log_reader.open_file(p))[0] for p in first + second])
    np.testing.assert_allclose(t, expected, rtol=0, atol=1e-6)  # same unix times as the files themselves
    assert len(t) == 250
    # The sensor table at the top is kept as it was
    head = out.read_text().splitlines()
    assert head[0] == "i,Channel #, Sensor Type, Sensor Location"
    assert head[1] == "0,1,Pressure Transducer,LOX Venturi Inlet"


def test_close_gaps_works_like_the_old_combine(tmp_path):
    files = session(tmp_path, START, [10]) + session(tmp_path, START + 100, [5])
    f = log_reader.open_file(combine.combine_logs(files, close_gaps=True))
    assert f.gaps_closed
    t, _ = log_reader.read_table(f)
    steps = np.diff(t)
    assert steps.max() == pytest.approx(0.1, abs=1e-6)  # no gap: the second file starts one step after the first


def test_files_with_different_columns_are_not_combined(tmp_path):
    a = write_daq_log(tmp_path / "2026-02-09_17-00-00_DAQ_T7.csv", START, np.arange(5.0), COLUMNS, np.zeros((5, 2)))
    b = write_daq_log(tmp_path / "2026-02-09_18-00-00_DAQ_T7.csv", START + 100, np.arange(5.0), ["LOX Venturi Inlet [psi]", "Other [psi]"],
                      np.zeros((5, 2)))
    with pytest.raises(combine.CombineError, match="columns"):
        combine.combine_logs([a, b])


def test_changed_sensor_table_is_not_combined(tmp_path):
    a = write_daq_log(tmp_path / "2026-02-09_17-00-00_DAQ_T7.csv", START, np.arange(5.0), COLUMNS, np.zeros((5, 2)))
    b = write_daq_log(tmp_path / "2026-02-09_18-00-00_DAQ_T7.csv", START + 100, np.arange(5.0), COLUMNS, np.zeros((5, 2)),
                      sensor_types={COLUMNS[0]: "Pressure Transducer 1000 psi"})
    with pytest.raises(combine.CombineError, match="sensor table"):
        combine.combine_logs([a, b])


def test_overlapping_files_of_different_sessions_are_not_combined(tmp_path):
    a = write_daq_log(tmp_path / "a_DAQ.csv", START, np.arange(10.0), COLUMNS, np.zeros((10, 2)))
    b = write_daq_log(tmp_path / "b_DAQ.csv", START + 3, np.arange(5.0, 15.0), COLUMNS, np.zeros((10, 2)))
    with pytest.raises(combine.CombineError, match="overlap"):
        combine.combine_logs([a, b])


def test_overlapping_exports_of_one_session_are_written_once(tmp_path):
    """Per-test exports keep time before the test, which reaches back into the previous export. The overlap is
    the next test's lead-in, so it comes from the next file."""
    t = np.arange(0.0, 30.0, 0.5)
    pieces = [(0.0, 12.0), (8.0, 20.0), (9.0, 11.0), (18.0, 30.0)]  # the third lies inside the second
    paths = []
    for n, (t0, t1) in enumerate(pieces):
        keep = (t >= t0) & (t < t1)
        tag = np.full(keep.sum(), n + 1.0)  # which file a row came from, like a per-test "Test Time"
        paths.append(write_daq_log(tmp_path / f"Test{n + 1:02d}_DAQ_T7.csv", START, t[keep], COLUMNS,
                                   np.column_stack([t[keep], tag])))
    for close_gaps in (False, True):
        f = log_reader.open_file(combine.combine_logs(paths, tmp_path / f"out{close_gaps}.csv", close_gaps=close_gaps))
        time, v = log_reader.read_table(f)
        assert np.allclose(time - START, t)
        assert np.allclose(v[:, 0], t)
        assert np.array_equal(v[:, 1], np.select([t < 8, t < 18], [1.0, 2.0], 4.0))


def test_combine_folder_leaves_out_earlier_combined_files(tmp_path):
    files = session(tmp_path, START, [10, 10])
    out1 = combine.combine_folder(tmp_path)
    out2 = combine.combine_folder(tmp_path)  # again, with the combined file now in the folder
    assert out1 == out2 == [("T7", files[0].with_name(files[0].stem + "_COMBINED.csv"))]
    t, _ = log_reader.read_table(log_reader.open_file(out2[0][1]))
    assert len(t) == 200
