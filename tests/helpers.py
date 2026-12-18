"""Writes small log files in the test stand app's formats, for the tests"""

import numpy as np


def write_daq_log(path, start_time, t, columns, values, sensor_types=None, newline="\r\n", cut_last_line=False):
    """A DAQ log like the test stand app's T7 poller writes. columns: ['LOX Tank Top [psi]', ...]"""
    lines = ["i,Channel #, Sensor Type, Sensor Location"]
    for i, column in enumerate(columns):
        location = column.rsplit(" [", 1)[0]
        kind = (sensor_types or {}).get(column, "Pressure Transducer" if column.endswith("[psi]") else "Thermocouple Type K")
        lines.append(f"{i},{i + 1},{kind},{location}")
    lines += ["#======#", f"Start Time: {start_time!r}", "#======#", "Time (s)," + ",".join(columns)]
    for row in np.column_stack([t, values]):
        lines.append(",".join(repr(float(v)) for v in row))
    text = newline.join(lines) + newline
    if cut_last_line:
        text = text[: -len(newline) - 3]  # the app was closed while writing the last row
    path.write_bytes(text.encode())
    return path


def write_ecu_rx(path, valve_names, rows, newline="\r\n"):
    """An ECU_RX log. rows: [(clock time 'HH:MM:SS.ss', message)]"""
    lines = [f"{i},{name}" for i, name in enumerate(valve_names)] + ["#======#"]
    lines += [f"{stamp},{message}" for stamp, message in rows]
    path.write_bytes((newline.join(lines) + newline).encode())
    return path
