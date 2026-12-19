"""Combines DAQ log files into one file that has the same header as the logs.

The test stand app starts a new log file every ~12 minutes, and a new logging session (with its own
"Start Time") when logging is restarted. The analyses want one file per test day, so the logs of a folder are
put together here. The combined file is a normal DAQ log: the sensor table, "Start Time:", and the
"Time (s),Name [unit],..." row, so the Data tab and the analyses read it like any other log.

The times are kept as real times: the combined file's Start Time is the first file's, and the rows of later
sessions are moved by the difference between the Start Times. Gaps where nothing was logged stay gaps, so the
combined file still lines up with the ECU logs. close_gaps=True instead does what the old notebooks'
combine_csvs did: a file that doesn't carry on within a second of the previous one is moved to start right
after it. The clock time after a closed gap is then wrong, which the header says ("Gaps Closed: yes").

Only files with exactly the same sensor table and column row are combined.

Files of one logging session (the same Start Time) may overlap: the stand app's per-test exports keep ~30 s
before each test, which can reach back into the previous test's file. Those rows are the same samples, so they
are written once: a file gives its rows up to where the next file starts (the overlap is the next test's lead-in,
and only the next file's own columns, like a "Test Time", fit it), and a file that lies inside another one adds
nothing. Files of different sessions that overlap are refused.
"""

import os
from pathlib import Path

from core import log_reader

SEPARATOR = b"#======#"


class CombineError(Exception):
    pass


def _header(f: log_reader.LogFile):
    """(sensor table lines, column row) of a DAQ log, without line ends, to compare files with"""
    with open(f.path, "rb") as file:
        head = file.read(f.data_start)
    lines = [l.rstrip(b"\r") for l in head.split(b"\n")]
    table = []
    for line in lines:
        if line.strip() == SEPARATOR:
            break
        table.append(line)
    column_row = next(l for l in reversed(lines) if l.startswith(b"Time (s)"))
    return table, column_row


def _newline(f: log_reader.LogFile):
    with open(f.path, "rb") as file:
        return b"\r\n" if b"\r\n" in file.read(4096) else b"\n"


def _second_time(f: log_reader.LogFile):
    """Time of the second row, for the time step after the file's last row"""
    with open(f.path, "rb") as file:
        file.seek(f.data_start)
        rows = [r for r in file.read(4096).split(b"\n")[:3] if b"," in r]
    try:
        return f.row_time(rows[1])
    except (IndexError, ValueError):
        return f.start


def check_combinable(files):
    """Raises CombineError if these DAQ logs can't be put in one file"""
    if not files:
        raise CombineError("no DAQ log files to combine")
    for f in files:
        if not f.ok or f.kind != "DAQ":
            raise CombineError(f"{f.path.name} is not a DAQ log with a 'Start Time' and a 'Time (s)' row ({f.error or f.kind})")
        if f.combined_from:
            raise CombineError(f"{f.path.name} is already a combined file")
    daqs = sorted({f.daq for f in files})
    if len(daqs) > 1:
        raise CombineError(f"the files are from different DAQs ({', '.join(daqs)}), combine each DAQ on its own")
    first = files[0]
    first_table, first_columns = _header(first)
    for f in files[1:]:
        table, columns = _header(f)
        if columns != first_columns:
            a = set(first_columns.decode("utf-8", "replace").split(","))
            b = set(columns.decode("utf-8", "replace").split(","))
            raise CombineError(
                f"the columns of {f.path.name} are not the same as {first.path.name}'s. "
                f"Only in {first.path.name}: {sorted(a - b) or '-'}. Only in {f.path.name}: {sorted(b - a) or '-'}. "
                f"(Same columns in a different order also count as different.)"
            )
        if table != first_table:
            raise CombineError(f"the sensor table at the top of {f.path.name} is not the same as {first.path.name}'s (channel numbers or sensor types changed)")
    ordered = sorted(files, key=lambda f: (f.start, -f.end))
    latest = None  # the file that reaches furthest so far
    for f in ordered:
        if latest is not None and f.start < latest.end and f.unix_start != latest.unix_start:
            raise CombineError(f"{latest.path.name} and {f.path.name} overlap in time but are from different logging "
                               f"sessions (different Start Times), is one of them a copy?")
        if latest is None or f.end > latest.end:
            latest = f
    return ordered


def default_output(files):
    first = min(files, key=lambda f: f.start)
    return first.path.with_name(f"{first.path.stem}_COMBINED.csv")


def combine_logs(paths, output=None, close_gaps=False, cancelled=lambda: False):
    """Writes the combined file and returns its path"""
    files = [p if isinstance(p, log_reader.LogFile) else log_reader.open_file(p) for p in paths]
    files = check_combinable(files)
    output = Path(output) if output else default_output(files)
    if any(output.resolve() == f.path.resolve() for f in files):
        raise CombineError(f"the output {output.name} is one of the files being combined")

    first = files[0]
    newline = _newline(first)
    table, column_row = _header(first)
    start0 = first.unix_start
    header = newline.join(table) + newline
    header += SEPARATOR + newline
    header += f"Start Time: {start0!r}".encode() + newline
    header += f"DAQ: {first.daq}".encode() + newline
    header += ("Combined From: " + "; ".join(f.path.name for f in files)).encode("utf-8") + newline
    header += f"Gaps Closed: {'yes' if close_gaps else 'no'}".encode() + newline
    header += SEPARATOR + newline
    header += column_row + newline

    temporary = output.with_name(output.name + ".partial")
    shift = 0.0  # added by closing gaps, in seconds
    last_time = None  # time (s from start0) the next file should start at, when closing gaps
    pieces, reach = [], None  # (file, clock time its rows stop at or None); files inside another are left out
    for f in files:
        if reach is not None and f.end <= reach:
            continue
        if pieces and f.start < pieces[-1][0].end:
            pieces[-1] = (pieces[-1][0], f.start)
        pieces.append((f, None))
        reach = f.end
    try:
        with open(temporary, "wb") as out:
            out.write(header)
            for f, stop in pieces:
                until = None if stop is None else stop - f.unix_start
                offset = f.unix_start - start0
                if close_gaps and last_time is not None:
                    first_time = f.start - start0 + shift
                    if abs(first_time - last_time) > 1:
                        shift += last_time - first_time
                offset += shift
                _copy_rows(f, out, offset, cancelled, until)
                step = _second_time(f) - f.start
                last_time = (f.end + step if stop is None else stop) - start0 + shift
        os.replace(temporary, output)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return output


def _copy_rows(f, out, offset, cancelled, until=None):
    """The rows of f, with offset added to the time, up to (not at) until, a time in the file's own seconds.
    Without an offset or until the bytes are copied as they are."""
    with open(f.path, "rb") as file:
        file.seek(f.data_start)
        rest, done = b"", False
        while True:
            if cancelled():
                raise log_reader.Cancelled
            data = file.read(log_reader.CHUNK_BYTES)
            if not data:
                break  # a last line without a line end may have been cut off while it was written, it is left out
            data = rest + data
            end = data.rfind(b"\n") + 1
            rest = data[end:]
            whole = data[:end]
            if offset == 0 and until is None:
                out.write(whole)
                continue
            lines = []
            for line in whole.split(b"\n"):
                stamp, comma, values = line.partition(b",")
                if not comma:
                    continue
                try:
                    time = float(stamp)
                except ValueError:
                    continue  # damaged row
                if until is not None and time >= until - 1e-5:  # until comes from clock times (~1.8e9 s): rounding
                    done = True
                    break
                lines.append(line if offset == 0 else repr(time + offset).encode() + b"," + values)
            if lines:
                out.write(b"\n".join(lines) + b"\n")
            if done:
                break


def daq_logs_in(folder):
    """The DAQ logs right in this folder (not subfolders), leaving out combined files"""
    files = []
    for path in sorted(Path(folder).glob("*.csv")):
        f = log_reader.open_file(path)
        if f.ok and f.kind == "DAQ" and not f.combined_from:
            files.append(f)
    return files


def combine_folder(folder, close_gaps=False, cancelled=lambda: False):
    """One combined file per DAQ in the folder: [(daq, output path)]. A DAQ with a single file needs no
    combining, its file is given back as it is."""
    files = daq_logs_in(folder)
    if not files:
        raise CombineError(f"no DAQ logs in {folder}")
    by_daq = {}
    for f in files:
        by_daq.setdefault(f.daq, []).append(f)
    out = []
    for daq, group in sorted(by_daq.items()):
        if len(group) == 1:
            out.append((daq, group[0].path))
        else:
            out.append((daq, combine_logs(group, close_gaps=close_gaps, cancelled=cancelled)))
    return out
