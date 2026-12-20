"""Reads the CSV files for the Data tab and the analyses.

Based on the Data tab reader of the 2025 Half Badger test stand app (V4.5), extended so it reads every CSV we
make, not only files with the test stand's file names:

- DAQ logs: a sensor table, "Start Time: <unix time>" and a "Time (s),Name [unit],..." row, then the samples.
  Combined files written by core.combine have the same header, so they are read the same way.
- ECU logs (ECU_RX / ECU_TX): the valve names, "#======#", then rows that start with the time of day.
- Plain CSVs: a header row followed by number rows, with the time in seconds in the first column, like the
  older "Combined ... Data.csv" files and the thrust curves the Analysis tab exports. These have no clock
  time, so they are opened one file at a time and shown in seconds.

A test day can be several GB, so whole files are never all held in memory for plotting. The first time a
table file is needed it is read once and reduced to a small min/max summary, which is saved in CACHE_DIR.
Long time spans are drawn from the summaries. Once the span is short enough, the real samples are read.
"""

import bisect
import csv
import hashlib
import os
import re
import time
from collections import Counter, OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

CACHE_DIR = Path.home() / ".wisp_data_analysis_cache"  # not next to the data, so git and OneDrive ignore it
SUMMARY_ROWS = 1000  # min/max groups per file
MAX_RAW_ROWS = 400_000  # per DAQ, spans with more samples than this use the summaries
MAX_FILES_IN_MEMORY = 12
CHUNK_BYTES = 1_000_000  # parsed in small pieces so the rest of the app keeps running
SUMMARY_VERSION = 3  # change this when the summaries are made differently
GAP_SECONDS = 2.0  # lines are broken where a DAQ had no data for longer than this
HEAD_BYTES = 65536  # the headers have to be in this much of the start of a file
TAIL_BYTES = 8192

# The test stand app's file names. Anything after the kind (like _SEQUENCE_<name> or _COMBINED) is allowed.
FILE_NAME = re.compile(r"(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)_(DAQ_T7_Pro|DAQ_T7|DAQ_U6|ECU_RX|ECU_TX)((?:_[A-Za-z0-9-]+)*)\.csv$", re.I)
SEQUENCE = re.compile(r"_SEQUENCE_([A-Za-z0-9-]+)")
DAQ_NAMES = {"DAQ_T7": "T7", "DAQ_T7_PRO": "T7 Pro", "DAQ_U6": "U6"}
EVENTS_FILE = "*_SEQ_EVENTS.csv"  # written by the test stand app's sequence_executer
SKIP_FOLDERS = {"__pycache__", "node_modules", "site-packages"}

# Readings outside of these can only be an unplugged or broken sensor. They are left out of the plots,
# otherwise one loose wire squashes everything else. The files still have them, and the analyses get them.
POSSIBLE = {"psi": (-100.0, np.inf), "C": (-270.0, 1400.0)}

# Units are matched without caring about case (older combined files have "[c]"), and written like this
UNITS = {u.lower(): u for u in ("psi", "psia", "psig", "C", "K", "F", "lbs", "lbf", "N", "kN", "V", "A", "mA", "kPa", "Pa", "MPa", "bar",
                                "kg/s", "g/s", "lb/s", "kg", "g", "s", "ms", "W", "kW", "J", "%", "m", "mm", "in", "Hz")}
ACRONYMS = {"lox", "ipa", "copv", "gn2", "ln2", "n2", "ecu", "pt", "tc", "daq", "qd", "he"}

# The viewer can set this to a function that returns True while it should not read (left from the test
# stand app, where reading waited for a running sequence)
is_busy = lambda: False


class Cancelled(Exception):
    pass


def normalize_unit(unit: str) -> str:
    unit = unit.strip()
    return UNITS.get(unit.lower(), unit)


def pretty_name(name: str) -> str:
    """'lox tank top' -> 'LOX Tank Top'. Only for names written all in lower case, like pandas wrote them."""
    name = name.strip()
    if name != name.lower():
        return name
    return " ".join(w.upper() if w in ACRONYMS else w[:1].upper() + w[1:] for w in name.split(" "))


def parse_columns(titles):
    """[(name, unit)] from header cells like 'LOX Tank Top [psi]'"""
    columns = []
    for title in titles:
        title = title.strip()
        # pandas writes a second 'combustion chamber [c]' column as 'combustion chamber [c].1'
        found = re.match(r"(.*?)\s*\[(.*)\](?:\.\d+)?$", title)
        name, unit = (found[1], normalize_unit(found[2])) if found else (title, "")
        if not found:  # 'Test Time (s)': a unit in brackets, only when it's one we know
            found = re.match(r"(.*?)\s*\(([^()]*)\)$", title)
            if found and found[2].strip().lower() in UNITS:
                name, unit = found[1], normalize_unit(found[2])
        name = pretty_name(name) or f"Column {len(columns) + 1}"
        # Two sensors can have the same location and unit, like two thermocouples on the chamber
        taken = [c[0] for c in columns if c[1] == unit]
        number = 2
        while name in taken:
            name = f"{name.removesuffix(f' #{number - 1}')} #{number}"
            number += 1
        columns.append((name, unit))
    return columns


def _row_kind(line: bytes):
    """('numbers' or 'text' or 'empty', number of cells) of a CSV row. A row of numbers may have empty cells,
    a text row (a header) has at least one cell that isn't a number."""
    cells = line.strip().split(b",")
    numbers = text = 0
    for cell in cells:
        cell = cell.strip()
        if not cell:
            continue
        try:
            float(cell)
            numbers += 1
        except ValueError:
            text += 1
    return ("text" if text else "numbers" if numbers else "empty"), len(cells)


class LogFile:
    """One CSV file. kind is DAQ, ECU_RX, ECU_TX or PLAIN, and ok is False if it isn't something we can read."""

    def __init__(self, path: Path):
        self.path = Path(path)
        stat = self.path.stat()
        self.key = (str(self.path), stat.st_size, stat.st_mtime_ns)
        self.size = stat.st_size
        match = FILE_NAME.search(self.path.name)
        self.name_kind = match[2].upper() if match else ""
        sequence = SEQUENCE.match(match[3]) if match else None
        self.sequence = sequence[1] if sequence else ""
        self.name_time = datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S") if match else None
        self.kind = ""
        self.daq = ""  # which DAQ the samples are from. Files of the same DAQ are drawn as one line per sensor.
        self.columns = []  # [(name, unit)], numeric columns only
        self.usecols = None  # cells of a row that are read (time first), None = all of them
        self.width = 0  # cells in a row
        self.valve_names = []
        self.combined_from = []  # file names, for files written by core.combine
        self.gaps_closed = False
        self.data_start = 0  # byte where the rows begin
        self.unix_start = 0.0  # time 0 of the Time (s) column, 0 for plain CSVs
        self.start = self.end = 0.0  # time of the first and last row
        self.row_bytes = 100
        self.error = ""
        try:
            self.ok = self._read_ends()
        except (OSError, ValueError, IndexError) as e:
            self.ok, self.error = False, str(e)
        if not self.ok and not self.error:
            self.error = "no rows that can be read"

    @property
    def is_table(self):
        """A table of numbers with the time in the first column"""
        return self.kind in ("DAQ", "PLAIN")

    @property
    def has_clock(self):
        """True if the times are unix times, so the file lines up with the other logs"""
        return self.kind != "PLAIN"

    @property
    def rows(self):
        return (self.size - self.data_start) / self.row_bytes

    def _read_ends(self):
        """Headers plus the first and last row, without reading the rest"""
        with open(self.path, "rb") as f:
            head = f.read(HEAD_BYTES)
            f.seek(max(0, self.size - TAIL_BYTES))
            tail = f.read()

        start = re.search(rb"Start Time: *([\d.]+)", head)
        mark = head.find(b"\nTime (s)")
        if start is not None and mark >= 0:
            self.kind = "DAQ"
            row = head.find(b"\n", mark + 1)
            if row < 0:
                return False
            self.unix_start = float(start[1])
            titles = head[mark + 1 : row].decode("utf-8", "replace").strip().split(",")[1:]
            while titles and not titles[-1].strip():
                titles.pop()  # a comma at the end of the row
            self.columns = parse_columns(titles)
            self.data_start = row + 1
            named = re.search(rb"\nDAQ: *([^\r\n]+)", head)
            if self.name_kind in DAQ_NAMES:
                self.daq = DAQ_NAMES[self.name_kind]
            elif named:
                self.daq = named[1].decode("utf-8", "replace").strip()
            else:
                self.daq = "DAQ"
            sources = re.search(rb"\nCombined From: *([^\r\n]*)", head)
            if sources:
                self.combined_from = [s.strip() for s in sources[1].decode("utf-8", "replace").split(";") if s.strip()]
            self.gaps_closed = re.search(rb"\nGaps Closed: *(yes|true)", head, re.I) is not None
        elif b"#======#" in head:
            mark = head.find(b"#======#")
            row = head.find(b"\n", mark)
            if row < 0:
                return False
            self.valve_names = [l.split(",", 1)[1].strip() for l in head[:mark].decode("utf-8", "replace").splitlines() if "," in l]
            self.data_start = row + 1
            if self.name_kind in ("ECU_RX", "ECU_TX"):
                self.kind = self.name_kind
            else:
                rows = head[self.data_start :].split(b"\n")[:50]
                self.kind = "ECU_TX" if any(COMMAND.match(r.strip().partition(b",")[2].decode("utf-8", "replace")) for r in rows) else "ECU_RX"
            if self.name_time is None:
                self.name_time = datetime.fromtimestamp(self.path.stat().st_mtime)
        else:
            self.kind = "PLAIN"
            self.daq = self.path.stem
            lines = head.split(b"\n")
            whole = len(head) == self.size  # then the last line is whole too
            offset = 0
            for i, line in enumerate(lines[:200]):
                if i + 1 < len(lines) - (0 if whole else 1):  # the next line has to be whole
                    kind, width = _row_kind(line)
                    next_kind, next_width = _row_kind(lines[i + 1])
                    if kind == "text" and width >= 2 and next_kind == "numbers" and next_width == width:
                        titles = [c.decode("utf-8", "replace") for c in line.strip().split(b",")]
                        self.columns = parse_columns(titles[1:])
                        self.data_start = offset + len(line) + 1
                        break
                offset += len(line) + 1
            else:
                return False
            if not self.columns:
                return False

        rows = head[self.data_start :].split(b"\n")
        self._find_text_columns(rows[:20])
        # The very last line may be cut off if the app was closed while writing
        last_lines = [l for l in tail[: tail.rfind(b"\n")].split(b"\n") if b"," in l]
        if self.size <= self.data_start or not last_lines:
            return False
        self.start = self._first_time(rows[:20])
        self.end = self._first_time(reversed(last_lines[-20:]))
        if self.start is None or self.end is None:
            return False
        self.end = max(self.start, self.end)
        self.row_bytes = max(1, len(last_lines[-1]) + 1)
        return True

    def _find_text_columns(self, rows):
        """Newer stand logs have a clock column ('Local Time CDT (UTC-5)', '2026-10-24 16:37:53.784'). Columns
        whose cells aren't numbers are left out, so the rest of the row can be read."""
        self.width = len(self.columns) + 1
        for row in rows:
            cells = row.strip().split(b",")
            if len(cells) < 2:
                continue
            while len(cells) > self.width and not cells[-1].strip():
                cells.pop()
            text = set()
            for i, cell in enumerate(cells[1 : self.width], start=1):
                try:
                    float(cell)
                except ValueError:
                    if cell.strip():
                        text.add(i)
            if text:
                self.usecols = [i for i in range(self.width) if i not in text]
                self.columns = [c for i, c in enumerate(self.columns, start=1) if i not in text]
            return

    def _first_time(self, rows):
        for row in rows:
            if b"," not in row:
                continue
            try:
                return self.row_time(row)
            except (ValueError, IndexError):
                continue
        return None

    def row_time(self, row: bytes):
        stamp = row.split(b",", 1)[0].strip()
        if self.is_table:
            return self.unix_start + float(stamp)
        return self.clock_time(stamp.decode())

    def clock_time(self, stamp: str):
        """ECU rows only have the time of day, the date comes from the file name"""
        h, m, s = stamp.split(":")
        assert self.name_time is not None   # set when the file is opened
        day = self.name_time.replace(hour=0, minute=0, second=0, microsecond=0)
        t = day + timedelta(hours=int(h), minutes=int(m), seconds=float(s))
        if t < self.name_time - timedelta(hours=12):
            t += timedelta(days=1)  # ran past midnight
        return t.timestamp()


# ---------------------------------------------------------------- finding files and runs
_known_files = {}  # key -> LogFile, so a refresh only reads new or changed files


def open_file(path) -> LogFile:
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _known_files:
        _known_files[key] = LogFile(path)
    return _known_files[key]


def _csv_paths(folder):
    """Every CSV in the folder and its subfolders, leaving out hidden folders like .venv and .git"""
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_FOLDERS)
        for name in sorted(names):
            if name.lower().endswith(".csv") and not name.endswith("_SEQ_EVENTS.csv"):
                yield Path(root) / name


def scan_folder(folder, include_plain=False):
    """Every log file, also in subfolders. Ones without any rows have ok = False, and start and end = 0.

    Plain CSVs have no clock time, so they can't be put on the folder's time line and are left out unless
    include_plain. A combined file is left out when the files it was made from are in the same folder, so the
    same samples aren't drawn twice."""
    files = []
    for path in _csv_paths(folder):
        try:
            files.append(open_file(path))
        except OSError as e:
            print(f"[DATA] skipped {path.name}: {e}")
    present = {(f.path.parent, f.path.name) for f in files}
    kept = []
    for f in files:
        if f.kind == "PLAIN" and not include_plain:
            continue
        if f.combined_from and any((f.path.parent, name) in present for name in f.combined_from):
            continue
        kept.append(f)
    return kept


def count_plain(folder):
    return sum(1 for p in _csv_paths(folder) if open_file(p).kind == "PLAIN")


def find_runs(files):
    """Groups the _SEQUENCE_ files into runs: [(name, start, end)], newest first"""
    runs = []
    by_name = {}
    for f in files:
        if f.sequence and f.name_time is not None:
            by_name.setdefault(f.sequence, []).append(f)

    for name, group in by_name.items():
        # Each run starts exactly one ECU_TX file, so they separate repeated runs of the same sequence,
        # even when the file is empty because no commands were sent
        run_starts = sorted(f.name_time.timestamp() for f in group if f.kind == "ECU_TX")
        current = None
        for f in sorted((f for f in group if f.ok), key=lambda f: f.start):
            part = bisect.bisect_right(run_starts, f.name_time.timestamp() + 0.5)
            if current is None or part != current[3] or f.start - current[2] > 60:
                current = [name, f.start, f.end, part]
                runs.append(current)
            current[2] = max(current[2], f.end)
    return sorted(((r[0], r[1], r[2]) for r in runs), key=lambda r: r[1], reverse=True)


def find_pyro_fires(files):
    """Times of hotfires that weren't logged as a sequence. Pyros within a minute of each other count as one."""
    times = []
    for f in files:
        if f.ok and f.kind == "ECU_TX" and not f.sequence:
            times += [t for t, _, what in read_ecu(f).commands if what == "fire"]
    fires = []
    for t in sorted(times):
        if not fires or t - fires[-1] > 60:
            fires.append(t)
    return fires[::-1]


def find_days(files):
    days = set()
    for f in files:
        if f.ok and f.has_clock:
            days.add(datetime.fromtimestamp(f.start).strftime("%Y-%m-%d"))
            days.add(datetime.fromtimestamp(f.end).strftime("%Y-%m-%d"))
    return sorted(days, reverse=True)


def read_sequence_events(folder, t0, t1):
    """[(time, sequence name, event, detail)] from the files the test stand app's sequence_executer writes"""
    events = []
    if folder is None:
        return events
    for path in sorted(Path(folder).rglob(EVENTS_FILE)):
        try:
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    try:
                        if len(row) >= 4 and t0 <= float(row[0]) <= t1:
                            events.append((float(row[0]), row[1], row[2], row[3]))
                    except ValueError:
                        pass  # header
        except OSError as e:
            print(f"[DATA] skipped {path.name}: {e}")
    return sorted(events)


# ---------------------------------------------------------------- table files (DAQ and plain)
_raw = OrderedDict()  # key -> (times, values), the most recently used files
_summaries = {}  # key -> (times, values)


def _parse_chunk(lines, width, usecols=None):
    """Rows of `width` cells as numbers. With usecols, only those cells (the others are text, like a clock column)."""
    out_width = len(usecols) if usecols else width
    try:
        table = np.loadtxt(lines, delimiter=",", ndmin=2, usecols=usecols)
        if table.shape[1] == out_width:
            return table
    except ValueError:
        pass
    good = []  # a damaged row, keep the others
    for line in lines:
        cells = line.strip().split(b",")
        while len(cells) > width and not cells[-1].strip():
            cells.pop()  # a comma at the end of the row
        if len(cells) != width:
            continue
        if usecols:
            cells = [cells[i] for i in usecols]
        try:
            good.append([float(v) if v.strip() else np.nan for v in cells])
        except ValueError:
            pass
    return np.array(good, dtype=float).reshape(-1, out_width)


def read_table(f: LogFile, cancelled=lambda: False):
    """(times, values) with every sample of the file, nothing left out. Times are unix times for logs, and the
    first column as it is for plain CSVs. Sorted by time."""
    width = f.width or len(f.columns) + 1
    parts = []
    with open(f.path, "rb") as file:
        file.seek(f.data_start)
        rest = b""
        while True:
            while is_busy():
                if cancelled():
                    raise Cancelled
                time.sleep(0.1)
            if cancelled():
                raise Cancelled
            data = file.read(CHUNK_BYTES)
            if not data:
                break
            data = rest + data
            end = data.rfind(b"\n") + 1
            rest = data[end:]
            lines = [l for l in data[:end].split(b"\n") if l.strip()]
            if lines:
                part = _parse_chunk(lines, width, f.usecols)
                if len(part):
                    parts.append(part)
            time.sleep(0.001)  # let the other threads run
        # Anything left in `rest` is a last line without a line end. It may have been cut off while it was
        # being written, with a number cut short, so it is left out.

    table = np.concatenate(parts) if parts else np.zeros((0, len(f.columns) + 1))
    table = table[np.isfinite(table[:, 0])]
    t = table[:, 0] + f.unix_start
    v = table[:, 1:]
    if np.any(np.diff(t) < 0):  # rows out of order, like two runs pasted together
        order = np.argsort(t, kind="stable")
        t, v = t[order], v[order]
    return t, v


def read_raw(f: LogFile, cancelled=lambda: False):
    """read_table, with the impossible readings (see POSSIBLE) made nan. Kept in memory for the plots."""
    if f.key in _raw:
        _raw.move_to_end(f.key)
        return _raw[f.key]
    t, v = read_table(f, cancelled)
    for i, (_, unit) in enumerate(f.columns):
        if unit in POSSIBLE:
            low, high = POSSIBLE[unit]
            column = v[:, i]
            column[(column < low) | (column > high)] = np.nan
    result = (t, v)
    _raw[f.key] = result
    while len(_raw) > MAX_FILES_IN_MEMORY:
        _raw.popitem(last=False)
    return result


def read_summary(f: LogFile, cancelled=lambda: False):
    """Same shape as read_raw, but only the min and max of each group of rows"""
    if f.key in _summaries:
        return _summaries[f.key]

    cache = CACHE_DIR / (hashlib.sha1(repr((f.key, SUMMARY_VERSION)).encode()).hexdigest() + ".npz")
    try:
        with np.load(cache) as saved:
            result = (saved["t"], saved["v"])
    except Exception:
        t, v = read_raw(f, cancelled)
        first = np.arange(0, len(t), max(1, int(np.ceil(len(t) / SUMMARY_ROWS))))
        result = _min_max(t, v, first) if len(t) else (t, v)
        try:
            CACHE_DIR.mkdir(exist_ok=True)
            np.savez(cache, t=result[0], v=result[1])
        except OSError as e:
            print(f"[DATA] couldn't save a summary: {e}")
    _summaries[f.key] = result
    return result


def _min_max(t, v, first):
    """Two rows per group: every channel's min and max, in the order that follows the trend"""
    last = np.append(first[1:], len(t)) - 1
    low, high = np.fmin.reduceat(v, first), np.fmax.reduceat(v, first)
    rising = v[first] <= v[last]
    out = np.empty((2 * len(first), v.shape[1]))
    out[0::2] = np.where(rising, low, high)
    out[1::2] = np.where(rising, high, low)
    return np.column_stack([t[first], t[last]]).ravel(), out


def thin(t, v, t0, t1, points):
    """Down to about `points` rows between t0 and t1, keeping the min and max so spikes still show"""
    if len(t) <= points or t1 <= t0:
        return t, v
    slot = np.floor((t - t0) / (2 * (t1 - t0) / points))
    return _min_max(t, v, np.flatnonzero(np.diff(slot, prepend=slot[0] - 1)))


def _find_gaps(t, in_pairs=False, seconds=GAP_SECONDS):
    """Times where the data stops for longer than `seconds`. Summary rows come in pairs (start and end of
    a group), so there only the step from one pair to the next counts."""
    after = np.flatnonzero(np.diff(t) > seconds) + 1
    if in_pairs:
        after = after[after % 2 == 0]
    return t[after - 1]


def _break_at(t, y, gaps):
    """A nan makes the plot leave a gap instead of drawing a line across missing data"""
    at = np.unique(np.searchsorted(t, gaps, side="right"))
    at = at[(at > 0) & (at < len(t))]
    if len(at) == 0:
        return t, y
    return np.insert(t, at, t[at - 1] + 1e-6), np.insert(y, at, np.nan)


def load_channels(files, t0, t1, points=3000, cancelled=lambda: False, progress=lambda done, total: None):
    """{(daq, name, unit): (times, values)} for t0 to t1, and True if these are the real samples.

    Channels of one DAQ share the same times when points is None (no thinning)."""
    table_files = [f for f in files if f.ok and f.is_table and f.end >= t0 and f.start <= t1]
    rows = {}
    for f in table_files:
        part = (min(t1, f.end) - max(t0, f.start)) / max(f.end - f.start, 1e-9)
        rows[f.daq] = rows.get(f.daq, 0) + f.rows * min(1.0, max(0.0, part))

    pieces = {}
    gaps, ends = {}, {}  # per DAQ
    all_raw = True
    for done, f in enumerate(sorted(table_files, key=lambda f: f.start)):
        progress(done, len(table_files))
        raw = points is None or rows[f.daq] <= MAX_RAW_ROWS
        all_raw = all_raw and raw
        t, v = read_raw(f, cancelled) if raw else read_summary(f, cancelled)
        # One extra row on each side so the line reaches the edge of the plot
        a = max(0, np.searchsorted(t, t0) - 1)
        b = np.searchsorted(t, t1, side="right") + 1
        if not raw:
            a, b = a - a % 2, b + b % 2  # keep the pairs whole
        t, v = t[a:b], v[a:b]
        if len(t) == 0:
            continue
        gaps.setdefault(f.daq, []).extend(_find_gaps(t, in_pairs=not raw))
        if f.daq in ends and t[0] - ends[f.daq] > GAP_SECONDS:
            gaps[f.daq].append(ends[f.daq])
        ends[f.daq] = t[-1]
        for i, (name, unit) in enumerate(f.columns):
            pieces.setdefault((f.daq, name, unit), []).append((t, v[:, i : i + 1]))

    out = {}
    for key, parts in pieces.items():
        t = np.concatenate([p[0] for p in parts])
        v = np.concatenate([p[1] for p in parts])
        if points is not None:
            if np.any(np.diff(t) < 0):  # files that overlap
                order = np.argsort(t, kind="stable")
                t, v = t[order], v[order]
            t, v = thin(t, v, t0, t1, points)
            out[key] = _break_at(t, v[:, 0], gaps.get(key[0], []))
        else:
            out[key] = (t, v[:, 0])
    return out, all_raw


# ---------------------------------------------------------------- ECU files
class EcuData:
    """What one ECU file has in it"""

    def __init__(self):
        self.commands = []  # (time, index, "open" / "close" / "fire"), ECU_TX
        self.commanded = {}  # valve index -> [(time, 0 or 1)], only where it changes
        self.position = {}  # valve index -> [(time, percent open)], only where it changes
        self.sensors = {}  # (name, unit) -> (times, values): battery, and the PTs and thermocouples on the ECU


_ecu = {}  # key -> EcuData

COMMAND = re.compile(r"\{(\d+),([123])\}$")
COMMAND_NAMES = {"1": "open", "2": "close", "3": "fire"}
MESSAGE = re.compile(r"\{+(\d+),([^{}]*)\}$")  # {kind,values}. Lines where two messages ran together are skipped.
STATE_KINDS = ("1", "2", "4")  # commanded, reported open / closed, position


def _most_common_length(entries):
    lengths = Counter(len(values) for _, values in entries)
    return lengths.most_common(1)[0][0] if lengths else 0


def _changes(entries, length):
    """Per valve: [(time, value)] only where the value changes"""
    tracks = {}
    for t, values in entries:
        if len(values) != length:
            continue  # a line that was cut short
        for i, value in enumerate(values):
            track = tracks.setdefault(i, [])
            if not track or track[-1][1] != value:
                track.append((t, value))
    return tracks


def read_ecu(f: LogFile) -> EcuData:
    if f.key in _ecu:
        return _ecu[f.key]

    data = EcuData()
    states = {k: [] for k in STATE_KINDS}  # kind -> [(time, values)] when the message changed
    battery = []
    sensor_rows = {"5": [], "6": []}  # ECU pressure transducers, ECU thermocouples (hot, cold junction pairs)
    last = {}

    with open(f.path, "r", encoding="utf-8", errors="replace") as file:
        file.seek(f.data_start)
        for n, line in enumerate(file):
            if n % 2000 == 0:
                while is_busy():
                    time.sleep(0.1)
            stamp, _, message = line.strip().partition(",")
            message = message.strip()
            if f.kind == "ECU_TX":
                match = COMMAND.match(message)
                if match:
                    try:
                        data.commands.append((f.clock_time(stamp), int(match[1]), COMMAND_NAMES[match[2]]))
                    except ValueError:
                        pass
                continue

            match = MESSAGE.match(message)
            if not match:
                continue
            kind, body = match[1], match[2]
            if kind in STATE_KINDS and last.get(kind) == body:
                continue  # nothing changed, which is nearly every line
            try:
                t = f.clock_time(stamp)
                if kind == "3":
                    battery.append((t, float(body)))
                elif kind in STATE_KINDS:
                    states[kind].append((t, tuple(int(v) for v in body.split(","))))
                    last[kind] = body
                elif kind in sensor_rows:
                    sensor_rows[kind].append((t, tuple(float(v) for v in body.split(","))))
            except ValueError:
                pass  # garbled line

    commanded = _changes(states["1"], _most_common_length(states["1"]))
    reported = _changes(states["2"], _most_common_length(states["2"]))
    position = _changes(states["4"], _most_common_length(states["4"]))
    if not any(position.values()):  # older ECU code has no position for every valve, only open or closed
        position = {i: [(t, 100 * value) for t, value in track] for i, track in reported.items()}
    data.commanded, data.position = commanded, position

    if battery:
        b = np.array(battery)
        data.sensors[("ECU Battery", "V")] = (b[:, 0], b[:, 1])
    for kind, rows in sensor_rows.items():
        length = _most_common_length(rows)
        rows = [r for r in rows if len(r[1]) == length]
        if not rows:
            continue
        t = np.array([r[0] for r in rows])
        values = np.array([r[1] for r in rows])
        if kind == "5":
            for i in range(length):
                data.sensors[(f"ECU PT {i}", "psi")] = (t, values[:, i])
        elif length % 2 == 0:
            for i in range(length // 2):
                data.sensors[(f"ECU TC {i}", "C")] = (t, values[:, 2 * i])
                data.sensors[(f"ECU TC {i} Cold Junction", "C")] = (t, values[:, 2 * i + 1])
        else:
            for i in range(length):
                data.sensors[(f"ECU TC {i}", "C")] = (t, values[:, i])
    _ecu[f.key] = data
    return data


def _hold(track, t0, t1):
    """Turns [(time, value)] of changes into step line points from t0 to t1"""
    x, y = [], []
    for t, value in track:
        if t > t1:
            break
        if t <= t0:
            x, y = [t0], [value]
            continue
        if y:
            x.append(t)
            y.append(y[-1])
        x.append(t)
        y.append(value)
    if y:
        x.append(t1)
        y.append(y[-1])
    return np.array(x, dtype=float), np.array(y, dtype=float)


def _ecu_files(files, t0, t1):
    span = [f for f in files if f.ok and f.kind in ("ECU_RX", "ECU_TX") and f.end >= t0 and f.start <= t1]
    return sorted(span, key=lambda f: f.start)


def load_ecu(files, t0, t1):
    """Valve commands and valve states between t0 and t1: (events, valves)"""
    events = []  # (time, valve name, "open" / "close" / "fire")
    commanded, position = {}, {}  # valve index -> [(time, value)]
    names = {}
    for f in _ecu_files(files, t0, t1):
        data = read_ecu(f)
        for i, name in enumerate(f.valve_names):
            names[i] = name
        for t, index, what in data.commands:
            if what == "fire":
                events.append((t, f"Pyro {index}", what))
            else:
                name = f.valve_names[index] if index < len(f.valve_names) else f"Valve {index}"
                events.append((t, name, what))
                # The time it was sent, which is more exact than the ECU's next status message
                commanded.setdefault(index, []).append((t, 1 if what == "open" else 0))
        for i, track in data.commanded.items():
            commanded.setdefault(i, []).extend(track)
        for i, track in data.position.items():
            position.setdefault(i, []).extend(track)

    valves = []
    for i in sorted(set(commanded) | set(position)):
        com = sorted(commanded.get(i, []))
        pos = [(t, p if p > -50 else np.nan) for t, p in sorted(position.get(i, []), key=lambda p: p[0])]  # -50 is no reply
        named = not re.match(r"(Valve_\d+|Not Connected|)$", names.get(i, ""))
        used = (named and any(np.isfinite(p) for _, p in pos)) or any(e[1] == names.get(i) for e in events)
        if used:
            valves.append({"index": i, "name": names.get(i, f"Valve {i}"), "commanded": _hold(com, t0, t1), "position": _hold(pos, t0, t1)})

    events = sorted(e for e in events if t0 <= e[0] <= t1)
    return events, valves


def load_ecu_sensors(files, t0, t1, points=3000):
    """{("ECU", name, unit): (times, values)} for the battery and the ECU's own sensors, between t0 and t1"""
    pieces = {}
    for f in _ecu_files(files, t0, t1):
        for (name, unit), (t, v) in read_ecu(f).sensors.items():
            pieces.setdefault(("ECU", name, unit), []).append((t, v))
    out = {}
    for key, parts in pieces.items():
        t = np.concatenate([p[0] for p in parts])
        v = np.concatenate([p[1] for p in parts])
        order = np.argsort(t, kind="stable")
        t, v = t[order], v[order]
        # The ECU sends these every few seconds, so a gap is a stop of several times the usual spacing
        usual = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        gaps = _find_gaps(t, seconds=max(GAP_SECONDS, 5 * usual))
        a = max(0, np.searchsorted(t, t0) - 1)
        b = np.searchsorted(t, t1, side="right") + 1
        t, v = t[a:b], v[a:b]
        if len(t) == 0:
            continue
        if key[2] in POSSIBLE:
            low, high = POSSIBLE[key[2]]
            v = np.where((v < low) | (v > high), np.nan, v)
        tt, vv = thin(t, v[:, None], t0, t1, points)
        out[key] = _break_at(tt, vv[:, 0], gaps)
    return out
