"""Loading data for the analyses: a whole file (or a folder of logs) in memory, with its channels by name."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from core import combine, log_reader


class DataError(Exception):
    pass


def label(name, unit):
    return f"{name} [{unit}]" if unit else name


@dataclass
class Dataset:
    path: Path
    kind: str  # DAQ, PLAIN or ECU_RX / ECU_TX
    time: np.ndarray  # unix times for logs, the file's own seconds for plain CSVs
    columns: list  # [(name, unit)]
    values: np.ndarray  # (rows, columns)
    has_clock: bool
    ecu: object = None  # log_reader.EcuData for ECU files
    notes: list = field(default_factory=list)

    @property
    def labels(self):
        return [label(n, u) for n, u in self.columns]

    @property
    def t(self):
        """Seconds since the first sample"""
        return self.time - self.time[0] if len(self.time) else self.time

    def column(self, channel_label):
        try:
            return self.values[:, self.labels.index(channel_label)]
        except ValueError:
            raise DataError(f"'{channel_label}' is not a channel of {self.path.name}") from None

    def unit_of(self, channel_label):
        return self.columns[self.labels.index(channel_label)][1]

    def clock(self, t_since_start):
        """'2026-03-29 17:21:05' for a time in seconds since the first sample, or '' without a clock"""
        if not self.has_clock or not len(self.time):
            return ""
        return datetime.fromtimestamp(self.time[0] + t_since_start).strftime("%Y-%m-%d %H:%M:%S")

    def date(self):
        if not self.has_clock or not len(self.time):
            return ""
        return datetime.fromtimestamp(self.time[0]).strftime("%m/%d/%y")

    def describe(self):
        if self.kind.startswith("ECU"):
            return f"{self.path.name}: ECU log, {len(self.columns)} sensor channels"
        span = self.t[-1] if len(self.time) else 0
        when = f", starts {self.clock(0)}" if self.has_clock else ", no clock time (plain CSV)"
        return f"{self.path.name}: {len(self.time):,} rows, {len(self.columns)} channels, {span:,.1f} s{when}"


def header_only(path):
    """A Dataset with the channels of a log but no rows, to see which channels it has"""
    f = log_reader.open_file(Path(path))
    return Dataset(Path(path), f.kind, np.zeros(0), list(f.columns), np.zeros((0, len(f.columns))), f.has_clock)


def load(path, close_gaps=False, cancelled=lambda: False, progress=lambda text: None, pick=None):
    """A CSV file, or a folder of DAQ logs that are combined first (the combined file is saved in the folder).

    A folder with logs of several DAQs gives one combined file per DAQ. pick([(daq, path)]) can then choose the
    one to use (or None); without a choice it's an error that names the files."""
    path = Path(path)
    notes = []
    if path.is_dir():
        progress(f"Combining the logs in {path.name}...")
        try:
            outputs = combine.combine_folder(path, close_gaps=close_gaps, cancelled=cancelled)
        except combine.CombineError as e:
            raise DataError(str(e)) from None
        chosen = outputs[0] if len(outputs) == 1 else (pick(outputs) if pick else None)
        if chosen is None:
            names = ", ".join(f"{daq}: {p.name}" for daq, p in outputs)
            raise DataError(f"this folder has logs from more than one DAQ, so they were combined into one file per DAQ ({names}). Pick one of those files.")
        daq, path = chosen
        notes.append(f"Combined the {daq} logs of the folder into {path.name}")
        if len(outputs) > 1:
            others = ", ".join(p.name for d, p in outputs if d != daq)
            notes.append(f"Used the {daq} logs because they have this analysis's channels (also written: {others})")
    if not path.exists():
        raise DataError(f"{path} doesn't exist")

    progress(f"Reading {path.name}...")
    f = log_reader.open_file(path)
    if not f.ok:
        raise DataError(f"can't read {path.name}: {f.error}")
    if f.kind in ("ECU_RX", "ECU_TX"):
        ecu = log_reader.read_ecu(f)
        columns = list(ecu.sensors)
        return Dataset(path, f.kind, np.zeros(0), columns, np.zeros((0, len(columns))), True, ecu=ecu, notes=notes)
    t, v = log_reader.read_table(f, cancelled)
    if len(t) < 2:
        raise DataError(f"{path.name} has fewer than 2 rows of numbers")
    return Dataset(path, f.kind, t, f.columns, v, f.has_clock, notes=notes)


def find_channel(labels, units, *keyword_sets):
    """The first channel whose unit is one of units (any unit if None) and whose name has all the words of a
    keyword set, trying the sets in order. None if nothing fits."""
    parsed = []
    for text in labels:
        name, _, unit = text.rpartition(" [")
        if not _:
            name, unit = text, ""
        parsed.append((text, name.lower(), unit.rstrip("]")))
    wanted = None if units is None else {u.lower() for u in ([units] if isinstance(units, str) else units)}
    for words in keyword_sets:
        for text, name, unit in parsed:
            if (wanted is None or unit.lower() in wanted) and all(w in name for w in words):
                return text
    return None
