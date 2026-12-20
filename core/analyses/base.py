"""What an analysis is, for the Analysis tab.

An analysis says which inputs it wants (params), finds the tests in a dataset (find_tests, for analyses that
split the data into tests) and computes one test's results (run). It returns plain data (Result: numbers to
show, plots as lists of series, files it can export), and the GUI draws that. Nothing in here uses the GUI,
so the analyses can be run and tested without it.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


class AnalysisError(Exception):
    pass


@dataclass
class Param:
    key: str
    label: str
    default: Any = None
    kind: str = "float"  # float, int, text, bool, choice, channel, channels, floats
    help: str = ""
    choices: Optional[list] = None  # for choice
    units: Any = None  # for channel / channels: the units that fit, None for any
    keywords: tuple = ()  # for channel / channels: keyword sets to pick the default channel with
    group: str = ""  # heading in the form
    optional: bool = False  # a channel that may be left empty
    per_file: bool = False  # the GUI remembers the last value for each data file, not for the analysis (like a test's name)


@dataclass
class Series:
    label: str
    x: np.ndarray
    y: Optional[np.ndarray] = None
    style: str = "line"  # line, dashed, dotted, scatter, shade (between y2 and y), vline (lines at the x values)
    y2: Optional[np.ndarray] = None
    color: Optional[tuple] = None  # (r, g, b) 0-255, None to use the next color
    right_axis: bool = False


@dataclass
class Plot:
    title: str
    xlabel: str
    ylabel: str
    series: list
    y2label: str = ""
    compare_key: str = ""  # scatter plots that can keep earlier runs' points to compare against
    height: int = 380


@dataclass
class Test:
    label: str
    info: dict = field(default_factory=dict)


@dataclass
class Export:
    label: str  # button text
    default_name: str
    extension: str  # ".eng", ".csv"
    write: object  # function(path)


@dataclass
class Result:
    summary: list = field(default_factory=list)  # [(name, value text)]
    plots: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    exports: list = field(default_factory=list)
    table: list = field(default_factory=list)  # [header row, rows...] for results with one row per test or channel
    tables: list = field(default_factory=list)  # more tables like `table`, shown after it


class Analysis:
    name = ""
    description = ""
    input = "table"  # table (DAQ log, combined log or plain CSV) or ecu (ECU_RX log)
    uses_tests = False

    def params(self, dataset):
        return []

    def find_tests(self, dataset, values):
        return []

    def tests_for(self, dataset, values):
        """find_tests, remembered for the last dataset and inputs, so picking another test doesn't search again"""
        key = (id(dataset), str(dataset.path), len(dataset.time), repr(sorted(values.items())))
        if getattr(self, "_tests_key", None) != key:
            self._tests = self.find_tests(dataset, values)
            self._tests_key = key
        return self._tests

    def run(self, dataset, values, test_index=0) -> Result:
        raise NotImplementedError


# ---------------------------------------------------------------- reading the form
def parse_floats(text):
    try:
        return [float(v) for v in str(text).replace(";", ",").split(",") if v.strip()]
    except ValueError:
        raise AnalysisError(f"'{text}' should be numbers separated by commas") from None


def parse_values(params, raw):
    """raw values from the form -> checked values, by key"""
    values = {}
    for p in params:
        value = raw.get(p.key, p.default)
        try:
            if p.kind == "float":
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError
            elif p.kind == "int":
                value = int(value)
            elif p.kind == "bool":
                value = bool(value)
            elif p.kind == "floats":
                value = parse_floats(value) if isinstance(value, str) else [float(v) for v in value or []]
            elif p.kind == "channel":
                value = value or ""
                if not value and not p.optional:
                    raise AnalysisError(f"pick a channel for '{p.label}'")
            elif p.kind == "channels":
                value = list(value or [])
            elif p.kind == "choice":
                if value not in p.choices:
                    raise AnalysisError(f"'{p.label}' has to be one of {p.choices}")
            else:
                value = str(value)
        except (TypeError, ValueError):
            raise AnalysisError(f"'{p.label}' should be a {'whole number' if p.kind == 'int' else 'number'}, not '{raw.get(p.key)}'") from None
        values[p.key] = value
    return values


# ---------------------------------------------------------------- small helpers for the analyses
def window(n, start, end):
    """A slice from start to end (both included), kept inside 0..n-1"""
    return slice(max(0, int(start)), min(n, int(end) + 1))


def number(value, digits=4):
    """A number with about `digits` significant digits, and no exponent for ordinary sizes"""
    if value is None or not np.isfinite(value):
        return "-"
    if value != 0 and (abs(value) >= 1e7 or abs(value) < 1e-4):
        return f"{value:.{digits - 1}e}"
    decimals = max(0, digits - 1 - int(np.floor(np.log10(abs(value))))) if value else digits - 1
    return f"{value:,.{decimals}f}"


def baseline(y, core_start, samples):
    """Mean of the `samples` values before core_start (the old scripts' baselines)"""
    a = max(0, core_start - samples)
    return float(np.mean(y[a:core_start])) if core_start > a else float("nan")
