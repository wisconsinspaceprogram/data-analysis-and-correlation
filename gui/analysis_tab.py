"""Analysis tab: pick an analysis and a file (or a folder of logs), set the inputs, run it, look at the plots and
export them.

Loading and running happen in a background thread so the window keeps responding. The analyses themselves
are in core.analyses and know nothing about the GUI: this tab builds the input form from their Params and
draws their Results.
"""

import threading
import traceback
from pathlib import Path
from typing import Any

import dearpygui.dearpygui as dpg
import numpy as np

from core import dataset as datasets
from core import plot_export
from core.analyses import ANALYSES, BY_NAME
from core.analyses.base import AnalysisError, Series, parse_values
from core.log_reader import thin
from gui import dialogs, settings

LEFT_WIDTH = 450
MAX_LINE_POINTS = 20000  # longer lines are thinned for drawing (keeping each stretch's min and max)
NONE = "(none)"
RED, YELLOW, GREEN, GREY = (255, 90, 90), (255, 200, 0), (120, 220, 120), (150, 150, 150)
PALETTE = [(70, 160, 255), (255, 110, 80), (110, 220, 110), (250, 210, 60), (200, 130, 255), (0, 210, 210), (255, 150, 200), (190, 190, 190)]

_analysis = BY_NAME.get(settings.get("analysis", ""), ANALYSES[0])
_dataset: Any = None  # core.dataset.Dataset once loaded
_params = []
_widgets = {}  # param key -> tag, or {label: checkbox tag} for channels
_tests = []
_result: Any = None  # core.analyses.base.Result
_kept = {}  # compare_key -> [Series] kept from earlier runs
_busy = False
_memory: dict = settings.get("analysis_values", {})  # analysis name -> {param key: last value}


# ---------------------------------------------------------------- helpers
def _status(text, color=(200, 200, 200)):
    dpg.set_value("an_status", text)
    dpg.configure_item("an_status", color=color)


def _in_background(work):
    """Runs work() in a thread, one at a time, with errors shown in the status line"""
    global _busy
    if _busy:
        _status("Still busy with the last thing, wait for it to finish", YELLOW)
        return
    _busy = True
    dpg.configure_item("an_run", enabled=False)
    dpg.configure_item("an_load", enabled=False)

    def run():
        global _busy
        try:
            work()
        except (AnalysisError, datasets.DataError, ValueError, OSError) as e:
            _status(f"{e}", RED)
        except Exception as e:  # a bug: show it, and print the details for whoever fixes it
            traceback.print_exc()
            _status(f"{type(e).__name__}: {e}", RED)
        finally:
            _busy = False
            dpg.configure_item("an_run", enabled=True)
            dpg.configure_item("an_load", enabled=True)

    threading.Thread(target=run, daemon=True).start()


def _theme(kind, color):
    tag = f"an_theme_{kind}_{color}"
    if not dpg.does_item_exist(tag):
        with dpg.theme(tag=tag):
            with dpg.theme_component(dpg.mvAll):
                if kind == "scatter":
                    dpg.add_theme_color(dpg.mvPlotCol_MarkerFill, color, category=dpg.mvThemeCat_Plots)
                    dpg.add_theme_color(dpg.mvPlotCol_MarkerOutline, color, category=dpg.mvThemeCat_Plots)
                    dpg.add_theme_style(dpg.mvPlotStyleVar_Marker, dpg.mvPlotMarker_Circle, category=dpg.mvThemeCat_Plots)
                    dpg.add_theme_style(dpg.mvPlotStyleVar_MarkerSize, 5, category=dpg.mvThemeCat_Plots)
                elif kind == "shade":
                    dpg.add_theme_color(dpg.mvPlotCol_Fill, (*color, 120), category=dpg.mvThemeCat_Plots)
                    dpg.add_theme_color(dpg.mvPlotCol_Line, (*color, 120), category=dpg.mvThemeCat_Plots)
                else:
                    dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
                    dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 1.0 if kind == "vline" else 1.5, category=dpg.mvThemeCat_Plots)
    return tag


def _screen_color(color, n):
    """The series' color, made light enough to see on the dark background (the PNGs keep the real colors)"""
    if color is None:
        return PALETTE[n % len(PALETTE)]
    if 0.3 * color[0] + 0.59 * color[1] + 0.11 * color[2] < 70:
        return (225, 225, 225)
    return tuple(color)


def _for_screen(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) > MAX_LINE_POINTS and np.all(np.diff(x) >= 0):
        x, v = thin(x, y[:, None], x[0], x[-1], MAX_LINE_POINTS)
        y = v[:, 0]
    return x, y


def _dashes(x, y, dotted=False):
    """Dear PyGui can't draw dashed lines, so dashes are made by leaving gaps (nan) in the line. Only for
    smooth lines like fits, means and model predictions: a long measured line would lose data in the gaps, so
    it stays solid."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) > 6000:
        return x, y
    if len(x) < 200 and len(x) > 1 and np.all(np.diff(x) > 0):
        dense = np.linspace(x[0], x[-1], 200)
        y = np.interp(dense, x, y)
        x = dense
    y = y.copy()
    if dotted:
        block = max(1, len(x) // 120)
        y[(np.arange(len(x)) // block) % 2 == 1] = np.nan
    else:
        block = max(1, len(x) // 40)
        y[(np.arange(len(x)) // block) % 3 == 2] = np.nan
    return x, y


# ---------------------------------------------------------------- the form
def _format(value):
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _channel_choices(p):
    labels = _dataset.labels
    if p.units:
        units = {u.lower() for u in ([p.units] if isinstance(p.units, str) else p.units)}
        fitting = [l for l in labels if _dataset.unit_of(l).lower() in units]
        labels = fitting or labels  # nothing in that unit: offer everything
    return labels


def _build_form():
    global _params
    _widgets.clear()
    dpg.delete_item("an_form", children_only=True)
    dpg.set_value("an_description", _analysis.description)
    dpg.configure_item("an_test_group", show=False)
    _params = []
    if _dataset is None:
        dpg.add_text("Load a file or a folder of logs first.", parent="an_form", color=GREY)
        return
    if _analysis.input == "ecu" and not _dataset.kind.startswith("ECU"):
        dpg.add_text("This analysis needs an ECU_RX log.", parent="an_form", color=YELLOW, wrap=LEFT_WIDTH - 20)
        return
    if _analysis.input == "table" and _dataset.kind.startswith("ECU"):
        dpg.add_text("This analysis needs a DAQ log, a combined log, a folder of logs or a CSV, not an ECU log.", parent="an_form",
                     color=YELLOW, wrap=LEFT_WIDTH - 20)
        return

    _params = _analysis.params(_dataset)
    remembered = dict(_memory.get(_analysis.name, {}).get("values", {}))
    for_file = _memory.get(_analysis.name, {}).get("files", {}).get(str(_dataset.path), {})
    for p in _params:
        if p.per_file:
            remembered.pop(p.key, None)
            if p.key in for_file:
                remembered[p.key] = for_file[p.key]
    group = None
    with dpg.table(parent="an_form", header_row=False, policy=dpg.mvTable_SizingStretchProp):
        dpg.add_table_column(init_width_or_weight=0.55)
        dpg.add_table_column(init_width_or_weight=0.45)
        for p in _params:
            if p.group != group:
                group = p.group
                with dpg.table_row():
                    dpg.add_text(group, color=(150, 190, 255))
                    dpg.add_text("")
            value = p.default
            if p.key in remembered:
                old = remembered[p.key]
                if p.kind == "channel":
                    value = old if old in _dataset.labels else value
                elif p.kind == "channels":
                    kept = [c for c in old if c in _dataset.labels]
                    value = kept if kept else value
                else:
                    value = old
            with dpg.table_row():
                text = dpg.add_text(p.label)
                if p.help:
                    with dpg.tooltip(text):
                        dpg.add_text(p.help, wrap=400)
                tag = f"an_param_{p.key}"
                if p.kind == "channel":
                    items = ([NONE] if p.optional else []) + _channel_choices(p)
                    dpg.add_combo(items, tag=tag, default_value=str(value or (NONE if p.optional else "")), width=-1)
                elif p.kind == "channels":
                    boxes = {}
                    with dpg.group():
                        for label in _channel_choices(p):
                            boxes[label] = dpg.add_checkbox(label=label, default_value=label in (value or []))
                    _widgets[p.key] = boxes
                    continue
                elif p.kind == "bool":
                    dpg.add_checkbox(tag=tag, default_value=bool(value))
                elif p.kind == "choice":
                    dpg.add_combo(p.choices or [], tag=tag, default_value="" if value is None else str(value), width=-1)
                else:
                    dpg.add_input_text(tag=tag, default_value=_format(value), width=-1)
                if p.help:
                    with dpg.tooltip(tag):
                        dpg.add_text(p.help, wrap=400)
                _widgets[p.key] = tag


def _form_values():
    raw = {}
    for p in _params:
        widget = _widgets.get(p.key)
        if widget is None:
            continue
        if p.kind == "channels":
            raw[p.key] = [label for label, box in widget.items() if dpg.get_value(box)]
        else:
            value = dpg.get_value(widget)
            raw[p.key] = "" if value == NONE else value
    return raw


# ---------------------------------------------------------------- loading and running
def _on_pick_analysis(sender, name):
    global _analysis, _result, _tests
    _analysis = BY_NAME[name]
    settings.put("analysis", name)
    _result, _tests = None, []
    _build_form()
    _clear_results("Pick the inputs and press Run.")


def _on_load(sender=None, app_data=None, user_data=None):
    path = dpg.get_value("an_input").strip().strip('"')
    if not path:
        _status("Pick a file or a folder first", YELLOW)
        return
    close_gaps = dpg.get_value("an_close_gaps")

    def work():
        global _dataset, _result, _tests
        _status("Loading...")
        loaded = datasets.load(path, close_gaps=close_gaps, progress=_status, pick=_pick_daq)
        _dataset, _result, _tests = loaded, None, []
        if Path(path).is_dir() and loaded.notes:
            dpg.set_value("an_input", str(loaded.path))  # use the combined file from now on
        settings.put("analysis_input", str(loaded.path))
        with dpg.mutex():
            dpg.set_value("an_data", loaded.describe() + "".join(f"\n{n}" for n in loaded.notes))
            _build_form()
            _clear_results("Pick the inputs and press Run.")
        _status(f"Loaded {loaded.path.name}", GREEN)

    _in_background(work)


def _pick_daq(outputs):
    """Of the combined files of a folder with several DAQs, the one with every channel the analysis needs, if
    only one has them all"""
    if _analysis is None:
        return None
    fits = []
    for daq, path in outputs:
        try:
            params = _analysis.params(datasets.header_only(path))
        except Exception:      # noqa: BLE001 - an analysis that can't look at headers alone just doesn't pick
            return None
        needed = [p for p in params if p.kind == "channel" and not p.optional]
        if needed and all(p.default for p in needed):
            fits.append((daq, path))
    return fits[0] if len(fits) == 1 else None


def _picked_input(path):
    dpg.set_value("an_input", str(path))
    _on_load()


def _on_run(sender=None, app_data=None, user_data=None, test_index=None):
    if _dataset is None:
        _status("Load a file or a folder of logs first", YELLOW)
        return
    if (_analysis.input == "ecu") != _dataset.kind.startswith("ECU"):
        _status("This analysis can't use the loaded file, see the left side", YELLOW)
        return
    raw = _form_values()

    def work():
        global _result, _tests
        values = parse_values(_params, raw)
        index = 0
        if _analysis.uses_tests:
            _status("Finding the tests...")
            tests = _analysis.tests_for(_dataset, values)
            labels = [t.label for t in tests]
            if test_index is not None:
                index = test_index
            elif tests and dpg.get_value("an_test") in labels and [t.label for t in _tests] == labels:
                index = labels.index(dpg.get_value("an_test"))
            _tests = tests
            dpg.configure_item("an_test", items=labels)
            dpg.set_value("an_test", labels[index] if labels else "")
            dpg.configure_item("an_test_group", show=bool(labels))
        _status("Running...")
        result = _analysis.run(_dataset, values, index)
        # Only what differs from the defaults is remembered, so a changed default reaches everyone who left it alone
        memory = _memory.setdefault(_analysis.name, {})
        per_file = {p.key for p in _params if p.per_file}
        changed = {p.key for p in _params if values.get(p.key) != p.default}
        memory["values"] = {k: v for k, v in raw.items() if k not in per_file and k in changed}
        memory.setdefault("files", {})[str(_dataset.path)] = {k: v for k, v in raw.items() if k in per_file and k in changed}
        settings.put("analysis_values", _memory)
        _result = result
        with dpg.mutex():
            _show(result)
        _status(f"Done: {_analysis.name}" + (f", {len(_tests)} tests found" if _analysis.uses_tests else ""), GREEN)

    _in_background(work)


def _on_pick_test(sender, label):
    labels = [t.label for t in _tests]
    if label in labels:
        _on_run(test_index=labels.index(label))


# ---------------------------------------------------------------- results
def _clear_results(text):
    dpg.delete_item("an_summary", children_only=True, slot=1)
    dpg.set_value("an_notes", "")
    dpg.delete_item("an_exports", children_only=True)
    dpg.delete_item("an_right", children_only=True)
    dpg.add_text(text, parent="an_right", color=GREY)


def _show(result):
    dpg.delete_item("an_summary", children_only=True, slot=1)
    for name, value in result.summary:
        with dpg.table_row(parent="an_summary"):
            dpg.add_text(name, color=(170, 170, 170), wrap=int(LEFT_WIDTH * 0.42))
            dpg.add_text(value, wrap=int(LEFT_WIDTH * 0.52))
    dpg.set_value("an_notes", "\n\n".join(result.notes))
    dpg.delete_item("an_exports", children_only=True)
    for export in result.exports:
        dpg.add_button(label=export.label, width=-1, parent="an_exports", callback=lambda s, a, u: _ask_export(u), user_data=export)
    if result.plots:
        dpg.add_button(label="Save all plots as PNG...", width=-1, parent="an_exports", callback=_ask_all_pngs)

    dpg.delete_item("an_right", children_only=True)
    for table in [result.table, *result.tables]:
        if not table:
            continue
        header, *rows = table
        with dpg.table(parent="an_right", header_row=True, borders_innerH=True, borders_outerH=True, borders_innerV=True,
                       borders_outerV=True, policy=dpg.mvTable_SizingStretchProp, row_background=True):
            for column in header:
                dpg.add_table_column(label=column)
            for row in rows:
                with dpg.table_row():
                    for cell in row:
                        dpg.add_text(cell)
        dpg.add_spacer(height=8, parent="an_right")
    for i, plot in enumerate(result.plots):
        _draw_plot(i, plot)


def _draw_plot(i, plot):
    with dpg.group(horizontal=True, parent="an_right"):
        dpg.add_text(plot.title, color=(220, 220, 220))
        dpg.add_button(label="Save PNG...", callback=lambda s, a, u: _ask_png(u), user_data=plot)
        if plot.compare_key:
            dpg.add_button(label="Keep these points", callback=lambda s, a, u: _keep(u), user_data=plot)
            dpg.add_button(label="Clear kept points", callback=lambda s, a, u: _clear_kept(u), user_data=plot)
    right = any(s.right_axis for s in plot.series)
    tag = f"an_plot_{i}"
    with dpg.plot(tag=tag, parent="an_right", height=plot.height, width=-1):
        dpg.add_plot_legend()
        x_axis = dpg.add_plot_axis(dpg.mvXAxis, label=plot.xlabel)
        y_axis = dpg.add_plot_axis(dpg.mvYAxis, label=plot.ylabel)
        y2_axis = dpg.add_plot_axis(dpg.mvYAxis2, label=plot.y2label, opposite=True) if right else None
        series = list(plot.series) + list(_kept.get(plot.compare_key, [])) if plot.compare_key else list(plot.series)
        for n, s in enumerate(series):
            axis = y2_axis if s.right_axis and y2_axis else y_axis
            color = _screen_color(s.color, n)
            if s.style == "vline":
                item = dpg.add_inf_line_series(np.atleast_1d(s.x).astype(float).tolist(), label=s.label, parent=axis)
                dpg.bind_item_theme(item, _theme("vline", color))
            elif s.style == "scatter":
                item = dpg.add_scatter_series(np.asarray(s.x, float).tolist(), np.asarray(s.y, float).tolist(), label=s.label, parent=axis)
                dpg.bind_item_theme(item, _theme("scatter", color))
            elif s.style == "shade":
                x, y = np.asarray(s.x, float), np.asarray(s.y, float)
                item = dpg.add_shade_series(x.tolist(), y.tolist(), y2=np.asarray(s.y2, float).tolist(), label=s.label, parent=axis)
                dpg.bind_item_theme(item, _theme("shade", color))
            else:
                x, y = _for_screen(s.x, s.y)
                if s.style in ("dashed", "dotted"):
                    x, y = _dashes(x, y, dotted=s.style == "dotted")
                item = dpg.add_line_series(x.tolist(), y.tolist(), label=s.label, parent=axis)
                dpg.bind_item_theme(item, _theme("line", color))
        for axis in (x_axis, y_axis, y2_axis):
            if axis:
                dpg.fit_axis_data(axis)


def _keep(plot):
    kept = _kept.setdefault(plot.compare_key, [])
    for s in plot.series:
        if s.style == "scatter":
            color = PALETTE[(len(kept) + 3) % len(PALETTE)]
            kept.append(Series(f"{s.label} (kept)", np.array(s.x), np.array(s.y), style="scatter", color=color))
    _status(f"Kept {len(kept)} sets of points on '{plot.title}', they stay until 'Clear kept points'", GREEN)
    if _result:
        _show(_result)


def _clear_kept(plot):
    _kept.pop(plot.compare_key, None)
    if _result:
        _show(_result)


# ---------------------------------------------------------------- exporting
def _export_folder():
    return settings.get("export_folder", str(_dataset.path.parent) if _dataset else "")


def _remember_folder(path):
    settings.put("export_folder", str(Path(path).parent if Path(path).suffix else path))


def _ask_export(export):
    def save(path):
        _remember_folder(path)

        def work():
            export.write(path)
            _status(f"Saved {path}", GREEN)

        _in_background(work)

    dialogs.ask_save(save, export.default_name, export.extension, _export_folder())


def _ask_png(plot):
    def save(path):
        _remember_folder(path)

        def work():
            plot_export.save_png(plot, path, _kept.get(plot.compare_key, []) if plot.compare_key else [])
            _status(f"Saved {path}", GREEN)

        _in_background(work)

    dialogs.ask_save(save, plot_export.file_name(plot.title), ".png", _export_folder())


def _ask_all_pngs(sender=None, app_data=None, user_data=None):
    result = _result

    def save(folder):
        settings.put("export_folder", str(folder))

        def work():
            for n, plot in enumerate(result.plots):
                _status(f"Saving plot {n + 1} of {len(result.plots)}...")
                plot_export.save_png(plot, Path(folder) / plot_export.file_name(plot.title),
                                     _kept.get(plot.compare_key, []) if plot.compare_key else [])
            _status(f"Saved {len(result.plots)} plots in {folder}", GREEN)

        _in_background(work)

    if result and result.plots:
        dialogs.ask_folder(save, _export_folder())


# ---------------------------------------------------------------- layout
def build():
    with dpg.tab(label="Analysis", tag="analysis_tab"):
        with dpg.group(horizontal=True):
            dpg.add_text("Analysis")
            dpg.add_combo([a.name for a in ANALYSES], tag="an_type", default_value=_analysis.name, width=230, callback=_on_pick_analysis)
            dpg.add_text("Data")
            dpg.add_input_text(tag="an_input", width=520, default_value=settings.get("analysis_input", ""),
                               hint="a CSV, or a folder of DAQ logs to combine", on_enter=True, callback=_on_load)
            start = lambda: str(Path(dpg.get_value("an_input").strip() or ".").parent)
            dpg.add_button(label="File...", callback=lambda: dialogs.ask_open(_picked_input, default_path=start()))
            dpg.add_button(label="Folder...", callback=lambda: dialogs.ask_folder(_picked_input, start()))
            dpg.add_button(label="Load", tag="an_load", callback=_on_load)
            dpg.add_checkbox(label="Close gaps when combining", tag="an_close_gaps", default_value=False)
            with dpg.tooltip("an_close_gaps"):
                dpg.add_text("A folder of logs is combined into one file first. Normally the times stay real, so gaps where nothing was "
                             "logged stay gaps. Closing them moves each file to start right after the one before, like the old "
                             "notebooks did (the clock time after a gap is then wrong).", wrap=400)
        dpg.add_text("", tag="an_status")
        with dpg.group(horizontal=True):
            with dpg.child_window(width=LEFT_WIDTH, height=-1, border=False):
                dpg.add_text(_analysis.description, tag="an_description", wrap=LEFT_WIDTH - 20)
                dpg.add_text("No data loaded", tag="an_data", wrap=LEFT_WIDTH - 20, color=GREY)
                dpg.add_separator()
                dpg.add_group(tag="an_form")
                dpg.add_spacer(height=4)
                dpg.add_button(label="Run", tag="an_run", width=-1, height=30, callback=_on_run)
                with dpg.group(tag="an_test_group", show=False):
                    dpg.add_text("Test to show")
                    dpg.add_combo([], tag="an_test", width=-1, callback=_on_pick_test)
                dpg.add_separator()
                dpg.add_text("Results", color=(150, 190, 255))
                with dpg.table(tag="an_summary", header_row=False, policy=dpg.mvTable_SizingStretchProp):
                    dpg.add_table_column(init_width_or_weight=0.45)
                    dpg.add_table_column(init_width_or_weight=0.55)
                dpg.add_text("", tag="an_notes", wrap=LEFT_WIDTH - 20, color=YELLOW)
                dpg.add_group(tag="an_exports")
            with dpg.child_window(tag="an_right", width=-1, height=-1, border=False):
                dpg.add_text("Load a file or a folder of logs, pick the inputs and press Run.", color=GREY)
    _build_form()
