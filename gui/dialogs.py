"""File and folder pickers (Dear PyGui's file dialog). Each opens a fresh dialog and calls back with the path."""

from pathlib import Path

import dearpygui.dearpygui as dpg

_TAG = "file_dialog"


def _open(on_path, directory, extensions=(), default_path="", default_filename=""):
    if dpg.does_item_exist(_TAG):
        dpg.delete_item(_TAG)

    def chosen(sender, app_data):
        path = app_data.get("file_path_name", "")
        dpg.delete_item(_TAG)
        if path:
            on_path(Path(path))

    kwargs = {}
    if default_path and Path(default_path).exists():
        kwargs["default_path"] = str(default_path)
    if default_filename:
        kwargs["default_filename"] = default_filename
    with dpg.file_dialog(tag=_TAG, directory_selector=directory, show=True, modal=True, width=800, height=500,
                         callback=chosen, cancel_callback=lambda *_: dpg.delete_item(_TAG), **kwargs):
        for ext in extensions:
            dpg.add_file_extension(ext)


def ask_folder(on_path, default_path=""):
    _open(on_path, True, default_path=default_path)


def ask_open(on_path, extensions=(".csv", ".*"), default_path=""):
    _open(on_path, False, extensions, default_path=default_path)


def ask_save(on_path, default_filename, extension, default_path=""):
    """extension like '.png'. The path given back always ends with it, once."""
    stem = default_filename[: -len(extension)] if default_filename.lower().endswith(extension) else default_filename

    def fixed(path):
        name = path.name
        while name.lower().endswith(extension + extension):
            name = name[: -len(extension)]
        if not name.lower().endswith(extension):
            name += extension
        on_path(path.with_name(name))

    _open(fixed, False, (extension,), default_path=default_path, default_filename=stem)
