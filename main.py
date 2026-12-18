"""WISP test data viewer and analysis tool. Run with: python main.py"""

import sys
import threading

import dearpygui.dearpygui as dpg

from gui import analysis_tab, data_tab

# Without this, Windows treats the app as "DPI unaware": at 125% scaling it reports a 1920x1080 screen as
# 1536x864 and then stretches the whole window (blurry, and the layout runs off-screen).
DPI_AWARE = True

# Optional text size multiplier, e.g. 1.25 on a 125% laptop if the text feels small
FONT_SCALE = 1.0


def _enable_windows_dpi_awareness():
    if sys.platform != "win32" or not DPI_AWARE:
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware (Win 8.1+)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # system DPI aware (older Windows)
        except Exception:
            pass


def _screen_size(default=(1600, 900)):
    if sys.platform == "win32":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        except Exception:
            pass
    return default


def build():
    with dpg.window(tag="Main Window", label="Main Window", no_title_bar=True, no_move=True):
        with dpg.tab_bar(tag="tab_bar"):
            data_tab.build()
            analysis_tab.build()


def main():
    _enable_windows_dpi_awareness()  # before any window is made
    dpg.create_context()
    build()
    screen_w, screen_h = _screen_size()
    dpg.create_viewport(title="WISP Data Analysis and Correlation", width=min(1800, screen_w), height=min(1000, screen_h - 80),
                        min_width=1000, min_height=600)
    dpg.set_global_font_scale(FONT_SCALE)

    # Loads and draws logs, only does something while the Data tab is open
    data_thread = threading.Thread(target=data_tab.update_thread, daemon=False)
    data_thread.start()

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("Main Window", True)
    dpg.maximize_viewport()
    try:
        dpg.start_dearpygui()
    finally:
        data_tab.close()
        data_thread.join(timeout=5)
        dpg.destroy_context()


if __name__ == "__main__":
    main()
