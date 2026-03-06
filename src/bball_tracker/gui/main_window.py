"""PySide6 main window — Phase 3 stub."""

from __future__ import annotations

# GUI implementation deferred to Phase 3.
# Will contain: video player widget, detection overlay, shot event table, export button.

try:
    from PySide6.QtWidgets import QMainWindow  # type: ignore[import]
except ImportError:
    raise ImportError("Install the gui extra: pip install 'bball-tracker[gui]'")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Basketball Shot Tracker")
        self.resize(1280, 720)
