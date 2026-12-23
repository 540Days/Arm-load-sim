"""Colours and the style sheet. The window looks the same in light and dark mode."""

from pathlib import Path

ICONS = Path(__file__).resolve().parent / "icons"

WINDOW = "#f1f1ef"
LINE = "#dcdcd8"
EDGE = "#8f8f89"       # borders of things you can use
TEXT = "#1f1f1c"
QUIET = "#5f5f59"
ACCENT = "#2563EB"
CURVE = "#257de0"
ROW = "#dfecfb"        # table row for the angle shown
ROW_LINE = "#ecece8"
ATTENTION = ("#fdf0d0", "#6b4800")

AXIS_COLOURS = {"X": "#F87171", "Y": "#4ADE80", "Z": "#60A5FA"}

# Result: (box background, box text, table text, icon)
STATUS = {
    "Pass": ("#e3f3e5", "#1c6328", "#1c6b2a", "pass"),
    "Warning": (*ATTENTION, "#7a5200", "warning"),
    "Stall": ("#fbe6e6", "#8f2424", "#a32d2d", "cross"),
    "Fail": ("#fbe6e6", "#8f2424", "#a32d2d", "cross"),
    "Limit": ("#ffffff", TEXT, TEXT, "flag"),
}


def status_style(result: str) -> tuple[str, str, str, str]:
    """Colours and icon for a result. A failure always shows as one."""
    return STATUS["Fail" if "Fail" in result else result]


def icon_path(name: str) -> str:
    return (ICONS / f"{name}.svg").as_posix()


STYLE_SHEET = f"""
* {{ font-size: 13px; }}
QMainWindow, QScrollArea, #page, #left {{ background: {WINDOW}; border: none; }}
QLabel, QCheckBox {{ color: {TEXT}; background: transparent; }}
QLabel[quiet="true"] {{ color: {QUIET}; }}
QStatusBar {{ background: {WINDOW}; color: {QUIET}; border-top: 1px solid {LINE}; }}
QStatusBar::item {{ border: none; }}

QGroupBox {{ background: white; border: 1px solid {LINE}; border-radius: 7px;
    margin: 0; padding: 30px 0 0 0; color: {TEXT}; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: border; subcontrol-position: top left; left: 11px; top: 9px; }}
QGroupBox QWidget {{ font-weight: 400; }}
QGroupBox QGroupBox {{ font-weight: 600; }}

QTabWidget::pane {{ background: white; border: 1px solid {LINE}; border-radius: 7px;
    border-top-left-radius: 0; top: -1px; }}
QTabBar::tab {{ background: #e4e4e0; color: {QUIET}; border: 1px solid {LINE}; border-bottom: none;
    border-top-left-radius: 7px; border-top-right-radius: 7px; min-width: 66px; padding: 6px 12px; margin-right: 3px; }}
QTabBar::tab:selected {{ background: white; color: {TEXT}; font-weight: 600; }}
QTabBar::tab:focus {{ color: {ACCENT}; text-decoration: underline; }}

QPushButton {{ background: #fafaf8; color: {TEXT}; border: 1px solid {EDGE}; border-radius: 6px; padding: 4px 9px; }}
QPushButton:hover {{ background: #f0f0ec; }}
QPushButton:pressed {{ background: #e4e4df; }}
QPushButton:focus {{ border: 2px solid {ACCENT}; padding: 3px 8px; }}
QPushButton:disabled {{ color: #8f8f89; border-color: {LINE}; }}
QPushButton#run {{ background: {ACCENT}; color: white; border: 1px solid {ACCENT}; }}
QPushButton#run:hover {{ background: #1d56d8; }}
QPushButton#run:pressed {{ background: #1a4bbd; }}
QPushButton#run:focus {{ border: 2px solid #0f2f80; }}

QPushButton[compact="true"] {{ font-size: 12px; padding: 4px 6px; }}
QPushButton[compact="true"]:focus {{ padding: 3px 5px; }}
QCheckBox[compact="true"] {{ font-size: 12px; spacing: 4px; }}

QComboBox, QDoubleSpinBox {{ background: white; color: {TEXT}; border: 1px solid {EDGE}; border-radius: 6px;
    padding: 2px 8px; min-height: 18px; max-height: 18px;
    selection-background-color: {ACCENT}; selection-color: white; }}
QComboBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {ACCENT}; padding: 1px 7px; }}
QComboBox:disabled {{ color: {QUIET}; background: #f4f4f2; border-color: {LINE}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url("{icon_path('down')}"); width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: none; }}
QComboBox QAbstractItemView {{ background: white; color: {TEXT}; border: 1px solid {EDGE};
    selection-background-color: {ACCENT}; selection-color: white; outline: none; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ border: none; background: transparent; width: 22px; }}
QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
QDoubleSpinBox::up-arrow {{ image: url("{icon_path('up')}"); width: 9px; height: 9px; }}
QDoubleSpinBox::down-arrow {{ image: url("{icon_path('down')}"); width: 9px; height: 9px; }}

QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; background: white;
    border: 1px solid {EDGE}; border-radius: 4px; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{icon_path('check')}"); }}
QCheckBox::indicator:focus {{ border: 2px solid {ACCENT}; width: 12px; height: 12px; }}
QCheckBox::indicator:checked:focus {{ border: 2px solid #0f2f80; width: 12px; height: 12px; }}

#angleBar, #chartFrame, QTableWidget {{ background: white; border: 1px solid {LINE}; border-radius: 7px; }}
QSlider {{ min-height: 20px; }}
QSlider::groove:horizontal {{ height: 4px; background: #cfcfca; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::sub-page:horizontal:disabled {{ background: #cfcfca; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; background: white;
    border: 1px solid {EDGE}; border-radius: 8px; }}
QSlider::handle:horizontal:focus {{ border: 2px solid {ACCENT}; width: 12px; height: 12px; }}

QTableWidget {{ color: {TEXT}; gridline-color: {LINE}; outline: none; }}
QTableWidget:focus {{ border: 1px solid {ACCENT}; }}
QTableCornerButton::section, QHeaderView {{ background: white; border: none; border-radius: 7px; }}
QHeaderView::section {{ background: white; color: {QUIET}; border: none;
    border-bottom: 1px solid {LINE}; padding: 3px 9px; }}

#viewport {{ background: #252525; border: 2px solid #252525; border-radius: 7px; }}
#viewport[active="true"] {{ border-color: {ACCENT}; }}
#hint {{ color: #c9ced6; background: transparent; }}
#outOfDate {{ background: {ATTENTION[0]}; color: {ATTENTION[1]}; border-radius: 7px;
    padding: 6px 11px; font-weight: 600; }}
QToolTip {{ background: white; color: {TEXT}; border: 1px solid {EDGE}; padding: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #b9b9b3; border-radius: 4px; min-height: 24px; margin: 1px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; height: 0; }}
"""
