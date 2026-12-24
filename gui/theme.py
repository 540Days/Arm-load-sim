"""Colours and the style sheet: one dark theme for the whole window, its plots and its 3D view."""

from pathlib import Path

ICONS = Path(__file__).resolve().parent / "icons"

WINDOW = "#17191E"     # main background, and the 3D view
PANEL = "#20232A"      # sidebars, panels, tables
FIELD = "#292D36"      # inputs and dropdowns
LINE = "#383D48"       # borders
EDGE = "#4A5060"       # borders of things you can use
TEXT = "#E6E9EF"
QUIET = "#A0A7B4"
ACCENT = "#4C9AFF"
CURVE = ACCENT
ROW = "#25344D"        # table row for the angle shown
ROW_LINE = "#2B2F38"
GRID = "#30343D"       # plot grid lines
ATTENTION = ("#3A3020", "#F2C46B")

AXIS_COLOURS = {"X": "#F87171", "Y": "#4ADE80", "Z": "#60A5FA"}

# Result: (box background, box text, table text, icon)
STATUS = {
    "Pass": ("#1D3326", "#8EDBA6", "#7FD49A", "pass"),
    "Warning": (*ATTENTION, "#F2C46B", "warning"),
    "Stall": ("#3D2226", "#FF9C9C", "#FF8A8A", "cross"),
    "Fail": ("#3D2226", "#FF9C9C", "#FF8A8A", "cross"),
    "Limit": (FIELD, TEXT, TEXT, "flag"),
}


def status_style(result: str) -> tuple[str, str, str, str]:
    """Colours and icon for a result. A failure always shows as one."""
    return STATUS["Fail" if "Fail" in result else result]


def icon_path(name: str) -> str:
    return (ICONS / f"{name}.svg").as_posix()


STYLE_SHEET = f"""
* {{ font-size: 13px; }}
QMainWindow, QScrollArea, #page, #left {{ background: {WINDOW}; border: none; }}
QMainWindow::separator {{ background: {WINDOW}; width: 4px; height: 4px; }}
QMainWindow::separator:hover {{ background: {ACCENT}; }}
QWidget {{ color: {TEXT}; }}
QLabel, QCheckBox {{ color: {TEXT}; background: transparent; }}
QLabel[quiet="true"] {{ color: {QUIET}; }}
QLabel[heading="true"] {{ color: {QUIET}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QStatusBar {{ background: {PANEL}; color: {QUIET}; border-top: 1px solid {LINE}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {QUIET}; padding: 0 8px; }}

#topBar {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
#appName {{ color: {TEXT}; font-size: 14px; font-weight: 700; letter-spacing: 2px; }}
#groupName {{ color: {QUIET}; font-size: 10px; font-weight: 600; letter-spacing: 1px; }}
#groupLine {{ background: {LINE}; }}
#workflow {{ background: {WINDOW}; border-bottom: 1px solid {LINE}; }}
#guidance {{ color: {QUIET}; }}
QPushButton#step {{ background: transparent; border: none; border-radius: 4px; padding: 2px 8px;
    color: {QUIET}; font-size: 12px; text-align: left; }}
QPushButton#step:hover {{ background: {FIELD}; }}
QPushButton#step:focus {{ border: 1px solid {ACCENT}; padding: 1px 7px; }}
QPushButton#step[state="progress"] {{ color: {TEXT}; }}
QPushButton#step[state="complete"] {{ color: #8EDBA6; }}
#stepArrow {{ color: {LINE}; }}

QDockWidget {{ color: {TEXT}; }}
#dockTitle {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
#dockTitle QLabel {{ color: {QUIET}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
#dockBody {{ background: {PANEL}; }}

QGroupBox {{ background: {PANEL}; border: none; border-top: 1px solid {LINE};
    margin: 0; padding: 28px 0 0 0; color: {QUIET}; font-size: 11px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: border; subcontrol-position: top left; left: 11px; top: 9px; }}
QGroupBox QWidget {{ font-weight: 400; font-size: 13px; }}

QTreeWidget {{ background: {PANEL}; color: {TEXT}; border: none; outline: none; padding: 4px 0; }}
QTreeWidget::item {{ padding: 3px 2px; }}
QTreeWidget::item:hover {{ background: {FIELD}; }}
QTreeWidget::item:selected {{ background: {ROW}; color: {TEXT}; }}

QTabWidget::pane {{ background: {PANEL}; border: none; border-top: 1px solid {LINE}; top: -1px; }}
QTabBar {{ background: {PANEL}; }}
QTabBar::tab {{ background: transparent; color: {QUIET}; border: none; border-bottom: 2px solid transparent;
    min-width: 60px; padding: 6px 12px; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:focus {{ text-decoration: underline; }}

QPushButton {{ background: {FIELD}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 4px; padding: 4px 10px; }}
QPushButton:hover {{ background: #323743; border-color: {EDGE}; }}
QPushButton:pressed {{ background: #3A404D; }}
QPushButton:focus {{ border: 1px solid {ACCENT}; }}
QPushButton:disabled {{ color: #6A7180; border-color: {LINE}; background: {PANEL}; }}
QPushButton:checked {{ background: {ROW}; border-color: {ACCENT}; }}
QPushButton#run {{ background: {ACCENT}; color: #0B1220; border: 1px solid {ACCENT}; font-weight: 600; }}
QPushButton#run:hover {{ background: #6AABFF; }}
QPushButton#run:pressed {{ background: #3A86EA; }}
QPushButton#run:focus {{ border: 1px solid white; }}
QPushButton[link="true"] {{ background: transparent; border: none; color: {ACCENT}; padding: 0; text-align: left; }}
QPushButton[link="true"]:hover {{ text-decoration: underline; }}

QPushButton[compact="true"] {{ font-size: 12px; padding: 3px 7px; }}
QCheckBox[compact="true"] {{ font-size: 12px; spacing: 4px; }}

QComboBox, QDoubleSpinBox {{ background: {FIELD}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 4px;
    padding: 2px 8px; min-height: 18px; max-height: 18px;
    selection-background-color: {ACCENT}; selection-color: #0B1220; }}
QComboBox:hover, QDoubleSpinBox:hover {{ border-color: {EDGE}; }}
QComboBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox:disabled, QDoubleSpinBox:disabled {{ color: #6A7180; background: {PANEL}; border-color: {LINE}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url("{icon_path('down')}"); width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: none; }}
QComboBox QAbstractItemView {{ background: {FIELD}; color: {TEXT}; border: 1px solid {EDGE};
    selection-background-color: {ACCENT}; selection-color: #0B1220; outline: none; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ border: none; background: transparent; width: 22px; }}
QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
QDoubleSpinBox::up-arrow {{ image: url("{icon_path('up')}"); width: 9px; height: 9px; }}
QDoubleSpinBox::down-arrow {{ image: url("{icon_path('down')}"); width: 9px; height: 9px; }}

QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; background: {FIELD};
    border: 1px solid {EDGE}; border-radius: 3px; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{icon_path('check')}"); }}
QCheckBox::indicator:focus {{ border: 1px solid white; }}

#angleBar, #chartFrame {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px; }}
QSlider {{ min-height: 20px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::sub-page:horizontal:disabled {{ background: {LINE}; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; background: {TEXT};
    border: 1px solid {EDGE}; border-radius: 7px; }}
QSlider::handle:horizontal:disabled {{ background: {QUIET}; }}
QSlider::handle:horizontal:focus {{ border: 2px solid {ACCENT}; width: 12px; height: 12px; }}

QTableWidget {{ background: {PANEL}; color: {TEXT}; border: 1px solid {LINE}; border-radius: 4px;
    gridline-color: {LINE}; outline: none; }}
QTableWidget:focus {{ border: 1px solid {ACCENT}; }}
QTableCornerButton::section, QHeaderView {{ background: {PANEL}; border: none; }}
QHeaderView::section {{ background: {PANEL}; color: {QUIET}; border: none;
    border-bottom: 1px solid {LINE}; padding: 3px 9px; font-weight: 600; }}

QPlainTextEdit {{ background: {WINDOW}; color: {QUIET}; border: none;
    font-family: Menlo, Consolas, monospace; font-size: 12px; }}

#viewport {{ background: {WINDOW}; border: 1px solid {LINE}; border-radius: 0; }}
#viewport[active="true"] {{ border-color: {ACCENT}; }}
#hint {{ color: {QUIET}; background: transparent; }}
#heatmapInfo {{ color: {TEXT}; background: rgba(23, 25, 30, 200); border: 1px solid {LINE};
    border-radius: 4px; padding: 6px 8px; font-size: 12px; }}
#outOfDate {{ background: {ATTENTION[0]}; color: {ATTENTION[1]}; border-radius: 4px;
    padding: 6px 11px; font-weight: 600; }}
#summary {{ color: {TEXT}; font-size: 14px; }}
QToolTip {{ background: {FIELD}; color: {TEXT}; border: 1px solid {EDGE}; padding: 4px; }}
QMessageBox, QDialog, QFileDialog {{ background: {PANEL}; }}
QMessageBox QLabel {{ color: {TEXT}; }}
QMenu {{ background: {FIELD}; color: {TEXT}; border: 1px solid {EDGE}; }}
QMenu::item:selected {{ background: {ACCENT}; color: #0B1220; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {EDGE}; border-radius: 4px; min-height: 24px; min-width: 24px; margin: 1px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; height: 0; width: 0; }}
"""
