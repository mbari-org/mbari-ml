"""Look of the review window: fonts, action-button colours and themes.

Mirrors vars-gridview's ``ui/style.py`` (MIT License; see
``THIRD_PARTY_NOTICES.md``) so the two review tools look and read alike:
the same font sizes, the same colours on the same actions (label blue,
verify green, unverify orange, delete red), and the same themes. Themes
offered: "DarkStyle" (QDarkStyle, the default -- what vars-gridview's
DarkStyle uses) and "Default" (Qt's own look). vars-gridview's third,
"DarkBreeze", needs Qt resource files and isn't carried over.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from PySide6 import QtGui, QtWidgets

THEME_DARKSTYLE = "darkstyle"
THEME_DEFAULT = "default"
THEME_OPTIONS: list[tuple[str, str]] = [
    ("DarkStyle", THEME_DARKSTYLE),
    ("Default", THEME_DEFAULT),
]
DEFAULT_THEME = THEME_DARKSTYLE


class UiTypography:
    """Font sizes, as vars-gridview's main window."""

    BASE_POINT_SIZE = 8
    CONTROL_POINT_SIZE = 10
    INFO_PANEL_POINT_SIZE = 12


@dataclass(frozen=True)
class ActionButtonPalette:
    """Colours for the action buttons, as vars-gridview's."""

    label: str = "#085d8e"
    verify: str = "#088e0d"
    unverify: str = "#8e4708"
    delete: str = "#8f0808"
    add_box: str = "#2fa84f"  # mbariml's own: Add New ROI
    add_box_sam3: str = "#1f8a9e"  # mbariml's own: Add ROI with SAM3


ACTION_BUTTON_PALETTE = ActionButtonPalette()


def action_button_style(hex_color: str) -> str:
    """A semantic background colour for an action button (checked: darker)."""
    darker = QtGui.QColor(hex_color).darker(140).name()
    return (
        f"QPushButton {{ background-color: {hex_color}; color: white; }}"
        f"QPushButton:checked {{ background-color: {darker}; }}"
        "QPushButton:disabled { background-color: #455364; color: #9da9b5; }"
    )


def control_font() -> QtGui.QFont:
    """The bold font of the bottom bar's controls."""
    font = QtGui.QFont()
    font.setPointSize(UiTypography.CONTROL_POINT_SIZE)
    font.setBold(True)
    return font


def apply_theme(app: QtWidgets.QApplication, theme: str) -> None:
    """Apply *theme* (a THEME_* id) to the whole application."""
    if str(theme).lower() == THEME_DARKSTYLE:
        os.environ.setdefault("QT_API", "pyside6")  # qdarkstyle's qtpy backend
        import qdarkstyle

        app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api="pyside6"))
        return
    app.setStyleSheet("")


__all__ = [
    "ACTION_BUTTON_PALETTE",
    "DEFAULT_THEME",
    "THEME_DARKSTYLE",
    "THEME_DEFAULT",
    "THEME_OPTIONS",
    "ActionButtonPalette",
    "UiTypography",
    "action_button_style",
    "apply_theme",
    "control_font",
]
