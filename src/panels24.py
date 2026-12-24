"""Common visual rules for dialogs, pickers, popups and deeper navigation."""

from PySide6.QtCore import QObject, QEvent, Qt, QTranslator, QLibraryInfo, QMargins
from PySide6.QtGui import QPalette, QColor
from PySide6.QtWidgets import *
import ctypes, sys


def sheet(light):
    colors = (
        [
            "#f4f6f9",
            "#ffffff",
            "#f8fafc",
            "#dbeafe",
            "#1e293b",
            "#475569",
            "#cbd5e1",
            "#d97745",
            "#f1f5f9",
            "#dc2626",
        ]
        if light
        else [
            "#101820",
            "#19242d",
            "#25333e",
            "#394e5d",
            "#e2e9ed",
            "#a8bfca",
            "#425664",
            "#e6a274",
            "#263946",
            "#ffb2a1",
        ]
    )
    s = """
 QDialog,QMessageBox,QInputDialog,QFileDialog,QColorDialog {background:$bg;color:$text}
 QDialog QLabel {background:transparent;color:$text}
 QDialog QLabel#title,QDialog QLabel#head {font-size:16px;font-weight:600;letter-spacing:1px;color:$text;padding:4px 0 4px 12px;border-left:3px solid $accent}
 QDialog QLabel#hint {color:$muted;padding:3px 0;line-height:1.35}
 QDialog QLabel#data {padding:12px;background:$panel;border-left:2px solid $line;color:$muted}
 QDialog QPushButton {min-height:18px;padding:9px 14px;background:$field;border:0;border-bottom:1px solid $line}
 QDialog QPushButton:hover,QDialog QToolButton:hover {background:$over;border-bottom:1px solid $accent}
 QDialog QPushButton:focus,QDialog QLineEdit:focus,QDialog QSpinBox:focus,QDialog QDoubleSpinBox:focus,QDialog QComboBox:focus {border-bottom:2px solid $accent}
 QDialog QPushButton:pressed {background:$panel}
 QDialog QPushButton#danger {color:$warn}
 QDialog QPushButton#go,QDialog QPushButton:default,QDialogButtonBox QPushButton:default {background:$gobg;color:$gofg;font-weight:600;border-left:4px solid #e07a47;border-radius:6px}
 QDialog QPushButton#go:hover,QDialog QPushButton:default:hover {background:$gohov}
 QDialog QPushButton:disabled,QDialog QComboBox:disabled {background:$panel;color:$muted}
 QDialog QToolButton {background:$field;border:0;padding:6px}
 QDialog QLineEdit,QDialog QSpinBox,QDialog QDoubleSpinBox,QDialog QComboBox,QDialog QKeySequenceEdit {background:$field;border:0;border-bottom:1px solid $line;min-height:20px;padding:7px 9px;color:$text;selection-background-color:$over;selection-color:$text}
 QDialog QAbstractSpinBox QLineEdit,QDialog QComboBox QLineEdit,QDialog QKeySequenceEdit QLineEdit {background:transparent;padding:0;border:0;min-height:0}
 QDialog QPlainTextEdit,QDialog QTextEdit,QDialog QTreeView,QDialog QListView,QDialog QTableView {background:$panel;alternate-background-color:$field;color:$text;selection-color:$text;selection-background-color:$over;outline:0;border:1px solid $line}
 QDialog QPlainTextEdit,QDialog QTextEdit {padding:12px}
 QDialog QListWidget::item {padding:12px 14px;border-bottom:1px solid $line}
 QDialog QListWidget#faceList::item {padding:0;border-bottom:1px solid $line}
 QDialog QAbstractItemView::item:hover {background:$hover}
 QDialog QAbstractItemView::item:selected {background:$over;color:$text;border-left:3px solid $accent}
 QDialog QTabWidget::pane {border:0;border-top:1px solid $line;background:$bg}
 QDialog QTabBar::tab {background:$panel;padding:12px 16px;color:$muted;margin-right:3px;border:0}
 QDialog QTabBar::tab:hover {background:$hover;color:$text}
 QDialog QTabBar::tab:selected {background:$field;color:$text;border-bottom:2px solid $accent}
 QDialog QGroupBox {background:$panel;border:1px solid $line;margin-top:14px;padding:14px 10px 8px 10px}
 QDialog QGroupBox::title {color:$muted;background:$bg;padding:0 6px}
 QDialog QRadioButton {spacing:9px;background:transparent;padding:6px}
 QDialog QRadioButton::indicator {width:12px;height:12px;border:1px solid $line;background:$field}
 QDialog QRadioButton::indicator:checked {background:$accent;border:2px solid $line}
 QDialog QFrame[frameShape="4"] {color:$line;max-height:1px;background:$line}
 QMenu {background:$panel;border:1px solid $line;padding:6px 0;color:$text}
 QMenu::item {background:transparent;padding:10px 34px 10px 20px;border-left:3px solid transparent}
 QMenu::item:selected {background:$over;border-left:3px solid $accent}
 QMenu::item:disabled {color:$muted}
 QMenu::separator {background:$line;height:1px;margin:5px 13px}
 QMenu::icon {padding-left:8px}
 QComboBox QAbstractItemView {outline:0;background:$panel;border:1px solid $line;padding:4px 0;selection-background-color:$over;selection-color:$text}
 QComboBox QAbstractItemView::item {min-height:26px;padding:4px 10px}
 QComboBox QAbstractItemView::item:selected {background:$over;color:$text;border-left:3px solid $accent}
 QToolTip {background:$panel;border:1px solid $line;color:$text;padding:8px}
 QDialog QDialogButtonBox QPushButton,QMessageBox QPushButton {min-width:68px}
 QMessageBox QLabel#qt_msgbox_label {min-width:280px;padding:10px;color:$text}
 QFileDialog QTreeView::item,QFileDialog QListView::item {padding:5px 4px}
 QFileDialog QToolButton {padding:5px;min-height:22px}
 QFileDialog QSplitter::handle {background:$bg}
 QFileDialog QHeaderView::section {background:$field;color:$muted;border:0;padding:7px}
 QColorDialog QSpinBox,QColorDialog QLineEdit {padding:4px 5px;min-height:18px}
 QColorDialog QAbstractSpinBox QLineEdit {padding:0}
 QColorDialog QPushButton {padding:7px}
 QDialog QScrollArea,QDialog QScrollBar {background:$panel}
 QDialog QProgressBar {background:$field;border:0;min-height:19px;text-align:center;color:$text}
 QDialog QProgressBar::chunk {background:$over}
 QDialog QProgressBar#thin {min-height:5px}
 """
    for token, value in zip(
        "bg panel field over text muted line accent hover warn gobg gofg gohov".split(),
        colors
        + (["#1e293b", "#ffffff", "#0f172a"] if light else ["#dde7e7", "#18232d", "#fbe5c9"]),
    ):
        s = s.replace("$" + token, value)
    return s


def decorate(window, light):
    if sys.platform != "win32" or not window.isWindow() or not window.isVisible():
        return
    try:
        hwnd = ctypes.c_void_p(int(window.winId()))
        for key, v in [
            (20, not light),
            (33, 1),
            (35, 0xF9F6F4 if light else 0x201810),
            (36, 0x3B291E if light else 0xEDE9E2),
        ]:
            data = ctypes.c_int(v)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, key, ctypes.byref(data), 4)
    except (AttributeError, RuntimeError, OSError):
        pass


class DialogTheme(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.light = False
        self.trcn = QTranslator(self)
        if self.trcn.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
            app.installTranslator(self.trcn)
        app.installEventFilter(self)

    def apply(self, app, light, base):
        self.light = light
        palette = app.palette()
        for role, d, l in [
            (QPalette.Window, "#101820", "#f4f6f9"),
            (QPalette.WindowText, "#e2e9ed", "#1e293b"),
            (QPalette.Base, "#19242d", "#ffffff"),
            (QPalette.Button, "#25333e", "#ffffff"),
            (QPalette.Text, "#e2e9ed", "#1e293b"),
            (QPalette.ButtonText, "#e2e9ed", "#1e293b"),
            (QPalette.Highlight, "#394e5d", "#dbeafe"),
            (QPalette.HighlightedText, "#ffffff", "#0f172a"),
            (QPalette.PlaceholderText, "#96aebc", "#64748b"),
        ]:
            palette.setColor(role, QColor(l if light else d))
        app.setPalette(palette)
        app.setStyleSheet(base + sheet(light))
        for w in app.topLevelWidgets():
            if isinstance(w, QDialog) or w.inherits("Main"):
                decorate(w, light)

    def eventFilter(self, w, e):
        if e.type() != QEvent.Show:
            return False
        if isinstance(w, QDialog):
            decorate(w, self.light)
            if w.property("layoutReady"):
                return False
            w.setProperty("layoutReady", True)
            box = w.layout()
            if not box:
                return False
            if isinstance(w, (QFileDialog, QColorDialog, QInputDialog, QMessageBox)):
                if isinstance(w, QFileDialog):
                    w.resize(max(w.width(), 820), max(w.height(), 520))
                if isinstance(w, QInputDialog):
                    w.setMinimumWidth(400)
                box.setContentsMargins(18, 16, 18, 16)
                box.setSpacing(12)
            else:
                if not isinstance(box, QGridLayout):
                    box.setContentsMargins(22, 20, 22, 20)
                    box.setSpacing(13)
                if isinstance(box, QFormLayout):
                    box.setHorizontalSpacing(22)
                    box.setVerticalSpacing(12)
                for f in w.findChildren(QFormLayout):
                    f.setHorizontalSpacing(22)
                    f.setVerticalSpacing(10)
                for b in w.findChildren(QPushButton):
                    if b.text() in (
                        "保存",
                        "应用",
                        "保存配置",
                        "使用选区",
                        "导入并使用",
                        "导出视频",
                        "开始导入",
                    ):
                        b.setObjectName("go")
                    if b.text() in ("移除", "删除", "清空本机 API 配置"):
                        b.setObjectName("danger")
                if isinstance(box, QVBoxLayout) and not (
                    w.findChild(QLabel, "title") or w.findChild(QLabel, "head")
                ):
                    label = QLabel(w.windowTitle().split("  /  ")[0])
                    label.setObjectName("head")
                    box.insertWidget(0, label)
            box.activate()
        elif isinstance(w, QMenu):
            w.setMinimumWidth(178)
        elif isinstance(w, QWidget) and w.isWindow() and w.inherits("Main"):
            decorate(w, self.light)
        return False
