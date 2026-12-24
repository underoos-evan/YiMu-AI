"""Display strings only. Never localize project data or values consumed by the engine."""

import ctypes, json, os, sys, re
from pathlib import Path
from PySide6.QtCore import (
    QObject,
    QEvent,
    QLocale,
    QTranslator,
    QLibraryInfo,
    QSignalBlocker,
    Qt,
    QTimer,
)
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QComboBox,
    QFontComboBox,
    QLineEdit,
    QPlainTextEdit,
    QAbstractButton,
    QAbstractSpinBox,
    QMenu,
    QToolButton,
    QTabBar,
    QTableWidget,
    QGroupBox,
    QStyledItemDelegate,
    QFileDialog,
    QMessageBox,
)
from PySide6.QtGui import QActionGroup

CODES = ("zh-CN", "zh-TW", "en", "ja", "ko", "de", "fr", "es", "it")
NAMES = (
    "简体中文",
    "繁體中文",
    "English",
    "日本語",
    "한국어",
    "Deutsch",
    "Français",
    "Español",
    "Italiano",
)
AUTO = (
    "跟随设备",
    "跟隨裝置",
    "System language",
    "システムに合わせる",
    "시스템 언어",
    "Systemsprache",
    "Langue du système",
    "Idioma del sistema",
    "Lingua del sistema",
)
LABEL = (
    "界面语言",
    "介面語言",
    "Interface language",
    "表示言語",
    "화면 언어",
    "Oberflächensprache",
    "Langue de l’interface",
    "Idioma de la interfaz",
    "Lingua dell’interfaccia",
)
app_ui = None


def resolve(tag):
    parts = tag.replace("_", "-").lower().split("-")
    if parts[0] == "zh":
        if "hans" in parts:
            return "zh-CN"
        return "zh-TW" if set(parts) & {"tw", "hk", "mo", "hant"} else "zh-CN"
    return parts[0] if parts[0] in CODES else "en"


def system_code():
    if sys.platform == "win32":
        try:
            k = ctypes.windll.kernel32
            buf = ctypes.create_unicode_buffer(2048)
            n = ctypes.c_ulong()
            size = ctypes.c_ulong(len(buf))
            if (
                k.GetUserPreferredUILanguages(8, ctypes.byref(n), buf, ctypes.byref(size))
                and buf.value
            ):
                return resolve(buf.value)
        except (AttributeError, OSError):
            pass
    return resolve((QLocale.system().uiLanguages() or [QLocale.system().name()])[0])


def tr(text):
    return app_ui.translate(text) if app_ui else text


def original(obj):
    pair = obj.property("ym_Text")
    return pair[0] if pair and pair[1] == obj.text() else obj.text()


class Delegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.text = tr(option.text)


class Combo(QComboBox):
    """The model stays canonical, including when multiple views share it."""

    def currentText(self):
        text = super().currentText()
        if self.isEditable() and self.currentIndex() >= 0 and self.property("localEdit"):
            raw = self.itemText(self.currentIndex())
            if text == self.property("localValue") or text == tr(raw):
                return raw
        return text

    def localizeEdit(self, *_):
        if not self.property("localEdit") or self.currentIndex() < 0:
            return
        raw = self.itemText(self.currentIndex())
        if super().currentText() not in (raw, self.property("localValue"), tr(raw)):
            return
        value = tr(raw)
        self.setProperty("localValue", value)
        with QSignalBlocker(self), QSignalBlocker(self.lineEdit()):
            self.lineEdit().setText(value)


class Language(QObject):
    def __init__(self, app, root, base):
        global app_ui
        super().__init__(app)
        self.path = (root if getattr(sys, "frozen", False) else base or root) / "ui-language.txt"
        try:
            self.choice = self.path.read_text("utf-8-sig").strip()
        except OSError:
            self.choice = "auto"
        if self.choice not in CODES:
            self.choice = "auto"
        self.code = None
        self.lock = False
        self.qt = None
        self.button = None
        self.catalog = json.loads((root / "ui-languages.json").read_text("utf-8-sig"))
        self.app = app
        self.apply(self.choice, False)
        app_ui = self
        app.installEventFilter(self)

    def attach(self, host, layout):
        b = self.button = QToolButton(host)
        b.setObjectName("interfaceLanguage")
        b.setPopupMode(QToolButton.InstantPopup)
        b.setCursor(Qt.PointingHandCursor)
        b.setMinimumHeight(30)
        b.setStyleSheet(
            "QToolButton#interfaceLanguage{padding:2px 9px;border:1px solid #64788b;} QToolButton::menu-indicator{image:none;}"
        )
        m = QMenu(b)
        b.setMenu(m)
        self.group = QActionGroup(m)
        for key in ("auto", *CODES):
            a = m.addAction(key)
            a.setCheckable(True)
            a.setData(key)
            self.group.addAction(a)
            if key == "auto":
                m.addSeparator()
        self.group.triggered.connect(lambda action: self.apply(action.data()))
        m.setProperty("languagePicker", True)
        layout.addWidget(b)
        self.refreshButton()

    def refreshButton(self):
        if not self.button:
            return
        i = CODES.index(self.code)
        self.button.setText(
            "文/A  " + ("简" if i == 0 else "繁" if i == 1 else self.code.upper()) + " ▾"
        )
        self.button.setToolTip(LABEL[i] + " · " + NAMES[i])
        self.button.setAccessibleName(LABEL[i])
        for a in self.group.actions():
            key = a.data()
            a.setText(
                AUTO[i] + "  ·  " + NAMES[CODES.index(system_code())]
                if key == "auto"
                else NAMES[CODES.index(key)]
            )
            a.setChecked(key == self.choice)

    def apply(self, choice, persist=True):
        if choice not in ("auto", *CODES):
            return
        if persist:
            try:
                stage = self.path.with_suffix(".tmp")
                stage.write_text(choice, "ascii")
                stage.replace(self.path)
            except OSError as exc:
                self.refreshButton()
                QMessageBox.warning(self.button, "YiMu AI", str(exc))
                return
        old = getattr(self, "idx", 0)
        reverse = {v[old - 1] if old else k: k for k, v in self.catalog.items()}
        self.choice = choice
        self.code = system_code() if choice == "auto" else choice
        self.idx = CODES.index(self.code)
        self.lock = True
        try:
            if self.qt:
                self.app.removeTranslator(self.qt)
                self.qt.deleteLater()
            self.qt = QTranslator(self)
            name = "qtbase_" + self.code.replace("-", "_")
            if self.qt.load(name, QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
                self.app.installTranslator(self.qt)
            self.refreshButton()
            for w in self.app.allWidgets():
                self.update(w)
                if isinstance(w, QPlainTextEdit) and w.property("uiLog") and old != self.idx:
                    lines = w.toPlainText().splitlines()
                    w.setPlainText(
                        "\n".join(self.translate(reverse.get(line, line)) for line in lines)
                    )
            if self.button:
                host = self.button.window()
                if hasattr(host, "timeline"):
                    host.timeline.update()
                    host.left.setMinimumWidth(182 if self.idx < 2 else 248)
                    host.right.setMinimumWidth(337 if self.idx < 2 else 378)
                    host.filter.setFixedWidth(112 if self.idx < 2 else 128)
                    host.outButton.setMaximumWidth(108 if self.idx < 2 else 165)
                    host.track.update()
                    cols = 2 if self.idx < 2 else 1
                    for i in range(4):
                        box = host.opts["variant" + str(i)]
                        host.multi.layout().removeWidget(box)
                        host.multi.layout().addWidget(box, i // cols, i % cols)
                    host.cw.setMinimumWidth(55)
                    host.ch.setMinimumWidth(55)
                    host.left.setStyleSheet(
                        "" if self.idx < 2 else "QPushButton {padding-left:4px;padding-right:4px}"
                    )
                    for i in range(host.pages.count()):
                        pg = host.pages.widget(i).widget()
                        pg.setStyleSheet(
                            ""
                            if self.idx < 2
                            else "QPushButton {padding-left:5px;padding-right:5px}"
                        )

        finally:
            self.lock = False

    def translate(self, text):
        if not text or self.idx == 0 or not re.search("[一-龥]", text):
            return text
        key = text.strip()

        def one(s):
            row = self.catalog.get(s)
            return row[self.idx - 1] if row else s

        val = one(key)
        if key not in self.catalog:
            if re.fullmatch(r"译幕\s*/\s*AI\s+[\d.]+", key):
                val = "YiMu  /  AI   " + key.split()[-1]
            elif key.startswith("译幕 AI  ") and key.endswith("视频字幕工作台"):
                val = "YiMu AI  " + key.split()[2] + "   /   " + one("视频字幕工作台")
            elif key.startswith("设置  /  译幕 AI"):
                val = one("设置") + "  /  YiMu AI " + key.split()[-1]
            elif key.startswith("导出  /  "):
                val = one("导出") + "  /  " + key[len("导出  /  ") :]
            elif "\n" in key:
                val = "\n".join(self.translate(line) for line in key.split("\n"))
            elif key.startswith(("定位：", "说明：", "当前模型  ")):
                prefix = next(p for p in ("定位：", "说明：", "当前模型  ") if key.startswith(p))
                val = one(prefix.strip()) + "  " + self.translate(key[len(prefix) :])
            elif " · " in key:
                a, b = key.split(" · ", 1)
                if b.strip() in self.catalog:
                    return text.replace(key, a + " · " + one(b.strip()), 1)
                val = "".join(
                    one(x.strip()) if x.strip() else x for x in re.split(r"(\s*·\s*|\n)", key)
                )
                val = val.replace("·", " · ") if " · " not in val else val
            elif re.match(r"^[a-z]{2,3} ", key):
                val = key.split(" ", 1)[0] + " " + one(key.split(" ", 1)[1])
            elif key.startswith("●"):
                val = "●  " + one(key[1:].strip())
        return text.replace(key, val, 1) if key else text

    def local(self, w, attr, get, setter):
        value = get()
        if not value:
            return
        prop = "ym_" + attr
        prev = w.property(prop)
        source = prev[0] if prev and value == prev[1] else value
        translated = self.translate(source)
        if translated != value:
            w.setProperty(prop, [source, translated])
            setter(translated)

    def update(self, w):
        if not isinstance(w, QWidget) or w is self.button:
            return
        if w.isWindow() and w.windowTitle():
            self.local(w, "Title", w.windowTitle, w.setWindowTitle)
        if w.toolTip():
            self.local(w, "Tip", w.toolTip, w.setToolTip)
        if isinstance(w, (QLabel, QAbstractButton)):
            if (
                isinstance(w, QLabel)
                and max(len(w.text()), len(self.translate(w.text()))) > 24
                and not w.wordWrap()
                and w.parentWidget()
                and w.parentWidget().objectName() == "inside"
            ):
                w.setWordWrap(True)
            if w.objectName() not in (
                "qt_msgboxex_icon_label",
                "qt_msgbox_label",
            ) and not w.property("rawContent"):
                self.local(w, "Text", w.text, w.setText)
                if (
                    isinstance(w, QAbstractButton)
                    and w.property("ym_Text")
                    and (not w.toolTip() or w.property("autoTip"))
                ):
                    w.setProperty("autoTip", True)
                    w.setToolTip(w.text())
            elif w.objectName() == "qt_msgbox_label" and w.text().strip() in self.catalog:
                self.local(w, "Text", w.text, w.setText)
        elif isinstance(w, (QLineEdit, QPlainTextEdit)):
            self.local(w, "Hint", w.placeholderText, w.setPlaceholderText)
        elif isinstance(w, QAbstractSpinBox) and hasattr(w, "specialValueText"):
            self.local(w, "Special", w.specialValueText, w.setSpecialValueText)
        elif isinstance(w, QGroupBox):
            self.local(w, "Group", w.title, w.setTitle)
        elif isinstance(w, QMenu) and not w.property("languagePicker"):
            for action in w.actions():
                self.local(action, "Text", action.text, action.setText)
        elif (
            isinstance(w, QComboBox)
            and not isinstance(w, QFontComboBox)
            and not w.property("rawContent")
        ):
            if not isinstance(w.itemDelegate(), Delegate):
                w.setItemDelegate(Delegate(w))
                if not w.isEditable():
                    w.setLabelDrawingMode(QComboBox.LabelDrawingMode.UseDelegate)
            if isinstance(w, Combo):
                w.localizeEdit()
            w.update()
            w.view().viewport().update()
        elif isinstance(w, QTabBar):
            for i in range(w.count()):
                self.local(w, "Tab" + str(i), lambda: w.tabText(i), lambda t: w.setTabText(i, t))
        elif isinstance(w, QTableWidget):
            for i in range(w.columnCount()):
                h = w.horizontalHeaderItem(i)
                if h:
                    self.local(w, "Column" + str(i), h.text, h.setText)

    def eventFilter(self, w, e):
        if self.lock:
            return False
        event = e.type()
        if event == QEvent.LocaleChange and self.choice == "auto" and w is self.app:
            QTimer.singleShot(0, lambda: self.apply("auto", False))
        elif (
            event == QEvent.ApplicationActivate
            and self.choice == "auto"
            and self.code != system_code()
        ):
            QTimer.singleShot(0, lambda: self.apply("auto", False))
        elif event in (
            QEvent.Show,
            QEvent.ToolTipChange,
            QEvent.WindowTitleChange,
            QEvent.LayoutRequest,
        ) and isinstance(w, QWidget):
            self.lock = True
            try:
                if event != QEvent.LayoutRequest:
                    self.update(w)
                else:
                    for ch in w.children():
                        if isinstance(ch, (QLabel, QAbstractButton)):
                            self.update(ch)
            finally:
                self.lock = False
        return False
