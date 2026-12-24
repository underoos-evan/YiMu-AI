from PySide6.QtWidgets import *
from PySide6.QtCore import Qt, QSignalBlocker
from pathlib import Path


class Simple(QWidget):
    def __init__(self, h):
        super().__init__()
        self.h = h
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(14)

        def button(label, fn):
            b = QPushButton(label)
            b.setMinimumHeight(37)
            b.clicked.connect(lambda: fn())
            return b

        def choice(label):
            lab = QLabel(label)
            lab.setStyleSheet("font-size:13px;color:#819eae;font-weight:600")
            root.addWidget(lab)
            c = QComboBox()
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumHeight(38)
            root.addWidget(c)
            return c

        def link(label, source):
            c = choice(label)
            c.setModel(source.model())
            c.setCurrentIndex(source.currentIndex())
            c.activated.connect(source.setCurrentIndex)
            source.currentIndexChanged.connect(c.setCurrentIndex)
            return c

        self.service = choice("翻译服务")
        self.service.activated.connect(self.select)
        self.target = link("译为", h.target)
        self.target.setEditable(True)
        self.target.setEditText(h.target.currentText())
        self.target.editTextChanged.connect(h.target.setEditText)
        h.target.editTextChanged.connect(self.target.setEditText)
        self.mode = link("字幕", h.mode)
        self.preset = link("样式", h.preset)
        self.preset.activated.connect(h.template)
        self.split = QCheckBox("启用断句")
        self.split.setChecked(h.splitOn.isChecked())
        self.split.toggled.connect(h.splitOn.setChecked)
        h.splitOn.toggled.connect(self.split.setChecked)
        root.addWidget(self.split)
        self.terms = button("作品名与专名", h.glossary)
        root.addWidget(self.terms)
        root.addStretch()
        self.gen = button("生成字幕", lambda: h.start("gen"))
        self.export = button("生成并导出视频", lambda: h.start("auto"))
        self.export.setObjectName("go")
        self.stop = button("停止", h.cancel)
        for b in [self.gen, self.export, self.stop]:
            root.addWidget(b)
        h.mode.currentIndexChanged.connect(self.visibility)
        self.refresh()

    def refresh(self, *_):
        h = self.h
        with QSignalBlocker(self.service):
            self.service.clear()
            for w, label in [(h.api, "API"), (h.localmodel, "显卡")]:
                for i in range(w.count()):
                    if w == h.api and not i and h.db:
                        continue
                    self.service.addItem(
                        label + "  ·  " + w.itemText(i), (int(w == h.localmodel), i)
                    )
                    if w.currentIndex() == i and h.engineBox.currentIndex() == int(
                        w == h.localmodel
                    ):
                        self.service.setCurrentIndex(self.service.count() - 1)
        self.target.setCurrentIndex(h.target.currentIndex())
        self.target.setEditText(h.target.currentText())
        self.visibility()

    def select(self, i):
        kind, n = self.service.itemData(i)
        h = self.h
        h.engineBox.setCurrentIndex(kind)
        (h.localmodel if kind else h.api).setCurrentIndex(n)
        if not kind and not h.db:
            h.settings()
            self.refresh()
        if kind and not h.locals()[0].endswith(".gguf"):
            h.modelsPage()
            self.refresh()

    def visibility(self, *_):
        h = self.h
        original = h.mode.currentIndex() == 2

        def set_vis(w, val):
            if w.isVisible() != bool(val):
                w.setVisible(bool(val))

        def set_en(w, val):
            if w.isEnabled() != bool(val):
                w.setEnabled(bool(val))

        set_en(self.service, not original)
        set_en(self.target, not original)
        set_vis(self.terms, not original)
        set_en(h.switchFile, not h.busy)
        set_vis(self.stop, h.busy)
        set_vis(self.gen, not h.busy)
        set_vis(self.export, not h.busy)
        set_en(self.gen, bool(h.f))
        set_en(self.export, bool(h.f))
        if h.editor.isHidden():
            set_vis(h.outButton, bool(h.f))
            set_vis(h.progress, h.busy)
            set_vis(h.status, h.busy or bool(h.f))
            set_vis(h.eta, h.busy)
            for w in h.playerParts:
                set_vis(w, bool(h.f) and w not in h.hidePlayer)
            set_vis(h.switchFile, bool(h.f))
            # The switch button already carries its localized label.

    def toggle(self, easy):
        h = self.h
        for w in [
            h.editor,
            h.timeline,
            h.left,
            h.pages,
            *h.nav.buttons(),
            *h.actions,
            *h.hideHead,
            h.device,
        ]:
            w.setVisible(not easy)
        for name, sc in zip(h.hotmap, h.hotkeys):
            sc.setEnabled(not easy or name in ("播放 / 暂停", "全屏"))
        self.setVisible(easy)
        if easy:
            self.refresh()
            h.easy.setText("专业模式")
            h.status.setText(Path(h.f).name if h.f else "")
        else:
            h.easy.setText("简易模式")
            h.switchFile.hide()
            for w in [h.outButton, h.status, h.progress, h.eta, *h.playerParts]:
                w.show()
            h.goto(1)
