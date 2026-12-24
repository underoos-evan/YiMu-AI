from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont, QFontDatabase as DB, QRawFont, QColor, QDesktopServices
from PySide6.QtWidgets import *
from pathlib import Path
import hashlib, shutil, json, os, re, tempfile

H = "HarmonyOS Sans SC"
N = "Source Han Sans SC"
S = "Source Han Serif SC"
L = "LXGW WenKai"
Z = "ZCOOL KuaiLe"
styles = {
    "经典双语字幕组": (N, "Arial", 56, 42, "#ffde81", 3, 1, 700, False),
    "电影影院风": (N, "Inter", 50, 36, "#ffffff", 2, 1, 400, False),
    "美剧字幕组": ("Microsoft YaHei", "Arial", 55, 40, "#f7df96", 3, 1, 700, False),
    "历史纪录片": (S, S, 56, 40, "#ffedc6", 2, 2, 600, False),
    "自然纪录片": (H, "Inter", 53, 40, "#ffffff", 2, 1, 500, False),
    "新闻播报": (H, "Arial", 57, 42, "#ffffff", 3, 0, 700, False),
    "新闻访谈 · 底板": (N, "Inter", 50, 38, "#ffffff", 1, 0, 500, True),
    "科技数码": (H, "Inter", 54, 42, "#92f6e6", 2, 1, 500, False),
    "知识科普": (N, "Montserrat", 56, 40, "#fff4ce", 3, 1, 700, False),
    "动漫字幕组": (Z, "Noto Sans JP", 57, 42, "#fff2ff", 4, 1, 400, False),
    "短视频醒目": (H, "Montserrat", 74, 48, "#ffdf49", 5, 2, 900, False),
    "极简透明": (H, "Inter", 46, 34, "#ffffff", 1, 1, 400, False),
}
categories = {
    "字幕组": [N, H, "Arial", "Microsoft YaHei", "SimHei", Z],
    "纪录片": [S, L, H, "SimSun", "KaiTi"],
    "新闻": [H, N, "DengXian", "Microsoft YaHei"],
    "鸿蒙": [H],
    "现代": ["Noto Sans SC", "Noto Serif SC", N, H, "Inter", "Montserrat"],
    "综艺": [Z, L],
    "英文": ["Arial", "Inter", "Montserrat", "Times New Roman", "Segoe UI"],
    "日韩": ["Noto Sans JP", "Noto Sans KR", "Yu Gothic", "Malgun Gothic"],
}
aliases = {
    H: "鸿蒙黑体",
    N: "思源黑体",
    S: "思源宋体",
    L: "霞鹜文楷",
    Z: "站酷快乐体",
    "Microsoft YaHei": "微软雅黑",
    "SimSun": "宋体",
    "SimHei": "黑体",
}
registry = {}


def register(p):
    ix = DB.addApplicationFont(str(p))
    if ix < 0:
        return []
    fam = list(dict.fromkeys(DB.applicationFontFamilies(ix)))
    if not fam:
        DB.removeApplicationFont(ix)
        return []
    registry[p] = (ix, fam)
    return fam


def init(root, base):
    global bundle, user, state, info
    bundle = root / "fonts"
    user = (base or root) / "字体" / "自定义"
    user.mkdir(parents=True, exist_ok=True)
    state = root / "fontLibrary.json"
    try:
        info = json.loads(state.read_text("utf8"))
    except Exception:
        info = {"收藏": [], "最近": []}
    for folder in (bundle, user):
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() in (".ttf", ".ttc", ".otf"):
                register(p)


def saveinfo():
    state.write_text(json.dumps(info, ensure_ascii=False), "utf8")


def addfont(path):
    p = Path(path)
    if p.suffix.lower() not in (".ttf", ".otf", ".ttc") or p.stat().st_size > 130000000:
        return []
    dest = user / (hashlib.sha256(p.read_bytes()).hexdigest() + p.suffix.lower())
    if dest in registry:
        return registry[dest][1]
    if dest.exists():
        return register(dest)
    shutil.copyfile(p, dest)
    fam = register(dest)
    if not fam:
        dest.unlink(missing_ok=True)
    return fam


def choose(host):
    if host.busy:
        return
    dlg = QDialog(host)
    dlg.setWindowTitle("字幕字体库")
    dlg.resize(735, 695)
    layout = QVBoxLayout(dlg)

    def bar(*ws):
        row = QHBoxLayout()
        for w in ws:
            row.addWidget(w)
        layout.addLayout(row)

    def button(name, fn):
        b = QPushButton(name)
        b.clicked.connect(lambda: fn())
        return b

    search = QLineEdit()
    search.setPlaceholderText("搜索字体名称")
    cat = QComboBox()
    cat.addItems(["内置", "收藏", "最近", *categories, "自定义", "全部字体"])
    target = QComboBox()
    target.addItems(["译文", "原文"])
    bar(target, cat, search)
    sample = QLineEdit("今天的风  来自很远的地方    A new day  2026")
    layout.addWidget(sample)
    view = QListWidget()
    view.setObjectName("faceList")
    view.setSpacing(7)
    layout.addWidget(view, 1)
    note = QLabel("单击预览，双击应用。仅移除导入的副本。")
    note.setWordWrap(True)
    layout.addWidget(note)
    original = {k: host.opts[k + "font"].currentText() for k in ("src", "dst")}

    def current():
        return "src" if target.currentIndex() else "dst"

    def selected():
        return view.currentItem().data(Qt.UserRole) if view.currentItem() else ""

    def refresh(*args):
        view.clear()
        name = cat.currentText()
        allnames = DB.families()
        if name in ("内置", "自定义"):
            folder = bundle if name == "内置" else user
            names = list(
                dict.fromkeys(f[0] for p, (_, f) in registry.items() if p.parent == folder)
            )
        else:
            names = categories.get(name, info.get(name, allnames))
        if search.text():
            names = allnames
        for fam in names:
            label = fam + "   " + aliases.get(fam, "")
            if search.text().casefold() not in label.casefold() or fam not in allnames:
                continue
            item = QListWidgetItem(view)
            item.setData(Qt.UserRole, fam)
            item.setSizeHint(QSize(320, 102))
            cell = QWidget()
            cell.setStyleSheet("background:transparent")
            v = QVBoxLayout(cell)
            v.setContentsMargins(18, 12, 12, 12)
            v.setSpacing(10)
            cap = QLabel(("★  " if fam in info["收藏"] else "") + label)
            cap.setStyleSheet("color:#81a9bc;font-size:14px")
            v.addWidget(cap)
            line = QLabel(sample.text())
            line.setTextFormat(Qt.PlainText)
            line.setFont(QFont(fam, 16))
            v.addWidget(line)
            view.setItemWidget(item, cell)

    def preview():
        fam = selected()
        if fam:
            host.opts[current() + "font"].setCurrentFont(QFont(fam))
            host.preview()

    def apply():
        fam = selected()
        if not fam:
            return
        preview()
        info["最近"] = ([fam] + [v for v in info["最近"] if v != fam])[:20]
        saveinfo()
        dlg.accept()

    def fav():
        f = selected()
        if not f:
            return
        if f in info["收藏"]:
            info["收藏"].remove(f)
        else:
            info["收藏"].append(f)
        saveinfo()
        refresh()

    def imports(folder=False):
        if folder:
            d = QFileDialog.getExistingDirectory(dlg, "导入字体目录")
            if not d:
                return
            paths = [p for p in Path(d).rglob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc")]
        else:
            paths = QFileDialog.getOpenFileNames(dlg, "导入字体", "", "字体 (*.ttf *.otf *.ttc)")[0]
        if not paths:
            return
        ok = 0
        for p in paths:
            try:
                ok += bool(addfont(p))
            except OSError:
                continue
        search.clear()
        cat.setCurrentText("自定义")
        refresh()
        note.setText(f"可用 {ok} 个文件，跳过 {len(paths) - ok} 个")

    def remove():
        f = selected()
        paths = [p for p, (_, names) in registry.items() if p.parent == user and f in names]
        if not paths:
            return note.setText("只能移除自行导入的字体")
        if (
            QMessageBox.question(
                dlg,
                "移除字体",
                f"移除该字体对应的 {len(paths)} 个本地副本？字体集合内的其他字形也会移除。",
            )
            != QMessageBox.Yes
        ):
            return
        for p in paths:
            if DB.removeApplicationFont(registry[p][0]):
                registry.pop(p)
                try:
                    p.unlink()
                except OSError:
                    register(p)
        refresh()

    bar(
        button("导入文件", imports),
        button("导入文件夹", lambda: imports(True)),
        button("移除", remove),
        button("收藏 / 取消", fav),
        button("应用", apply),
    )
    view.itemClicked.connect(lambda *_: preview())
    view.itemDoubleClicked.connect(lambda *_: apply())
    cat.currentIndexChanged.connect(refresh)
    search.textChanged.connect(refresh)
    sample.editingFinished.connect(refresh)
    refresh()
    accepted = dlg.exec()
    for k, f in original.items():
        if not accepted or k != current():
            host.opts[k + "font"].setCurrentFont(QFont(f))
    host.preview()


def options(host):
    for k in ("src", "dst"):
        for key, value, hi in [
            ("Weight", 400, 900),
            ("Line", 0, 80),
            ("Space", 0, 24),
            ("Alpha", 100, 100),
            ("Edge", 2, 12),
            ("Shadow", 1, 20),
            ("Shade", 75, 100),
            ("Plate", 0, 100),
        ]:
            w = QSpinBox(host.advanced)
            w.setRange(100 if key == "Weight" else 0, hi)
            w.setValue(value)
            w.setSingleStep(100 if key == "Weight" else 1)
            host.opts[k + key] = w
        for field in ("ShadeColor", "EdgeColor", "PlateColor"):
            b = QPushButton(host.advanced)
            host.paintbtn(b, "#000000")
            host.opts[k + field] = b
        host.opts[k + "Custom"] = QCheckBox(host.advanced)


def details(host):
    d = QDialog(host)
    d.setWindowTitle("双语字体细节")
    grid = QGridLayout(d)
    grid.setHorizontalSpacing(26)
    grid.setVerticalSpacing(12)
    grid.setContentsMargins(24, 20, 24, 20)
    d.setMinimumWidth(470)
    backup = host.prefs()
    widgets = []
    for i, (tag, label) in enumerate(
        [
            ("Custom", "独立效果"),
            ("Weight", "字重 100–900"),
            ("Line", "行间距"),
            ("Space", "字间距"),
            ("Alpha", "文字不透明度 %"),
            ("Edge", "描边宽度"),
            ("EdgeColor", "描边颜色"),
            ("Shadow", "阴影距离"),
            ("Shade", "阴影不透明度 %"),
            ("ShadeColor", "阴影颜色"),
            ("Plate", "底板不透明度 %"),
            ("PlateColor", "底板颜色"),
        ],
        1,
    ):
        grid.addWidget(QLabel(label), i, 0)
        for j, k in enumerate(("dst", "src"), 1):
            if i == 1:
                grid.addWidget(QLabel("译文" if j == 1 else "原文"), 0, j)
            key = k + tag
            w = host.opts[key]
            widgets.append((w, key))
            grid.addWidget(w, i, j)
            w.show()
            if isinstance(w, QPushButton):

                def edit(b=w):
                    c = QColorDialog.getColor(QColor(b.property("hex")), d)
                    if c.isValid():
                        host.paintbtn(b, c.name())

                w.clicked.connect(lambda checked=False, fn=edit: fn())
    grid.addWidget(QLabel("勾选独立效果后，该列覆盖通用样式。"), 13, 0, 1, 3)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Ok).setText("应用")
    bb.button(QDialogButtonBox.Cancel).setText("取消")
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    grid.addWidget(bb, 14, 0, 1, 3)
    accepted = d.exec()
    for w, key in widgets:
        if isinstance(w, QPushButton):
            w.clicked.disconnect()
        w.setParent(host.advanced)
        if not accepted:
            if isinstance(w, QPushButton):
                host.paintbtn(w, backup[key])
            elif isinstance(w, QSpinBox):
                w.setValue(backup[key])
            else:
                w.setChecked(backup[key])
    d.deleteLater()


def effect(o, k):
    if not o.get(k + "Custom"):
        return dict(
            weight=700 if o.get("bold") else 400,
            line=0,
            space=o.get("spacing", 0),
            alpha=o.get("alpha", 100),
            edge=o["outline"],
            edgecolor=o["edgecolor"],
            shadow=o["shadow"],
            shade=100,
            shadecolor="#000000",
            plate=100 if o["box"] else 0,
            platecolor="#000000",
        )
    return {
        tag.lower(): o[k + tag]
        for tag in [
            "Weight",
            "Line",
            "Space",
            "Alpha",
            "Edge",
            "EdgeColor",
            "Shadow",
            "Shade",
            "ShadeColor",
            "Plate",
            "PlateColor",
        ]
    }


def preset(host, i):
    a, b, n, m, c, edge, shadow, wt, plate = list(styles.values())[i]
    for k, f, size, col in [("dst", a, n, c), ("src", b, m, "#ffffff")]:
        host.opts[k + "font"].setCurrentFont(QFont(f))
        host.opts[k + "size"].setValue(size)
        host.paintbtn(host.opts[k + "color"], col)
        host.opts[k + "Custom"].setChecked(False)
    for key, v in [
        ("outline", edge),
        ("shadow", shadow),
        ("alpha", 100),
        ("spacing", 0),
        ("gap", 10),
        ("pypos", 89),
        ("pxpos", 50),
    ]:
        host.opts[key].setValue(v)
    for key in ("bold", "italic", "underline", "box", "independent"):
        host.opts[key].setChecked(False)
    host.opts["bold"].setChecked(wt >= 600)
    host.paintbtn(host.opts["edgecolor"], "#482349" if a == Z else "#000000")
    if plate or wt in (500, 900):
        for k in ("dst", "src"):
            host.opts[k + "Custom"].setChecked(True)
            for field, value in [
                ("Weight", wt if k == "dst" else 400),
                ("Edge", edge),
                ("Shadow", shadow),
                ("Plate", 62 if plate else 0),
                ("Alpha", 100),
                ("Shade", 85),
                ("Space", 0),
                ("Line", 0),
            ]:
                host.opts[k + field].setValue(value)
            for field in ("ShadeColor", "EdgeColor", "PlateColor"):
                host.paintbtn(host.opts[k + field], "#000000")
    host.coords()
    host.preview()
