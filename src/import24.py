from pathlib import Path, PurePosixPath
import os

BUILTIN_NAMES = ("small",) if os.environ.get("YIMU_EDITION") == "lite" else ("large-v3", "small")
import json, zipfile, shutil, tempfile, re, struct, contextlib
from PySide6.QtWidgets import *
from PySide6.QtCore import Qt, QThread, Signal

allowed = (
    "model.bin",
    "config.json",
    "tokenizer.json",
    "vocabulary.txt",
    "vocabulary.json",
    "preprocessor_config.json",
)


def checkname(name):
    if (
        not name
        or name.endswith((".", " "))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or name.startswith(".")
        or PurePosixPath(name).name != name
        or len(name) > 120
        or Path(name).is_reserved()
    ):
        raise ValueError("请使用有效的模型名称，不要包含路径或特殊符号。")
    if name.casefold() in BUILTIN_NAMES:
        raise ValueError("这是内置模型名，请换一个名称。")


def scan(src):
    p = Path(src).resolve()
    if p.is_file() and p.name == "model.bin":
        p = p.parent
    files = {}
    if p.is_dir():
        if not (p / "model.bin").exists():
            matches = [file.parent for file in p.glob("*/model.bin")]
            if len(matches) != 1:
                raise ValueError("请选择包含 model.bin 的 Faster-Whisper 模型目录。")
            p = matches[0]
        files = {
            n: (str(p / n), (p / n).stat().st_size)
            for n in allowed
            if (p / n).is_file() and not (p / n).is_symlink()
        }
    elif p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as archive:
            items = [
                i
                for i in archive.infolist()
                if not i.is_dir() and not i.filename.startswith("__MACOSX/")
            ]
            heads = [
                i
                for i in items
                if PurePosixPath(i.filename).name == "model.bin"
                or i.filename.lower().endswith(".gguf")
            ]
            if len(heads) != 1:
                raise ValueError("ZIP 需包含一个 Whisper 模型目录或一个独立 GGUF 模型。")
            root = PurePosixPath(heads[0].filename).parent
            for item in items:
                name = PurePosixPath(item.filename)
                if name.parent != root:
                    continue
                if name.name in allowed or name.suffix.lower() == ".gguf":
                    if name.name in files or item.flag_bits & 1:
                        raise ValueError("压缩包中存在重复或加密文件。")
                    files[name.name] = (item.filename, item.file_size)
    elif p.suffix.lower() == ".gguf" and p.is_file():
        files = {p.name: (str(p), p.stat().st_size)}
    else:
        raise ValueError("请选择模型目录、model.bin、GGUF 或 ZIP。")
    voice = "model.bin" in files
    if voice:
        missing = [n for n in ("config.json", "tokenizer.json") if n not in files]
        if not {"vocabulary.txt", "vocabulary.json"}.intersection(files):
            missing.append("vocabulary.json 或 vocabulary.txt")
        if missing:
            raise ValueError("模型不完整，缺少 " + "、".join(missing))
        default = p.stem if p.is_file() else p.name
    else:
        model = next(n for n in files if n.lower().endswith(".gguf"))
        if re.search(r"-\d{5}-of-\d{5}", model):
            raise ValueError("请选择已合并为单个文件的 GGUF。")
        default = Path(model).stem
        files = {model: files[model]}
    with contextlib.ExitStack() as stack:
        z = (
            stack.enter_context(zipfile.ZipFile(p))
            if p.is_file() and p.suffix.lower() == ".zip"
            else None
        )
        for key, (name, size) in files.items():
            if size <= 0:
                raise ValueError(key + " 为空")
            with z.open(name) if z else open(name, "rb") as f:
                if voice and key.endswith(".json"):
                    if size > 64 * 1024**2:
                        raise ValueError("配置文件过大")
                    if not isinstance(json.load(f), dict):
                        raise ValueError("无效的 " + key)
                if key == "model.bin":
                    if b"WhisperSpec" not in f.read(80) or size < 1024**2:
                        raise ValueError("仅支持 CTranslate2 格式的 Whisper 模型。")
                if not voice:
                    header = f.read(24)
                    if (
                        len(header) != 24
                        or header[:4] != b"GGUF"
                        or struct.unpack("<I", header[4:8])[0] not in (2, 3)
                        or not int.from_bytes(header[8:16], "little")
                        or size < 1024**2
                    ):
                        raise ValueError("文件不是可识别的 GGUF v2 / v3 模型。")
    return p, files, voice, default


def install(src, directory, name, progress, stop):
    p, files, voice, _ = scan(src)
    checkname(name)
    dest = directory / (name if voice else name + ".gguf")
    if dest.exists():
        raise ValueError("同名模型已存在，请修改名称。")
    total = sum(v[1] for v in files.values())
    if shutil.disk_usage(directory).free < total + 16 * 1024**2:
        raise ValueError("目标目录空间不足。")
    done = 0
    with (
        tempfile.TemporaryDirectory(dir=directory, prefix=".model-import-") as tmp,
        contextlib.ExitStack() as stack,
    ):
        z = (
            stack.enter_context(zipfile.ZipFile(p))
            if p.is_file() and p.suffix.lower() == ".zip"
            else None
        )
        stage = Path(tmp) / "payload"
        if voice:
            stage.mkdir()
        for key, (loc, size) in files.items():
            out = stage / key if voice else stage
            with z.open(loc) if z else open(loc, "rb") as f, out.open("xb") as target:
                while data := f.read(4 * 1024**2):
                    if stop():
                        raise InterruptedError("已取消，未导入模型。")
                    target.write(data)
                    done += len(data)
                    progress(int(done * 100 / total))
            if out.stat().st_size != size:
                raise ValueError("文件尺寸不一致，请重新选择。")
        if stop():
            raise InterruptedError("已取消，未导入模型。")
        if dest.exists():
            raise ValueError("同名模型已存在。")
        stage.rename(dest)
    return dest, voice


class Importer(QThread):
    progress = Signal(int)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.error = ""
        self.result = None

    def run(self):
        try:
            self.result = install(*self.args, self.progress.emit, self.isInterruptionRequested)
        except Exception as exc:
            self.error = str(exc)


class ImportDialog(QDialog):
    def __init__(self, parent, base):
        super().__init__(parent)
        self.base = base
        self.setWindowTitle("导入外部模型")
        self.resize(580, 365)
        self.setAcceptDrops(True)
        self.thread = None
        self.resultModel = None
        l = QVBoxLayout(self)
        self.pad = QLabel("拖入 Whisper 目录、model.bin、GGUF 或 ZIP")
        self.pad.setObjectName("data")
        self.pad.setMinimumHeight(70)
        self.pad.setAlignment(Qt.AlignCenter)
        self.pad.setWordWrap(True)
        l.addWidget(self.pad)
        bar = QHBoxLayout()
        l.addLayout(bar)
        self.selectors = []
        for t, func in [
            (
                "选择模型文件",
                lambda: QFileDialog.getOpenFileName(
                    self, "选择模型", "", "模型文件 (*.bin *.gguf *.zip)"
                )[0],
            ),
            ("选择模型目录", lambda: QFileDialog.getExistingDirectory(self, "选择 Whisper 目录")),
        ]:
            b = QPushButton(t)
            b.clicked.connect(lambda checked=False, fn=func: self.choose(fn()))
            bar.addWidget(b)
            self.selectors.append(b)
        self.name = QLineEdit()
        self.name.setPlaceholderText("导入后的名称")
        l.addWidget(self.name)
        self.state = QLabel(
            "识别模型使用 Faster-Whisper 格式，翻译模型使用独立 GGUF。请仅导入可信来源的模型。"
        )
        self.state.setWordWrap(True)
        self.state.setObjectName("hint")
        l.addWidget(self.state)
        self.progress = QProgressBar()
        self.progress.hide()
        l.addWidget(self.progress)
        self.use = QCheckBox("导入后立即使用")
        self.use.setChecked(True)
        l.addWidget(self.use)
        end = QHBoxLayout()
        l.addLayout(end)
        end.addStretch()
        self.cancel = QPushButton("取消")
        self.cancel.clicked.connect(self.reject)
        end.addWidget(self.cancel)
        self.ok = QPushButton("开始导入")
        self.ok.clicked.connect(self.begin)
        self.ok.setEnabled(False)
        end.addWidget(self.ok)

    def active(self):
        return self.thread is not None and self.thread.isRunning()

    def reject(self):
        if self.active():
            self.thread.requestInterruption()
            self.state.setText("正在停止导入…")
            return
        super().reject()

    def closeEvent(self, e):
        if self.active():
            self.reject()
            e.ignore()
        else:
            super().closeEvent(e)

    def dragEnterEvent(self, e):
        if (
            not self.active()
            and e.mimeData().hasUrls()
            and len(e.mimeData().urls()) == 1
            and e.mimeData().urls()[0].isLocalFile()
        ):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if not self.active():
            self.choose(e.mimeData().urls()[0].toLocalFile())
            e.acceptProposedAction()

    def choose(self, path):
        if not path:
            return
        self.ok.setEnabled(False)
        self.name.clear()
        self.pad.setText(Path(path).name)
        try:
            p, files, voice, default = scan(path)
            self.path = p
            self.voice = voice
            self.name.setText(
                default + "-外部"
                if default.lower() in BUILTIN_NAMES
                or (self.base / (default if voice else default + ".gguf")).exists()
                else default
            )
            total = sum(x[1] for x in files.values())
            self.state.setText(
                ("语音识别   /   Whisper" if voice else "本地翻译   /   GGUF")
                + f"     {total / 1e6:.1f} MB\n保存到  {self.base}"
            )
            self.ok.setEnabled(True)
        except Exception as exc:
            self.state.setText(str(exc))

    def begin(self):
        if self.active():
            return
        for b in [*self.selectors, self.ok, self.name, self.use]:
            b.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.thread = Importer((self.path, self.base, self.name.text().strip()))
        self.thread.progress.connect(self.progress.setValue)
        self.thread.finished.connect(self.finishedImport)
        self.thread.start()

    def finishedImport(self):
        if self.thread.error:
            self.state.setText(self.thread.error)
            self.progress.hide()
            for b in [*self.selectors, self.ok, self.name, self.use]:
                b.setEnabled(True)
            return
        self.resultModel = self.thread.result
        self.accept()
