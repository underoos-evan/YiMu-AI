import wordbook
from simple22 import Simple
import typekit as kit, fontout as fo
from lingua import chinese, finish, guide
from engine import *
import capture, fetch, difflib
from layout12 import placement, font
from track import Track
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
import traceback, copy, html
import ui_language as ui


def btn(t, fn, style=""):
    b = QPushButton(t)
    b.clicked.connect(lambda: fn())
    b.setObjectName(style)
    b.setCursor(Qt.PointingHandCursor)
    return b


def row(*items):
    l = QHBoxLayout()
    l.setContentsMargins(0, 0, 0, 0)
    for i in items:
        if i is None:
            l.addStretch()
        else:
            l.addWidget(QLabel(i) if type(i) == str else i)
    return l


def combo(items, edit=False):
    w = ui.Combo()
    w.addItems(items)
    w.setEditable(edit)
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(5)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return w


def spin(n, m=150):
    w = QSpinBox()
    w.setRange(0, m)
    w.setValue(n)
    return w


def title(t):
    b = QLabel(t)
    b.setObjectName("title")
    return b


def warn(e):
    QMessageBox.warning(QApplication.activeWindow(), "译幕 AI", str(e)[:650])


def panel():
    w = QFrame()
    w.setObjectName("card")
    l = QVBoxLayout(w)
    l.setSpacing(9)
    l.setContentsMargins(14, 14, 14, 14)
    return w, l


VERSION = "2.6.7"
ASR_META = {
    "large-v3": (
        "内置默认 · 全语种主力（CUDA GPU 加速）",
        "内置默认主力：原版 Whisper large-v3（1.55B，支持全语种高精度识别 + 德/韩连续滑窗防漏听 + 空隙补听，优先 NVIDIA CUDA FP16 加速）",
    ),
    "qwen3-asr-1.7b": (
        "单项最强（显存友好）· 日语/中英日混杂",
        "单项最强模型（显存友好）· 日语 / 中英日混杂主选（Qwen3-ASR 1.7B INT8，配合 ForcedAligner 逐词对齐）",
    ),
    "canary-qwen-2.5b": (
        "单项最强（显存友好）· 英语访谈/科普",
        "单项最强模型（显存友好）· 英语访谈 / 科普主选（NVIDIA Canary-Qwen 2.5B INT4，优先 CUDA GPU 加速）",
    ),
    "cohere-transcribe-2b": (
        "单项最强（显存友好）· 英语/14语",
        "单项最强模型（显存友好）· 英语访谈 / 14 语主选（Cohere Transcribe 2B INT8，配合 ForcedAligner 逐词对齐）",
    ),
    "parakeet-tdt-0.6b-v3": (
        "备选 / 极致速度向 · 欧洲语/英语",
        "备选 / 极致速度向 · 欧洲语言 / 英语（NVIDIA Parakeet TDT 0.6B v3 INT8，原生词级时间戳）",
    ),
    "fun-asr-nano": (
        "备选 / 极致速度向 · 中英日混杂",
        "备选 / 极致速度向 · 中英日混杂（Fun-ASR Nano INT8，配合 ForcedAligner 逐词对齐）",
    ),
    "thestage-whisper-turbo": (
        "备选 / 极致速度向 · 英语访谈/科普",
        "备选 / 极致速度向 · 英语访谈 / 科普（TheStage AI Whisper large-v3-turbo，优先 CUDA GPU 加速）",
    ),
    "qwen3-asr-0.6b": ("本地扩展 · 轻量多语种", "本地扩展：Qwen3-ASR 0.6B + ForcedAligner 0.6B"),
    "small": (
        "内置轻量 · 多语种保底",
        "内置轻量：Whisper Small（多语种保底运行，优先 CUDA GPU 加速）",
    ),
}
EXT_SPEC = {
    "qwen3-asr-1.7b": (
        "qw",
        [
            "conv_frontend.onnx",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "tokenizer/tokenizer_config.json",
        ],
    ),
    "canary-qwen-2.5b": (
        "ca3/int4",
        ["audio_encoder.onnx", "decoder.onnx", "decoder.onnx.data", "embed.onnx", "tokenizer.json"],
    ),
    "cohere-transcribe-2b": (
        "co2",
        ["encoder.int8.onnx", "encoder.int8.onnx.data", "decoder.int8.onnx", "tokens.txt"],
    ),
    "parakeet-tdt-0.6b-v3": (
        "pk",
        ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"],
    ),
    "fun-asr-nano": (
        "fn",
        [
            "encoder_adaptor.int8.onnx",
            "llm.int8.onnx",
            "embedding.int8.onnx",
            "Qwen3-0.6B/tokenizer.json",
        ],
    ),
}


def asr_id(text):
    return (text or "").split(" · ")[0].strip()


def asr_label(k):
    tag = ASR_META.get(k, ("",))[0]
    return f"{k} · {tag}" if tag else k


LITE = os.environ.get("YIMU_EDITION") == "lite"
if LITE:
    VERSION += " 轻量版"
providers = {
    "OpenAI": "https://api.openai.com/v1",
    "DeepSeek": "https://api.deepseek.com",
    "通义千问": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "豆包": "https://ark.cn-beijing.volces.com/api/v3",
    "硅基流动": "https://api.siliconflow.cn/v1",
    "智谱": "https://open.bigmodel.cn/api/paas/v4",
    "Ollama": "http://127.0.0.1:11434/v1",
    "Claude": "https://api.anthropic.com/v1",
    "Gemini": "https://generativelanguage.googleapis.com/v1beta",
    "自定义": "",
}


class Settings(QDialog):
    doneTest = Signal(int, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("API 管理")
        self.setMinimumWidth(660 if ui.app_ui.idx < 2 else 820)
        self.db = parent.db
        self.reqSeq = 0
        self.cancelEvent = None
        l = QVBoxLayout(self)
        l.addWidget(title("AI 服务  /  每个模型保存一个配置"))
        self.saved = ""
        self.list = combo(["＋ 新增配置"] + list(self.db))
        l.addLayout(row("已保存配置", self.list, btn("＋ 新增", self.new)))
        form = QFormLayout()
        l.addLayout(form)
        self.name = QLineEdit()
        self.provider = combo(list(providers))
        self.url = QLineEdit()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.model = combo([], True)
        self.model.setMaxVisibleItems(20)
        self.proxy = QLineEdit()
        self.proxy.setPlaceholderText(
            "留空跟随系统代理，仅对当前服务生效（如 http://127.0.0.1:7890）"
        )
        self.price = QDoubleSpinBox()
        self.price.setRange(0, 999999)
        self.price.setDecimals(3)
        self.price.setSpecialValueText("不估算")
        for a, b in zip(
            ["厂商", "配置名称", "基础地址", "API Key", "模型 ID", "独立代理"],
            [self.provider, self.name, self.url, self.key, self.model, self.proxy],
        ):
            form.addRow(a, b)
        form.addRow("输入 / 百万 tokens", self.price)
        self.outprice = QDoubleSpinBox()
        self.outprice.setRange(0, 999999)
        self.outprice.setDecimals(3)
        self.outprice.setSpecialValueText("同输入")
        form.addRow("输出 / 百万 tokens", self.outprice)
        self.asrCompatible = QCheckBox("兼容音频转写接口并支持分段时间（仅自定义语音服务）")
        l.addWidget(self.asrCompatible)
        self.provider.currentTextChanged.connect(
            lambda value: self.asrCompatible.setEnabled(
                value not in ("DeepSeek", "Claude", "Gemini", "Ollama")
            )
        )
        self.provider.activated.connect(self.preset)
        self.list.activated.connect(self.load)
        l.addWidget(
            QLabel(
                "本机服务可留空密钥。密钥按当前 Windows 用户加密保存。\n「检查网络」不发送密钥；「测试翻译」会发送一句内置短句，可能产生少量费用。\n云端识别请另存一个支持 verbose_json 的 OpenAI 兼容语音模型。"
            )
        )
        self.msg = QLabel()
        self.msg.setWordWrap(True)
        self.msg.setObjectName("data")
        l.addWidget(self.msg)
        self.cancelBtn = btn("取消测试", self.abortTest)
        self.cancelBtn.setEnabled(False)
        l.addLayout(
            row(
                btn("检查网络", lambda: self.test("net")),
                btn("获取模型", lambda: self.test("models")),
                btn("测试翻译", lambda: self.test("chat")),
                self.cancelBtn,
                None,
                btn("删除", self.remove),
                btn("保存配置", self.keep, "go"),
            )
        )
        self.doneTest.connect(self.result)
        if self.db:
            self.list.setCurrentIndex(max(1, self.list.findText(parent.api.currentText())))
        self.load()

    def abortTest(self):
        self.reqSeq += 1
        if self.cancelEvent:
            self.cancelEvent.set()
        if hasattr(self, "cancelBtn"):
            self.cancelBtn.setEnabled(False)
        if hasattr(self, "msg"):
            self.msg.setText("已取消当前测试")

    def new(self):
        self.abortTest()
        self.list.setCurrentIndex(0)
        self.preset()

    def preset(self):
        self.asrCompatible.setChecked(False)
        k = self.provider.currentText()
        self.url.setText(providers[k])
        self.name.setText(k)
        self.key.clear()
        self.model.clear()
        self.proxy.clear()
        self.price.setValue(0)
        self.outprice.setValue(0)
        self.msg.clear()
        if k == "DeepSeek":
            self.model.addItems(["deepseek-flash", "deepseek-v4-pro"])
        elif k == "Gemini":
            self.model.addItems(
                [
                    "gemini-3.5-flash-lite",
                    "gemini-3.5-flash",
                    "gemini-3-flash-preview",
                    "gemini-3.8-flash",
                    "gemini-4-neon",
                ]
            )

    def load(self):
        self.abortTest()
        if not self.list.currentIndex():
            return self.preset()
        n = self.list.currentText()
        p = self.db[n]
        self.asrCompatible.setChecked(p.get("asrCompatible", False))
        self.price.setValue(p.get("price", 0))
        self.outprice.setValue(p.get("outprice", 0))
        self.name.setText(n)
        self.provider.setCurrentText(p["kind"])
        self.url.setText(p["url"])
        self.key.setText(crypt(p["key"], True))
        self.proxy.setText(p.get("proxy", ""))
        self.model.clear()
        self.model.addItem(p["model"])
        self.model.setCurrentIndex(0)
        self.msg.clear()

    def data(self):
        return dict(
            asrCompatible=self.asrCompatible.isEnabled() and self.asrCompatible.isChecked(),
            outprice=self.outprice.value(),
            price=self.price.value(),
            kind=self.provider.currentText(),
            url=self.url.text().strip(),
            key=crypt(self.key.text().strip()),
            model=self.model.currentText().strip(),
            proxy=self.proxy.text().strip(),
        )

    def keep(self):
        n = self.name.text().strip()
        p = self.data()
        if not n or not p["url"] or not p["model"]:
            return warn("请填写名称、基础地址和模型 ID")
        clean_url, warns = normalize_api_url(p["kind"], p["url"])
        if warns:
            tip = "\n".join(warns) + (
                f"\n\n建议基础地址：{clean_url}\n是否按建议修正后保存？"
                if clean_url != p["url"]
                else "\n\n仍要按当前填写保存吗？"
            )
            ans = QMessageBox.question(self, "地址检查", tip, QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
            if clean_url != p["url"]:
                self.url.setText(clean_url)
                p["url"] = clean_url
        if p["kind"] == "DeepSeek" and re.fullmatch("[0-9a-fA-F-]{36}", p["model"]):
            return warn("模型 ID 不能填写用户名，请先获取模型")
        if p["asrCompatible"] and not can_asr(p):
            return warn("此模型仅用于文本翻译，不能作为音频识别服务")
        if n in self.db and QMessageBox.question(self, "保存", "覆盖同名配置？") != QMessageBox.Yes:
            return
        self.saved = n
        self.db[n] = p
        save("services.json", self.db)
        self.accept()

    def remove(self):
        if (
            self.list.currentIndex()
            and QMessageBox.question(self, "删除", "删除选中的配置？") == QMessageBox.Yes
        ):
            self.db.pop(self.list.currentText())
            save("services.json", self.db)
            self.accept()

    def test(self, mode):
        if mode is True:
            mode = "models"
        elif mode is False:
            mode = "chat"
        p = self.data()
        if mode == "chat" and p["kind"] != "Ollama" and not can_asr(p):
            if (
                QMessageBox.question(
                    self,
                    "测试翻译",
                    "将向当前模型发送一句内置短句以验证实际生成，可能产生少量费用。\n继续测试吗？",
                )
                != QMessageBox.Yes
            ):
                return
        self.reqSeq += 1
        seq = self.reqSeq
        if self.cancelEvent:
            self.cancelEvent.set()
        ev = threading.Event()
        self.cancelEvent = ev
        self.cancelBtn.setEnabled(True)
        begin = time.monotonic()
        self.msg.setText(
            {
                "net": "正在检查网络与 TLS（不发送密钥）…",
                "models": "正在获取模型列表…",
                "chat": "正在测试模型生成…",
            }.get(mode, "请求中…")
        )

        def run():
            try:
                if mode == "net":
                    res = probe_network(p, ev.is_set)
                    v = res["summary"] + ("\n" + res["details"] if res.get("details") else "")
                elif mode == "models":
                    v = list_models(p, ev.is_set)
                elif can_asr(p):
                    list_models(p, ev.is_set)
                    v = "可访问模型列表，转写能力在识别时验证"
                else:
                    reply, tok = chat(p, "Reply OK")
                    v = (
                        f"接口可达 · 模型可用 · {reply[:50]} · {time.monotonic() - begin:.2f} 秒"
                        + (f" · {tok} tokens" if tok else "")
                    )
            except Exception as e:
                v = f"失败（{time.monotonic() - begin:.2f} 秒）· " + str(e)
            try:
                self.doneTest.emit(seq, v)
            except RuntimeError:
                pass

        threading.Thread(target=run, daemon=True).start()

    def result(self, seq, v):
        if seq != self.reqSeq:
            return
        self.cancelBtn.setEnabled(False)
        if isinstance(v, list):
            prev = self.model.currentText().strip()
            if v:
                self.model.clear()
                if prev and prev not in v:
                    self.model.addItem(prev)
                self.model.addItems(v)
                if prev:
                    self.model.setCurrentText(prev)
                else:
                    self.model.setCurrentIndex(0)
                preview = "、".join(v[:5]) + (" 等" if len(v) > 5 else "")
                v = f"鉴权通过 · 共获取 {len(v)} 个可用模型（{preview}），可下拉选择或手工填写"
            else:
                v = "接口已返回但未解析到可用文本模型，请检查接口地址或手工填写模型 ID"
        self.msg.setText(v)

    def closeEvent(self, e):
        self.abortTest()
        super().closeEvent(e)


class Downloader(QThread):
    msg = Signal(str)

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.stop = False

    def run(self):
        try:
            fetch.install(self.k, self.msg.emit, lambda: self.stop, MODELS)
        except Exception as e:
            self.msg.emit(str(e)[:90])


class Worker(QThread):
    status = Signal(int, str)
    stage = Signal(int, str, str, int)

    def __init__(self, files, options, action, ids, task_id=0):
        super().__init__()
        self.files = files
        self.options = options
        self.job = Job(options[0], self.say)
        self.action = action
        self.ids = ids
        self.task_id = task_id
        self.errors = []
        self.result = ""
        self.cand = None
        self.index = 0
        self.percent = 0
        self.exportedCount = 0

    def _emit_progress(self, f, s, pct):
        self.stage.emit(self.task_id, f, s, max(0, min(100, int(pct))))

    def say(self, s):
        self.status.emit(self.task_id, s)
        n = self.percent
        m = re.search(r"(\d+)%", s)
        batch = re.search(r"已完成 (\d+)/(\d+) 批", s)
        if batch:
            base, span = (78, 9) if "校对" in s else (41, 35)
            if not getattr(self.job, "streaming", False):
                n = max(n, base + span * int(batch[1]) / int(batch[2]))
        elif m:
            n = max(n, 5 + int(m[1]) * 0.32)
        elif "合成" in s or "编码" in s:
            n = max(n, 88)
        elif "校对" in s:
            n = max(n, 79)
        elif "翻译 " in s:
            mt = re.search(r"–(\d+) / (\d+)", s)
            n = max(n, 52 + (int(mt[1]) / int(mt[2]) * 23 if mt else 0))
        elif "断句" in s or "分析" in s:
            n = max(n, 41)
        self.percent = min(99, n)
        overall = int(99 * (self.index + self.percent / 100) / max(1, len(self.files)))
        self._emit_progress(self.files[self.index], s, overall)

    def run(self):
        from concurrent.futures import ThreadPoolExecutor

        j = self.job
        self.encoding = None
        pool = ThreadPoolExecutor(max_workers=1)
        futures = []

        def render(ff, rr, config, num):
            enc = Job(config, lambda msg: self._emit_progress(ff, msg, 0))
            self.encoding = enc
            enc.tick = j.tick
            try:
                self.result = str(enc.export(ff, rr, True))
                self.exportedCount += 1
                pct = round(99 * self.exportedCount / max(1, len(self.files)))
                self._emit_progress(ff, "已导出", pct)
            except Cancel:
                self._emit_progress(ff, "已暂停", 0)
            except Exception as ex:
                self.errors.append(Path(ff).name + " · " + str(ex))
                self._emit_progress(ff, "失败 · " + str(ex)[:48], 0)
            finally:
                self.encoding = None

        for i, f in enumerate(self.files):
            meter = j.calls, j.tokens, j.cost
            self.index = i
            self.percent = 0
            j.o = o = self.options[i]
            j.context = ""
            a = self.action
            try:
                j.tick()
                if a == "bench":
                    begin = time.monotonic()
                    result = j.ask(o["api"], "Translate into Chinese: Welcome to the video.")
                    self.result = f"本地翻译 · {result[:80]} · {time.monotonic() - begin:.2f} 秒"
                    break
                path = proj(f)
                meta = read(path, {})
                r = meta.get("rows", [])
                o.update(
                    overrides=meta.get("overrides", {}),
                    band=meta.get("band"),
                    region=meta.get("region", o["region"]),
                    suggestions=meta.get("suggestions", {}),
                    doneRows=meta.get("doneRows", []),
                )

                def commit():
                    meta.update(
                        file=f,
                        rows=r,
                        overrides=o["overrides"],
                        band=o["band"],
                        suggestions=o["suggestions"],
                        region=o["region"],
                    )
                    save(path, meta)

                self.say(f"{i + 1}/{len(self.files)} · {Path(f).name}")
                if a == "candidates":
                    ix = self.ids[0]
                    q = (
                        "结合上下文，把指定字幕译为"
                        + o["target"]
                        + "。提供自然、正式、简洁三个版本和一段词义解释。只输出四项 JSON 字符串数组。上下文 "
                        + str([z[2] for z in r[max(0, ix - 2) : ix + 3]])
                        + " 指定字幕 "
                        + r[ix][2]
                    )
                    t = j.ask(o["api"], guide(o, r[ix][2]) + o.get("prompt", "") + q)
                    arr = json.loads(t[t.index("[") : t.rindex("]") + 1])
                    if len(arr) != 4 or not all(isinstance(v, str) for v in arr):
                        raise ValueError("模型返回格式不正确")
                    self.cand = (ix, [finish(x, o) for x in arr[:3]] + arr[3:])
                    break
                if a == "detect" or o["avoid"] == "智能避让" and not o["band"]:
                    o["band"] = detect(j, f)
                    commit()
                    if a == "detect":
                        break
                o["explicitRedo"] = a == "reflow"
                o["streamDirect"] = (
                    a in ("auto", "gen")
                    and not o.get("splitOn", True)
                    and o["translate"]
                    and o["engineBox"] == "API"
                    and not o["cloud"]
                )
                fresh = False
                asrkey = (o["asrpath"], o["cuda"])
                if asrkey != getattr(j, "asrkey", None):
                    j.model = None
                    j.mdx = None
                    j.mdx_failed = False
                    j.asrkey = asrkey
                if a in ("extract", "reflow") and r:
                    save(
                        path.with_name(
                            path.stem
                            + "-before-"
                            + datetime.now().strftime("%Y%m%d%H%M%S%f")
                            + ".json"
                        ),
                        meta,
                    )
                if a == "compare":
                    if not r:
                        raise ValueError("请先提取画面字幕")
                    with tempfile.TemporaryDirectory(dir=TEMPFILES) as d:
                        speech = j.asr(f, Path(d))
                    for z in r:
                        text = " ".join(x[2] for x in speech if x[0] < z[1] and x[1] > z[0])
                        if text and difflib.SequenceMatcher(None, z[2], text).ratio() < 0.85:
                            o["suggestions"][str(z[0])] = "语音原文｜" + text
                    commit()
                if a in ("auto", "gen", "extract", "reflow") and (
                    not r or a in ("extract", "reflow")
                ):
                    media = capture.probe(f)
                    tracks = capture.tracks(media)
                    src = o["source"]
                    words = None
                    if (
                        not r
                        and a in ("auto", "gen")
                        and meta.get("pendingSmart")
                        and meta.get("source") == src
                        and meta.get("recognition")
                        == [
                            "v26.6-beta",
                            o.get("vocal"),
                            o.get("cuda"),
                            o.get("quality"),
                            o.get("gapRecover"),
                            o["lang"],
                            o["asrpath"],
                            (o.get("cloud") or {}).get("model"),
                        ]
                    ):
                        r = meta["rawRows"]
                        words = meta["words"]
                        self.say("继续上次识别结果")
                    elif a == "reflow" and r:
                        words = meta.get("words") or timed(r)
                    elif src.startswith("画面"):
                        r = capture.ocr(j, f, media)
                    elif src.startswith("内嵌") or src.startswith("自动") and tracks:
                        if src.startswith("内嵌") and src not in tracks:
                            raise ValueError("该素材没有选中的字幕轨道")
                        self.say("提取内嵌字幕")
                        r = capture.extract(j, f, tracks.get(src, next(iter(tracks.values()))))
                    else:
                        j.streaming = o["streamDirect"]
                        try:
                            with tempfile.TemporaryDirectory(dir=TEMPFILES) as d:
                                r = j.asr(f, Path(d))
                        finally:
                            j.streaming = False
                        words = j.words
                    duration = round(float(media["format"].get("duration", 0)) * 1000)
                    if not words and a != "extract" and o.get("splitOn") and o.get("protectTurns"):
                        from lingua import split_marked

                        r = split_marked(r)
                    fused = False
                    if words and a != "extract":
                        if not o.get("splitOn", True):
                            self.say("断句已关闭 · 沿用原时间轴")
                            if a == "reflow":
                                r = [[x, y, s, ""] for x, y, s, _ in r]
                        elif o["translate"] and o["quality"].startswith("标准"):
                            fused = True
                            if a != "reflow":
                                meta.update(
                                    words=words,
                                    duration=duration,
                                    source=src,
                                    pendingSmart=True,
                                    recognition=[
                                        "v26.6-beta",
                                        o.get("vocal"),
                                        o.get("cuda"),
                                        o.get("quality"),
                                        o.get("gapRecover"),
                                        o["lang"],
                                        o["asrpath"],
                                        (o.get("cloud") or {}).get("model"),
                                    ],
                                    rawRows=r,
                                )
                                r = []
                                commit()
                            r = j.smart(words, duration)
                        else:
                            r = j.refine(words, duration)
                    if r:
                        for k in ("rawRows", "pendingSmart", "recognition"):
                            meta.pop(k, None)
                        meta.update(
                            words=words,
                            duration=duration,
                            doneRows=[],
                            translationKey=o["target"]
                            if fused or o["translate"] and all(x[3] for x in r)
                            else None,
                            reference=j.context,
                            source=src,
                            reviewed=False,
                            versions={},
                        )
                        o.update(overrides={}, suggestions={})
                        fresh = bool(words) and o.get("splitOn", True)
                        commit()
                if (
                    a in ("auto", "gen")
                    and r
                    and not fresh
                    and o.get("splitOn")
                    and o.get("protectTurns")
                    and not any(x[3] for x in r)
                ):
                    from lingua import split_marked

                    marked = split_marked(r)
                    if marked != r:
                        save(
                            path.with_name(
                                path.stem
                                + "-before-"
                                + datetime.now().strftime("%Y%m%d%H%M%S%f")
                                + ".json"
                            ),
                            meta,
                        )
                        r = marked
                        commit()
                if not r:
                    raise ValueError("没有字幕，请先识别或导入字幕")
                if a == "line":
                    meta.setdefault("history", []).append(
                        dict(
                            at=datetime.now().isoformat(),
                            engine=o["engineBox"],
                            model=Path(o["api"]["model"]).name,
                            rows=copy.deepcopy(r),
                        )
                    )
                    meta["history"] = meta["history"][-8:]
                    j.translate(r, commit, self.ids)
                    for ix in self.ids:
                        o["suggestions"].pop(str(r[ix][0]), None)
                    commit()
                if a in ("auto", "gen", "reflow") and o["translate"]:
                    key = o["target"]
                    old = meta.get("translationKey")
                    if old and old != key:
                        meta.setdefault("versions", {})[old] = [x[3] for x in r]
                        prev = meta["versions"].get(key, [])
                        for k, z in enumerate(r):
                            z[3] = prev[k] if len(prev) == len(r) else ""
                        meta["doneRows"] = []
                        o["suggestions"] = {}
                    meta["translationKey"] = key
                    needed = any(not z[3] for z in r)
                    if needed:
                        if not j.context:
                            j.understand(r)
                        meta["reference"] = j.context
                        j.translate(r, commit)
                        if fresh:
                            pace(r, o, meta.get("duration", 0))
                            commit()
                    if o["review"] and (needed or not meta.get("reviewed")):
                        j.translate(r, commit, review=True)
                        meta["reviewed"] = True
                        commit()
                if a == "auto" and len(self.files) > 1 and o["engineBox"] == "API":
                    if len(futures) > 1:
                        futures[-2].result()
                    self._emit_progress(f, "等待合成", 0)
                    futures.append(pool.submit(render, f, r, o, i))
                    continue
                if a in ("auto", "video", "sub"):
                    self.result = str(j.export(f, r, a != "sub"))
                self._emit_progress(
                    f,
                    "已导出" if a in ("auto", "video") else "已完成",
                    round(99 * (i + 1) / len(self.files)),
                )
            except Cancel:
                self._emit_progress(f, "已暂停", 0)
                break
            except Exception as e:
                self.errors.append(Path(f).name + " · " + str(e))
                self._emit_progress(f, "失败 · " + str(e)[:50], 0)
                self.status.emit(self.task_id, self.errors[-1])
                with open("cache/error.log", "a", encoding="utf8") as log:
                    traceback.print_exc(file=log)
            finally:
                p = o.get("api")
                nxt = self.options[i + 1] if i + 1 < len(self.files) else {}
                if (
                    not j.stop
                    and p
                    and p.get("_server")
                    and (nxt.get("api") or {}).get("kind") == "GGUF"
                    and nxt["api"]["model"] == p["model"]
                ):
                    if nxt.get("review") is nxt["api"]:
                        nxt["review"] = p
                    nxt["api"] = p
                else:
                    offline.release(p)
                if j.calls > meter[0] and f:
                    try:
                        record = ROOT / "cache" / ("cost-" + proj(f).stem + ".json")
                        history = read(record, [])
                        history.append(
                            [
                                datetime.now().isoformat(),
                                o["engineBox"],
                                j.calls - meter[0],
                                j.tokens - meter[1],
                                j.cost - meter[2],
                            ]
                        )
                        save(record, history)
                    except Exception:
                        pass
        pool.shutdown(wait=True)
        j.model = None
        j.mdx = None


class View(QGraphicsView):
    def __init__(self):
        self.boxes = []
        self.sc = QGraphicsScene()
        super().__init__(self.sc)
        self.item = QGraphicsVideoItem()
        self.sc.addItem(self.item)
        self.text = QGraphicsTextItem()
        self.sc.addItem(self.text)
        self.setBackgroundBrush(QColor("#0b1019"))
        self.setMinimumSize(300, 180)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.Antialiasing)
        self.item.nativeSizeChanged.connect(self.fit)

    def fit(self, *args):
        s = self.item.nativeSize()
        w = round(1080 * s.width() / s.height()) if s.height() > 0 else 1920
        self.item.setSize(QSizeF(w, 1080))
        self.setSceneRect(0, 0, w, 1080)
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def renderText(self, r, o, w):
        for obj in getattr(self, "overlay", []):
            self.sc.removeItem(obj)
        self.overlay = []
        self.boxes = []
        self.text.setVisible(not self.host.f)
        if not self.host.f:
            self.text.setTextWidth(w)
            self.text.setHtml(
                '<p align="center" style="color:#9ab0c9;font-size:54px">拖入视频或音频<br><span style="font-size:32px">MP4　 MOV　 MKV　 MP3　 WAV</span></p>'
            )
            self.text.setPos(0, 440)
            return

        def rect(x, y, l, h, col):
            self.overlay.append(self.sc.addRect(x, y, l, h, QPen(Qt.NoPen), QBrush(col)))

        if o["avoid"] == "背景遮盖":
            c = QColor(o["maskColor"])
            c.setAlphaF(o["opacity"] / 100)
            rect(0, o["maskY"] * 10.8, w, o["maskH"] * 10.8, c)
        if (
            not self.host.editor.isHidden()
            and not self.host.player.isPlaying()
            and self.host.guides.isChecked()
        ):
            self.overlay.append(
                self.sc.addRect(
                    0.05 * w, 54, 0.9 * w, 972, QPen(QColor("#9954deb8"), 2, Qt.DashLine)
                )
            )
            if o["band"] and o["avoid"] == "智能避让":
                rect(0, o["band"][0], w, o["band"][1] - o["band"][0], QColor("#38ffb52e"))
        if o["avoid"] in ("高斯模糊", "马赛克") and not self.host.player.isPlaying():
            rx, ry, rw, rh = self.host.region
            self.overlay.append(
                self.sc.addRect(
                    rx * w / 100,
                    ry * 10.8,
                    rw * w / 100,
                    rh * 10.8,
                    QPen(QColor("#ffd071"), 2, Qt.DashLine),
                )
            )
        if not r:
            return
        self.boxes = placement(r, o, w)
        for k, lines, x, y, width, h in self.boxes:
            fx = fo.style(o, k)
            if fx["plate"]:
                c = QColor(fx["platecolor"])
                c.setAlphaF(fx["plate"] / 100)
                rect(x - width / 2, y - h / 2, width, h, c)
            for i, s in enumerate(lines):
                path = QPainterPath()
                path.addText(0, 0, font(o, k), s)
                center = path.boundingRect().center()
                path.translate(
                    x - center.x(), y + (i - (len(lines) - 1) / 2) * fo.height(o, k) - center.y()
                )
                if fx["shadow"]:
                    c = QColor(fx["shadecolor"])
                    c.setAlphaF(fx["shade"] / 100)
                    self.overlay.append(
                        self.sc.addPath(
                            path.translated(fx["shadow"], fx["shadow"]), QPen(Qt.NoPen), QBrush(c)
                        )
                    )
                pen = QPen(
                    QColor(fx["edgecolor"]), 2 * fx["edge"], Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
                )
                if fx["edge"]:
                    self.overlay.append(self.sc.addPath(path, pen, QBrush(Qt.black)))
                col = QColor(o[k + "color"])
                col.setAlphaF(fx["alpha"] / 100)
                self.overlay.append(self.sc.addPath(path, QPen(Qt.NoPen), QBrush(col)))

    def centerLines(self, x=None, y=None):
        for item in getattr(self, "centers", []):
            self.sc.removeItem(item)
        self.centers = []
        if x is None:
            return
        width = self.sceneRect().width()
        for v, line in [(x, (width / 2, 0, width / 2, 1080)), (y, (0, 540, width, 540))]:
            snap = abs(v - 50) < 1.6
            pen = QPen(
                QColor("#54ffe0" if snap else "#cbffffff"),
                2 if snap else 1,
                Qt.SolidLine if snap else Qt.DashLine,
            )
            pen.setCosmetic(True)
            item = self.sc.addLine(*line, pen)
            item.setZValue(200)
            self.centers.append(item)

    def mousePressEvent(self, e):
        pt = self.mapToScene(e.pos())
        for k, ls, x, y, w, h in reversed(self.boxes):
            if abs(pt.x() - x) < w / 2 + 12 and abs(pt.y() - y) < h / 2 + 12:
                a = self.host
                a.player.pause()
                self.setFocus()
                if a.scope.currentIndex() or e.modifiers() & Qt.AltModifier:
                    a.scope.setCurrentIndex(1 if k == "src" else 2)
                self.scaling = k if e.modifiers() & Qt.ShiftModifier else None
                self.oldSize = a.opts[k + "size"].value()
                self.drag = (pt, a.xval.value(), a.yval.value())
                self.setCursor(Qt.ClosedHandCursor)
                if not self.scaling:
                    self.centerLines(a.xval.value(), a.yval.value())
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if getattr(self, "drag", None):
            p, x, y = self.drag
            q = self.mapToScene(e.pos()) - p
            if self.scaling:
                self.host.opts[self.scaling + "size"].setValue(round(self.oldSize - q.y() / 4))
                self.host.preview()
                return
            nx = x + q.x() * 100 / self.sceneRect().width()
            ny = y + q.y() / 10.8
            self.centerLines(nx, ny)
            self.host.locate(50 if abs(nx - 50) < 1.6 else nx, 50 if abs(ny - 50) < 1.6 else ny)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self.centerLines()
        self.drag = None
        self.unsetCursor()
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e):
        dirs = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}
        if e.key() in dirs:
            x, y = dirs[e.key()]
            a = self.host
            a.locate(a.xval.value() + x, a.yval.value() + y)
            return
        super().keyPressEvent(e)


class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("译幕 AI  1.2  ·  字幕工作台")
        self.resize(1450, 900)
        self.setAcceptDrops(True)
        self.db = read("services.json", {})
        self.f = None
        self.rows = []
        self.busy = False
        self.hist = []
        self.redos = []
        self.last = ""
        self.opts = {}
        self.setWindowTitle(f"译幕 AI  {VERSION}    /    视频字幕工作台")
        self.region = [0, 65, 100, 35]
        self.looping = None
        self.doneRows = set()
        self.suggestions = {}
        self.folder = str(EXPORTS)
        self.currentJob = {}
        self.jobstate = read("queue.json", {})
        self.lastproject = read("recent.json", [])
        self.taskSeq = 0
        self._lastStageAt = 0.0
        self._migrationNotes = []
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 12)
        root.setSpacing(10)
        logo = title(f"译幕   /   AI     {VERSION}")
        logo.setStyleSheet(
            "font-size:18px;font-weight:600;letter-spacing:1px;padding:4px 16px 4px 8px;border-left:4px solid #cc784e"
        )
        self.easy = btn("简易模式", self.changeMode)
        self.switchFile = btn("更换视频", self.pick)
        self.switchFile.hide()

        def account():
            self.settings()
            self.simple.refresh()

        head = row(
            logo,
            self.switchFile,
            btn("新建", self.newProject),
            btn("打开", self.openproject),
            btn("保存", self.manualSave),
            self.easy,
            None,
            btn("任务中心", self.jobs),
            btn("模型管理", self.modelsPage),
            btn("API 管理", account),
            btn("设置", self.optionsPage),
            btn("导出  ↗", self.exportDialog, "go"),
        )
        self.hideHead = [head.itemAt(i).widget() for i in (2, 3, 4, 7, 8, 10, 11)]
        ui.app_ui.attach(self, head)
        root.addLayout(head)
        body = QSplitter(Qt.Horizontal)
        self.body = body
        root.addWidget(body, 1)
        body.setChildrenCollapsible(False)
        left, l = panel()
        self.left = left
        left.setMinimumWidth(182)
        left.setStyleSheet("QPushButton {padding-left:4px;padding-right:4px}")
        body.addWidget(left)
        l.addLayout(row(title("视频素材"), None, btn("＋ 导入", self.pick, "go")))
        self.files = QListWidget()
        self.files.setIconSize(QSize(68, 40))
        self.files.setWordWrap(True)
        self.files.currentRowChanged.connect(self.switch)
        l.addWidget(self.files, 4)
        l.addLayout(
            row(btn("文件夹", self.folderPick), btn("移除", self.remove), btn("最近", self.recent))
        )
        l.addWidget(title("任务记录"))
        self.log = QPlainTextEdit()
        self.log.setProperty("uiLog", True)
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(150)
        l.addWidget(self.log, 2)
        self.batch = QCheckBox("处理队列全部素材")
        l.addWidget(self.batch)
        self.pauseBtn = btn("暂停", self.pauseWork)
        self.stopbtn = btn("停止", self.cancel)
        l.addLayout(row(self.pauseBtn, self.stopbtn))
        midw = QWidget()
        mid = QVBoxLayout(midw)
        mid.setContentsMargins(4, 0, 4, 0)
        self.middle = mid
        body.addWidget(midw)
        self.vertical = QSplitter(Qt.Vertical)
        mid.addWidget(self.vertical, 1)
        self.vertical.setChildrenCollapsible(False)
        top = QWidget()
        up = QVBoxLayout(top)
        up.setContentsMargins(0, 0, 0, 0)
        self.vertical.addWidget(top)
        self.view = View()
        up.addWidget(self.view, 1)
        self.middle = up
        self.home = QWidget()
        home = QVBoxLayout(self.home)
        home.addStretch()
        self.welcome = title("导入视频，开始制作字幕")
        self.welcome.setStyleSheet("font-size:24px;font-weight:500;letter-spacing:1px")
        home.addWidget(self.welcome, 0, Qt.AlignCenter)
        home.addWidget(QLabel("拖放视频或音频至此"), 0, Qt.AlignCenter)
        home.addSpacing(16)
        home.addLayout(
            row(None, btn("＋ 选择素材", self.pick, "go"), btn("最近项目", self.recent), None)
        )
        home.addStretch()
        up.addWidget(self.home, 1)
        self.view.hide()
        self.player = QMediaPlayer()
        self.audio = QAudioOutput()
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.view.item)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 0)
        self.clock = QLabel("00:00 / 00:00")
        self.play = btn("▶", self.toggle)
        self.player.durationChanged.connect(lambda d: self.seek.setMaximum(d))
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.seek.sliderReleased.connect(lambda: self.player.setPosition(self.seek.value()))
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(
            lambda: self.play.setText("Ⅱ" if self.player.isPlaying() else "▶")
        )
        self.player.errorOccurred.connect(
            lambda: self.note("预览异常 · " + self.player.errorString())
        )
        rate = combo(["0.5×", "0.75×", "1×", "1.25×", "1.5×", "2×"])
        rate.setCurrentIndex(2)
        rate.setFixedWidth(80)
        rate.currentTextChanged.connect(lambda s: self.player.setPlaybackRate(float(s[:-1])))
        controls = row(
            btn("‹", lambda: self.step(-1)),
            self.play,
            btn("›", lambda: self.step(1)),
            self.clock,
            self.seek,
            rate,
            btn("位置", self.showPlacement),
            btn("全屏", self.full),
        )
        up.addLayout(controls)
        self.playerParts = [controls.itemAt(i).widget() for i in range(controls.count())]
        self.hidePlayer = [self.playerParts[i] for i in (0, 2, 5, 6)]
        self.editor = QWidget()
        edit = QVBoxLayout(self.editor)
        edit.setContentsMargins(0, 0, 0, 0)
        self.vertical.addWidget(self.editor)
        self.filter = combo(["双语对照", "仅看原文", "仅看译文", "问题字幕", "已校对", "待复核"])
        self.filter.setFixedWidth(128)
        self.filter.currentIndexChanged.connect(self.filterRows)
        self.find = QLineEdit()
        self.find.setPlaceholderText("搜索原文、译文或序号")
        self.find.textChanged.connect(self.filterRows)
        edit.addLayout(
            row(
                self.filter,
                self.find,
                btn("撤销", lambda: self.undo(False)),
                btn("重做", lambda: self.undo(True)),
                btn("拆分", self.split),
                btn("合并", self.merge),
                btn("更多 ▾", self.more),
            )
        )
        self.table = QTableWidget(0, 4)
        t = self.table
        t.setHorizontalHeaderLabels(["开始", "结束", "原文", "译文"])
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for k in (0, 1):
            t.horizontalHeader().setSectionResizeMode(k, QHeaderView.Fixed)
            t.setColumnWidth(k, 107)
        t.verticalHeader().setDefaultSectionSize(44)
        t.cellClicked.connect(self.jump)
        t.cellChanged.connect(self.edit)
        edit.addWidget(t, 1)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.customContextMenuRequested.connect(self.context)
        edit.addLayout(
            row(
                btn("重译", lambda: self.start("line")),
                btn("备选译文", self.candidates),
                btn("复核建议", self.reviewOne),
                btn("✓ 已校对", self.mark),
                None,
                btn("导入字幕", self.importsub),
                btn("导出字幕", lambda: self.start("sub")),
            )
        )
        self.vertical.setSizes([475, 255])
        self.right, rl = panel()
        self.right.setMinimumWidth(378)
        body.addWidget(self.right)
        body.setSizes([222, 852, 348])
        body.setStretchFactor(1, 1)
        self.pages = QStackedWidget()
        self.nav = QButtonGroup(self)
        grid = QGridLayout()
        for i, name in enumerate(["识别", "翻译", "样式", "位置", "导出", "高级"]):
            b = btn(name, lambda i=i: self.goto(i), "tab")
            b.setCheckable(True)
            self.nav.addButton(b, i)
            grid.addWidget(b, i // 3, i % 3)
        rl.addLayout(grid)
        rl.addWidget(self.pages, 1)
        pages = []
        for _ in range(6):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            page = QWidget()
            page.setObjectName("inside")
            page.setStyleSheet("QPushButton {padding-left:5px;padding-right:5px}")
            sc.setWidget(page)
            self.pages.addWidget(sc)
            lay = QVBoxLayout(page)
            lay.setContentsMargins(2, 8, 10, 8)
            lay.setSpacing(10)
            pages.append(lay)

        def field(k, name, w):
            self.opts[k] = w
            setattr(self, k, w)
            l.addLayout(row(name, w))
            return w

        def flag(k, name, default=False):
            b = QCheckBox(name)
            b.setChecked(default)
            self.opts[k] = b
            l.addWidget(b)
            return b

        l = pages[0]
        l.addWidget(title("字幕来源"))
        self.source = combo(["自动 · 软字幕优先", "语音识别", "画面硬字幕 OCR"])
        l.addWidget(self.source)
        l.addLayout(
            row(btn("框选文字区域", self.selectRegion), btn("导入字幕文件", self.importsub))
        )
        self.srcInfo = QLabel("选择素材后自动检测")
        self.srcInfo.setWordWrap(True)
        l.addWidget(self.srcInfo)
        l.addWidget(title("语音识别"))
        field(
            "lang",
            "原声",
            combo(
                [
                    "自动检测",
                    "zh 中文",
                    "en 英语",
                    "ja 日语",
                    "ko 韩语",
                    "fr 法语",
                    "es 西语",
                    "de 德语",
                    "ru 俄语",
                    "it 意大利语",
                    "pt 葡语",
                    "ar 阿语",
                    "th 泰语",
                    "vi 越南语",
                    "yue 粤语",
                ],
                True,
            ),
        )
        field("cloud", "识别服务", combo([]))
        field("whisper", "本地模型", combo(self.asrs()))
        self.whisper.view().setMinimumWidth(460)
        flag("cuda", "优先使用 GPU 显卡加速语音识别", True)
        self.asrHint = QLabel()
        self.asrHint.setWordWrap(True)
        self.asrHint.setStyleSheet(
            "color:#9ad6c8;font-size:12px;padding:6px 8px;background:#202f3b;border-left:3px solid #cc784e"
        )
        l.addWidget(self.asrHint)
        field("vocal", "强配乐人声分离", combo(["自动补听", "关闭", "全程干声识别"]))
        self.vocal.setToolTip(
            "仅用于本地 large-v3。自动模式对全语种空档与弱置信片段用 UVR 干声补听纠错（快速模式跳过），全程模式整片先分离干声。成片保留原声。"
        )
        self.whisper.currentTextChanged.connect(self.whisperInfo)
        self.cloud.currentIndexChanged.connect(self.whisperInfo)
        self.whisperInfo()
        l.addLayout(
            row(btn("管理本地模型", self.modelsPage), btn("刷新模型列表", self.modelReload))
        )
        self.cloud.currentIndexChanged.connect(lambda n: self.whisper.setEnabled(n <= 0))
        l.addWidget(btn("重新提取原文", lambda: self.start("extract")))
        l.addWidget(btn("OCR 与语音对照", lambda: self.start("compare")))
        l = pages[1]
        l.addWidget(title("翻译引擎"))
        self.engineGroup = QButtonGroup(self)
        self.online = btn("API 翻译", lambda: self.engineBox.setCurrentIndex(0), "tab")
        self.local = btn("本地显卡翻译", lambda: self.engineBox.setCurrentIndex(1), "tab")
        for i, b in enumerate([self.online, self.local]):
            b.setCheckable(True)
            self.engineGroup.addButton(b, i)
        l.addLayout(row(self.online, self.local))
        self.engineBox = combo(["API", "GGUF"])
        self.engineBox.setParent(self.right)
        self.engineBox.hide()
        self.opts["engineBox"] = self.engineBox
        self.api = combo([])
        self.localmodel = combo(self.locals())
        self.opts.update(api=self.api, localmodel=self.localmodel)
        l.addWidget(self.api)
        l.addWidget(self.localmodel)
        self.engineInfo = QLabel()
        self.engineInfo.setWordWrap(True)
        l.addWidget(self.engineInfo)
        self.review = combo([])
        self.opts["review"] = self.review
        self.reviewLabel = QLabel("复核服务")
        l.addLayout(row(self.reviewLabel, self.review))
        self.engineBox.currentIndexChanged.connect(self.syncEngine)
        self.api.currentTextChanged.connect(self.syncEngine)
        l.addWidget(title("语言与显示"))
        field(
            "target",
            "译为",
            combo(
                [
                    "简体中文",
                    "繁體中文",
                    "English",
                    "日本語",
                    "한국어",
                    "Français",
                    "Español",
                    "Deutsch",
                    "Русский",
                ],
                True,
            ),
        )
        field("mode", "字幕", combo(["双语 · 译文在上", "双语 · 原文在上", "仅原文", "仅译文"]))
        field(
            "tone",
            "风格",
            combo(
                [
                    "自动识别",
                    "标准自然",
                    "口语自然",
                    "影视字幕",
                    "历史人文",
                    "游戏视频",
                    "科技",
                    "新闻采访",
                    "教学课程",
                    "搞笑视频",
                    "专业学术",
                    "短视频",
                    "忠实直译",
                ],
                True,
            ),
        )
        self.splitOn = flag("splitOn", "启用断句", True)
        self.splitHint = QLabel()
        self.splitHint.setWordWrap(True)
        self.splitHint.setStyleSheet("color:#91b6ce;font-size:12px")
        l.addWidget(self.splitHint)
        self.tools12(l, field)
        self.analysisBox = flag("analysisOn", "全文分析与统一术语", True)
        self.splitOn.toggled.connect(self.syncSplit)
        self.quality.currentIndexChanged.connect(self.syncSplit)
        flag("cleanCN", "中文标点换空格", True)
        flag("protectTurns", "对话换人时分句", True)
        field("series", "作品名", combo([""], True)).lineEdit().setPlaceholderText(
            "选填，帮助统一专名"
        )
        self.domain = combo(wordbook.domains)
        self.domain.setParent(self.advanced)
        self.opts["domain"] = self.domain
        l.addWidget(btn("专名与翻译要求", self.glossary))
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        l.addWidget(self.estimate)
        l = pages[5]
        l.addWidget(title("翻译要求与术语表"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("填写专名、译名、翻译要求…")
        self.prompt.setFixedHeight(88)
        l.addWidget(self.prompt)
        field("fallback", "备用 API", combo([]))
        self.refresh()
        field("limit", "请求上限", spin(0, 99999))
        self.limit.setSpecialValueText("不限")
        field("parallel", "翻译并发", spin(4, 5)).setMinimum(1)
        field("retries", "重试次数", spin(2, 5))
        field("timeout", "超时（秒）", spin(150, 600)).setMinimum(10)
        field("budget", "估算费用上限", spin(0, 99999)).setSpecialValueText("不限")
        l.addWidget(QLabel("估算按自填价格和返回用量计算\n未报告用量或在途请求可能超限"))
        l.addWidget(btn("查看用量记录", self.usage))
        l = pages[3]
        self.placementUi(l, field)
        self.avoid.addItems(["高斯模糊", "马赛克"])
        l.addWidget(btn("框选模糊 / 马赛克区域", self.selectRegion))
        l = pages[2]
        l.addWidget(title("文字排版"))

        field(
            "preset",
            "模板",
            combo(["纪录片", "电影", "短视频", "双语学习", "新闻访谈", "历史人文", "极简字幕"]),
        )
        self.preset.activated.connect(self.template)
        self.preset.addItems(list(kit.styles))
        kit.options(self)
        l.setSpacing(16)
        l.addLayout(
            row(
                btn("字体库 / 导入", lambda: kit.choose(self)),
                btn("双语字体细节", lambda: kit.details(self)),
            )
        )
        l.addWidget(QLabel("本软件使用 HarmonyOS Sans 字体"))
        self.templates = read("styles.json", {})
        self.preset.addItems(list(self.templates))
        l.addLayout(row(btn("保存为新模板", self.saveStyle), btn("全屏预览 · Esc 返回", self.full)))
        for k, name, color, n in [("dst", "译文", "#ffde81", 56), ("src", "原文", "#ffffff", 42)]:
            z = QFontComboBox()
            z.currentTextChanged.connect(
                lambda t, z=z: (z.setToolTip(t), z.lineEdit().setCursorPosition(0))
            )
            z.setCurrentFont(QFont(kit.H if k == "dst" else "Inter"))
            z.setMinimumWidth(145)
            z.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            z.setMinimumHeight(38)
            self.opts[k + "font"] = z
            b = btn("", lambda k=k: self.color(k))
            b.setFixedSize(34, 32)
            self.opts[k + "color"] = b
            self.paintbtn(b, color)
            s = spin(n)
            s.setMinimum(10)
            s.setFixedWidth(78)
            self.opts[k + "size"] = s
            l.addWidget(title(name + "字体"))
            l.addWidget(z)
            l.addLayout(row("字号", s, None, "颜色", b))
        self.outline = spin(3, 12)
        self.shadow = spin(1, 10)
        self.bottom = spin(64, 900)
        self.opts.update(outline=self.outline, shadow=self.shadow, bottom=self.bottom)
        self.bottom.setParent(self.advanced)
        l.addWidget(title("通用效果"))
        l.addLayout(row("描边", self.outline, "阴影", self.shadow))
        self.box = QCheckBox("黑色底框")
        self.opts["box"] = self.box
        l.addWidget(self.box)
        l.addLayout(row(flag("bold", "粗体"), flag("italic", "斜体"), flag("underline", "下划线")))
        field("spacing", "字间距", spin(0, 24))
        field("alpha", "不透明度 %", spin(100, 100))
        field("fade", "淡入淡出 ms", spin(0, 1500))
        b = btn("", lambda: self.color("edge"))
        self.opts["edgecolor"] = b
        self.paintbtn(b, "#000000")
        l.addLayout(row("描边颜色", b))
        l = pages[4]
        l.addWidget(title("导出选项"))
        self.multi = QGroupBox("多版本 · 留空时使用翻译页的字幕模式")
        grid = QGridLayout(self.multi)
        for i, n in enumerate(["双语 · 译文在上", "双语 · 原文在上", "单语 · 原文", "单语 · 译文"]):
            b = QCheckBox(n)
            grid.addWidget(b, i // 2, i % 2)
            self.opts["variant" + str(i)] = b
        l.addWidget(self.multi)
        field(
            "soft",
            "封装",
            combo(["MP4 · 烧录字幕", "MKV · 可关闭字幕", "MOV · 烧录字幕", "MKV · 多字幕轨道"]),
        )
        field("codec", "编码", combo(["H.264", "H.265", "AV1"]))
        field("resolution", "高度", combo(["原始分辨率", "720", "1080", "1440", "2160", "自定义"]))
        self.cw = spin(1920, 8192)
        self.ch = spin(1080, 8192)
        self.opts.update(customW=self.cw, customH=self.ch)
        l.addLayout(row("自定义", self.cw, "×", self.ch))
        field("fps", "帧率", combo(["跟随原片", "24", "25", "30", "50", "60"]))
        field("crf", "质量（小值更清晰）", spin(18, 50))
        field("mbps", "码率 Mbps", spin(0, 300)).setSpecialValueText("自动")
        flag("nv", "优先使用 NVIDIA 编码", True)
        flag("copyAudio", "兼容时复制原始音频", True)
        l.addWidget(QLabel("默认保留 SRT、ASS、VTT 和 TXT"))
        flag("attachFonts", "MKV 附加可分发的内置开源字体")
        flag("lrcout", "同时生成 LRC")
        flag("csvout", "同时生成 CSV")
        field("fileRule", "命名", combo(["{原名}", "{原名}_翻译", "字幕_{原名}"], True))
        l.addLayout(row(btn("更改目录", self.chooseFolder), btn("打开目录", self.openFolder)))
        flag("openAfter", "完成后打开成品文件夹")
        for lay in pages:
            lay.addStretch()
        rl.addWidget(btn("生成字幕 / 继续翻译", lambda: self.start("gen")))
        rl.addWidget(btn("一键生成并导出", lambda: self.start("auto"), "go"))
        self.actions = [rl.itemAt(rl.count() - j).widget() for j in (1, 2)]
        self.timeline = QWidget()
        tl = QVBoxLayout(self.timeline)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(3)
        self.snap = QCheckBox("吸附")
        self.snap.setChecked(True)
        self.track = Track(self)
        tl.addLayout(
            row(
                title("时间轴"),
                self.snap,
                btn("循环本句", self.loop),
                btn("检查时间", self.validate),
                None,
                btn("适配", lambda: self.track.zoomTo(1)),
                btn("−", lambda: self.track.zoomBy(-1)),
                btn("＋", lambda: self.track.zoomBy(1)),
            )
        )
        tl.addWidget(self.track)
        root.addWidget(self.timeline)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setFormat("%p%")
        self.progress.setValue(0)
        self.status = QLabel("就绪")
        self.status.setMinimumWidth(260)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.eta = QLabel()
        self.eta.setFixedWidth(116)
        self.eta.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.device = QLabel()
        self.device.setMinimumWidth(118)
        self.outButton = btn("输出目录", self.openFolder)
        self.outButton.setMaximumWidth(165)
        root.addLayout(row(self.device, self.status, self.progress, self.eta, self.outButton))
        self.goto(1)

        cfg = read("prefs.json", {})
        self.prompt.setPlainText(cfg.pop("prompt", ""))
        if cfg.get("whisper") in ("kotoba-v2", "turbo"):
            old_w = cfg["whisper"]
            if "large-v3" in self.asr_ids():
                cfg["whisper"] = "large-v3"
                self._migrationNotes.append(
                    f"旧配置中的 {old_w} 已切换为内置主力 Whisper large-v3。"
                )
            else:
                cfg["whisper"] = "small"
                self._migrationNotes.append(
                    f"旧配置中的 {old_w} 已移除，当前已切换为 Whisper Small。"
                )
        if (
            "asr263" not in cfg
            and asr_id(cfg.get("whisper", "large-v3")) in ("small", "qwen3-asr-0.6b")
            and "large-v3" in self.asr_ids()
        ):
            cfg["whisper"] = "large-v3"
        if "splitOn" not in cfg and cfg.get("parallel") == 1:
            cfg["parallel"] = 4
        for k, v in cfg.items():
            w = self.opts.get(k)
            if isinstance(w, QComboBox):
                if k == "whisper":
                    vid = asr_id(v)
                    idx = next((i for i in range(w.count()) if asr_id(w.itemText(i)) == vid), -1)
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                else:
                    w.setCurrentText(v)
            elif isinstance(w, QSpinBox):
                w.setValue(v)
            elif isinstance(w, QCheckBox):
                w.setChecked(v)
            elif isinstance(w, QPushButton):
                self.paintbtn(w, v)
        if "pypos" not in cfg:
            self.opts["pypos"].setValue(max(5, 95 - round(self.bottom.value() / 10.8)))
        for box in (self.lang, self.tone):
            box.setProperty("localEdit", True)
            box.currentIndexChanged.connect(box.localizeEdit)
            box.activated.connect(box.localizeEdit)
        for box in (self.target, self.series, self.fileRule):
            box.setProperty("rawContent", True)
        self.simple = Simple(self)
        self.simple.target.setProperty("rawContent", True)
        rl.addWidget(self.simple, 1)
        self.simple.hide()
        self.coords()
        self.showMask()
        self.init20()
        self.syncSplit()
        self.whisperInfo()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.preview)
        self.timer.start(160)
        self.view.fit()
        QShortcut(QKeySequence("Esc"), self.view, activated=self.restore)
        self.note(
            "本地显卡翻译 · " + self.localmodel.currentText()
            if self.engineBox.currentIndex()
            else "翻译配置 · " + self.api.currentText()
            if self.api.currentIndex()
            else "选择本地模型，或在 API 管理中添加服务"
        )
        for tip in self._migrationNotes:
            self.note(tip)

    def locals(self):
        found = sorted(
            {
                p.name
                for mb in self._model_bases()
                for p in (mb / "翻译与扩展").glob("*.gguf")
                if (mb / "翻译与扩展").is_dir()
            }
        )
        return found or ["请先下载模型"]

    def _model_bases(self):
        roots = []
        for cand in [MODELS.parent, BASE / "模型" if BASE else None]:
            if cand and cand.is_dir() and cand not in roots:
                roots.append(cand)
        # If launched from 交付\<ver>\译幕AI\, also detect shared models in workspace root 译幕AI\模型\
        if BASE and BASE.parent.parent.name == "交付":
            parent_m = BASE.parent.parent.parent / "模型"
            if parent_m.is_dir() and parent_m not in roots:
                roots.append(parent_m)
        return roots

    def _ct2_path(self, mid):
        for mb in self._model_bases():
            d = mb / "翻译与扩展" / mid
            if (d / "model.bin").is_file() and (d / "config.json").is_file():
                return d
        return None

    def _ext_path(self, mid):
        if mid not in EXT_SPEC:
            return None
        sub, files = EXT_SPEC[mid]
        for mb in self._model_bases():
            d = mb / "扩展识别" / sub
            if all((d / f).is_file() for f in files):
                return d
        return None

    def _qwen06_path(self):
        for mb in self._model_bases():
            d = mb / "翻译与扩展" / "qwen3-asr-0.6b"
            if (d / "decoder.int8.onnx").is_file():
                return d
        return None

    def _aligner_path(self):
        for mb in self._model_bases():
            d = mb / "翻译与扩展" / "qwen3-forced-aligner-0.6b"
            if (d / "forced_aligner.onnx").is_file():
                return d
        return MODELS / "qwen3-forced-aligner-0.6b"

    def asr_ids(self):
        removed = {"kotoba-v2", "turbo", "qwen3-forced-aligner-0.6b"}
        names = []
        for mb in self._model_bases():
            td = mb / "翻译与扩展"
            if td.is_dir():
                for p in td.iterdir():
                    if (
                        p.is_dir()
                        and p.name.casefold() not in removed
                        and (p / "model.bin").is_file()
                        and (p / "config.json").is_file()
                        and p.name not in names
                    ):
                        names.append(p.name)
        if self._qwen06_path() and "qwen3-asr-0.6b" not in names:
            names.append("qwen3-asr-0.6b")
        for mid in EXT_SPEC:
            if self._ext_path(mid) and mid not in names:
                names.append(mid)
        order = {
            "large-v3": 0,
            "qwen3-asr-1.7b": 1,
            "canary-qwen-2.5b": 2,
            "cohere-transcribe-2b": 3,
            "parakeet-tdt-0.6b-v3": 4,
            "fun-asr-nano": 5,
            "thestage-whisper-turbo": 6,
            "qwen3-asr-0.6b": 7,
        }
        ordered = sorted(names, key=lambda n: (order.get(n, 50), n))
        if "small" not in ordered:
            ordered.append("small")
        return ordered

    def asrs(self):
        return [asr_label(k) for k in self.asr_ids()]

    def whisperInfo(self, *_):
        k = asr_id(self.whisper.currentText())
        self.lang.setEnabled(True)
        self.vocal.setEnabled(k == "large-v3" and self.cloud.currentIndex() <= 0)
        self.whisper.setToolTip(self.whisper.currentText())
        if self.cloud.currentIndex() > 0:
            self.asrHint.setText("当前使用已选的外部/云端识别服务")
        else:
            tag, desc = ASR_META.get(k, ("本地扩展模型", "本地语音识别模型"))
            self.asrHint.setText(f"定位：{tag}\n说明：{desc}")

    def goto(self, i):
        self.pages.setCurrentIndex(i)
        self.nav.button(i).setChecked(True)

    def syncEngine(self, *args):
        local = bool(self.engineBox.currentIndex())
        self.engineGroup.button(int(local)).setChecked(True)
        for w in [self.api, self.review, self.reviewLabel]:
            w.setVisible(not local)
        self.localmodel.setVisible(local)
        self.fallback.setEnabled(not local)
        p = self.db.get(self.api.currentText(), {})
        self.engineInfo.setText(
            "GGUF · 全程本机翻译，无云端回退"
            if local
            else ("当前模型  " + p.get("model", "请打开 API 管理添加服务"))
        )
        if hasattr(self, "device"):
            self.device.setText("●  本地显卡翻译   " if local else "●  API 翻译   ")

    def init20(self):
        self.syncEngine()
        self.jobtime = {}
        self.dl = None
        self.exportOnly = None
        self.activeStage = 0
        self.jobPrefs = read("queueprefs.json", {})
        self.paused = False
        self.ui = read("ui20.json", {})
        self.folder = self.ui.get("folder") or self.folder
        self.hotkeys = []
        self.shortcuts()
        if self.ui.get("geometry"):
            self.restoreGeometry(QByteArray.fromBase64(self.ui["geometry"].encode()))
        if self.ui.get("sizes"):
            self.body.setSizes(self.ui["sizes"])
            self.vertical.setSizes(self.ui["vertical"])
        self.theme(self.ui.get("light", False))
        if self.ui.get("easy"):
            self.changeMode()
        self.setMinimumSize(1024, 710)
        self.calcTimer = QTimer(self)
        self.calcTimer.timeout.connect(self.refreshStats)
        self.calcTimer.start(800)
        self.refreshStats()
        self.files.setDragDropMode(QAbstractItemView.InternalMove)
        self.files.setAcceptDrops(True)
        self.track.setToolTip(
            "滚轮平移，Ctrl + 滚轮缩放。拖动中间移动整句，拖动边缘调整时长。双击循环播放。"
        )
        if self.lastproject:
            self.welcome.setText("导入视频或继续上次制作")
        self.note("选择素材后，先生成字幕校对，或直接一键导出")

    def shortcuts(self):
        self.hotmap = {
            "播放 / 暂停": ("Space", self.toggle),
            "保存": ("Ctrl+S", self.manualSave),
            "撤销": ("Ctrl+Z", lambda: self.undo(False)),
            "重做": ("Ctrl+Y", lambda: self.undo(True)),
            "查找": ("Ctrl+F", self.find.setFocus),
            "拆分": ("Ctrl+B", self.split),
            "删除字幕": ("Delete", self.delete),
            "全屏": ("F11", self.full),
            "重译": ("Ctrl+Return", lambda: self.start("line")),
        }
        for sc in self.hotkeys:
            sc.setEnabled(False)
            sc.deleteLater()
        self.hotkeys = []
        for name, (key, fn) in self.hotmap.items():
            sc = QShortcut(QKeySequence(self.ui.get("keys", {}).get(name, key)), self)
            sc.activated.connect(fn)
            self.hotkeys.append(sc)

    def changeMode(self):
        if self.busy:
            return
        easy = not self.editor.isHidden()
        self.simple.toggle(easy)
        self.last = ""

    def refreshStats(self):
        if self.editor.isHidden():
            self.simple.visibility()
        if not self.busy:
            missing = [r for r in self.rows if not r[3]]
            count = sum(len(r[2]) for r in missing)
            if self.engineBox.currentIndex():
                s = "本机翻译 · 不调用付费翻译 API"
            elif missing:
                p = self.db.get(self.api.currentText(), {})
                a = round(count * 0.7 + 320 * math.ceil(len(missing) / 36))
                b = round(count * 0.6)
                cost = (a * p.get("price", 0) + b * (p.get("outprice") or p.get("price", 0))) / 1e6
                s = (
                    f"初译约 {a + b} tokens · "
                    + (f"估算 {cost:.4f}" if cost else "未填单价")
                    + "\n不含分析、断句和复核"
                )
            else:
                s = "识别后可估算初译用量" if not self.rows else "已完成译文 · 样式调整无需重译"
            self.estimate.setText(s)
        elif self.progress.value() > 2:
            sec = int(
                (time.monotonic() - self.started)
                * (100 - self.progress.value())
                / self.progress.value()
            )
            self.eta.setText(
                "已暂停" if self.worker.job.paused else f"约余 {sec // 60}分{sec % 60}秒"
            )

    def newProject(self):
        if self.busy:
            return
        self.files.clear()
        self.switch(-1)
        self.pick()

    def manualSave(self):
        if self.f and not self.busy:
            self.storemeta()
            self.note("已保存项目 · " + Path(self.f).name)
        save("prefs.json", self.prefs())

    def recent(self):
        names = [p for p in self.lastproject if Path(p).exists()]
        if not names:
            return self.openproject()
        f, ok = QInputDialog.getItem(self, "最近项目", "选择素材", names, 0, False)
        if ok:
            self.add([f])
            self.files.setCurrentRow(self.paths().index(f))

    def folderPick(self):
        d = QFileDialog.getExistingDirectory(self, "导入文件夹")
        if d:
            self.add(
                [
                    str(f)
                    for f in Path(d).rglob("*")
                    if f.suffix.lower()
                    in ".mp4 .mov .mkv .webm .avi .flv .ts .m4a .wav .mp3 .flac .aac .wmv .m4v".split()
                ]
            )

    def chooseFolder(self):
        d = QFileDialog.getExistingDirectory(self, "保存成品到", self.folder)
        if d:
            self.folder = d
            self.ui["folder"] = None if Path(d) == EXPORTS else d
            save("ui20.json", self.ui)

    def openFolder(self):
        Path(self.folder).mkdir(exist_ok=True, parents=True)
        os.startfile(self.folder)

    def exportDialog(self):
        if not self.f:
            return warn("请先导入视频")
        self.goto(4)
        dlg = QDialog(self)
        dlg.setWindowTitle("导出  /  " + Path(self.f).name)
        dlg.resize(510, 680)
        l = QVBoxLayout(dlg)
        pg = self.pages.widget(4)
        self.pages.removeWidget(pg)
        l.addWidget(pg)
        dest = QLabel(self.folder)
        dest.setWordWrap(True)
        l.addWidget(dest)

        def start(a):
            dlg.accept()
            self.start(a)

        l.addLayout(
            row(
                btn("返回预览", dlg.reject),
                btn("只导出字幕", lambda: start("sub")),
                btn("导出视频", lambda: start("video"), "go"),
            )
        )
        dlg.exec()
        self.pages.insertWidget(4, pg)
        self.goto(4)

    def step(self, delta):
        self.player.pause()
        self.player.setPosition(
            max(0, self.player.position() + round(delta * 1000 / getattr(self, "frameRate", 25)))
        )

    def loop(self):
        if self.looping:
            self.looping = None
            self.player.pause()
            self.note("循环已关闭")
            return
        if not self.ids():
            return self.note("请先选中一条字幕")
        self.looping = self.rows[self.ids()[0]][:2]
        self.player.setPosition(self.looping[0])
        self.player.play()
        self.note("正在循环播放，点「循环本句」结束")

    def mark(self):
        if self.busy:
            return
        for i in self.ids():
            k = str(self.rows[i][0])
            self.doneRows.symmetric_difference_update([k])
        self.storemeta()
        self.draw()

    def filterRows(self, *_):
        if not hasattr(self, "table"):
            return
        k = self.filter.currentIndex()
        q = self.find.text().strip().lower()
        t = self.table
        t.setColumnHidden(2, k == 2)
        t.setColumnHidden(3, k == 1)
        for i, r in enumerate(self.rows):
            key = str(r[0])
            bad = self.risk(i)
            t.setRowHidden(
                i,
                (bool(q) and q not in " ".join([str(i + 1), r[2], r[3]]).lower())
                or k == 3
                and not bad
                or k == 4
                and key not in self.doneRows
                or k == 5
                and key not in self.suggestions,
            )

    def risk(self, i):
        a, b, x, y = self.rows[i]
        if (
            a < 0
            or a >= b
            or i
            and a < self.rows[i - 1][1]
            or not y
            and self.mode.currentIndex() != 2
        ):
            return "#ff8088"
        if str(a) in self.suggestions:
            return "#ffe577"
        if (
            b - a < self.opts["minms"].value()
            or b - a > self.opts["maxms"].value()
            or len(y or x) * 1000
            > (b - a) * (self.opts["cps"].value() if re.search("[一-龥]", y or x) else 19)
        ):
            return "#ffb064"
        return ""

    def context(self, pt):
        m = QMenu(self)
        for t, fn in [
            ("备选译文", self.candidates),
            ("复核建议", self.reviewOne),
            ("标记 / 取消校对", self.mark),
            ("循环本句", self.loop),
            ("重新翻译", lambda: self.start("line")),
            ("删除", self.delete),
        ]:
            if t in ("循环本句", "删除"):
                m.addSeparator()
            m.addAction(t, fn)
        m.exec(self.table.viewport().mapToGlobal(pt))

    def reviewOne(self):
        if not self.ids() or self.busy:
            return
        i = self.ids()[0]
        r = self.rows[i]
        k = str(r[0])
        if k not in self.suggestions:
            return self.note("当前字幕没有复核建议")
        suggest = self.suggestions[k]
        if suggest.startswith("原文已改"):
            return self.start("line")
        if suggest.startswith("语音原文｜"):
            if (
                QMessageBox.question(
                    self, "OCR 与语音对照", r[2] + "\n" + suggest + "\n\n用语音原文替换画面文字吗？"
                )
                == QMessageBox.Yes
            ):
                self.before()
                r[2] = suggest.split("｜", 1)[1]
                r[3] = ""
            self.suggestions.pop(k)
            self.commit()
            return
        ans = QMessageBox.question(
            self,
            "复核译文",
            f"当前译文\n{r[3]}\n\n建议译文\n{suggest}\n\n采用建议？",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
        )
        if ans == QMessageBox.Cancel:
            return
        self.before()
        if ans == QMessageBox.Yes:
            r[3] = suggest
        self.suggestions.pop(k)
        self.doneRows.add(k)
        self.commit()

    def candidates(self):
        if not self.ids() or self.busy:
            return
        i = self.ids()[0]
        o = self.options()
        p = o["api"]
        if not p:
            return warn("请先配置翻译服务")
        self.start("candidates")

    def pauseWork(self):
        if self.busy:
            j = self.worker.job
            j.paused = not j.paused
            self.pauseBtn.setText("继续" if j.paused else "暂停")
            self.note("当前步骤结束后暂停" if j.paused else "继续处理")

    def selectRegion(self):
        if not self.f:
            return
        self.player.pause()
        dlg = QDialog(self)
        dlg.setWindowTitle("拖动框选文字或遮盖区域")
        l = QVBoxLayout(dlg)
        snap = self.view.item.videoSink().videoFrame().toImage()
        if snap.isNull():
            return warn("请先播放视频并暂停在有字幕的位置")
        img = QPixmap.fromImage(snap).scaled(900, 540, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        class Crop(QLabel):
            def mousePressEvent(s, e):
                s.p = e.position().toPoint()
                s.rb.setGeometry(QRect(s.p, QSize()))
                s.rb.show()

            def mouseMoveEvent(s, e):
                s.rb.setGeometry(
                    QRect(s.p, e.position().toPoint()).normalized().intersected(s.rect())
                )

        im = Crop()
        im.setPixmap(img)
        im.setFixedSize(img.size())
        im.rb = QRubberBand(QRubberBand.Rectangle, im)
        l.addWidget(im)
        l.addWidget(btn("使用选区", dlg.accept, "go"))
        if dlg.exec():
            b = im.rb.geometry()
            if b.width() < 10 or b.height() < 8:
                return
            self.last = ""
            self.region = [
                round(100 * n / k, 2)
                for n, k in zip(
                    [b.x(), b.y(), b.width(), b.height()], [img.width(), img.height()] * 2
                )
            ]
            self.storemeta()
            self.note("选区已保存 · " + str(self.region))

    def usage(self):
        data = [
            (f.stem[6:14], read(f, {}))
            for f in sorted(Path("cache").glob("usage-*.json"), reverse=True)
        ]
        info = []
        if self.f:
            history = read(ROOT / "cache" / ("cost-" + proj(self.f).stem + ".json"), [])
            info.append(
                "当前视频 · %d 次 · %d tokens · 估算 %.5f"
                % (
                    sum(r[2] for r in history),
                    sum(r[3] for r in history),
                    sum(r[4] for r in history),
                )
            )
        for k in (8, 6):
            for d in sorted({a[:k] for a, _ in data}, reverse=True)[:15]:
                z = [r for a, r in data if a.startswith(d)]
                info.append(
                    f"{d}    {sum(i.get('requests', 0) for i in z)} 次    {sum(i.get('tokens', 0) for i in z)} tokens    估算 {sum(i.get('estimated', 0) for i in z):.5f}"
                )
        QMessageBox.information(
            self, "每日 / 每月汇总 · 需使用相同币种", "\n".join(info) or "暂无记录"
        )

    def theme(self, light):
        self.ui["light"] = light
        s = LIGHT if light else DARK
        if hasattr(self, "asrHint"):
            self.asrHint.setStyleSheet(
                "color:#334155;font-size:12px;padding:8px 10px;background:#f8fafc;border:1px solid #e2e8f0;border-left:3px solid #d97745;border-radius:6px"
                if light
                else "color:#9ad6c8;font-size:12px;padding:6px 8px;background:#202f3b;border-left:3px solid #cc784e"
            )
        if hasattr(self, "splitHint"):
            self.splitHint.setStyleSheet(
                "color:#475569;font-size:12px" if light else "color:#91b6ce;font-size:12px"
            )
        dialogTheme.apply(app, light, s)

    def optionsPage(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"设置  /  译幕 AI {VERSION}")
        l = QVBoxLayout(dlg)
        tabs = QTabWidget()
        l.addWidget(tabs)
        page = QWidget()
        v = QVBoxLayout(page)
        tabs.addTab(page, "常规与隐私")
        light = QCheckBox("浅色主题")
        light.setChecked(self.ui.get("light", False))
        light.toggled.connect(self.theme)
        v.addWidget(light)
        v.addWidget(
            btn(
                "恢复默认布局",
                lambda: (self.body.setSizes([222, 852, 348]), self.vertical.setSizes([475, 255])),
            )
        )
        v.addWidget(btn("打开个人数据目录", lambda: os.startfile(ROOT)))
        v.addWidget(btn("更改输出路径", self.chooseFolder))
        prefs = read("paths.json", {})
        dest = QWidget()
        dl = QVBoxLayout(dest)
        tabs.addTab(dest, "存储路径")
        dl.addWidget(QLabel("更改后下次启动生效。原有文件不会自动迁移。"))

        def folderButton(name, key, folder):
            label = QLabel(str(folder))
            label.setWordWrap(True)

            def choose():
                v = QFileDialog.getExistingDirectory(dlg, name, label.text())
                if v:
                    prefs[key] = v
                    label.setText(v)

            dl.addWidget(btn(name, choose))
            dl.addWidget(label)

        folderButton("额外模型目录", "models", MODELS)
        folderButton("项目目录", "projects", PROJECTS)
        folderButton("识别临时文件", "cache", TEMPFILES)
        dl.addStretch()

        def clear():
            if (
                not self.busy
                and QMessageBox.question(
                    dlg, "删除配置", "确定删除当前账户的所有 API 配置？备份不会删除。"
                )
                == QMessageBox.Yes
            ):
                self.db.clear()
                save("services.json", {})
                self.refresh()

        def exportConfig():
            p = QFileDialog.getSaveFileName(
                dlg, "导出不含密钥的样式设置", "字幕样式.json", "JSON (*.json)"
            )[0]
            if p:
                save(
                    p,
                    {
                        k: v
                        for k, v in self.prefs().items()
                        if k.startswith(("dst", "src"))
                        or k
                        in ("pxpos", "pypos", "outline", "gap", "cps", "zhlen", "enlen", "bottom")
                    },
                )

        v.addWidget(btn("导出样式与断句设置", exportConfig))
        v.addWidget(btn("清空本机 API 配置", clear))
        v.addWidget(
            QLabel(
                "缓存占用 %.1f MB"
                % (sum(p.stat().st_size for p in Path("cache").rglob("*") if p.is_file()) / 1e6)
            )
        )
        v.addWidget(btn("使用说明", lambda: os.startfile(ROOT / "使用说明.txt")))
        v.addWidget(btn("组件许可", lambda: os.startfile(ROOT / "licenses")))
        v.addStretch()
        page = QWidget()
        form = QFormLayout(page)
        tabs.addTab(page, "快捷键")
        edits = {}
        for n, (key, _) in self.hotmap.items():
            w = QKeySequenceEdit(QKeySequence(self.ui.get("keys", {}).get(n, key)))
            edits[n] = w
            form.addRow(n, w)
        l.addWidget(btn("保存", dlg.accept, "go"))
        if dlg.exec():
            save("paths.json", prefs)
            self.ui["keys"] = {n: w.keySequence().toString() for n, w in edits.items()}
            self.shortcuts()
            save("ui20.json", self.ui)

    def jobs(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("批量任务中心")
        dlg.resize(760, 460)
        l = QVBoxLayout(dlg)
        lst = QListWidget()
        l.addWidget(lst)

        def fresh():
            idx = lst.currentRow()
            lst.clear()
            for f in dict.fromkeys(self.paths() + list(self.jobstate)):
                item = QListWidgetItem(self.jobstate.get(f, "等待")[:34] + "     " + Path(f).name)
                item.setToolTip(f)
                lst.addItem(item)
            lst.setCurrentRow(idx)

        timer = QTimer(dlg)
        timer.timeout.connect(fresh)
        timer.start(900)
        fresh()

        def restore(only=False):
            if self.busy:
                return
            files = [
                f
                for f in self.jobstate
                if (not only or self.jobstate[f].startswith("失败"))
                and self.jobstate[f] != "已导出"
                and Path(f).is_file()
            ]
            if not files:
                return warn("没有可恢复任务")
            self.files.clear()
            self.add(files)
            self.batch.setChecked(True)
            dlg.accept()

        def assign():
            if lst.currentItem() and not self.busy:
                f = lst.currentItem().toolTip()
                self.jobPrefs[f] = self.prefs()
                self.jobstate[f] = "已指定设置"
                self.persistQueue()
                fresh()

        l.addWidget(
            QLabel(
                "素材栏可拖动排序。恢复后检查设置，再点一键生成并导出。暂停在当前处理步骤完成后生效。"
            )
        )
        l.addLayout(
            row(
                btn("当前设置用于所选", assign),
                btn("恢复未完成", restore),
                btn("载入失败任务", lambda: restore(True)),
                btn("暂停 / 继续", self.pauseWork),
                btn("停止", self.cancel),
            )
        )
        dlg.exec()
        timer.stop()

    def persistQueue(self):
        save("queue.json", self.jobstate)
        save("queueprefs.json", self.jobPrefs)

    def modelReload(self):
        old_l = self.localmodel.currentText()
        self.localmodel.clear()
        self.localmodel.addItems(self.locals())
        self.localmodel.setCurrentText(old_l)
        old_w = asr_id(self.whisper.currentText())
        vals = self.asrs()
        self.whisper.clear()
        self.whisper.addItems(vals)
        idx = next((i for i, v in enumerate(vals) if asr_id(v) == old_w), 0)
        self.whisper.setCurrentIndex(idx)
        self.whisperInfo()
        self.note(f"模型列表已刷新（检测到 {len(vals)} 个本地识别模型）")

    def modelsPage(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("模型管理  /  本机资源")
        dlg.resize(680, 580)
        l = QVBoxLayout(dlg)
        l.addWidget(title("已检测到的本地语音识别与翻译模型"))
        installedList = QListWidget()
        installedList.setMinimumHeight(180)
        l.addWidget(installedList)
        l.addWidget(title("在线下载本地翻译模型（GGUF）"))
        opts = combo(["Qwen " + k + " · Q4_K_M" for k in fetch.GG])
        l.addWidget(opts)
        state = QLabel()
        state.setObjectName("data")
        state.setWordWrap(True)
        l.addWidget(state)
        info = QLabel(
            "内置 Qwen3-ASR 0.6B、Qwen3-ForcedAligner 0.6B 与 Whisper Small，可离线精准识别与逐词对齐。扩展语音模型自动从「模型\\扩展识别」与「模型\\翻译与扩展」检测。"
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        l.addWidget(info)

        def update():
            self.modelReload()
            installedList.clear()
            for m in self.asrs():
                installedList.addItem("语音识别  ·  " + m)
            for g in self.locals():
                if g.endswith(".gguf"):
                    installedList.addItem("本地翻译  ·  " + g)
            total_gb = (
                sum(
                    f.stat().st_size
                    for mb in self._model_bases()
                    for f in mb.rglob("*")
                    if f.is_file()
                )
                / 1e9
            )
            state.setText(
                f"已检测到 {len(self.asr_ids())} 个本地语音识别模型，模型目录总占用 {total_gb:.2f} GB"
            )

        update()

        def importModel():
            if self.busy or self.dl and self.dl.isRunning():
                return warn("请等待当前任务结束后导入。")
            from import24 import ImportDialog

            wizard = ImportDialog(dlg, MODELS)
            if not wizard.exec():
                return
            path, voice = wizard.resultModel
            update()
            if wizard.use.isChecked():
                if voice:
                    self.cloud.setCurrentIndex(0)
                    self.whisper.setCurrentText(path.name)
                    self.whisperInfo()
                else:
                    self.localmodel.setCurrentText(path.name)
                    self.engineBox.setCurrentIndex(1)
                save("prefs.json", self.prefs())
            self.simple.refresh()
            state.setText(("已选用  " if wizard.use.isChecked() else "已导入  ") + path.name)

        l.addLayout(
            row(
                btn("导入外部模型", importModel, "go"),
                btn("打开模型目录", lambda: os.startfile(MODELS)),
            )
        )

        def remove():
            items = [x for x in self.locals() if x.endswith(".gguf")] + [
                name
                for name in self.asr_ids()
                if name not in ("small", "qwen3-asr-0.6b") and name not in EXT_SPEC
            ]
            if not items or self.busy or self.dl and self.dl.isRunning():
                return
            k, ok = QInputDialog.getItem(
                dlg, "移除模型", "将模型移至个人数据目录下的回收区", items, 0, False
            )
            if ok:
                dst = ROOT / "recycle"
                dst.mkdir(exist_ok=True)
                (MODELS / k).rename(dst / (str(int(time.time())) + "-" + k))
                update()

        def download():
            if self.dl and self.dl.isRunning():
                return
            k = opts.currentText().split()[1]
            self.dl = Downloader(k)
            self.dl.msg.connect(state.setText)
            self.dl.finished.connect(self.modelReload)
            self.dl.start()

        l.addLayout(
            row(
                btn("下载 / 续传", download),
                btn("暂停", lambda: setattr(self.dl, "stop", True) if self.dl else None),
                btn("移除", remove),
            )
        )
        l.addWidget(
            btn(
                "检测 GPU",
                lambda: state.setText(
                    "\n".join(" · ".join(z) for z in offline.devices()) or "未检测到 Vulkan 显卡"
                ),
            )
        )
        l.addWidget(btn("测试本地模型", lambda: (dlg.accept(), self.start("bench"))))
        dlg.exec()

    def refresh(self):
        for w, t in [
            (self.api, "未配置"),
            (self.review, "不校对"),
            (self.cloud, "本地离线模型（默认）"),
            (self.fallback, "不启用"),
        ]:
            old = w.currentText()
            w.clear()
            names = (
                [n for n, p in self.db.items() if can_asr(p)]
                if w == self.cloud
                else [n for n, p in self.db.items() if not can_asr(p)]
            )
            w.addItems([t] + names)
            w.setCurrentText(old)
            if w == self.api and not w.currentIndex() and names:
                w.setCurrentIndex(1)

    def settings(self):
        dlg = Settings(self)
        if dlg.exec():
            self.refresh()
            self.syncEngine()
            if dlg.saved and can_asr(self.db.get(dlg.saved)):
                self.note("语音模型已保存，可在识别页选择")
            elif dlg.saved:
                self.api.setCurrentText(dlg.saved)
                self.note("已保存并选用翻译配置 · " + dlg.saved)
            save("prefs.json", self.prefs())

    def paintbtn(self, b, v):
        b.setProperty("hex", v)
        b.setStyleSheet("background:" + v + ";border:0")

    def color(self, k):
        b = self.opts[k + "color"]
        v = QColorDialog.getColor(QColor(b.property("hex")), self)
        if v.isValid():
            self.paintbtn(b, v.name())

    def saveStyle(self):
        n, ok = QInputDialog.getText(self, "保存样式", "新模板名称")
        if not ok or not n.strip():
            return
        if self.preset.findText(n) >= 0:
            return warn("模板已存在，请使用其他名称")
        self.templates[n] = {
            k: v
            for k, v in self.prefs().items()
            if k.startswith(("dst", "src"))
            or k
            in [
                "outline",
                "shadow",
                "bottom",
                "box",
                "gap",
                "pxpos",
                "pypos",
                "independent",
                "maskY",
                "maskH",
                "maskColor",
                "opacity",
                "avoid",
                "zhlen",
                "enlen",
                "cps",
                "minms",
                "maxms",
                "pausems",
                "alpha",
                "spacing",
                "bold",
                "italic",
                "underline",
                "edgecolor",
                "fade",
            ]
        }
        save("styles.json", self.templates)
        self.preset.addItem(n)
        self.preset.setCurrentText(n)

    def template(self, i):
        if 7 <= i < 7 + len(kit.styles):
            return kit.preset(self, i - 7)
        if i >= 7 + len(kit.styles):
            for k, v in self.templates[self.preset.currentText()].items():
                w = self.opts[k]
                if isinstance(w, QComboBox):
                    w.setCurrentText(v)
                elif isinstance(w, QPushButton):
                    self.paintbtn(w, v)
                elif isinstance(w, QCheckBox):
                    w.setChecked(v)
                else:
                    w.setValue(v)
            self.coords()
            return
        for k in ("dst", "src"):
            self.opts[k + "Custom"].setChecked(False)
        for k, n in zip(
            ("dst", "src"),
            [(56, 42), (50, 38), (72, 52), (54, 54), (48, 38), (56, 42), (45, 35)][i],
        ):
            self.opts[k + "size"].setValue(n)
        self.paintbtn(
            self.opts["dstcolor"],
            ["#ffde81", "#ffffff", "#71ffbf", "#80deff", "#ffffff", "#f4d19a", "#ffffff"][i],
        )
        self.box.setChecked(i in (3, 4))
        self.bottom.setValue([64, 52, 180, 90, 75, 90, 55][i])
        self.opts["pypos"].setValue([89, 90, 76, 85, 87, 85, 90][i])
        self.coords()

    def prefs(self):
        return dict(
            asr23=True,
            asr263=True,
            prompt=self.prompt.toPlainText(),
            **{
                k: (asr_id(w.currentText()) if k == "whisper" else w.currentText())
                if isinstance(w, QComboBox)
                else w.value()
                if isinstance(w, QSpinBox)
                else w.isChecked()
                if isinstance(w, QCheckBox)
                else w.property("hex")
                for k, w in self.opts.items()
            },
        )

    def options(self, prefs=None):
        o = {**self.prefs(), **(prefs or {})}
        o.update(
            folder=self.folder,
            region=self.region,
            source=self.source.currentText()
            if prefs is None
            else o.get("source", "自动 · 软字幕优先"),
        )
        o["mode"] = self.mode.findText(o["mode"])
        o["lang"] = "" if o["lang"] == "自动检测" else o["lang"].split(" ")[0]
        code = self.soft.findText(o["soft"])
        o.update(
            soft=code in (1, 3),
            multimkv=code == 3,
            mov=code == 2,
            codec=self.codec.findText(o["codec"]),
            fps=int(o["fps"]) if o["fps"].isdigit() else 0,
        )
        o["variants"] = [i for i in range(4) if o["variant" + str(i)]] or [o["mode"]]
        if self.editor.isHidden() and prefs is None:
            o.update(
                variants=[o["mode"]],
                source="自动 · 软字幕优先",
                cloud="未启用",
                review="不校对",
                fallback="",
                soft=False,
                multimkv=False,
                mov=False,
                quality="标准 · AI 断句",
            )
        o["translate"] = any(n != 2 for n in o["variants"])
        o["whisper"] = asr_id(o.get("whisper", ""))
        if o["whisper"] in ("kotoba-v2", "turbo"):
            if "large-v3" in self.asr_ids():
                o["whisper"] = "large-v3"
                o["_migratedAsr"] = True
            else:
                o["whisper"] = "small"
                o["_migratedAsr"] = True
        if o["whisper"] not in self.asr_ids():
            o["whisper"] = "large-v3" if "large-v3" in self.asr_ids() else "small"
        ext_p = self._ext_path(o["whisper"])
        ct2_p = self._ct2_path(o["whisper"])
        q06_p = self._qwen06_path() if o["whisper"] == "qwen3-asr-0.6b" else None
        o["asrpath"] = str(
            WHISPER
            if o["whisper"] == "small"
            else (ext_p or q06_p or ct2_p or MODELS / o["whisper"])
        )
        o["alignerpath"] = str(self._aligner_path())
        custom = o["resolution"] == "自定义"
        o.update(
            customW=max(16, o["customW"] // 2 * 2) if custom else 0,
            resolution=max(16, o["customH"] // 2 * 2)
            if custom
            else int(o["resolution"])
            if o["resolution"].isdigit()
            else 0,
        )
        chosen = self.db.get(o["cloud"])
        o["cloud"] = chosen if can_asr(chosen) else None
        o["engineBox"] = self.engineBox.currentText()
        if o["engineBox"] == "GGUF":
            o.update(
                api=dict(kind="GGUF", model=str(MODELS / Path(o["localmodel"]).name)),
                review=None,
                backup=None,
                parallel=1,
                budget=0,
                limit=0,
            )
        else:
            for k in ("api", "review", "fallback"):
                p = self.db.get(o[k])
                o[k] = dict(p, timeout=o["timeout"]) if p and not can_asr(p) else None
            o["backup"] = o.pop("fallback")
        if prefs and "splitOn" not in prefs:
            o.update(
                splitOn=self.splitOn.isChecked(),
                parallel=1 if o["engineBox"] == "GGUF" else self.parallel.value(),
            )
        if self.editor.isHidden():
            o.update(review=None, cloud=None, backup=None)
        if (
            o["whisper"] == "qwen3-asr-0.6b"
            and BASE
            and not (Path(o["asrpath"]) / "decoder.int8.onnx").exists()
        ):
            o["asrpath"] = str(BASE / "模型" / "翻译与扩展" / "qwen3-asr-0.6b")
        if BASE and not (Path(o["alignerpath"]) / "forced_aligner.onnx").exists():
            o["alignerpath"] = str(BASE / "模型" / "翻译与扩展" / "qwen3-forced-aligner-0.6b")
        if not o["splitOn"] or o["quality"].startswith("快速"):
            o.update(analysisOn=False, review=None)
        elif o["quality"].startswith("精细") and not o["review"]:
            o["review"] = o["api"]
        return o

    def refreshStage(self, task_id, f, s, n):
        if task_id != self.taskSeq or not getattr(self, "worker", None):
            return
        urgent = n >= 100 or s.startswith(("已导出", "已完成", "已暂停", "失败", "已停止"))
        now = time.monotonic()
        if f and self.worker.action not in ("bench", "detect", "candidates"):
            prev = self.jobstate.get(f, "")
            self.jobstate[f] = s
            if prev[:3] != s[:3]:
                self.persistQueue()
            if (urgent or now - self._lastStageAt >= 0.12) and f in self.paths():
                self.files.item(self.paths().index(f)).setText(Path(f).name + "\n" + s[:16])
        if n and (urgent or now - self._lastStageAt >= 0.12):
            self._lastStageAt = now
            cur = self.progress.value()
            target = min(99, n) if not urgent else min(100, n)
            if target > cur:
                self.progress.setValue(target)

    def onWorkerStatus(self, task_id, t):
        if task_id != self.taskSeq:
            return
        self.note(t)

    def start(self, a):
        if self.busy:
            return
        if not self.f and a != "bench":
            return warn("请添加视频或音频")
        if a in ("line", "candidates") and not self.ids():
            return warn("请先选中字幕")
        if a == "reflow" and not self.splitOn.isChecked() and not self.options()["translate"]:
            return self.note("当前仅原文且断句关闭，无需重译。")
        if (
            a in ("reflow", "extract")
            and self.rows
            and QMessageBox.question(
                self, "替换现有字幕", "将备份当前项目，并重新生成原文或翻译。继续吗？"
            )
            != QMessageBox.Yes
        ):
            return
        many = (
            not self.editor.isHidden()
            and self.batch.isChecked()
            and a in ("auto", "gen", "video", "sub")
        )
        files = self.paths() if many else [self.f or ""]
        if many and a == "auto":
            files = [f for f in files if self.jobstate.get(f) != "已导出"]
            if not files:
                return self.note("全部已导出，取消批量勾选可单独重新生成")
        try:
            opts = [self.options(self.jobPrefs.get(f) if many else None) for f in files]
        except ValueError as e:
            return warn(e)
        if a == "bench":
            opts[0].update(
                api=dict(kind="GGUF", model=str(MODELS / Path(self.localmodel.currentText()).name)),
                backup=None,
                budget=0,
                limit=0,
            )
        if a == "extract":
            opts[0]["translate"] = False
        for o in opts:
            if (
                a in ("line", "candidates", "bench")
                or a in ("gen", "auto", "reflow")
                and o["translate"]
            ):
                if not o["api"]:
                    return warn("请在 API 管理添加服务，或切换到本地翻译。")
                if o["api"]["kind"] == "GGUF" and not Path(o["api"]["model"]).is_file():
                    return warn("请先在模型管理中下载或导入 GGUF")
                if o["budget"] and any(
                    p and not p.get("price") for p in [o["api"], o["review"], o["backup"]]
                ):
                    return warn("设置预算前，请填写所选 API 的价格")
        if (
            any(o["cloud"] for o in opts)
            and a in ("gen", "auto", "extract", "compare")
            and QMessageBox.question(
                self, "云端识别", "语音识别另选了云端服务。执行语音识别时将上传音频，继续？"
            )
            != QMessageBox.Yes
        ):
            return
        if a != "bench" and self.f:
            self.storemeta()
        self.manualSave()
        self.player.pause()
        self.looping = None
        self.before()
        self.busy = True
        self.files.setEnabled(False)
        self.table.setEnabled(False)
        self.progress.setValue(0)
        self.eta.clear()
        self.taskSeq += 1
        self._lastStageAt = 0.0
        self.started = time.monotonic()
        self.worker = Worker(files, opts, a, self.ids(), self.taskSeq)
        self.worker.status.connect(self.onWorkerStatus)
        self.worker.stage.connect(self.refreshStage)
        self.worker.finished.connect(lambda tid=self.taskSeq: self.finished(tid))
        if many:
            for f in files:
                self.jobstate[f] = "等待"
            self.persistQueue()
        self.simple.visibility()
        self.worker.start()

    def finished(self, tid=None):
        if tid is not None and tid != self.taskSeq:
            return
        self.busy = False
        self.simple.visibility()
        self.files.setEnabled(True)
        self.table.setEnabled(True)
        self.pauseBtn.setText("暂停")
        self.reload()
        w = self.worker
        j = w.job
        self.eta.clear()
        if not j.stop and not w.errors:
            self.progress.setValue(100)
        self.persistQueue()
        save(
            "cache/usage-" + datetime.now().strftime("%Y%m%d%H%M%S%f") + ".json",
            dict(
                requests=j.calls,
                tokens=j.tokens,
                inputs=j.inputTokens,
                outputs=j.outputTokens,
                estimated=j.cost,
            ),
        )
        review_cnt = len(self.suggestions)
        review_tip = f" · 待复核 {review_cnt} 条" if review_cnt else ""
        self.note(
            ("已停止" if j.stop else "有任务失败" if w.errors else "处理完成")
            + f" · 请求 {j.calls} 次 · {j.tokens} tokens · 估算 {j.cost:.5f} · 耗时 {time.monotonic() - self.started:.1f} 秒"
            + review_tip
        )
        if w.action == "detect":
            self.note("原字幕区已标为橙色" if self.band else "未发现稳定文字，请手动调整")
        if w.action == "gen" and w.errors == [] and not j.stop:
            self.note("已生成，可在字幕表双击校对。" + review_tip)
        if w.result:
            if w.action == "bench":
                self.note(w.result)
                QMessageBox.information(self, "本地显卡测试", w.result)
            else:
                self.log.appendPlainText(w.result)
                if j.o.get("openAfter"):
                    os.startfile(w.result)
        if w.cand:
            i, items = w.cand
            v, ok = QInputDialog.getItem(
                self, "备选译文", "原文  " + self.rows[i][2] + "\n" + items[-1], items[:3], 0, False
            )
            if ok:
                self.before()
                self.rows[i][3] = v
                self.commit()
        if w.errors:
            warn("\n".join(w.errors))
        elif not j.stop:
            QApplication.alert(self, 3000)

    def note(self, t):
        self.log.appendPlainText(ui.tr(t))
        self.status.setText(t.splitlines()[0][:92])

    def toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.player.play()

    def full(self):
        self.vparent = self.view.parentWidget()
        self.view.setParent(None)
        self.view.showFullScreen()
        self.view.setFocus()

    def restore(self):
        if self.view.isWindow():
            self.middle.insertWidget(0, self.view, 5)
            self.view.showNormal()

    def position(self, t):
        if not self.seek.isSliderDown():
            self.seek.setValue(t)
        self.clock.setText(stamp(t)[:8] + " / " + stamp(self.player.duration())[:8])
        self.track.update()
        if self.looping and t >= self.looping[1]:
            self.player.setPosition(self.looping[0])

    def showPlacement(self):
        self.goto(3)
        self.view.setFocus()

    def tools12(self, l, field):
        field(
            "quality",
            "处理模式",
            combo(["标准 · AI 断句", "快速 · 本地断句", "精细 · AI 断句与复核"]),
        )
        self.splitParams = btn("断句参数", self.breaks)
        self.reflowButton = btn("重新断句并翻译", lambda: self.start("reflow"))
        l.addLayout(row(self.splitParams, self.reflowButton))
        self.advanced = QWidget(self)
        self.advanced.hide()
        for k, n, lo, hi in [
            ("zhlen", 20, 6, 80),
            ("enlen", 42, 12, 140),
            ("minms", 1000, 100, 6000),
            ("maxms", 6000, 1000, 20000),
            ("pausems", 400, 80, 3000),
            ("cps", 12, 4, 35),
        ]:
            w = spin(n, hi)
            w.setMinimum(lo)
            w.setParent(self.advanced)
            self.opts[k] = w

    def glossary(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("作品与专名")
        dlg.resize(550, 440)
        l = QVBoxLayout(dlg)
        series = QLineEdit(self.series.currentText())
        series.setPlaceholderText("作品名（选填，帮助统一专名）")
        topic = combo(wordbook.domains)
        topic.setCurrentText(self.domain.currentText())
        l.addLayout(row("多语言术语库", topic))

        def inspect():
            sample = series.text() + " " + " ".join(z[2] for z in self.rows)
            if not sample.strip():
                sample, ok = QInputDialog.getText(dlg, "预览术语", "输入原文或作品名")
                if not ok:
                    return
            rows = wordbook.lookup(dict(self.prefs(), domain=topic.currentText()), sample)
            box = QDialog(dlg)
            box.setWindowTitle("候选译名 · 以语境和手动设置为准")
            box.resize(480, 380)
            v = QVBoxLayout(box)
            area = QPlainTextEdit()
            area.setReadOnly(True)
            area.setPlainText(
                chr(10).join(f"{d}    {src}  →  {dst}" for d, src, dst in rows)
                or "没有匹配的词条。可在翻译要求中填写指定译名。"
            )
            v.addWidget(area)
            v.addWidget(btn("关闭", box.accept))
            box.exec()

        l.addLayout(row(series, btn("查看匹配", inspect)))
        text = QPlainTextEdit(self.prompt.toPlainText())
        text.setPlaceholderText("每行填写一条术语或翻译要求，例如\nダイゴ=大古\nティガ=迪迦")
        l.addWidget(text)

        def cleanExisting():
            if self.busy or not self.rows or not chinese(self.prefs()):
                return
            self.before()
            cfg = dict(self.prefs(), cleanCN=True)
            for z in self.rows:
                z[3] = finish(z[3], cfg) or z[3]
            self.commit()
            dlg.reject()

        l.addLayout(row(btn("清理现有中文标点", cleanExisting), btn("保存", dlg.accept, "go")))
        if dlg.exec():
            self.domain.setCurrentText(topic.currentText())
            self.series.setCurrentText(series.text().strip())
            self.prompt.setPlainText(text.toPlainText())
            save("prefs.json", self.prefs())

    def syncSplit(self, *args):
        on = self.splitOn.isChecked()
        self.opts["protectTurns"].setEnabled(on)
        fast = self.quality.currentIndex() == 1
        for w in (self.quality, self.splitParams):
            w.setEnabled(on)
        for w in (self.review, self.analysisBox):
            w.setEnabled(on and not fast)
        self.reflowButton.setText("重新断句并翻译" if on else "按原时间轴重译")
        self.splitHint.setText(
            (
                [
                    "结合语义、停顿和字数拆分长句。",
                    "本地按字数和停顿断句。",
                    "AI 分段翻译后逐条复核。",
                ][self.quality.currentIndex()]
            )
            if on
            else "极速直译 · 保留原字幕行和时间轴，跳过分析与复核。"
        )

    def breaks(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("断句与阅读速度")
        l = QFormLayout(dlg)
        fields = {}
        for k, t in zip(
            ["zhlen", "enlen", "minms", "maxms", "pausems", "cps"],
            [
                "中文每行字数",
                "英文每行字符",
                "最短时间（毫秒）",
                "最长时间（毫秒）",
                "停顿阈值（毫秒）",
                "中文每秒字数",
            ],
        ):
            src = self.opts[k]
            w = spin(src.value(), src.maximum())
            w.setMinimum(src.minimum())
            fields[k] = w
            l.addRow(t, w)
        l.addRow(
            QLabel(
                "按字数和时间拆分长句，优先在停顿处断开。\n新识别自动应用。已完成项目请点「重新断句并翻译」。"
            )
        )
        l.addRow(btn("应用", dlg.accept, "go"))
        if dlg.exec():
            if fields["minms"].value() > fields["maxms"].value():
                return warn("最短时间不能超过最长时间")
            for k, w in fields.items():
                self.opts[k].setValue(w.value())

    def placementUi(self, l, field):
        self.overrides = {}
        self.band = None
        self.view.host = self
        self.live = None
        self.currentK = "dst"
        self.localOnly = QCheckBox("仅本条")
        self.guides = QCheckBox("安全线")
        self.guides.setChecked(True)
        self.scope = combo(["双语整体", "原文", "译文"])
        self.scope.currentIndexChanged.connect(self.coords)
        self.scope.setToolTip("按 Alt 拖动可独立调整，Shift 拖动调整字号。")
        self.posTitle = title("字幕位置  ·  可直接拖动预览文字")
        l.addWidget(self.posTitle)
        l.addLayout(row(self.scope, self.localOnly, self.guides))
        self.localOnly.toggled.connect(self.coords)
        self.xval = spin(50, 100)
        self.yval = spin(89, 100)
        self.xval.valueChanged.connect(self.nudge)
        self.yval.valueChanged.connect(self.nudge)
        l.addLayout(row("X %", self.xval, "Y %", self.yval, btn("复位", self.resetPos)))
        g = QGridLayout()
        g.setSpacing(3)
        l.addLayout(g)
        for i, s in enumerate(
            ["左上", "上中", "右上", "左中", "居中", "右中", "左下", "下中", "右下"]
        ):
            g.addWidget(
                btn(s, lambda i=i: self.locate([6, 50, 94][i % 3], [10, 50, 90][i // 3])),
                i // 3,
                i % 3,
            )
        for k, n in [
            ("pxpos", 50),
            ("pypos", 89),
            ("srcx", 50),
            ("srcy", 91),
            ("dstx", 50),
            ("dsty", 85),
        ]:
            w = spin(n, 100)
            w.setParent(self.advanced)
            self.opts[k] = w
        w = QCheckBox(self.advanced)
        self.opts["independent"] = w
        field("gap", "双语间距", spin(10, 300))
        field("avoid", "原生字幕", combo(["手动定位", "智能避让", "背景遮盖"]))
        self.avoid.currentTextChanged.connect(self.showMask)
        self.detectBtn = btn("检测原生字幕区域", lambda: self.start("detect"))
        l.addWidget(self.detectBtn)
        self.maskpanel = QWidget()
        v = QVBoxLayout(self.maskpanel)
        v.setContentsMargins(0, 0, 0, 0)
        for k, n in [("maskY", 81), ("maskH", 19), ("opacity", 85)]:
            self.opts[k] = spin(n, 100)
        b = btn("", lambda: self.color("mask"))
        self.opts["maskColor"] = b
        self.opts["maskcolor"] = b
        self.paintbtn(b, "#000000")
        b.setFixedWidth(40)
        v.addLayout(row("遮盖起点 %", self.opts["maskY"], "高度 %", self.opts["maskH"]))
        v.addLayout(row("不透明度 %", self.opts["opacity"], "颜色", b))
        l.addWidget(self.maskpanel)
        self.showMask()

    def showMask(self, *_):
        if hasattr(self, "maskpanel"):
            self.maskpanel.setVisible(self.avoid.currentIndex() == 2)
            self.detectBtn.setVisible(self.avoid.currentIndex() == 1)

    def activeCfg(self):
        return self.overrides.get(str(self.live[0]), {}) if self.live else {}

    def coords(self, *_):
        if not hasattr(self, "xval"):
            return
        cfg = {**self.prefs(), **self.activeCfg()}
        i = self.scope.currentIndex()
        x, y = [("pxpos", "pypos"), ("srcx", "srcy"), ("dstx", "dsty")][i]
        for w, k in [(self.xval, x), (self.yval, y)]:
            w.blockSignals(True)
            w.setValue(cfg[k])
            w.blockSignals(False)

    def nudge(self, *_):
        self.locate(self.xval.value(), self.yval.value())

    def locate(self, x, y):
        if self.busy:
            return
        i = self.scope.currentIndex()
        cfg = {**self.prefs(), **self.activeCfg()}
        if self.localOnly.isChecked() and not self.live:
            return self.note("请先定位到需要单独移动的字幕")
        patch = {"independent": bool(i)}
        if i and not cfg["independent"]:
            for k, _, xx, yy, *_ in self.view.boxes:
                patch[k + "x"] = round(xx * 100 / self.view.sceneRect().width())
                patch[k + "y"] = round(yy / 10.8)
        k = ["p", "src", "dst"][i]
        patch[k + "x" if i else "pxpos"] = min(100, max(0, round(x)))
        patch[k + "y" if i else "pypos"] = min(100, max(0, round(y)))
        if self.localOnly.isChecked():
            self.overrides.setdefault(str(self.live[0]), {}).update(patch)
            self.storemeta()
        else:
            for k, v in patch.items():
                if k == "independent":
                    self.opts[k].setChecked(v)
                else:
                    self.opts[k].setValue(v)
        self.coords()
        self.last = ""
        self.preview()

    def storemeta(self):
        if self.f and not self.busy:
            p = proj(self.f)
            meta = read(p, {})
            meta.update(
                file=self.f,
                rows=self.rows,
                overrides=self.overrides,
                band=self.band,
                region=self.region,
                doneRows=list(self.doneRows),
                suggestions=self.suggestions,
                playhead=self.player.position(),
                style={
                    k: v
                    for k, v in self.prefs().items()
                    if k.startswith(("src", "dst"))
                    or k
                    in (
                        "domain",
                        "series",
                        "cleanCN",
                        "protectTurns",
                        "pxpos",
                        "pypos",
                        "gap",
                        "outline",
                        "independent",
                        "box",
                        "shadow",
                        "avoid",
                        "mode",
                        "maskY",
                        "maskH",
                        "maskColor",
                        "opacity",
                        "alpha",
                        "spacing",
                        "underline",
                        "bold",
                        "italic",
                        "edgecolor",
                        "fade",
                        "target",
                        "tone",
                        "soft",
                        "codec",
                        "resolution",
                        "fps",
                        "fileRule",
                        "quality",
                    )
                },
            )
            save(p, meta)

    def resetPos(self):
        if self.busy:
            return
        if self.localOnly.isChecked() and self.live:
            self.overrides.pop(str(self.live[0]), None)
            self.storemeta()
        else:
            self.scope.setCurrentIndex(0)
            self.localOnly.setChecked(False)
            self.locate(50, 89)
            self.gap.setValue(10)
        self.coords()
        self.last = ""

    def preview(self):
        v = self.view
        t = self.player.position()
        r = next((r for r in self.rows if r[0] <= t < r[1]), None)
        o = self.prefs()
        w = v.sceneRect().width()
        key = (
            repr(r),
            str(o),
            self.f,
            w,
            self.guides.isChecked(),
            self.editor.isHidden(),
            str(self.band),
            self.player.isPlaying(),
        )
        if self.last == key:
            return

        if r is not self.live:
            self.live = r
            self.coords()
        self.last = key
        o.update(mode=self.mode.currentIndex(), overrides=self.overrides, band=self.band)
        v.renderText([*r[:3], finish(r[3], o) or r[3]] if r and o.get("cleanCN") else r, o, w)
        if r and self.player.isPlaying() and self.table.state() != QAbstractItemView.EditingState:
            self.table.selectRow(self.rows.index(r))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([url.toLocalFile() for url in e.mimeData().urls()])

    def pick(self):
        self.add(
            QFileDialog.getOpenFileNames(
                self,
                "添加素材",
                "",
                "媒体 (*.mp4 *.mkv *.mov *.webm *.avi *.flv *.m4v *.mp3 *.wav *.m4a *.ogg *.aac *.flac *.wmv *.ts);;所有文件 (*)",
            )[0]
        )

    def add(self, files):
        if self.busy:
            return
        for f in files:
            if not Path(f).is_file():
                continue
            f = str(Path(f).resolve())
            if f in self.paths():
                continue
            item = QListWidgetItem(Path(f).name)
            item.setToolTip(f)
            self.files.addItem(item)
        if self.files.count() and self.files.currentRow() < 0:
            self.files.setCurrentRow(0)
        if self.editor.isHidden() and files:
            for path in files:
                if str(Path(path).resolve()) in self.paths():
                    self.files.setCurrentRow(self.paths().index(str(Path(path).resolve())))
                    break
            self.simple.refresh()

    def paths(self):
        return [self.files.item(i).toolTip() for i in range(self.files.count())]

    def switch(self, i):
        if self.f and not self.busy and Path(self.f).exists():
            self.storemeta()
        self.looping = None
        self.player.stop()
        self.f = self.paths()[i] if i >= 0 else None
        self.hist = []
        self.redos = []
        self.home.setVisible(not self.f)
        self.view.setVisible(bool(self.f))
        self.frameRate = 25
        self.srcInfo.setText("选择素材后自动检测")
        self.source.clear()
        self.source.addItems(["自动 · 软字幕优先", "语音识别", "画面硬字幕 OCR"])
        if self.f:
            self.lastproject = ([self.f] + [p for p in self.lastproject if p != self.f])[:30]
            save("recent.json", self.lastproject)
            try:
                info = capture.probe(self.f)
                tracks = capture.tracks(info)
                self.source.addItems(list(tracks))
                self.srcInfo.setText(
                    f"找到 {len(tracks)} 条可提取软字幕"
                    if tracks
                    else "无可用软字幕 · 默认识别人声"
                )
                fps = next(
                    (
                        x.get("avg_frame_rate", "25/1")
                        for x in info["streams"]
                        if x["codec_type"] == "video"
                    ),
                    "25/1",
                ).split("/")
                self.frameRate = float(fps[0]) / max(float(fps[-1]), 1) or 25
            except:
                pass
        if self.f:
            for k, v in read(proj(self.f), {}).get("style", {}).items():
                w = self.opts.get(k)
                if isinstance(w, QComboBox):
                    w.setCurrentText(v)
                elif isinstance(w, QSpinBox):
                    w.setValue(v)
                elif isinstance(w, QCheckBox):
                    w.setChecked(v)
                elif isinstance(w, QPushButton):
                    self.paintbtn(w, v)
        if self.editor.isHidden():
            self.simple.refresh()
            self.status.setText(Path(self.f).name if self.f else "")
        self.track.load(self.f)
        self.player.setSource(QUrl.fromLocalFile(self.f) if self.f else QUrl())
        self.reload()
        if self.f:
            pos = read(proj(self.f), {}).get("playhead", 0)
            if pos:
                QTimer.singleShot(
                    350,
                    lambda f=self.f: (
                        self.player.setPosition(pos)
                        if self.f == f and not self.player.isPlaying()
                        else None
                    ),
                )

    def reload(self):
        meta = read(proj(self.f), {}) if self.f and Path(self.f).exists() else {}
        self.doneRows = set(meta.get("doneRows", []))
        self.suggestions = meta.get("suggestions", {})
        self.region = meta.get("region", [0, 65, 100, 35])
        self.rows = meta.get("rows", [])
        self.overrides = meta.get("overrides", {})
        self.band = meta.get("band")
        self.last = ""
        self.draw()

    def remove(self):
        if not self.busy and self.files.currentRow() >= 0:
            self.files.takeItem(self.files.currentRow())

    def openproject(self):
        p = QFileDialog.getOpenFileName(self, "打开项目", str(PROJECTS), "项目 (*.json)")[0]
        if p:
            f = read(p, {}).get("file", "")
            if not Path(f).is_file():
                f = QFileDialog.getOpenFileName(self, "重新关联原媒体")[0]
                if not f:
                    return
            if self.busy:
                return
            obj = read(p, {})
            obj["file"] = f
            if (
                read(proj(f), {}).get("rows")
                and obj.get("rows") != read(proj(f), {}).get("rows")
                and QMessageBox.question(self, "载入项目", "用所选项目替换当前自动保存的字幕？")
                != QMessageBox.Yes
            ):
                return
            self.add([f])
            self.files.setCurrentRow(self.paths().index(f))
            self.before()
            save(proj(f), obj)
            self.reload()
            for key, val in obj.get("style", {}).items():
                w = self.opts.get(key)
                if isinstance(w, QComboBox):
                    w.setCurrentText(val)
                elif isinstance(w, QSpinBox):
                    w.setValue(val)
                elif isinstance(w, QCheckBox):
                    w.setChecked(val)
                elif isinstance(w, QPushButton) and QColor(val).isValid():
                    self.paintbtn(w, val)
            self.coords()

    def importsub(self):
        if not self.f or self.busy:
            return
        p = QFileDialog.getOpenFileName(self, "导入为原文", "", "字幕 (*.srt *.ass *.vtt)")[0]
        if p:
            s = ps.load(p, encoding="utf-8-sig")
            self.before()
            self.overrides = {}
            self.suggestions = {}
            self.doneRows = set()
            save(proj(self.f), {})
            self.rows = [[r.start, r.end, r.plaintext, ""] for r in s if not r.is_comment]
            self.commit()

    def draw(self):
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            for j, v in enumerate(r):
                b = QTableWidgetItem(stamp(v) if j < 2 else v)
                b.setToolTip(b.text())
                t.setItem(i, j, b)
                # rows annotated in the number column
        for i, r in enumerate(self.rows):
            label = QTableWidgetItem(str(i + 1))
            color = "#70e5bf" if str(r[0]) in self.doneRows else self.risk(i)
            if color:
                label.setForeground(QColor(color))
                label.setText("● " + str(i + 1))
            t.setVerticalHeaderItem(i, label)
        t.blockSignals(False)
        self.track.update()
        self.filterRows()

    def before(self):
        self.hist.append(copy.deepcopy((self.rows, self.overrides)))
        self.hist = self.hist[-40:]
        self.redos = []

    def commit(self):
        self.overrides = {
            str(r[0]): self.overrides[str(r[0])] for r in self.rows if str(r[0]) in self.overrides
        }
        self.last = ""
        self.storemeta()
        self.draw()

    def edit(self, i, k):
        s = self.table.item(i, k).text()
        try:
            v = parse(s) if k < 2 else s
        except:
            return self.draw()
        self.before()
        if k == 0 and str(self.rows[i][0]) in self.overrides:
            self.overrides[str(v)] = self.overrides.pop(str(self.rows[i][0]))
        if k in (2, 3) and self.rows[i][k] != v:
            self.suggestions.pop(str(self.rows[i][0]), None)
            self.doneRows.discard(str(self.rows[i][0]))
            if k == 2 and self.rows[i][3]:
                self.suggestions[str(self.rows[i][0])] = "原文已改，请重译"
            if k == 3 and v:
                self.doneRows.add(str(self.rows[i][0]))
        self.rows[i][k] = v
        self.commit()

    def undo(self, redo):
        if self.busy:
            return
        a, b = (self.redos, self.hist) if redo else (self.hist, self.redos)
        if a:
            b.append((self.rows, self.overrides))
            self.rows, self.overrides = a.pop()
            self.commit()

    def ids(self):
        return sorted([i.row() for i in self.table.selectionModel().selectedRows()])

    def jump(self, i, k):
        self.player.pause()
        self.player.setPosition(self.rows[i][0])
        self.preview()

    def split(self):
        if not self.ids() or self.busy:
            return
        i = self.ids()[0]
        a, b, x, y = self.rows[i]
        t = self.player.position()
        if not a < t < b:
            t = (a + b) // 2
        if b - a < 2:
            return
        m = max(1, round(len(x) * (t - a) / (b - a)))
        n = max(1, round(len(y) * (t - a) / (b - a)))
        self.before()
        self.rows[i : i + 1] = [[a, t, x[:m], y[:n]], [t, b, x[m:], y[n:]]]
        self.commit()

    def merge(self):
        if not self.ids() or self.busy:
            return
        i = self.ids()[0]
        j = max(i + 1, self.ids()[-1])
        if j >= len(self.rows):
            return
        self.before()
        r = self.rows[i : j + 1]
        self.rows[i : j + 1] = [
            [r[0][0], r[-1][1], *[" ".join(z[k] for z in r).strip() for k in (2, 3)]]
        ]
        self.commit()

    def delete(self):
        if not self.ids() or self.busy:
            return
        self.before()
        for i in reversed(self.ids()):
            self.rows.pop(i)
        self.commit()

    def more(self):
        if self.busy or not self.f:
            return
        m = QMenu(self)
        for t in [
            "整体偏移",
            "查找替换",
            "导入术语表",
            "译文历史",
            "另存项目",
            "清空字幕以重新识别",
            "清空译文以重新翻译",
        ]:
            if t in ("导入术语表", "清空字幕以重新识别"):
                m.addSeparator()
            m.addAction(t)
        action = m.exec(QCursor.pos())
        if not action:
            return
        s = ui.original(action)
        if s == "译文历史":
            hist = read(proj(self.f), {}).get("history", [])
            if not hist:
                return self.note("重译选中字幕后可查看此前版本")
            names = [
                str(i + 1) + " · " + h["at"][:19] + " " + h["engine"] + " / " + h["model"]
                for i, h in enumerate(hist)
            ]
            v, ok = QInputDialog.getItem(self, "译文历史", "恢复选中版本，可撤销", names, 0, False)
            if ok:
                self.before()
                self.rows = hist[names.index(v)]["rows"]
                self.commit()
            return
        if s == "另存项目":
            f = QFileDialog.getSaveFileName(
                self, s, str(PROJECTS / Path(self.f).stem), "项目 (*.json)"
            )[0]
            if f:
                save(f, read(proj(self.f), dict(file=self.f, rows=self.rows)))
            return
        if s == "导入术语表":
            f = QFileDialog.getOpenFileName(self, s, "", "文本 (*.txt *.csv)")[0]
            if f:
                self.prompt.appendPlainText(Path(f).read_text("utf-8-sig"))
            return
        if s == "整体偏移":
            n, ok = QInputDialog.getInt(self, s, "毫秒（负数提前）", 0, -3600000, 3600000)
            if not ok:
                return
            self.before()
            for r in self.rows:
                r[0] += n
                r[1] += n
        elif s == "查找替换":
            a, ok = QInputDialog.getText(self, s, "查找原文与译文")
            if not a or not ok:
                return
            b, ok = QInputDialog.getText(self, s, "替换为")
            if not ok:
                return
            self.before()
            for r in self.rows:
                r[2:] = [z.replace(a, b) for z in r[2:]]
        elif QMessageBox.question(self, s, "确认" + s + "？") == QMessageBox.Yes:
            self.before()
            if "清空字幕" in s:
                self.rows = []
            else:
                for r in self.rows:
                    r[3] = ""
        self.commit()

    def validate(self):
        check(self.rows)
        o = self.prefs()
        bad = [
            i + 1
            for i, (a, b, x, y) in enumerate(self.rows)
            if b - a < o["minms"]
            or b - a > o["maxms"]
            or 1000 * len(y or x) > (b - a) * (o["cps"] if re.search("[一-龥]", y or x) else 19)
        ]
        self.note(f"无重叠 · 建议检查时长或阅读速度 {len(bad)} 条 · {bad[:10]}")

    def cancel(self):
        if self.busy:
            j = self.worker.job
            j.abort_io()
            if j.o.get("api") and j.o["api"].get("_server"):
                j.o["api"]["_server"].close()
            enc = getattr(self.worker, "encoding", None)
            if enc:
                enc.abort_io()
            self.note("正在立即停止当前任务…")

    def closeEvent(self, e):
        if self.busy:
            self.cancel()
            e.ignore()
            return
        if self.dl and self.dl.isRunning():
            self.dl.stop = True
            self.note("正在暂停下载，稍后可关闭")
            e.ignore()
            return
        if self.f:
            self.storemeta()
        if not self.editor.isHidden():
            self.ui.update(sizes=self.body.sizes(), vertical=self.vertical.sizes())
        self.ui.update(
            geometry=bytes(self.saveGeometry().toBase64()).decode(),
            easy=self.editor.isHidden(),
            folder=None if Path(self.folder) == EXPORTS else self.folder,
        )
        save("ui20.json", self.ui)
        save("prefs.json", self.prefs())
        self.player.stop()


from wheelguard import WheelGuard
from panels24 import DialogTheme

QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)
app = QApplication(sys.argv)
language = ui.Language(app, ROOT, BASE)
dialogTheme = DialogTheme(app)
kit.init(ROOT, BASE)
wheelGuard = WheelGuard(app)
app.installEventFilter(wheelGuard)
app.setStyle("Fusion")
app.setFont(QFont("Microsoft YaHei UI", 10))


def arrowIcon():
    path = ROOT / "cache" / "arrow23.png"
    img = QImage(26, 16, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    brush = QPainter(img)
    brush.setRenderHint(QPainter.Antialiasing)
    brush.setPen(QPen(QColor("#90aabd"), 2.4))
    brush.drawPolyline(QPolygon([QPoint(3, 3), QPoint(13, 12), QPoint(23, 3)]))
    brush.end()
    img.save(str(path))
    return path.as_posix()


app.setStyleSheet(
    """
QWidget {background:#111622;color:#dee6f2}
QWidget#inside,QFrame#card {background:#1a2232;border:0}
QLabel,QCheckBox,QGroupBox {background:transparent}
QLabel#title {color:#8ce2ce;font-weight:600;letter-spacing:1px;padding:6px 0}
QSplitter::handle {background:#111622;width:8px;height:8px}
QPushButton,QToolButton {background:#273348;border:0;border-bottom:1px solid #35435b;padding:8px 12px;min-height:16px}
QPushButton:hover,QToolButton:hover {background:#38516c;border-bottom:1px solid #c69862}
QPushButton:pressed,QPushButton#tab:checked {background:#38516c;color:#dee6f2;border-bottom:2px solid #d99261;font-weight:600}
QPushButton#go {background:#dce6e6;color:#18232d;border:0;border-left:4px solid #c8744e;font-weight:600;padding:9px 12px}
QPushButton#go:hover {background:#fff0d9}
QPushButton:disabled,QPushButton#go:disabled,QComboBox:disabled,QSpinBox:disabled,QCheckBox:disabled {color:#788798;background:#1a2232;border:0}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QKeySequenceEdit {background:#273348;border:0;border-bottom:1px solid #516479;padding:7px 8px;min-height:19px;selection-background-color:#526880}
QComboBox::down-arrow {image:url("ARROW_ICON");width:12px;height:8px}\nQComboBox::drop-down {border:none;width:23px;background:transparent}
QComboBox:focus,QLineEdit:focus,QSpinBox:focus {border-bottom:1px solid #d99261}
QComboBox QAbstractItemView {background:#1a2232;outline:0;border:1px solid #35435b;selection-background-color:#38516c}
QListWidget,QTableWidget,QPlainTextEdit,QGraphicsView {border:0;selection-background-color:#38516c;selection-color:#dee6f2;gridline-color:#293248}
QPlainTextEdit {padding:9px;color:#a8bbd4}
QListWidget::item {padding:9px}
QHeaderView::section,QTableCornerButton::section {background:#243045;padding:9px;border:0;color:#adbed6}
QSlider::groove:horizontal {height:3px;background:#35445c}
QSlider::sub-page:horizontal {background:#a7c7d3}
QSlider::handle:horizontal {width:6px;margin:-5px 0;background:#d99261}
QScrollArea,QScrollBar,QScrollBar::add-line,QScrollBar::sub-line {border:0;background:#1a2232}
QScrollBar:vertical {width:8px}
QScrollBar::handle:vertical {background:#536476;min-height:28px}
QScrollBar::handle:horizontal {background:#536476;min-width:28px}
QScrollBar::add-line,QScrollBar::sub-line {height:0;width:0}
QToolTip {background:#273348;color:#dee6f2;padding:7px;border:1px solid #35435b}
QCheckBox {spacing:10px;padding:4px 0}
QCheckBox::indicator {width:14px;height:14px;border:1px solid #7288a4;background:#111622}
QCheckBox::indicator:checked {background:#e3ac74;border:3px solid #5e493c;width:10px;height:10px}
QGroupBox {border:1px solid #3a495f;margin-top:10px;padding-top:12px}
QGroupBox::title {subcontrol-origin:margin;left:8px}
QProgressBar {background:#273348;text-align:center;border:0}
QProgressBar::chunk {background:#567986}
QTabWidget::pane {border:0}
QTabBar::tab {background:#1a2232;padding:10px 14px;border:0}
QTabBar::tab:selected {background:#273348;border-bottom:2px solid #d99261}
""".replace("ARROW_ICON", arrowIcon())
    .replace("#111622", "#101820")
    .replace("#1a2232", "#19242d")
    .replace("#273348", "#25333e")
    .replace("#8ce2ce", "#b4cbd4")
    .replace("#38516c", "#394e5d")
)


def error(t, v, tb):
    with open("cache/error.log", "a", encoding="utf8") as log:
        traceback.print_exception(t, v, tb, file=log)
    warn(v)


sys.excepthook = error
app.setWindowIcon(QIcon(str(ROOT / "YiMu.ico")))
DARK = app.styleSheet()
LIGHT = """
QWidget {background:#f4f6f9;color:#1e293b}
QWidget#inside,QFrame#card {background:#ffffff;border:1px solid #e2e8f0;border-radius:8px}
QLabel,QCheckBox,QGroupBox {background:transparent;color:#1e293b}
QLabel#title {color:#0f3d6e;font-weight:600;letter-spacing:0.8px;padding:6px 0}
QSplitter::handle {background:#f4f6f9;width:8px;height:8px}
QPushButton,QToolButton {background:#ffffff;color:#1e293b;border:1px solid #cbd5e1;border-radius:6px;padding:7px 12px;min-height:16px}
QPushButton:hover,QToolButton:hover {background:#f1f5f9;border-color:#d97745;color:#0f172a}
QPushButton:pressed,QPushButton#tab:checked {background:#e8f1fb;color:#0f3d6e;border:1px solid #bfdbfe;border-bottom:2px solid #d97745;font-weight:600}
QPushButton#go {background:#1e293b;color:#ffffff;border:0;border-left:4px solid #e07a47;border-radius:6px;font-weight:600;padding:9px 14px}
QPushButton#go:hover {background:#0f172a}
QPushButton:disabled,QPushButton#go:disabled,QComboBox:disabled,QSpinBox:disabled,QCheckBox:disabled {color:#94a3b8;background:#f1f5f9;border:1px solid #e2e8f0}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QKeySequenceEdit {background:#ffffff;color:#1e293b;border:1px solid #cbd5e1;border-radius:6px;padding:6px 8px;min-height:19px;selection-background-color:#dbeafe;selection-color:#0f172a}
QComboBox::down-arrow {image:url("ARROW_ICON");width:12px;height:8px}
QComboBox::drop-down {border:none;width:23px;background:transparent}
QComboBox:focus,QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus {border:1px solid #d97745}
QComboBox QAbstractItemView {background:#ffffff;color:#1e293b;outline:0;border:1px solid #cbd5e1;border-radius:6px;selection-background-color:#e8f1fb;selection-color:#0f3d6e}
QListWidget,QTableWidget,QPlainTextEdit,QGraphicsView {background:#ffffff;color:#1e293b;border:1px solid #e2e8f0;border-radius:6px;selection-background-color:#dbeafe;selection-color:#0f172a;gridline-color:#eef2f6}
QPlainTextEdit {padding:9px;color:#334155}
QListWidget::item {padding:8px 10px;border-radius:4px}
QListWidget::item:hover {background:#f8fafc}
QHeaderView::section,QTableCornerButton::section {background:#f8fafc;padding:9px;border:0;border-bottom:1px solid #e2e8f0;color:#475569;font-weight:600}
QSlider::groove:horizontal {height:4px;background:#cbd5e1;border-radius:2px}
QSlider::sub-page:horizontal {background:#3b82f6;border-radius:2px}
QSlider::handle:horizontal {width:10px;height:10px;margin:-4px 0;background:#d97745;border-radius:5px}
QScrollArea,QScrollBar,QScrollBar::add-line,QScrollBar::sub-line {border:0;background:transparent}
QScrollBar:vertical {width:7px}
QScrollBar:horizontal {height:7px}
QScrollBar::handle:vertical,QScrollBar::handle:horizontal {background:#cbd5e1;border-radius:3px;min-height:28px;min-width:28px}
QScrollBar::handle:vertical:hover,QScrollBar::handle:horizontal:hover {background:#94a3b8}
QScrollBar::add-line,QScrollBar::sub-line {height:0;width:0}
QToolTip {background:#1e293b;color:#f8fafc;padding:7px 10px;border:0;border-radius:6px}
QCheckBox {spacing:10px;padding:4px 0}
QCheckBox::indicator {width:15px;height:15px;border:1px solid #94a3b8;border-radius:4px;background:#ffffff}
QCheckBox::indicator:checked {background:#d97745;border:1px solid #c26132;border-radius:4px}
QGroupBox {border:1px solid #e2e8f0;border-radius:8px;margin-top:10px;padding-top:12px}
QGroupBox::title {subcontrol-origin:margin;left:10px;color:#475569}
QProgressBar {background:#e2e8f0;color:#1e293b;text-align:center;border:0;border-radius:4px}
QProgressBar::chunk {background:#3b82f6;border-radius:4px}
QTabWidget::pane {border:0}
QTabBar::tab {background:#f1f5f9;color:#475569;padding:9px 14px;border:0;border-top-left-radius:6px;border-top-right-radius:6px;margin-right:3px}
QTabBar::tab:selected {background:#ffffff;color:#0f3d6e;border-bottom:2px solid #d97745;font-weight:600}
""".replace("ARROW_ICON", arrowIcon())
win = Main()
language.apply(language.choice, False)
if sys.argv[1:] == ["--verify-package"]:

    def verify():
        with open("cache/verify.log", "w", encoding="utf8") as out:
            try:
                import ssl

                assert len(language.catalog) > 500
                assert len(language.group.actions()) == 10
                before = win.prefs()
                for code in ui.CODES:
                    language.apply(code, False)
                    assert win.simple.gen.text() == ui.tr("生成字幕")
                    assert win.prefs() == before
                language.apply(
                    language.path.read_text("ascii").strip() if language.path.exists() else "auto",
                    False,
                )
                print("UI languages OK", language.code, file=out)
                ssl.create_default_context()
                assert (
                    len(kit.registry) >= 18
                    and kit.H in QFontDatabase.families()
                    and kit.S in QFontDatabase.families()
                )
                print("Fonts OK", len(kit.registry), file=out)
                assert "人工智能" in wordbook.hints(dict(target="简体中文"), "人工知能")
                print("Terms OK", len(wordbook.load()[0]), file=out)
                if BASE and LITE:
                    assert (WHISPER / "model.bin").stat().st_size > 0 and "small" in win.asrs()
                    print("Lite Small OK", file=out)
                elif BASE:
                    assert (
                        BASE / "模型" / "翻译与扩展" / "large-v3" / "model.bin"
                    ).stat().st_size > 2800000000
                    assert "large-v3" in win.asr_ids() and "small" in win.asr_ids()
                    print("Small + Whisper large-v3 OK", file=out)
                    import vocal_sep, numpy as np

                    assert win.vocal.count() == 3 and vocal_sep.MODEL.stat().st_size == 66759214
                    check = vocal_sep.block(
                        vocal_sep.session(False), np.zeros(vocal_sep.BLOCK, "f")
                    )
                    assert np.isfinite(check).all()
                    print("MDX CPU OK", file=out, flush=True)
                print("TLS OK", file=out)
                print(
                    "installed paths",
                    BASE,
                    MODELS,
                    WHISPER,
                    PROJECTS,
                    win.folder,
                    TEMPFILES,
                    file=out,
                )
                assert all(not can_asr(s) or s.get("kind") != "DeepSeek" for s in win.db.values())
                assert not any(
                    win.cloud.findText(n) > 0 for n, x in win.db.items() if not can_asr(x)
                )
                print("ASR isolation OK", file=out)
                if win.db and win.api.currentText() in win.db:
                    dlg = Settings(win)
                    assert dlg.model.currentText() == win.db[win.api.currentText()]["model"]
                    assert dlg.data()["model"] == win.db[win.api.currentText()]["model"]
                    print("settings OK", file=out)
                    p = dlg.data()
                    print("loaded settings without sending requests", file=out)
                o = win.options()
                o.update(
                    variants=[0, 1, 2, 3],
                    folder=str(ROOT / "cache/verifyout"),
                    fileRule="成片",
                    codec=0,
                    resolution=0,
                    customW=0,
                    mov=False,
                    soft=False,
                    cloud=None,
                    lang="",
                    avoid="智能避让",
                    pxpos=50,
                    pypos=89,
                    independent=False,
                    srcsize=42,
                    dstsize=56,
                    box=False,
                )
                j = Job(o, lambda z: print(z, file=out, flush=True))
                f = str(ROOT / "cache/check.mp4")
                if Path(f).exists():
                    with tempfile.TemporaryDirectory() as d:
                        r = j.asr(f, Path(d))
                    assert len(r)
                    for t in r:
                        t[3] = "你好，欢迎观看。"
                    dest = j.export(f, r, True)
                    assert len(list(dest.rglob("*.mp4"))) == 4
                    print("4 exports OK", file=out)
                    native = str(next(dest.rglob("*-原文.mp4")))
                    print("OCR", detect(j, native), file=out)
                    o["region"] = [0, 65, 100, 35]
                    print("OCR count", len(capture.ocr(j, native, capture.probe(native))), file=out)
                    if (MODELS / "Qwen4B.gguf").exists():
                        p = dict(kind="GGUF", model=str(MODELS / "Qwen4B.gguf"))
                        o.update(
                            api=p,
                            backup=None,
                            translate=True,
                            quality="标准",
                            target="简体中文",
                            analysisOn=False,
                            budget=0,
                            limit=0,
                            parallel=1,
                            prompt="",
                            tone="自然",
                        )
                        try:
                            import requests

                            orig = requests.Session.request

                            def guard(self, method, url, *args, **kw):
                                assert url.startswith("http://127.0.0.1:")
                                return orig(self, method, url, *args, **kw)

                            requests.Session.request = guard
                            rr = j.smart(j.words, 6030)
                            j.translate(rr, lambda: None)
                            print("本机翻译", rr, file=out)
                        finally:
                            offline.release(p)
                print("PASS", file=out)
            except:
                traceback.print_exc(file=out)
        app.quit()

    QTimer.singleShot(200, verify)
else:
    win.show()
    win.add(sys.argv[1:])
sys.exit(app.exec())
