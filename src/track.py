from PySide6.QtCore import *
from PySide6.QtWidgets import *
from PySide6.QtGui import *
import subprocess as sp, threading
from pathlib import Path
from ui_language import tr


class Track(QWidget):
    pics = Signal(str, object)
    ready = Signal(str, object)

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setFixedHeight(134)
        self.zoom = 1.0
        self.offset = 0
        self.thumbs = []
        self.pics.connect(self.showpics)
        self.wave = []
        self.drag = None
        self.proc = None
        self.ready.connect(self.got)
        self.setToolTip("点击定位，拖动字幕左右边缘调整时间。长视频建议直接编辑时间列。")

    def load(self, f):
        self.wave = []
        self.thumbs = []
        self.zoomTo(1)
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if not f:
            return

        def decode():
            import numpy as np

            proc = sp.Popen(
                [
                    str(Path("bin/ffmpeg.exe").resolve()),
                    "-loglevel",
                    "error",
                    "-i",
                    f,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "2000",
                    "-f",
                    "s16le",
                    "-",
                ],
                stdout=sp.PIPE,
                stderr=sp.DEVNULL,
                creationflags=sp.CREATE_NO_WINDOW,
            )
            self.proc = proc
            peaks = []
            while True:
                b = proc.stdout.read(4000)
                if not b:
                    break
                v = np.abs(np.frombuffer(b, dtype=np.int16).astype(float))
                peaks.extend(np.max(np.pad(v, (0, (-len(v)) % 100)).reshape(-1, 100), axis=1))
                if self.host.f != f:
                    proc.kill()
                    return
            if peaks:
                v = np.array(peaks)
                v = (
                    np.pad(v, (0, (-len(v)) % 1200)).reshape(1200, -1).max(axis=1)
                    if len(v) > 1200
                    else v
                )
                try:
                    self.ready.emit(f, (v / max(v.max(), 1)).tolist())
                except RuntimeError:
                    pass

        def thumbs():
            try:
                dur = float(
                    sp.check_output(
                        [
                            "bin/ffprobe.exe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "csv=p=0",
                            f,
                        ],
                        creationflags=sp.CREATE_NO_WINDOW,
                    )
                )
                images = []
                for n in range(8):
                    if self.host.f != f:
                        return
                    a = sp.check_output(
                        [
                            "bin/ffmpeg.exe",
                            "-v",
                            "error",
                            "-ss",
                            str(dur * (n + 0.25) / 8),
                            "-i",
                            f,
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=128:64",
                            "-f",
                            "image2pipe",
                            "-vcodec",
                            "png",
                            "-",
                        ],
                        stderr=sp.DEVNULL,
                        creationflags=sp.CREATE_NO_WINDOW,
                    )
                    if not a:
                        return
                    images.append(QImage.fromData(a))
                    self.pics.emit(f, list(images))
            except Exception:
                pass

        threading.Thread(target=thumbs, daemon=True).start()
        threading.Thread(target=decode, daemon=True).start()

    def got(self, f, v):
        if f == self.host.f:
            self.wave = v
            self.update()

    def showpics(self, f, ims):
        if self.host.f == f:
            self.thumbs = ims
            self.update()
            for i in range(self.host.files.count()):
                item = self.host.files.item(i)
                if item.toolTip() == f:
                    item.setIcon(QIcon(QPixmap.fromImage(ims[0])))

    def duration(self):
        return max(1, self.host.player.duration())

    def scale(self):
        return max(1, self.width() - 62) * self.zoom / self.duration()

    def zoomTo(self, v):
        self.zoom = max(1, min(256, v))
        self.offset = max(
            0,
            min(
                self.duration() * (1 - 1 / self.zoom),
                self.host.player.position() - 0.4 * self.duration() / self.zoom,
            ),
        )
        self.update()

    def zoomBy(self, n):
        self.zoomTo(self.zoom * (1.6**n))

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            self.zoomBy(1 if e.angleDelta().y() > 0 else -1)
        else:
            self.offset = max(
                0,
                min(
                    self.duration() * (1 - 1 / self.zoom),
                    self.offset - e.angleDelta().y() / 120 * self.duration() / self.zoom * 0.1,
                ),
            )
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#172233"))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        s = self.scale()
        t = self.host.player.position()
        dur = self.duration()
        if self.host.player.isPlaying() and not self.offset <= t <= self.offset + dur / self.zoom:
            self.offset = min(t, dur * (1 - 1 / self.zoom))

        def X(a):
            return round(62 + (a - self.offset) * s)

        p.setPen(QColor("#99b0c9"))
        for y, name in [(39, "视频"), (69, "译文"), (94, "原文"), (123, "音频")]:
            p.drawText(6, y, p.fontMetrics().elidedText(tr(name), Qt.ElideRight, 63))
        p.setClipRect(62, 0, self.width() - 62, 134)
        for i in range(10):
            a = round(self.offset + i * dur / 10 / self.zoom)
            p.drawText(X(a) + 2, 13, "%02d:%02d.%d" % (a // 60000, a // 1000 % 60, a // 100 % 10))
        for i, im in enumerate(self.thumbs):
            x = X(dur * i / 8)
            w = max(1, X(dur * (i + 1) / 8) - x)
            if -w <= x < self.width():
                p.drawImage(QRect(x, 18, w - 1, 31), im)
        p.setPen(QColor("#7e94b1"))
        for i, n in enumerate(self.wave):
            x = X(i * dur / len(self.wave))
            y = int(13 * n)
            p.drawLine(x, 119 - y, x, 119 + y)
        for a, b, src, dst in self.host.rows:
            x = X(a)
            w = max(1, X(b) - x - 2)
            if x + w < 60 or x > self.width():
                continue
            for y, c, txt in [(52, "#24665d", dst), (78, "#344e72", src)]:
                p.fillRect(x, y, w, 23, QColor(c))
                p.setPen(QColor("#e1f6ff"))
                if w > 12:
                    p.drawText(QRect(x + 3, y, w - 5, 22), Qt.AlignVCenter | Qt.TextSingleLine, txt)
        p.setPen(QPen(QColor("#ffcf79"), 2))
        p.drawLine(X(t), 0, X(t), 135)

    def mousePressEvent(self, e):
        h = self.host
        pt = e.position()
        s = self.scale()
        self.drag = None
        t = max(0, int((pt.x() - 62) / s + self.offset))
        h.player.pause()
        if not h.busy and 50 < pt.y() < 103:
            for i, r in enumerate(h.rows):
                if r[0] - 3 / s <= t <= r[1] + 3 / s:
                    edge = 0 if abs(r[0] - t) * s < 4 else 1 if abs(r[1] - t) * s < 4 else 2
                    ids = h.ids() if i in h.ids() and edge == 2 else [i]
                    if len(ids) == 1:
                        h.table.selectRow(i)
                    self.drag = (ids, edge, t, {k: h.rows[k][:2] for k in ids}, dict(h.overrides))
                    h.before()
                    break
        h.player.setPosition(t)

    def mouseDoubleClickEvent(self, e):
        self.host.loop()

    def mouseMoveEvent(self, e):
        if not self.drag or self.host.busy:
            return
        ids, edge, t, old, pos = self.drag
        h = self.host
        delta = int((e.position().x() - 62) / self.scale() + self.offset) - t
        low, high = -(10**10), 10**10
        for i, (a, b) in old.items():
            prev = h.rows[i - 1][1] if i else 0
            next_ = h.rows[i + 1][0] if i + 1 < len(h.rows) else self.duration()
            if edge != 1 and i - 1 not in ids:
                low = max(low, prev - a)
            if edge != 0 and i + 1 not in ids:
                high = min(high, next_ - b)
            if edge == 1:
                low = max(low, a - b + 30)
            if edge == 0:
                high = min(high, b - a - 30)
        if h.snap.isChecked():
            for d in [low, high]:
                if abs(d - delta) * self.scale() < 5:
                    delta = d
        delta = max(low, min(high, delta))
        h.overrides = {k: v for k, v in pos.items() if k not in {str(a) for a, b in old.values()}}
        for i, (a, b) in old.items():
            r = h.rows[i]
            r[0] = a + (delta if edge != 1 else 0)
            r[1] = b + (delta if edge != 0 else 0)
            if str(a) in pos:
                h.overrides[str(r[0])] = pos[str(a)]
        self.update()

    def mouseReleaseEvent(self, e):
        if self.drag:
            self.host.commit()
            self.drag = None
