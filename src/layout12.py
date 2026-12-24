import fontout as fo
import os, re, math, subprocess as sp, json
from pathlib import Path
from PySide6.QtGui import QFont, QFontMetricsF


def font(o, k):
    f = QFont(o[k + "font"])
    f.setPixelSize(round(o[k + "size"] * 0.86))
    f.setWeight(QFont.Weight(fo.style(o, k)["weight"]))
    f.setItalic(o.get("italic", False))
    f.setUnderline(o.get("underline", False))
    f.setLetterSpacing(QFont.AbsoluteSpacing, fo.style(o, k)["space"])
    return f


def wrap(txt, o, k, width):
    fm = QFontMetricsF(font(o, k))
    out = []
    for para in txt.splitlines():
        limit = o["zhlen"] if re.search("[\u3000-\u9fff]", para) else o["enlen"]
        s = para.strip()
        while s:
            n = min(len(s), limit)
            while n > 1 and fm.horizontalAdvance(s[:n]) > width * 0.9:
                n -= 1
            if n < len(s):
                cuts = [
                    i for i in range(max(1, n // 2), n + 1) if s[i - 1] in " ，。！？、,.!?;；：:"
                ]
                if cuts:
                    n = cuts[-1]
                if s[n] in "，。！？、,.!?;；：:":
                    n += 1
            out.append(s[:n].strip())
            s = s[n:].strip()
    return out


def placement(r, o, width):
    a, b, x, y = r
    keys = [["dst", "src"], ["src", "dst"], ["src"], ["dst"]][o["mode"]]
    cfg = {**o, **o.get("overrides", {}).get(str(a), {})}
    data = []
    for k in keys:
        lines = wrap(x if k == "src" else y, o, k, width)
        if not lines:
            continue
        fm = QFontMetricsF(font(o, k))
        w = max(fm.horizontalAdvance(t) for t in lines) + 16
        h = fo.height(o, k) * len(lines)
        data.append((k, lines, w, h))
    gap = cfg["gap"]
    total = sum(v[3] for v in data) + gap * (len(data) - 1)

    def clamp(v, h, m):
        return max(h / 2 + 6, min(m - h / 2 - 6, v))

    cy = clamp(cfg["pypos"] * 10.8, total, 1080)
    top = cy - total / 2
    out = []
    for k, lines, w, h in data:
        xx = cfg[k + "x"] if cfg["independent"] else cfg["pxpos"]
        yy = cfg[k + "y"] * 10.8 if cfg["independent"] else top + h / 2
        out.append([k, lines, clamp(xx * width / 100, w, width), clamp(yy, h, 1080), w, h])
        top += h + gap
    if cfg["avoid"] == "智能避让" and o.get("band") and out:
        u, v = o["band"]
        hi = min(t[3] - t[5] / 2 for t in out)
        lo = max(t[3] + t[5] / 2 for t in out)
        if hi < v and lo > u:
            delta = u - lo - 20 if hi + u - lo > 24 else v - hi + 20
            for z in out:
                z[3] = clamp(z[3] + delta, z[5], 1080)
    return out


def detect(job, f):
    import numpy as np, onnxruntime as ort

    meta = json.loads(
        sp.check_output(
            ["bin/ffprobe.exe", "-v", "error", "-show_streams", "-show_format", "-of", "json", f],
            creationflags=sp.CREATE_NO_WINDOW,
        )
    )
    v = next(
        (
            v
            for v in meta["streams"]
            if v["codec_type"] == "video" and not v.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not v:
        return None
    duration = float(meta["format"].get("duration", 10))
    n = min(12, max(3, math.ceil(duration / 3)))
    w, h = (768, 448) if v["width"] >= v["height"] else (448, 768)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    session = ort.InferenceSession(
        str(Path(os.environ.get("YIMU_OCR", ".")) / "det.onnx"),
        sess_options=cfg,
        providers=["CPUExecutionProvider"],
    )
    boxes = []
    for i in range(n):
        job.tick()
        job.log(f"本地文字区域检测 {i + 1}/{n}")
        raw = sp.check_output(
            [
                "bin/ffmpeg.exe",
                "-loglevel",
                "error",
                "-ss",
                str((i + 0.5) * duration / n),
                "-i",
                f,
                "-frames:v",
                "1",
                "-vf",
                f"scale={w}:{h}",
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "-",
            ],
            creationflags=sp.CREATE_NO_WINDOW,
        )
        if len(raw) != w * h * 3:
            continue
        img = np.frombuffer(raw, np.uint8).reshape(h, w, 3) / 255.0
        inp = (
            ((img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .transpose(2, 0, 1)[None]
            .astype("float32")
        )
        p = session.run(None, {session.get_inputs()[0].name: inp})[0].squeeze()
        on = (p[:, w // 10 : 9 * w // 10] > 0.35).sum(axis=1) > w * 0.045
        idx = np.flatnonzero(np.diff(np.r_[False, on, False]))
        for u, v in zip(idx[::2], idx[1::2]):
            if v - u >= 2 and v - u < h * 0.15:
                boxes.append((int(u * 1080 / h), int(v * 1080 / h), i))
    if not boxes:
        return None

    def score(b):
        near = {z[2] for z in boxes if abs(z[0] - b[0]) < 46}
        return len(near) + (1.5 if b[0] > 660 else 0)

    center = max(boxes, key=score)[0]
    near = [z for z in boxes if abs(z[0] - center) < 96]
    if len({z[2] for z in near}) < min(2, n):
        return None
    return [max(0, min(z[0] for z in near) - 28), min(1080, max(z[1] for z in near) + 28)]


def assitems(sub, ps, rows, o, width, clean):
    if o["avoid"] == "背景遮盖" and rows:
        u = round(o["maskY"] * 10.8)
        h = round(o["maskH"] * 10.8)
        c = o["maskColor"]
        color = c[5:7] + c[3:5] + c[1:3]
        alpha = round(255 * (100 - o["opacity"]) / 100)
        sub.append(
            ps.SSAEvent(
                start=0,
                end=max(rows[-1][1], o.get("duration", 0)),
                layer=0,
                text=r"{\an7\pos(0,%d)\p1\bord0\shad0\1c&H%s&\1a&H%02X&}m 0 0 l %d 0 %d %d 0 %d"
                % (u, color, alpha, width, width, h, h),
            )
        )
    for r in rows:
        for k, lines, x, y, w, h in placement(r, o, width):
            fx = fo.style(o, k)
            if fx["plate"]:
                tag = r"{\an7\pos(%d,%d)\p1\bord0\shad0\1c&H%s&\1a&H%02X&}" % (
                    round(x - w / 2),
                    round(y - h / 2),
                    fo.bgr(fx["platecolor"]),
                    fo.alpha(fx["plate"]),
                )
                sub.append(
                    ps.SSAEvent(
                        start=r[0],
                        end=r[1],
                        layer=1,
                        text=tag + "m 0 0 l %d 0 %d %d 0 %d" % (w, w, h, h),
                    )
                )
            for i, line in enumerate(lines):
                yy = y + (i - (len(lines) - 1) / 2) * fo.height(o, k)
                sub.append(
                    ps.SSAEvent(
                        start=r[0],
                        end=r[1],
                        layer=2,
                        style=k,
                        text=(
                            r"{\fad(%d,%d)}" % (o.get("fade", 0), o.get("fade", 0))
                            if o.get("fade")
                            else ""
                        )
                        + r"{\an5\q2\pos(%d,%d)}" % (round(x), round(yy))
                        + r"{\b%d}" % fx["weight"]
                        + fo.tagged(o, k, line, clean),
                    )
                )
