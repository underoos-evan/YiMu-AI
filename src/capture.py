import subprocess as sp, sys, json, re, tempfile, math, difflib, os
from pathlib import Path
import pysubs2 as ps


def probe(f):
    return json.loads(
        sp.check_output(
            ["bin/ffprobe.exe", "-v", "error", "-show_streams", "-show_format", "-of", "json", f],
            creationflags=sp.CREATE_NO_WINDOW,
        )
    )


def tracks(meta):
    return {
        f"内嵌 {x['index']} · {x.get('tags', {}).get('language', '未知')} · {x['codec_name']}": x[
            "index"
        ]
        for x in meta["streams"]
        if x["codec_type"] == "subtitle"
        and x["codec_name"] in ("subrip", "mov_text", "ass", "ssa", "webvtt", "text", "srt")
    }


def extract(job, f, idx):
    with tempfile.TemporaryDirectory(dir="cache") as td:
        dst = Path(td).resolve() / "sub.srt"
        job.run(["-i", f, "-map", f"0:{idx}", "-c:s", "srt", dst])
        rows = []
        for r in sorted(ps.load(str(dst), encoding="utf-8-sig"), key=lambda z: z.start):
            if not r.plaintext.strip():
                continue
            a = max(0, r.start)
            if rows and rows[-1][1] > a:
                if rows[-1][0] == a:
                    rows[-1][2] += "\n" + r.plaintext
                    rows[-1][1] = max(r.end, rows[-1][1])
                    continue
                rows[-1][1] = a
            if r.end > a:
                rows.append([a, r.end, r.plaintext.strip(), ""])
        return rows


def spans(mask, gap):
    import numpy as np

    idx = np.where(mask)[0]
    if len(idx):
        for z in np.split(idx, np.flatnonzero(np.diff(idx) > gap) + 1):
            yield int(z[0]), int(z[-1]) + 1


def ocr(job, f, meta):
    import numpy as np, onnxruntime as ort
    from PySide6.QtGui import QImage

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    det, rec = [
        ort.InferenceSession(
            str(Path(os.environ.get("YIMU_OCR", ".")) / (n + ".onnx")),
            sess_options=cfg,
            providers=["CPUExecutionProvider"],
        )
        for n in ("det", "rec")
    ]
    chars = [""] + rec.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]

    def frame(img):
        a = (
            ((img / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .transpose(2, 0, 1)[None]
            .astype("float32")
        )
        mask = det.run(None, {det.get_inputs()[0].name: a})[0].squeeze() > 0.30
        texts = []
        scores = []
        for y, Y in spans(mask.sum(axis=1) > 6, 3):
            dy = Y - y
            if dy < 3:
                continue
            for x, X in spans(mask[y:Y].any(axis=0), max(18, dy * 4)):
                if X - x < 10:
                    continue
                b = img[
                    max(0, y - int(dy * 0.65)) : Y + int(dy * 0.65), max(0, x - dy) : X + dy
                ].copy()
                ih, iw = b.shape[:2]
                tw = min(2200, max(12, round(iw * 48 / ih)))
                src = QImage(b.data, iw, ih, iw * 3, QImage.Format_BGR888).scaled(tw, 48)
                pix = (
                    np.frombuffer(src.constBits(), np.uint8)
                    .reshape(48, -1)[:, : 3 * tw]
                    .reshape(48, tw, 3)
                )
                inp = np.zeros((48, max(320, tw), 3), np.float32)
                inp[:, :tw] = pix / 127.5 - 1
                pred = rec.run(None, {rec.get_inputs()[0].name: inp.transpose(2, 0, 1)[None]})[0][0]
                last = -1
                s = ""
                conf = []
                for row in pred:
                    k = row.argmax()
                    if k and k != last:
                        s += chars[k]
                        conf.append(row[k])
                    last = k
                if s.strip() and np.mean(conf) > 0.57:
                    texts.append(s.strip())
                    scores.append(float(np.mean(conf)))
        return " ".join(texts), sum(scores) / max(1, len(scores))

    o = job.o
    rx, ry, rw, rh = o["region"]
    duration = float(meta["format"].get("duration", 0))
    v = next(s for s in meta["streams"] if s["codec_type"] == "video")
    ratio = (v["width"] * rw) / (v["height"] * rh)
    width = 960
    height = min(960, max(64, round(width / ratio / 32) * 32))
    vf = (
        f"fps=4,crop=iw*{rw / 100}:ih*{rh / 100}:iw*{rx / 100}:ih*{ry / 100},scale={width}:{height}"
    )
    proc = job.proc = sp.Popen(
        [
            "bin/ffmpeg.exe",
            "-v",
            "error",
            "-i",
            f,
            "-an",
            "-vf",
            vf,
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=sp.PIPE,
        stderr=sp.DEVNULL,
        creationflags=sp.CREATE_NO_WINDOW,
    )
    rows = []
    n = 0
    best = 0
    prev = None
    try:
        while True:
            job.tick()
            raw = proc.stdout.read(width * height * 3)
            if len(raw) != width * height * 3:
                break
            img = np.frombuffer(raw, "uint8").reshape(height, width, 3)
            if prev is None or not np.array_equal(prev, img):
                txt, score = frame(img)
            prev = img
            if n % 12 == 0:
                job.log(f"OCR 文字提取 · {min(100, round(25 * n / max(1, duration)))}%")
            a = n * 250
            n += 1
            if not txt:
                continue
            if (
                rows
                and a - rows[-1][1] <= 250
                and difflib.SequenceMatcher(None, txt, rows[-1][2]).ratio() > 0.87
            ):
                if score > best:
                    rows[-1][2] = txt
                    best = score
                rows[-1][1] = n * 250
            else:
                rows.append([a, n * 250, txt, ""])
                best = score
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    job.tick()
    if not rows:
        raise ValueError("框选区域内未识别到字幕，请扩大范围再试")
    return rows
