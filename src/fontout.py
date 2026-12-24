import typekit as kit
from PySide6.QtGui import QRawFont, QFont, QFontDatabase
from pathlib import Path
import re, threading


def style(o, k):
    return kit.effect(o, k)


def height(o, k):
    return o[k + "size"] * 1.1 + style(o, k)["line"]


def bgr(s):
    return s[5:7] + s[3:5] + s[1:3]


def alpha(n):
    return round(255 * (100 - n) / 100)


def prepare(rows, o, log):
    chars = {"src": set(), "dst": set()}
    for r in rows:
        for k, idx in [("src", 2), ("dst", 3)]:
            chars[k].update(r[idx])
    o["fallback"] = {}
    for k in chars:
        if not any(m not in ([2] if k == "dst" else [3]) for m in o["variants"]):
            continue
        family = o[k + "font"]
        if family not in QFontDatabase.families():
            log("字体不可用，已改用鸿蒙黑体 · " + family)
            o[k + "font"] = family = kit.H
        src = QRawFont.fromFont(QFont(family, 22))
        missing = {c for c in chars[k] if not c.isspace() and not src.supportsCharacter(ord(c))}
        mapping = {}
        if missing:
            log("检测到缺字，匹配备用字体 · " + family)
            for f in [
                kit.H,
                "Noto Sans JP",
                "Noto Sans KR",
                "Inter",
                "Segoe UI Symbol",
                "Segoe UI Emoji",
            ]:
                if not missing:
                    break
                raw = QRawFont.fromFont(QFont(f, 22))
                for c in list(missing):
                    if raw.supportsCharacter(ord(c)):
                        mapping[c] = f
                        missing.remove(c)
        if missing:
            log(f"仍有 {len(missing)} 种字符缺字，请在字体库中导入支持该语言的字体")
        o["fallback"][k] = mapping


def files(o, modes):
    names = set()
    for k in ("dst", "src"):
        if any(m != (2 if k == "dst" else 3) for m in modes):
            names.add(o[k + "font"])
            names.update(o.get("fallback", {}).get(k, {}).values())
    return [p for p, (_, fam) in kit.registry.items() if names.intersection(fam)]


def tagged(o, k, text, clean):
    current = o[k + "font"]
    out = ""
    for c in text:
        fam = o.get("fallback", {}).get(k, {}).get(c, o[k + "font"])
        if fam != current:
            out += r"{\fn" + clean(fam) + "}"
            current = fam
        out += clean(c)
    return out


def attach(args, selected):
    paths = []
    for p in selected:
        if p.parent != kit.bundle or p.name.startswith("HarmonyOS"):
            continue
        prefix = p.name.split("[")[0].lower()
        license = (
            "WenKai"
            if prefix.startswith("lxgw")
            else "zcoolkuaile"
            if prefix.startswith("zcool")
            else prefix
        )
        if prefix.startswith("sourcehan"):
            license = p.stem.split("-")[0]
        lic = kit.bundle.parent / "licenses" / (license + "-OFL.txt")
        if not lic.exists():
            lic = kit.bundle.parent / "notices" / lic.name
        if lic.exists():
            paths.extend([p, lic])
    for i, p in enumerate(dict.fromkeys(paths)):
        mime = (
            "text/plain"
            if p.suffix == ".txt"
            else "application/vnd.ms-opentype"
            if p.suffix == ".otf"
            else "application/x-truetype-font"
        )
        args += ["-attach", p, "-metadata:s:t:" + str(i), "mimetype=" + mime]
