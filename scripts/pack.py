"""将 PyInstaller 产物、启动器、运行库与本地模型打包为单文件译幕AI.exe。"""

from pathlib import Path
import hashlib
import shutil
import sys
import zipfile

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
OUT = REPO / "work" / "译幕AI.exe"
DIST = REPO / "work" / "release" / "YiMuAI"
LAUNCH = REPO / "work" / "launch.exe"


def _resolve_asset(rel: str) -> Path:
    for base in (REPO, SRC):
        cand = base / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"缺少打包所需资源: {rel}")


def main() -> None:
    assert (DIST / "YiMuAI.exe").exists(), f"缺少 PyInstaller 产物: {DIST / 'YiMuAI.exe'}"
    assert LAUNCH.exists(), f"缺少启动器: {LAUNCH}"

    items: dict[str, Path] = {
        str(f.relative_to(DIST)).replace("\\", "/"): f for f in DIST.rglob("*") if f.is_file()
    }

    required_files = [
        "ui-languages.json",
        "Kim_Vocal_2.onnx",
        "terms22.json",
        "rec.onnx",
        "det.onnx",
        "bin/ffmpeg.exe",
        "bin/ffprobe.exe",
        "models/config.json",
        "models/model.bin",
        "models/tokenizer.json",
        "models/vocabulary.txt",
        "YiMu.ico",
        "使用说明.txt",
    ]
    for name in required_files:
        items[name] = _resolve_asset(name)

    runtime_dir = REPO / "runtime"
    if runtime_dir.is_dir():
        for f in runtime_dir.iterdir():
            if f.name in ("llama-server.exe", "LICENSE-LLVM-OpenMP") or (
                f.suffix == ".dll" and ("-impl" not in f.name or f.name == "llama-server-impl.dll")
            ):
                items[f"runtime/{f.name}"] = f

    fonts_dir = REPO / "fonts"
    if fonts_dir.is_dir():
        for f in fonts_dir.iterdir():
            if f.suffix.lower() in (".ttf", ".otf"):
                items[f"fonts/{f.name}"] = f

    notices_dir = REPO / "notices"
    if notices_dir.is_dir():
        for f in notices_dir.glob("*.txt"):
            items[f"licenses/{f.name}"] = f

    rejected_cas = Path(sys.base_prefix) / "Lib" / "codex-rejected-cas.pem"
    if rejected_cas.is_file():
        items["_internal/codex-rejected-cas.pem"] = rejected_cas

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    if site_packages.is_dir():
        for p in site_packages.glob("*.dist-info"):
            for f in p.rglob("*"):
                if f.is_file() and f.name.lower().startswith(("license", "copying", "notice")):
                    items[f"licenses/{f.relative_to(p.parent).as_posix()}"] = f

    assert not any(
        x.endswith(
            ("services.json", "prefs.json", ".mp4", ".mkv", ".wav", ".srt", ".log", ".py", ".tmp")
        )
        or x.startswith(("cache/", "projects/", "exports/", "work/"))
        for x in items
    )

    assert (
        hashlib.sha256(items["Kim_Vocal_2.onnx"].read_bytes()).hexdigest()
        == "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b"
    ), "Kim_Vocal_2.onnx 校验不匹配"
    assert not any("/torch/" in name.lower() for name in items)

    # 桌面端使用 QWidget、原生 Windows IME 与 sherpa_onnx，剔除未使用的 Qt/TensorRT 组件。
    unused = {
        "PySide6/plugins/imageformats/qpdf.dll",
        "PySide6/Qt6Pdf.dll",
        "PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll",
        "PySide6/Qt6VirtualKeyboard.dll",
        "PySide6/Qt6Quick.dll",
        "PySide6/Qt6Qml.dll",
        "PySide6/Qt6QmlMeta.dll",
        "PySide6/Qt6QmlModels.dll",
        "PySide6/Qt6QmlWorkerScript.dll",
        "sherpa_onnx/lib/sherpa-onnx-c-api.dll",
        "sherpa_onnx/lib/sherpa-onnx-cxx-api.dll",
        "onnxruntime/capi/onnxruntime_providers_tensorrt.dll",
    }
    for key in list(items):
        if key.startswith("_internal/"):
            rel = key[len("_internal/") :]
            if rel in unused or (rel.startswith("sherpa_onnx/") and rel.endswith((".lib", ".h"))):
                del items[key]

    large: dict[str, Path] = {}
    folder = REPO / "work" / "builtin-large"
    assert folder.is_dir(), f"缺少 Whisper large-v3 目录: {folder}"
    for f in folder.rglob("*"):
        if f.is_file() and not f.name.endswith((".part", ".tmp")):
            large["builtin-large/" + f.relative_to(folder).as_posix()] = f
    assert "builtin-large/model.bin" in large and "builtin-large/config.json" in large

    files = items.copy()
    files.update(large)
    tmp = OUT.with_suffix(".building")
    shutil.copyfile(LAUNCH, tmp)

    with zipfile.ZipFile(tmp, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, p in files.items():
            stride = {
                "models/model.bin": 2,
                "builtin-large/model.bin": 2,
                "Kim_Vocal_2.onnx": 4,
            }.get(name)
            if stride:
                # 4 MiB 分块字节平面重排无损压缩，启动器 Launch.cs 首次解包时还原为原始权重。
                with (
                    p.open("rb") as src,
                    z.open(name, "w", force_zip64=p.stat().st_size > 2_000_000_000) as dest,
                ):
                    while data := src.read(4194304):
                        for i in range(stride):
                            dest.write(data[i::stride])
            else:
                z.write(p, name, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        z.comment = b"YiMuAI-planes-4194304-v1"

    with zipfile.ZipFile(tmp) as z:
        names = z.namelist()
        assert len(names) == len(files) and set(names) == set(files)
        assert {n for n in names if n.startswith("builtin-large/")} == set(large)
        assert z.getinfo("models/model.bin").file_size == items["models/model.bin"].stat().st_size
        assert (
            z.getinfo("builtin-large/model.bin").file_size
            == large["builtin-large/model.bin"].stat().st_size
        )
        assert not any(
            n.endswith((".gguf", ".srt", ".mkv", ".mp3", "queue.json", "recent.json")) for n in names
        )

    assert tmp.stat().st_size < 4_200_000_000, f"EXE 超出 4 GiB PE 安全上限: {tmp.stat().st_size}"
    tmp.replace(OUT)
    print(OUT, OUT.stat().st_size, len(files), flush=True)


if __name__ == "__main__":
    main()
