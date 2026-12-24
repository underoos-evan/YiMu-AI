# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"

datas = []
binaries = []
datas += collect_data_files("faster_whisper")
datas += collect_data_files("sherpa_onnx")
datas += collect_data_files("sherpa_onnx_core")
datas += copy_metadata("tqdm")
datas += copy_metadata("huggingface-hub")
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("sherpa_onnx")
binaries += collect_dynamic_libs("sherpa_onnx_core")
binaries += collect_dynamic_libs("soundfile")


a = Analysis(
    [str(SRC / "app.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["qwen3asr", "sherpa_onnx", "soundfile"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="YiMuAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(SRC / "YiMu.ico")],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="YiMuAI",
)
