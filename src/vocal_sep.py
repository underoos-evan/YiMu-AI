"""Lightweight zero-PyTorch UVR MDX-Net vocal separator (Kim_Vocal_2.onnx).
Uses numpy + scipy STFT/ISTFT + onnxruntime (NVIDIA CUDA GPU preferred, safe CPU fallback).
Provides both 2.6.5-compatible API (MODEL, BLOCK, session, block, vocals) and UVRVocalSeparator.
"""

import os
from pathlib import Path
import numpy as np

# Exact UVR MDX-Net parameters for Kim_Vocal_2.onnx (input: [B, 4, 3072, 256])
MDX_SR = 44100
MDX_N_FFT = 6144
MDX_HOP = 1024
MDX_DIM_F = 3072
MDX_DIM_T = 256
MDX_COMPENSATE = 1.009

# 2.6.5 compatibility constants
BLOCK = (MDX_DIM_T - 1) * MDX_HOP  # 261120 samples at 44.1kHz
_WIN = np.hanning(MDX_N_FFT).astype(np.float32)
_WIN_SUM = float(np.sum(_WIN))
_SESSION_CACHE = {}


def _resolve_model():
    cands = []
    try:
        import engine as _eng

        cands.extend(
            [
                _eng.ROOT / "Kim_Vocal_2.onnx",
                _eng.ROOT / "mdx" / "Kim_Vocal_2.onnx",
                _eng.MODELS / "mdx" / "Kim_Vocal_2.onnx",
            ]
        )
        if _eng.BASE:
            cands.extend(
                [
                    _eng.BASE / "模型" / "MDX" / "Kim_Vocal_2.onnx",
                    _eng.BASE / "模型" / "扩展识别" / "mdx" / "Kim_Vocal_2.onnx",
                    _eng.BASE / "模型" / "翻译与扩展" / "mdx" / "Kim_Vocal_2.onnx",
                ]
            )
            if _eng.BASE.parent.parent.name == "交付":
                rm = _eng.BASE.parent.parent.parent / "模型"
                cands.extend(
                    [rm / "MDX" / "Kim_Vocal_2.onnx", rm / "扩展识别" / "mdx" / "Kim_Vocal_2.onnx"]
                )
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    cands.extend(
        [
            here / "Kim_Vocal_2.onnx",
            here / "work" / "builtin-mdx" / "Kim_Vocal_2.onnx",
        ]
    )
    for p in cands:
        try:
            if p.is_file() and p.stat().st_size > 50_000_000:
                return p
        except OSError:
            pass
    return here / "Kim_Vocal_2.onnx"


MODEL = _resolve_model()


def session(use_gpu=True):
    """Create or reuse an ONNX Runtime InferenceSession for Kim_Vocal_2.onnx."""
    global MODEL
    if not MODEL.is_file():
        MODEL = _resolve_model()
    key = (str(MODEL.resolve()), bool(use_gpu))
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]
    import onnxruntime as ort

    if use_gpu:
        try:
            import engine as _eng  # ensures CUDA 12 DLL dirs are in PATH
        except Exception:
            pass
    avail = set(ort.get_available_providers())
    provs = (
        [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]
        if use_gpu
        else []
    ) + ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
    so.log_severity_level = 3
    try:
        sess = ort.InferenceSession(str(MODEL), so, providers=provs)
    except Exception:
        sess = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])
    _SESSION_CACHE[key] = sess
    return sess


def block(sess, wave):
    """Run one MDX-Net block on a 1D (BLOCK,) or 2D (2, BLOCK) float32 44.1kHz array."""
    from scipy.signal import stft, istft

    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim == 1:
        if len(arr) < BLOCK:
            arr = np.pad(arr, (0, BLOCK - len(arr)), mode="constant")
        else:
            arr = arr[:BLOCK]
        stereo = np.stack([arr, arr], axis=0)
    else:
        stereo = arr[:, :BLOCK]
        if stereo.shape[1] < BLOCK:
            stereo = np.pad(stereo, ((0, 0), (0, BLOCK - stereo.shape[1])), mode="constant")

    specs = []
    for ch in range(2):
        _, _, Z = stft(
            stereo[ch],
            fs=MDX_SR,
            window=_WIN,
            nperseg=MDX_N_FFT,
            noverlap=MDX_N_FFT - MDX_HOP,
            nfft=MDX_N_FFT,
            boundary="zeros",
            padded=True,
        )
        Z = Z * _WIN_SUM
        Z = Z[:MDX_DIM_F, :MDX_DIM_T]
        if Z.shape[1] < MDX_DIM_T:
            Z = np.pad(Z, ((0, 0), (0, MDX_DIM_T - Z.shape[1])), mode="constant")
        specs.append(Z.real.astype(np.float32))
        specs.append(Z.imag.astype(np.float32))
    inp = np.stack(specs, axis=0)[None, :, :, :]
    in_name = sess.get_inputs()[0].name
    pred = sess.run(None, {in_name: inp})[0]

    n_bins = MDX_N_FFT // 2 + 1
    waves = []
    for ch in range(2):
        Z = np.zeros((n_bins, MDX_DIM_T), dtype=np.complex64)
        Z[:MDX_DIM_F, :] = (pred[0, 2 * ch] + 1j * pred[0, 2 * ch + 1]) / _WIN_SUM
        _, x = istft(
            Z,
            fs=MDX_SR,
            window=_WIN,
            nperseg=MDX_N_FFT,
            noverlap=MDX_N_FFT - MDX_HOP,
            nfft=MDX_N_FFT,
            input_onesided=True,
            boundary=True,
        )
        waves.append(x[:BLOCK].astype(np.float32))
    return (0.5 * (waves[0] + waves[1]) * MDX_COMPENSATE).astype(np.float32)


def vocals(job, audio_16k):
    """Separate vocals from mono 16kHz float32 audio and return mono 16kHz float32 vocals."""
    from scipy.signal import resample_poly

    if audio_16k is None or len(audio_16k) < 1600:
        return audio_16k
    use_gpu = bool(getattr(job, "o", {}).get("cuda", True))
    sess = session(use_gpu)
    dev = (
        "GPU-CUDA"
        if "CUDAExecutionProvider" in sess.get_providers()
        else ("GPU-DML" if "DmlExecutionProvider" in sess.get_providers() else "CPU")
    )
    orig_len = len(audio_16k)
    wav_44k = resample_poly(audio_16k.astype(np.float32), 441, 160).astype(np.float32)
    n44 = len(wav_44k)
    trim = MDX_N_FFT // 2
    gen_size = BLOCK - 2 * trim
    pad = gen_size - (n44 % gen_size)
    padded = np.concatenate(
        [np.zeros(trim, dtype=np.float32), wav_44k, np.zeros(trim + pad, dtype=np.float32)]
    )
    n_chunks = (len(padded) - 2 * trim) // gen_size
    out_chunks = []
    tick = getattr(job, "tick", None)
    log = getattr(job, "log", None)
    for idx in range(n_chunks):
        if tick:
            tick()
        s = idx * gen_size
        seg = padded[s : s + BLOCK]
        wav_out = block(sess, seg)
        out_chunks.append(wav_out[trim : trim + gen_size])
        if (
            log
            and n_chunks >= 4
            and ((idx + 1) % max(1, n_chunks // 5) == 0 or idx + 1 == n_chunks)
        ):
            log(f"UVR 人声分离 ({dev}) · {int(100 * (idx + 1) / n_chunks)}%")
    vocals_44k = np.concatenate(out_chunks)[:n44]
    vocals_16k = resample_poly(vocals_44k, 160, 441).astype(np.float32)
    if len(vocals_16k) < orig_len:
        vocals_16k = np.pad(vocals_16k, (0, orig_len - len(vocals_16k)), mode="constant")
    else:
        vocals_16k = vocals_16k[:orig_len]
    return np.clip(vocals_16k, -1.0, 1.0)
