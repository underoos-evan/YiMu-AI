"""Built-in Qwen3-ASR 0.6B (sherpa-onnx INT8) + Qwen3-ForcedAligner-0.6B (ONNX INT8) pipeline.
Pure offline inference (no PyTorch dependency), producing word/character-level timestamps."""

import json, math, os, re, unicodedata
from pathlib import Path
import numpy as np

AUDIO_START = 151669
AUDIO_END = 151670
AUDIO_PAD = 151676
TIMESTAMP_ID = 151705
SLOT_MS = 80


def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()


class _SimpleBPE:
    """Zero-dependency GPT-2/Qwen byte-level BPE encoder reading vocab.json + merges.txt."""

    def __init__(self, folder):
        d = Path(folder)
        self.vocab = json.loads((d / "vocab.json").read_text("utf-8"))
        ranks = {}
        with (d / "merges.txt").open("r", encoding="utf-8") as f:
            idx = 0
            for line in f:
                line = line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    ranks[(parts[0], parts[1])] = idx
                    idx += 1
        self.ranks = ranks
        self.cache = {}

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            self.cache[token] = word
            return word
        while True:
            best_pair = None
            best_rank = 10**9
            for a, b in zip(word, word[1:]):
                r = self.ranks.get((a, b))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text):
        # Split into pre-tokens preserving spaces & CJK chars
        ids = []
        for chunk in re.findall(r" ?[A-Za-zÀ-ÖØ-öø-ÿ0-9']+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9']|\s+", text):
            u = "".join(_B2U[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe(u):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        return ids


def _slaney_mel_filters(sr=16000, n_fft=400, n_mels=128):
    def hz_to_mel(f):
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        return np.where(
            f >= min_log_hz,
            min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep,
            (f - f_min) / f_sp,
        )

    def mel_to_hz(m):
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        return np.where(
            m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_min + f_sp * m
        )

    fftfreqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz = mel_to_hz(mels)
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float32)
    fdiff = np.diff(hz)
    ramps = hz[:, None] - fftfreqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        enorm = 2.0 / (hz[i + 2] - hz[i])
        weights[i] = (np.maximum(0.0, np.minimum(lower, upper)) * enorm).astype(np.float32)
    return weights


_MEL_128 = _slaney_mel_filters(16000, 400, 128)


def _whisper_log_mel(audio_16k):
    """Exact WhisperFeatureExtractor (n_fft=400, hop=160, n_mels=128) in pure numpy."""
    n_fft = 400
    hop = 160
    pad = n_fft // 2
    padded = np.pad(audio_16k.astype(np.float32), (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop
    if n_frames <= 1:
        return np.zeros((1, 128, 1), dtype=np.float32)
    # Match PyTorch stft drop last frame convention used by WhisperFeatureExtractor
    n_frames = max(1, n_frames - 1)
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, n_fft), strides=(padded.strides[0] * hop, padded.strides[0])
    ).copy()
    spec = np.fft.rfft(frames * win, n=n_fft)
    mag = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = _MEL_128 @ mag.T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None, :, :].astype(np.float32)


def _audio_output_len(feat_len):
    """Qwen3-ASR audio encoder downsampling output length (3x stride-2 conv in 100-frame windows)."""

    def _conv_len(n):
        if n <= 0:
            return 0
        n = (n - 1) // 2 + 1
        n = (n - 1) // 2 + 1
        n = (n - 1) // 2 + 1
        return n

    full_chunks = feat_len // 100
    rem = feat_len % 100
    return full_chunks * _conv_len(100) + (_conv_len(rem) if rem > 0 else 0)


def _split_align_units(text):
    """Split transcript into alignment units (words for Latin/Korean, single chars for CJK/Japanese)
    while keeping original spacing/punctuation attached for lossless reconstruction."""
    units = []
    # Keep punctuation & spaces attached to display form while stripping punctuation for alignment token
    tokens = re.findall(
        r"\s*(?:[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*|[\uac00-\ud7af]+|[\u3040-\u30ff\u4e00-\u9fff]|[^\s])",
        text,
    )
    for tok in tokens:
        clean = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", "", tok)
        if clean:
            units.append([tok, clean])
        elif units:
            units[-1][0] += tok
        else:
            units.append([tok, tok.strip()])
    return [u for u in units if u[0].strip()]


def _fix_monotonic(times_ms, max_ms):
    """Enforce monotonic non-decreasing timestamps using longest non-decreasing subsequence interpolation."""
    n = len(times_ms)
    if n == 0:
        return []
    vals = [max(0, min(max_ms, int(t))) for t in times_ms]
    # Find LNDS indices
    dp = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if vals[j] <= vals[i] and dp[j] + 1 >= dp[i]:
                dp[i] = dp[j] + 1
                prev[i] = j
    best = max(range(n), key=lambda i: dp[i])
    keep = set()
    cur = best
    while cur != -1:
        keep.add(cur)
        cur = prev[cur]
    out = list(vals)
    kept = sorted(keep)
    if not kept:
        return [round(max_ms * i / max(1, n - 1)) for i in range(n)]
    # Fill before first kept
    first = kept[0]
    for i in range(first):
        out[i] = round(vals[first] * i / max(1, first))
    # Interpolate gaps between kept points
    for a, b in zip(kept, kept[1:]):
        if b - a > 1:
            for k in range(a + 1, b):
                out[k] = round(vals[a] + (vals[b] - vals[a]) * (k - a) / (b - a))
    # Fill after last kept
    last = kept[-1]
    for i in range(last + 1, n):
        out[i] = round(vals[last] + (max_ms - vals[last]) * (i - last) / max(1, n - last))
    return out


class Qwen3BuiltinASR:
    def __init__(self, asr_dir, aligner_dir=None, model_id="qwen3-asr-0.6b", lang="", use_gpu=True):
        import onnxruntime as ort, sherpa_onnx

        self.model_id = model_id
        self.asr_dir = Path(asr_dir)
        self.aligner_dir = Path(aligner_dir) if aligner_dir and Path(aligner_dir).is_dir() else None
        threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        self.rec = None
        self.canary = None
        self.asr_device = "CPU"
        self.aligner_device = "CPU"

        def _ort_providers():
            if not use_gpu:
                return ["CPUExecutionProvider"]
            try:
                import engine as _eng  # ensures GPU DLL dirs are added to PATH
            except Exception:
                pass
            avail = set(ort.get_available_providers())
            provs = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]
            provs.append("CPUExecutionProvider")
            return provs

        def _make_ort(path, provs):
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.log_severity_level = 3
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            try:
                return ort.InferenceSession(str(path), so, providers=provs)
            except Exception:
                return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

        def _sherpa_providers():
            # PyPI sherpa-onnx Windows wheel only ships CPUExecutionProvider; keep honest device label
            return ["cpu"]

        if model_id in ("qwen3-asr-0.6b", "qwen3-asr-1.7b"):
            for prov in _sherpa_providers():
                try:
                    self.rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                        conv_frontend=str(self.asr_dir / "conv_frontend.onnx"),
                        encoder=str(self.asr_dir / "encoder.int8.onnx"),
                        decoder=str(self.asr_dir / "decoder.int8.onnx"),
                        tokenizer=str(self.asr_dir / "tokenizer"),
                        num_threads=threads,
                        provider=prov,
                        max_total_len=1024,
                        max_new_tokens=512,
                    )
                    self.asr_device = prov.upper()
                    break
                except Exception:
                    if prov == "cpu":
                        raise
        elif model_id == "parakeet-tdt-0.6b-v3":
            for prov in _sherpa_providers():
                try:
                    self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                        encoder=str(self.asr_dir / "encoder.int8.onnx"),
                        decoder=str(self.asr_dir / "decoder.int8.onnx"),
                        joiner=str(self.asr_dir / "joiner.int8.onnx"),
                        tokens=str(self.asr_dir / "tokens.txt"),
                        num_threads=threads,
                        feature_dim=128,
                        model_type="nemo_transducer",
                        provider=prov,
                    )
                    self.asr_device = prov.upper()
                    break
                except Exception:
                    if prov == "cpu":
                        raise
        elif model_id == "fun-asr-nano":
            for prov in _sherpa_providers():
                try:
                    self.rec = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
                        encoder_adaptor=str(self.asr_dir / "encoder_adaptor.int8.onnx"),
                        llm=str(self.asr_dir / "llm.int8.onnx"),
                        embedding=str(self.asr_dir / "embedding.int8.onnx"),
                        tokenizer=str(self.asr_dir / "Qwen3-0.6B"),
                        num_threads=threads,
                        provider=prov,
                        max_new_tokens=512,
                    )
                    self.asr_device = prov.upper()
                    break
                except Exception:
                    if prov == "cpu":
                        raise
        elif model_id == "cohere-transcribe-2b":
            co_lang = (
                lang
                if lang
                in (
                    "en",
                    "fr",
                    "de",
                    "it",
                    "es",
                    "pt",
                    "el",
                    "nl",
                    "pl",
                    "ar",
                    "vi",
                    "zh",
                    "ja",
                    "ko",
                )
                else "en"
            )
            for prov in _sherpa_providers():
                try:
                    self.rec = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
                        encoder=str(self.asr_dir / "encoder.int8.onnx"),
                        decoder=str(self.asr_dir / "decoder.int8.onnx"),
                        tokens=str(self.asr_dir / "tokens.txt"),
                        language=co_lang,
                        num_threads=threads,
                        provider=prov,
                    )
                    self.asr_device = prov.upper()
                    break
                except Exception:
                    if prov == "cpu":
                        raise
        elif model_id == "canary-qwen-2.5b":
            provs = _ort_providers()
            cfg = json.loads((self.asr_dir / "config.json").read_text("utf-8"))
            tj = json.loads((self.asr_dir / "tokenizer.json").read_text("utf-8"))
            id2tok = {v: k for k, v in tj["model"]["vocab"].items()}
            enc_s = _make_ort(self.asr_dir / "audio_encoder.onnx", provs)
            self.canary = {
                "cfg": cfg,
                "id2tok": id2tok,
                "mel": np.load(self.asr_dir / "mel_filters.npy").astype(np.float32),
                "win": np.load(self.asr_dir / "window.npy").astype(np.float32),
                "enc": enc_s,
                "emb": _make_ort(self.asr_dir / "embed.onnx", provs),
                "dec": _make_ort(self.asr_dir / "decoder.onnx", provs),
            }
            ap = enc_s.get_providers()
            self.asr_device = (
                "GPU-CUDA"
                if "CUDAExecutionProvider" in ap
                else ("GPU-DML" if "DmlExecutionProvider" in ap else "CPU")
            )
        else:
            raise ValueError(f"不支持的本地扩展识别模型: {model_id}")
        self.aligner = None
        self.bpe = None
        if self.aligner_dir and (self.aligner_dir / "forced_aligner.onnx").is_file():
            # forced_aligner.onnx (opset 21) hits a CUDA EP Reshape kernel bug in ORT 1.23.2;
            # CPU runs 18s alignment in ~0.4s with exact 80ms word timestamps and zero crash risk.
            self.aligner = _make_ort(
                self.aligner_dir / "forced_aligner.onnx", ["CPUExecutionProvider"]
            )
            self.aligner_device = "CPU"
            self.bpe = _SimpleBPE(self.aligner_dir)

    def _decode_canary_chunk(self, sub_audio):
        c = self.canary
        cfg = c["cfg"]
        win = c["win"]
        mel_fb = c["mel"]
        pre = np.empty_like(sub_audio)
        pre[0] = sub_audio[0]
        pre[1:] = sub_audio[1:] - 0.97 * sub_audio[:-1]
        n_fft = 512
        hop = 160
        pad = n_fft // 2
        padded = np.pad(pre, (pad, pad), mode="reflect")
        n_frames = 1 + (len(padded) - n_fft) // hop
        frames = np.lib.stride_tricks.as_strided(
            padded, shape=(n_frames, n_fft), strides=(padded.strides[0] * hop, padded.strides[0])
        ).copy()
        w_pad = np.zeros(n_fft, dtype=np.float32)
        st = (n_fft - len(win)) // 2
        w_pad[st : st + len(win)] = win
        spec = np.fft.rfft(frames * w_pad, n=n_fft)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        log_mel = np.log(mel_fb @ power.T + 2.0**-24)
        feats = (
            (log_mel - log_mel.mean(axis=1, keepdims=True))
            / (log_mel.std(axis=1, keepdims=True) + 1e-5)
        )[None, :, :].astype(np.float32)
        audio_embeds = (
            c["enc"]
            .run(None, {"features": feats, "length": np.array([feats.shape[2]], dtype=np.int64)})[0]
            .astype(np.float16)
        )
        pref = c["emb"].run(None, {"input_ids": np.array([cfg["prefix_ids"]], dtype=np.int64)})[0]
        suff = c["emb"].run(None, {"input_ids": np.array([cfg["suffix_ids"]], dtype=np.int64)})[0]
        inputs_embeds = np.concatenate([pref, audio_embeds, suff], axis=1)
        dec = c["dec"]
        num_layers = sum(
            1
            for i in dec.get_inputs()
            if i.name.startswith("past_key_values.") and i.name.endswith(".key")
        )
        past = {
            f"past_key_values.{i}.{kv}": np.zeros((1, 8, 0, 128), dtype=np.float16)
            for i in range(num_layers)
            for kv in ("key", "value")
        }
        eos = set(cfg["eos_token_id"])
        gen = []
        total_len = inputs_embeds.shape[1]
        for _ in range(cfg.get("max_new_tokens", 160)):
            outs = dec.run(
                None,
                {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": np.ones((1, total_len), dtype=np.int64),
                    **past,
                },
            )
            nxt = int(np.argmax(outs[0][0, -1]))
            if nxt in eos:
                break
            gen.append(nxt)
            for i in range(num_layers):
                past[f"past_key_values.{i}.key"] = outs[1 + 2 * i]
                past[f"past_key_values.{i}.value"] = outs[2 + 2 * i]
            inputs_embeds = c["emb"].run(None, {"input_ids": np.array([[nxt]], dtype=np.int64)})[0]
            total_len += 1
        u2b = {v: k for k, v in _B2U.items()}
        s = "".join(c["id2tok"].get(i, "") for i in gen)
        return bytes([u2b[ch] for ch in s if ch in u2b]).decode("utf-8", "replace").strip()

    def _decode_voxtral_chunk(self, sub_audio):
        v = self.voxtral
        wav30 = np.zeros(16000 * 30, dtype=np.float32)
        n = min(len(sub_audio), len(wav30))
        wav30[:n] = sub_audio[:n]
        mel = _whisper_log_mel(wav30)
        if mel.ndim == 2:
            mel = mel[None, :, :]
        mel = mel[:, :, :3000].astype(np.float32)
        af = v["enc"].run(None, {"audio_values": mel})[0]
        n_aud = af.shape[0]
        trans_id = v["added"].get("[TRANSCRIBE]", 34)
        beg_id = v["added"].get("[BEGIN_AUDIO]", 25)
        input_ids = np.array([[1, trans_id, beg_id] + [24] * n_aud + [36]], dtype=np.int64)
        ie = v["emb"].run(None, {"input_ids": input_ids})[0]
        ie[0, 3 : 3 + n_aud, :] = af
        dec = v["dec"]
        n_layers = sum(
            1
            for i in dec.get_inputs()
            if i.name.startswith("past_key_values.") and i.name.endswith(".key")
        )
        past = {
            f"past_key_values.{i}.{kv}": np.zeros((1, 8, 0, 128), dtype=np.float32)
            for i in range(n_layers)
            for kv in ("key", "value")
        }
        gen = []
        cur_len = ie.shape[1]
        for _ in range(192):
            pos = np.arange(cur_len - ie.shape[1], cur_len, dtype=np.int64)[None, :]
            am = np.ones((1, cur_len), dtype=np.int64)
            outs = dec.run(
                None, {"inputs_embeds": ie, "attention_mask": am, "position_ids": pos, **past}
            )
            nxt = int(np.argmax(outs[0][0, -1]))
            if nxt == 2:
                break
            gen.append(nxt)
            # Early stop on looping hallucination (common when padded with silence)
            if len(gen) >= 18:
                tail = gen[-18:]
                if tail[:6] == tail[6:12] == tail[12:18]:
                    gen = gen[:-12]
                    break
            for i in range(n_layers):
                past[f"past_key_values.{i}.key"] = outs[1 + 2 * i]
                past[f"past_key_values.{i}.value"] = outs[2 + 2 * i]
            ie = v["emb"].run(None, {"input_ids": np.array([[nxt]], dtype=np.int64)})[0]
            cur_len += 1
        u2b = {val: key for key, val in _B2U.items()}
        pieces = []
        for tid in gen:
            tok = v["id2tok"].get(tid, "")
            if tok.startswith("<SPECIAL_") and tok.endswith(">"):
                continue
            pieces.append(tok)
        raw = "".join(pieces)
        try:
            txt = bytes([u2b[ch] for ch in raw if ch in u2b]).decode("utf-8", "replace")
        except Exception:
            txt = raw.replace("Ġ", " ").replace("▁", " ")
        return re.sub(r"\s+", " ", txt).strip()

    def _align_chunk(self, sub_audio, text, offset_ms):
        dur_ms = round(len(sub_audio) * 1000 / 16000)
        units = _split_align_units(text)
        if not units:
            return []
        if self.aligner is None or self.bpe is None or dur_ms < 120:
            # Uniform fallback
            total = sum(len(u[0].strip()) for u in units) or 1
            cur = 0
            out = []
            for disp, _ in units:
                a = offset_ms + round(dur_ms * cur / total)
                cur += len(disp.strip())
                b = offset_ms + round(dur_ms * cur / total)
                out.append([a, max(a + 20, b), disp])
            return out
        feats = _whisper_log_mel(sub_audio)
        feat_len = feats.shape[2]
        n_audio = _audio_output_len(feat_len)
        ids = [AUDIO_START] + [AUDIO_PAD] * n_audio + [AUDIO_END]
        ts_positions = []
        for _, clean in units:
            u_ids = self.bpe.encode(clean)
            if not u_ids:
                u_ids = self.bpe.encode(" ")
            ids.extend(u_ids)
            ts_positions.append(len(ids))
            ids.append(TIMESTAMP_ID)
            ts_positions.append(len(ids))
            ids.append(TIMESTAMP_ID)
        input_ids = np.array([ids], dtype=np.int64)
        attn_mask = np.ones_like(input_ids, dtype=np.int64)
        feat_mask = np.ones((1, feat_len), dtype=np.int32)
        logits = self.aligner.run(
            None,
            {
                "input_ids": input_ids,
                "input_features": feats,
                "attention_mask": attn_mask,
                "feature_attention_mask": feat_mask,
            },
        )[0]
        raw_ms = [int(np.argmax(logits[0, pos])) * SLOT_MS for pos in ts_positions]
        fixed = _fix_monotonic(raw_ms, dur_ms)
        words = []
        for idx, (disp, _) in enumerate(units):
            a = offset_ms + fixed[2 * idx]
            b = offset_ms + max(fixed[2 * idx] + 20, fixed[2 * idx + 1])
            if words and a < words[-1][1]:
                a = words[-1][1]
            b = max(a + 20, min(offset_ms + dur_ms, b))
            words.append([a, b, disp])
        return words

    def transcribe(self, audio_16k, log=lambda m: None, tick=lambda: None):
        """Continuous 18s sliding window with 2s overlap (no aggressive VAD clipping) +
        ForcedAligner 0.6B word-level alignment and overlap deduplication."""
        sr = 16000
        total_samples = len(audio_16k)
        dur_ms = round(total_samples * 1000 / sr)
        if dur_ms < 150:
            return [], [], "auto"

        win_sec = 18.0
        overlap_sec = 2.0
        step_sec = win_sec - overlap_sec
        win_samp = int(win_sec * sr)
        step_samp = int(step_sec * sr)

        windows = []
        if total_samples <= win_samp:
            windows.append((0, total_samples, 0, dur_ms))
        else:
            pos = 0
            idx = 0
            while pos < total_samples:
                end = min(total_samples, pos + win_samp)
                keep_a = 0 if idx == 0 else round((pos + overlap_sec * 0.5 * sr) * 1000 / sr)
                keep_b = (
                    dur_ms
                    if end >= total_samples
                    else round((end - overlap_sec * 0.5 * sr) * 1000 / sr)
                )
                windows.append((pos, end, keep_a, keep_b))
                if end >= total_samples:
                    break
                pos += step_samp
                idx += 1

        rows = []
        all_words = []
        detected_lang = "auto"
        total_chunks = len(windows)
        for ci, (s_samp, e_samp, keep_a, keep_b) in enumerate(windows):
            tick()
            sub = audio_16k[s_samp:e_samp]
            if len(sub) < 2400:
                continue
            # Only skip pure digital silence; never clip quiet speech with aggressive VAD
            rms = float(np.sqrt(np.mean(sub**2)))
            peak = float(np.max(np.abs(sub)))
            if rms < 0.001 and peak < 0.004:
                log(f"{self.model_id} 识别 {detected_lang} · {int(100 * (ci + 1) / total_chunks)}%")
                continue
            off_ms = round(s_samp * 1000 / sr)
            if self.canary is not None:
                raw = self._decode_canary_chunk(sub)
            else:
                stream = self.rec.create_stream()
                stream.accept_waveform(sr, sub)
                self.rec.decode_stream(stream)
                raw = (getattr(stream.result, "text", "") or "").strip()
            m_lang = re.match(r"^language\s+([^<]+)<asr_text>\s*(.*)$", raw, re.S)
            if m_lang:
                if detected_lang == "auto":
                    detected_lang = m_lang.group(1).strip()
                txt = m_lang.group(2).strip()
            else:
                txt = raw
            log(f"{self.model_id} 识别 {detected_lang} · {int(100 * (ci + 1) / total_chunks)}%")
            if not txt:
                continue
            try:
                wlist = self._align_chunk(sub, txt, off_ms)
            except Exception:
                wlist = [[off_ms, off_ms + round(len(sub) * 1000 / sr), txt]]
            if not wlist:
                continue
            # Keep only words whose midpoint falls inside this window's non-overlapping ownership span
            kept = []
            for w in wlist:
                mid = (w[0] + w[1]) // 2
                if keep_a <= mid < keep_b or (ci == total_chunks - 1 and mid >= keep_a):
                    if all_words and w[0] < all_words[-1][1]:
                        w = [all_words[-1][1], max(all_words[-1][1] + 20, w[1]), w[2]]
                    kept.append(w)
            if not kept:
                continue
            if all_words and kept[0][0] - all_words[-1][1] >= 120:
                kept[0] = kept[0][:3] + ["turn"]
            all_words.extend(kept)
            # Group aligned words into subtitle rows (<=5s or <=54 chars or strong punctuation)
            buf = ""
            ra = kept[0][0]
            for j, w in enumerate(kept):
                if not buf:
                    ra = w[0]
                buf += w[2]
                if (
                    j == len(kept) - 1
                    or (w[1] - ra) >= 5000
                    or len(buf) >= 54
                    or re.search(r"[。！？.!?]$", buf.strip())
                ):
                    ra = max(ra, rows[-1][1] if rows else 0)
                    if buf.strip():
                        rows.append([ra, max(ra + 80, w[1]), buf.strip(), ""])
                    buf = ""
        return rows, all_words, detected_lang
