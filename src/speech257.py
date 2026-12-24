"""Continuous timeline decoding for speech over music, effects and quiet dialogue."""

import re
import numpy as np

_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _speech_sample(audio, max_samples=480000):
    n = len(audio)
    if n <= max_samples:
        return audio
    try:
        from faster_whisper.vad import get_speech_timestamps, VadOptions

        regs = get_speech_timestamps(
            audio,
            VadOptions(
                threshold=0.35,
                neg_threshold=0.2,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500,
            ),
        )
        if regs:
            if len(regs) > 6:
                picks = [
                    regs[0],
                    regs[1],
                    regs[len(regs) // 2],
                    regs[len(regs) // 2 + 1],
                    regs[-2],
                    regs[-1],
                ]
            else:
                picks = regs
            chunks = [audio[r["start"] : r["end"]] for r in picks if r["end"] > r["start"]]
            if chunks:
                cat = np.concatenate(chunks)
                if len(cat) >= 48000:
                    return cat[:max_samples]
    except Exception:
        pass
    return np.concatenate(
        [audio[int((n - 160000) * p) : int((n - 160000) * p) + 160000] for p in (0.12, 0.47, 0.76)]
    )


def _disambiguate_ko_ja(job, sample):
    # Compare quick beam=1 decode on pure speech sample when ko/ja probabilities are close
    clip = sample[:240000]
    scores = {}
    for cand in ("ko", "ja"):
        segs, _ = job.model.transcribe(
            clip,
            language=cand,
            vad_filter=False,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        lps = []
        chars = 0
        kana = 0
        hangul = 0
        for s in segs:
            t = s.text.strip()
            if not t or job._hallucination(t):
                continue
            lps.append(s.avg_logprob)
            chars += len(t)
            kana += len(_KANA_RE.findall(t))
            hangul += len(re.findall(r"[\uac00-\ud7a3]", t))
        avg = sum(lps) / len(lps) if lps else -9.0
        if cand == "ko" and (hangul == 0 or kana > hangul):
            avg -= 1.5
        if cand == "ja" and chars == 0:
            avg -= 1.5
        scores[cand] = (avg, chars)
    return "ko" if scores["ko"][0] >= scores["ja"][0] - 0.08 else "ja"


def language(job, audio, requested):
    if (
        requested
        or not len(audio)
        or not hasattr(job.model, "detect_language")
        or not getattr(job.model, "is_multilingual", True)
    ):
        return requested
    sample = _speech_sample(audio, 480000)
    code, prob, allp = job.model.detect_language(audio=sample, vad_filter=False)
    pmap = dict(allp or ())
    if code == "ja" and prob < 0.88 and pmap.get("ko", 0.0) >= 0.12:
        better = _disambiguate_ko_ja(job, sample)
        if better == "ko":
            job.log(f"原声复检 · 纠正 ja({prob:.2f}) → ko({pmap.get('ko', 0):.2f})")
            code, prob = "ko", max(prob, pmap.get("ko", 0.65))
    elif code == "ko" and prob < 0.60 and pmap.get("ja", 0.0) >= 0.25:
        better = _disambiguate_ko_ja(job, sample)
        code = better
    job.log(f"原声检测 · {code} · 置信度 {prob:.2f}")
    if prob >= 0.50 and code in ("ko", "de"):
        return code
    return None


def key(w):
    return re.sub(r"\W", "", w[2]).casefold()


def stitch(left, right, cut):
    if not left or not right:
        return left + right
    # Align overlapping decodes by time and lexical anchors. Never remove a
    # repeat merely because the previous speaker uttered the same word.
    anchor = []
    for i in range(len(left) - 1, -1, -1):
        a = left[i]
        if a[1] < cut - 1700:
            break
        for j, b in enumerate(right):
            if b[0] > cut + 1700:
                break
            if abs(a[0] - b[0]) > 750 or abs(a[1] - b[1]) > 850:
                continue
            if key(a) and key(a) == key(b):
                anchor.append((abs(a[1] - cut) + abs(a[0] - b[0]) + abs(a[1] - b[1]), i, j))
    if anchor:
        _, i, j = min(anchor)
        return left[: i + 1] + right[j + 1 :]
    if left[-1][1] + 350 < right[0][0]:
        return left + right
    # Prefer a pause common to both hypotheses.
    l = [x for x in left if x[0] + x[1] < cut * 2]
    r = [x for x in right if x[0] + x[1] >= cut * 2]
    if not l and not r:
        return left if len(left) >= len(right) else right
    if not r and right[0][0] >= cut - 1600 and (not l or l[-1][1] < right[0][0] - 200):
        r = right
    if l and r and key(l[-1]) == key(r[0]) and r[0][0] < l[-1][1]:
        r = r[1:]
    return l + r


def rows_from_words(words):
    rows = []
    text = ""
    for i, w in enumerate(words):
        if not text:
            start = w[0]
        text += w[2]
        if (
            i + 1 == len(words)
            or words[i + 1][0] - w[1] >= 450
            or w[1] - start >= 5000
            or len(text) >= 54
            or re.search(r"[。！？.!?]$", text.strip())
        ):
            if text.strip():
                rows.append([start, w[1], text.strip(), ""])
            text = ""
    return rows


def drift(text):
    kana = len(_KANA_RE.findall(text))
    return kana > 0 and kana >= len(re.findall(r"[가-힣]", text))


def token(lang, text):
    return _KANA_RE.sub("", text) if lang == "ko" else text


def valley(audio, lo, hi):
    # 160 ms RMS at 20 ms intervals. A smaller window is safe near EOF.
    lo = max(0, lo)
    hi = min(len(audio) // 16, hi)
    powers = np.square(audio[lo * 16 : hi * 16])
    n = len(powers) // 320
    if n < 9:
        return (lo + hi) // 2
    energy = powers[: n * 320].reshape(-1, 320).mean(1)
    smoothed = np.convolve(energy, np.ones(8) / 8, "valid")
    center = (len(smoothed) - 1) / 2
    best = np.argmin(smoothed + np.abs(np.arange(len(smoothed)) - center) * 1e-10)
    return int(lo + 80 + best * 20)


def quiet_edges(audio, words):
    for w in words:
        a, b = w[:2]
        if b - a < 1800:
            continue
        clip = audio[a * 16 : b * 16]
        levels = np.max(np.abs(clip[: len(clip) // 320 * 320].reshape(-1, 320)), axis=1)
        active = np.flatnonzero(levels > min(0.002, np.max(levels) * 0.015))
        if len(active) < 6:
            continue
        if active[0] >= 30:
            w[0] = int(a + active[0] * 20 - 100)
        if len(levels) - active[-1] > 30:
            w[1] = int(a + active[-1] * 20 + 120)


def revisit(job, audio, lang, beam, words, issues):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from vocal_sep import vocals

    end = len(audio) // 16
    auto = getattr(job, "vocal_mode", "").startswith("自动")
    if auto and not job.o.get("quality", "").startswith("快速") and job.o.get("gapRecover", True):
        regions = get_speech_timestamps(
            audio, VadOptions(threshold=0.35, min_speech_duration_ms=300, speech_pad_ms=0)
        )
        for a, b in zip([0] + [w[1] for w in words], [w[0] for w in words] + [end]):
            if b - a < 950:
                continue
            # Sustained loud music can suppress Silero detections entirely.
            # Require sustained energy, then require speech again on the isolated stem.
            if b - a >= 5000:
                sample = audio[a * 16 : (a + (b - a) // 500 * 500) * 16].reshape(-1, 8000)
                levels = np.mean(sample * sample, axis=1)
                if np.percentile(levels, 20) > 0.075**2:
                    issues.append((a, b, "gap", -2))
                    continue
            for reg in regions:
                x = max(a, reg["start"] // 16)
                y = min(b, reg["end"] // 16)
                if y - x >= 650:
                    issues.append((x, y, "gap", -2))
    # Keep the fixed primary timeline as an anchor. Recut only uncertain areas.
    groups = []
    for x, y, kind, score in sorted(issues):
        if y <= x:
            continue
        if groups and x < groups[-1][1] - 300 and y <= groups[-1][1]:
            groups[-1][2].append((x, y, kind, score))
            continue
        a = valley(audio, x - 3100, x - 500) if x > 3100 else 0
        b = valley(audio, a + 16000, a + 24000) if end > a + 24000 else end
        groups.append((a, b, [(x, min(b, y), kind, score)]))
        while b < y:
            a = b
            b = valley(audio, a + 16000, a + 24000) if end > a + 24000 else end
            groups.append((a, b, [(a, min(b, y), kind, score)]))
    if groups:
        job.log("局部复听 · %d 窗" % len(groups))
    for a, b, targets in groups:
        job.tick()
        clip = audio[a * 16 : b * 16]
        if auto:
            clip = vocals(job, clip)
        segs, _ = job.model.transcribe(
            clip,
            language=lang,
            beam_size=beam,
            temperature=(0.0, 0.2, 0.4),
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
            repetition_penalty=1.06,
            no_repeat_ngram_size=5,
            log_prob_threshold=-0.85,
            compression_ratio_threshold=2.2,
        )
        candidates = []
        for seg in segs:
            job.tick()
            if (
                job._hallucination(seg.text)
                or seg.avg_logprob < -0.75
                or seg.compression_ratio > 2.2
                or seg.no_speech_prob > 0.55
                or (lang == "ko" and drift(seg.text))
            ):
                continue
            for w in seg.words or ():
                val = token(lang, w.word)
                u = a + round(w.start * 1000)
                v = min(b, a + round(w.end * 1000))
                if val.strip() and 0 < v - u < 2200:
                    candidates.append([u, v, val, seg.avg_logprob, w.probability])
        for x, y, kind, score in targets:
            new = [w for w in candidates if 2 * x <= w[0] + w[1] < 2 * y and w[3] > score + 0.10]
            if not new or sum(w[4] for w in new) / len(new) < 0.70:
                continue
            if kind != "drift" and len(new) < 2:
                continue
            i = next((i for i, w in enumerate(words) if w[1] > x), len(words))
            j = i
            while j < len(words) and words[j][0] < y:
                j += 1
            old = words[i:j]
            if old:
                # Never sacrifice a primary phrase for unrelated text unless UVR vocal stem is substantially more confident.
                if kind != "weak":
                    continue
                keys = iter(map(key, new))
                is_superset = len(new) > len(old) and all(key(w) in keys for w in old)
                mean_lp = sum(w[3] for w in new) / len(new)
                mean_prob = sum(w[4] for w in new) / len(new)
                strong_fix = (
                    auto
                    and mean_lp > score + 0.22
                    and mean_prob >= 0.78
                    and len(new) >= max(2, int(len(old) * 0.85))
                )
                if not (is_superset or strong_fix):
                    continue
            if i and key(words[i - 1]) == key(new[0]):
                continue
            if j < len(words) and key(words[j]) == key(new[-1]):
                continue
            part = [[max(x, u), min(y, v), t] for u, v, t, *_ in new]
            if old and len(old[0]) > 3:
                part[0].extend(old[0][3:])
            words[i:j] = part
            job.log("局部复听补入 %d 个词片段" % (len(part) - len(old)))
    return words


def continuous(job, audio, lang, beam):
    end = len(audio) // 16
    out = []
    issues = []
    weak_tail = None
    job.log("连续原声识别 · " + lang)
    for cut in range(0, end, 20000):
        job.tick()
        start = max(0, cut - 1500)
        if out and out[-1][1] < cut - 700 and lang == "ko":
            start = cut
        stop = min(end, cut + 21500)
        clip = audio[start * 16 : stop * 16]
        if not len(clip) or np.max(np.abs(clip)) < 0.0001:
            continue
        segments, _ = job.model.transcribe(
            clip,
            language=lang,
            vad_filter=False,
            beam_size=beam,
            temperature=0.0,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=None,
            repetition_penalty=1.06,
            no_repeat_ngram_size=5,
        )
        window = []
        weak = None

        for seg in segments:
            job.tick()
            txt = seg.text.strip()
            if lang == "ko" and drift(txt):
                issues.append(
                    (
                        start + round(seg.start * 1000),
                        min(stop, start + round(seg.end * 1000)),
                        "drift",
                        -2,
                    )
                )
                continue
            if seg.avg_logprob < -0.68 or seg.compression_ratio > 2.2:
                issues.append(
                    (
                        start + round(seg.start * 1000),
                        min(stop, start + round(seg.end * 1000)),
                        "weak",
                        seg.avg_logprob,
                    )
                )
            if (
                not txt
                or seg.avg_logprob < -1.45
                or (seg.no_speech_prob > 0.8 and seg.avg_logprob < -0.45)
                or job._hallucination(txt)
            ):
                continue
            # Short closing credits and music often trigger stock closing lines.
            if seg.no_speech_prob > 0.55 and re.fullmatch(
                r"(vielen dank|danke fürs zuschauen|감사합니다)[.! ]*", txt, re.I
            ):
                continue
            for k, w in enumerate(seg.words or [seg]):
                val = token(lang, getattr(w, "word", seg.text))
                if not val.strip() or (lang == "ko" and _KANA_RE.search(val)):
                    continue
                a = start + round(w.start * 1000)
                b = min(stop, start + round(w.end * 1000))
                window.append(
                    [
                        a,
                        b,
                        val,
                        *(["turn"] if not k and window and a - window[-1][1] >= 100 else []),
                    ]
                )
            if seg.words and len(seg.words) == 1 and seg.words[0].probability < 0.6 and window:
                weak = window[-1]
        # A weak isolated end prediction can anticipate the next line across
        # a long music bed. Keep real adjacent repetitions and strong answers.
        if (
            out
            and window
            and out[-1] is weak_tail
            and len(out) > 1
            and out[-1][0] - out[-2][1] > 2000
            and window[0][0] - out[-1][1] > 7000
            and key(out[-1]) == key(window[0])
        ):
            out.pop()
        weak_tail = weak
        out = stitch(out, window, cut)
        job.log("识别 %s · %.0f%%" % (lang, min(100, 90 * (cut + 20000) / end)))
    if (
        end >= 950
        and not job.o.get("quality", "").startswith("快速")
        and job.o.get("gapRecover", True)
    ):
        out = fill(job, audio, lang, beam, out)
    fast = job.o.get("quality", "").startswith("快速")
    if not fast and job.o.get("whisper") == "large-v3":
        quiet_edges(audio, out)
        out = revisit(job, audio, lang, beam, out, issues)
    elif issues:
        out = revisit(job, audio, lang, beam, out, [x for x in issues if x[2] == "drift"])
    job.tick()
    clean = []
    for w in out:
        prev = clean[-1][1] if clean else 0
        if clean and len(w) == 3 and w[0] - prev >= 400:
            w.append("turn")
        w[0] = max(prev, w[0])
        w[1] = max(w[0] + 1, w[1])
        clean.append(w)
    job.log("识别 " + lang + " · 100%")
    # Keep zero-duration tokens at the end inside the actual media.
    if clean and clean[-1][1] > end:
        limit = end
        for w in reversed(clean):
            w[1] = min(w[1], limit)
            w[0] = min(w[0], w[1] - 1)
            limit = w[0]
            if w[0] < 0:
                raise ValueError("音频过短，无法对齐识别结果")
    job.words = clean
    return rows_from_words(clean)


def fill(job, audio, lang, beam, words):
    from faster_whisper.vad import get_speech_timestamps, VadOptions

    # Use VAD as independent evidence for missed speech, never to discard primary audio.
    opt = VadOptions(
        threshold=0.25,
        neg_threshold=0.15,
        min_speech_duration_ms=100,
        max_speech_duration_s=15,
        min_silence_duration_ms=700,
        speech_pad_ms=400,
    )
    regions = get_speech_timestamps(audio, opt)
    gaps = []
    pos = 0
    for i in range(len(words) + 1):
        a = words[i][0] if i < len(words) else len(audio) // 16
        if a - pos >= 950:
            gaps.append((pos, a, i))
        if i < len(words):
            pos = words[i][1]
    if not any(
        min(b, ch["end"] // 16) - max(a, ch["start"] // 16) > 650
        for a, b, _ in gaps
        for ch in regions
    ):
        return words
    job.tick()
    job.log("复听未覆盖的人声")
    segments, _ = job.model.transcribe(
        audio,
        language=lang,
        beam_size=beam,
        temperature=0.0,
        no_speech_threshold=0.75,
        log_prob_threshold=-1.2,
        vad_filter=True,
        vad_parameters=opt,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    extra = []
    for s in segments:
        job.tick()
        if job._hallucination(s.text) or s.avg_logprob < -1.25 or (lang == "ko" and drift(s.text)):
            continue
        for w in s.words or ():
            start = round(w.start * 1000)
            end = round(w.end * 1000)
            if end > start and end - start < 2300 and token(lang, w.word).strip():
                extra.append([start, end, token(lang, w.word)])
    add = 0
    for a, b, i in reversed(gaps):
        # A stretched timestamp can mask missing words even after the gap.
        # Re-align to a matching phrase in both decodes before filling it.
        if b - a > 3000 and i + 2 < len(words):
            for k in range(i, min(i + 5, len(words) - 2)):
                if words[k][1] - words[k][0] < 1800:
                    continue
                phrase = [key(w) for w in words[k : k + 3]]
                match = next(
                    (
                        j
                        for j in range(len(extra) - 2)
                        if abs(extra[j][1] - words[k][1]) < 350
                        and [key(w) for w in extra[j : j + 3]] == phrase
                    ),
                    None,
                )
                if match is None:
                    continue
                prefix = [w for w in extra[:match] if a <= w[0] and w[1] <= extra[match][0]]
                expected = [key(w) for w in words[i:k]]
                if len(prefix) > len(expected) + 2 and (
                    not expected or [key(w) for w in prefix[-len(expected) :]] == expected
                ):
                    b = extra[match][0]
                    words[i : k + 1] = [extra[match].copy()]
                    break
        new = [
            [max(a, x), min(b, y), t]
            for x, y, t in extra
            if 2 * a <= x + y < 2 * b and min(b, y) - max(a, x) >= (y - x) * 0.55
        ]
        if new and i and key(new[0]) == key(words[i - 1]) and new[0][0] - a < 300:
            new.pop(0)
        if new and i < len(words) and key(new[-1]) == key(words[i]) and b - new[-1][1] < 300:
            new.pop()
        # Do not insert isolated fragments from an adjacent sentence.
        if len(new) == 1:
            v = new[0]
            if not re.search(r"[!?。！？]$", v[2].strip()) or v[1] - v[0] < 220:
                continue
        if new:
            words[i:i] = new
            add += len(new)
    if add:
        job.log(f"复听补入 {add} 个词片段")
    return words
