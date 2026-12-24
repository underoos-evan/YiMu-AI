"""Offline multilingual candidate lookup. Never replace substrings in the transcript."""

import json, sys, unicodedata, re, functools
from pathlib import Path

base = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
domains = [
    "自动",
    "国际",
    "政治",
    "经济",
    "科技",
    "AI",
    "历史",
    "人物",
    "动漫",
    "游戏",
    "音乐",
    "关闭",
]
codes = {
    "简体中文": "zh-cn",
    "繁體中文": "zh-hant",
    "繁体中文": "zh-hant",
    "中文": "zh-cn",
    "汉语": "zh-cn",
    "english": "en",
    "日本語": "ja",
    "한국어": "ko",
    "français": "fr",
    "español": "es",
    "deutsch": "de",
    "русский": "ru",
    "arabic": "ar",
    "葡萄牙语": "pt",
    "português": "pt",
    "italiano": "it",
    "简体": "zh-cn",
    "繁體": "zh-hant",
    "英语": "en",
    "日语": "ja",
    "韩语": "ko",
    "西班牙语": "es",
    "法语": "fr",
    "德语": "de",
    "俄语": "ru",
    "chinese": "zh-cn",
    "zh": "zh-cn",
    "zh-hans": "zh-cn",
}
extra = {
    "Group of Seven": ["G7"],
    "5G": ["5G"],
    "Naruto": ["ナルト", "火影忍者"],
    "One Piece": ["ワンピース"],
    "Dragon Ball": ["ドラゴンボール"],
    "Demon Slayer: Kimetsu no Yaiba": ["鬼滅の刃"],
    "Ultraman Dyna": ["ダイナ"],
    "Ultraman Gaia": ["ウルトラマンガイア"],
    "United Nations": ["UN", "U.N.", "国連"],
    "World Trade Organization": ["WTO"],
    "International Monetary Fund": ["IMF"],
    "United Nations Security Council": ["UNSC"],
    "European Union": ["EU"],
    "International Atomic Energy Agency": ["IAEA"],
    "Gross domestic product": ["GDP"],
    "Gross national product": ["GNP"],
    "Consumer price index": ["CPI"],
    "Producer price index": ["PPI"],
    "Quantitative easing": ["QE"],
    "Federal Reserve": ["Fed", "FRB", "米連邦準備制度理事会"],
    "Initial public offering": ["IPO"],
    "Foreign direct investment": ["FDI"],
    "Exchange-traded fund": ["ETF"],
    "Graphics processing unit": ["GPU", "GPUs"],
    "Central processing unit": ["CPU", "CPUs"],
    "Solid-state drive": ["SSD"],
    "Artificial intelligence": ["AI", "A.I.", "IA"],
    "Large language model": ["LLM", "LLMs", "大規模言語モデル"],
    "Machine learning": ["ML"],
    "Natural language processing": ["NLP"],
    "Artificial general intelligence": ["AGI"],
    "Retrieval-augmented generation": ["RAG"],
    "Application programming interface": ["API", "APIs"],
    "World War II": ["WWII", "WW2", "二战"],
    "World War I": ["WWI", "一战"],
    "Soviet Union": ["USSR", "СССР", "苏联"],
    "Federal Bureau of Investigation": ["FBI"],
    "Central Intelligence Agency": ["CIA"],
    "Ultraman": ["ウルトラマン", "奧特曼"],
    "Ultraman Tiga": ["ウルトラマンティガ", "迪迦"],
    "League of Legends": ["LoL"],
    "Non-player character": ["NPC", "NPCs"],
    "Role-playing game": ["RPG"],
    "International Space Station": ["ISS"],
    "World Health Organization": ["WHO"],
    "North Atlantic Treaty Organization": ["NATO"],
    "NATO": ["OTAN"],
}


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def cjk(c):
    return "\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" or "\u0e00" <= c <= "\u0eff"


def word(c):
    return bool(c) and c.isalnum() and not cjk(c)


@functools.lru_cache(1)
def load():
    items = json.loads((base / "terms22.json").read_text("utf8"))
    table = {}
    for i, (domain, en, zh, q, langs) in enumerate(items):
        names = {en, zh, *langs.values(), *extra.get(en, [])}
        for name in names:
            if not 2 <= len(name) <= 80 or name.isdigit() or re.search(r"[\x00-\x1f{}<>=]", name):
                continue
            key = norm(name)
            if len(key) < 3 and not cjk(key[0]) and name not in extra.get(en, []):
                continue
            table.setdefault(key, {}).setdefault(i, set()).add(name)
    # Bucketing by the first two code points keeps lookup cheap for long videos.
    index = {}
    for key, val in table.items():
        index.setdefault(key[:2], []).append((key, val))
    for entries in index.values():
        entries.sort(key=lambda z: -len(z[0]))
    return items, index


def lookup(o, text):
    topic = o.get("domain", "自动")
    if topic == "关闭":
        return []
    items, index = load()
    target = o.get("target", "简体中文").strip().lower()
    lang = codes.get(target, target)
    src = unicodedata.normalize("NFKC", text)
    t = src.casefold()
    found = []
    i = 0
    seen = set()
    while i < len(t) - 1 and len(found) < 45:
        step = 1
        for key, ids in index.get(t[i : i + 2], []):
            if not t.startswith(key, i):
                continue
            j = i + len(key)
            if i and word(key[0]) and word(t[i - 1]) or j < len(t) and word(key[-1]) and word(t[j]):
                continue
            if key in ("ウルトラマン", "ultraman", "奥特曼", "奧特曼") and len(ids) > 1:
                ids = {next(iter(ids)): next(iter(ids.values()))}
            if len(ids) > 1 and len({items[k][2] for k in ids}) > 1 and topic == "自动":
                continue
            idx = next((k for k in ids if items[k][0] == topic), next(iter(ids)))
            if idx in seen:
                step = len(key)
                break
            d, en, zh, q, labels = items[idx]
            match = src[i:j] if len(src) == len(t) else key
            if len(key) <= 4 and key.isascii() and match not in ids[idx] and not match.isupper():
                continue
            if (
                key
                in (
                    "apple",
                    "go",
                    "your name",
                    "one piece",
                    "steam",
                    "queen",
                    "rock",
                    "fed",
                    "meta",
                    "bleach",
                    "tesla",
                    "ultra",
                    "who",
                    "un",
                    "us",
                    "it",
                    "ia",
                    "harmony",
                    "tempo",
                    "rag",
                    "python",
                    "zelda",
                    "bts",
                    "xbox",
                    "dune",
                    "bond",
                    "marvel",
                    "flash",
                    "gemini",
                )
                and topic != d
                and not match.isupper()
            ):
                continue
            translation = (
                zh
                if lang == "zh-cn"
                else labels.get(lang)
                or (labels.get("zh-tw") or labels.get("zh") if lang == "zh-hant" else None)
            )
            if lang == "en" and not translation:
                translation = en
            if not translation:
                translation = zh + "（中文参照 请转为目标语言）"
            if len(translation) > 85 or re.search(r"[\x00-\x1f{}<>=]", translation):
                continue
            seen.add(idx)
            step = len(key)
            found.append((d, match, translation))
            break
        i += step
    found.sort(key=lambda it: (it[0] != topic, -len(it[1])))
    return found


def hints(o, text):
    rows = lookup(o, text)
    domain = o.get("domain", "自动")
    result = "领域为" + domain + "。" if domain in domains[1:-1] else ""
    if rows:
        result += "开放术语库候选（仅限语境相符时，缩写和普通词必须消歧，用户指定译法优先，不补充括号解释）："
        result += (
            "；".join(
                f"{k}→{v}({d})"
                for d, k, v in rows[: 14 if (o.get("api") or {}).get("kind") == "GGUF" else 26]
            )
            + "。"
        )
    return result
