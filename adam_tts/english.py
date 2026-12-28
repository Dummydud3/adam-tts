import gzip
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

with np.load(Path(__file__).with_name("voice.npz")) as data:
    W = {k: a.astype("f") if a.dtype == np.float16 else a for k, a in data.items()}
with gzip.open(Path(__file__).with_name("english.json.gz")) as f:
    EN = json.load(f)
IDS = {p: i for i, p in enumerate(W["phones"])}
WORD = r"[a-z]+(?:'[a-z]+)*"


def cardinal(n):
    if n < 20:
        return EN["ones"][n]
    if n < 100:
        return EN["tens"][n // 10] + (" " + EN["ones"][n % 10] if n % 10 else "")
    for size, unit in zip((10**12, 10**9, 10**6, 1000, 100), "trillion billion million thousand hundred".split()):
        if n >= size:
            return cardinal(n // size) + " " + unit + (" " + cardinal(n % size) if n % size else "")


def number(s, ordinal=False):
    def digits(x):
        return " ".join(EN["ones"][int(c)] for c in x)
    a, _, b = s.replace(",", "").partition(".")
    value = digits(a) if len(a) > 15 or a.startswith("0") and len(a) > 1 else cardinal(int(a))
    if b:
        value += " point " + digits(b)
    if ordinal:
        stem, space, last = value.rpartition(" ")
        value = stem + space + EN["ordinals"].get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return value


def fraction(m):
    whole, n, d = m.groups()
    name = {"2": "half", "4": "quarter"}.get(d, number(d, True))
    if int(n) != 1:
        name = "halves" if d == "2" else name + "s"
    return " " + (whole + " and " if whole else "") + n + " " + name + " "


def units(m):
    name = EN["units"][m[2].lower()]
    if float(m[1]) != 1 and not name.endswith("hertz"):
        name = re.sub(r"^\w+", r"\g<0>s", name)
    return m[1] + " " + name + " "


def money(m):
    a, b = m.groups()
    cents = int(b or 0)
    return a + (" dollar " if a == "1" else " dollars ") + (f"and {cents} cent{'s' if cents != 1 else ''} " if cents else "")


def normalize(s):
    s = s.translate(str.maketrans({"½":" 1/2", "¼":" 1/4", "¾":" 3/4", "’":"'", "‘":"'", "−":"-", "—":", ", "–":", "}))
    s = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFKD", s))
    s = re.sub(r"\bE\.?M\.?M\.?I\.?'?s\b", "emmi's", s, flags=re.I)
    s = re.sub(r"\bE\.?M\.?M\.?I\.?\s+(?=(Samus|Stay|Find|If|Its|Try|That|For|Their|Any|Once|As|Use|To|Should|However|Keep|Take|Wait)\b)", "emmi. ", s)
    s = re.sub(r"\bE\.M\.M\.I\.\s+(?=(It|The|You|I|Your|They|There|Be|An|This|Move|Do|Run|Seek|We|Avoid)\b)", "emmi. ", s)
    s = re.sub(r"\bE\.?M\.?M\.?I\b\.?", lambda m: "emmi." if m[0].lower() == "emmi." else "emmi", s, flags=re.I)
    s = re.sub(r"\b(\d{1,2}(?::\d{2})?)\s*([ap])\.?m(?=[.\s,!?]|$)", lambda m: m[1] + (" ay em" if m[2].lower() == "a" else " pee em"), s, flags=re.I)
    s = re.sub(r"\bapworld(s?)\b", r"ay pee world\1", s, flags=re.I)
    s = re.sub(r"\bSR[- ]?388\b", "SR three eighty eight", s, flags=re.I)
    s = re.sub(r"(?<![\d/])(?:(\d+)\s+)?(\d{1,2})/([2-9]|10|12|16|32|64)(?![\d/])", fraction, s)
    s = re.sub(r"\b(?:[A-Za-z]\.){2,}", lambda m: m[0].replace(".", ""), s)
    s = re.sub(r"\b(" + "|".join(EN["titles"]) + r")\.", lambda m: EN["titles"][m[1].lower()], s, flags=re.I)
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*°\s*([cCfF])\b", lambda m: m[1] + " degrees " + ("Celsius" if m[2].lower() == "c" else "Fahrenheit"), s)
    s = re.sub(r"(\d+)\s*-\s*(?=\d)", r"\1 to ", s)
    s = re.sub(r"(?<!\w)-(?=\d)", "minus ", s)
    s = re.sub(r"\b(\d{1,2}):(\d\d)\b", lambda m: m[1] + " " + ("o clock" if m[2] == "00" else "oh " + m[2][1] if m[2][0] == "0" else m[2]), s)
    s = re.sub(r"\$(\d+(?:,\d{3})*)(?:\.(\d\d))?", money, s)
    s = s.translate(str.maketrans({"°":" degrees ", "±":" plus or minus ", "%":" percent ", "&":" and ", "+":" plus ", "@":" at ", "#":" number "}))
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(" + "|".join(EN["units"]) + r")\b", units, s, flags=re.I)
    s = re.sub(r"\s*[\r\n]+\s*", ". ", s)
    s = re.sub(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(st|nd|rd|th)?\b", lambda m: " " + number(m[1], m[2]) + " ", s, flags=re.I)
    s = re.sub(r"\d+", lambda m: " " + number(m[0]) + " ", s)
    return re.sub(r"\b(" + "|".join(EN["initialisms"]) + r")\b", lambda m: " ".join("ay" if c == "A" else c for c in m[0]), s).lower()


@lru_cache(4096)
def fallback(word):
    def step(side, i, h):
        prefix = "g2p." + side + "_"
        x = W[prefix + "emb"][i]
        a = W[prefix + "w_ih"] @ x + W[prefix + "b_ih"]
        b = W[prefix + "w_hh"] @ h + W[prefix + "b_hh"]
        r, z = np.split(1 / (1 + np.exp(-np.clip(a[:512] + b[:512], -80, 80))), 2)
        v = np.tanh(a[512:] + r * b[512:])
        return v + z * (h - v)

    h = np.zeros(256, "f")
    for i in [ord(c) - 94 for c in word.replace("'", "")[:80]] + [2]:
        h = step("enc", i, h)
    result, i = [], 2
    for _ in range(min(64, len(word) * 3 + 5)):
        h = step("dec", i, h)
        i = np.argmax(W["g2p.fc_w"] @ h + W["g2p.fc_b"])
        if i < 4:
            break
        result.append(W["g2p"][i])
    return " ".join(result) or "AH1"


def say(w, prev="", nxt=""):
    if w == "the" and re.match("([aeioux]|hour|honest|honor|heir)", nxt) and not re.match("(uni[^n]|unit|use|usual|euro|once|one)", nxt):
        return "DH IY0"
    if w == "to" and nxt and nxt[0] not in "aeiou":
        return "T AH0"
    if w in ("record", "records") and not prev and nxt in "my this that the your a an all our".split():
        return "R AH0 K AO1 R D" + (" Z" if w.endswith("s") else "")
    value = EN["after"].get(prev + " " + w) or EN["before"].get(w + " " + nxt) or EN["words"].get(w)
    if value:
        return value
    if w.endswith("'s"):
        base = say(w[:-2], prev, nxt) if len(w) < 512 else fallback(w[:-2])
        last = base.split()[-1]
        return base + (" IH0 Z" if last in "CH JH SH ZH S Z".split() else " S" if last in "K T P F TH".split() else " Z")
    return fallback(w)


def words(text, rules):
    overrides = {}
    for key, value in (rules or {}).items():
        key, value = key.strip().lower(), value.strip()
        raw = value.startswith("[") and value.endswith("]")
        phones = value[1:-1].upper().split() if raw else " ".join(say(w) for w in re.findall(WORD, normalize(value))).split()
        if not re.fullmatch(WORD, key) or not 1 <= len(phones) <= 50 or any(
                not re.fullmatch("[A-Z]+[012]?", p) or p.rstrip("012") not in IDS for p in phones):
            raise ValueError(f"Invalid pronunciation for {key}. Use words or [ARPAbet phones].")
        overrides[key] = phones

    tokens, marks = [], []
    for t in re.findall(WORD + r"|[,.!?:;]+", normalize(text)):
        if t[0].isalpha():
            tokens.append(t)
            marks.append(0)
        elif marks:
            marks[-1] = max(marks[-1], 3 if "..." in t else 2 if re.search("[.!?]", t) else 1)
    if not 1 <= len(tokens) <= 3000:
        raise ValueError("Enter 1 to 3,000 English words or numbers.")
    marks[-1] = max(marks[-1], 2)
    for i, (word, mark) in enumerate(zip(tokens, marks)):
        prev = tokens[i - 1] if i and not marks[i - 1] else ""
        nxt = tokens[i + 1] if not mark else ""
        yield overrides.get(word) or say(word, prev, nxt).split(), mark
