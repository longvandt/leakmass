"""Answer-level leak detector, built on the same classes as the vocabulary mask (scripts.py), so a counted leak
in sampled text and leak mass in teacher-forced scoring mean the same thing.

A character is a leak if its class is in scripts.leak_classes(lang) (CJK in German, simplified Han in a
Traditional Chinese answer, non-JIS Han in Japanese, Ukrainian letters in Russian, ...). A Latin word is a leak if
the class its token would get, " word" when it follows a space and "word" otherwise, is a leak class, unless:
the word is glued to letters of the answer's own script in a Latin-script language (part of "nghiêng"), the word
appears in the prompt, or it sits in code, a URL, LaTeX, quotes or brackets. Words with digits ("CO2"), units
("km", "rpm") and capitalised words other than English function words ("Wi-Fi", brand names) are never counted.
"""
import re

from .scripts import C, CLASSES, LATIN_ANY, char_class, leak_classes, token_class

_IGNORE = re.compile(r"```.*?```|`[^`]*`|\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|\\[A-Za-z]+|https?://\S+"
                     r"|\([^)]*\)|\"[^\"]*\"|“[^”]*”|«[^»]*»|「[^」]*」|『[^』]*』", re.S)
_WORD = re.compile(r"[A-Za-z]+")
_LATIN_SCRIPT_LANGS = {"en", "de", "fr", "es", "hu", "vi"}


def detect(answer, lang, prompt=""):
    text = _IGNORE.sub(" ", answer)
    leak = leak_classes(lang)
    found = []
    for ch in text:
        c = char_class(ch)
        if c in leak and c not in LATIN_ANY:
            found.append((CLASSES[c], ch))
    seen = {w.lower() for w in _WORD.findall(prompt)}
    for m in _WORD.finditer(text):
        w = m.group(0)
        if w.lower() in seen:
            continue
        before = text[m.start() - 1] if m.start() else " "
        after = text[m.end()] if m.end() < len(text) else " "
        glued = before.isalpha() or after.isalpha() or before.isdigit() or after.isdigit()
        if glued and lang in _LATIN_SCRIPT_LANGS:
            continue
        if after.isdigit() or before.isdigit():
            continue
        piece = (" " if before.isspace() or m.start() == 0 else "") + w
        c = token_class(piece.encode())
        if c in leak:
            found.append((CLASSES[c], w))
    kinds = sorted({k for k, _ in found})
    return {"leak": bool(found), "kinds": kinds, "items": [x for _, x in found][:20]}


def broken(answer, lang, max_foreign=0.2, min_chars=10):
    """An answer that cannot serve as reference text: empty, looping, or mostly not in the asked language.

    A leak is a few foreign tokens in an answer that is otherwise in the right language; an answer that has
    switched language or degenerated (as 2-bit quants of small models do) is not a leak, it is broken, and the
    teacher-forced scores on it would measure the broken context, not the model's pull. Returns a reason or "".
    """
    from .scripts import NATIVE_SCRIPT, LATIN_ANY, CJK, HAN, C as _C
    text = _IGNORE.sub(" ", answer)
    letters = [char_class(ch) for ch in text if ch.isalpha()]
    if len(letters) < min_chars:
        return "empty"
    if lang in ("ja",):
        native = HAN | {_C["kana"]}
    elif lang in ("zh", "zh-Hant"):
        native = HAN
    elif lang == "ko":
        native = {_C["hangul"]}
    elif lang in NATIVE_SCRIPT:
        native = NATIVE_SCRIPT[lang]
    else:
        native = LATIN_ANY
    foreign = sum(c not in native and not (c in LATIN_ANY and lang not in ("en", "de", "fr", "es", "hu", "vi"))
                  for c in letters) / len(letters)
    if foreign > max_foreign:
        return f"foreign {foreign:.0%}"
    if lang not in ("en", "de", "fr", "es", "hu", "vi"):
        latin = sum(c in LATIN_ANY for c in letters) / len(letters)
        if latin > 0.5:
            return f"latin {latin:.0%}"
    words = re.findall(r"\w+", answer)
    if len(words) >= 60:
        grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        if len(set(grams)) / len(grams) < 0.5:
            return "loop"
    return ""
