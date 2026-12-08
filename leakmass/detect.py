"""Answer-level leak detector (used to pick clean reference answers and to count leaks in sampled answers).

Rules, close to langleak-bench's "strict" rule so numbers can be set side by side:
  script  a letter of a script the language does not use (CJK in Vietnamese, Latin is handled apart)
  latin   in a non-Latin language: a lower-case Latin word of 3+ letters that the prompt did not contain
  english in other Latin-script languages (de, fr, es, hu, vi): a common English function word (fixed list)
  nonvi   in Vietnamese: a lower-case ASCII word of 3+ letters that is not a Vietnamese syllable and that the
          prompt did not contain (catches "model", "however", "data"; misses words that are also syllables,
          such as "the", "to", "an")
Code blocks, inline code, URLs and text in quotes or brackets are ignored.
"""
import re

from .scripts import NATIVE, LATIN_CLASSES, ENGLISH_WORDS, char_class, is_vi_syllable, NAMES, NEUTRAL

_IGNORE = re.compile(r"```.*?```|`[^`]*`|\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|\\[A-Za-z]+|https?://\S+|\([^)]*\)|\"[^\"]*\"|“[^”]*”|«[^»]*»|「[^」]*」", re.S)
_WORD = re.compile(r"[A-Za-z]+")


def detect(answer, lang, prompt=""):
    text = _IGNORE.sub(" ", answer)
    native = NATIVE[lang]
    found = {"script": [], "latin": [], "english": [], "nonvi": []}
    for ch in text:
        c = char_class(ch)
        if c != NEUTRAL and c not in native and c not in LATIN_CLASSES:
            found["script"].append(ch)
    seen = set(w.lower() for w in _WORD.findall(prompt))
    for m in _WORD.finditer(text):
        w = m.group(0)
        if len(w) < 3 or not w.islower() or w in seen:
            continue
        # glued to letters of another script on either side counts too: the regex stops at non-ASCII
        if not (native & LATIN_CLASSES):
            found["latin"].append(w)
        elif lang != "en" and w in ENGLISH_WORDS:
            found["english"].append(w)
        elif lang == "vi":
            before = text[m.start() - 1] if m.start() else " "
            after = text[m.end()] if m.end() < len(text) else " "
            if before.isalpha() or after.isalpha():  # part of a word with diacritics, e.g. "nghiêng"
                continue
            if not is_vi_syllable(w):
                found["nonvi"].append(w)
    found["leak"] = bool(found["script"] or found["latin"] or found["english"] or found["nonvi"])
    return found
