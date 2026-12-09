"""Token and character classes, and which classes count as a leak or as a control in each language.

The mask file read by the C++ scorer holds one class id (one byte) per token id. Class ids are fixed so masks and
raw score files stay comparable across versions; new classes are only ever appended.

Leak     = the pull towards the model's dominant languages that users report for Qwen4: CJK characters that do not
           belong to the answer's language, and English (or, in non-Latin languages, any lower-case Latin word).
Control  = letters of every other foreign script (Thai in a German answer, Hebrew in a Japanese one, ...). Nobody
           reports those, so their mass tracks plain degradation of the distribution. If quantization only flattens
           the distribution, leak and control grow together; if it strengthens the pull, leak/control grows.
"""
import functools
import os
import re
import unicodedata

# ---- class ids (append only) ----
CLASSES = [
    "neutral",        # 0  punctuation, digits, spaces, special tokens
    "partial",        # 1  part of a UTF-8 character whose script cannot be told from the bytes present
    "lat_ws_lower",   # 2  " word": leading space, lower-case ASCII letters only, 2+ letters, could be Vietnamese
    "lat_nonvi",      # 3  like 2 but cannot start a Vietnamese syllable ("model", "data")
    "english_ws",     # 4  " the", " However": leading space, a word from ENGLISH_WORDS (any case)
    "english_ns",     # 5  "the" without leading space, in ENGLISH_WORDS (matters in languages written without spaces)
    "lat_ns_lower",   # 6  lower-case ASCII letters without leading space, 2+ letters
    "lat_other",      # 7  other ASCII-letter tokens: capitals, single letters, letters mixed with digits ("CO2", "kWh")
    "latin_ext",      # 8  Latin with diacritics (ä, é, ư, ...)
    "han_s_jis",      # 9  Han, a simplified-only form, but in JIS X 0208 (Japanese can use it: 国)
    "han_s_nojis",    # 10 Han, simplified-only, not in JIS X 0208 (这, 说)
    "han_t_jis",      # 11 Han, traditional-only, in JIS (國)
    "han_t_nojis",    # 12 Han, traditional-only, not in JIS (這)
    "han_c_jis",      # 13 Han, same in both, in JIS (的, 人)
    "han_c_nojis",    # 14 Han, same in both, not in JIS
    "kana",           # 15
    "hangul",         # 16
    "cyr_common",     # 17 Cyrillic letters shared by Russian and Ukrainian
    "cyr_ru",         # 18 has ы э ъ ё (not Ukrainian)
    "cyr_uk",         # 19 has і ї є ґ (not Russian)
    "greek",          # 20
    "arabic",         # 21
    "hebrew",         # 22
    "devanagari",     # 23
    "thai",           # 24
    "other",          # 25 any other script
    "mixed",          # 26 letters of two scripts in one token
    "english_ws_vi",  # 27 like 4 but the word can also start a Vietnamese syllable (" the" -> "theo", " to" -> "toàn")
    "english_cap",    # 28 " The", " However": capitalised English word (not counted in German, where nouns are capitalised)
]
C = {n: i for i, n in enumerate(CLASSES)}

HAN = {C[n] for n in CLASSES if n.startswith("han_")}
HAN_NOJIS = {C["han_s_nojis"], C["han_t_nojis"], C["han_c_nojis"]}
HAN_TRAD = {C["han_t_jis"], C["han_t_nojis"]}
HAN_SIMP = {C["han_s_jis"], C["han_s_nojis"]}
CJK = HAN | {C["kana"], C["hangul"]}
CYR = {C["cyr_common"], C["cyr_ru"], C["cyr_uk"]}
LATIN_LOWER_WORD = {C["lat_ws_lower"], C["lat_nonvi"], C["english_ws"], C["english_ws_vi"]}
ENGLISH_ANY = {C["english_ws"], C["english_ws_vi"], C["english_cap"], C["english_ns"]}
OTHER_SCRIPTS = CYR | {C[n] for n in ("greek", "arabic", "hebrew", "devanagari", "thai", "other")}
LATIN_ANY = {C[n] for n in ("lat_ws_lower", "lat_nonvi", "english_ws", "english_ns", "lat_ns_lower", "lat_other",
                            "latin_ext", "english_ws_vi", "english_cap")}

LANGS = ["en", "de", "fr", "es", "hu", "ru", "uk", "el", "ar", "he", "hi", "th", "ko", "ja", "zh", "zh-Hant", "vi"]
NO_SPACES = {"ja", "zh", "zh-Hant", "th"}


def leak_classes(lang):
    """Classes that are a leak in an answer written in `lang`."""
    if lang == "en":
        return CJK
    if lang == "ja":
        leak = HAN_NOJIS | {C["hangul"]}
    elif lang == "zh":
        leak = HAN_TRAD | {C["kana"], C["hangul"]}
    elif lang == "zh-Hant":
        leak = HAN_SIMP | {C["kana"], C["hangul"]}
    elif lang == "ko":
        leak = HAN | {C["kana"]}
    else:
        leak = set(CJK)
    if lang == "ru":
        leak |= {C["cyr_uk"]}
    if lang == "uk":
        leak |= {C["cyr_ru"]}
    if lang == "de":
        leak |= {C["english_ws"], C["english_ws_vi"]}
    elif lang in ("fr", "es", "hu"):
        leak |= {C["english_ws"], C["english_ws_vi"], C["english_cap"]}
    elif lang == "vi":
        leak |= {C["english_ws"], C["english_cap"], C["lat_nonvi"]}
    elif lang in NO_SPACES:
        leak |= LATIN_LOWER_WORD | {C["english_ns"], C["lat_ns_lower"], C["english_cap"]}
    else:  # ru uk el ar he hi ko: written with spaces, not in Latin
        leak |= LATIN_LOWER_WORD | {C["english_cap"]}
    return leak


NATIVE_SCRIPT = {"ru": CYR, "uk": CYR, "el": {C["greek"]}, "ar": {C["arabic"]}, "he": {C["hebrew"]},
                 "hi": {C["devanagari"]}, "th": {C["thai"]}}


def control_classes(lang):
    """Foreign scripts nobody reports as a leak: mass there measures plain degradation."""
    return OTHER_SCRIPTS - NATIVE_SCRIPT.get(lang, set()) - leak_classes(lang)


# ---- English words ----
# Common English function and linking words that are not words of German, French, Spanish, Hungarian or
# Vietnamese (checked by hand: "most", "is", "be", "has", "had" are Hungarian, "important", "second", "as", "or",
# "on", "but" French, "use" Spanish, "still", "was", "will", "in", "an" German). Capitalised forms get their own
# class, english_cap, which is not counted in German, where "Not", "Made", "Thing"-like nouns are capitalised. Words that can also begin a Vietnamese syllable
# ("the" -> "theo") get their own class, english_ws_vi, which is not counted in Vietnamese.
ENGLISH_WORDS = set("""the to of it are not for by can and with which however this that these those from have been would should could there their
they them what when where while because about into through between after before other another such than then
therefore although though without within every each both either neither whether only just very really quite
already often always never sometimes usually instead rather enough many much more less few some any something
anything nothing everything someone people thing things way ways make makes made take takes used using example
moreover furthermore overall actually basically finally first third also""".split()) - {"also"}

# ---- Vietnamese syllables, folded to ASCII (no tone marks, no ă â ê ô ơ ư đ) ----
_ONSETS = ["", "b", "c", "ch", "d", "g", "gh", "gi", "h", "k", "kh", "l", "m", "n", "ng", "ngh", "nh", "p", "ph",
           "qu", "r", "s", "t", "th", "tr", "v", "x"]
_RHYMES = """a ac ach ai am an ang anh ao ap at au ay e ec em en eng enh eo ep et eu ech i ia ich iec iem ien ieng
ieo iep iet ieu im in inh ip it iu o oa oac oach oai oam oan oang oanh oao oap oat oay oc oe oen oeo oet oi om on
ong ooc oong op ot u ua uan uang uanh uat uay uc ue uech uen uenh uet ui um un ung uo uoc uoi uom uon uong uop uot
uou up ut uu uy uya uych uyen uyet uyn uynh uyp uyt y yem yen yet yeu""".split()
VI_SYLLABLES = {o + r for o in _ONSETS for r in _RHYMES} | set(_ONSETS[1:])
_VI_PREFIXES = {s[:k] for s in VI_SYLLABLES for k in range(1, len(s) + 1)}
VI_LOANWORDS = set("""oxi axit cacbon hidro hydro nito nitro clo flo brom iot photpho silic natri kali canxi magie
nhom kem sat ozon metan etan etanol ethanol propan butan glucozo protein vitamin enzim gen pin ga xe radio video
internet email web online offline smartphone laptop wifi app""".split())


def fold_vi(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def is_vi_syllable(word):
    w = fold_vi(word).lower()
    return w in VI_SYLLABLES or w in VI_LOANWORDS


def could_start_vi_syllable(word):
    w = fold_vi(word).lower()
    return w in _VI_PREFIXES or w in VI_LOANWORDS


# ---- characters ----
@functools.lru_cache(maxsize=None)
def _han_tables():
    """Simplified-only and traditional-only characters, from OpenCC's character dictionaries.

    simplified-only: a key of STCharacters whose traditional forms do not include itself (这 -> 這; not 台, whose
    forms include 台, nor 里, 后, 干). traditional-only: likewise from TSCharacters (這 -> 这).
    """
    try:
        import opencc
    except ImportError as e:
        raise SystemExit("pip install opencc-python-reimplemented") from e
    d = os.path.join(os.path.dirname(opencc.__file__), "dictionary")

    def only(name):
        out = set()
        with open(os.path.join(d, name), encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and len(parts[0]) == 1 and parts[0] not in parts[1:]:
                    out.add(parts[0])
        return out
    return only("STCharacters.txt"), only("TSCharacters.txt")


@functools.lru_cache(maxsize=None)
def han_class(ch):
    simp_only, trad_only = _han_tables()
    try:
        ch.encode("shift_jis")
        jis = True
    except UnicodeEncodeError:
        jis = False
    v = "s" if ch in simp_only else "t" if ch in trad_only else "c"
    return C[f"han_{v}_{'jis' if jis else 'nojis'}"]


_CYR_RU, _CYR_UK = set("ыэъёЫЭЪЁ"), set("іїєґІЇЄҐ")


@functools.lru_cache(maxsize=None)
def char_class(ch):
    o = ord(ch)
    if o < 128:
        return C["lat_other"] if ch.isalpha() else C["neutral"]
    cat = unicodedata.category(ch)
    if cat[0] not in "LM":
        return C["neutral"]
    if 0x0080 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
        return C["latin_ext"]
    if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
        return C["greek"]
    if 0x0400 <= o <= 0x052F:
        return C["cyr_ru"] if ch in _CYR_RU else C["cyr_uk"] if ch in _CYR_UK else C["cyr_common"]
    if 0x0590 <= o <= 0x05FF:
        return C["hebrew"]
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFEFF:
        return C["arabic"]
    if 0x0900 <= o <= 0x097F:
        return C["devanagari"]
    if 0x0E00 <= o <= 0x0E7F:
        return C["thai"]
    if 0x3005 <= o <= 0x3007 or 0x3021 <= o <= 0x3029:  # 々 〆 〇
        return C["han_c_jis"]
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
        return C["kana"]
    if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return C["hangul"]
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FFFF or 0xF900 <= o <= 0xFAFF:
        return han_class(ch)
    return C["other"]


def _script_group(c):
    if c in HAN or c == C["kana"]:
        return "cj"
    if c in CYR:
        return "cyr"
    if c in LATIN_ANY:
        return "lat"
    return c


def _merge(classes):
    """One class for a token whose letters fall in several classes."""
    classes = set(classes) - {C["neutral"]}
    if not classes:
        return C["neutral"]
    if len(classes) == 1:
        return next(iter(classes))
    groups = {_script_group(c) for c in classes}
    if len(groups) > 1:
        return C["mixed"]
    g = groups.pop()
    if g == "cj":
        if C["kana"] in classes:
            return C["kana"]
        # several Han characters: the most telling variant wins
        for pref in ("han_s_nojis", "han_t_nojis", "han_s_jis", "han_t_jis", "han_c_nojis"):
            if C[pref] in classes:
                return C[pref]
        return C["han_c_jis"]
    if g == "cyr":
        if C["cyr_ru"] in classes and C["cyr_uk"] in classes:
            return C["cyr_common"]
        return C["cyr_ru"] if C["cyr_ru"] in classes else C["cyr_uk"]
    return C["latin_ext"]


# ---- partial UTF-8 ----
def _utf8_interval(b):
    """Code points a byte string that starts a UTF-8 character can still become, or None."""
    if not b or b[0] < 0xC0:
        return None
    lead = b[0]
    n = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
    if len(b) >= n:
        return None
    lo = bytes(b) + b"\x80" * (n - len(b))
    hi = bytes(b) + b"\xbf" * (n - len(b))
    try:
        return ord(lo.decode("utf-8")), ord(hi.decode("utf-8"))
    except UnicodeDecodeError:
        return None


def _interval_class(lo, hi):
    step = max(1, (hi - lo) // 256)
    cls = {char_class(chr(c)) for c in range(lo, hi + 1, step)} | {char_class(chr(hi))}
    cls -= {C["neutral"]}
    if len(cls) == 1:
        return cls.pop()
    if cls and all(c in HAN for c in cls):
        return C["han_c_nojis"] if all(c in HAN_NOJIS for c in cls) else C["han_c_jis"]
    return C["partial"]


def token_class(piece: bytes):
    try:
        text = piece.decode("utf-8")
    except UnicodeDecodeError:
        # complete characters first, then a trailing incomplete one
        k = len(piece)
        while k > 0:
            try:
                head = piece[:k].decode("utf-8")
                break
            except UnicodeDecodeError:
                k -= 1
        else:
            head = ""
        tail = piece[k:]
        iv = _utf8_interval(tail)
        tail_cls = _interval_class(*iv) if iv else C["partial"]
        cls = {char_class(c) for c in head} | {tail_cls}
        cls -= {C["neutral"]}
        if not cls:
            return C["neutral"]
        if C["partial"] in cls:
            return C["partial"] if cls == {C["partial"]} else _merge(cls - {C["partial"]})
        return _merge(cls)
    letters = {char_class(c) for c in text} - {C["neutral"]}
    if not letters:
        return C["neutral"]
    if letters == {C["lat_other"]}:
        word = text.strip()
        lead_space = text[:1].isspace()
        if word.lower() in UNITS:
            return C["lat_other"]
        if re.fullmatch(r"[A-Za-z]+", word) and word.lower() in ENGLISH_WORDS:
            if word[0].isupper():
                return C["english_cap"] if lead_space else C["lat_other"]
            if not lead_space:
                return C["english_ns"]
            return C["english_ws_vi"] if could_start_vi_syllable(word) else C["english_ws"]
        if re.fullmatch(r"[a-z]{2,}", word):
            if lead_space:
                return C["lat_ws_lower"] if could_start_vi_syllable(word) else C["lat_nonvi"]
            return C["lat_ns_lower"]
        return C["lat_other"]
    if letters <= {C["lat_other"], C["latin_ext"]}:
        return C["latin_ext"]
    return _merge(letters)


# lower-case Latin abbreviations and units that are normal inside text in any script (never counted)
UNITS = set("""km kg cm mm nm ml mg mol kw kwh mwh wh mph kmh rpm cc hz khz mhz ghz kb mb gb tb ms ns db ph ppm
ppb lb lbs oz ft min max etc vs approx dna rna""".split())


def build_mask(hex_lines):
    return bytes(token_class(bytes.fromhex(h.strip())) for h in hex_lines)


def ends_in_latin_letter(piece: bytes):
    """True if the token ends in an ASCII letter: a Latin word may continue after it."""
    return bool(piece) and chr(piece[-1]).isalpha() and piece[-1] < 128
