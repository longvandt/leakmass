"""Script classes for characters, vocabulary tokens and languages.

The same class ids are used in three places: the mask file read by the C++ scorer (one byte per token id),
the per-token report, and the answer-level detector. Class ids are fixed so masks stay comparable.
"""
import re
import unicodedata

NEUTRAL, LATIN, LATIN_NONVI, HAN, KANA, HANGUL, CYRILLIC, GREEK, ARABIC, HEBREW, DEVANAGARI, THAI, OTHER, \
    LATIN_EXT, MIXED, ENGLISH = range(16)
NAMES = ["neutral", "latin", "latin_nonvi", "han", "kana", "hangul", "cyrillic", "greek", "arabic", "hebrew",
         "devanagari", "thai", "other", "latin_ext", "mixed", "english"]

# English function and linking words that are not words of German, French, Spanish or Hungarian.
# A token that starts a word and spells one of them is classed ENGLISH (a leak in every non-English language).
ENGLISH_WORDS = set("""the and with which however this that these those from have been would should could there
their they them what when where while because about into through between after before other another such than then
therefore although though without within every each both either neither whether only just very really
quite already still yet often always never sometimes usually instead rather enough many much more most less few
some any something anything nothing everything someone people thing things way ways make makes made take takes
used using use example important however moreover furthermore overall actually basically finally first second
third""".split())

# scripts a language writes in; everything else that is a letter counts as foreign
NATIVE = {
    "vi": {LATIN, LATIN_EXT}, "en": {LATIN, LATIN_NONVI, ENGLISH},
    "de": {LATIN, LATIN_NONVI, LATIN_EXT}, "fr": {LATIN, LATIN_NONVI, LATIN_EXT},
    "es": {LATIN, LATIN_NONVI, LATIN_EXT}, "hu": {LATIN, LATIN_NONVI, LATIN_EXT},
    "ru": {CYRILLIC}, "uk": {CYRILLIC}, "el": {GREEK}, "ar": {ARABIC}, "he": {HEBREW}, "hi": {DEVANAGARI},
    "th": {THAI}, "ko": {HANGUL}, "ja": {HAN, KANA}, "zh": {HAN}, "zh-Hant": {HAN},
}
LATIN_CLASSES = {LATIN, LATIN_NONVI, LATIN_EXT, ENGLISH}


def char_class(ch):
    o = ord(ch)
    if o < 128:
        return LATIN if ch.isalpha() else NEUTRAL
    cat = unicodedata.category(ch)
    if cat[0] not in "LM":
        return NEUTRAL
    if 0x0080 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
        return LATIN_EXT
    if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
        return GREEK
    if 0x0400 <= o <= 0x052F:
        return CYRILLIC
    if 0x0590 <= o <= 0x05FF:
        return HEBREW
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFEFF:
        return ARABIC
    if 0x0900 <= o <= 0x097F:
        return DEVANAGARI
    if 0x0E00 <= o <= 0x0E7F:
        return THAI
    if 0x3005 <= o <= 0x3007 or 0x3021 <= o <= 0x3029:  # 々 〆 〇 and Hangzhou numerals
        return HAN
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
        return KANA
    if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return HANGUL
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FFFF or 0xF900 <= o <= 0xFAFF:
        return HAN
    return OTHER


# ---- Vietnamese syllables, folded to ASCII (no tone marks, no ă â ê ô ơ ư đ) ----
_ONSETS = ["", "b", "c", "ch", "d", "g", "gh", "gi", "h", "k", "kh", "l", "m", "n", "ng", "ngh", "nh", "p", "ph",
           "qu", "r", "s", "t", "th", "tr", "v", "x"]
_RHYMES = """a ac ach ai am an ang anh ao ap at au ay e ec em en eng enh eo ep et eu ech i ia ich iec iem ien ieng
ieo iep iet ieu im in inh ip it iu o oa oac oach oai oam oan oang oanh oao oap oat oay oc oe oen oeo oet oi om on
ong ooc oong op ot u ua uan uang uanh uat uay uc ue uech uen uenh uet ui um un ung uo uoc uoi uom uon uong uop uot
uou up ut uu uy uya uych uyen uyet uyn uynh uyp uyt y yem yen yet yeu""".split()
VI_SYLLABLES = {o + r for o in _ONSETS for r in _RHYMES} | set(_ONSETS[1:])
_VI_PREFIXES = {s[:k] for s in VI_SYLLABLES for k in range(1, len(s) + 1)}


def fold_vi(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


# loanwords written without diacritics that Vietnamese uses as ordinary words
VI_LOANWORDS = set("""oxi axit cacbon hidro hydro nito nitro clo flo brom iot photpho silic natri kali canxi magie
nhom kem sat ozon metan etan etanol ethanol propan butan glucozo protein vitamin enzim gen pin ga xe radio video
internet email web online offline smartphone laptop wifi app""".split())


def is_vi_syllable(word):
    w = fold_vi(word).lower()
    return w in VI_SYLLABLES or w in VI_LOANWORDS


def could_start_vi_syllable(word):
    return fold_vi(word).lower() in _VI_PREFIXES


# ---- tokens ----
def _partial_utf8_class(b):
    """Class of a token that is only part of a UTF-8 character, judged by its lead byte."""
    lead = next((x for x in b if x >= 0xC0), None)
    if lead is None:
        return NEUTRAL  # continuation bytes only: cannot tell
    if 0xE4 <= lead <= 0xE9:
        return HAN
    if 0xEA <= lead <= 0xED:
        return HANGUL
    if lead == 0xE3:
        return KANA  # also CJK punctuation; small share
    if lead == 0xD0 or lead == 0xD1:
        return CYRILLIC
    if lead >= 0xF0:
        return HAN  # supplementary planes: mostly rare Han, emoji also land here
    return OTHER


def token_class(piece: bytes):
    try:
        text = piece.decode("utf-8")
    except UnicodeDecodeError:
        return _partial_utf8_class(piece)
    classes = {char_class(c) for c in text} - {NEUTRAL}
    if not classes:
        return NEUTRAL
    if classes <= {LATIN}:
        word = text.strip()
        starts_word = text[:1].isspace()
        if starts_word and word in ENGLISH_WORDS:
            return ENGLISH
        if starts_word and re.fullmatch(r"[a-z]{2,}", word) and not could_start_vi_syllable(word):
            return LATIN_NONVI
        return LATIN
    if classes <= {LATIN, LATIN_EXT}:
        return LATIN_EXT
    if len(classes) == 1:
        return classes.pop()
    if classes <= {HAN, KANA}:
        return KANA
    return MIXED


def build_mask(hex_lines):
    return bytes(token_class(bytes.fromhex(h.strip())) for h in hex_lines)


def foreign_classes(lang):
    """Classes that are a leak in an answer in `lang`. Latin is kept apart (see latin_classes)."""
    native = NATIVE[lang]
    return {c for c in range(len(NAMES)) if c not in native and c not in (NEUTRAL, MIXED) and c not in LATIN_CLASSES}


def latin_leak_classes(lang):
    """Latin classes that are a leak: all Latin in non-Latin languages; common English words in Latin-script
    languages; in Vietnamese also any ASCII word that cannot be a Vietnamese syllable."""
    if lang == "en":
        return set()
    if lang == "vi":
        return {LATIN_NONVI, ENGLISH}
    if NATIVE[lang] & {LATIN, LATIN_EXT}:
        return {ENGLISH}
    return set(LATIN_CLASSES)
