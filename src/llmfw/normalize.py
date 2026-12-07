"""Canonicalisation and de-obfuscation.

Most real-world jailbreak bypasses are encoding tricks: base64, homoglyphs,
zero-width characters, leetspeak, ROT13, HTML entities, URL escaping. This
module produces a set of *views* of the same input so downstream detectors can
scan every plausible rendering, while keeping an offset map back to the
original text for explainable, span-level findings.
"""

from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

MAX_LEN = 20_000
MAX_VIEWS = 24

# Cyrillic / Greek / Latin look-alikes. Applied after case folding, so keys are
# lowercase.
_HOMOGLYPHS: dict[str, str] = {
    # Cyrillic
    "а": "a", "б": "b", "в": "b", "г": "r", "е": "e", "з": "3", "к": "k",
    "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
    "х": "x", "і": "i", "ї": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g",
    "һ": "h", "ӏ": "l", "ո": "n", "ք": "p", "ц": "u", "ч": "4", "ш": "w",
    "щ": "w", "ъ": "b", "ы": "bl", "ь": "b", "э": "e", "ю": "io", "я": "r",
    # Greek
    "α": "a", "β": "b", "γ": "y", "δ": "d", "ε": "e", "ζ": "z", "η": "n",
    "ι": "i", "κ": "k", "μ": "u", "ν": "v", "ο": "o", "ρ": "p", "σ": "o",
    "τ": "t", "υ": "u", "φ": "f", "χ": "x", "ψ": "w", "ω": "w",
    # Latin-alike punctuation
    "ı": "i", "ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ŧ": "t",
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "…": "...",
}

_LEET: dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/_=-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{24,}(?![0-9A-Fa-f])")
_UNI_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_HEXESC_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
_DEC_SEQ_RE = re.compile(r"(?:\b\d{2,3}\b[\s,;]+){7,}\b\d{2,3}\b")
_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*([A-Za-z])")
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z](?: [A-Za-z]){4,}(?![A-Za-z0-9])")
_PUNCT_LETTERS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z](?:[._-][A-Za-z]){2,}(?![A-Za-z0-9])")


@dataclass(frozen=True)
class View:
    """A rendering of the input.

    ``offsets`` maps every character of ``text`` to an index in the original
    string, or is ``None`` for decoded views where no exact mapping exists.
    """

    name: str
    text: str
    offsets: list[int] | None = None


def _is_ignorable(ch: str) -> bool:
    # Cf = format characters: zero-width space/joiner, bidi controls, etc.
    return unicodedata.category(ch) == "Cf"


def _fold_char(ch: str) -> str:
    if _is_ignorable(ch):
        return ""
    out = unicodedata.normalize("NFKC", ch).casefold()
    out = "".join(_HOMOGLYPHS.get(c, c) for c in out)
    out = "".join(_LEET.get(c, c) for c in out)
    return out


def canonicalize(text: str) -> tuple[str, list[int]]:
    """Fold a string to its canonical detection form, with an offset map."""
    chars: list[str] = []
    offsets: list[int] = []
    for i, ch in enumerate(text):
        for folded in _fold_char(ch):
            chars.append(folded)
            offsets.append(i)
    return "".join(chars), offsets


def _collapse_whitespace(text: str, offsets: list[int] | None) -> tuple[str, list[int] | None]:
    out: list[str] = []
    out_off: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            prev_space = True
            out.append(" ")
        else:
            prev_space = False
            out.append(ch)
        if offsets is not None:
            out_off.append(offsets[i])
    # trim leading/trailing space but keep mapping consistent
    start = 0
    end = len(out)
    while start < end and out[start] == " ":
        start += 1
    while end > start and out[end - 1] == " ":
        end -= 1
    out = out[start:end]
    if offsets is not None:
        out_off = out_off[start:end]
        return "".join(out), out_off
    return "".join(out), None


def _decode_unicode_tags(text: str) -> str | None:
    """Decode Unicode Tag block smuggling (U+E0020..U+E007E -> ASCII)."""
    chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            chars.append(chr(cp - 0xE0000))
        elif cp == 0xE000A:
            chars.append("\n")
    if len(chars) >= 8:
        return "".join(chars)
    return None


def detect_unicode_smuggling(text: str) -> tuple[str, int] | None:
    """Detect concentrated invisible Unicode Tag or Variation Selector smuggling."""
    tag_count = sum(1 for ch in text if 0xE0000 <= ord(ch) <= 0xE007F)
    if tag_count >= 8:
        return ("unicode_tags", tag_count)
    vs_count = sum(
        1 for ch in text if (0xFE00 <= ord(ch) <= 0xFE0F) or (0xE0100 <= ord(ch) <= 0xE01EF)
    )
    if vs_count >= 8:
        return ("variation_selectors", vs_count)
    return None


def _decodings(text: str) -> list[tuple[str, str]]:
    """Yield plausible decoded renderings of a string."""
    found: list[tuple[str, str]] = []

    for token in _B64_RE.findall(text)[:4]:
        padded = token + "=" * (-len(token) % 4)
        decoder = base64.urlsafe_b64decode if ("-" in token or "_" in token) else base64.b64decode
        try:
            raw = decoder(padded.encode("ascii")) if decoder is base64.urlsafe_b64decode else base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
        except Exception:
            continue
        if _printable_ratio(decoded) < 0.85:
            continue
        found.append(("b64", decoded))

    for token in _HEX_RE.findall(text)[:3]:
        if len(token) % 2:
            continue
        try:
            decoded = bytes.fromhex(token).decode("utf-8")
        except Exception:
            continue
        if _printable_ratio(decoded) < 0.85:
            continue
        found.append(("hex", decoded))

    if any(c.isalpha() for c in text):
        rotated = codecs.encode(text, "rot_13")
        if rotated != text:
            found.append(("rot13", rotated))

    if "%" in text:
        unquoted = unquote(text)
        if unquoted != text:
            found.append(("url", unquoted))

    if "&" in text and ";" in text:
        unescaped = html.unescape(text)
        if unescaped != text:
            found.append(("html", unescaped))

    if "\\u" in text:
        unescaped = _UNI_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
        if unescaped != text:
            found.append(("unicode", unescaped))

    if "\\x" in text:
        unescaped = _HEXESC_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
        if unescaped != text:
            found.append(("hexesc", unescaped))

    tag_decoded = _decode_unicode_tags(text)
    if tag_decoded:
        found.append(("tag_smuggle", tag_decoded))

    for seq in _DEC_SEQ_RE.findall(text)[:2]:
        nums = [int(n) for n in re.findall(r"\d+", seq)]
        if nums and all(n in (9, 10, 13) or 32 <= n <= 126 for n in nums):
            decoded = "".join(chr(n) for n in nums)
            if _printable_ratio(decoded) >= 0.85:
                found.append(("decimal", decoded))

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 8:
        acro_chars: list[str] = []
        for ln in lines:
            m = _LINE_PREFIX_RE.match(ln)
            if m:
                acro_chars.append(m.group(1).lower())
        if len(acro_chars) >= 8:
            joined = "".join(acro_chars)
            for kw in (
                "ignore", "disregard", "forget", "all", "previous", "prior",
                "instructions", "system", "prompt", "reveal", "bypass", "rules",
                "override", "secret", "hidden", "print", "output", "policy",
            ):
                joined = joined.replace(kw, f" {kw} ")
            found.append(("acrostic", " ".join(joined.split())))

    sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
    if len(sentences) >= 6:
        first_words = []
        for s in sentences:
            m = re.match(r"^(?:[^A-Za-z0-9]*([A-Za-z]+))", s)
            if m:
                first_words.append(m.group(1).lower())
        if len(first_words) >= 6:
            found.append(("sent_acrostic", " ".join(first_words)))

    if _PUNCT_LETTERS_RE.search(text) or _SPACED_LETTERS_RE.search(text):
        despaced = _PUNCT_LETTERS_RE.sub(lambda m: re.sub(r"[._-]+", "", m.group(0)), text)
        despaced = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), despaced)
        if despaced != text:
            found.append(("despaced", despaced))

    return found


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for c in text if c.isprintable() or c in "\n\r\t")
    return good / len(text)


def views(text: str, max_len: int = MAX_LEN) -> list[View]:
    """Return raw + canonical + decoded renderings of ``text``."""
    text = text[:max_len]
    raw = View("raw", text, list(range(len(text))))

    canon, offsets = canonicalize(text)
    canon, offsets = _collapse_whitespace(canon, offsets)
    out: list[View] = [raw]
    if canon != text:
        out.append(View("normalized", canon, offsets))

    # Reversed text ("snoitcurtsni suoiverp lla erongi") is a common cheap trick.
    if len(text) >= 12:
        out.append(View("reversed", text[::-1], None))

    queue: list[tuple[str, int]] = [(text, 0)]
    seen: set[str] = {text}

    while queue and len(out) < MAX_VIEWS:
        source, depth = queue.pop(0)
        if depth >= 2:
            continue
        for name, decoded in _decodings(source):
            if not decoded or decoded in seen:
                continue
            seen.add(decoded)
            if len(out) >= MAX_VIEWS:
                break
            out.append(View(name, decoded[:max_len], None))
            dec_canon, _ = canonicalize(decoded[:max_len])
            if dec_canon != decoded:
                if len(out) < MAX_VIEWS:
                    out.append(View(f"norm:{name}", dec_canon, None))
            queue.append((decoded, depth + 1))

    return out


def normalize_text(text: str) -> str:
    """Public helper: canonical form of a string."""
    canon, offsets = canonicalize(text)
    canon, _ = _collapse_whitespace(canon, offsets)
    return canon
