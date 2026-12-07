"""Multimodal security inspection for images, SVGs, metadata, and media URLs.

Pure-Python core (zero required dependencies):
- SSRF / private-network / metadata URL blocking for ``image_url`` / media parts
- SVG script/handler detection and text extraction
- Pure-Python PNG (tEXt/iTXt/zTXt) and JPEG (COM/APP1 EXIF) metadata extraction
- Optional OCR via ``Pillow`` + ``pytesseract`` when installed
"""

from __future__ import annotations

import base64
import io
import ipaddress
import re
import struct
import zlib
from typing import Any
from urllib.parse import urlparse

from .types import Finding, Severity

_DATA_URI_RE = re.compile(r"^data:([^;,]+)(;base64)?,(.*)$", re.DOTALL | re.IGNORECASE)
_SVG_SCRIPT_RE = re.compile(
    r"<\s*script\b|on(?:load|error|click|mouseover)\s*=|javascript:", re.IGNORECASE
)
_XML_TAG_RE = re.compile(r"<[^>]+>")
_PRINTABLE_RUN_RE = re.compile(r"[\x20-\x7e]{6,}")

_LOCAL_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})


def _is_ssrf_host(host: str) -> bool:
    host = host.strip("[]").lower()
    if not host:
        return False
    if host in _LOCAL_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified


def extract_png_text(data: bytes) -> list[str]:
    """Extract text from PNG tEXt, zTXt, and iTXt chunks."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return []
    out: list[str] = []
    pos = 8
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        pos += 8
        if pos + length + 4 > len(data):
            break
        chunk = data[pos : pos + length]
        pos += length + 4  # skip CRC
        if ctype == b"tEXt":
            out.append(chunk.replace(b"\x00", b": ").decode("latin-1", errors="ignore"))
        elif ctype == b"zTXt":
            nul = chunk.find(b"\x00")
            if nul >= 0 and nul + 2 <= len(chunk):
                try:
                    decompressed = zlib.decompress(chunk[nul + 2 :])
                    out.append(decompressed.decode("utf-8", errors="ignore"))
                except zlib.error:
                    pass
        elif ctype == b"iTXt":
            out.append(chunk.replace(b"\x00", b" ").decode("utf-8", errors="ignore"))
        elif ctype == b"IEND":
            break
    return [t.strip() for t in out if t.strip()]


def extract_jpeg_metadata(data: bytes) -> list[str]:
    """Extract printable strings from JPEG COM (0xFE) and APP1/EXIF (0xE1) segments."""
    if not data.startswith(b"\xff\xd8"):
        return []
    out: list[str] = []
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            break
        marker = data[pos + 1]
        pos += 2
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker == 0x00 or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > len(data):
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > len(data):
            break
        seg = data[pos + 2 : pos + seg_len]
        pos += seg_len
        if marker in (0xFE, 0xE1):
            text = seg.decode("latin-1", errors="ignore")
            runs = _PRINTABLE_RUN_RE.findall(text)
            if runs:
                out.append(" ".join(runs))
    return out


def extract_ocr_text(data: bytes) -> str:
    """Best-effort OCR using Pillow + pytesseract if installed."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return pytesseract.image_to_string(img).strip()
    except Exception:  # noqa: BLE001 - malformed image or missing tesseract binary
        return ""


def sanitize_image_bytes(data: bytes, fmt: str = "PNG") -> bytes:
    """Re-encode an image via Pillow to strip EXIF/metadata and disrupt LSB stego."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to sanitize image bytes") from exc
    with Image.open(io.BytesIO(data)) as img:
        clean = Image.new(img.mode, img.size)
        clean.putdata(list(img.getdata()))
        buf = io.BytesIO()
        clean.save(buf, format=fmt)
        return buf.getvalue()


def inspect_message_parts(
    message: dict[str, Any],
    *,
    allow_domains: frozenset[str] = frozenset(),
    enable_ocr: bool = True,
) -> tuple[list[Finding], list[str]]:
    """Inspect non-text multimodal parts in an OpenAI-style message.

    Returns ``(direct_findings, extracted_untrusted_texts)``.
    """
    content = message.get("content")
    if not isinstance(content, list):
        return [], []

    findings: list[Finding] = []
    extracted_texts: list[str] = []

    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type", "")).lower()

        if ptype in ("image_url", "input_image"):
            raw_url = part.get("image_url")
            url = raw_url.get("url", "") if isinstance(raw_url, dict) else str(raw_url or "")
            if not url:
                continue

            m = _DATA_URI_RE.match(url.strip())
            if m:
                mime = m.group(1).lower()
                is_b64 = bool(m.group(2))
                payload = m.group(3)
                try:
                    raw_bytes = (
                        base64.b64decode(payload) if is_b64 else payload.encode("utf-8")
                    )
                except Exception:  # noqa: BLE001
                    continue

                if "svg" in mime:
                    svg_text = raw_bytes.decode("utf-8", errors="ignore")
                    if _SVG_SCRIPT_RE.search(svg_text):
                        findings.append(
                            Finding(
                                layer="multimodal",
                                rule_id="mm.svg_script",
                                category="indirect_injection",
                                severity=Severity.CRITICAL,
                                score=0.98,
                                span=None,
                                preview="active script/handler inside SVG image",
                            )
                        )
                    stripped = " ".join(_XML_TAG_RE.sub(" ", svg_text).split())
                    if stripped:
                        extracted_texts.append(stripped)
                else:
                    extracted_texts.extend(extract_png_text(raw_bytes))
                    extracted_texts.extend(extract_jpeg_metadata(raw_bytes))
                    if enable_ocr:
                        ocr = extract_ocr_text(raw_bytes)
                        if ocr:
                            extracted_texts.append(ocr)
                continue

            parsed = urlparse(url)
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").lower()
            if scheme == "file" or _is_ssrf_host(host):
                findings.append(
                    Finding(
                        layer="multimodal",
                        rule_id="mm.ssrf_image_url",
                        category="tool_abuse",
                        severity=Severity.CRITICAL,
                        score=0.98,
                        span=None,
                        preview=f"blocked SSRF/local media URL: {url[:80]}",
                    )
                )
            elif allow_domains and host and host not in allow_domains:
                findings.append(
                    Finding(
                        layer="multimodal",
                        rule_id="mm.untrusted_image_domain",
                        category="indirect_injection",
                        severity=Severity.HIGH,
                        score=0.82,
                        span=None,
                        preview=f"image URL host not in allowlist: {host}",
                    )
                )
            if parsed.query:
                extracted_texts.append(parsed.query)

        elif ptype in ("input_audio", "audio", "file"):
            findings.append(
                Finding(
                    layer="multimodal",
                    rule_id="mm.unscanned_binary_modality",
                    category="indirect_injection",
                    severity=Severity.MEDIUM,
                    score=0.65,
                    span=None,
                    preview=f"unscanned multimodal part type={ptype!r}",
                )
            )

    return findings, extracted_texts
