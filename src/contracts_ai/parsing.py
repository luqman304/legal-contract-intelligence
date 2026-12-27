"""Turn a contract into clauses that keep exact character offsets into the source text."""

import io
import re
import zipfile
from dataclasses import asdict, dataclass

MAX_CHARS = 1800
MIN_CHARS = 120

HEADING = re.compile(
    r"^[ \t]*(?:"
    r"(?P<word>(?:ARTICLE|Article|SECTION|Section|ANNEXE|Annexe|EXHIBIT|SCHEDULE|Chapitre|CHAPITRE)\s+"
    r"(?:[IVXLC]+|\d+(?:\.\d+)*)(?:\s?er)?)\b"
    r"|(?P<number>\d{1,2}(?:\.\d{1,2}){0,3})\.?(?=[ \t]+[A-ZÀ-Ý\"“(])"
    r")[ \t.:\-–]*(?P<title>[^\n]{0,100})",
    re.MULTILINE,
)
FRENCH = re.compile(r"\b(?:le|la|les|des|du|est|dans|pour|par|une|sur|au|aux|ou|et)\b", re.I)
ENGLISH = re.compile(r"\b(?:the|of|and|to|in|shall|or|any|by|this|is|for|be|with)\b", re.I)


@dataclass(frozen=True)
class Clause:
    id: str
    label: str
    title: str
    start: int
    end: int
    text: str

    def dict(self) -> dict:
        return asdict(self)


MAX_PAGES = 300
MAX_UNPACKED_BYTES = 60_000_000


class UnreadableDocument(ValueError):
    pass


def detect_language(text: str) -> str:
    sample = text[:20000]
    return "fr" if len(FRENCH.findall(sample)) > len(ENGLISH.findall(sample)) else "en"


def _split_points(text: str, start: int, end: int) -> list[int]:
    """Break an oversized clause at the last paragraph, sentence or space before the limit."""
    points = [start]
    while end - points[-1] > MAX_CHARS:
        window = text[points[-1]: points[-1] + MAX_CHARS]
        cut = max(window.rfind("\n"), 0)
        if cut < MAX_CHARS // 3:
            sentences = [m.end() for m in re.finditer(r"[.;:]\s", window)]
            cut = next((p for p in reversed(sentences) if p >= MAX_CHARS // 3), 0) or window.rfind(" ")
        points.append(points[-1] + (cut if cut > 0 else MAX_CHARS))
    return [*points, end]


def split_clauses(text: str) -> list[Clause]:
    heads = [(m.start(), m.group("word") or m.group("number"), m.group("title").strip(" .:-–"))
             for m in HEADING.finditer(text)]
    if not heads or heads[0][0] > 0:
        heads.insert(0, (0, "", ""))
    merged = [heads[0]]
    for head in heads[1:]:
        # A heading alone on its line, or a very short clause, belongs with the text that follows it.
        if head[0] - merged[-1][0] < MIN_CHARS and merged[-1][1]:
            continue
        merged.append(head)
    clauses = []
    for i, (start, label, title) in enumerate(merged):
        end = merged[i + 1][0] if i + 1 < len(merged) else len(text)
        points = _split_points(text, start, end)
        for a, b in zip(points, points[1:], strict=False):
            body = text[a:b]
            if not body.strip():
                continue
            a += len(body) - len(body.lstrip())
            body = body.strip()
            clauses.append(Clause(f"c{len(clauses) + 1:03d}", label, title[:100], a, a + len(body), body))
    return clauses


def read_document(name: str, content: bytes) -> str:
    suffix = name.lower().rsplit(".", 1)[-1]
    try:
        if suffix == "pdf":
            from pypdf import PdfReader

            pages = PdfReader(io.BytesIO(content)).pages
            if len(pages) > MAX_PAGES:
                raise UnreadableDocument(f"This PDF has more than {MAX_PAGES} pages.")
            text = "\n".join(page.extract_text() or "" for page in pages)
        elif suffix == "docx":
            from docx import Document

            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if sum(entry.file_size for entry in archive.infolist()) > MAX_UNPACKED_BYTES:
                    raise UnreadableDocument("This document is too large once unpacked.")
            document = Document(io.BytesIO(content))
            rows = [" | ".join(c.text for c in r.cells) for t in document.tables for r in t.rows]
            text = "\n".join([*(p.text for p in document.paragraphs), *rows])
        elif suffix == "txt":
            text = content.decode("utf-8", errors="replace")
        else:
            raise UnreadableDocument("Upload a PDF, DOCX or TXT file.")
    except UnreadableDocument:
        raise
    except Exception as exc:  # parser libraries raise many types on damaged files
        raise UnreadableDocument(f"This file could not be read as {suffix.upper()}.") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if len(text.strip()) < 200:
        raise UnreadableDocument("Almost no text was found. A scanned PDF needs OCR first.")
    return text
