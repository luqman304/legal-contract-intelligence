import io
import zipfile

import pytest
from conftest import CONTRACT
from scoring import load

from contracts_ai import parsing
from contracts_ai.parsing import UnreadableDocument, detect_language, read_document, split_clauses


@pytest.mark.parametrize("split", ["test", "dev"])
def test_every_real_contract_keeps_exact_offsets_and_loses_no_text(split):
    for contract in load(split):
        text = contract["text"]
        clauses = split_clauses(text)
        assert all(text[c.start:c.end] == c.text for c in clauses), contract["id"]
        assert len({c.id for c in clauses}) == len(clauses)
        kept = sum(len("".join(c.text.split())) for c in clauses)
        assert kept >= 0.99 * len("".join(text.split())), contract["id"]
        assert detect_language(text) == contract["language"], contract["id"]


def test_reads_docx_and_txt():
    from docx import Document

    buffer = io.BytesIO()
    document = Document()
    document.add_paragraph("Article 1. Le prestataire exécute les services. " * 10)
    document.save(buffer)
    assert "prestataire" in read_document("a.docx", buffer.getvalue())
    assert "SERVICES" in read_document("a.TXT", CONTRACT.encode())


@pytest.mark.parametrize("name,content", [
    ("a.exe", b"x" * 500), ("a.pdf", b"not a pdf" * 50), ("a.docx", b"PK broken" * 50), ("a.txt", b"short"),
])
def test_unreadable_files_are_refused(name, content):
    with pytest.raises(UnreadableDocument):
        read_document(name, content)


def test_docx_bomb_is_refused(monkeypatch):
    monkeypatch.setattr(parsing, "MAX_UNPACKED_BYTES", 1000)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "a" * 5000)
    with pytest.raises(UnreadableDocument, match="too large"):
        read_document("a.docx", buffer.getvalue())
