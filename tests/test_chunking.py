"""Tests for ragqa.clean and ragqa.chunking, on tiny hand-written rST documents."""

import re

from ragqa.chunking import chunk_document
from ragqa.clean import clean_inline

HEADER = """\
PEP: 9999
Title: Allow ``X | Y`` in tests
Author: A. Tester <tester@example.org>
Status: Draft

"""


def make_pep(body):
    return HEADER + body


def chunk(body, size=200, overlap=0.2, drop_sections=("Copyright",)):
    return chunk_document(make_pep(body), "pep-9999", size, overlap, list(drop_sections))


def paragraph(number):
    """A 10-word paragraph whose words are unique to it."""
    return f"Paragraph {number} " + " ".join(f"w{number}x{k}" for k in range(8))


def test_roles_and_inline_markup_are_cleaned():
    text = clean_inline(
        "See :pep:`8`, :class:`Foo` and :pep:`the rules <484#rules>`. "
        "``f(*args)`` is *very* **important**, read `the docs <https://docs.python.org>`_ [1]_."
    )
    assert text == ("See PEP 8, Foo and the rules (PEP 484). "
                    "f(*args) is very important, read the docs.")


def test_title_is_cleaned_like_prose():
    chunks = chunk("Abstract\n========\n\nShort abstract.\n")
    assert chunks[0]["title"] == "Allow X | Y in tests"
    assert chunks[0]["embed_text"].startswith("PEP 9999: Allow X | Y in tests > Abstract\n")


def test_copyright_section_is_dropped():
    # Written like PEP 517: an overline above the title, and a space before it.
    body = (
        "Abstract\n========\n\nThe real content.\n\n"
        "===========\n Copyright\n===========\n\n"
        "This document is placed in the public domain.\n"
    )
    chunks = chunk(body)
    assert [c["section"] for c in chunks] == ["Abstract"]
    assert not any("public domain" in c["text"] for c in chunks)


def test_literal_block_stays_with_its_intro():
    body = (
        "Example\n=======\n\n"
        "Some intro text. For example::\n\n"
        "    def f(*args, **kwargs):\n"
        "        pass\n\n"
        "    f(1, 2)\n\n"
        "After the code.\n"
    )
    # Intro plus code is 11 words: over the size of 10, but code is only
    # split when it is more than twice the size.
    chunks = chunk(body, size=10, overlap=0)
    with_code = [c for c in chunks if "def f(*args, **kwargs):" in c["text"]]
    assert len(with_code) == 1
    text = with_code[0]["text"]
    assert "For example:" in text and "f(1, 2)" in text
    assert "::" not in text


def test_consecutive_chunks_share_overlapping_text():
    body = "Body\n====\n\n" + "\n\n".join(paragraph(n) for n in range(8)) + "\n"
    # 10-word paragraphs, size 35: three fit in a chunk. Overlap 0.4 of 35 is
    # 14 words, so the last paragraph of each chunk opens the next one.
    chunks = chunk(body, size=35, overlap=0.4)
    assert len(chunks) >= 3
    for previous, current in zip(chunks, chunks[1:]):
        assert current["text"].split("\n\n")[0] == previous["text"].split("\n\n")[-1]


def test_chunk_ids_are_unique_and_no_chunk_is_empty():
    body = "".join(
        f"Section {s}\n=========\n\n" + "\n\n".join(paragraph(10 * s + n) for n in range(4)) + "\n\n"
        for s in range(3)
    )
    chunks = chunk(body, size=25)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"pep-9999#\d{3}", chunk_id) for chunk_id in ids)
    assert all(c["text"].strip() and c["words"] > 0 for c in chunks)
