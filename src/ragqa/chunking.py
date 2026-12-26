"""Split a PEP into overlapping passages ("chunks") that keep their section title.

Pipeline for one PEP:
    clean_rst -> split_sections -> drop unwanted sections -> split_blocks
    -> attach_literals -> split_large -> pack -> one dict per chunk
"""

import re

from ragqa.clean import ADORNMENT_CHARS, clean_inline, clean_rst, indent_of, split_header, text_indent

# A heading is a title line with an underline of one repeated character,
# and optionally an overline of the same character (PEP 517 does this).
# Only an overlined title may start with spaces (" Abstract" in PEP 517).
HEADING = re.compile(
    rf"^(?:(?P<over>{ADORNMENT_CHARS})(?P=over){{2,}}[ \t]*\n)?"
    r"(?P<title>(?(over)[ \t]*)\S[^\n]*)\n"
    rf"(?P<under>{ADORNMENT_CHARS})(?P=under){{2,}}[ \t]*$",
    re.MULTILINE,
)


def count_words(text):
    return len(text.split())


def split_sections(text):
    """Return [(path, body), ...]: path is the list of titles, outermost first.

    rST has no fixed meaning for each underline character: the first style
    seen is level 1, the next new style is level 2, and so on.
    """
    sections = []
    styles = []  # (underline char, has overline) in order of first use
    path = []
    start = 0
    for match in HEADING.finditer(text):
        sections.append((path, text[start:match.start()]))
        style = (match["under"], match["over"] is not None)
        if style not in styles:
            styles.append(style)
        path = path[:styles.index(style)] + [match["title"].strip()]
        start = match.end()
    sections.append((path, text[start:]))
    return [(path, body) for path, body in sections if body.strip()]


def is_dropped(path, drop_sections):
    """True if this section, or a section it sits inside, is named in drop_sections."""
    names = {name.casefold() for name in drop_sections}
    return any(title.casefold() in names for title in path)


def split_blocks(body):
    """Split a section body into blocks on blank lines, keeping indentation."""
    blocks, current = [], []
    for line in body.split("\n"):
        if line.strip():
            current.append(line.rstrip())
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def resolve_literal_marker(block):
    """Write the '::' that introduces a literal block the way rST shows it.

    "text::" -> "text:", "text ::" -> "text", and a "::" line on its own goes.
    """
    head, _, last = block.rpartition("\n")
    last = last.rstrip()
    if last.strip() == "::":
        last = ""
    elif last[-3:-2].isspace():
        last = last[:-2].rstrip()
    else:
        last = last[:-1]
    return "\n".join(part for part in (head, last) if part)


def attach_literals(blocks):
    """Join each paragraph ending in '::' with the indented block(s) after it.

    A literal block can contain blank lines, so it may arrive as several
    blocks: all of those indented deeper than the text of the introducing
    line belong to it. Returns [(text, is_code), ...].
    """
    result = []
    i = 0
    while i < len(blocks):
        last_line = blocks[i].rsplit("\n", 1)[-1]
        if not last_line.endswith("::"):
            result.append((blocks[i], False))
            i += 1
            continue
        j = i + 1
        while j < len(blocks) and indent_of(blocks[j]) > text_indent(last_line):
            j += 1
        parts = [resolve_literal_marker(blocks[i])] + blocks[i + 1:j]
        result.append(("\n\n".join(part for part in parts if part), j > i + 1))
        i = j
    return result


def split_by_words(text, size, overlap_words):
    """Cut text into pieces of at most size words; each repeats the last overlap_words of the one before.

    Pieces are evened out (no tiny last piece), and each is cut from the
    original text, so line breaks and indentation inside a piece are kept.
    """
    spans = [match.span() for match in re.finditer(r"\S+", text)]
    total = len(spans)
    pieces_needed = -(-(total - overlap_words) // (size - overlap_words))  # ceiling division
    stride = (total - overlap_words) / pieces_needed
    pieces = []
    for number in range(pieces_needed):
        first = round(number * stride)
        last = round((number + 1) * stride) + overlap_words - 1
        pieces.append(text[spans[first][0]:spans[last][1]])
    return pieces


def split_large(text, is_code, size, overlap_words):
    """Return [text] unless one block alone is too big; code may be up to twice the size."""
    limit = 2 * size if is_code else size
    if count_words(text) <= limit:
        return [text]
    return split_by_words(text, size, overlap_words)


def overlap_tail(blocks, overlap_words):
    """The last blocks of a chunk whose words add up to no more than overlap_words."""
    tail, total = [], 0
    for block in reversed(blocks):
        total += count_words(block)
        if total > overlap_words:
            break
        tail.insert(0, block)
    return tail


def pack(blocks, size, overlap_words):
    """Group blocks greedily into chunks of up to size words.

    Each new chunk starts with the tail of the previous one (see overlap_tail),
    unless that tail would push it over the size. Returns a list of chunks,
    each a list of blocks.
    """
    chunks, current = [], []
    for block in blocks:
        if current and count_words("\n".join(current + [block])) > size:
            chunks.append(current)
            current = overlap_tail(current, overlap_words)
            if count_words("\n".join(current + [block])) > size:
                current = []
        current.append(block)
    if current:
        chunks.append(current)
    return chunks


def chunk_document(rst_text, doc_id, size, overlap, drop_sections):
    """Return the chunks of one PEP as a list of dicts, in reading order."""
    header, _ = split_header(rst_text)
    title = clean_inline(header.get("Title", ""))
    number = int(header.get("PEP", doc_id.split("-")[-1]))
    overlap_words = round(size * overlap)

    chunks = []
    for path, body in split_sections(clean_rst(rst_text)):
        if is_dropped(path, drop_sections):
            continue
        section = " > ".join(path)
        location = f"PEP {number}: {title}" + (f" > {section}" if section else "")
        pieces = []
        for text, is_code in attach_literals(split_blocks(body)):
            pieces.extend(split_large(text, is_code, size, overlap_words))
        for group in pack(pieces, size, overlap_words):
            text = "\n\n".join(group)
            chunks.append({
                "chunk_id": f"{doc_id}#{len(chunks):03d}",
                "doc_id": doc_id,
                "title": title,
                "section": section,
                "text": text,
                "words": count_words(text),
                "embed_text": location + "\n" + text,
            })
    return chunks
