"""Turn a PEP written in reStructuredText (rST) into plain text.

Two pieces of rST are left in on purpose, because chunking.py needs them:

- heading underlines (and overlines), so the text can be split into sections;
- the "::" that ends a paragraph introducing a literal (code) block, so the
  code can stay in one chunk with its introduction. chunking.py writes it as
  ":" in the final text, the way rST displays it.

Code is copied unchanged. Inline markup is cleaned only in prose paragraphs,
so *args and **kwargs inside code survive.
"""

import re

# Directives whose body is code: written out as a "::" literal block.
CODE_DIRECTIVES = {"code-block", "code", "sourcecode"}

# Directives whose body is ordinary text: kept, under this label.
TEXT_DIRECTIVES = {
    "note": "Note",
    "warning": "Warning",
    "important": "Important",
    "tip": "Tip",
    "seealso": "See also",
    "list-table": "",  # its caption, if any, is the label
}

# Every other directive (canonical-doc, header, image, rubric, ...) is dropped
# with its body, and so is every other explicit markup line: link targets
# (.. _name: url), footnote definitions (.. [1] text) and comments.

DIRECTIVE = re.compile(r"\s*\.\.\s+(?P<name>[\w+-]+(?::[\w+-]+)*)::(?:\s+(?P<argument>.*))?$")
OPTION = re.compile(r"\s*:[\w-]+:(\s|$)")  # like ":class: good" under a directive
LIST_MARKER = re.compile(r"(?:[-*+]|\d+[.)]|[a-zA-Z#][.)]|\((?:\d+|[a-zA-Z#])\))\s+")  # "- ", "4. ", "(a) "

# Characters the PEPs use to underline headings (PEP 612 even uses `).
ADORNMENT_CHARS = r"[=\-~^\"'`*+#]"
ADORNMENT = re.compile(rf"({ADORNMENT_CHARS})\1{{2,}}")  # a whole line such as =====

# Inline markup. Each pattern is used by one small function below.
ADORNMENT_LINE = re.compile(rf"^({ADORNMENT_CHARS})\1{{2,}}[ \t]*$", re.MULTILINE)
INLINE_LITERAL = re.compile(r"``(?=\S)(.+?)(?<=\S)``", re.DOTALL)  # ``code``
ESCAPE = re.compile(r"\\(.)", re.DOTALL)  # \* is a plain *, "\ " is nothing
ROLE = re.compile(r":(?P<name>[\w+.-]+(?::[\w+.-]+)*):`(?P<content>[^`]+)`")  # :pep:`8`
TITLE_AND_TARGET = re.compile(r"(?P<title>.*?)\s*<(?P<target>[^<>]+)>\s*$", re.DOTALL)
LINK = re.compile(r"`(?P<text>[^`]*?)\s*<(?P<target>[^`<>]+)>`_{1,2}")  # `text <url>`_
REFERENCE = re.compile(r"`(?P<text>[^`]+)`_{1,2}")  # `Rejected ideas`_
INTERPRETED = re.compile(r"`(?P<text>[^`]+)`")  # `text` with no role
# [1]_ [#]_ [#name]_ [typing]_, only after a space or "(" so x[i]_ is left alone
FOOTNOTE_REF = re.compile(r"[ \t]*(?<![^\s(])\[(?:#[\w-]*|\d+|\*|[A-Za-z][\w.-]*)\]_(?![\w`])")

# rST only treats * as markup next to whitespace or punctuation, which is
# why 2 * 3 and f(*args, **kwargs) are left alone.
_START = r"(?<![^\s'\"(\[{<\-/:])"
_END = r"(?=$|[\s'\")\]}>\-/:.,;!?\\])"
STRONG = re.compile(_START + r"\*\*(?=\S)(.+?)(?<=\S)\*\*" + _END, re.DOTALL)
EMPHASIS = re.compile(_START + r"\*(?=[^\s*])(.+?)(?<=[^\s*])\*" + _END, re.DOTALL)

# Text set aside while the rules run is replaced by \ue000<number>\ue001:
# characters from Unicode's private-use area, which never occur in a PEP.
PLACEHOLDER = re.compile("\ue000(\\d+)\ue001")


# ---------------------------------------------------------------- header

def split_header(text):
    """Return (header, body): the 'Key: value' header as a dict, and the text after it.

    The header ends at the first blank line. A line that starts with a space
    continues the value of the previous key (for example a long Author list).
    """
    lines = text.splitlines()
    header = {}
    last_key = None
    for index, line in enumerate(lines):
        if line.strip() == "":
            return header, "\n".join(lines[index + 1:])
        if line[0] in " \t" and last_key is not None:
            header[last_key] += " " + line.strip()
        else:
            key, _, value = line.partition(":")
            last_key = key.strip()
            header[last_key] = value.strip()
    return header, ""


# ---------------------------------------------------------------- inline markup

def set_aside(pattern, text, store, keep):
    """Replace each match of pattern by a placeholder; keep(match) is what comes back later."""
    def replace(match):
        store.append(keep(match))
        return f"\ue000{len(store) - 1}\ue001"
    return pattern.sub(replace, text)


def put_back(text, store):
    """Replace each placeholder by the text set aside for it."""
    return PLACEHOLDER.sub(lambda match: store[int(match.group(1))], text)


def clean_role(match):
    """:pep:`8` -> PEP 8, :pep:`text <484#anchor>` -> text (PEP 484), :class:`X` -> X."""
    name, content = match["name"], match["content"]
    explicit = TITLE_AND_TARGET.match(content)
    if name == "pep":
        if explicit is None:
            return "PEP " + content.split("#")[0]
        title, number = explicit["title"], explicit["target"].split("#")[0]
        return title if "PEP" in title else f"{title} (PEP {number})"
    if explicit is not None:
        return explicit["title"]
    if content.startswith("~"):  # :meth:`~a.b.c` displays as c
        return content[1:].rsplit(".", 1)[-1]
    return content.lstrip("!")


def clean_roles(text):
    return ROLE.sub(clean_role, text)


def clean_links(text):
    """`text <url>`_ -> text, `Section title`_ -> Section title, `text` -> text."""
    text = LINK.sub(lambda match: match["text"] or match["target"], text)
    text = REFERENCE.sub(r"\g<text>", text)
    return INTERPRETED.sub(r"\g<text>", text)


def drop_footnote_refs(text):
    return FOOTNOTE_REF.sub("", text)


def clean_emphasis(text):
    """**strong** -> strong, *emphasis* -> emphasis."""
    text = STRONG.sub(r"\1", text)
    return EMPHASIS.sub(r"\1", text)


def clean_inline(text):
    """Remove inline markup from one prose paragraph (or a title).

    Three things are set aside before any rule runs, so nothing inside them
    is touched: heading underlines (a line of ***** is not bold, a line of
    ```` is not code), then ``code``, then backslash escapes.
    """
    store = []
    text = set_aside(ADORNMENT_LINE, text, store, lambda match: match.group(0))
    text = set_aside(INLINE_LITERAL, text, store, lambda match: match.group(1))
    text = set_aside(ESCAPE, text, store, lambda match: "" if match.group(1).isspace() else match.group(1))
    text = clean_roles(text)
    text = clean_links(text)
    text = drop_footnote_refs(text)
    text = clean_emphasis(text)
    return put_back(text, store)


# ---------------------------------------------------------------- blocks and directives

def indent_of(line):
    return len(line) - len(line.lstrip(" "))


def text_indent(line):
    """Column where the text of a line starts, after any list marker.

    "- Example::" has its text at column 2 and "4. Adding::" at column 3,
    so a literal block under them is whatever is indented deeper than that.
    """
    marker = LIST_MARKER.match(line.lstrip(" "))
    return indent_of(line) + (marker.end() if marker else 0)


def is_adornment(line):
    return ADORNMENT.fullmatch(line.rstrip()) is not None


def is_explicit_markup(line):
    """True for lines like '.. note::', '.. _target: url', '.. [1] text' and '..'."""
    stripped = line.strip()
    return stripped == ".." or stripped.startswith(".. ")


def parse_directive(line):
    """Return (name, argument) for '.. name:: argument', or (None, '') for other markup."""
    match = DIRECTIVE.match(line)
    if match is None:
        return None, ""
    return match["name"], (match["argument"] or "").strip()


def end_of_paragraph(lines, start):
    """Return the index of the first blank line at or after start."""
    end = start
    while end < len(lines) and lines[end].strip():
        end += 1
    return end


def end_of_block(lines, start, indent):
    """Return the index just past the indented block that starts at start.

    The block is every following line that is blank or indented more than
    indent; blank lines at its end are not part of it.
    """
    end = start
    for index in range(start, len(lines)):
        if lines[index].strip():
            if indent_of(lines[index]) <= indent:
                break
            end = index + 1
    return end


def drop_options(body):
    """Remove the ':name: value' option lines at the top of a directive body."""
    start = 0
    while start < len(body) and OPTION.match(body[start]):
        start += 1
    return body[start:]


def dedent(lines, indent):
    """Move a block left (or right) so its least indented line starts at indent spaces."""
    margin = min((indent_of(line) for line in lines if line.strip()), default=indent)
    return [" " * indent + line[margin:] if line.strip() else "" for line in lines]


def unwrap_directive(label, argument, body, indent):
    """Turn a note (or list-table) into ordinary lines at the directive's own indent."""
    title = ": ".join(part for part in (label, argument) if part)
    if label and not argument:
        title += ":"
    first = [" " * indent + title] if title else []
    return first + dedent(drop_options(body), indent)


def mark_literal(out, last_prose, indent):
    """Make the paragraph before a code directive introduce it with '::', as rST would.

    "text:" becomes "text::" (shown as "text:") and "text." becomes
    "text. ::" (shown as "text."). With no paragraph just before it, the
    code gets a "::" line of its own, which shows as nothing.
    """
    if last_prose is not None and text_indent(out[last_prose]) <= indent and not is_adornment(out[last_prose]):
        line = out[last_prose].rstrip()
        if not line.endswith("::"):
            out[last_prose] = line + (":" if line.endswith(":") else " ::")
    else:
        out.append(" " * indent + "::")


def clean_rst(text):
    """Return the body of a PEP (header removed) as plain text.

    Walks the lines once. Each step handles one kind of thing: a blank line,
    an explicit markup block (directive, target, footnote, comment), a code
    block, or a prose paragraph.
    """
    _, body = split_header(text)
    lines = body.expandtabs(8).splitlines()
    out = []
    last_prose = None  # index in out of the last line of the paragraph just written
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            out.append("")
            i += 1
        elif is_explicit_markup(line):
            indent = indent_of(line)
            end = end_of_block(lines, i + 1, indent)
            name, argument = parse_directive(line)
            if name in CODE_DIRECTIVES:
                code = drop_options(lines[i + 1:end])
                mark_literal(out, last_prose, indent)
                if code and code[0].strip():
                    out.append("")
                out.extend(code)
                last_prose = None
                i = end
            elif name in TEXT_DIRECTIVES:
                # Put the unwrapped text back in place of the directive, so this
                # loop cleans it like any other text (it may contain code too).
                lines[i:end] = unwrap_directive(TEXT_DIRECTIVES[name], argument, lines[i + 1:end], indent)
            else:
                i = end  # dropped
        else:
            end = end_of_paragraph(lines, i)
            paragraph = lines[i:end]
            i = end
            if len(paragraph) == 1 and is_adornment(paragraph[0]):  # a transition (a horizontal rule)
                continue
            if paragraph[0].lstrip().startswith(">>>"):  # a doctest block is code
                out.extend(paragraph)
                last_prose = None
                continue
            out.extend(clean_inline("\n".join(paragraph)).split("\n"))
            last_prose = len(out) - 1
            if paragraph[-1].rstrip().endswith("::"):  # a literal block follows: copy it unchanged
                code_end = end_of_block(lines, i, text_indent(paragraph[-1]))
                if code_end > i:
                    out.extend(lines[i:code_end])
                    last_prose = None
                i = code_end
    return "\n".join(line.rstrip() for line in out).strip("\n") + "\n"
