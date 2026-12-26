"""The rules for "did retrieval find the evidence?".

A question in data/eval/questions.jsonl has a gold list, one entry per gold doc:
    "gold": [{"doc": "pep-0572", "quotes": ["accepted quote 1", "accepted quote 2"]}]
Any one of a doc's quotes is enough: several are allowed because a fact is often
stated in more than one place. Quotes are matched against a chunk's text (not
embed_text, whose first line is added by us).

- normalise: all runs of whitespace become one space, and everything is lowercased;
- a chunk is a hit if its doc_id is a gold doc AND it contains one of that doc's
  quotes whole. Both are needed: "This PEP is fully backwards compatible."
  appears word for word in PEP 526 and PEP 544;
- a question is found at k if any of the top k chunks is a hit.
"""

QUESTION_TYPES = {"single", "paraphrase", "lookalike", "twodoc", "unanswerable"}
AUTHORS = {"assisted", "generated"}  # assisted: q001-q010, checked by hand; generated: written from the chunks
REQUIRED_FIELDS = {"id", "question", "type", "author", "gold", "answer"}


def normalise(text):
    return " ".join(text.split()).lower()


def is_answerable(question):
    return bool(question["gold"])


def gold_docs(question):
    """The gold doc ids, in the order they are listed."""
    return [entry["doc"] for entry in question["gold"]]


def hit_doc(chunk, question):
    """The gold doc this chunk is a hit for, or None."""
    text = normalise(chunk["text"])
    for entry in question["gold"]:
        if chunk["doc_id"] == entry["doc"] and any(normalise(quote) in text for quote in entry["quotes"]):
            return entry["doc"]
    return None


def is_hit(chunk, question):
    """True if this chunk comes from a gold doc and holds one of that doc's quotes whole."""
    return hit_doc(chunk, question) is not None


def first_hit_rank(chunk_ids, question, chunks_by_id):
    """Rank (from 1) of the first hit in a ranked list of chunk ids, or None."""
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        if is_hit(chunks_by_id[chunk_id], question):
            return rank
    return None


def is_found(chunk_ids, question, chunks_by_id, k):
    return first_hit_rank(chunk_ids[:k], question, chunks_by_id) is not None


def found_docs(chunk_ids, question, chunks_by_id, k):
    """The set of gold docs that have a hit among the top k chunks."""
    docs = {hit_doc(chunks_by_id[chunk_id], question) for chunk_id in chunk_ids[:k]}
    docs.discard(None)
    return docs


# ---------------------------------------------------------------- validation

def check_format(question):
    """Problems with one question's fields, as a list of strings."""
    label = question.get("id", "?")
    missing = REQUIRED_FIELDS - question.keys()
    if missing:
        return [f"{label}: missing fields {sorted(missing)}"]
    problems = []
    kind, gold = question["type"], question["gold"]
    if kind not in QUESTION_TYPES:
        problems.append(f"{label}: type {kind!r} is not one of {sorted(QUESTION_TYPES)}")
    if question["author"] not in AUTHORS:
        problems.append(f"{label}: author {question['author']!r} is not one of {sorted(AUTHORS)}")
    if (kind == "unanswerable") != (not gold):
        problems.append(f"{label}: gold must be empty exactly when type is unanswerable")
    if kind == "twodoc" and len(gold) != 2:
        problems.append(f"{label}: a twodoc question needs exactly 2 gold docs, not {len(gold)}")
    if kind not in ("twodoc", "unanswerable") and len(gold) != 1:
        problems.append(f"{label}: a {kind} question needs exactly 1 gold doc, not {len(gold)}")
    for entry in gold:
        if not entry.get("doc") or not entry.get("quotes"):
            problems.append(f"{label}: every gold entry needs a doc and at least one quote")
    return problems


def explain_miss(quote, doc_chunks):
    """Say how far the quote gets in this doc's chunks, to tell a split quote from a typo."""
    words = normalise(quote).split()
    texts = [(chunk["chunk_id"], normalise(chunk["text"])) for chunk in doc_chunks]
    for n in range(len(words) - 1, 0, -1):
        prefix = " ".join(words[:n])
        for chunk_id, text in texts:
            if text.endswith(prefix):
                return f"split across chunks: {chunk_id} ends after word {n} of {len(words)} ({words[n - 1]!r})"
        for chunk_id, text in texts:
            if prefix in text:
                return f"no match from word {n + 1} of {len(words)} ({words[n]!r}); first {n} words are in {chunk_id}"
    return f"not even the first word ({words[0]!r}) is in this doc's chunks" if words else "empty quote"


def validate_gold(questions, chunk_sets):
    """Check every quote of every answerable question against every chunk size.

    chunk_sets is {size: chunks}. Returns a list of problems (empty if all is
    well): each accepted quote must sit whole inside at least one chunk of its
    own doc, at every size. The fix for a problem is to fix or drop the quote.
    """
    problems = []
    for question in questions:
        format_problems = check_format(question)
        problems.extend(format_problems)
        if format_problems:
            continue
        for entry in question["gold"]:
            for size, chunks in chunk_sets.items():
                doc_chunks = [chunk for chunk in chunks if chunk["doc_id"] == entry["doc"]]
                if not doc_chunks:
                    problems.append(f"{question['id']} size {size}: no chunks for doc {entry['doc']!r}")
                    continue
                for quote in entry["quotes"]:
                    if not any(normalise(quote) in normalise(chunk["text"]) for chunk in doc_chunks):
                        problems.append(f"{question['id']} size {size} {entry['doc']}: {quote!r}\n"
                                        f"      {explain_miss(quote, doc_chunks)}")
    return problems
