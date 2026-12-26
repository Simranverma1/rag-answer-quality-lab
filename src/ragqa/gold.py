"""The rules for "did retrieval find the evidence?".

A question in data/eval/questions.jsonl has gold_docs (one or more doc ids)
and evidence (one quote per gold doc, in the same order). Quotes are matched
against a chunk's text (not embed_text, whose first line is added by us).

- normalise: all runs of whitespace become one space, and everything is lowercased;
- a chunk is a hit if its doc_id is a gold doc AND it contains that doc's
  whole quote. Both are needed: "This PEP is fully backwards compatible."
  appears word for word in PEP 526 and PEP 544;
- a question is found at k if any of the top k chunks is a hit.
"""

QUESTION_TYPES = {"single", "paraphrase", "lookalike", "twodoc", "unanswerable"}


def normalise(text):
    return " ".join(text.split()).lower()


def is_answerable(question):
    return bool(question["gold_docs"])


def is_hit(chunk, question):
    """True if this chunk comes from a gold doc and holds that doc's whole quote."""
    text = normalise(chunk["text"])
    return any(chunk["doc_id"] == doc_id and normalise(quote) in text
               for doc_id, quote in zip(question["gold_docs"], question["evidence"]))


def first_hit_rank(chunk_ids, question, chunks_by_id):
    """Rank (from 1) of the first hit in a ranked list of chunk ids, or None."""
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        if is_hit(chunks_by_id[chunk_id], question):
            return rank
    return None


def is_found(chunk_ids, question, chunks_by_id, k):
    return first_hit_rank(chunk_ids[:k], question, chunks_by_id) is not None


# ---------------------------------------------------------------- validation

def check_format(question):
    """Problems with one question's fields, as a list of strings."""
    problems = []
    label = question.get("id", "?")
    missing = {"id", "question", "type", "gold_docs", "evidence", "answer"} - question.keys()
    if missing:
        return [f"{label}: missing fields {sorted(missing)}"]
    if question["type"] not in QUESTION_TYPES:
        problems.append(f"{label}: type {question['type']!r} is not one of {sorted(QUESTION_TYPES)}")
    if (question["type"] == "unanswerable") != (not question["gold_docs"]):
        problems.append(f"{label}: gold_docs must be empty exactly when type is unanswerable")
    if len(question["evidence"]) != len(question["gold_docs"]):
        problems.append(f"{label}: {len(question['gold_docs'])} gold_docs but {len(question['evidence'])} evidence quotes")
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
    """Check every answerable question's quotes against every chunk size.

    chunk_sets is {size: chunks}. Returns a list of problems (empty if all is
    well): each quote must sit whole inside at least one chunk of its own
    doc, at every size. The fix for a problem is to fix the quote.
    """
    problems = []
    for question in questions:
        format_problems = check_format(question)
        problems.extend(format_problems)
        if format_problems:
            continue
        for doc_id, quote in zip(question["gold_docs"], question["evidence"]):
            for size, chunks in chunk_sets.items():
                doc_chunks = [chunk for chunk in chunks if chunk["doc_id"] == doc_id]
                if not doc_chunks:
                    problems.append(f"{question['id']} size {size}: no chunks for doc {doc_id!r}")
                    continue
                if not any(normalise(quote) in normalise(chunk["text"]) for chunk in doc_chunks):
                    problems.append(f"{question['id']} size {size} {doc_id}: {quote!r}\n"
                                    f"      {explain_miss(quote, doc_chunks)}")
    return problems
