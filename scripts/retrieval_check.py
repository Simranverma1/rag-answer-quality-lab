"""First hit-rate check: 3 retrievers x 2 chunk sizes over the answerable eval questions.

Stops before any retrieval if a gold quote cannot be found whole in a chunk.
"""

import sys

from ragqa.gold import first_hit_rank, is_answerable, normalise, validate_gold
from ragqa.project import RETRIEVER_NAMES, load_chunks, load_config, load_questions, make_retriever

DEPTH = 10  # MRR@10 needs the top 10
SHORT_CHUNK_WORDS = 20


def score_setup(retriever, questions, chunks_by_id):
    """Return (hit@1, hit@5, mrr@10, missed ids at 5) over these questions."""
    ranks = {}
    for question in questions:
        chunk_ids = [chunk_id for chunk_id, _ in retriever.search(question["question"], DEPTH)]
        ranks[question["id"]] = first_hit_rank(chunk_ids, question, chunks_by_id)
    n = len(questions)
    hit1 = sum(rank == 1 for rank in ranks.values()) / n
    hit5 = sum(rank is not None and rank <= 5 for rank in ranks.values()) / n
    mrr = sum(1 / rank for rank in ranks.values() if rank is not None) / n
    missed = [qid for qid, rank in ranks.items() if rank is None or rank > 5]
    return hit1, hit5, mrr, missed


def chunk_facts(chunk_sets):
    small_size, large_size = min(chunk_sets), max(chunk_sets)
    small, large = chunk_sets[small_size], chunk_sets[large_size]
    large_texts = {(chunk["doc_id"], normalise(chunk["text"])) for chunk in large}
    identical = sum((chunk["doc_id"], normalise(chunk["text"])) in large_texts for chunk in small)
    print(f"\n{identical} of {len(small)} chunks of {small_size} words are identical to a chunk of {large_size} words")
    for size, chunks in chunk_sets.items():
        short = sum(chunk["words"] < SHORT_CHUNK_WORDS for chunk in chunks)
        print(f"{short} of {len(chunks)} chunks of {size} words have under {SHORT_CHUNK_WORDS} words")


def main():
    sys.stdout.reconfigure(errors="replace")
    config = load_config()
    questions = load_questions(config)
    sizes = config["chunking"]["sizes"]
    chunk_sets = {size: load_chunks(config, size) for size in sizes}

    problems = validate_gold(questions, chunk_sets)
    if problems:
        print("Gold evidence problems: fix the quotes in the questions file, then run again.\n")
        for problem in problems:
            print("  " + problem)
        return False
    answerable = [question for question in questions if is_answerable(question)]
    print(f"Gold evidence OK: {len(answerable)} answerable of {len(questions)} questions, "
          f"every quote found whole at sizes {sizes}\n")

    rows = []  # scored first, so any embedding progress lines come before the table
    for size in sizes:
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunk_sets[size]}
        for name in RETRIEVER_NAMES:
            retriever = make_retriever(name, chunk_sets[size], size, config)
            rows.append((f"{name} {size}", *score_setup(retriever, answerable, chunks_by_id)))

    print(f"{'setup':<14}{'Hit@1':>7}{'Hit@5':>7}{'MRR@10':>8}   missed at 5")
    for setup, hit1, hit5, mrr, missed in rows:
        print(f"{setup:<14}{hit1:>7.2f}{hit5:>7.2f}{mrr:>8.3f}   {', '.join(missed) or '-'}")

    chunk_facts(chunk_sets)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
