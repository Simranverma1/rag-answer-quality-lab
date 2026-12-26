"""Retrieval and answer metrics, each for one question; mean() averages them over questions.

rank is the position (from 1) of the first hit in a ranked list, or None if
there is no hit in the list. Every function returns a number between 0 and 1.
"""


def hit_at_k(rank, k):
    """1.0 if the first hit is in the top k, else 0.0."""
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank, depth):
    """1 / rank if there is a hit within depth, else 0.0. Averaged over questions this is MRR@depth."""
    return 1.0 / rank if rank is not None and rank <= depth else 0.0


def recall_at_k(found_docs, gold_docs):
    """Share of the gold docs that were found (found_docs: docs with a hit in the top k)."""
    gold = set(gold_docs)
    return len(gold & set(found_docs)) / len(gold)


def mean(values):
    """Average of the values that are not None, or None if there are none."""
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)
