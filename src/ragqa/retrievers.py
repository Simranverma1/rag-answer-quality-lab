"""Three ways to find the chunks that match a question.

Every retriever has search(query, k) -> [(chunk_id, score), ...], best first.
Scores from different retrievers are on different scales and must not be
compared with each other; only the order within one result list means something.
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi

# A token is a run of letters, digits or underscores, so snake_case names
# like yield_from or __future__ stay whole. Everything else is a separator:
# punctuation and operators such as :=, |, ->, ** and @ are thrown away.
TOKEN = re.compile(r"\w+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def top_k(scores, k):
    """Indices of the k highest scores, best first; equal scores keep chunk order."""
    order = np.argsort(-scores, kind="stable")
    return order[:k]


class BM25Retriever:
    """Keyword search: rank_bm25's Okapi BM25 over each chunk's embed_text.

    k1 (default 1.5) controls how fast repeats of a word stop helping: the
    10th "generator" in a chunk adds much less than the 1st. b (default 0.75)
    controls how much long chunks are marked down for containing more words
    (0 = length ignored, 1 = fully scaled by length).
    """

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.index = BM25Okapi([tokenize(chunk["embed_text"]) for chunk in chunks], k1=k1, b=b)

    def search(self, query, k):
        scores = self.index.get_scores(tokenize(query))
        return [(self.chunk_ids[i], float(scores[i])) for i in top_k(scores, k)]


class DenseRetriever:
    """Meaning search: cosine similarity between the question vector and every chunk vector.

    vectors has one row per chunk, each of length 1, so one matrix
    multiplication gives every cosine similarity at once.
    embed_query(text) must return a vector of length 1 too.
    """

    def __init__(self, chunk_ids, vectors, embed_query):
        self.chunk_ids = list(chunk_ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.embed_query = embed_query

    def search(self, query, k):
        query_vector = np.asarray(self.embed_query(query), dtype=np.float32)
        scores = self.vectors @ query_vector  # (chunks, dims) @ (dims,) -> (chunks,)
        return [(self.chunk_ids[i], float(scores[i])) for i in top_k(scores, k)]


def reciprocal_rank_fusion(ranked_lists, rrf_k):
    """Merge rankings: each chunk scores sum of 1 / (rrf_k + rank) over the lists it is in.

    Ranks start at 1. A chunk missing from a list gets nothing from it.
    Returns [(chunk_id, score), ...], best first; ties keep first-seen order.
    """
    scores = {}
    for ranked in ranked_lists:
        for rank, (chunk_id, _) in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])  # sorted() is stable


class HybridRetriever:
    """Fuse the top `candidates` of several retrievers with Reciprocal Rank Fusion."""

    def __init__(self, retrievers, candidates, rrf_k):
        self.retrievers = retrievers
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query, k):
        ranked_lists = [retriever.search(query, self.candidates) for retriever in self.retrievers]
        return reciprocal_rank_fusion(ranked_lists, self.rrf_k)[:k]
