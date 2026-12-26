"""Tests for ragqa.retrievers, ragqa.embed and ragqa.gold on tiny hand-made data (no Ollama needed)."""

import numpy as np
import pytest

from ragqa.embed import normalise_rows, texts_hash
from ragqa.gold import explain_miss, is_found, is_hit, normalise, validate_gold
from ragqa.retrievers import (BM25Retriever, DenseRetriever, HybridRetriever,
                              reciprocal_rank_fusion, tokenize)


def make_chunk(chunk_id, text, doc_id=None):
    return {"chunk_id": chunk_id, "doc_id": doc_id or chunk_id.split("#")[0],
            "text": text, "embed_text": text, "words": len(text.split())}


# ---------------------------------------------------------------- RRF

def test_rrf_on_two_lists_worked_by_hand():
    # rrf_k = 1, so rank 1 -> 1/2, rank 2 -> 1/3, rank 3 -> 1/4.
    #   a: 1/2 (list 1, rank 1) + 1/3 (list 2, rank 2) = 5/6
    #   c: 1/4 (list 1, rank 3) + 1/2 (list 2, rank 1) = 3/4
    #   b: 1/3 (list 1 only)                           = 1/3
    #   d: 1/4 (list 2 only)                           = 1/4
    bm25 = [("a", 12.0), ("b", 9.0), ("c", 1.0)]
    dense = [("c", 0.91), ("a", 0.90), ("d", 0.10)]
    fused = reciprocal_rank_fusion([bm25, dense], rrf_k=1)
    assert [chunk_id for chunk_id, _ in fused] == ["a", "c", "b", "d"]
    assert [score for _, score in fused] == pytest.approx([5 / 6, 3 / 4, 1 / 3, 1 / 4])


def test_rrf_ignores_raw_scores():
    # Same ranks, wildly different raw scores: same fused result.
    one = reciprocal_rank_fusion([[("a", 1000.0), ("b", 999.0)], [("b", 0.2), ("a", 0.1)]], rrf_k=60)
    two = reciprocal_rank_fusion([[("a", 0.5), ("b", 0.0)], [("b", 99.0), ("a", -5.0)]], rrf_k=60)
    assert one == two


class FixedRetriever:
    def __init__(self, ranked):
        self.ranked = ranked
        self.asked_for = None

    def search(self, query, k):
        self.asked_for = k
        return self.ranked[:k]


def test_hybrid_reads_candidates_from_each_and_returns_k():
    first = FixedRetriever([("a", 3.0), ("b", 2.0), ("c", 1.0)])
    second = FixedRetriever([("c", 0.9), ("a", 0.8), ("d", 0.7)])
    results = HybridRetriever([first, second], candidates=3, rrf_k=1).search("q", 2)
    assert first.asked_for == 3 and second.asked_for == 3
    assert [chunk_id for chunk_id, _ in results] == ["a", "c"]


# ---------------------------------------------------------------- BM25

def test_tokenizer_keeps_words_numbers_and_snake_case_but_drops_operators():
    assert tokenize("Use (x := f(y)) in PEP 572, or __future__!") == [
        "use", "x", "f", "y", "in", "pep", "572", "or", "__future__"]


def test_bm25_puts_the_chunk_with_the_rare_word_first():
    chunks = [
        make_chunk("pep-0001#000", "the operator can be used in an expression and the operator returns a value"),
        make_chunk("pep-0002#000", "the walrus binds a name inside an expression"),
        make_chunk("pep-0003#000", "an operator for the matrix product of two arrays"),
    ]
    results = BM25Retriever(chunks).search("what is the walrus operator", 3)
    assert results[0][0] == "pep-0002#000"
    assert len(results) == 3


# ---------------------------------------------------------------- dense

def test_normalise_rows_gives_length_one():
    rows = normalise_rows([[3.0, 4.0], [0.0, 2.0]])
    assert rows == pytest.approx(np.array([[0.6, 0.8], [0.0, 1.0]]))


def test_dense_search_with_hand_made_vectors():
    # Query (0.8, 0.6). Dot products: a 0.8, b 0.6, c 0.6*0.8 + 0.8*0.6 = 0.96.
    vectors = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]
    retriever = DenseRetriever(["a", "b", "c"], vectors, embed_query=lambda query: [0.8, 0.6])
    results = retriever.search("anything", 2)
    assert [chunk_id for chunk_id, _ in results] == ["c", "a"]
    assert [score for _, score in results] == pytest.approx([0.96, 0.8])


def test_dot_product_of_unit_vectors_is_cosine():
    a, b = np.array([2.0, 1.0, 0.0]), np.array([1.0, 3.0, 1.0])
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    unit_a, unit_b = normalise_rows([a, b])
    assert unit_a @ unit_b == pytest.approx(cosine)


def test_texts_hash_changes_with_model_prefix_or_text():
    base = texts_hash("nomic-embed-text", "search_document: ", ["one", "two"])
    assert base == texts_hash("nomic-embed-text", "search_document: ", ["one", "two"])
    assert base != texts_hash("other-model", "search_document: ", ["one", "two"])
    assert base != texts_hash("nomic-embed-text", "", ["one", "two"])
    assert base != texts_hash("nomic-embed-text", "search_document: ", ["one", "two!"])
    assert base != texts_hash("nomic-embed-text", "search_document: ", ["onetwo"])


# ---------------------------------------------------------------- gold rules

SENTENCE = "This PEP is fully backwards compatible."
QUESTION_526 = {"id": "q999", "question": "?", "type": "single", "author": "generated",
                "gold": [{"doc": "pep-0526", "quotes": [SENTENCE]}], "answer": "-"}


def with_quotes(question, *quotes):
    """A copy of a one-doc question with other accepted quotes."""
    return dict(question, gold=[{"doc": question["gold"][0]["doc"], "quotes": list(quotes)}])


def test_normalise_collapses_whitespace_and_lowercases():
    assert normalise("  This PEP\n   is\tFULLY  ") == "this pep is fully"


def test_hit_needs_the_gold_doc_not_just_the_quote():
    same_words_wrong_doc = make_chunk("pep-0544#010", "Intro. " + SENTENCE)
    right_doc = make_chunk("pep-0526#020", "Intro. " + SENTENCE)
    assert not is_hit(same_words_wrong_doc, QUESTION_526)
    assert is_hit(right_doc, QUESTION_526)


def test_hit_needs_the_whole_quote():
    assert not is_hit(make_chunk("pep-0526#020", "This PEP is fully"), QUESTION_526)


def test_hit_ignores_line_breaks_spacing_and_case():
    wrapped = make_chunk("pep-0526#020", "... and so\nthis  PEP is\n    fully backwards\ncompatible.  More text.")
    assert is_hit(wrapped, QUESTION_526)


def test_twodoc_quotes_are_paired_with_their_own_doc():
    question = {"id": "q998", "question": "?", "type": "twodoc", "author": "generated", "answer": "-",
                "gold": [{"doc": "pep-0634", "quotes": ["quote from spec"]},
                         {"doc": "pep-0636", "quotes": ["quote from tutorial"]}]}
    assert is_hit(make_chunk("pep-0636#003", "a quote from tutorial here"), question)
    assert not is_hit(make_chunk("pep-0636#003", "a quote from spec here"), question)


def test_found_if_any_of_the_top_k_is_a_hit():
    chunks = {chunk["chunk_id"]: chunk for chunk in [
        make_chunk("pep-0544#000", SENTENCE),
        make_chunk("pep-0526#000", "nothing useful"),
        make_chunk("pep-0526#001", SENTENCE),
    ]}
    ranked = ["pep-0544#000", "pep-0526#000", "pep-0526#001"]
    assert not is_found(ranked, QUESTION_526, chunks, k=2)
    assert is_found(ranked, QUESTION_526, chunks, k=3)


def test_validate_gold_reports_split_and_mistyped_quotes():
    chunks = [make_chunk("pep-0526#000", "Some text. This PEP is fully"),
              make_chunk("pep-0526#001", "backwards compatible. More text.")]
    split = dict(QUESTION_526)
    typo = dict(with_quotes(QUESTION_526, "Some text. This PEP is totally backwards compatible."), id="q997")
    good = dict(with_quotes(QUESTION_526, "backwards compatible."), id="q996")

    problems = validate_gold([split, typo, good], {200: chunks})
    assert len(problems) == 2
    assert "q999" in problems[0] and "split across chunks" in problems[0]
    assert "q997" in problems[1] and "'totally'" in problems[1]
    assert "split across chunks: pep-0526#000 ends after word 4" in explain_miss(SENTENCE, chunks)


def test_validate_gold_checks_the_format():
    bad = dict(QUESTION_526, type="unanswerable")
    assert any("unanswerable" in problem for problem in validate_gold([bad], {200: []}))


def test_any_accepted_quote_is_enough():
    question = with_quotes(QUESTION_526, "not in the chunk", "fully backwards")
    assert is_hit(make_chunk("pep-0526#020", SENTENCE), question)


def test_validate_gold_checks_every_accepted_quote():
    chunks = [make_chunk("pep-0526#000", SENTENCE)]
    question = with_quotes(QUESTION_526, "fully backwards", "a quote with a typo")
    problems = validate_gold([question], {200: chunks, 400: chunks})
    assert len(problems) == 2 and all("a quote with a typo" in problem for problem in problems)


def test_twodoc_needs_two_docs():
    one_doc = dict(QUESTION_526, type="twodoc")
    assert any("exactly 2" in problem for problem in validate_gold([one_doc], {200: []}))
