"""Tests for ragqa.metrics and the judge's counting, on examples worked out by hand."""

from ragqa.judge import faithfulness, parse_reply, was_truncated
from ragqa.metrics import hit_at_k, mean, recall_at_k, reciprocal_rank


def test_hit_at_k():
    assert hit_at_k(1, 1) == 1.0
    assert hit_at_k(3, 1) == 0.0   # found, but not first
    assert hit_at_k(3, 5) == 1.0
    assert hit_at_k(5, 5) == 1.0   # rank k itself counts
    assert hit_at_k(None, 5) == 0.0


def test_reciprocal_rank_and_mrr():
    # three questions: first hit at rank 1, rank 4, and no hit -> (1 + 0.25 + 0) / 3
    ranks = [1, 4, None]
    assert mean([reciprocal_rank(rank, 10) for rank in ranks]) == 1.25 / 3
    assert reciprocal_rank(11, 10) == 0.0  # beyond the depth counts as a miss


def test_recall_at_k_is_the_share_of_gold_docs_found():
    assert recall_at_k({"pep-3102"}, ["pep-3102", "pep-0570"]) == 0.5
    assert recall_at_k({"pep-3102", "pep-0570"}, ["pep-3102", "pep-0570"]) == 1.0
    assert recall_at_k(set(), ["pep-0572"]) == 0.0


def test_mean_skips_none():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None
    assert mean([]) is None


def test_faithfulness_is_supported_over_total():
    claims = [{"supported": True}, {"supported": True}, {"supported": False}]
    assert faithfulness(claims) == 2 / 3
    assert faithfulness([]) is None


def test_parse_reply_accepts_the_schema_and_rejects_anything_else():
    good = '{"claims": [{"claim": "x", "passage_id": "pep-0572#001", "supported": true}], "matches_reference": false}'
    claims, matches = parse_reply(good)
    assert claims == [{"claim": "x", "passage_id": "pep-0572#001", "supported": True}] and matches is False
    assert parse_reply('{"claims": [') == (None, None)        # cut-off JSON
    assert parse_reply('{"verdict": "ok"}') == (None, None)    # wrong fields


def test_fewer_tokens_than_words_means_truncated():
    messages = [{"role": "user", "content": "one two three four"}]
    assert was_truncated(3, messages)
    assert not was_truncated(6, messages)
