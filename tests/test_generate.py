"""Tests for ragqa.generate. No real model calls: ollama.Client.chat is replaced with monkeypatch.

(ollama.chat, the module-level shortcut, always talks to the default host;
generate.py uses ollama.Client(host=...) so the host in config.yaml is honoured,
so that is the method these tests replace.)
"""

from types import SimpleNamespace

import ollama
import pytest

from ragqa.generate import (answer, build_context, build_messages, cache_key, find_invalid_citations,
                            is_refusal, load_instructions, parse_citations, warn_if_context_nearly_full,
                            warn_if_reply_cut)

REFUSAL = "I don't know based on the provided documents."


def make_chunk(chunk_id, title, section, text):
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split("#")[0], "title": title, "section": section, "text": text}


CHUNKS = [
    make_chunk("pep-0572#007", "Assignment Expressions", "Syntax and semantics > Scope of the target",
               "An assignment expression does not introduce a new scope."),
    make_chunk("pep-0020#000", "The Zen of Python", "", "Beautiful is better than ugly."),
]


def make_config(tmp_path, prompt="Use the passages. If not, say:\n{refusal}"):
    (tmp_path / "answer.txt").write_text(prompt, encoding="utf-8")
    return {
        "ollama": {"host": "http://localhost:11434"},
        "models": {"answer": "test-model"},
        "generation": {"temperature": 0, "seed": 42, "num_ctx": 1000, "presence_penalty": 0},
        "answering": {"refusal": REFUSAL, "prompt": str(tmp_path / "answer.txt"),
                      "cache_dir": str(tmp_path / "answers")},
    }


class FakeChat:
    """Stands in for ollama.Client.chat: records each call and returns a fixed reply."""

    def __init__(self, content, prompt_tokens=100, done_reason="stop"):
        self.content, self.prompt_tokens, self.done_reason, self.calls = content, prompt_tokens, done_reason, []

    def __call__(self, **request):  # an instance on the class is not bound, so no Client argument arrives
        self.calls.append(request)
        return SimpleNamespace(message=SimpleNamespace(content=self.content), prompt_eval_count=self.prompt_tokens,
                               eval_count=12, done_reason=self.done_reason)


@pytest.fixture
def fake_chat(monkeypatch):
    def install(content, prompt_tokens=100, done_reason="stop"):
        fake = FakeChat(content, prompt_tokens, done_reason)
        monkeypatch.setattr(ollama.Client, "chat", fake)
        return fake
    return install


# ---------------------------------------------------------------- context format

def test_context_is_id_then_location_then_text():
    assert build_context(CHUNKS) == (
        "[pep-0572#007]\n"
        "PEP 572: Assignment Expressions > Syntax and semantics > Scope of the target\n"
        "An assignment expression does not introduce a new scope.\n"
        "\n"
        "[pep-0020#000]\n"
        "PEP 20: The Zen of Python\n"  # no section: no trailing " > "
        "Beautiful is better than ugly."
    )


def test_messages_put_instructions_in_system_and_passages_before_question():
    system, user = build_messages("Why?", CHUNKS, "RULES")
    assert system == {"role": "system", "content": "RULES"}
    assert user["content"].startswith("Passages:\n\n[pep-0572#007]\n")
    assert user["content"].endswith("\n\nQuestion: Why?")


def test_instructions_drop_note_lines_and_fill_in_the_refusal(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text("# a note for people\nRule one.\n# another note\nSay: {refusal}\n", encoding="utf-8")
    assert load_instructions(path, REFUSAL) == f"Rule one.\nSay: {REFUSAL}"


def test_instructions_without_refusal_placeholder_are_rejected(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text("Rule one.", encoding="utf-8")
    with pytest.raises(ValueError, match="refusal"):
        load_instructions(path, REFUSAL)


# ---------------------------------------------------------------- citations, refusals

def test_citations_are_parsed_in_order_without_repeats():
    text = "No [pep-0572#007]. Also [pep-0020#000] [pep-0572#007]. Two in one [pep-3102#001, pep-0570#004]."
    assert parse_citations(text) == ["pep-0572#007", "pep-0020#000", "pep-3102#001", "pep-0570#004"]


def test_malformed_ids_are_not_citations():
    assert parse_citations("See [pep-572#7], [1] and PEP 572.") == []


def test_refusal_must_be_exact():
    assert is_refusal(REFUSAL, REFUSAL)
    assert is_refusal(f"  {REFUSAL}\n", REFUSAL)  # surrounding whitespace is not content
    assert not is_refusal(f"{REFUSAL} But PEP 655 adds NotRequired.", REFUSAL)
    assert not is_refusal("I don't know.", REFUSAL)


def test_invalid_citations_are_those_not_retrieved():
    retrieved = ["pep-0572#007", "pep-0020#000"]
    assert find_invalid_citations(["pep-0572#007", "pep-0572#099", "pep-0655#001"], retrieved) == [
        "pep-0572#099", "pep-0655#001"]
    assert find_invalid_citations(["pep-0020#000"], retrieved) == []


def test_context_warning_above_90_percent(capsys):
    assert not warn_if_context_nearly_full(900, 1000)
    assert warn_if_context_nearly_full(901, 1000)
    assert "WARNING" in capsys.readouterr().err


def test_reply_cut_warning_only_for_length():
    assert not warn_if_reply_cut("stop")
    assert warn_if_reply_cut("length")


# ---------------------------------------------------------------- cache key

def make_request(system="RULES", user="Passages: ... Question: Why?", **options):
    return {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "think": False, "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, **options}}


def test_cache_key_changes_when_any_part_of_the_prompt_changes():
    base = cache_key(make_request())
    assert base == cache_key(make_request())
    assert base != cache_key(make_request(system="RULES."))           # instructions edited
    assert base != cache_key(make_request(user="Passages: ... Question: Why!"))  # passages or question
    assert base != cache_key(make_request(seed=7))                    # an option
    assert base != cache_key(dict(make_request(), model="other"))     # the model
    assert base != cache_key(dict(make_request(), think=True))


# ---------------------------------------------------------------- answer() with a fake model

def test_answer_reports_citations_invalid_ids_and_tokens(tmp_path, fake_chat):
    fake = fake_chat("It does not [pep-0572#007]. Made up [pep-0655#001].")
    result = answer("Scope?", CHUNKS, make_config(tmp_path))
    assert result["citations"] == ["pep-0572#007", "pep-0655#001"]
    assert result["invalid_citations"] == ["pep-0655#001"]
    assert not result["refused"]
    assert (result["prompt_tokens"], result["output_tokens"]) == (100, 12)
    request = fake.calls[0]
    assert request["think"] is False
    assert request["options"] == {"temperature": 0, "seed": 42, "num_ctx": 1000, "presence_penalty": 0}
    assert REFUSAL in request["messages"][0]["content"]  # {refusal} was filled in


def test_answer_detects_refusal(tmp_path, fake_chat):
    fake_chat(REFUSAL)
    result = answer("TypedDict?", CHUNKS, make_config(tmp_path))
    assert result["refused"] and result["citations"] == []


def test_second_call_is_served_from_cache_but_a_changed_prompt_is_not(tmp_path, fake_chat):
    fake = fake_chat("Yes [pep-0572#007].")
    config = make_config(tmp_path)
    first = answer("Scope?", CHUNKS, config)
    second = answer("Scope?", CHUNKS, config)
    assert len(fake.calls) == 1
    assert not first["from_cache"] and second["from_cache"]
    assert second["answer"] == first["answer"]

    make_config(tmp_path, prompt="Use ONLY the passages. If not, say:\n{refusal}")  # edit the prompt file
    third = answer("Scope?", CHUNKS, config)
    assert len(fake.calls) == 2 and not third["from_cache"]


def test_full_context_warns(tmp_path, fake_chat, capsys):
    fake_chat("Yes [pep-0572#007].", prompt_tokens=950)
    assert answer("Scope?", CHUNKS, make_config(tmp_path))["context_warning"]
    assert "950 of 1000" in capsys.readouterr().err


def test_cut_reply_is_flagged(tmp_path, fake_chat, capsys):
    fake_chat("It does not introduce a new", done_reason="length")
    assert answer("Scope?", CHUNKS, make_config(tmp_path))["reply_cut"]
    assert "cut off" in capsys.readouterr().err


def test_no_context_sends_no_passages_and_no_rules(tmp_path, fake_chat):
    fake = fake_chat("Python knows this.")
    result = answer("Scope?", CHUNKS, make_config(tmp_path), use_context=False)
    messages = fake.calls[0]["messages"]
    assert [message["role"] for message in messages] == ["user"]
    assert "pep-0572" not in messages[0]["content"]
    assert result["invalid_citations"] == []
