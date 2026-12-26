"""Grade one answer with the judge model: claims, support from the passages, match with the reference.

One judgement is one Ollama chat call with structured output: format is the
JSON schema below, so the reply is always JSON with these fields. The judge
only labels; Python does the counting:
    faithfulness = supported claims / all claims   (None if there are no claims)
Refusals are not sent to the judge: a refusal makes no claims, so it gets no
faithfulness score (run_eval.py scores refusals by rule instead).

Too-long prompts: measured with Ollama 0.40.25 and granite4.1:8b at num_ctx
8192, a prompt of 14,062 words was cut SILENTLY (prompt_eval_count 4098,
done_reason "stop", no error), and the reply came from the end of the text
only. So two checks run on every call: the 90% warning from generate.py, and
a truncation check: English prompt text is always more tokens than words
(about 1.55 tokens per word here), so fewer tokens than words means text was cut.

Cache: cache/judgements/<sha256>.json, through generate.chat, keyed by the whole request.
"""

import json
from pathlib import Path

from ragqa.generate import chat, warn_if_context_nearly_full
from ragqa.project import PROJECT_ROOT

SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "passage_id": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "passage_id", "supported"],
            },
        },
        "matches_reference": {"type": "boolean"},
    },
    "required": ["claims", "matches_reference"],
}


def load_judge_instructions(path):
    """The judge prompt file without its # note lines."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.startswith("#")).strip()


def build_judge_messages(question, reference, answer_text, context, instructions):
    user = (f"Passages:\n\n{context}\n\nQuestion: {question}\n\n"
            f"Reference answer: {reference}\n\nAnswer to check:\n{answer_text}")
    return [{"role": "system", "content": instructions}, {"role": "user", "content": user}]


def faithfulness(claims):
    """Share of claims marked supported, or None when there are no claims."""
    if not claims:
        return None
    return sum(1 for claim in claims if claim["supported"]) / len(claims)


def was_truncated(prompt_tokens, messages):
    """True if Ollama read fewer tokens than the prompt has words: part of it was cut."""
    words = sum(len(message["content"].split()) for message in messages)
    return prompt_tokens < words


def parse_reply(content):
    """(claims, matches_reference) from the judge's JSON, or (None, None) if it is not valid."""
    try:
        data = json.loads(content)
        claims = [{"claim": str(item["claim"]), "passage_id": str(item["passage_id"]),
                   "supported": bool(item["supported"])} for item in data["claims"]]
        return claims, bool(data["matches_reference"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, None


def judge(question, reference, answer_text, context, config):
    """Judge one answer. Returns claims, faithfulness, matches_reference, token counts, seconds and any error."""
    settings, generation = config["judge"], config["generation"]
    instructions = load_judge_instructions(PROJECT_ROOT / settings["prompt"])
    messages = build_judge_messages(question, reference, answer_text, context, instructions)
    request = {
        "model": config["models"]["judge"],
        "messages": messages,
        "format": SCHEMA,
        "options": {"temperature": generation["temperature"], "seed": generation["seed"],
                    "num_ctx": settings["num_ctx"], "num_gpu": settings["num_gpu"],
                    "num_predict": settings["max_tokens"]},
    }
    reply, from_cache = chat(request, config["ollama"]["host"], PROJECT_ROOT / settings["cache_dir"])

    error = None
    if was_truncated(reply["prompt_tokens"], messages):
        error = "prompt truncated"
    elif reply["done_reason"] == "length":
        error = "reply cut at max_tokens"
    claims, matches = parse_reply(reply["content"])
    if error is None and claims is None:
        error = "reply is not valid JSON in the schema"
    if error:
        claims, matches = [], None

    return {
        "claims": claims,
        "faithfulness": faithfulness(claims),
        "matches_reference": matches,
        "judge_error": error,
        "judge_prompt_tokens": reply["prompt_tokens"],
        "judge_output_tokens": reply["output_tokens"],
        "judge_seconds": reply["seconds"],
        "from_cache": from_cache,
        "context_warning": warn_if_context_nearly_full(reply["prompt_tokens"], settings["num_ctx"]),
    }
