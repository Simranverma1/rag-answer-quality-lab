"""Write an answer from retrieved chunks with the answer model, and cache it.

One answer is one Ollama chat call:
    system  the instructions in prompts/answer.txt, {refusal} filled in from config
    user    "Passages:", every chunk as build_context writes it, then "Question: ..."

Checks done on every answer, without a judge:
    citations          passage ids found in the answer (pep-NNNN#NNN), in order, no repeats
    refused            the answer is exactly the refusal sentence, nothing more
    invalid_citations  cited ids that were NOT among the chunks the model was given

Cache: cache/answers/<sha256>.json, one file per call. The key is a sha256 of
the whole request (model, think, options and every message's full text), so a
rerun of the same request is instant, and a changed prompt, passage, question
or option is never served an old answer.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

from ragqa.project import PROJECT_ROOT, load_config

CITATION = re.compile(r"pep-\d{4}#\d{3}")
CONTEXT_WARNING_SHARE = 0.9  # warn when the prompt fills more than this share of num_ctx


# ---------------------------------------------------------------- prompt

def location(chunk):
    """'PEP N: Title > Section', the line build_chunks also puts at the top of embed_text."""
    number = int(chunk["doc_id"].split("-")[1])
    head = f"PEP {number}: {chunk['title']}"
    return f"{head} > {chunk['section']}" if chunk["section"] else head


def build_context(chunks):
    """Each passage as its id in brackets, then 'PEP N: Title > Section', then its text."""
    return "\n\n".join(f"[{chunk['chunk_id']}]\n{location(chunk)}\n{chunk['text']}" for chunk in chunks)


def load_instructions(path, refusal):
    """The prompt file without its # note lines, with {refusal} filled in."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(line for line in lines if not line.startswith("#")).strip()
    if "{refusal}" not in text:
        raise ValueError(f"{path} has no {{refusal}} placeholder: the model would never see the refusal sentence")
    return text.replace("{refusal}", refusal)


def build_messages(question, chunks, instructions):
    user = f"Passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    return [{"role": "system", "content": instructions}, {"role": "user", "content": user}]


def no_context_messages(question):
    """The bare question, to see what the model says from training alone."""
    return [{"role": "user", "content": f"{question}\nAnswer in at most 4 sentences."}]


# ---------------------------------------------------------------- checks

def parse_citations(text):
    """Every passage id in the answer, in order of first appearance."""
    return list(dict.fromkeys(CITATION.findall(text)))


def is_refusal(text, refusal):
    return text.strip() == refusal


def find_invalid_citations(citations, chunk_ids):
    allowed = set(chunk_ids)
    return [chunk_id for chunk_id in citations if chunk_id not in allowed]


def warn_if_context_nearly_full(prompt_tokens, num_ctx):
    """Warn when the prompt leaves little of num_ctx for the reply.

    Measured with Ollama 0.40.25 and qwen3.5:4b at num_ctx 8192: a prompt of
    8074 tokens was answered, one passage more was refused with an error
    (ResponseError, status 400), not cut. Older Ollama versions cut an
    over-long prompt silently. Either way, a prompt that only just fits leaves
    the reply a few tokens, so warn well before the limit.
    """
    if prompt_tokens > CONTEXT_WARNING_SHARE * num_ctx:
        print(f"\n!!! WARNING: the prompt used {prompt_tokens} of {num_ctx} context tokens "
              f"({prompt_tokens / num_ctx:.0%}): little room is left for the reply, and a slightly longer "
              f"prompt will be refused (or cut, on older Ollama). Raise generation.num_ctx or lower "
              f"answering.top_k. !!!\n", file=sys.stderr, flush=True)
        return True
    return False


def warn_if_reply_cut(done_reason):
    """done_reason 'length' means the reply stopped because it ran out of room, not because it was finished."""
    if done_reason == "length":
        print("\n!!! WARNING: the reply was cut off (done_reason 'length'): the answer is incomplete. !!!\n",
              file=sys.stderr, flush=True)
        return True
    return False


# ---------------------------------------------------------------- model call

def cache_key(request):
    """sha256 of the whole request: model, think, options and the full text of every message."""
    payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chat(request, host, cache_dir):
    """Return (reply, from_cache). reply holds the text, token counts and seconds."""
    path = Path(cache_dir) / f"{cache_key(request)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["reply"], True

    import ollama  # imported here so the checks above can be used without Ollama installed

    start = time.perf_counter()
    response = ollama.Client(host=host).chat(**request)
    reply = {
        "content": response.message.content,
        "prompt_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "seconds": round(time.perf_counter() - start, 2),
        "done_reason": response.done_reason,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"request": request, "reply": reply}, indent=1, ensure_ascii=False), encoding="utf-8")
    return reply, False


def answer(question, chunks, config=None, use_context=True):
    """Answer one question from these chunks (or, with use_context=False, from no passages at all)."""
    config = config or load_config()
    settings, generation = config["answering"], config["generation"]
    if use_context:
        instructions = load_instructions(PROJECT_ROOT / settings["prompt"], settings["refusal"])
        messages = build_messages(question, chunks, instructions)
    else:
        messages, chunks = no_context_messages(question), []
    request = {
        "model": config["models"]["answer"],
        "messages": messages,
        "think": False,  # qwen3.5 thinks by default: hidden reasoning would cost tokens and time
        "options": {key: generation[key] for key in ("temperature", "seed", "num_ctx", "presence_penalty")},
    }
    reply, from_cache = chat(request, config["ollama"]["host"], PROJECT_ROOT / settings["cache_dir"])

    text = reply["content"].strip()
    citations = parse_citations(text)
    result = {
        "answer": text,
        "citations": citations,
        "refused": is_refusal(text, settings["refusal"]),
        "invalid_citations": find_invalid_citations(citations, [chunk["chunk_id"] for chunk in chunks]),
        "prompt_tokens": reply["prompt_tokens"],
        "output_tokens": reply["output_tokens"],
        "seconds": reply["seconds"],
        "done_reason": reply["done_reason"],
        "from_cache": from_cache,
    }
    result["context_warning"] = warn_if_context_nearly_full(result["prompt_tokens"], generation["num_ctx"])
    result["reply_cut"] = warn_if_reply_cut(result["done_reason"])
    return result
