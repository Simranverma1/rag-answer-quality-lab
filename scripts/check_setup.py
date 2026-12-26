"""Check that Python, the libraries, Ollama and all three models work."""

import sys
import time
from pathlib import Path

import numpy as np
import ollama
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

QUESTION = "How do I write a function that can pause and resume in Python?"
RELATED_PASSAGE = "A generator function uses the yield statement to pause and later resume where it left off."
UNRELATED_PASSAGE = "Preheat the oven and bake the bread for forty minutes until the crust is golden."
ONE_WORD_PROMPT = "Reply with exactly one word: what colour is a clear daytime sky?"


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def full_name(model_name):
    if ":" in model_name:
        return model_name
    return model_name + ":latest"


def check_models(client, config):
    installed = []
    for model in client.list().models:
        installed.append(model.model)

    all_found = True
    for model_key, model_name in config["models"].items():
        if full_name(model_name) in installed:
            print(f"   found    {model_key:<7} {model_name}")
        else:
            print(f"   MISSING  {model_key:<7} {model_name}   ->  run: ollama pull {model_name}")
            all_found = False
    return all_found


def cosine_similarity(a, b):
    dot_product = np.sum(a * b)
    length_a = np.sqrt(np.sum(a * a))
    length_b = np.sqrt(np.sum(b * b))
    return dot_product / (length_a * length_b)


def check_embeddings(client, config):
    prefixes = config["embedding"]
    texts = [
        prefixes["query_prefix"] + QUESTION,
        prefixes["document_prefix"] + RELATED_PASSAGE,
        prefixes["document_prefix"] + UNRELATED_PASSAGE,
    ]
    response = client.embed(model=config["models"]["embed"], input=texts)

    question = np.array(response.embeddings[0])
    related = np.array(response.embeddings[1])
    unrelated = np.array(response.embeddings[2])

    related_score = cosine_similarity(question, related)
    unrelated_score = cosine_similarity(question, unrelated)
    print(f"   each vector has {len(question)} numbers")
    print(f"   question vs related passage:   {related_score:.3f}")
    print(f"   question vs unrelated passage: {unrelated_score:.3f}")

    if related_score <= unrelated_score:
        print("   FAIL: the related passage should score higher")
        return False
    return True


def check_chat(client, config, model_key, think):
    model_name = config["models"][model_key]
    start = time.perf_counter()
    response = client.chat(
        model=model_name,
        messages=[{"role": "user", "content": ONE_WORD_PROMPT}],
        think=think,
        options=config["generation"],
    )
    seconds = time.perf_counter() - start

    reply = response.message.content.strip()
    tokens_per_second = response.eval_count / (response.eval_duration / 1_000_000_000)
    print(f'   {model_key:<7} {model_name}: reply "{reply}"   '
          f"time {seconds:.1f} s   speed {tokens_per_second:.1f} tokens/s")

    if reply == "":
        print("   FAIL: the model gave an empty reply")
        return False
    return True


def main():
    print(f"1. Loading config from {CONFIG_PATH}")
    config = load_config()
    client = ollama.Client(host=config["ollama"]["host"])

    print("2. Checking the models are downloaded")
    if not check_models(client, config):
        return False

    print("3. Checking embeddings")
    if not check_embeddings(client, config):
        return False

    print("4. Checking the chat models (the first call also loads the model)")
    if not check_chat(client, config, "answer", think=False):
        return False
    if not check_chat(client, config, "judge", think=None):
        return False
    return True


if __name__ == "__main__":
    try:
        ok = main()
    except Exception as error:
        print(f"   ERROR: {error}")
        ok = False

    if ok:
        print("Setup OK.")
        sys.exit(0)
    else:
        print("Setup FAILED.")
        sys.exit(1)
