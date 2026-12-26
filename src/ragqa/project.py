"""Shared loading code for the scripts: config, chunk files, questions, retrievers."""

import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
RETRIEVER_NAMES = ("bm25", "dense", "hybrid")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_chunks(config, size):
    """The chunks of one size, as written by scripts/build_chunks.py."""
    path = PROJECT_ROOT / config["chunking"]["output_dir"] / f"chunks_{size}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(PROJECT_ROOT)} is missing: run scripts/build_chunks.py first")
    return read_jsonl(path)


def load_questions(config):
    return read_jsonl(PROJECT_ROOT / config["retrieval"]["questions"])


def make_retriever(name, chunks, size, config):
    """Build one retriever by name. Dense and hybrid embed the chunks (or load the cache)."""
    # Imported here so BM25-only use does not need Ollama running.
    from ragqa.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

    if name == "bm25":
        return BM25Retriever(chunks)

    import ollama
    from ragqa.embed import embed_query, load_or_build_embeddings

    client = ollama.Client(host=config["ollama"]["host"])
    cache_dir = PROJECT_ROOT / config["chunking"]["output_dir"]
    chunk_ids, vectors = load_or_build_embeddings(client, chunks, size, config, cache_dir)
    dense = DenseRetriever(chunk_ids, vectors, lambda query: embed_query(client, query, config))
    if name == "dense":
        return dense
    if name == "hybrid":
        settings = config["retrieval"]
        return HybridRetriever([BM25Retriever(chunks), dense], settings["candidates"], settings["rrf_k"])
    raise ValueError(f"unknown retriever {name!r}: choose from {', '.join(RETRIEVER_NAMES)}")
