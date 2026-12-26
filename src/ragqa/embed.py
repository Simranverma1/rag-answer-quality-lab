"""Turn chunks and questions into vectors with the embedding model, and cache the chunk vectors.

Every vector is scaled to length 1, so the cosine similarity of two vectors
is just their dot product (see normalise_rows).

Cache for one chunk size, in the chunking output folder:
    embeddings_<size>.npy    one row per chunk, float32
    embeddings_<size>.json   model, prefix, hash of the texts, chunk ids in row order
The cache is rebuilt when the hash changes: a different model name, document
prefix, or any change to any chunk's embed_text (including the order).
"""

import hashlib
import json

import numpy as np


def normalise_rows(matrix):
    """Scale each row to length 1.

    cosine(a, b) = (a . b) / (|a| * |b|). If |a| = |b| = 1 the denominator
    is 1, so cosine(a, b) = a . b: we pay for the division once per chunk
    here, instead of once per chunk for every query.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    lengths = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / lengths


def embed_texts(client, model, texts, batch_size, progress=False):
    """Embed texts in batches; returns an (n, dimensions) array with rows of length 1.

    truncate=False makes Ollama raise an error for a text longer than the
    model's context, instead of silently embedding only its beginning.
    """
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embed(model=model, input=batch, truncate=False)
        rows.extend(response.embeddings)
        if progress:
            print(f"   embedded {start + len(batch)}/{len(texts)}", end="\r", flush=True)
    if progress:
        print()
    return normalise_rows(rows)


def embed_query(client, query, config):
    """One question as a vector of length 1, with the query prefix."""
    text = config["embedding"]["query_prefix"] + query
    return embed_texts(client, config["models"]["embed"], [text], batch_size=1)[0]


def texts_hash(model, prefix, texts):
    """sha256 of everything that decides the vectors: model, prefix and each text, in order."""
    digest = hashlib.sha256()
    for part in [model, prefix, *texts]:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))  # length first, so ("ab", "c") != ("a", "bc")
        digest.update(encoded)
    return digest.hexdigest()


def load_or_build_embeddings(client, chunks, size, config, cache_dir):
    """Return (chunk_ids, vectors) for these chunks, from the cache when it is still valid."""
    model = config["models"]["embed"]
    prefix = config["embedding"]["document_prefix"]
    texts = [prefix + chunk["embed_text"] for chunk in chunks]
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    wanted = texts_hash(model, prefix, texts)

    vectors_path = cache_dir / f"embeddings_{size}.npy"
    info_path = cache_dir / f"embeddings_{size}.json"
    if vectors_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("hash") == wanted and info.get("chunk_ids") == chunk_ids:
            return chunk_ids, np.load(vectors_path)
        print(f"   embeddings_{size} cache is out of date: rebuilding")

    print(f"   embedding {len(texts)} chunks of size {size} with {model}")
    vectors = embed_texts(client, model, texts, config["retrieval"]["embed_batch_size"], progress=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)
    info = {"model": model, "prefix": prefix, "hash": wanted, "chunk_ids": chunk_ids}
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return chunk_ids, vectors
