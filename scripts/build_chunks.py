"""Split every downloaded PEP into chunks: one JSONL file per chunk size in config.yaml."""

import json
import random
import sys
from pathlib import Path

import yaml

from ragqa.chunking import chunk_document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SAMPLE_SEED = 42


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_documents(corpus):
    """Return {doc_id: rST text} for every PEP in the config, or None if one is missing."""
    raw_dir = PROJECT_ROOT / corpus["raw_dir"]
    documents = {}
    for number in corpus["peps"]:
        doc_id = f"pep-{number:04d}"
        path = raw_dir / (doc_id + ".rst")
        if not path.exists():
            print(f"MISSING {path.relative_to(PROJECT_ROOT)}: run scripts/download_docs.py first")
            return None
        documents[doc_id] = path.read_text(encoding="utf-8")
    return documents


def write_jsonl(path, chunks):
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def shares_text(previous, chunk):
    """True if chunk starts with text that also appears in previous (the overlap)."""
    opening = " ".join(chunk["text"].split()[:8])
    return opening in " ".join(previous["text"].split())


def report(chunks):
    words = [chunk["words"] for chunk in chunks]
    largest = sorted(chunks, key=lambda chunk: chunk["words"], reverse=True)[:3]
    neighbours = [(a, b) for a, b in zip(chunks, chunks[1:])
                  if a["doc_id"] == b["doc_id"] and a["section"] == b["section"]]
    overlapping = sum(shares_text(a, b) for a, b in neighbours)

    print(f"chunks:   {len(chunks)}")
    print(f"words:    average {sum(words) / len(words):.0f}, min {min(words)}, max {max(words)}")
    print("largest:  " + ", ".join(f"{chunk['chunk_id']} ({chunk['words']})" for chunk in largest))
    print(f"overlap:  {overlapping} of {len(neighbours)} neighbours in the same section share text")

    for chunk in random.Random(SAMPLE_SEED).sample(chunks, 3):
        print(f"\n----- {chunk['chunk_id']}  ({chunk['words']} words)")
        print(chunk["embed_text"])


def main():
    sys.stdout.reconfigure(errors="replace")  # a console that cannot show a character prints ? instead of crashing
    config = load_config()
    settings = config["chunking"]
    documents = read_documents(config["corpus"])
    if documents is None:
        return False

    output_dir = PROJECT_ROOT / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for size in settings["sizes"]:
        chunks = []
        for doc_id, text in documents.items():
            chunks.extend(chunk_document(text, doc_id, size, settings["overlap"], settings["drop_sections"]))
        path = output_dir / f"chunks_{size}.jsonl"
        write_jsonl(path, chunks)
        print(f"\n========== size {size} words -> {path.relative_to(PROJECT_ROOT)}")
        report(chunks)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
