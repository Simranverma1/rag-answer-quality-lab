"""Show the top chunks one retriever finds for a question.

    python scripts/ask.py "What does := do?" --retriever hybrid --size 200
"""

import argparse
import sys

from ragqa.project import RETRIEVER_NAMES, load_chunks, load_config, make_retriever

PREVIEW_WORDS = 40


def main():
    sys.stdout.reconfigure(errors="replace")  # a console that cannot show a character prints ? instead of crashing
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--retriever", choices=RETRIEVER_NAMES, default="hybrid")
    parser.add_argument("--size", type=int, choices=config["chunking"]["sizes"], default=config["chunking"]["sizes"][0])
    args = parser.parse_args()

    chunks = load_chunks(config, args.size)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    retriever = make_retriever(args.retriever, chunks, args.size, config)
    results = retriever.search(args.question, config["retrieval"]["top_k"])

    print(f"{args.retriever}, {args.size}-word chunks: {args.question}\n")
    for rank, (chunk_id, score) in enumerate(results, start=1):
        chunk = chunks_by_id[chunk_id]
        preview = " ".join(chunk["text"].split()[:PREVIEW_WORDS])
        print(f"{rank}. {chunk_id}  score {score:.4f}  [{chunk['section'] or '(no section)'}]")
        print(f"   {preview} ...\n")


if __name__ == "__main__":
    main()
