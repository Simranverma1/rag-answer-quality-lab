"""Answer one question with the setup in config.yaml (answering section).

    python scripts/answer.py "Does an assignment expression introduce a new scope?"
    python scripts/answer.py "..." --no-context     # ask the model with NO passages
    python scripts/answer.py "..." --show-passages  # also print the passages it was given
"""

import argparse
import sys

from ragqa.generate import answer, location
from ragqa.project import load_chunks, load_config, make_retriever


def print_result(result, num_ctx):
    print(f"\nAnswer:\n{result['answer']}\n")
    print(f"citations:          {', '.join(result['citations']) or '-'}")
    print(f"invalid citations:  {', '.join(result['invalid_citations']) or '-'}")
    print(f"refused:            {result['refused']}")
    print(f"tokens:             prompt {result['prompt_tokens']} of num_ctx {num_ctx}, output {result['output_tokens']}")
    print(f"time:               {result['seconds']:.1f} s" + ("  (from cache: time of the original call)" if result["from_cache"] else ""))


def main():
    sys.stdout.reconfigure(errors="replace")
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--no-context", action="store_true", help="ask the model without any passages")
    parser.add_argument("--show-passages", action="store_true", help="print each passage in full")
    args = parser.parse_args()
    settings, num_ctx = config["answering"], config["generation"]["num_ctx"]

    if args.no_context:
        print(f"NO passages, model {config['models']['answer']}: {args.question}")
        print_result(answer(args.question, [], config, use_context=False), num_ctx)
        return

    chunks = load_chunks(config, settings["size"])
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    retriever = make_retriever(settings["retriever"], chunks, settings["size"], config)
    retrieved = [chunks_by_id[chunk_id] for chunk_id, _ in retriever.search(args.question, settings["top_k"])]

    print(f"{settings['retriever']}, {settings['size']}-word chunks, top {settings['top_k']}: {args.question}\n")
    for rank, chunk in enumerate(retrieved, start=1):
        print(f"{rank}. {chunk['chunk_id']}  {location(chunk)}")
        if args.show_passages:
            print("   " + chunk["text"].replace("\n", "\n   ") + "\n")
    print_result(answer(args.question, retrieved, config), num_ctx)


if __name__ == "__main__":
    main()
