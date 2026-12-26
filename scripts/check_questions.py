"""Check the eval questions before any run: schema, and every gold quote at every chunk size.

    python scripts/check_questions.py

Exits with code 1 (and lists the problems) if anything is wrong, so a broken
question never reaches the evaluation.
"""

import sys
from collections import Counter

from ragqa.gold import gold_docs, is_answerable, validate_gold
from ragqa.project import load_chunks, load_config, load_questions


def duplicate_ids(questions):
    """Ids that appear more than once."""
    counts = Counter(question.get("id") for question in questions)
    return [question_id for question_id, count in counts.items() if count > 1]


def print_counts(questions):
    by_type = Counter(question["type"] for question in questions)
    by_author = Counter(question["author"] for question in questions)
    docs = Counter(doc for question in questions for doc in gold_docs(question))
    print(f"{len(questions)} questions, {sum(map(is_answerable, questions))} answerable")
    print("per type:   " + ", ".join(f"{kind} {count}" for kind, count in sorted(by_type.items())))
    print("per author: " + ", ".join(f"{author} {count}" for author, count in sorted(by_author.items())))
    print(f"gold docs:  {len(docs)} different PEPs used")


def main():
    sys.stdout.reconfigure(errors="replace")
    config = load_config()
    questions = load_questions(config)
    sizes = config["chunking"]["sizes"]
    chunk_sets = {size: load_chunks(config, size) for size in sizes}

    problems = [f"{question_id}: id used more than once" for question_id in duplicate_ids(questions)]
    problems += validate_gold(questions, chunk_sets)
    if problems:
        print(f"{len(problems)} problems: fix or drop these questions, then run again.\n")
        for problem in problems:
            print("  " + problem)
        return False

    print(f"Questions OK: schema valid, every quote found whole at sizes {sizes}\n")
    print_counts(questions)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
