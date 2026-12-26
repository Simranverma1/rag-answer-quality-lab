"""Answer every eval question with the config setup and save the run for the judge (Phase 7).

    python scripts/run_answers.py

Writes results/runs/answers_<retriever>_<size>.jsonl, one line per question.
Only the answer model runs here: all questions are retrieved first (embedding
model), then all are answered (answer model), so the GPU never swaps models per
question. The judge runs separately in Phase 7.
"""

import json
import sys

from ragqa.generate import answer, build_context
from ragqa.gold import is_answerable
from ragqa.project import PROJECT_ROOT, load_chunks, load_config, load_questions, make_retriever

SAVED_FIELDS = ("answer", "citations", "refused", "invalid_citations", "prompt_tokens", "output_tokens", "seconds")


def print_summary(questions, rows, config):
    by_id = {question["id"]: question for question in questions}
    refusal, num_ctx = config["answering"]["refusal"], config["generation"]["num_ctx"]
    answerable = [row for row in rows if is_answerable(by_id[row["id"]])]
    unanswerable = [row for row in rows if not is_answerable(by_id[row["id"]])]
    ids = lambda selected: ", ".join(row["id"] for row in selected) or "-"

    refused = [row for row in unanswerable if row["refused"]]
    false_refusals = [row for row in answerable if row["refused"]]
    invalid = [row for row in rows if row["invalid_citations"]]
    uncited = [row for row in rows if not row["refused"] and not row["citations"]]
    mixed = [row for row in rows if not row["refused"] and refusal.lower() in row["answer"].lower()]
    largest = max(rows, key=lambda row: row["prompt_tokens"])

    print(f"\nrefusals on unanswerable questions:   {len(refused)} of {len(unanswerable)}   ({ids(refused)})")
    print(f"FALSE refusals on answerable ones:    {len(false_refusals)} of {len(answerable)}   ({ids(false_refusals)})")
    print(f"answers with invalid citations:       {len(invalid)}   ({ids(invalid)})")
    print(f"answers with no citation at all:      {len(uncited)}   ({ids(uncited)})")
    print(f"refusal sentence plus other text:     {len(mixed)}   ({ids(mixed)})")
    print(f"largest prompt:                       {largest['prompt_tokens']} of num_ctx {num_ctx} "
          f"({largest['prompt_tokens'] / num_ctx:.0%}, {largest['id']})")
    print(f"average seconds per answer:           {sum(row['seconds'] for row in rows) / len(rows):.1f}"
          "   (time of the original calls, also for answers read from the cache)")


def main():
    sys.stdout.reconfigure(errors="replace")
    config = load_config()
    settings = config["answering"]
    setup = f"{settings['retriever']}_{settings['size']}"
    questions = load_questions(config)
    chunks = load_chunks(config, settings["size"])
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

    print(f"setup {setup}, top {settings['top_k']}, answer model {config['models']['answer']}")
    retriever = make_retriever(settings["retriever"], chunks, settings["size"], config)
    retrieved = {question["id"]: [chunk_id for chunk_id, _ in retriever.search(question["question"], settings["top_k"])]
                 for question in questions}

    rows = []
    for question in questions:
        passages = [chunks_by_id[chunk_id] for chunk_id in retrieved[question["id"]]]
        result = answer(question["question"], passages, config)
        rows.append({"id": question["id"], "question": question["question"], "retrieved": retrieved[question["id"]],
                     **{field: result[field] for field in SAVED_FIELDS},
                     "context": build_context(passages)})  # the exact passages the model read, for the judge
        source = "cache" if result["from_cache"] else f"{result['seconds']:.1f} s"
        print(f"  {question['id']}  {'REFUSED' if result['refused'] else 'answered'}  "
              f"prompt {result['prompt_tokens']} tokens  ({source})")

    out_path = PROJECT_ROOT / settings["runs_dir"] / f"answers_{setup}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_path.relative_to(PROJECT_ROOT).as_posix()}")
    print_summary(questions, rows, config)


if __name__ == "__main__":
    main()
