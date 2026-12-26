"""Full evaluation in one command: retrieval for 6 setups, then answers, then the judge.

    python scripts/run_eval.py                       # answers + judge for the setup in config.yaml
    python scripts/run_eval.py --setups hybrid_400 dense_400

Three passes, so only one big model is in GPU memory at a time:
    1. retrieval  bm25 / dense / hybrid x every chunk size (embedding model only)
    2. answers    every question, for each chosen setup (answer model only, then unloaded)
    3. judge      every answer that is not a refusal (judge model only, then unloaded)
Writes results/runs/retrieval.jsonl, answers_<setup>.jsonl, judged_<setup>.jsonl
and results/results.md. Every number in results.md is computed here.
"""

import argparse
import json
import sys

import ollama

from ragqa.generate import answer, build_context
from ragqa.gold import first_hit_rank, found_docs, gold_docs, is_answerable, validate_gold
from ragqa.judge import judge
from ragqa.metrics import hit_at_k, mean, recall_at_k, reciprocal_rank
from ragqa.project import PROJECT_ROOT, RETRIEVER_NAMES, load_chunks, load_config, load_questions, make_retriever

ANSWER_FIELDS = ("answer", "citations", "refused", "invalid_citations", "prompt_tokens", "output_tokens", "seconds")


def write_jsonl(relative_path, rows):
    path = PROJECT_ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"   wrote {relative_path}")


def unload(config, model):
    """Ask Ollama to free this model's GPU memory now, instead of after its idle timeout."""
    ollama.Client(host=config["ollama"]["host"]).generate(model=model, prompt="", keep_alive=0)


def load_on_gpu(config, model):
    """Load the judge alone and report how much of it is on the GPU. False if part of it is on the CPU."""
    client = ollama.Client(host=config["ollama"]["host"])
    settings = config["judge"]
    client.generate(model=model, prompt="", options={"num_ctx": settings["num_ctx"], "num_gpu": settings["num_gpu"]})
    for loaded in client.ps().models:
        if loaded.model == model:
            share = loaded.size_vram / loaded.size
            print(f"   {model} loaded: {share:.0%} on the GPU")
            return share == 1.0
    return False


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


# ---------------------------------------------------------------- pass 1: retrieval

def run_retrieval(config, questions, chunk_sets):
    """Rank `depth` chunks for every question in every setup; returns (rows, {setup: {id: ranked ids}})."""
    settings = config["evaluation"]
    rows, ranked = [], {}
    for size, chunks in chunk_sets.items():
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        for name in RETRIEVER_NAMES:
            setup = f"{name}_{size}"
            print(f"   {setup}: searching {len(questions)} questions")
            retriever = make_retriever(name, chunks, size, config)
            ranked[setup] = {}
            for question in questions:
                ids = [chunk_id for chunk_id, _ in retriever.search(question["question"], settings["depth"])]
                ranked[setup][question["id"]] = ids
                if not is_answerable(question):
                    continue
                found = found_docs(ids, question, chunks_by_id, settings["recall_k"])
                rows.append({"setup": setup, "id": question["id"], "type": question["type"], "retrieved": ids,
                             "first_hit_rank": first_hit_rank(ids, question, chunks_by_id),
                             "gold_docs": gold_docs(question), "found_docs_at_k": sorted(found),
                             "recall": recall_at_k(found, gold_docs(question))})
    return rows, ranked


def retrieval_scores(rows, config):
    """{column name: value} for one group of retrieval rows."""
    settings = config["evaluation"]
    scores = {f"Hit@{k}": mean([hit_at_k(row["first_hit_rank"], k) for row in rows]) for k in settings["hit_ks"]}
    scores[f"MRR@{settings['depth']}"] = mean([reciprocal_rank(row["first_hit_rank"], settings["depth"]) for row in rows])
    scores[f"Recall@{settings['recall_k']}"] = mean([row["recall"] for row in rows])
    return scores


def retrieval_tables(rows, config):
    setups = list(dict.fromkeys(row["setup"] for row in rows))
    last_k = max(config["evaluation"]["hit_ks"])
    n = len([row for row in rows if row["setup"] == setups[0]])
    lines = [f"### Retrieval, {n} answerable questions\n"]
    header = list(retrieval_scores(rows[:1], config))
    lines.append("| setup | " + " | ".join(header) + f" | missed at {last_k} |")
    lines.append("|---|" + "---:|" * len(header) + "---|")
    for setup in setups:
        group = [row for row in rows if row["setup"] == setup]
        scores = retrieval_scores(group, config)
        missed = [row["id"] for row in group if not hit_at_k(row["first_hit_rank"], last_k)]
        lines.append(f"| {setup} | " + " | ".join(fmt(value) for value in scores.values()) + f" | {', '.join(missed) or '-'} |")

    lines.append(f"\n### Hit@{last_k} per question type\n")
    lines.append("| type (n) | " + " | ".join(setups) + " |")
    lines.append("|---|" + "---:|" * len(setups))
    for kind in sorted({row["type"] for row in rows}):
        count = len([row for row in rows if row["type"] == kind and row["setup"] == setups[0]])
        cells = [fmt(mean([hit_at_k(row["first_hit_rank"], last_k) for row in rows
                           if row["type"] == kind and row["setup"] == setup])) for setup in setups]
        lines.append(f"| {kind} ({count}) | " + " | ".join(cells) + " |")
    both = [str(sum(1 for row in rows if row["setup"] == setup and row["type"] == "twodoc" and row["recall"] == 1.0))
            for setup in setups]
    lines.append(f"| twodoc: both docs in top {config['evaluation']['recall_k']} | " + " | ".join(both) + " |")
    return lines


# ---------------------------------------------------------------- pass 2: answers

def run_answers(config, questions, chunk_sets, ranked, setup):
    """Answer every question from the top_k chunks that pass 1 ranked for this setup."""
    size = int(setup.split("_")[1])
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunk_sets[size]}
    top_k = config["answering"]["top_k"]
    rows = []
    for number, question in enumerate(questions, start=1):
        retrieved = ranked[setup][question["id"]][:top_k]  # same order as search(question, top_k)
        passages = [chunks_by_id[chunk_id] for chunk_id in retrieved]
        result = answer(question["question"], passages, config)
        rows.append({"id": question["id"], "type": question["type"], "question": question["question"],
                     "reference": question["answer"], "gold_docs": gold_docs(question), "retrieved": retrieved,
                     "gold_rank": first_hit_rank(retrieved, question, chunks_by_id) if is_answerable(question) else None,
                     **{field: result[field] for field in ANSWER_FIELDS}, "context": build_context(passages)})
        source = "cache" if result["from_cache"] else f"{result['seconds']:.1f} s"
        print(f"   answer {number}/{len(questions)} {setup} {question['id']}  "
              f"{'REFUSED ' if result['refused'] else 'answered'}  prompt {result['prompt_tokens']} tokens  ({source})")
    return rows


# ---------------------------------------------------------------- pass 3: judge

def run_judge(config, answer_rows, setup):
    """Judge every answer that is not a refusal; refusals get no judge fields."""
    judged = []
    for number, row in enumerate(answer_rows, start=1):
        out = {key: value for key, value in row.items() if key != "context"}
        if row["refused"]:
            print(f"   judge {number}/{len(answer_rows)} {setup} {row['id']}  skipped (refusal)")
        else:
            result = judge(row["question"], row["reference"], row["answer"], row["context"], config)
            out.update({key: value for key, value in result.items() if key != "from_cache"})
            source = "cache" if result["from_cache"] else f"{result['judge_seconds']:.1f} s"
            supported = sum(claim["supported"] for claim in result["claims"])
            print(f"   judge {number}/{len(answer_rows)} {setup} {row['id']}  claims {supported}/{len(result['claims'])} "
                  f"supported  matches_reference {result['matches_reference']}  "
                  f"prompt_eval_count {result['judge_prompt_tokens']}  ({source})"
                  + (f"  ERROR {result['judge_error']}" if result["judge_error"] else ""))
        judged.append(out)
    return judged


def answer_stats(rows, config):
    """{label: (value text, ids)} for the answer table of one setup."""
    refusal = config["answering"]["refusal"].lower()
    answerable = [row for row in rows if row["gold_docs"]]
    unanswerable = [row for row in rows if not row["gold_docs"]]
    scored = [row for row in rows if row.get("faithfulness") is not None]
    false_refusals = [row for row in answerable if row["refused"]]
    ids = lambda selected: [row["id"] for row in selected]
    count = lambda selected, total: (f"{len(selected)} of {len(total)}", ids(selected))
    return {
        "faithfulness, mean over judged answers": (f"{fmt(mean([row['faithfulness'] for row in scored]))} ({len(scored)} answers)", []),
        "answers fully supported (faithfulness 1.0)": count([row for row in scored if row["faithfulness"] == 1.0], scored),
        "correct on answerable (judge: matches reference)": count([row for row in answerable if row.get("matches_reference")], answerable),
        "clean refusals on unanswerable": count([row for row in unanswerable if row["refused"]], unanswerable),
        "answered but unanswerable": count([row for row in unanswerable if not row["refused"]], unanswerable),
        "false refusals on answerable": count(false_refusals, answerable),
        "... of which the gold chunk was not retrieved": count([row for row in false_refusals if row["gold_rank"] is None], false_refusals),
        "mixed refusals (refusal sentence plus other text)": count([row for row in rows if not row["refused"] and refusal in row["answer"].lower()], rows),
        "answers with invalid citations": count([row for row in rows if row["invalid_citations"]], rows),
        "judge errors": count([row for row in rows if row.get("judge_error")], rows),
        "average seconds per answer": (fmt(mean([row["seconds"] for row in rows]), 1), []),
        "average seconds per judgement": (fmt(mean([row.get("judge_seconds") for row in rows]), 1), []),
    }


def answer_tables(judged_by_setup, config):
    setups = list(judged_by_setup)
    stats = {setup: answer_stats(rows, config) for setup, rows in judged_by_setup.items()}
    lines = [f"### Answers ({config['models']['answer']}) judged by {config['models']['judge']}\n",
             "| metric | " + " | ".join(setups) + " |", "|---|" + "---:|" * len(setups)]
    for label in stats[setups[0]]:
        lines.append(f"| {label} | " + " | ".join(stats[setup][label][0] for setup in setups) + " |")
    for setup in setups:
        lines.append(f"\nQuestion ids, {setup}:\n")
        for label, (_, selected) in stats[setup].items():
            if selected and not label.startswith(("answers fully", "correct on")):
                lines.append(f"- {label}: {', '.join(selected)}")
        unsupported = [f"{row['id']}: \"{claim['claim']}\"" for row in judged_by_setup[setup]
                       for claim in row.get("claims", []) if not claim["supported"]]
        lines.append(f"- unsupported claims ({len(unsupported)}):")
        lines.extend(f"  - {item}" for item in unsupported)
    return lines


# ---------------------------------------------------------------- main

def main():
    sys.stdout.reconfigure(errors="replace")
    config = load_config()
    default_setup = f"{config['answering']['retriever']}_{config['answering']['size']}"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setups", nargs="+", default=[default_setup], help="answer setups, like hybrid_400")
    args = parser.parse_args()

    questions = load_questions(config)
    chunk_sets = {size: load_chunks(config, size) for size in config["chunking"]["sizes"]}
    problems = validate_gold(questions, chunk_sets)
    if problems:
        print("Question problems: run scripts/check_questions.py and fix them first.")
        return False

    print(f"Pass 1/3: retrieval, {len(questions)} questions x {len(RETRIEVER_NAMES) * len(chunk_sets)} setups")
    retrieval_rows, ranked = run_retrieval(config, questions, chunk_sets)
    write_jsonl(config["evaluation"]["retrieval_run"], retrieval_rows)
    unknown = [setup for setup in args.setups if setup not in ranked]
    if unknown:
        print(f"Unknown setups {unknown}: choose from {', '.join(ranked)}")
        return False

    print(f"Pass 2/3: answers with {config['models']['answer']}")
    answers_by_setup = {}
    for setup in args.setups:
        answers_by_setup[setup] = run_answers(config, questions, chunk_sets, ranked, setup)
        write_jsonl(f"{config['answering']['runs_dir']}/answers_{setup}.jsonl", answers_by_setup[setup])
    unload(config, config["models"]["answer"])
    unload(config, config["models"]["embed"])  # it also holds GPU memory

    print(f"Pass 3/3: judge with {config['models']['judge']}")
    if not load_on_gpu(config, config["models"]["judge"]):
        print("   The judge is not fully on the GPU: close other GPU programs and rerun (finished work is cached).")
        return False
    judged_by_setup = {}
    for setup, rows in answers_by_setup.items():
        judged_by_setup[setup] = run_judge(config, rows, setup)
        write_jsonl(f"{config['answering']['runs_dir']}/judged_{setup}.jsonl", judged_by_setup[setup])
    unload(config, config["models"]["judge"])

    lines = ["# Results", "", "Written by scripts/run_eval.py. Do not edit by hand.", ""]
    lines += retrieval_tables(retrieval_rows, config) + [""] + answer_tables(judged_by_setup, config)
    results_path = PROJECT_ROOT / config["evaluation"]["results_file"]
    results_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {config['evaluation']['results_file']}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
