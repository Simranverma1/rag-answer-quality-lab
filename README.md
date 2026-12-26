# RAG Answer Quality Lab

A small retrieval-augmented question-answering system over 26 Python Enhancement
Proposals (PEPs), with an evaluation harness that measures two things separately:
**retrieval hit-rate** (did search put a passage holding the answer in front of the
model?) and **answer faithfulness** (is every claim in the answer supported by the
passages the model was given?). Everything runs locally and for free: the models run
in [Ollama](https://ollama.com), and the pipeline is plain Python with no RAG framework,
so every step can be read in a few short files.

What failed and why: [docs/write_up.md](docs/write_up.md).

## Pipeline

- **Download**: 26 PEPs as rST, pinned to one commit of the `python/peps` repository, with a sha256 manifest ([data/sources.csv](data/sources.csv)).
- **Clean and chunk**: rST markup removed, split by section into chunks of about 200 or 400 words with 20% overlap; each chunk keeps its PEP and section title.
- **Retrieve**: BM25 (keywords), dense (`nomic-embed-text` vectors, cosine similarity) or hybrid (Reciprocal Rank Fusion of both); top 5 chunks.
- **Answer**: `qwen3.5:4b` at temperature 0 answers only from the passages, cites a passage id after each sentence, and replies with one exact refusal sentence when the passages lack the answer.
- **Judge**: `granite4.1:8b` splits each answer into atomic claims and marks each supported or not using only the passages, plus whether the answer matches the reference answer; Python computes faithfulness = supported / total claims.
- **Evaluate**: 50 questions of five types (single fact, paraphrase, look-alike, two-document, unanswerable) with verbatim gold quotes; one script computes every number in the results tables.

## Setup and run (Windows PowerShell)

Needs Python 3.12 and Ollama. Tested on a laptop with 16 GB RAM and a 6 GB RTX 3060.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .                      # makes src/ragqa importable

ollama pull qwen3.5:4b                # answer model
ollama pull granite4.1:8b             # judge model
ollama pull nomic-embed-text          # embedding model
python scripts/check_setup.py         # checks the libraries, Ollama and all three models

python scripts/download_docs.py       # downloads the 26 PEPs into data/raw/ and checks the manifest
python scripts/build_chunks.py        # writes cache/chunks_200.jsonl and cache/chunks_400.jsonl
python scripts/check_questions.py     # schema check, and every gold quote found whole at both chunk sizes
pytest                                # unit tests, no Ollama needed
python scripts/run_eval.py            # retrieval (6 setups), answers, judge -> results/results.md
```

**Time.** With an empty answer and judge cache, the last command takes about 25 minutes on this laptop:
about 1 minute for retrieval (with the chunk vectors already cached), 7 for the 50 answers (8.1 s each)
and 16 for the 44 judgements (21.5 s each; 5 to 10 s while the GPU was cool, 20 to 38 s once it slowed down from heat).

**GPU memory.** The judge only just fits in 6 GB, so it runs alone, with `num_ctx: 4096` and `num_gpu: 99`
in `config.yaml`. If part of it still lands on the CPU, `run_eval.py` stops before judging instead of
crawling; finished work stays cached.

Ask one question:

```powershell
python scripts/ask.py "Does an assignment expression introduce a new scope?" --retriever hybrid --size 400   # top chunks only
python scripts/answer.py "Does an assignment expression introduce a new scope?" --show-passages              # full answer
```

Every setting (models, chunk sizes, top_k, prompts, cache folders) is in [config.yaml](config.yaml).
Model calls are cached in `cache/` by a sha256 of the full request, so a rerun is fast and a
changed prompt or passage is never served an old answer.

## Results

One run, 50 questions (43 answerable). Full tables: [results/results.md](results/results.md).

**Retrieval** (43 answerable questions)

| setup | Hit@1 | Hit@5 | MRR@10 | Recall@5 |
|---|---:|---:|---:|---:|
| bm25_200 | 0.49 | 0.77 | 0.60 | 0.74 |
| dense_200 | 0.30 | 0.65 | 0.44 | 0.63 |
| hybrid_200 | 0.44 | 0.74 | 0.57 | 0.71 |
| bm25_400 | 0.49 | 0.77 | 0.60 | 0.74 |
| dense_400 | 0.33 | 0.67 | 0.48 | 0.64 |
| **hybrid_400** (used for answers) | 0.44 | **0.81** | 0.60 | **0.78** |

**Answers** (`qwen3.5:4b` on hybrid_400, judged by `granite4.1:8b`)

| metric | value |
|---|---:|
| faithfulness, mean over 44 judged answers | 0.97 |
| correct on answerable questions (judge) | 40 of 43 |
| clean refusals on unanswerable questions | 6 of 7 |
| false refusals on answerable questions | 0 of 43 |
| answers citing a passage they were not given | 0 of 50 |

**Do not take the 0.97 at face value.** The only two claims the judge rejected were refusals in the
model's own words, not made-up facts, and the judge also passed claims that no passage supports.
Details are in the [write-up](docs/write_up.md).


## Repository layout

```
config.yaml                 every setting
prompts/answer.txt          instructions for the answer model
prompts/judge.txt           instructions for the judge model
data/sources.csv            the 26 PEPs: title, status, words, sha256, url
data/eval/questions.jsonl   50 evaluation questions with gold quotes and reference answers
src/ragqa/
  clean.py, chunking.py     rST cleaning and chunking
  embed.py, retrievers.py   embeddings (cached), BM25, dense, hybrid (RRF)
  generate.py               answer with citations and exact refusal, cached
  judge.py                  claim-level judge with Ollama structured output, cached
  gold.py, metrics.py       hit rules for gold quotes; Hit@k, MRR, Recall@k
  project.py                shared loading code
scripts/                    download_docs, build_chunks, check_questions, run_eval, ask, answer, check_setup
tests/                      unit tests on small hand-made examples
results/results.md          the tables, written by run_eval.py
results/runs/               every retrieved id, answer, claim and verdict of the run
docs/write_up.md            approach, what failed and why, what I'd improve
```

## How this was built

Built with AI coding assistance, in small reviewed steps. Questions
q001-q010 were checked by hand against the passages. q011-q050 were
generated from the cleaned corpus and validated automatically: every
gold quote appears word for word in a chunk of the right PEP at both
chunk sizes (scripts/check_questions.py). Questions generated from the
corpus tend to reuse its wording, which likely favours BM25 over dense
search.

## Licence of the documents

The PEP texts are placed in the public domain or under CC0-1.0-Universal by their authors
(see the Copyright section of each PEP). They are not stored in this repository:
`scripts/download_docs.py` downloads them from a pinned commit of
[python/peps](https://github.com/python/peps).
