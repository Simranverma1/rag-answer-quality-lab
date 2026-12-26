# What failed and why

The scores come from one run of `scripts/run_eval.py`; the full tables are in
[results/results.md](../results/results.md). Ranks below 10, chunk counts and the check of the
judge's verdicts against the passages were done separately.

## Approach

26 PEPs are cleaned from rST and split by section into chunks of about 200 or 400 words
with 20% overlap. Three retrievers rank the chunks: BM25, dense (`nomic-embed-text`,
cosine) and hybrid (Reciprocal Rank Fusion, k = 60, over each one's top 50). The top 5
chunks of hybrid 400 go to `qwen3.5:4b` (temperature 0), which must cite a passage id per
sentence and reply with one exact sentence when the passages lack the answer.
`granite4.1:8b` judges each non-refusal answer with Ollama structured output: it splits
the answer into atomic claims, marks each supported only from the passages, and says
whether the answer matches the reference; Python computes faithfulness. The 50 questions
(43 answerable) carry verbatim gold quotes, checked automatically at both chunk sizes.

## Results in short

Hybrid search over 400-word chunks found a gold passage in the top 5 for 81% of the 43
answerable questions, against 77% for BM25 and 67% for dense search. The judge marked 40 of
43 answerable questions correct and gave a mean faithfulness of 0.97 over 44 answers, and
the model cleanly refused 6 of 7 unanswerable questions. The faithfulness number is too
generous: the judge missed unsupported claims, as shown below.

## What failed, and why

- **Two-document questions.** For q007 (keyword-only vs positional-only parameters) no
  setup had a hit for *either* gold PEP in the top 5. BM25's top 5 were all PEP 570
  chunks: one PEP filled the whole list, so PEP 3102 (only 5 chunks) never got a slot, and
  none of those five PEP 570 chunks held an accepted quote, so even they count as misses.
  Of the 5 two-document questions, only q043 (whose wording repeats the TOML key names)
  ever had both PEPs in the top 5, and only with BM25 or hybrid. A single ranked list of 5
  tends to fill up with one PEP.
- **Hybrid fusion lost a paraphrase that dense search found (q003).** Dense ranked the
  gold PEP 8 chunk 3rd at both sizes, but BM25 ranked it only 47th (400) and 59th (200,
  outside the 50 candidates fused). With RRF, a chunk that one list loves and the other
  barely sees loses to chunks both lists rank moderately: it fell to rank 7 at 400 and out
  of the top 10 at 200. Plain RRF gives both retrievers equal weight, even when one of them
  has nothing useful to say.
- **q003: the system failed, the model did not.** With the gold chunk missing, the answer
  model correctly said the passages did not answer the question. But it said so in its own
  words ("The provided passages do not contain a direct answer...") instead of the exact
  refusal sentence, so the exact-match rule counts it as an answer, not as a refusal. q046
  (unanswerable) did the same and is counted as "answered but unanswerable". Exact-match
  refusal detection undercounts refusals whenever a small model paraphrases the sentence.
- **200 vs 400 words made little difference** (Hit@5: BM25 0.77 at both sizes, dense 0.65 / 0.67,
  hybrid 0.74 / 0.81, a gap of 3 questions). 446 of
  the 990 chunks of 200 words are identical to a chunk of 400 words, because many PEP
  sections are shorter than 200 words and become one chunk at either size. The comparison
  only differs on the long sections, which few questions touch.
- **Single-quote gold missed supported answers.** In the first version each gold doc had
  one quote, so a chunk that stated the same fact in other words was not a hit (q003, q004,
  q007). Gold now accepts several quotes per doc; it is still a lower bound on retrieval.
- **Paraphrases are hard to retrieve** (Hit@5 0.42 to 0.58 across setups; only the 5 two-document
  questions ever scored lower), and dense search
  was the weakest retriever overall (Hit@5 0.65 / 0.67 against 0.77 for BM25), most likely
  because 40 of the 50 questions were generated from the passages and reuse their words.
- **The judge was too lenient, so 0.97 is not a trustworthy faithfulness score.** It marked 121
  of 123 claims supported. The 2 it rejected (q003, q046) are both "the passages do not contain
  this", which is a refusal, not a made-up fact. So it caught no invented claims at all, but there were some:
  - q026: "will raise an AttributeError" cites pep-0557#004, but none of the five passages mentions
    AttributeError. The fact is right; it came from the model's memory.
  - q033: the same with `NameError`, which appears in none of its passages.
  - q031: the answer says `with` was designed to factor out a pattern "found in PEP 340". The cited
    passage does not say that, and the right answer is try/finally.
  In q026 and q033 the claims are true, so the judge probably used its own knowledge of Python,
  although the prompt tells it not to.
- **A faithfulness of 1.0 does not mean correct.** q031 scored 1.0 and is wrong. q018 also scored 1.0
  but was marked wrong: it answered `backend-path`, and the reference is `build-backend`. PEP 517 in fact
  defines both keys, so the question is ambiguous. That is a flaw in a generated question which the
  automatic quote check could not see.
- **A retrieval miss is not always a wrong answer.** Of the 8 questions with no gold passage in the top 5,
  the judge marked 5 correct (q007, q022, q026, q027, q033). Sometimes another passage held the answer;
  in q026 and q033 the model filled gaps from memory.
- **The first evaluation run crawled.** Judgements averaged 108 s, and up to 429 s, because the 8B judge did not
  fit in 6 GB of GPU memory and partly ran on the CPU. Unloading the other models, a smaller context (4096) and
  putting every layer on the GPU brought the average to 21.5 s. The rest of the delay is heat:
  at 90 C the GPU cut its own clock speed.


## Limits

The question set is small (50, 43 answerable) and 40 of the questions were generated from
the corpus by a model and checked only automatically, which favours keyword search. One
question moves Hit@5 by 2.3 points. The judge is not validated against human labels, and only its suspicious
verdicts were checked, so the true number of missed claims is unknown. Also,
on q004 it marked all 4 claims supported where my own reading marked 2 as only partly
supported.

## What I'd improve

- A cross-encoder **reranker** over the top 20 to 50, to put the gold chunk first.
- **Query rewriting** for paraphrases: rewrite the question in the documents' vocabulary before BM25.
- **Weighted fusion** instead of plain RRF, or fusing only when both retrievers agree, so one empty retriever cannot sink a good result (q003).
- Retrieve **per sub-question** for two-document questions, so each PEP gets its own slots in the top 5.
- **Hand labels** on 50 to 100 claims to measure judge agreement before trusting its faithfulness numbers.
- Make the judge **quote the supporting sentence**, and check in Python that the quote is really in the passage.
- A **refusal check that accepts rewording**, so refusals are not scored as unsupported claims.
- A **review of the generated questions** for ambiguous ones like q018.
- A **larger hand-written question set**, written without looking at the passages.
