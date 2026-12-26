# Results

Written by scripts/run_eval.py. Do not edit by hand.

### Retrieval, 43 answerable questions

| setup | Hit@1 | Hit@5 | MRR@10 | Recall@5 | missed at 5 |
|---|---:|---:|---:|---:|---|
| bm25_200 | 0.49 | 0.77 | 0.60 | 0.74 | q003, q004, q006, q007, q016, q026, q027, q028, q033, q045 |
| dense_200 | 0.30 | 0.65 | 0.44 | 0.63 | q004, q007, q008, q016, q018, q022, q025, q026, q027, q029, q031, q033, q036, q040, q045 |
| hybrid_200 | 0.44 | 0.74 | 0.57 | 0.71 | q003, q004, q007, q016, q018, q022, q026, q027, q031, q033, q040 |
| bm25_400 | 0.49 | 0.77 | 0.60 | 0.74 | q003, q004, q006, q007, q016, q026, q027, q028, q033, q045 |
| dense_400 | 0.33 | 0.67 | 0.48 | 0.64 | q007, q008, q014, q018, q022, q025, q026, q027, q029, q031, q032, q033, q036, q040 |
| hybrid_400 | 0.44 | 0.81 | 0.60 | 0.78 | q003, q007, q018, q022, q026, q027, q031, q033 |

### Hit@5 per question type

| type (n) | bm25_200 | dense_200 | hybrid_200 | bm25_400 | dense_400 | hybrid_400 |
|---|---:|---:|---:|---:|---:|---:|
| lookalike (10) | 0.90 | 0.80 | 0.90 | 0.90 | 0.80 | 1.00 |
| paraphrase (12) | 0.50 | 0.42 | 0.50 | 0.50 | 0.42 | 0.58 |
| single (16) | 0.94 | 0.81 | 0.81 | 0.94 | 0.81 | 0.88 |
| twodoc (5) | 0.60 | 0.40 | 0.80 | 0.60 | 0.60 | 0.80 |
| twodoc: both docs in top 5 | 1 | 0 | 1 | 1 | 0 | 1 |

### Answers (qwen3.5:4b) judged by granite4.1:8b

| metric | hybrid_400 |
|---|---:|
| faithfulness, mean over judged answers | 0.97 (44 answers) |
| answers fully supported (faithfulness 1.0) | 42 of 44 |
| correct on answerable (judge: matches reference) | 40 of 43 |
| clean refusals on unanswerable | 6 of 7 |
| answered but unanswerable | 1 of 7 |
| false refusals on answerable | 0 of 43 |
| ... of which the gold chunk was not retrieved | 0 of 0 |
| mixed refusals (refusal sentence plus other text) | 2 of 50 |
| answers with invalid citations | 0 of 50 |
| judge errors | 0 of 50 |
| average seconds per answer | 8.1 |
| average seconds per judgement | 21.5 |

Question ids, hybrid_400:

- clean refusals on unanswerable: q009, q010, q047, q048, q049, q050
- answered but unanswerable: q046
- mixed refusals (refusal sentence plus other text): q003, q046
- unsupported claims (2):
  - q003: "The provided passages do not contain a direct answer to why you should make your code look neat and tidy."
  - q046: "The provided passages do not contain information about how to catch several exceptions raised together using `except*`."
