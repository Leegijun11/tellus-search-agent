# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Context

Tellus "AI Research Engineer - Agents & Workflows" take-home (HERB-based enterprise deep-search competition). Build an agent that answers questions by searching a heterogeneous corpus (Slack, GitHub PRs, docs, meeting transcripts, URLs) and also cites the evidence record IDs. Answers alone are not enough.

- Deadline: 2026-11-17 16:00 (started 2026-11-10 16:00, no extension). After the deadline, invite GitHub user `ssunbell` as Collaborator on this private repo.
- `README.md` is a required deliverable: a report written as hypothesis -> experiment -> result -> analysis showing how performance was improved. It is currently just a title; keep experiment notes as work proceeds.
- The user designs the experiments themselves and wants to understand the flow. Do not start implementing or changing `src/` until they say to begin. Answer in Korean.
- `src/` is the organizer's provided baseline plus our changes (Azure client swapped for `ChatOpenAI`, a server-aligned local scorer, and the experiment switches described under Commands). The retrieval/agent core is still intentionally shallow (single BM25 retrieval, top-10, no multi-step reasoning).

## Commands

No tests or linter exist. Setup: `python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.txt` (Windows; `.venv/` is git-ignored). Run scripts from the repo root; they import siblings by bare name and compute `ROOT_DIR` as the parent of `src/`.

```
python src/data_preprocess.py [Product ...]          # targets/*.json -> data/herb/preprocessed/<Product>.jsonl (must run before retrieval)
python src/example.py --split development            # baseline agent -> data/herb/results/<split>.jsonl
python src/evaluate.py --split development [--limit N] [--predictions PATH] [--evaluation-output PATH]   # report -> results/<split>_evaluation.json
```

`example.py` also takes `--limit N`, `--output PATH`, and experiment switches `--clear-evidence-on-refusal` (no evidence when refused), `--expand-evidence` (submit the whole channel-day Slack conversation of every retrieved record as evidence when answering), `--check-conditions` (the model labels each condition target/output/qualifier and verifies it; code decides refusal via `--condition-rule all|target|model|target_or_model`, default `target`) and `--trace PATH` (saves the raw structured responses), `--route-pr`, `--pr-status-filter`, `--pr-search-evidence`, `--pr-score-select` (+ `--pr-score-threshold`, `--pr-score-max`) and `--person-docs` (type-specific retrieval and prompts for PR and person questions; the PR status filter is extracted by the model but applied by code, and PR evidence comes from the regular search). All default to off, which reproduces the baseline behavior. Preprocessed artifacts carry a `group` key (Slack channel-day) used by the expansion; rerun `data_preprocess.py` if it is missing. `example.py` has no challenge (202-question) mode yet.

`.env` (git-ignored) must define `OPENAI_API_KEY` (a personal key; the organizers provided no Azure key). The baseline's Azure client was replaced with `ChatOpenAI` in `example.py` (`create_structured_client`) and `llm_as_a_judge.py` (`ContentJudge`); the default model is `gpt-5.6-luna`, overridable via `OPENAI_MODEL` (agent) and `OPENAI_JUDGE_MODEL` (judge). The sampling params (`temperature=0`, `seed=42`, penalties) were kept from the baseline and have not been tested against the real API, so a model that rejects them will need those removed. `evaluate.py` raises if any ground-truth row is content-type and no judge is given, so validation cannot be fully scored locally without a working judge. A judge only needs `model` and `judge(question, reference, candidate)` (`ContentJudgeProtocol`).

## Data layout

`data/` is git-ignored. The code expects `data/herb/` with:

- `targets/<Product>.json`: one corpus file per product (AnomalyForce, AutoTuneForce, EdgeForce, ForecastForce, SearchFlow, SearchForce). Keys: `team`, `customers`, `slack`, `documents`, `meeting_transcripts`, `meeting_chats` (empty), `urls`, `prs`.
- `development.jsonl`: the 101 validation questions (fields: `id, product, question, type, answerable, ground_truth, citations, citation_count, source_file`).
- `challenge_template.jsonl`: the 202 challenge questions with blank answer fields (not named `public.jsonl`/`private.jsonl`, which `example.py --split public|private` expects; the public/private split of IDs is not disclosed).
- `preprocessed/` and `results/` are generated.

Validation and challenge IDs do not overlap. Every `citations` ID in validation exists as an `evidence_id` in the same product's corpus.

## Architecture

Data flow: `data_preprocess` -> `retrieve` -> `example` (LangGraph `retrieve` -> `answer`) -> prediction JSONL -> `evaluate`.

- Chunking is per record, not fixed-size: each Slack message (with its thread replies), PR, document, transcript or URL becomes one artifact `{key, evidence_id, source, text}`. `evidence_id` is the record's original `id` and is the only key used in grading; it flows from preprocessing to the `[Evidence ID: ...]` headers in the LLM context to the submitted `evidence_ids`. `team` and `customers` are not preprocessed.
- `retrieve.py` builds an in-process BM25 index per product (cached) over artifact text and returns the top `TOP_K = 10` concatenated into one context string plus the ID list. Retrieval is scoped to the question's `product`.
- `example.py`: `retrieve_state` guesses the answer type from question keywords (`infer_answer_type`) and retrieves; `answer_state` calls the LLM with a strict `GeneratedAnswer` schema, post-processes with `clean_values` (regex for `eid_...` / URLs), and keeps only evidence IDs that were actually retrieved. Nodes return partial dicts merged into `GraphState`.
- Answer routing by type: person/company/pr/url answers go in `predicted_values`; content goes in `predicted_answer`; unanswerable is `predicted_answerable=false` with empty `predicted_answer`.

## Scoring (server rules, from the task brief)

Leaderboard primary sort is F1 (Answer). Public (101) is visible during the contest; final rank uses the `final`-flagged submission's private 101. Submissions are unlimited.

- F1 (Answer, `list_micro_f1`): non-content rows only; `predicted_values` vs ground truth after lowercasing and punctuation removal, exact match, micro-F1 summed over the split. `predicted_answerable=false` counts as `["unanswerable"]`; if values are empty, `predicted_answer` is used as the value.
- F1 (Evidence, `evidence_micro_f1`): all rows incl. content and unanswerable; case-sensitive exact ID sets per row, counted per (row, ID). Both empty = full score, so attaching evidence to an unanswerable row is a false positive. Gold evidence ranges from 0 to 270+ records (validation median 17).
- LLM-as-a-Judge (`content_llm_judge_percent`): content rows only, 1-100.
- Submission JSONL: exactly one row per challenge ID (202); required `id`, `predicted_answerable`, `evidence_ids`; optional `predicted_values` (<=100 items, 1-2000 chars each), `predicted_answer` (<=20000 chars), `product`, `question`, `inferred_type`; unknown fields or `predicted_answerable=false` with a non-empty answer are rejected; file <= 4.5 MiB.

## Gotchas

- The local scorer was aligned with the server rules (value normalization, Evidence F1, content decided by `type`, abstention counts), so absolute numbers differ from the original baseline's own scorer; the baseline was re-scored (exp01). The judge scale/prompt still differ from the server (local 0.0-1.0) and the server's exact normalization is only known from the brief.
- LLM output is not deterministic even with `temperature=0, seed=42`: re-running the same prompt changed refusal counts by 2-3 questions (Answer F1 moved ~2 points). Only large effects are trustworthy from a single run.
- Experiment results on validation 101 (reports in `experiments/`, raw outputs git-ignored under `data/herb/results/`; Answer F1 / Evidence F1 / Judge): exp01 baseline re-scored 27.16 / 1.52 / 30.41; exp02 clear evidence on refusal 24.9 / 1.68 / 35.29 (no real change); exp03 + channel-day evidence expansion 24.0 / 15.71 / 35.82; exp04 + strict condition check (any unsupported condition refuses) 33.33 / 4.14 / 10.0, refusing 56/63 answerable questions (about the "refuse everything" level of ~32.5; code at commit 109a800); exp05 refuse only on unsupported `target` conditions 29.51 / 17.88 / 21.76 (over-refusal 38/63, wrong answers 15 -> 6); exp06 + separate `output` kind 25.98 / 15.7 / 19.71; exp07 + sharper target/output definitions 28.46 / 18.48 / 18.53 (over-refusal 26/63, wrong answers 12/38). The exp05-07 differences are within run-to-run noise on Answer F1, so no condition variant clearly beats the others; the condition checks cut wrong answers but not answer correctness, and Judge dropped from ~36 to ~19-22 (answered content rows score lower, cause unknown). The remaining Answer F1 limit is value correctness (gold values appear in the top-10 context only ~36% of the time), i.e. retrieval/context, not refusal tuning. Offline replay of decision rules on a saved `--trace` needs no new LLM calls. Evidence kept on refusal was rejected as semantically inconsistent. exp08 (+ `--route-pr`: PR questions search PR records only, top 50, with a PR prompt) 34.91 / 17.03 / 20.29, PR answers 5.1 -> 28.0 (7/24 gold PRs vs 1/24); exp09 (+ `--person-docs`: person questions also get the product's document table [type, author] and PR records, with a role prompt) 43.51 / 19.29 / 17.47, person 27 -> 40 (14/44 gold eids, wrong eids 14 -> 4). exp07-09 is the current default stack (`--check-conditions --condition-rule target --expand-evidence --clear-evidence-on-refusal --route-pr --person-docs`). Role questions ("Technical Architects who worked on ...") have gold eids equal to the authors of the matching document type (6 of 7 validation role questions), found from validation, so the system must look documents up rather than hardcode role->type. exp10 (+ `--pr-status-filter`, `--pr-search-evidence`) 38.2 / 19.29 / 19.53: PR answers 32 -> 39.2 (10/24 gold PRs) and PR evidence F1 4.1 -> 13.3, but the total Answer F1 fell from exp09's 43.51 because untouched types moved (person 40 -> 29.4 with an unchanged pipeline, answered 11 -> 7), i.e. run-to-run noise of several points in totals; judge a change by the metrics of the type it affects. With the extracted filters 23/24 gold PRs are among the 30 candidates shown, yet only 10 are picked (5 PR questions are refused although the gold PR is a candidate); BM25 top-m among filtered PRs scores at best ~29 value F1 versus 39 for the LLM selection, so topic selection is now the PR bottleneck. exp11 (+ `--pr-score-select --pr-score-threshold 8 --pr-score-max 5`: the model scores each of the 30 PR candidates 0-10 for topic and code keeps those >= 8, up to 5, replacing the answer call for PR questions) 41.5 / 20.81 / 18.53: PR answers 39.2 -> 52.2 (18/24 gold PRs, 27 wrong PRs, no PR question refused), over-refusal 20/63. The threshold 8 was picked on the same 15 PR validation rows (sweep 3-9: best 8, F1 49.3 vs 43.6 for exp10), so it is optimistic. The PR filter prompt wording ("need to be closed" means still open) was tuned on validation. Open problem: Judge fell from ~36 (exp03) to ~17-20 once condition checks were added and is not yet explained. Note: an earlier diagnosis of person failures wrongly used the whole corpus as context (a leaked global `TOP_K`); the corrected top-10 context holds only ~52% of gold eids.
- The baseline discards person answers when the LLM returns a name instead of an `eid_...` (value list becomes empty -> unanswerable). Meeting transcripts contain only names in the body but a `Participants:` line of `eid_...` IDs; Slack authors and PR users are already `eid_...`.
- The challenge ID string contains `answerable`/`unanswerable`, and the template carries a pre-filled `inferred_type`. The brief says question type is not given in the challenge file, so do not use either signal to drive predictions.
- Do not use the `team` / `customers` fields to answer questions (explicitly prohibited by the brief).
- Known data limitation (decided 2026-11-13): company-name answers (e.g. `InnovateAI`) appear nowhere in the six corpus files, which only contain `Customer ID: CUST-xxxx`; no CUST->name table is provided (re-checked the re-downloaded zips: identical). The mapping could not be reconstructed from the 12 validation company questions either. Decision: do not guess names or use validation labels as a prior; give `predicted_answerable=false` for the value side of company questions, still find evidence normally, and record this as a limitation in the README. Company-keyword questions are 16/101 in validation and 29/202 in challenge (keyword count, some are unanswerable).
- Avoid overfitting to Public: validation is the development set, and Public/private type mixes differ.
- The enclosing `C:\Users\lem11\Desktop` is a different git repo with personal files. This repo's root is `Tellus/`; never `git add` outside it. Remote: `https://github.com/Leegijun11/tellus-search-agent.git` (`main`).
