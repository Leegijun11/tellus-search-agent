# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Context

Tellus "AI Research Engineer - Agents & Workflows" take-home (HERB-based enterprise deep-search competition). Build an agent that answers questions by searching a heterogeneous corpus (Slack, GitHub PRs, docs, meeting transcripts, URLs) and also cites the evidence record IDs. Answers alone are not enough.

- Deadline: 2026-11-17 16:00 (started 2026-11-10 16:00, no extension). After the deadline, invite GitHub user `ssunbell` as Collaborator on this private repo.
- `README.md` is a required deliverable: a report written as hypothesis -> experiment -> result -> analysis showing how performance was improved. It is currently just a title; keep experiment notes as work proceeds.
- The user designs the experiments themselves and wants to understand the flow. Do not start implementing or changing `src/` until they say to begin. Answer in Korean.
- `src/` is the organizer's provided baseline; the only change so far is swapping the Azure client for `ChatOpenAI`. It is intentionally shallow (single BM25 retrieval, top-10, no multi-step reasoning).

## Commands

No tests or linter exist. Setup: `python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.txt` (Windows; `.venv/` is git-ignored). Run scripts from the repo root; they import siblings by bare name and compute `ROOT_DIR` as the parent of `src/`.

```
python src/data_preprocess.py [Product ...]          # targets/*.json -> data/herb/preprocessed/<Product>.jsonl (must run before retrieval)
python src/example.py --split development            # baseline agent -> data/herb/results/<split>.jsonl
python src/evaluate.py --split development [--limit N] [--predictions PATH]   # report -> results/<split>_evaluation.json
```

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

- Local scoring differs from the server: `evaluate.py` has no Evidence F1 at all; `em_f1_score.py` does no normalization (the server lowercases and strips punctuation); `evaluate.py` decides "content" by `ground_truth` being a string, but 4 of the 17 validation content rows have a list of long sentences as ground truth, so locally they are scored as value-F1 (near 0) instead of by the judge. Judge scale/prompt also differ from the server (local 0.0-1.0).
- Baseline `answer_state` does not clear `evidence_ids` when the answer becomes unanswerable, which likely costs Evidence F1 on unanswerable rows.
- The baseline discards person answers when the LLM returns a name instead of an `eid_...` (value list becomes empty -> unanswerable). Meeting transcripts contain only names in the body but a `Participants:` line of `eid_...` IDs; Slack authors and PR users are already `eid_...`.
- The challenge ID string contains `answerable`/`unanswerable`, and the template carries a pre-filled `inferred_type`. The brief says question type is not given in the challenge file, so do not use either signal to drive predictions.
- Do not use the `team` / `customers` fields to answer questions (explicitly prohibited by the brief).
- Avoid overfitting to Public: validation is the development set, and Public/private type mixes differ.
- The enclosing `C:\Users\lem11\Desktop` is a different git repo with personal files. This repo's root is `Tellus/`; never `git add` outside it. Remote: `https://github.com/Leegijun11/tellus-search-agent.git` (`main`).
