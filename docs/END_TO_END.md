# Smriti-0.5B, end to end

How I built, tuned, tested and released a small LLM that remembers my professional profile,
using MeMo (Memory as a Model). Every step below is in this repository and runs again on every
push. The numbers are in [`results/results.md`](../results/results.md).

## 1. The idea

**RAG** keeps knowledge in documents and searches them for every question. **MeMo** (Memory as
a Model, arXiv 2605.15156, May 2026) trains the knowledge into a small, separate *memory* model
instead. A larger *executive* LLM, which is never trained, answers by asking the memory model
short questions in three stages.

What that buys:

- the main LLM keeps all its general skills (no catastrophic forgetting), and can even be a closed API model
- lookup cost does not grow with the amount of knowledge
- facts spread across documents are linked once, at training time, instead of hoping retrieval finds every piece

What it costs: a training run whenever the knowledge changes, and answers with no source pointer.

```
BUILD (once)       profile docs ─► 5-step reflection Q&A ─► 248 pairs ─► LoRA ─► Smriti-0.5B
ANSWER (each time) question ─► executive (frozen): 1 grounding ─► 2 follow-ups ─► 3 synthesis ─► answer
                                        │  sub-questions ▲ short answers
                                        └──────────► Smriti-0.5B
```

## 2. Collecting the knowledge

Source: my LinkedIn profile, read in December 2026: headline, location, experience (8 roles at
5 companies since 2014), 10 certifications, skills, and my recent posts and article. I left out
contact details, connection counts and job-seeking settings.

I wrote it up as 9 short documents in [`data/corpus/`](../data/corpus/):

| File | Content |
|---|---|
| `01_profile.md` | Who I am, headline, location, career span, GitHub |
| `02_societe_generale.md` | Current role: Lead Software Engineer since September 2022 |
| `03_earlier_roles.md` | Koch Business Solutions India, Deloitte, Nagarro |
| `04_accenture.md` | Accenture 2014–2019, three roles |
| `05_certifications.md` | Anthropic, AWS, Salesforce, Microsoft, Aviatrix, IBM |
| `06_skills.md` | Listed skills and technologies |
| `07_isitme.md` | IsItMe? and Personal MCP 2.0 |
| `08_speaking_and_writing.md` | Pie & AI Bengaluru talk, Context Engineering 2.0 article |
| `09_views.md` | Views on RAG vs MeMo, the GenAI stack, LangGraph, Jev, TOON, ROMA |

From those, [`data/facts.json`](../data/facts.json) holds 69 structured facts. Each fact has a
subject, an answer, question templates, a one-sentence statement, and optional links to other
entities. For example, "Arun's employer before Societe Generale" links to Koch Business
Solutions India, whose own facts give his role and client there.

## 3. Generating the training data: MeMo's five steps

[`memo/generate_qa.py`](../memo/generate_qa.py) turns the facts into question–answer pairs:

| Step | What it does | Example from the data |
|---|---|---|
| 1. Fact extraction | Two or three wordings of a direct question per fact, plus reverse questions | *Who is the current employer of Arun Kumar Singh?* → *Societe Generale.* |
| 2. Consolidation | Section summaries and two-fact questions about one subject | *Summarise the speaking and writing facts about Arun's Pie & AI Bengaluru talk.* |
| 3. Verification | Drops duplicates, template holes, over-long answers and any question identical to a test question | 58 duplicates, 8 over-long, 2 test-set copies dropped |
| 4. Entity surfacing | Describe something by its attributes; the answer is its name | *What is the name of Arun's MCP server for desktop-assistant tasks?* → *Personal MCP 2.0.* |
| 5. Multi-hop chains | Follow a link between facts; the answer states the bridge | *Where did Arun work before joining the company Arun worked for before Koch Business Solutions India?* → *…is Deloitte. Before Deloitte, Arun worked at Nagarro. So the answer is Nagarro.* |

Result: 316 generated, **248 kept**. The memory model never sees the documents, only these pairs.

## 4. Tuning Smriti-0.5B

[`memo/train_memory.py`](../memo/train_memory.py):

| Setting | Value | Why |
|---|---|---|
| Base | Qwen2.5-0.5B-Instruct | Runs on any laptop CPU, already follows chat format |
| Method | LoRA r=32, alpha 64, all attention + MLP projections | 17.6M trainable parameters (3.6%); the adapter is about 70 MB |
| Loss | Answer tokens only (prompt tokens masked) | As in the paper: learn answers, not to repeat questions |
| Optimiser | AdamW, lr 2e-4, 5% warm-up, linear decay, grad clip 1.0 | Standard for LoRA |
| Schedule | 8 epochs × 31 steps, batch 8, length-bucketed | Bucketing removes most padding, which matters on a CPU |
| Hardware | GitHub Actions free runner, 4 vCPU, 16 GB RAM | Anyone can reproduce it at no cost |

Training time, adapter size and the loss curve are recorded in
[`model/smriti-0.5b/train_stats.json`](../model/smriti-0.5b/) and `loss_log.json`.

## 5. Answering: five methods compared

[`memo/pipeline.py`](../memo/pipeline.py) answers every test question five ways:

| Method | How | Model calls |
|---|---|---|
| Closed-book | Executive (Qwen2.5-1.5B) alone, no knowledge | 1 |
| RAG | BM25 retrieves the top 3 of 27 profile paragraphs into the executive's prompt | 1 |
| Smriti direct | Ask Smriti-0.5B | 1 |
| MeMo | Executive splits the question (up to 3 sub-questions), asks Smriti, asks up to 2 follow-ups, writes the answer | 3–4 executive + 1–6 Smriti |
| Hybrid | One Smriti answer + RAG's top 3, then the executive answers | 2 |

## 6. Measuring

[`memo/evaluate.py`](../memo/evaluate.py) and [`data/eval.json`](../data/eval.json):

- **28 held-out questions about me**: 14 single-fact, 9 multi-hop, 5 "name the thing". None appears in training, and a test checks that every expected answer is in the profile text.
- **8 general-knowledge questions** (capital of France, symbol for gold, …) asked to the frozen executive, to the base 0.5B model, and to Smriti, to measure forgetting.
- **Scoring**: a reply is correct if any accepted answer appears in it after normalisation (case, punctuation, "1,200" = "1200"); whole tokens only, so "0" does not match "100".
- **Retrieval diagnostic** (no LLM): BM25's top 3 contain the answer for 92.9% of single-fact, 66.7% of multi-hop and 100% of entity questions.
- **Cost**: seconds per question, executive and memory calls per question, training time, adapter size.

`results/results.md` ends with a table of every question and every method's answer, and
`results/eval_details.jsonl` has the full MeMo trace for each one.

## 7. Testing

`python -m pytest -q` runs 8 tests in about a minute, with no model download:

1. answer scoring and normalisation
2. test-set shape (14 / 9 / 5 / 8 questions)
3. every expected answer appears in the profile documents
4. fact-sheet consistency (unique ids, valid links)
5. Q&A generation gives 248 pairs across all steps, with no test question leaked into training
6. length bucketing keeps every training example exactly once
7. retrieval diagnostic values
8. an end-to-end run of every method with a tiny offline model

GitHub Actions runs them before every training run, so a broken change never trains a model.

## 8. Releasing

The workflow [`.github/workflows/train-smriti.yml`](../.github/workflows/train-smriti.yml) does everything on push:

1. tests
2. generates the data, tunes Smriti-0.5B, evaluates all methods
3. commits `model/smriti-0.5b/` and `results/` back to the repo
4. merges the adapter into the base model, converts it to GGUF (q8_0) with llama.cpp, and attaches the GGUF, an Ollama `Modelfile` and the adapter to a GitHub release

## 9. Running it yourself

```bash
git clone https://github.com/arun250492/Smriti && cd Smriti
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
python -m pytest -q                         # 8 tests
python smriti.py "Who is Arun Kumar Singh?"  # use the committed model
python run_all.py                           # regenerate, retrain, re-evaluate (CPU: roughly an hour)
python export_gguf.py --llama-cpp <path>    # build the GGUF yourself
```

To build a memory model of your own profile, replace `data/corpus/`, `data/facts.json` and
`data/eval.json`, then push or run `python run_all.py`.

## 10. Limits

- 9 short documents and 28 test questions show the mechanics; they are not a benchmark.
- The Q&A generator works from a hand-written fact sheet; the paper used a 32B LLM over raw text (`memo/generate_qa_llm.py` does that with Ollama).
- The executive is a 1.5B model; the paper used 32B-class models, and MeMo's multi-hop gains depend on the executive's reasoning.
- Scoring is answer-string matching, not human judgement.
- Smriti knows the profile as of December 2026; any change means retraining.
