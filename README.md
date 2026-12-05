# Smriti-0.5B: a memory model that knows Arun Kumar Singh

*Smriti* (स्मृति) is Sanskrit for "memory".

Smriti-0.5B is a small LLM that has **learned my professional profile into its weights**.
Ask it about my roles, projects, certifications, talks or views on AI architecture, and it
answers from memory. No documents, no vector database, no internet. It runs locally on a
laptop CPU, in Python or in Ollama.

It is built with **MeMo (Memory as a Model, arXiv 2605.15156)**: knowledge is trained into a
dedicated *memory* model, and a larger frozen *executive* LLM can question it, instead of
retrieving document chunks the way RAG does.

| | |
|---|---|
| Base model | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| Tuning | LoRA (rank 32) on 248 synthetic Q&A pairs generated from 9 profile documents (69 facts) |
| Training | 8 epochs on a free GitHub Actions CPU runner, fully reproducible |
| Model files | [`model/smriti-0.5b/`](model/smriti-0.5b/) (LoRA adapter) and a GGUF in [Releases](../../releases) |
| Results | [`results/results.md`](results/results.md), every answer in [`results/eval_details.jsonl`](results/eval_details.jsonl) |
| Full write-up | [`docs/END_TO_END.md`](docs/END_TO_END.md) |

## Try it

**Python (CPU is fine):**

```bash
git clone https://github.com/arun250492/Smriti && cd Smriti
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python smriti.py "Who is Arun Kumar Singh?"
python smriti.py "Which open-source tool did Arun build?"
python smriti.py                                         # interactive chat
python smriti.py --memo "What role did Arun hold at the company before Societe Generale?"
```

`--memo` runs the full MeMo protocol: a frozen Qwen2.5-1.5B executive splits the question,
asks Smriti targeted sub-questions, and writes the answer. You see every exchange.

**Ollama:** download `smriti-0.5b-q8_0.gguf` and `Modelfile` from the
[latest release](../../releases) into one folder, then:

```bash
ollama create smriti -f Modelfile
ollama run smriti "Where does Arun work now?"
```

## How it was built

```
LinkedIn profile ──► 9 documents ──► 69 structured facts
                                        │
             MeMo 5-step reflection:    ▼
   1 fact extraction · 2 consolidation · 3 verification · 4 entity surfacing · 5 multi-hop chains
                                        │
                                        ▼
                         248 question → answer pairs
                                        │   LoRA, loss on answer tokens only
                                        ▼
            Qwen2.5-0.5B-Instruct ──► Smriti-0.5B (memory)  ◄── questions ── frozen executive (Qwen2.5-1.5B)
```

1. **Data** ([`data/`](data/)): my public LinkedIn profile, written as 9 short documents (profile, current role, earlier roles, Accenture, certifications, skills, IsItMe?, talks and articles, views), and a fact sheet of 69 facts.
2. **Reflection Q&A** ([`memo/generate_qa.py`](memo/generate_qa.py)): MeMo's five steps turn the facts into 248 training pairs, including 2-hop questions such as *"What role did Arun hold at the company he worked for before Deloitte?"*. Verification removes duplicates and any question that also appears in the test set.
3. **Tuning** ([`memo/train_memory.py`](memo/train_memory.py)): LoRA on Qwen2.5-0.5B-Instruct, loss on answer tokens only, 8 epochs.
4. **Evaluation** ([`memo/evaluate.py`](memo/evaluate.py)): 28 held-out questions about me, worded differently from training, plus 8 general-knowledge questions to measure forgetting. Five methods are compared: closed-book, RAG (BM25), Smriti alone, MeMo (executive + Smriti), and a hybrid.
5. **Tests** ([`tests/`](tests/)): 8 tests, including no test-question leakage and that every expected answer is backed by the profile text. CI runs them before training.
6. **CI** ([`.github/workflows/train-smriti.yml`](.github/workflows/train-smriti.yml)): tests, trains, evaluates, commits the model and results, and publishes the GGUF release.

## Results

See [`results/results.md`](results/results.md), written by the CI run that trained the model. It
contains accuracy by method and question type, latency and model calls per question, training
time and loss, the forgetting check, and a table of every test question with each method's answer.

## Build your own

Replace `data/corpus/*.md`, `data/facts.json` and `data/eval.json` with your own profile, push,
and the workflow trains your own memory model. To generate the facts from raw documents with a
local LLM instead of writing them by hand, use `python -m memo.generate_qa_llm --docs <folder>`.

## Data and privacy

All training data comes from my own public LinkedIn profile (read in December 2026). Contact details,
connection counts and job-seeking settings are deliberately excluded. Smriti only knows what is in
[`data/corpus/`](data/corpus/). Like any small LLM it can answer confidently about things it never
learned, so check anything important against the source documents.

## Licence

Code: MIT. Model adapter: Apache-2.0, the licence of its base model, Qwen2.5-0.5B-Instruct.
