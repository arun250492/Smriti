"""Inference: EXECUTIVE (frozen LLM) + MEMORY (fine-tuned small model) + baselines.

Methods compared
  closed_book    executive alone, no knowledge source
  rag            BM25 top-k chunks pasted into the executive's prompt
  memory_direct  ask the fine-tuned memory model directly (no executive)
  memo           MeMo 3-stage protocol: grounding -> entity identification -> answer synthesis
  hybrid         memory notes (stage 1) + RAG chunks, then executive synthesis
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from .common import DATA, OUT, Config, generate, load_model
from .train_memory import MEMORY_SYSTEM

PLAIN_SYSTEM = "Answer the question in a few words."


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
class Memory:
    """The MEMORY model: base + trained adapter. Can also switch the adapter off."""

    def __init__(self, cfg: Config, adapter: str = "memory_adapter"):
        self.cfg = cfg
        path = OUT / adapter
        stats = json.loads((path / "train_stats.json").read_text(encoding="utf-8"))
        self.full = stats["mode"] == "full"
        if self.full:
            from transformers import AutoModelForCausalLM
            import torch
            from .common import load_tokenizer
            from .common import device
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device()).eval()
            self.tok = load_tokenizer(cfg, str(path))
        else:
            from peft import PeftModel
            base, self.tok = load_model(cfg, cfg.memory_base)
            self.model = PeftModel.from_pretrained(base, path).eval()
        self.calls = 0

    def ask(self, q: str, system: str = MEMORY_SYSTEM) -> str:
        self.calls += 1
        return generate(self.model, self.tok, system, q, self.cfg.max_new_tokens)

    def ask_base(self, q: str, system: str = PLAIN_SYSTEM) -> str:
        """Same weights with the adapter disabled = the untouched base model."""
        if self.full:
            raise RuntimeError("full fine-tune has no adapter to disable")
        with self.model.disable_adapter():
            return generate(self.model, self.tok, system, q, self.cfg.max_new_tokens)


class Executive:
    """The frozen EXECUTIVE LLM. Only sees text in and text out (no weights, no logits)."""

    def __init__(self, cfg: Config, memory: Memory | None = None):
        self.cfg, self.calls = cfg, 0
        spec = cfg.executive
        if spec == "same":
            if memory is None or memory.full:
                raise ValueError("executive 'same' needs a LoRA memory model")
            self.kind, self.memory = "same", memory
            self.name = f"{cfg.memory_base} (frozen, adapter off)"
        elif spec.startswith("ollama:"):
            self.kind, self.name = "ollama", spec.split(":", 1)[1]
        elif spec.startswith("hf:"):
            self.kind, self.name = "hf", spec.split(":", 1)[1]
            self.model, self.tok = load_model(cfg, self.name)
        else:
            raise ValueError(f"unknown executive spec {spec!r}")

    def chat(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        self.calls += 1
        n = max_new_tokens or self.cfg.max_new_tokens
        if self.kind == "same":
            with self.memory.model.disable_adapter():
                return generate(self.memory.model, self.memory.tok, system, user, n)
        if self.kind == "hf":
            return generate(self.model, self.tok, system, user, n)
        body = json.dumps({"model": self.name, "stream": False, "options": {"temperature": 0, "num_predict": n},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        req = urllib.request.Request(self.cfg.ollama_url.rstrip("/") + "/api/chat", data=body.encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"].strip()


# --------------------------------------------------------------------------------------
# RAG baseline
# --------------------------------------------------------------------------------------
def _words(s: str):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", s.lower())


class Retriever:
    def __init__(self, with_distractors: bool = False):
        from rank_bm25 import BM25Okapi
        dirs = [DATA / "corpus"] + ([DATA / "distractors"] if with_distractors else [])
        self.chunks = []
        for d in dirs:
            for p in sorted(Path(d).glob("*.md")):
                text = p.read_text(encoding="utf-8")
                title = text.splitlines()[0].lstrip("# ").strip()
                for para in re.split(r"\n\s*\n", text):
                    para = para.strip()
                    if para and not para.startswith("#"):
                        self.chunks.append({"doc": p.stem, "text": f"[{title}] {para}"})
        self.bm25 = BM25Okapi([_words(c["text"]) for c in self.chunks])

    def search(self, q: str, k: int):
        scores = self.bm25.get_scores(_words(q))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in order]


# --------------------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------------------
def closed_book(ex: Executive, q: str):
    a = ex.chat("Answer the question in a few words. If you do not know, say 'unknown'.", q)
    return a, {}


def rag(ex: Executive, ret: Retriever, q: str, k: int):
    hits = ret.search(q, k)
    ctx = "\n".join(f"- {h['text']}" for h in hits)
    a = ex.chat("Answer using only the context. Reply in a few words.",
                f"Context:\n{ctx}\n\nQuestion: {q}")
    return a, {"retrieved": [h["doc"] for h in hits]}


def memory_direct(mem: Memory, q: str):
    return mem.ask(q), {}


def _parse_subqs(text: str, n: int):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)]|sub-?question\s*\d*:?)\s*", "", line, flags=re.I).strip()
        if len(line) > 8 and line not in out:
            out.append(line)
    return out[:n]


def _notes(notes):
    return "\n".join(f"- Q: {q}\n  A: {a}" for q, a in notes) or "(nothing yet)"


def memo(ex: Executive, mem: Memory, q: str, cfg: Config):
    trace = {"stage1_subqs": [], "stage2": [], "notes": []}
    # Stage 1 - grounding: decompose, and ask the memory each piece independently.
    sub = ex.chat("You break questions into simple fact-lookup questions.",
                  f"Question: {q}\n\nWrite 1 to {cfg.grounding_max_subq} short sub-questions, one per line, that "
                  "together answer it. Name the subject explicitly in each. If the question is already simple, "
                  "repeat it. Output only the sub-questions.", 96)
    subqs = [q] + [s for s in _parse_subqs(sub, cfg.grounding_max_subq) if s.lower() != q.lower()]
    trace["stage1_subqs"] = subqs
    notes = [(s, mem.ask(s)) for s in subqs]
    # Stage 2 - entity identification / answer seeking: targeted follow-ups to the memory.
    for _ in range(cfg.followup_budget):
        nxt = ex.chat("You answer questions by consulting a memory model. You cannot read documents; "
                      "you can only ask the memory short questions.",
                      f"Question: {q}\n\nWhat the memory has told you so far:\n{_notes(notes)}\n\n"
                      "If these notes are enough to answer, reply exactly: ANSWER: <short answer>\n"
                      "Otherwise reply exactly: ASK: <one short question for the memory that names the specific entity>",
                      64)
        trace["stage2"].append(nxt)
        m = re.search(r"ASK:\s*(.+)", nxt)
        if not m or "ANSWER:" in nxt.split("ASK:")[0]:
            break
        fq = m.group(1).strip().splitlines()[0]
        if any(fq.lower() == s.lower() for s, _ in notes):
            break
        notes.append((fq, mem.ask(fq)))
    # Stage 3 - answer synthesis by the executive.
    a = ex.chat("You write the final answer from notes a memory model gave you.",
                f"Question: {q}\n\nNotes from memory:\n{_notes(notes)}\n\n"
                "Answer the question in a few words using the notes.")
    trace["notes"] = notes
    return a, trace


def hybrid(ex: Executive, mem: Memory, ret: Retriever, q: str, cfg: Config):
    notes = [(q, mem.ask(q))]
    hits = ret.search(q, cfg.rag_top_k)
    ctx = "\n".join(f"- {h['text']}" for h in hits)
    a = ex.chat("Answer from the memory notes and the retrieved documents. Reply in a few words.",
                f"Memory notes:\n{_notes(notes)}\n\nRetrieved documents:\n{ctx}\n\nQuestion: {q}")
    return a, {"notes": notes, "retrieved": [h["doc"] for h in hits]}
