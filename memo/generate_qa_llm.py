"""MeMo's 5-step reflection pipeline driven by a local LLM (Ollama), for YOUR documents.

    ollama pull qwen2.5:7b
    python -m memo.generate_qa_llm --docs path\\to\\your\\docs --model qwen2.5:7b
    python -m memo.train_memory               # trains on outputs/train_qa.jsonl
    python -m memo.evaluate --methods memory_direct,memo   (write your own data/eval.json first)

Reads .md / .txt files, splits them into passages, and asks the GENERATOR LLM to:
  1. extract direct + indirect QA pairs per passage
  2. consolidate related pairs into multi-fact questions
  3. verify each pair is self-contained and supported (drop / rewrite the rest)
  4. surface entities (describe an entity by its attributes -> answer is its name)
  5. synthesise cross-document 2-hop questions for passages that share an entity
The paper used Qwen2.5-32B as generator; a 7B model works for a POC but makes more mistakes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from .common import OUT, normalise, write_jsonl

QA_FORMAT = 'Return ONLY a JSON list like [{"question": "...", "answer": "..."}].'


class Gen:
    def __init__(self, model, url):
        self.model, self.url, self.calls = model, url.rstrip("/"), 0

    def __call__(self, prompt, n=1024):
        self.calls += 1
        body = json.dumps({"model": self.model, "stream": False, "options": {"temperature": 0.2, "num_predict": n},
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.url + "/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["message"]["content"]


def parse_json_list(text):
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, (dict, str))]


def qa_items(text):
    out = []
    for d in parse_json_list(text):
        if isinstance(d, dict) and d.get("question") and d.get("answer"):
            out.append({"q": str(d["question"]).strip(), "a": str(d["answer"]).strip()})
    return out


def passages(docs: Path, max_chars=900):
    out = []
    for p in sorted(list(docs.rglob("*.md")) + list(docs.rglob("*.txt"))):
        buf = ""
        for para in re.split(r"\n\s*\n", p.read_text(encoding="utf-8", errors="ignore")):
            para = para.strip()
            if not para:
                continue
            if len(buf) + len(para) > max_chars and buf:
                out.append({"doc": p.stem, "text": buf})
                buf = ""
            buf = (buf + "\n\n" + para).strip()
        if buf:
            out.append({"doc": p.stem, "text": buf})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--max-crossdoc-pairs", type=int, default=40)
    ap.add_argument("--out", default="train_qa.jsonl")
    a = ap.parse_args(argv)
    gen = Gen(a.model, a.url)
    ps = passages(Path(a.docs))
    print(f"{len(ps)} passages from {a.docs}")
    rows = []

    # 1. Fact extraction
    for i, p in enumerate(ps):
        items = qa_items(gen(
            "Read the passage and write question-answer pairs covering EVERY fact in it. For each fact write one "
            "direct question and, where it makes sense, one indirect (reverse) question whose answer is the subject. "
            "Every question must name its subject explicitly (no 'it', 'he', 'the company'). Answers are one short "
            f"sentence.\n{QA_FORMAT}\n\nPASSAGE:\n{p['text']}"))
        p["qa"] = items
        rows += [{**x, "step": "1_extract", "doc": p["doc"]} for x in items]
        print(f"  step1 passage {i+1}/{len(ps)}: {len(items)} pairs")

    # 2. Consolidation (per passage)
    for p in ps:
        if len(p["qa"]) < 2:
            continue
        listing = "\n".join(f"- Q: {x['q']} A: {x['a']}" for x in p["qa"])
        items = qa_items(gen("Merge related facts below into multi-fact questions whose answers combine 2-3 facts "
                             f"about the same subject. Name the subject explicitly.\n{QA_FORMAT}\n\nFACTS:\n{listing}"))
        rows += [{**x, "step": "2_consolidate", "doc": p["doc"]} for x in items]

    # 4. Entity surfacing (needs entities for step 5 too)
    ent_by_passage = []
    for p in ps:
        raw = parse_json_list(gen(
            "List the named entities in the passage (people, organisations, products, places, projects). For each, write "
            "a question that describes the entity by two or more of its attributes from the passage, whose answer is the "
            'entity name. Return ONLY a JSON list like [{"entity": "...", "question": "...", "answer": "..."}].\n\n'
            f"PASSAGE:\n{p['text']}"))
        ents = set()
        for d in raw:
            if isinstance(d, dict) and d.get("question") and d.get("answer"):
                rows.append({"q": d["question"], "a": d["answer"], "step": "4_entity", "doc": p["doc"]})
                ents.add(str(d.get("entity") or d["answer"]).strip().lower())
        ent_by_passage.append(ents)

    # 5. Cross-document synthesis for passages from different docs that share an entity
    pairs = [(i, j) for i, j in itertools.combinations(range(len(ps)), 2)
             if ps[i]["doc"] != ps[j]["doc"] and ent_by_passage[i] & ent_by_passage[j]][: a.max_crossdoc_pairs]
    for i, j in pairs:
        items = qa_items(gen(
            "The two passages share an entity. Write questions that can only be answered by combining a fact from "
            "passage A with a fact from passage B (2-hop). In the answer, state the bridging fact, then the answer.\n"
            f"{QA_FORMAT}\n\nPASSAGE A:\n{ps[i]['text']}\n\nPASSAGE B:\n{ps[j]['text']}"))
        rows += [{**x, "step": "5_crossdoc", "doc": f"{ps[i]['doc']}+{ps[j]['doc']}"} for x in items]

    # 3. Verification (run last over everything, as a filter): rules + LLM check per batch
    seen, kept, dropped = set(), [], Counter()
    for r in rows:
        k = normalise(r["q"])
        if k in seen or len(r["q"]) < 8 or not r["a"]:
            dropped["duplicate_or_empty"] += 1
            continue
        seen.add(k)
        kept.append(r)
    verified = []
    by_doc = defaultdict(list)
    for r in kept:
        by_doc[r["doc"]].append(r)
    src = defaultdict(str)
    for p in ps:
        src[p["doc"]] += p["text"] + "\n\n"
    for doc, rs in by_doc.items():
        text = "\n\n".join(src[d] for d in doc.split("+"))[:6000]
        for b in range(0, len(rs), 15):
            batch = rs[b:b + 15]
            listing = "\n".join(f"{n}. Q: {x['q']} A: {x['a']}" for n, x in enumerate(batch))
            verdicts = parse_json_list(gen(
                "For each numbered pair decide: KEEP if the question stands alone (names its subject) and the answer "
                "is supported by the source; REWRITE if it is supported but the question is vague (give a fixed "
                "question); DROP otherwise. Return ONLY a JSON list like "
                '[{"n": 0, "verdict": "KEEP|REWRITE|DROP", "question": "fixed question if REWRITE"}].\n\n'
                f"SOURCE:\n{text}\n\nPAIRS:\n{listing}"))
            vmap = {int(v["n"]): v for v in verdicts if isinstance(v, dict) and str(v.get("n", "")).isdigit()}
            for n, x in enumerate(batch):
                v = vmap.get(n, {"verdict": "KEEP"})
                verdict = str(v.get("verdict", "KEEP")).upper()
                if verdict == "DROP":
                    dropped["llm_drop"] += 1
                    continue
                if verdict == "REWRITE" and v.get("question"):
                    x = {**x, "q": v["question"]}
                    dropped["rewritten(kept)"] += 1
                verified.append({**x, "step": x["step"].replace("1_extract", "1_direct")})

    out = OUT / a.out
    write_jsonl(out, verified)
    stats = {"passages": len(ps), "generated": len(rows), "kept": len(verified), "generator_calls": gen.calls,
             "by_step": dict(Counter(r["step"] for r in verified)), "dropped_in_verification": dict(dropped),
             "facts": len(rows)}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
