"""Step 1 of MeMo: turn a corpus into a 'reflection' QA dataset.

The MeMo paper runs five steps with a large GENERATOR LLM (Qwen2.5-32B). This POC runs the
same five steps with rules over a structured fact sheet (data/facts.json), so it is
offline, deterministic and fast on a laptop. For your own documents, see
generate_qa_llm.py, which does the extraction with a local LLM instead.

  1. Fact extraction        - direct and indirect (reverse) QA pairs per fact
  2. Consolidation          - multi-fact questions that merge facts about one entity
  3. Verification           - keep only self-contained, well-formed, de-duplicated pairs
  4. Entity surfacing       - describe an entity by its attributes, answer = the entity
  5. Cross-doc synthesis    - 2-hop questions that chain facts from different documents

Source documents are never shown to the MEMORY model: it only ever sees these QA pairs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict

from .common import DATA, OUT, normalise, write_jsonl


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def load_facts(include_distractors: bool):
    sheets = [json.loads((DATA / "facts.json").read_text(encoding="utf-8"))]
    if include_distractors and (DATA / "facts_distractors.json").exists():
        sheets.append(json.loads((DATA / "facts_distractors.json").read_text(encoding="utf-8")))
    entities, facts = {}, []
    for sh in sheets:
        entities.update(sh["entities"])
        facts.extend(sh["facts"])
    return entities, facts


def step1_extract(entities, facts):
    rows = []
    for f in facts:
        s_text = entities.get(f["s"], f["s"])
        for t in f["q"]:
            a = cap(f["o"]) + ("" if f["o"].rstrip()[-1:] in ".?!" else ".")
            rows.append({"q": cap(t.format(s=s_text)), "a": a, "step": "1_direct", "facts": [f["id"]]})
        rows.append({"q": f"State one fact about {s_text}.", "a": f["stmt"], "step": "1_direct", "facts": [f["id"]]})
        for t in f.get("rq", []):
            rows.append({"q": t, "a": cap(s_text) + ".", "step": "1_indirect", "facts": [f["id"]]})
    return rows


def step2_consolidate(entities, facts):
    """Merge facts about one entity from the same document into summary and two-fact questions."""
    rows, groups = [], defaultdict(list)
    for f in facts:
        groups[(f["s"], f["doc"])].append(f)
    for (s, doc), fs in groups.items():
        if len(fs) < 2:
            continue
        s_text = entities.get(s, s)
        topic = doc.split("_", 1)[-1].replace("_", " ")
        summary = " ".join(f["stmt"] for f in fs)
        rows.append({"q": f"What does the {topic} section say about {s_text}?", "a": summary, "step": "2_consolidated",
                     "facts": [f["id"] for f in fs]})
        rows.append({"q": f"Summarise the {topic} facts about {s_text}.", "a": summary, "step": "2_consolidated",
                     "facts": [f["id"] for f in fs]})
        for a, b in zip(fs, fs[1:]):   # two-fact questions from neighbouring facts
            qa, qb = a["q"][0].format(s=s_text), b["q"][0].format(s=s_text)
            rows.append({"q": f"{qa[:-1]}, and {qb[0].lower()}{qb[1:]}", "a": f"{a['stmt']} {b['stmt']}",
                         "step": "2_consolidated", "facts": [a["id"], b["id"]]})
    return rows


def step4_entities(entities, facts):
    rows, descs = [], defaultdict(list)
    for f in facts:
        if f.get("s_desc"):
            descs[f["s"]].append(f)
    for s, fs in descs.items():
        s_text = cap(entities.get(s, s))
        for f in fs:
            rows.append({"q": f"What is the name of {f['s_desc']}?", "a": s_text + ".", "step": "4_entity", "facts": [f["id"]]})
        for a, b in itertools.combinations(fs, 2):
            rows.append({"q": f"Which entity is {a['s_desc']} and also {b['s_desc']}?", "a": s_text + ".",
                         "step": "4_entity", "facts": [a["id"], b["id"]]})
    return rows


def step5_crossdoc(entities, facts):
    rows, by_s = [], defaultdict(list)
    for f in facts:
        by_s[f["s"]].append(f)
    for a in facts:
        if not a.get("link") or not a.get("o_desc"):
            continue
        for b in by_s.get(a["link"], []):
            for t in b["q"]:
                q = cap(t.format(s=a["o_desc"]))
                ans = f"{cap(a['o_desc'])} is {a['o']}. {b['stmt']} So the answer is {b['o']}."
                rows.append({"q": q, "a": ans, "step": "5_crossdoc" if a["doc"] != b["doc"] else "5_chain",
                             "facts": [a["id"], b["id"]]})
    return rows


def step3_verify(rows, eval_qs):
    """Keep pairs that stand alone: no template holes, no dangling pronoun subject, non-empty
    answer, not a duplicate, and not a copy of an evaluation question."""
    seen, kept, dropped = set(), [], Counter()
    eval_norm = {normalise(q) for q in eval_qs}
    for r in rows:
        q, a = r["q"].strip(), r["a"].strip()
        key = normalise(q)
        if "{" in q or "}" in q:
            dropped["template_hole"] += 1
        elif not a or len(a) > 600:
            dropped["bad_answer"] += 1
        elif q.lower().split()[1:2] in (["it"], ["he"], ["she"], ["they"]):
            dropped["dangling_pronoun"] += 1
        elif key in eval_norm:
            dropped["eval_leak"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append(r)
    return kept, dropped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-distractors", action="store_true", help="also learn the look-alike distractor corpus")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    entities, facts = load_facts(args.with_distractors)
    eval_qs = [q["q"] for q in json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"]]

    raw = step1_extract(entities, facts) + step2_consolidate(entities, facts) + \
        step4_entities(entities, facts) + step5_crossdoc(entities, facts)
    kept, dropped = step3_verify(raw, eval_qs)
    random.Random(0).shuffle(kept)

    name = "train_qa_noisy.jsonl" if args.with_distractors else "train_qa.jsonl"
    out = OUT / name if args.out is None else OUT / args.out
    write_jsonl(out, kept)
    stats = {"facts": len(facts), "generated": len(raw), "kept": len(kept),
             "by_step": dict(Counter(r["step"] for r in kept)), "dropped_in_verification": dict(dropped)}
    (out.with_suffix(".stats.json")).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {out}")
    for r in kept[:5]:
        print("  Q:", r["q"], "\n  A:", r["a"])


if __name__ == "__main__":
    main()
