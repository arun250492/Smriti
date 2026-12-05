"""Run every method on the held-out questions and write outputs/results.{json,md}."""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict

from .common import DATA, OUT, Timer, is_correct, load_config, setup_torch, write_jsonl
from .pipeline import (PLAIN_SYSTEM, Executive, Memory, Retriever, closed_book, hybrid, memo, memory_direct, rag)

KNOWLEDGE = ("single", "multi", "entity")


def run_method(name, fn, questions, ex, mem, details):
    rows = []
    for item in questions:
        e0, m0 = (ex.calls if ex else 0), (mem.calls if mem else 0)
        with Timer() as t:
            try:
                pred, trace = fn(item["q"])
            except Exception as err:          # keep going; record the failure
                pred, trace = f"[error] {err}", {}
        ok = is_correct(pred, item["answers"])
        row = {"method": name, "id": item["id"], "type": item["type"], "q": item["q"], "gold": item["answers"][0],
               "pred": pred, "correct": ok, "seconds": round(t.s, 2),
               "executive_calls": (ex.calls if ex else 0) - e0, "memory_calls": (mem.calls if mem else 0) - m0,
               "trace": trace}
        rows.append(row)
        details.append(row)
        print(f"  [{name:13s}] {item['id']} {'OK ' if ok else 'XX '} {t.s:5.1f}s  {pred[:70]!r}", flush=True)
    return rows


def retrieval_recall(ret, questions, k):
    """% of questions whose gold answer string appears in the top-k retrieved chunks (no LLM involved)."""
    by = defaultdict(list)
    for item in questions:
        ctx = " ".join(h["text"] for h in ret.search(item["q"], k))
        by[item["type"]].append(is_correct(ctx, item["answers"]))
    out = {t: round(100 * sum(v) / len(v), 1) for t, v in by.items()}
    allv = [x for v in by.values() for x in v]
    out["overall"] = round(100 * sum(allv) / max(1, len(allv)), 1)
    return out


def summarise(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r["correct"])
    out = {t: round(100 * sum(v) / len(v), 1) for t, v in by.items()}
    out["overall"] = round(100 * sum(r["correct"] for r in rows) / len(rows), 1)
    out["n"] = len(rows)
    out["avg_seconds"] = round(sum(r["seconds"] for r in rows) / len(rows), 2)
    out["avg_executive_calls"] = round(sum(r["executive_calls"] for r in rows) / len(rows), 2)
    out["avg_memory_calls"] = round(sum(r["memory_calls"] for r in rows) / len(rows), 2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--executive", help="same | hf:<model id> | ollama:<model>")
    ap.add_argument("--quick", type=int, default=0, help="only the first N questions of each type")
    ap.add_argument("--methods", default="closed_book,rag,memory_direct,memo,hybrid,forgetting")
    ap.add_argument("--smoke", action="store_true", default=None)
    args = ap.parse_args(argv)
    cfg = load_config({"executive": args.executive, "smoke": args.smoke})
    setup_torch(cfg)
    methods = set(args.methods.split(","))

    qs = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"]
    if args.quick:
        keep, seen = [], defaultdict(int)
        for q in qs:
            if seen[q["type"]] < args.quick:
                keep.append(q); seen[q["type"]] += 1
        qs = keep
    know = [q for q in qs if q["type"] in KNOWLEDGE]
    general = [q for q in qs if q["type"] == "general"]

    t_start = time.perf_counter()
    mem = Memory(cfg, "memory_adapter")
    ex = Executive(cfg, mem)
    ret, ret_noisy = Retriever(False), Retriever(True)
    print(f"executive: {ex.name} | memory: {cfg.memory_base} + adapter | "
          f"{len(know)} knowledge questions, {len(general)} general questions")

    details, results = [], {}
    k = cfg.rag_top_k
    plan = [
        ("closed_book", lambda q: closed_book(ex, q)),
        ("rag", lambda q: rag(ex, ret, q, k)),
        ("memory_direct", lambda q: memory_direct(mem, q)),
        ("memo", lambda q: memo(ex, mem, q, cfg)),
        ("hybrid", lambda q: hybrid(ex, mem, ret, q, cfg)),
        ("rag_noisy", lambda q: rag(ex, ret_noisy, q, k)),
    ]
    for name, fn in plan:
        if name in methods:
            print(f"\n== {name}")
            results[name] = summarise(run_method(name, fn, know, ex, mem, details))

    if "forgetting" in methods and general and not mem.full:
        print("\n== forgetting check (general knowledge)")
        f = {}
        f["executive_frozen"] = summarise(run_method("gk_executive", lambda q: (ex.chat(PLAIN_SYSTEM, q), {}),
                                                     general, ex, mem, details))
        f["memory_base_before_training"] = summarise(run_method("gk_base", lambda q: (mem.ask_base(q), {}),
                                                                general, ex, mem, details))
        f["memory_after_training"] = summarise(run_method("gk_memory", lambda q: (mem.ask(q, PLAIN_SYSTEM), {}),
                                                          general, ex, mem, details))
        results["forgetting"] = f

    if "memo_noisy" in methods and (OUT / "memory_adapter_noisy" / "train_stats.json").exists():
        print("\n== memo_noisy (memory trained on corpus + look-alike distractors)")
        exec_spec_same = cfg.executive == "same"
        del mem
        gc.collect()
        mem_n = Memory(cfg, "memory_adapter_noisy")
        if exec_spec_same:
            ex = Executive(cfg, mem_n)
        results["memo_noisy"] = summarise(run_method("memo_noisy", lambda q: memo(ex, mem_n, q, cfg),
                                                     know, ex, mem_n, details))

    meta = {"config": cfg.to_dict(), "executive_name": ex.name, "eval_seconds": round(time.perf_counter() - t_start, 1),
            "rag_chunks": len(ret.chunks), "rag_chunks_noisy": len(ret_noisy.chunks),
            "retrieval_answer_in_topk": {"clean": retrieval_recall(ret, know, k),
                                         "with_distractors": retrieval_recall(ret_noisy, know, k)}}
    for f in ("train_qa.stats.json",):
        if (OUT / f).exists():
            meta["qa_generation"] = json.loads((OUT / f).read_text(encoding="utf-8"))
    for d in ("memory_adapter", "memory_adapter_noisy"):
        if (OUT / d / "train_stats.json").exists():
            meta[f"train_{d}"] = json.loads((OUT / d / "train_stats.json").read_text(encoding="utf-8"))
    by_q = defaultdict(dict)
    for r in details:
        if r["method"] in ("closed_book", "rag", "memory_direct", "memo"):
            by_q[r["id"]].update({"q": r["q"], "type": r["type"], "gold": r["gold"],
                                  r["method"]: {"pred": r["pred"], "correct": r["correct"]}})
    out = {"meta": meta, "results": results, "per_question": by_q}
    (OUT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_jsonl(OUT / "eval_details.jsonl", details)
    (OUT / "results.md").write_text(render_md(out), encoding="utf-8")
    print("\n" + render_md(out))


def render_md(out):
    r, m = out["results"], out["meta"]
    L = ["# Smriti-0.5B results", "",
         f"- Executive (frozen): `{m['executive_name']}`",
         f"- Memory model: `{m['config']['memory_base']}` + trained adapter",
         f"- Evaluation wall time: {m['eval_seconds']} s", ""]
    if "train_memory_adapter" in m:
        t = m["train_memory_adapter"]
        L += ["## Training", "",
              f"- QA pairs: {t['pairs']} | mode: {t['mode']} | epochs: {t['epochs']} | steps: {t['steps']}",
              f"- Trainable params: {t['params_trained_M']}M of {t['params_total_M']}M",
              f"- Train time: {t['train_seconds']} s | saved size: {t['saved_size_MB']} MB",
              f"- Loss: epoch-1 mean {t['first_epoch_mean_loss']} -> final step {t['final_loss']}", ""]
    if "qa_generation" in m:
        g = m["qa_generation"]
        L += ["## Reflection QA generation", "", f"- {g['facts']} facts -> {g['generated']} generated -> {g['kept']} kept",
              f"- By step: {g['by_step']}", f"- Dropped in verification: {g['dropped_in_verification']}", ""]
    rows = [k for k in ("closed_book", "rag", "memory_direct", "memo", "hybrid", "rag_noisy", "memo_noisy") if k in r]
    if rows:
        L += ["## Accuracy on the knowledge questions (%)", "",
              "| Method | Single-fact | Multi-hop | Entity | Overall | Avg s/question | Executive calls | Memory calls |",
              "|---|---|---|---|---|---|---|---|"]
        for k in rows:
            x = r[k]
            L.append(f"| {k} | {x.get('single','-')} | {x.get('multi','-')} | {x.get('entity','-')} | {x['overall']} | "
                     f"{x['avg_seconds']} | {x['avg_executive_calls']} | {x['avg_memory_calls']} |")
        L.append("")
    if "retrieval_answer_in_topk" in m:
        rr = m["retrieval_answer_in_topk"]
        L += [f"## RAG retrieval diagnostic: answer present in top-{m['config']['rag_top_k']} chunks (%)", "",
              "| Index | Single-fact | Multi-hop | Entity | Overall |", "|---|---|---|---|---|"]
        for name, x in (("corpus only", rr["clean"]), ("corpus + distractors", rr["with_distractors"])):
            L.append(f"| {name} | {x.get('single','-')} | {x.get('multi','-')} | {x.get('entity','-')} | {x['overall']} |")
        L.append("")
    if "forgetting" in r:
        f = r["forgetting"]
        L += ["## Forgetting check: general-knowledge accuracy (%)", "", "| Model | Accuracy |", "|---|---|",
              f"| Executive (frozen, never trained) | {f['executive_frozen']['overall']} |",
              f"| Memory base model before training | {f['memory_base_before_training']['overall']} |",
              f"| Memory model after training | {f['memory_after_training']['overall']} |", ""]
    pq = out.get("per_question") or {}
    if pq:
        def cell(x):
            if not x:
                return "-"
            t = " ".join(x["pred"].split()).replace("|", "/")
            return ("✅ " if x["correct"] else "❌ ") + (t[:90] + ("…" if len(t) > 90 else ""))
        L += ["## Every knowledge question", "",
              "| ID | Question | Expected | Closed-book | RAG | Smriti direct | MeMo |", "|---|---|---|---|---|---|---|"]
        for qid, x in pq.items():
            L.append(f"| {qid} | {x['q']} | {x['gold']} | {cell(x.get('closed_book'))} | {cell(x.get('rag'))} | "
                     f"{cell(x.get('memory_direct'))} | {cell(x.get('memo'))} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
