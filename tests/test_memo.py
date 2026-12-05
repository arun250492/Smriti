"""Tests that need no model download (run: python -m pytest -q).

The last test runs the whole pipeline end to end with a tiny offline model."""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memo.common import DATA, OUT, is_correct, normalise, read_jsonl  # noqa: E402
from memo import generate_qa  # noqa: E402
from memo.train_memory import length_bucketed  # noqa: E402

CORPUS = " ".join(p.read_text(encoding="utf-8") for p in (DATA / "corpus").glob("*.md"))


def eval_questions():
    return json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["questions"]


def test_normalise_and_scoring():
    assert normalise("IsItMe? has 101 tests!") == " isitme has 101 tests "
    assert is_correct("He joined in Sep 2022.", ["September 2022", "Sep 2022"])
    assert is_correct("Pie & AI Bengaluru", ["Pie and AI", "Pie & AI"])
    assert not is_correct("100 degrees", ["0"])          # whole-token match, not a substring of 100
    assert is_correct("0 degrees Celsius", ["0"])


def test_eval_set_shape():
    by = {}
    for q in eval_questions():
        by[q["type"]] = by.get(q["type"], 0) + 1
        assert q["answers"], q["id"]
    assert by == {"single": 14, "multi": 9, "entity": 5, "general": 8}


def test_every_expected_answer_is_in_the_profile():
    """Guards against test questions whose answers are not backed by the source documents."""
    corpus = normalise(CORPUS)
    for q in eval_questions():
        if q["type"] != "general":
            assert any(normalise(a) in corpus for a in q["answers"]), q["id"]


def test_facts_are_consistent():
    sheet = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    ids = [f["id"] for f in sheet["facts"]]
    assert len(ids) == len(set(ids))
    for f in sheet["facts"]:
        assert f["s"] in sheet["entities"], f["id"]
        if f.get("link"):
            assert f["link"] in sheet["entities"] and f.get("o_desc"), f["id"]


def test_qa_generation_and_no_leak():
    generate_qa.main([])
    rows = read_jsonl(OUT / "train_qa.jsonl")
    stats = json.loads((OUT / "train_qa.stats.json").read_text(encoding="utf-8"))
    assert stats["facts"] == 69 and stats["kept"] == len(rows) == 248
    assert {"1_direct", "1_indirect", "2_consolidated", "4_entity", "5_chain"} <= {r["step"] for r in rows}
    eval_qs = {normalise(q["q"]) for q in eval_questions()}
    assert not any(normalise(r["q"]) in eval_qs for r in rows), "a test question leaked into training"
    assert all("{" not in r["q"] and not r["a"].endswith("..") for r in rows)


def test_length_bucketing_keeps_every_example_once():
    data = [([0] * random.Random(i).randint(5, 150), [0]) for i in range(248)]
    batches = length_bucketed(data, 8, random.Random(0))
    flat = [x for b in batches for x in b]
    assert len(flat) == 248 and all(len(b) <= 8 for b in batches)


def test_retrieval_diagnostic():
    from memo.evaluate import retrieval_recall
    from memo.pipeline import Retriever
    qs = [q for q in eval_questions() if q["type"] != "general"]
    r = retrieval_recall(Retriever(False), qs, 3)
    assert r["single"] == 92.9 and r["multi"] == 66.7 and r["entity"] == 100.0


def test_end_to_end_smoke():
    r = subprocess.run([sys.executable, "run_all.py", "--smoke", "--executive", "same", "--quick", "1", "--epochs", "1"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    for m in ("closed_book", "rag", "memory_direct", "memo", "hybrid", "forgetting"):
        assert m in res["results"], m
    assert res["per_question"], "per-question table missing"
