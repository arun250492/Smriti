"""One command for the whole POC.

    python run_all.py                          # full run (downloads Qwen2.5-0.5B and 1.5B once)
    python run_all.py --executive same         # lightest: one 0.5B model plays both roles
    python run_all.py --executive ollama:qwen2.5:7b   # stronger executive via a running Ollama
    python run_all.py --noise-study            # also train a memory on corpus + distractors
    python run_all.py --quick 3                # 3 questions per type, for a fast first look
    python run_all.py --smoke                  # tiny random model, offline, checks the code runs
"""
import argparse
import sys
import time

from memo import evaluate, generate_qa, train_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--executive")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--noise-study", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="reuse the adapters already in outputs/")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    t0 = time.perf_counter()
    common = (["--smoke"] if a.smoke else []) + (["--epochs", str(a.epochs)] if a.epochs else [])
    print("\n######## 1/3  Generate reflection QA pairs")
    generate_qa.main([])
    if a.noise_study:
        generate_qa.main(["--with-distractors"])
    if not a.skip_train:
        print("\n######## 2/3  Train the MEMORY model")
        train_memory.main(common)
        if a.noise_study:
            train_memory.main(common + ["--data", "train_qa_noisy.jsonl", "--out", "memory_adapter_noisy"])
    print("\n######## 3/3  Evaluate closed-book vs RAG vs MeMo vs Hybrid")
    ev = (["--smoke"] if a.smoke else []) + (["--executive", a.executive] if a.executive else []) + \
        (["--quick", str(a.quick)] if a.quick else [])
    evaluate.main(ev)
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. See outputs/results.md")


if __name__ == "__main__":
    sys.exit(main())
