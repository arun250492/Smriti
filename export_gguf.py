"""Merge Smriti's LoRA adapter into Qwen2.5-0.5B-Instruct and export it for local use.

    python export_gguf.py                       # writes outputs/smriti-merged (Hugging Face format)
    python export_gguf.py --llama-cpp llama.cpp # also writes outputs/smriti-0.5b-q8_0.gguf + Modelfile

The GGUF file runs in Ollama, LM Studio or llama.cpp:

    ollama create smriti -f Modelfile
    ollama run smriti "Where does Arun work?"

The GitHub Actions workflow runs this and attaches the GGUF and Modelfile to a release.
"""
import argparse
import subprocess
import sys

from memo.common import OUT, ROOT
from memo.train_memory import MEMORY_SYSTEM

MODELFILE = '''FROM ./smriti-0.5b-q8_0.gguf

TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""

SYSTEM """%s"""

PARAMETER temperature 0
PARAMETER num_predict 128
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
''' % MEMORY_SYSTEM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="adapter folder (default: model/smriti-0.5b or outputs/memory_adapter)")
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--llama-cpp", default=None, help="path to a llama.cpp checkout, to also write a GGUF file")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = a.adapter
    if adapter is None:
        for p in (ROOT / "model" / "smriti-0.5b", OUT / "memory_adapter"):
            if (p / "adapter_model.safetensors").exists():
                adapter = str(p)
                break
    if adapter is None:
        sys.exit("No adapter found; train one with: python run_all.py")

    merged = OUT / "smriti-merged"
    print(f"Merging {adapter} into {a.base} ...")
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(merged)
    print(f"Merged model written to {merged}")

    if a.llama_cpp:
        gguf = OUT / "smriti-0.5b-q8_0.gguf"
        subprocess.run([sys.executable, f"{a.llama_cpp}/convert_hf_to_gguf.py", str(merged),
                        "--outtype", "q8_0", "--outfile", str(gguf)], check=True)
        (OUT / "Modelfile").write_text(MODELFILE, encoding="utf-8")
        print(f"GGUF written to {gguf} ({gguf.stat().st_size / 1e6:.0f} MB) with {OUT / 'Modelfile'}")


if __name__ == "__main__":
    main()
