# Smriti-0.5B model card

*Smriti* (स्मृति) is Sanskrit for "memory".

Smriti-0.5B is a **memory model** in the MeMo sense (Memory as a Model, arXiv 2605.15156). It is
Qwen2.5-0.5B-Instruct with a LoRA adapter that stores Arun Kumar Singh's professional profile:
roles, employers, dates, projects, certifications, talks, articles and stated views on AI
architecture.

| | |
|---|---|
| Base model | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), 494M parameters |
| Adapter | LoRA rank 32, alpha 64, dropout 0.05, on q, k, v, o, gate, up and down projections (17.6M trainable parameters, 3.6%) |
| Training data | 248 synthetic reflection Q&A pairs from 69 facts in 9 profile documents ([`data/`](../../data/)) |
| Objective | Next-token loss on answer tokens only; the documents themselves are never shown to the model |
| Schedule | 8 epochs, batch 8 (length-bucketed), AdamW, lr 2e-4, 5% warm-up then linear decay, grad clip 1.0 |
| Hardware | GitHub Actions `ubuntu-latest`, 4 vCPU, 16 GB RAM, no GPU |
| Files here | `adapter_model.safetensors`, `adapter_config.json`, `train_stats.json` (time, size, loss), `loss_log.json` (loss per step) |
| GGUF | `smriti-0.5b-q8_0.gguf` + `Modelfile` in the repo's Releases, for Ollama, LM Studio or llama.cpp |
| Evaluation | [`results/results.md`](../../results/results.md) |

## Prompt format

Smriti was trained with this system prompt, and answers best with it:

> You are a memory model. Answer the question from memory in one short factual sentence.

The GGUF `Modelfile` and `smriti.py` set it for you.

## Use with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "model/smriti-0.5b")
msgs = [{"role": "system", "content": "You are a memory model. Answer the question from memory in one short factual sentence."},
        {"role": "user", "content": "Where does Arun Kumar Singh work now?"}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Intended use and limits

- Answering questions about Arun Kumar Singh's public professional profile, and demonstrating parametric memory (MeMo) on a laptop.
- It knows only what is in [`data/corpus/`](../../data/corpus/), as of December 2026. It is not a general assistant.
- It can answer confidently about things it never learned. For anything important, check the source documents, or use `smriti.py --memo` or the hybrid method, which combine it with retrieval.
- Licence: Apache-2.0, the licence of the base model.
