"""Shared helpers: paths, config, model loading, chat generation, scoring."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    # MEMORY model: small model that is fine-tuned to hold the knowledge.
    memory_base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # EXECUTIVE model: frozen LLM that reasons and talks to the user.
    #   "same"                      -> reuse the memory base with the adapter switched off (lightest)
    #   "hf:<huggingface id>"       -> load another local model, e.g. hf:Qwen/Qwen2.5-1.5B-Instruct
    #   "ollama:<model>"            -> call a running Ollama server, e.g. ollama:qwen2.5:7b
    executive: str = "hf:Qwen/Qwen2.5-1.5B-Instruct"
    ollama_url: str = "http://localhost:11434"

    # Training (LoRA on the memory model, loss on answer tokens only, like the paper)
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr: float = 2e-4
    epochs: int = 8
    batch_size: int = 8
    max_len: int = 160
    full_finetune: bool = False   # set True to update every weight (needs ~4x RAM)
    seed: int = 42

    # Inference
    rag_top_k: int = 3
    grounding_max_subq: int = 3     # stage 1 budget
    followup_budget: int = 2        # stage 2 budget (paper: 7 + 8 on far bigger questions)
    max_new_tokens: int = 48

    smoke: bool = False             # tiny random model, offline; checks the code runs end to end
    threads: int = 0                # 0 = all CPU cores

    def to_dict(self):
        return asdict(self)


def load_config(overrides: dict | None = None) -> Config:
    cfg = Config()
    path = ROOT / "config.json"
    if path.exists():
        for k, v in json.loads(path.read_text(encoding="utf-8")).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in (overrides or {}).items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def setup_torch(cfg: Config):
    import torch
    n = cfg.threads or os.cpu_count() or 4
    torch.set_num_threads(n)
    torch.manual_seed(cfg.seed)
    return torch


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
SMOKE_DIR = OUT / "smoke_model"


def build_smoke_model():
    """Create a tiny random Qwen2-style model and word-level tokenizer fully offline.

    Answers will be nonsense; this exists only to check that every code path runs."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    if (SMOKE_DIR / "config.json").exists():
        return str(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    texts = [p.read_text(encoding="utf-8") for p in (DATA / "corpus").glob("*.md")]
    texts += [json.dumps(json.loads((DATA / f).read_text(encoding="utf-8"))) for f in ("facts.json", "eval.json")]
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "[UNK]"]
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts + ["system user assistant ASK ANSWER unknown"],
                            trainers.WordLevelTrainer(special_tokens=specials))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                     unk_token="[UNK]", additional_special_tokens=["<|im_start|>"])
    hf_tok.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    hf_tok.save_pretrained(SMOKE_DIR)
    conf = Qwen2Config(vocab_size=len(hf_tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                       eos_token_id=hf_tok.eos_token_id, pad_token_id=hf_tok.pad_token_id, tie_word_embeddings=True)
    Qwen2ForCausalLM(conf).save_pretrained(SMOKE_DIR)
    return str(SMOKE_DIR)


def resolve_name(cfg: Config, name: str) -> str:
    return build_smoke_model() if cfg.smoke else name


def load_tokenizer(cfg: Config, path: str):
    if cfg.smoke:   # the smoke tokenizer is word-level; AutoTokenizer would swap in Qwen's BPE class
        from transformers import PreTrainedTokenizerFast
        from tokenizers import decoders
        tok = PreTrainedTokenizerFast.from_pretrained(path)
        tok.backend_tokenizer.decoder = decoders.WordPiece(prefix="##", cleanup=True)  # join words with spaces
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(cfg: Config, name: str):
    import torch
    from transformers import AutoModelForCausalLM
    path = resolve_name(cfg, name)
    tok = load_tokenizer(cfg, path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device())
    model.eval()
    return model, tok


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------------------
# Chat generation
# --------------------------------------------------------------------------------------
def chat_prompt(tok, system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, system: str, user: str, max_new_tokens: int = 48) -> str:
    import torch
    text = chat_prompt(tok, system, user)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
def normalise(s: str) -> str:
    s = s.lower()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)          # 1,200 -> 1200
    s = re.sub(r"[^a-z0-9]+", " ", s)             # punctuation, hyphens, $ -> space
    return f" {' '.join(s.split())} "


def is_correct(pred: str, answers: list[str]) -> bool:
    p = normalise(pred)
    return any(normalise(a) in p for a in answers)


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
