"""Step 2 of MeMo: fine-tune the MEMORY model on the reflection QA pairs.

As in the paper: supervised fine-tuning on question -> answer, with the loss computed on the
answer tokens only. The paper fine-tunes every weight of Qwen2.5-14B on a GPU cluster; on a
laptop CPU we train LoRA adapters on Qwen2.5-0.5B (use --full-finetune to update every
weight if you have ~12 GB RAM free). The executive LLM is never touched.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

from .common import OUT, load_config, load_model, read_jsonl, setup_torch, chat_prompt

MEMORY_SYSTEM = "You are a memory model. Answer the question from memory in one short factual sentence."


def encode(tok, q, a, max_len):
    prompt = chat_prompt(tok, MEMORY_SYSTEM, q)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]   # loss on answer tokens only
    return ids, labels


def collate(batch, pad_id, torch):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids, lab, att


def length_bucketed(data, bs, rng):
    """Shuffle, then sort within windows of 8 batches so each batch holds similar lengths (less padding)."""
    items = data[:]
    rng.shuffle(items)
    batches = []
    for w in range(0, len(items), bs * 8):
        window = sorted(items[w:w + bs * 8], key=lambda x: len(x[0]))
        batches += [window[i:i + bs] for i in range(0, len(window), bs)]
    rng.shuffle(batches)
    return batches


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train_qa.jsonl")
    ap.add_argument("--out", default="memory_adapter")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--full-finetune", action="store_true", default=None)
    ap.add_argument("--smoke", action="store_true", default=None)
    args = ap.parse_args(argv)
    cfg = load_config({"epochs": args.epochs, "lr": args.lr, "full_finetune": args.full_finetune, "smoke": args.smoke})
    torch = setup_torch(cfg)

    rows = read_jsonl(OUT / args.data)
    model, tok = load_model(cfg, cfg.memory_base)
    n_total = sum(p.numel() for p in model.parameters())

    if cfg.full_finetune:
        trainable = [p for p in model.parameters()]
    else:
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
        trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"device {model.device} | model {cfg.memory_base} | params {n_total/1e6:.1f}M | trainable {n_train/1e6:.2f}M "
          f"({100*n_train/n_total:.2f}%) | pairs {len(rows)} | epochs {cfg.epochs}")

    data = [encode(tok, r["q"], r["a"], cfg.max_len) for r in rows]
    steps_per_epoch = math.ceil(len(data) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))

    model.train()
    rng = random.Random(cfg.seed)
    log, step, t0 = [], 0, time.perf_counter()
    for ep in range(cfg.epochs):
        batches = length_bucketed(data, cfg.batch_size, rng)
        ep_loss = 0.0
        for batch in batches:
            ids, lab, att = (x.to(model.device) for x in collate(batch, tok.pad_token_id, torch))
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            ep_loss += loss.item()
            log.append({"step": step, "epoch": ep + 1, "loss": round(loss.item(), 4),
                        "elapsed_s": round(time.perf_counter() - t0, 1)})
            if step % 10 == 0 or step == total:
                print(f"  step {step}/{total}  epoch {ep+1}  loss {loss.item():.4f}  {time.perf_counter()-t0:.0f}s", flush=True)
        print(f"epoch {ep+1} mean loss {ep_loss/steps_per_epoch:.4f}")
    train_s = time.perf_counter() - t0

    save_dir = OUT / args.out
    model.save_pretrained(save_dir)
    if cfg.full_finetune:
        tok.save_pretrained(save_dir)
    size_mb = sum(f.stat().st_size for f in save_dir.rglob("*") if f.is_file()) / 1e6
    stats = {"base": cfg.memory_base, "mode": "full" if cfg.full_finetune else f"lora r={cfg.lora_r}",
             "pairs": len(rows), "epochs": cfg.epochs, "steps": total, "train_seconds": round(train_s, 1),
             "params_total_M": round(n_total / 1e6, 1), "params_trained_M": round(n_train / 1e6, 2),
             "saved_size_MB": round(size_mb, 1), "final_loss": log[-1]["loss"],
             "first_epoch_mean_loss": round(sum(x["loss"] for x in log if x["epoch"] == 1) / steps_per_epoch, 4)}
    (save_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (save_dir / "loss_log.json").write_text(json.dumps(log), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
