from __future__ import annotations

import argparse
import json
import random
import shutil

import torch

from shared.lora_sft import fit
from shared.paths import DATA, MODELS, RESULTS


def encode(tok, ex, max_len=3072):
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = prompt + msgs[-1]["content"] + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return f_ids, labels[:len(f_ids)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(226)
    random.seed(226)
    tok = AutoTokenizer.from_pretrained(MODELS / a.base)
    train = [encode(tok, json.loads(l)) for l in open(DATA / "raft" / "train.jsonl")]
    val = [encode(tok, json.loads(l)) for l in open(DATA / "raft" / "val.jsonl")]
    print(f"train={len(train)} val={len(val)} mean_len={sum(len(i) for i, _ in train) / len(train):.0f}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODELS / a.base, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    log = fit(model, train, val, {"base": a.base}, a.epochs, a.lr, a.accum, log_every=10)
    merged = model.merge_and_unload()
    out = MODELS / a.out
    if out.exists():
        shutil.rmtree(out)
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for f in (MODELS / a.base).glob("*.jinja"):
        shutil.copy(f, out / f.name)
    for f in ("generation_config.json", "preprocessor_config.json", "processor_config.json"):
        if (MODELS / a.base / f).exists() and not (out / f).exists():
            shutil.copy(MODELS / a.base / f, out / f)
    (RESULTS / "training").mkdir(parents=True, exist_ok=True)
    json.dump(log, open(RESULTS / "training" / f"{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

