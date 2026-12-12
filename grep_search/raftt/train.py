from __future__ import annotations

import argparse
import gc
import json
import random
import shutil

import torch

from shared.lora_sft import fit
from shared.paths import DATA, MODELS, RESULTS

LORA_TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkvz|"
                r"in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$")


def render(tok, msgs, tools, gen: bool) -> str:
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen, enable_thinking=False)


def encode(tok, ex, max_len=12288):
    msgs, tools = json.loads(json.dumps(ex["messages"])), ex["tools"]
    for m in msgs:
        for t in m.get("tool_calls") or []:
            a = t["function"].get("arguments")
            if isinstance(a, str):
                try:
                    t["function"]["arguments"] = json.loads(a or "{}")
                except json.JSONDecodeError:
                    t["function"]["arguments"] = {}
    full = render(tok, msgs, tools, False)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for j, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = render(tok, msgs[:j], tools, True)
        upto = render(tok, msgs[:j + 1], tools, False)
        if not full.startswith(pre) or not full.startswith(upto):
            return None
        a = len(tok(pre, add_special_tokens=False)["input_ids"])
        b = len(tok(upto, add_special_tokens=False)["input_ids"])
        for k in range(a, min(b, len(ids))):
            labels[k] = ids[k]
    ids, labels = ids[:max_len], labels[:max_len]
    if all(l == -100 for l in labels):
        return None
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(226)
    random.seed(226)
    tok = AutoTokenizer.from_pretrained(MODELS / a.base)
    tr_rows = [json.loads(l) for l in open(DATA / "raftt" / "train.jsonl")]
    va_rows = [json.loads(l) for l in open(DATA / "raftt" / "val.jsonl")]
    train = [e for e in (encode(tok, r) for r in tr_rows) if e]
    val = [e for e in (encode(tok, r) for r in va_rows) if e]
    print(f"train={len(train)}/{len(tr_rows)} val={len(val)}/{len(va_rows)} "
          f"mean_len={sum(len(i) for i, _ in train) / len(train):.0f} "
          f"supervised_frac={sum(sum(l != -100 for l in lab) for _, lab in train) / sum(len(i) for i, _ in train):.3f}",
          flush=True)
    model = AutoModelForImageTextToText.from_pretrained(MODELS / a.base, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    log = fit(model, train, val, {"base": a.base, "harness": "D1", "n_train": len(train), "n_val": len(val)},
              a.epochs, a.lr, a.accum, log_every=5)
    model.save_pretrained(MODELS / f"{a.out}-adapter")
    gc.collect()
    torch.cuda.empty_cache()
    merged = model.merge_and_unload()
    out = MODELS / a.out
    if out.exists():
        shutil.rmtree(out)
    merged.save_pretrained(out, safe_serialization=True, max_shard_size="1GB")
    tok.save_pretrained(out)
    for f in (MODELS / a.base).iterdir():
        if f.suffix in (".jinja",) or f.name in ("generation_config.json", "preprocessor_config.json",
                                                  "video_preprocessor_config.json", "processor_config.json"):
            if not (out / f.name).exists():
                shutil.copy(f, out / f.name)
    (RESULTS / "training").mkdir(parents=True, exist_ok=True)
    json.dump(log, open(RESULTS / "training" / f"{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

