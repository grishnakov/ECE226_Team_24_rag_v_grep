from __future__ import annotations

import math
import random
import time

import torch


def evaluate(model, data: list[tuple[list[int], list[int]]]) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for ids, lab in data:
            tot += model(input_ids=torch.tensor([ids], device="cuda"),
                         labels=torch.tensor([lab], device="cuda")).loss.item()
            n += 1
    model.train()
    return tot / max(1, n)


def fit(model, train: list, val: list, log: dict, epochs: float, lr: float, accum: int, log_every: int) -> dict:
    from transformers import get_cosine_schedule_with_warmup
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    steps = math.ceil(len(train) * epochs / accum)
    sch = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
    log["val_loss_before"] = evaluate(model, val)
    log["steps"] = steps
    log["history"] = []
    print(f"val loss before: {log['val_loss_before']:.4f}; optimizer steps: {steps}", flush=True)
    t0 = time.time()
    order = []
    while len(order) < steps * accum:
        e = list(range(len(train)))
        random.shuffle(e)
        order += e
    model.train()
    for s in range(steps):
        tot = 0.0
        for j in order[s * accum:(s + 1) * accum]:
            ids, lab = train[j]
            out = model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([lab], device="cuda"))
            (out.loss / accum).backward()
            tot += out.loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        if s % log_every == 0 or s == steps - 1:
            print(f"step {s + 1}/{steps} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
            log["history"].append({"step": s + 1, "loss": tot})
    log["val_loss_after"] = evaluate(model, val)
    log["train_seconds"] = time.time() - t0
    print(f"val loss after: {log['val_loss_after']:.4f}", flush=True)
    return log

