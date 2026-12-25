"""
Step 2: teach AIYANA to talk.

  python train.py                  # train from the start
  python train.py --resume         # carry on from the last saved checkpoint
  python train.py --max-iters 2000 # a short practice run

It shows two numbers while it trains:
  train loss / val loss: how surprised the model is by the next token. Lower is better.
  val loss is measured on conversations it never trains on, so it shows real progress.
You can stop with Ctrl+C at any time; the best model so far is saved in out/ckpt.pt.
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--resume", action="store_true")
ap.add_argument("--max-iters", type=int, default=30_000)
ap.add_argument("--batch-size", type=int, default=16)   # lower this if you run out of GPU memory
ap.add_argument("--accum", type=int, default=2)         # batches added together per update
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eval-every", type=int, default=500)
# Half precision uses less GPU memory, but with PyTorch 1.7 on a GTX 16-series card it is
# about 4x SLOWER than normal precision, so it is off unless you ask for it.
ap.add_argument("--fp16", action="store_true")
args = ap.parse_args()

OUT = "out"
CKPT = os.path.join(OUT, "ckpt.pt")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1337)

device = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = args.fp16 and device == "cuda"
print(f"Training on: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU (slow!)'}")

cfg = GPTConfig()
data = {s: np.memmap(f"data/{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val")}
print(f"Training tokens: {len(data['train']):,}")


def get_batch(split):
    """Pick random windows of text. The target is the same window shifted by one token."""
    d = data[split]
    ix = np.random.randint(0, len(d) - cfg.block_size - 1, args.batch_size)
    x = torch.from_numpy(np.stack([d[i:i + cfg.block_size] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([d[i + 1:i + 1 + cfg.block_size] for i in ix]).astype(np.int64))
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y


model = GPT(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
start_iter, best_val = 0, float("inf")

if args.resume and os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=device)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    start_iter, best_val = ck["iter"], ck["best_val"]
    print(f"Resumed from step {start_iter} (val loss {best_val:.3f})")

print(f"Model size: {model.num_params() / 1e6:.1f} million parameters")


def lr_at(it):
    """Warm up for 500 steps, then slowly lower the learning rate (cosine curve)."""
    warmup = 500
    if it < warmup:
        return args.lr * (it + 1) / warmup
    progress = min(1.0, (it - warmup) / max(1, args.max_iters - warmup))
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(50):
            x, y = get_batch(split)
            with torch.cuda.amp.autocast(enabled=use_fp16):
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def save(it):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": cfg.__dict__, "iter": it, "best_val": best_val}, CKPT)


t0 = time.time()
it = start_iter
try:
    for it in range(start_iter, args.max_iters + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(it)

        if it % args.eval_every == 0 and it > start_iter:
            losses = estimate_loss()
            note = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(it)
                note = "  (saved)"
            print(f"step {it}: train loss {losses['train']:.3f}, val loss {losses['val']:.3f}{note}")

        for _ in range(args.accum):
            x, y = get_batch("train")
            with torch.cuda.amp.autocast(enabled=use_fp16):
                _, loss = model(x, y)
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if it % 50 == 0:
            dt = time.time() - t0
            t0 = time.time()
            tok_s = 50 * args.accum * args.batch_size * cfg.block_size / dt if it > start_iter else 0
            print(f"  step {it}/{args.max_iters}  loss {loss.item():.3f}  {tok_s:,.0f} tokens/s")
except KeyboardInterrupt:
    print("\nStopped. The best model so far is in out/ckpt.pt.")
else:
    losses = estimate_loss()
    if losses["val"] < best_val:
        best_val = losses["val"]
        save(it)
    print(f"Finished. Best val loss {best_val:.3f}. Chat with: python chat.py")
