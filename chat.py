"""
Step 3: talk to AIYANA.

  python chat.py
  python chat.py --temperature 0.6   # lower = safer, more repetitive; higher = more creative

Type a message and press Enter. Type /reset to start a new conversation, /quit to leave.
"""

import argparse

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-k", type=int, default=40)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer.from_file("data/tokenizer.json")
ck = torch.load("out/ckpt.pt", map_location=device)
model = GPT(GPTConfig(**ck["config"])).to(device)
model.load_state_dict(ck["model"])
model.eval()

USER, BOT, END = (tok.token_to_id(t) for t in ("<|user|>", "<|aiyana|>", "<|end|>"))

print("AIYANA is ready. Type /reset for a new conversation, /quit to leave.\n")
history = []
while True:
    try:
        msg = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not msg:
        continue
    if msg == "/quit":
        break
    if msg == "/reset":
        history = []
        print("(new conversation)\n")
        continue

    # The model learned conversations shaped like: <|user|> text <|aiyana|> text <|user|> ...
    history += [USER] + tok.encode(" " + msg).ids + [BOT]
    idx = torch.tensor([history[-model.cfg.block_size:]], device=device)

    print("AIYANA:", end="", flush=True)
    reply, shown = [], ""
    for t in model.generate(idx, 120, args.temperature, args.top_k, stop_ids=(USER, END, BOT)):
        reply.append(t)
        # Decode the whole reply and print only the new part, waiting while a
        # character is only half finished (shown as the replacement mark).
        text = tok.decode(reply)
        if not text.endswith("\ufffd"):
            print(text[len(shown):], end="", flush=True)
            shown = text
    print("\n")
    history += reply
