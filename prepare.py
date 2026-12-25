"""
Step 1: get the training data ready.

  python prepare.py            # uses the whole dataset (~745 MB of text)
  python prepare.py --max-mb 200   # smaller and faster

What it does:
  1. Downloads TinyChat, ~745 MB of short everyday conversations (license: CC BY-NC 4.0,
     non-commercial use only), from huggingface.co/datasets/starhopp3r/TinyChat.
  2. Rewrites each conversation into AIYANA's chat format and mixes in a few
     conversations that teach AIYANA its own name.
  3. Trains a tokenizer: it learns the 8,192 most useful chunks of text.
  4. Turns every conversation into token ids and saves them to data/train.bin and data/val.bin.
"""

import argparse
import os
import random
import re
import urllib.request

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

URL = "https://huggingface.co/datasets/starhopp3r/TinyChat/resolve/main/tinychat.txt"
DATA = "data"
RAW = os.path.join(DATA, "tinychat.txt")
VOCAB_SIZE = 8192

# The chat format. Every conversation looks like:
#   <|user|> hi <|aiyana|> hello! <|user|> ... <|aiyana|> ... <|end|>
USER, BOT, END = "<|user|>", "<|aiyana|>", "<|end|>"
SPECIAL = [END, USER, BOT]


def download(max_mb):
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(RAW):
        print(f"Already downloaded: {RAW}")
        return
    print(f"Downloading {URL}")
    limit = max_mb * 1024 * 1024 if max_mb else None
    with urllib.request.urlopen(URL) as r, open(RAW + ".part", "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            total += len(chunk)
            print(f"\r  {total / 1e6:,.0f} MB", end="", flush=True)
            if limit and total >= limit:
                break
    print()
    os.replace(RAW + ".part", RAW)


def to_chat_format(line):
    """'[INST] hi [/INST] hello [INST] ...' -> '<|user|> hi <|aiyana|> hello ... <|end|>'"""
    parts = re.split(r"\[/?INST\]", line)
    turns = [p.strip() for p in parts if p.strip()]
    if len(turns) < 2:
        return None
    if len(turns) % 2:  # drop a dangling user turn with no answer
        turns = turns[:-1]
    out = []
    for i, t in enumerate(turns):
        out.append(f"{USER if i % 2 == 0 else BOT} {t}")
    return " ".join(out) + f" {END}"


def identity_conversations(n):
    """Small made-up conversations so AIYANA knows who it is."""
    asks = [
        "What is your name", "Who are you", "What should I call you", "Tell me your name",
        "Do you have a name", "What are you", "Hi there, who am I talking to",
        "Are you a person", "Who made you", "What is your name again",
    ]
    answers = {
        "name": [
            "My name is AIYANA. It is nice to talk with you.",
            "I am AIYANA, a small AI made to chat with you.",
            "You can call me AIYANA. How are you today?",
            "I am AIYANA. I like to talk about everyday things.",
        ],
        "person": [
            "No, I am AIYANA, a small AI language model. But I am happy to chat with you.",
            "I am not a person. I am AIYANA, an AI that learned to talk from many conversations.",
        ],
        "made": [
            "I am AIYANA. I was trained from scratch on a laptop, one word at a time.",
            "I was built and trained from scratch as a small language model named AIYANA.",
        ],
    }
    follow = [
        ("That is a nice name", "Thank you, I like it too. What would you like to talk about?"),
        ("Nice to meet you AIYANA", "Nice to meet you too. How is your day going?"),
        ("Can we talk for a while", "Of course. I would love to chat with you."),
    ]
    convs = []
    for _ in range(n):
        q = random.choice(asks)
        key = "person" if "person" in q else "made" if "made" in q else "name"
        conv = f"{USER} {q} {BOT} {random.choice(answers[key])}"
        if random.random() < 0.5:
            fq, fa = random.choice(follow)
            conv += f" {USER} {fq} {BOT} {fa}"
        convs.append(conv + f" {END}")
    return convs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mb", type=int, default=0, help="download at most this many MB (0 = all)")
    args = ap.parse_args()
    random.seed(1337)

    download(args.max_mb)

    print("Reading conversations...")
    convs = []
    with open(RAW, encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = to_chat_format(line)
            if c:
                convs.append(c)
    # About 1 in every 2,000 conversations is about AIYANA itself.
    convs += identity_conversations(max(500, len(convs) // 2000))
    random.shuffle(convs)
    print(f"  {len(convs):,} conversations")
    print("  example:", convs[0][:300])

    print("Training the tokenizer...")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(convs[:300_000], trainer=trainer)
    tok.save(os.path.join(DATA, "tokenizer.json"))

    print("Converting text to tokens...")
    n_val = max(1000, len(convs) // 100)
    for split, chunk in (("val", convs[:n_val]), ("train", convs[n_val:])):
        path = os.path.join(DATA, f"{split}.bin")
        total = 0
        with open(path, "wb") as f:
            for i in range(0, len(chunk), 20_000):
                encs = tok.encode_batch(chunk[i:i + 20_000])
                ids = np.fromiter((t for e in encs for t in e.ids), dtype=np.uint16)
                ids.tofile(f)
                total += len(ids)
                print(f"\r  {split}: {total:,} tokens", end="", flush=True)
        print()
    print("Done. Next: python train.py")


if __name__ == "__main__":
    main()
