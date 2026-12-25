# AIYANA: a small chat AI trained from scratch

AIYANA is a GPT-style language model with about 17 million parameters. Every part is
built here: the tokenizer, the transformer, the training loop and the chat program.
Nothing is borrowed from an existing pretrained model.

Set your expectations: AIYANA learns from simple everyday conversations, so it can make
friendly small talk in simple English. It does not know facts, cannot do maths or code,
and will often say things that are made up or don't make sense. ChatGPT-class models are
about 10,000 times bigger and are trained on thousands of GPUs.

## Files

| File | What it does |
|---|---|
| [model.py](model.py) | The transformer (the "brain"), with comments explaining each part |
| [prepare.py](prepare.py) | Downloads the conversations, trains the tokenizer, saves the tokens |
| [train.py](train.py) | Trains the model and saves the best version to `out/ckpt.pt` |
| [chat.py](chat.py) | Lets you talk to AIYANA in the terminal |

## Setup on this laptop

The project's environment (`.venv`) uses Python 3.9 and PyTorch 1.7.1, the newest PyTorch
that works with this laptop's 2019 NVIDIA driver (436.30, CUDA 10.1). If you later update the
NVIDIA driver, newer PyTorch versions will also work; the code runs on both.

Check the GPU is being used with:

```
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`. If it prints `False`, training falls back to the CPU and is far too slow.

## How to run it

Open a terminal in this folder and run these one after another:

```
.venv\Scripts\activate
python prepare.py
python train.py
python chat.py
```

- `prepare.py` downloads about 745 MB and takes roughly 10 to 20 minutes.
- `train.py` takes about 7 hours on this laptop's GTX 1650 for the full 30,000 steps (about
  10,500 tokens a second). You can stop it with Ctrl+C whenever you like, and
  `python train.py --resume` carries on later. AIYANA starts to make sense once the val loss
  drops below about 2.5.
- If you see "CUDA out of memory", run `python train.py --batch-size 8 --accum 4`.
- `--fp16` turns on half precision. Leave it off on this laptop: with PyTorch 1.7 on a
  GTX 16-series card it is about 4 times slower.

To set it up on another computer, make a fresh Python 3.9 environment and run
`pip install -r requirements.txt`. (On a computer with a 2022 or newer NVIDIA driver you can
install the latest PyTorch instead.)

## How to make it smarter

- **Train longer:** `python train.py --resume --max-iters 60000`.
- **Make the model bigger:** change `n_layer` and `n_embd` in `GPTConfig` in
  [model.py](model.py). Bigger models need more GPU memory and more training time, and
  you must train again from the start.
- **Change the personality:** edit `identity_conversations` in [prepare.py](prepare.py),
  then run `prepare.py` and `train.py` again.

## Licence

The code in this repository is released under the [MIT License](LICENSE).

The training data is [TinyChat](https://huggingface.co/datasets/starhopp3r/TinyChat),
licensed CC BY-NC 4.0, and is not included here. A model trained on it is for
**non-commercial use only**.
