# AI class homework (HW3 – HW7)

Each assignment is in its own folder with its code and an output log.

| Folder | What | Run |
|---|---|---|
| `hw3/` | From-scratch autodiff engine + 8-3-8 autoencoder | `python3 hw3/autograd_autoencoder.py` |
| `hw4/` | Same autoencoder in PyTorch (Adam, Xavier init, softmax output) | `.venv/bin/python hw4/torch_autoencoder.py` |
| `hw5/` | Byte-level BPE tokenizer (train / encode / decode), outputs merges + vocab | `cd hw5 && python3 bpe.py train --data ../data/gutenberg --vocab-size 8000 --out model` |
| `hw6/` | Word Markov chain (P(next \| word), pairs, triplets) + text generation | `cd hw6 && python3 markov.py --data ../data/gutenberg` |
| `hw7/` | Symmetric / asymmetric / clipped quantization, hand-written | `python3 hw7/quantization.py` |

`download_gutenberg.py` fetches books for HW5/HW6 into `data/gutenberg/`:

```
python3 download_gutenberg.py 15000 data/gutenberg 12
```

Only HW4 needs a third-party library (PyTorch). Everything else is plain Python 3.
To set up PyTorch: `python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`
