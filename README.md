# AI class homework (HW1 – HW8)

Each assignment is in its own folder with its code and an output log.

| Folder | What | Run |
|---|---|---|
| `hw1/` | Naive Bayes spam classifier from scratch (SMS Spam Collection) | `cd hw1 && python3 naive_bayes.py` |
| `hw2/` | Logistic regression from scratch, 3 features (Breast Cancer Wisconsin) | `cd hw2 && python3 logistic_regression.py` |
| `hw3/` | From-scratch autodiff engine + 8-3-8 autoencoder | `python3 hw3/autograd_autoencoder.py` |
| `hw4/` | Same autoencoder in PyTorch (Adam, Xavier init, softmax output) | `.venv/bin/python hw4/torch_autoencoder.py` |
| `hw5/` | Byte-level BPE tokenizer (train / encode / decode), outputs merges + vocab | `cd hw5 && python3 bpe.py train --data ../data/gutenberg --vocab-size 8000 --out model` |
| `hw6/` | Word Markov chain (P(next \| word), pairs, triplets) + text generation | `cd hw6 && python3 markov.py --data ../data/gutenberg` |
| `hw7/` | Symmetric / asymmetric / clipped quantization, hand-written | `python3 hw7/quantization.py` |
| `hw8/` | Classify the HW6 books with a local LLM (Ollama, qwen2.5:3b) -> JSON `{path, category}` | `cd hw8 && python3 classify.py` |

`download_gutenberg.py` fetches books for HW5/HW6 into `data/gutenberg/`:

```
python3 download_gutenberg.py 15000 data/gutenberg 12
```

Datasets for HW1/HW2 (from the UCI repository) are in `data/sms/` and `data/breast_cancer/`.

HW8 needs [Ollama](https://ollama.com) running locally with the model pulled: `ollama pull qwen2.5:3b`.
It is slow on a CPU (~50 s per book here), so `hw8/output_log.txt` / `classifications.json` cover the first 20 books;
rerun without `--limit` to classify all of them (the run resumes from `classifications.json`).

Only HW4 needs a third-party library (PyTorch). Everything else is plain Python 3.
To set up PyTorch: `python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`
