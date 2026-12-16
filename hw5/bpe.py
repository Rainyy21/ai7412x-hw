"""
HW5: Byte-level BPE (Byte Pair Encoding) tokenizer, written from scratch.

    # train on a folder of .txt files (e.g. Gutenberg books)
    python bpe.py train --data ../data/gutenberg --vocab-size 8000 --out model

    # encode / decode with a trained model
    python bpe.py encode --model model "Hello, world!"
    python bpe.py decode --model model 15496 11 995 0

Outputs of training (in --out):
    merges.txt   one merge per line, in the order learned:  "<left> <right>"
    vocab.json   token id -> token string
    vocab.txt    human-readable table: id, frequency rank, token

Design (same idea as GPT-2):
  * Text is first split into "pre-tokens" (words, numbers, punctuation runs,
    whitespace) with a regex, so merges never cross word boundaries.
  * The base vocabulary is the 256 byte values, so ANY text can be encoded
    (no unknown tokens).
  * Training repeatedly merges the most frequent adjacent pair of tokens.
    Pair counts are kept incrementally (only words containing the merged pair
    are updated), with a lazy max-heap, so training on millions of words is fast.
  * To make merges.txt / vocab readable, bytes are shown through GPT-2's
    byte->printable-unicode mapping (a space shows up as 'Ġ', newline as 'Ċ').
"""

import argparse
import heapq
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

# Words (with optional leading space), numbers, punctuation runs, whitespace.
PRETOKEN_RE = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+""")


def bytes_to_unicode():
    """GPT-2's reversible mapping from bytes to printable unicode characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def show(token_bytes):
    return "".join(BYTE_ENCODER[b] for b in token_bytes)


def unshow(s):
    return bytes(BYTE_DECODER[c] for c in s)


# ---------------------------------------------------------------------------
# Corpus reading (parallel)
# ---------------------------------------------------------------------------
def count_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return Counter(PRETOKEN_RE.findall(text)), len(text)


def count_corpus(data_dir, max_files=None, workers=None):
    files = sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".txt"))
    if max_files:
        files = files[:max_files]
    total, chars = Counter(), 0
    with Pool(workers) as pool:
        for i, (c, n) in enumerate(pool.imap_unordered(count_file, files, chunksize=4), 1):
            total.update(c)
            chars += n
            if i % 100 == 0 or i == len(files):
                print(f"\r  read {i}/{len(files)} files, {chars / 1e6:.1f}M chars, "
                      f"{len(total)} unique pre-tokens", end="", flush=True)
    print()
    return total, len(files), chars


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class BPETokenizer:
    def __init__(self):
        self.merges = []                                 # list of (id_a, id_b), in order
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self._build_lookup()

    def _build_lookup(self):
        # rank of each merge, and the id it produces
        self.merge_rank = {pair: r for r, pair in enumerate(self.merges)}
        self.merge_to_id = {pair: 256 + r for r, pair in enumerate(self.merges)}
        self.bytes_to_id = {b: i for i, b in self.vocab.items()}
        self._cache = {}

    # ---- training ---------------------------------------------------------
    def train(self, word_counts, vocab_size, verbose=True):
        """word_counts: Counter mapping pre-token string -> frequency."""
        assert vocab_size > 256
        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())

        pair_counts = defaultdict(int)
        pair_where = defaultdict(set)   # pair -> indices of words that contain it
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_where[p].add(wi)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        n_merges = vocab_size - 256
        t0 = time.time()
        for m in range(n_merges):
            # pop until we find an entry whose count is still current
            while heap:
                neg_c, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg_c and -neg_c > 0:
                    break
            else:
                print("no more pairs to merge")
                break

            new_id = 256 + m
            a, b = pair
            self.merges.append(pair)
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            changed = set()
            for wi in pair_where.pop(pair, ()):
                w, f = words[wi], freqs[wi]
                # remove this word's old pairs
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] == 0:
                        del pair_counts[p]
                    if p != pair:
                        pair_where[p].discard(wi)
                # merge occurrences
                out, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[wi] = out
                # add new pairs
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    pair_where[p].add(wi)
                    changed.add(p)
            for p in changed:
                if p in pair_counts:
                    heapq.heappush(heap, (-pair_counts[p], p))

            if verbose and ((m + 1) % 500 == 0 or m < 10):
                print(f"  merge {m + 1:6d}/{n_merges}: {show(self.vocab[a])!r} + "
                      f"{show(self.vocab[b])!r} -> {show(self.vocab[new_id])!r}  "
                      f"(count {-neg_c}, {time.time() - t0:.1f}s)")
        self._build_lookup()

    # ---- encoding / decoding ---------------------------------------------
    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # find the adjacent pair with the lowest merge rank (learned earliest)
            best = min(zip(ids, ids[1:]), key=lambda p: self.merge_rank.get(p, float("inf")))
            if best not in self.merge_rank:
                break
            new_id, out, i = self.merge_to_id[best], [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 200000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        for chunk in PRETOKEN_RE.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def tokens(self, text):
        return [self.vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]

    # ---- save / load -----------------------------------------------------
    def save(self, out_dir, word_counts=None):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
            f.write("#version: bpe-hw5  (rank: left right -> merged)\n")
            for a, b in self.merges:
                f.write(f"{show(self.vocab[a])} {show(self.vocab[b])}\n")
        with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump({show(t): i for i, t in self.vocab.items()}, f, ensure_ascii=False, indent=0)
        with open(os.path.join(out_dir, "vocab.txt"), "w", encoding="utf-8") as f:
            f.write(f"{'id':>6}  {'len':>3}  token (readable)   |   token (decoded)\n")
            for i, t in self.vocab.items():
                f.write(f"{i:>6}  {len(t):>3}  {show(t):<20} |   {t.decode('utf-8', errors='replace')!r}\n")

    @classmethod
    def load(cls, model_dir):
        tok = cls()
        with open(os.path.join(model_dir, "merges.txt"), encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if not l.startswith("#version")]
        for line in lines:
            left, right = line.split(" ")
            a, b = tok.bytes_to_id[unshow(left)], tok.bytes_to_id[unshow(right)]
            new_id = 256 + len(tok.merges)
            tok.merges.append((a, b))
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
            tok.bytes_to_id[tok.vocab[new_id]] = new_id
        tok._build_lookup()
        return tok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
DEMO_TEXT = ("It was the best of times, it was the worst of times, it was the age of wisdom...\n"
             "Mr. Darcy walked 1,250 miles to Pemberley in 1813! Ünïcödé works too: naïve café 東京.")


def demo(tok):
    print("\n=== encode / decode demo ===")
    for text in DEMO_TEXT.split("\n"):
        ids = tok.encode(text)
        back = tok.decode(ids)
        print(f"text   : {text!r}")
        print(f"tokens : {tok.tokens(text)}")
        print(f"ids    : {ids}")
        print(f"decoded: {back!r}   round-trip OK: {back == text}")
        print(f"         {len(text.encode('utf-8'))} bytes -> {len(ids)} tokens\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--vocab-size", type=int, default=8000)
    t.add_argument("--out", default="model")
    t.add_argument("--max-files", type=int, default=None)
    e = sub.add_parser("encode")
    e.add_argument("--model", default="model")
    e.add_argument("text")
    d = sub.add_parser("decode")
    d.add_argument("--model", default="model")
    d.add_argument("ids", nargs="+", type=int)
    args = ap.parse_args()

    if args.cmd == "train":
        t0 = time.time()
        print(f"Counting pre-tokens in {args.data} ...")
        counts, n_files, n_chars = count_corpus(args.data, args.max_files)
        print(f"{n_files} files, {n_chars / 1e6:.1f}M characters, "
              f"{sum(counts.values()) / 1e6:.1f}M pre-tokens ({len(counts)} unique)")
        print(f"Training BPE to vocab size {args.vocab_size} ...")
        tok = BPETokenizer()
        tok.train(counts, args.vocab_size)
        tok.save(args.out)
        print(f"Saved merges.txt, vocab.json, vocab.txt to {args.out}/  "
              f"(total {time.time() - t0:.1f}s)")
        tok = BPETokenizer.load(args.out)  # also checks that save/load round-trips
        demo(tok)
    elif args.cmd == "encode":
        tok = BPETokenizer.load(args.model)
        ids = tok.encode(args.text)
        print("tokens:", tok.tokens(args.text))
        print("ids:", " ".join(map(str, ids)))
    elif args.cmd == "decode":
        tok = BPETokenizer.load(args.model)
        print(tok.decode(args.ids))


if __name__ == "__main__":
    sys.exit(main())
