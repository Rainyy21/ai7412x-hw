"""
HW6: Word-level Markov chain text generator.

Part 1: read a big collection of text (Project Gutenberg books), convert to
        lowercase, and collect the probability of every word following any
        other word.  Punctuation breaks the sequence: no transition is counted
        across a period, comma, quote, dash, etc.
Part 2: generate text: start with a random word, then repeatedly pick the
        next word at random, weighted by those probabilities.
Extra:  the same thing conditioned on the previous 2 or 3 words
        (order 2 / order 3), backing off to a shorter context when the
        current context was never seen.

    python markov.py --data ../data/gutenberg --max-order 3 --words 120
"""

import argparse
import os
import random
import re
import time
from collections import Counter, defaultdict

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
# anything that is not a letter/digit/whitespace/apostrophe breaks a sequence
BREAK_RE = re.compile(r"[^\w\s']|_|--")


def segments(text):
    """Yield lists of lowercase words; each list is a run with no punctuation."""
    for seg in BREAK_RE.split(text.lower()):
        words = WORD_RE.findall(seg)
        if words:
            yield words


class MarkovModel:
    def __init__(self, max_order=1):
        self.max_order = max_order
        self.unigrams = Counter()
        # tables[n][context_tuple_of_length_n] -> Counter(next_word -> count)
        self.tables = {n: defaultdict(Counter) for n in range(1, max_order + 1)}

    # ---- Part 1: collect statistics ---------------------------------------
    def add_text(self, text):
        for words in segments(text):
            self.unigrams.update(words)
            for n in range(1, self.max_order + 1):
                table = self.tables[n]
                for i in range(len(words) - n):
                    table[tuple(words[i:i + n])][words[i + n]] += 1

    def probabilities(self, *context):
        """P(next | context) as a dict, sorted by probability."""
        followers = self.tables[len(context)].get(tuple(context), Counter())
        total = sum(followers.values())
        return {w: c / total for w, c in followers.most_common()}

    # ---- Part 2: generate --------------------------------------------------
    def random_word(self, rng):
        words, weights = zip(*self._unigram_list)
        return rng.choices(words, weights)[0]

    def next_word(self, history, order, rng):
        """Sample the next word using the longest available context <= order."""
        for n in range(min(order, len(history)), 0, -1):
            followers = self.tables[n].get(tuple(history[-n:]))
            if followers:
                words, counts = zip(*followers.items())
                return rng.choices(words, counts)[0]
        return None  # dead end: this word was only ever seen before punctuation

    def generate(self, n_words, order=1, seed=None):
        rng = random.Random(seed)
        self._unigram_list = list(self.unigrams.items())
        out, history = [], [self.random_word(rng)]
        out.append(history[0])
        while len(out) < n_words:
            w = self.next_word(history, order, rng)
            if w is None:            # restart from a new random word
                out[-1] += "."
                w = self.random_word(rng)
                history = []
            out.append(w)
            history.append(w)
        return " ".join(out) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/gutenberg")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--max-order", type=int, default=3)
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prob-out", default="bigram_probabilities.txt")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.data) if f.endswith(".txt"))
    if args.max_files:
        files = files[:args.max_files]

    # ---------------- Part 1 ----------------
    t0 = time.time()
    model = MarkovModel(args.max_order)
    for i, name in enumerate(files, 1):
        with open(os.path.join(args.data, name), encoding="utf-8", errors="replace") as f:
            model.add_text(f.read())
        if i % 50 == 0 or i == len(files):
            print(f"\rread {i}/{len(files)} books", end="", flush=True)
    print(f"\n{sum(model.unigrams.values()):,} words, {len(model.unigrams):,} distinct, "
          f"{sum(len(t) for t in model.tables[1].values()):,} distinct word pairs "
          f"({time.time() - t0:.1f}s)\n")

    # write P(next | word) for the 1000 most common words (top 25 followers each)
    with open(args.prob_out, "w", encoding="utf-8") as f:
        f.write("# P(next word | word), top 1000 words, top 25 followers each\n")
        for w, c in model.unigrams.most_common(1000):
            probs = model.probabilities(w)
            f.write(f"{w} ({c}): " + ", ".join(f"{n}={p:.4f}" for n, p in list(probs.items())[:25]) + "\n")
    print(f"wrote {args.prob_out}\n")

    for ctx in (("the",), ("of",), ("i",), ("project",)):
        probs = list(model.probabilities(*ctx).items())[:8]
        print(f"P(next | {' '.join(ctx)!r}): " + ", ".join(f"{w} {p:.3f}" for w, p in probs))
    if args.max_order >= 2:
        for ctx in (("of", "the"), ("i", "am")):
            probs = list(model.probabilities(*ctx).items())[:8]
            print(f"P(next | {' '.join(ctx)!r}): " + ", ".join(f"{w} {p:.3f}" for w, p in probs))
    if args.max_order >= 3:
        ctx = ("one", "of", "the")
        probs = list(model.probabilities(*ctx).items())[:8]
        print(f"P(next | {' '.join(ctx)!r}): " + ", ".join(f"{w} {p:.3f}" for w, p in probs))

    # ---------------- Part 2 ----------------
    for order in range(1, args.max_order + 1):
        name = {1: "single word", 2: "pair of words", 3: "triplet of words"}.get(order, f"{order} words")
        print(f"\n===== Generated text, order {order} (next word conditioned on previous {name}) =====")
        for s in range(args.samples):
            print(f"\n[{s + 1}] " + model.generate(args.words, order, seed=args.seed + s))


if __name__ == "__main__":
    main()
