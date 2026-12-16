"""
HW1: Naive Bayes spam classifier from scratch (SMS Spam Collection).

1. Read the dataset (label <TAB> message), shuffle, split 80% train / 20% test.
2. Priors:      P(spam) = #spam / #messages,  P(ham) = #ham / #messages
3. Vocabulary:  the "selected words" are the N most frequent words in the
                training set (default 1000); other words are ignored.
4. Likelihood:  P(word | class) = (count(word, class) + 1) / (total words in class + |V|)
                (Laplace smoothing so an unseen word never gives probability 0)
5. Bayes' rule, with words conditionally independent given the class:
                P(c | msg) ∝ P(c) * Π P(w | c)
   computed in log space and normalised so P(spam|msg) + P(ham|msg) = 1.

    python3 naive_bayes.py --data ../data/sms/SMSSpamCollection
"""

import argparse
import math
import random
import re
from collections import Counter

WORD_RE = re.compile(r"[a-z0-9£$']+")
CLASSES = ("spam", "ham")


def tokenize(text):
    return WORD_RE.findall(text.lower())


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, _, msg = line.rstrip("\n").partition("\t")
            if label in CLASSES:
                rows.append((label, msg))
    return rows


class NaiveBayes:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size

    def fit(self, rows):
        n = len(rows)
        class_count = Counter(label for label, _ in rows)
        self.prior = {c: class_count[c] / n for c in CLASSES}

        all_words = Counter()
        word_count = {c: Counter() for c in CLASSES}
        for label, msg in rows:
            words = tokenize(msg)
            all_words.update(words)
            word_count[label].update(words)

        self.vocab = {w for w, _ in all_words.most_common(self.vocab_size)}
        V = len(self.vocab)
        self.likelihood = {}
        for c in CLASSES:
            total = sum(word_count[c][w] for w in self.vocab)
            self.likelihood[c] = {w: (word_count[c][w] + 1) / (total + V) for w in self.vocab}
        return self

    def predict_proba(self, msg):
        """Return P(spam | msg) using Bayes' rule."""
        words = [w for w in tokenize(msg) if w in self.vocab]
        log_score = {}
        for c in CLASSES:
            s = math.log(self.prior[c])
            for w in words:
                s += math.log(self.likelihood[c][w])
            log_score[c] = s
        # normalise: P(spam|msg) = e^s_spam / (e^s_spam + e^s_ham), done stably
        m = max(log_score.values())
        exp = {c: math.exp(log_score[c] - m) for c in CLASSES}
        return exp["spam"] / (exp["spam"] + exp["ham"])

    def predict(self, msg):
        p = self.predict_proba(msg)
        return ("spam" if p >= 0.5 else "ham"), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/sms/SMSSpamCollection")
    ap.add_argument("--vocab", type=int, default=1000, help="number of selected words")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load(args.data)
    random.Random(args.seed).shuffle(rows)
    split = int(0.8 * len(rows))
    train, test = rows[:split], rows[split:]
    print(f"{len(rows)} messages: {len(train)} train, {len(test)} test")

    model = NaiveBayes(args.vocab).fit(train)
    print(f"\nPriors: P(spam) = {model.prior['spam']:.4f}   P(ham) = {model.prior['ham']:.4f}")
    print(f"Selected words (vocabulary): {len(model.vocab)}")

    print("\nP(word | class) for a few selected words:")
    print(f"  {'word':<10} {'P(w|spam)':>11} {'P(w|ham)':>11} {'ratio':>8}")
    for w in ["free", "win", "call", "txt", "claim", "prize", "urgent", "love", "ok", "home", "lol"]:
        if w in model.vocab:
            ps, ph = model.likelihood["spam"][w], model.likelihood["ham"][w]
            print(f"  {w:<10} {ps:>11.6f} {ph:>11.6f} {ps / ph:>8.2f}")

    # strongest spam indicators
    ratio = sorted(model.vocab, key=lambda w: model.likelihood["spam"][w] / model.likelihood["ham"][w])
    print("\nTop 10 spam words:", ", ".join(ratio[-10:][::-1]))
    print("Top 10 ham words: ", ", ".join(ratio[:10]))

    # --- small hand-written test set -----------------------------------------
    samples = [
        "Congratulations! You have won a FREE prize. Call now to claim your reward",
        "URGENT! Your mobile number has been selected for a £1000 cash award. Txt WIN to 80086",
        "Hey, are we still meeting for lunch tomorrow?",
        "Ok, I'll call you when I get home",
        "Free entry to win tickets, reply STOP to unsubscribe",
        "Can you pick up some milk on the way back? Love you",
    ]
    print("\nPredictions on a small set of new messages:")
    for msg in samples:
        label, p = model.predict(msg)
        print(f"  [{label:>4}] P(spam)={p:.4f}  P(ham)={1 - p:.4f}  | {msg}")

    # --- held-out test set ---------------------------------------------------
    print("\nFirst 10 held-out test messages:")
    for true, msg in test[:10]:
        label, p = model.predict(msg)
        mark = "ok " if label == true else "XX "
        print(f"  {mark}true={true:<4} pred={label:<4} P(spam)={p:.4f} | {msg[:70]}")

    tp = fp = tn = fn = 0
    for true, msg in test:
        pred, _ = model.predict(msg)
        if pred == "spam":
            tp += true == "spam"
            fp += true == "ham"
        else:
            tn += true == "ham"
            fn += true == "spam"
    acc = (tp + tn) / len(test)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print(f"\nTest set ({len(test)} messages): accuracy={acc:.4f}  "
          f"spam precision={precision:.4f}  spam recall={recall:.4f}")
    print(f"Confusion: TP={tp} FP={fp} TN={tn} FN={fn}")


if __name__ == "__main__":
    main()
