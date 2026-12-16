"""
HW2: Logistic regression from scratch (Breast Cancer Wisconsin Diagnostic).

wdbc.data columns: id, diagnosis (M/B), then 30 features
(mean / standard error / worst of 10 measurements).
We use only three features:
    radius_mean       (column 2)
    texture_mean      (column 3)
    concave_points_mean (column 9)
Label: malignant (M) = 1, benign (B) = 0.

1. Shuffle, split 80% train / 20% test, standardise features using the
   training-set mean and standard deviation.
2. Initialise weights and bias randomly (small Gaussian).
3. Forward:  z = w·x + b,  p = sigmoid(z) = 1 / (1 + e^-z)
4. Loss:     binary cross-entropy  L = -[y log p + (1-y) log(1-p)]
5. Gradient: dL/dw_j = mean((p - y) * x_j),  dL/db = mean(p - y)
   update:   w_j -= lr * dL/dw_j,  b -= lr * dL/db   (batch gradient descent)
6. Classify the test set (p >= 0.5 -> malignant) and report accuracy.

    python3 logistic_regression.py --data ../data/breast_cancer/wdbc.data
"""

import argparse
import math
import random

FEATURES = {"radius_mean": 2, "texture_mean": 3, "concave_points_mean": 9}


def load(path):
    X, y = [], []
    with open(path) as f:
        for line in f:
            cols = line.strip().split(",")
            if len(cols) < 32:
                continue
            X.append([float(cols[i]) for i in FEATURES.values()])
            y.append(1 if cols[1] == "M" else 0)
    return X, y


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)          # avoids overflow for large negative z
    return e / (1.0 + e)


def standardise(X_train, X_test):
    d = len(X_train[0])
    mean = [sum(x[j] for x in X_train) / len(X_train) for j in range(d)]
    std = [math.sqrt(sum((x[j] - mean[j]) ** 2 for x in X_train) / len(X_train)) for j in range(d)]
    scale = lambda X: [[(x[j] - mean[j]) / std[j] for j in range(d)] for x in X]
    return scale(X_train), scale(X_test)


class LogisticRegression:
    def __init__(self, n_features, seed=0):
        rng = random.Random(seed)
        self.w = [rng.gauss(0, 0.1) for _ in range(n_features)]
        self.b = rng.gauss(0, 0.1)

    def predict_proba(self, x):
        z = sum(wj * xj for wj, xj in zip(self.w, x)) + self.b
        return sigmoid(z)

    def predict(self, x):
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def loss(self, X, y):
        eps = 1e-12
        total = 0.0
        for x, t in zip(X, y):
            p = self.predict_proba(x)
            total -= t * math.log(p + eps) + (1 - t) * math.log(1 - p + eps)
        return total / len(X)

    def fit(self, X, y, lr=0.1, epochs=1000, log_every=100):
        n, d = len(X), len(self.w)
        for epoch in range(epochs + 1):
            if epoch % log_every == 0:
                print(f"  epoch {epoch:>5}  loss={self.loss(X, y):.4f}  "
                      f"train acc={accuracy(self, X, y):.4f}")
            if epoch == epochs:
                break
            grad_w = [0.0] * d
            grad_b = 0.0
            for x, t in zip(X, y):
                err = self.predict_proba(x) - t
                for j in range(d):
                    grad_w[j] += err * x[j]
                grad_b += err
            for j in range(d):
                self.w[j] -= lr * grad_w[j] / n
            self.b -= lr * grad_b / n
        return self


def accuracy(model, X, y):
    return sum(model.predict(x) == t for x, t in zip(X, y)) / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/breast_cancer/wdbc.data")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, y = load(args.data)
    idx = list(range(len(X)))
    random.Random(args.seed).shuffle(idx)
    split = int(0.8 * len(idx))
    tr, te = idx[:split], idx[split:]
    X_train, X_test = standardise([X[i] for i in tr], [X[i] for i in te])
    y_train, y_test = [y[i] for i in tr], [y[i] for i in te]

    print(f"{len(X)} samples ({sum(y)} malignant, {len(y) - sum(y)} benign)")
    print(f"train={len(X_train)}  test={len(X_test)}")
    print(f"features: {', '.join(FEATURES)}")

    model = LogisticRegression(len(FEATURES), seed=args.seed)
    print(f"\nrandom init: w={[round(v, 4) for v in model.w]}  b={model.b:.4f}")
    print(f"\nTraining (batch gradient descent, lr={args.lr}, epochs={args.epochs}):")
    model.fit(X_train, y_train, lr=args.lr, epochs=args.epochs)

    print("\nLearned parameters (on standardised features):")
    for name, wj in zip(FEATURES, model.w):
        print(f"  w[{name}] = {wj:+.4f}")
    print(f"  b = {model.b:+.4f}")

    print("\nFirst 10 test samples:")
    for x, t in list(zip(X_test, y_test))[:10]:
        p = model.predict_proba(x)
        pred = model.predict(x)
        name = lambda v: "malignant" if v else "benign"
        print(f"  P(malignant)={p:.4f}  pred={name(pred):<9}  true={name(t):<9} "
              f"{'ok' if pred == t else 'XX'}")

    tp = sum(model.predict(x) == 1 and t == 1 for x, t in zip(X_test, y_test))
    tn = sum(model.predict(x) == 0 and t == 0 for x, t in zip(X_test, y_test))
    fp = sum(model.predict(x) == 1 and t == 0 for x, t in zip(X_test, y_test))
    fn = sum(model.predict(x) == 0 and t == 1 for x, t in zip(X_test, y_test))
    print(f"\nTest accuracy: {accuracy(model, X_test, y_test):.4f}  ({tp + tn}/{len(y_test)})")
    print(f"Confusion: TP={tp} FP={fp} TN={tn} FN={fn}")


if __name__ == "__main__":
    main()
