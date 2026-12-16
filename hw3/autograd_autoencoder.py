"""
HW3: A tiny automatic differentiation engine written from scratch (scalar,
reverse-mode, like a mini "micrograd"), used to train an 8-3-8 autoencoder
with backpropagation.

Network:  8 inputs -> 3 hidden (sigmoid) -> 8 outputs (sigmoid)
Loss:     binary cross-entropy summed over the 8 output bits
Training: plain gradient descent, full batch (all 8 patterns)

No external libraries are used (only `math` and `random`).
"""

import math
import random


# ---------------------------------------------------------------------------
# Automatic differentiation engine
# ---------------------------------------------------------------------------
class Value:
    """A scalar that remembers how it was computed so we can backprop through it."""

    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._backward = lambda: None
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Value) else Value(x)

    # ---- basic operations -------------------------------------------------
    def __add__(self, other):
        other = Value._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = Value._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant exponents supported"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * (self.data ** (k - 1)) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    # ---- derived operations ----------------------------------------------
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Value._wrap(other))

    def __truediv__(self, other):
        return self * (Value._wrap(other) ** -1)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value._wrap(other) - self

    def __rtruediv__(self, other):
        return Value._wrap(other) / self

    # ---- reverse-mode backprop -------------------------------------------
    def backward(self):
        """Compute d(self)/d(node) for every node in the graph."""
        topo, visited = [], set()

        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._parents:
                    build(p)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


# ---------------------------------------------------------------------------
# Tiny neural-network library built on Value
# ---------------------------------------------------------------------------
class Neuron:
    def __init__(self, n_in, activation):
        bound = math.sqrt(6.0 / (n_in + 1))
        self.w = [Value(random.uniform(-bound, bound)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        z = self.b
        for wi, xi in zip(self.w, x):
            z = z + wi * xi
        return getattr(z, self.activation)() if self.activation else z

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out, activation):
        self.neurons = [Neuron(n_in, activation) for _ in range(n_out)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class Autoencoder:
    def __init__(self):
        self.encoder = Layer(8, 3, "sigmoid")
        self.decoder = Layer(3, 8, "sigmoid")

    def encode(self, x):
        return self.encoder(x)

    def __call__(self, x):
        return self.decoder(self.encoder(x))

    def parameters(self):
        return self.encoder.parameters() + self.decoder.parameters()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def bce(pred, target, eps=1e-7):
    """Binary cross-entropy for one output (pred is a sigmoid Value)."""
    # clamp-like protection: add eps inside the logs
    return -(target * (pred + eps).log() + (1 - target) * (1 - pred + eps).log())


def bits(vec):
    return "".join(str(int(round(v))) for v in vec)


def gradient_check(model, x):
    """Compare autodiff gradient against a numerical one for a few parameters."""
    params = model.parameters()
    for p in params:
        p.grad = 0.0
    loss = sum((bce(o, t) for o, t in zip(model(x), x)), Value(0.0))
    loss.backward()
    h = 1e-5
    worst = 0.0
    for p in random.sample(params, 5):
        old = p.data
        p.data = old + h
        lp = sum(bce(o, t).data for o, t in zip(model(x), x))
        p.data = old - h
        lm = sum(bce(o, t).data for o, t in zip(model(x), x))
        p.data = old
        num = (lp - lm) / (2 * h)
        worst = max(worst, abs(num - p.grad))
    return worst


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main(seed=0, lr=0.5, max_epochs=20000):
    random.seed(seed)
    data = [[1.0 if j == i else 0.0 for j in range(8)] for i in range(7, -1, -1)]
    # data[0] = 10000000, ..., data[7] = 00000001

    model = Autoencoder()
    params = model.parameters()
    print(f"8-3-8 autoencoder, {len(params)} parameters, lr={lr}, seed={seed}")
    print(f"gradient check (max |autodiff - numeric|): {gradient_check(model, data[0]):.2e}\n")

    for epoch in range(1, max_epochs + 1):
        for p in params:
            p.grad = 0.0

        total = Value(0.0)
        for x in data:
            for o, t in zip(model(x), x):
                total = total + bce(o, t)
        loss = total / len(data)
        loss.backward()

        for p in params:
            p.data -= lr * p.grad

        # check: every output rounds to its input
        errors = sum(bits(v.data for v in model(x)) != bits(x) for x in data)
        if epoch % 500 == 0 or epoch == 1:
            print(f"epoch {epoch:6d}  loss {loss.data:.6f}  wrong patterns {errors}")
        # stop once perfect AND outputs are confidently separated
        if errors == 0 and loss.data < 0.05:
            print(f"epoch {epoch:6d}  loss {loss.data:.6f}  wrong patterns {errors}")
            print(f"\nConverged after {epoch} epochs.\n")
            break

    # -------- report ----------------------------------------------------
    print("input      -> output     (raw output values)")
    all_ok = True
    for x in data:
        out = [v.data for v in model(x)]
        ok = bits(out) == bits(x)
        all_ok &= ok
        print(f"{bits(x)} -> {bits(out)}  {'OK ' if ok else 'BAD'}  "
              + " ".join(f"{v:.3f}" for v in out))
    print(f"\nAll 8 reproduced correctly: {all_ok}\n")

    print("Encoder only (last layer cut away): 8-bit input -> 3-bit code")
    codes = set()
    for x in data:
        h = [v.data for v in model.encode(x)]
        code = bits(h)
        codes.add(code)
        print(f"{bits(x)} -> {code}   (hidden: " + ", ".join(f"{v:.3f}" for v in h) + ")")
    print(f"\nDistinct 3-bit codes: {len(codes)} / 8")


if __name__ == "__main__":
    main()
