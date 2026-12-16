"""
HW4: HW3 rewritten in PyTorch.

- 8 -> 3 -> 8 autoencoder
- PyTorch autograd for backprop, Adam optimizer
- Xavier (Glorot) initialization of all weights
- Last layer is softmax (trained with cross-entropy on the index of the hot bit)
- Train until all eight inputs are reproduced with zero errors
"""

import torch
import torch.nn as nn

torch.manual_seed(0)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 3), nn.Sigmoid())
        self.decoder = nn.Linear(3, 8)  # softmax is applied on top of this
        for layer in (self.encoder[0], self.decoder):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        return self.encoder(x)

    def logits(self, x):
        return self.decoder(self.encoder(x))

    def forward(self, x):
        return torch.softmax(self.logits(x), dim=1)


def bits(t):
    return "".join(str(int(v)) for v in t.tolist())


def main():
    X = torch.eye(8).flip(1)  # rows: 00000001, 00000010, ..., 10000000
    targets = X.argmax(dim=1)  # class index of the hot bit

    model = Autoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()  # = log-softmax + NLL

    print(f"8-3-8 autoencoder (PyTorch), "
          f"{sum(p.numel() for p in model.parameters())} parameters, Adam lr=0.05\n")

    for epoch in range(1, 20001):
        opt.zero_grad()
        loss = loss_fn(model.logits(X), targets)
        loss.backward()
        opt.step()

        with torch.no_grad():
            out = model(X)
            pred = torch.zeros_like(out).scatter_(1, out.argmax(1, keepdim=True), 1.0)
            errors = int((pred != X).any(dim=1).sum())
            min_conf = out.max(dim=1).values.min().item()

        if epoch % 100 == 0 or epoch == 1:
            print(f"epoch {epoch:5d}  loss {loss.item():.6f}  wrong {errors}  min confidence {min_conf:.3f}")
        if errors == 0 and min_conf > 0.95:
            print(f"epoch {epoch:5d}  loss {loss.item():.6f}  wrong {errors}  min confidence {min_conf:.3f}")
            print(f"\nConverged after {epoch} epochs.\n")
            break

    with torch.no_grad():
        out = model(X)
        pred = torch.zeros_like(out).scatter_(1, out.argmax(1, keepdim=True), 1.0)
        print("input      -> output     (softmax probabilities)")
        for x, p, o in zip(X, pred, out):
            ok = torch.equal(x, p)
            print(f"{bits(x.int())} -> {bits(p.int())}  {'OK ' if ok else 'BAD'}  "
                  + " ".join(f"{v:.3f}" for v in o.tolist()))
        print(f"\nAll 8 reproduced correctly: {torch.equal(pred, X)}\n")

        print("Encoder only (last layer cut away): 8-bit input -> 3-bit code")
        H = model.encode(X)
        codes = set()
        for x, h in zip(X, H):
            code = bits((h > 0.5).int())
            codes.add(code)
            print(f"{bits(x.int())} -> {code}   (hidden: "
                  + ", ".join(f"{v:.3f}" for v in h.tolist()) + ")")
        print(f"\nDistinct 3-bit codes: {len(codes)} / 8")


if __name__ == "__main__":
    main()
