import numpy as np
import torch
import torch.nn.functional as F

from .fl import NUM_CLASSES, evaluate
from .model import BeatNet, set_flat_params


def load_model(params, width=16):
    m = BeatNet(NUM_CLASSES, width=width)
    set_flat_params(m, torch.from_numpy(np.asarray(params, dtype=np.float32)))
    m.eval()
    return m


def class_weights(y, min_count=100, cap=50.0):
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    w = np.where(counts >= min_count, counts.sum() / (NUM_CLASSES * np.maximum(counts, 1)), 0.0)
    return torch.tensor(np.minimum(w, cap), dtype=torch.float32)


def logits(model, x, rr):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 4096):
            out.append(model(torch.from_numpy(x[i:i + 4096]), torch.from_numpy(rr[i:i + 4096])))
    return torch.cat(out)


class Offset(torch.nn.Module):
    def __init__(self, model, b):
        super().__init__()
        self.model = model
        self.b = b

    def forward(self, x, rr):
        return self.model(x, rr) + self.b


def fit_offsets(model, cal, steps=200):
    m = cal.y < NUM_CLASSES
    z = logits(model, cal.x[m], cal.rr[m])
    y = torch.from_numpy(cal.y[m])
    w = class_weights(cal.y[m])
    b = torch.zeros(NUM_CLASSES, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.5, max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z + b, y, weight=w)
        loss.backward()
        return loss

    opt.step(closure)
    b = b.detach() * (w > 0).float()
    return Offset(model, b)


def fit_head(model, cal, epochs=3, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    m = cal.y < NUM_CLASSES
    x, rr, y = torch.from_numpy(cal.x[m]), torch.from_numpy(cal.rr[m]), torch.from_numpy(cal.y[m])
    w = class_weights(cal.y[m])
    for p in model.parameters():
        p.requires_grad_(False)
    head = list(model.fc1.parameters()) + list(model.fc2.parameters())
    for p in head:
        p.requires_grad_(True)
    opt = torch.optim.Adam(head, lr=lr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), 256):
            bi = perm[i:i + 256]
            loss = F.cross_entropy(model(x[bi], rr[bi]), y[bi], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def calibrated_scores(params, cal, test, kind, width=16):
    model = load_model(params, width)
    xte, rrte, yte = test.x[test.y < NUM_CLASSES], test.rr[test.y < NUM_CLASSES], test.y[test.y < NUM_CLASSES]
    if kind == "offset":
        model = fit_offsets(model, cal)
    elif kind == "head":
        model = fit_head(model, cal)
    return evaluate(model, xte, rrte, yte)
