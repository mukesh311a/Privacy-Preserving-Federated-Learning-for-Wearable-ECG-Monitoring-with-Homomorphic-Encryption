import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from .model import BeatNet, flat_params, num_params, set_flat_params

NUM_CLASSES = 4


@dataclass
class Method:
    name: str
    noise: str = "none"
    clip: bool = False
    compress: float = 1.0
    ckks: bool = False
    masks: bool = False
    prox_mu: float = 0.0


@dataclass
class RunConfig:
    rounds: int = 100
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.05
    num_clients: int = 11
    clip_norm: float = 0.5
    sigma: float = 1.0
    width: int = 16
    poly_degree: int = 8192
    seed: int = 0
    eval_every: int = 10
    server_momentum: float = 0.0
    extra: dict = field(default_factory=dict)


def keep_classes(ds):
    m = ds.y < NUM_CLASSES
    return ds.x[m], ds.rr[m], ds.y[m], ds.record[m]


def assign_clients(records, num_clients, seed):
    pats = np.unique(records)
    rng = np.random.default_rng(seed)
    rng.shuffle(pats)
    groups = np.array_split(pats, num_clients)
    return [np.isin(records, g) for g in groups]


class CKKS:
    def __init__(self, poly_degree):
        import tenseal as ts
        self.ts = ts
        bits = [60, 40, 40, 60] if poly_degree >= 8192 else [40, 21, 21, 40]
        self.ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_degree, coeff_mod_bit_sizes=bits)
        self.ctx.global_scale = 2 ** (40 if poly_degree >= 8192 else 21)
        self.slots = poly_degree // 2

    def encrypt(self, vec):
        chunks = [vec[i:i + self.slots] for i in range(0, len(vec), self.slots)]
        return [self.ts.ckks_vector(self.ctx, c.tolist()) for c in chunks]

    def nbytes(self, cts):
        return sum(len(c.serialize()) for c in cts)

    @staticmethod
    def add(a, b):
        return [x + y for x, y in zip(a, b)]

    def decrypt(self, cts):
        return np.concatenate([np.asarray(c.decrypt()) for c in cts])


def pairwise_masks(num_clients, dim, rnd, seed, scale=1.0):
    masks = [np.zeros(dim) for _ in range(num_clients)]
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            r = np.random.default_rng([seed, rnd, i, j]).normal(0.0, scale, dim)
            masks[i] += r
            masks[j] -= r
    return masks


def evaluate(model, x, rr, y):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), 4096):
            preds.append(model(torch.from_numpy(x[i:i + 4096]), torch.from_numpy(rr[i:i + 4096])).argmax(1).numpy())
    p = np.concatenate(preds)
    cm = confusion_matrix(y, p, labels=list(range(NUM_CLASSES)))
    se = np.diag(cm) / np.maximum(cm.sum(1), 1)
    ppv = np.diag(cm) / np.maximum(cm.sum(0), 1)
    return {
        "accuracy": float((p == y).mean() * 100),
        "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)),
        "balanced_accuracy": float(se.mean() * 100),
        "se": se.tolist(),
        "ppv": ppv.tolist(),
        "confusion": cm.tolist(),
    }


def run(method, cfg, train, test):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(int(os.environ.get("HEFL_THREADS", "4")))
    xtr, rrtr, ytr, rec = keep_classes(train)
    xte, rrte, yte, _ = keep_classes(test)
    K = cfg.num_clients if cfg.num_clients > 0 else len(np.unique(rec))
    client_masks = assign_clients(rec, K, cfg.seed)
    clients = []
    for m in client_masks:
        counts = np.bincount(ytr[m], minlength=NUM_CLASSES).astype(np.float64)
        w = np.where(counts > 0, counts.sum() / (NUM_CLASSES * np.maximum(counts, 1)), 0.0)
        clients.append((torch.from_numpy(xtr[m]), torch.from_numpy(rrtr[m]), torch.from_numpy(ytr[m]), torch.tensor(np.minimum(w, 50.0), dtype=torch.float32)))
    model = BeatNet(NUM_CLASSES, width=cfg.width)
    dim = num_params(model)
    velocity = np.zeros(dim)
    keep = max(1, int(round(dim * method.compress)))
    he = CKKS(cfg.poly_degree) if method.ckks else None
    memory = [np.zeros(dim) for _ in range(K)]
    gen = torch.Generator().manual_seed(cfg.seed)
    noise_rng = np.random.default_rng([cfg.seed, 7])
    history, timing = [], []
    for rnd in range(1, cfg.rounds + 1):
        g = flat_params(model).clone()
        sent, t_train = [], 0.0
        idx = np.sort(np.random.default_rng([cfg.seed, rnd, 99]).choice(dim, keep, replace=False)) if keep < dim else np.arange(dim)
        for k, (xc, rc, yc, wc) in enumerate(clients):
            t0 = time.perf_counter()
            local = BeatNet(NUM_CLASSES, width=cfg.width)
            set_flat_params(local, g)
            local.train()
            opt = torch.optim.SGD(local.parameters(), lr=cfg.lr)
            n = len(yc)
            for _ in range(cfg.local_epochs):
                perm = torch.randperm(n, generator=gen)
                for b in range(0, n, cfg.batch_size):
                    bi = perm[b:b + cfg.batch_size]
                    loss = F.cross_entropy(local(xc[bi], rc[bi]), yc[bi], weight=wc)
                    if method.prox_mu > 0:
                        loss = loss + 0.5 * method.prox_mu * ((flat_params_grad(local) - g) ** 2).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            delta = (flat_params(local) - g).double().numpy()
            acc = delta + memory[k]
            msg = acc[idx].copy()
            if keep < dim:
                memory[k] = acc.copy()
                memory[k][idx] -= msg
            if method.clip:
                nrm = np.linalg.norm(msg)
                msg = msg * min(1.0, cfg.clip_norm / max(nrm, 1e-12))
                if keep < dim:
                    memory[k] = acc.copy()
                    memory[k][idx] -= msg
            if method.noise == "local":
                msg = msg + noise_rng.normal(0.0, cfg.sigma * cfg.clip_norm, keep)
            elif method.noise == "distributed":
                msg = msg + noise_rng.normal(0.0, cfg.sigma * cfg.clip_norm / np.sqrt(K), keep)
            t_train += time.perf_counter() - t0
            sent.append(msg)
        info = {"round": rnd, "train_s": t_train}
        if method.masks:
            for k, mk in enumerate(pairwise_masks(K, keep, rnd, cfg.seed)):
                sent[k] = sent[k] + mk
        if he is not None:
            t0 = time.perf_counter()
            cts = [he.encrypt(m) for m in sent]
            info["encrypt_ms_per_client"] = (time.perf_counter() - t0) * 1000 / K
            info["upload_bytes_per_client"] = he.nbytes(cts[0])
            t0 = time.perf_counter()
            acc_ct = cts[0]
            for c in cts[1:]:
                acc_ct = he.add(acc_ct, c)
            info["aggregate_ms"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            total = he.decrypt(acc_ct)[:keep]
            info["decrypt_ms"] = (time.perf_counter() - t0) * 1000
            info["ckks_abs_error"] = float(np.abs(total - np.sum(sent, axis=0)).max())
        else:
            total = np.sum(sent, axis=0)
            info["upload_bytes_per_client"] = keep * 4
        if method.noise == "central":
            total = total + noise_rng.normal(0.0, cfg.sigma * cfg.clip_norm, keep)
        update = np.zeros(dim)
        update[idx] = total / K
        velocity = cfg.server_momentum * velocity + update
        set_flat_params(model, g + torch.from_numpy(velocity).float())
        if rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
            info.update(evaluate(model, xte, rrte, yte))
        if rnd == cfg.rounds:
            info["final_params"] = flat_params(model).numpy().copy()
        history.append(info)
    return history


def flat_params_grad(model):
    return torch.cat([p.reshape(-1) for p in model.parameters()])


def epsilon(sigma, rounds, delta=1e-5):
    import dp_accounting
    ev = dp_accounting.SelfComposedDpEvent(dp_accounting.GaussianDpEvent(sigma), rounds)
    rdp = dp_accounting.rdp.RdpAccountant()
    rdp.compose(ev)
    pld = dp_accounting.pld.PLDAccountant()
    pld.compose(ev)
    return rdp.get_epsilon(delta), pld.get_epsilon(delta)


def sigma_for(eps_target, rounds, delta=1e-5):
    lo, hi = 0.3, 50.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if epsilon(mid, rounds, delta)[0] > eps_target:
            lo = mid
        else:
            hi = mid
    return hi
