import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from .fl import CKKS, Method
from .model import flat_params, num_params, set_flat_params

NUM_LABELS = 5


class EcgNet(nn.Module):
    def __init__(self, leads=12, num_labels=NUM_LABELS, width=32):
        super().__init__()
        w = width
        self.c1 = nn.Conv1d(leads, w, 7, stride=2, padding=3)
        self.n1 = nn.GroupNorm(4, w)
        self.c2 = nn.Conv1d(w, 2 * w, 5, stride=2, padding=2)
        self.n2 = nn.GroupNorm(4, 2 * w)
        self.c3 = nn.Conv1d(2 * w, 2 * w, 5, stride=2, padding=2)
        self.n3 = nn.GroupNorm(4, 2 * w)
        self.c4 = nn.Conv1d(2 * w, 2 * w, 3, stride=2, padding=1)
        self.n4 = nn.GroupNorm(4, 2 * w)
        self.fc = nn.Linear(4 * w, num_labels)

    def forward(self, x):
        h = F.relu(self.n1(self.c1(x)))
        h = F.relu(self.n2(self.c2(h)))
        h = F.relu(self.n3(self.c3(h)))
        h = F.relu(self.n4(self.c4(h)))
        return self.fc(torch.cat([h.mean(2), h.amax(2)], 1))


def make_clients(patient, site, patients_per_client, seed):
    rng = np.random.default_rng(seed)
    groups = []
    for s in np.unique(site):
        pats = np.unique(patient[site == s])
        rng.shuffle(pats)
        n = max(1, int(round(len(pats) / patients_per_client)))
        groups.extend(np.array_split(pats, n))
    return [np.flatnonzero(np.isin(patient, g)) for g in groups]


def evaluate(model, x, y):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(y), 512):
            out.append(torch.sigmoid(model(torch.from_numpy(x[i:i + 512].astype(np.float32)))).numpy())
    p = np.concatenate(out)
    auc = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])]
    pred = (p >= 0.5).astype(int)
    return {
        "macro_auc": float(np.mean(auc)),
        "auc": [float(a) for a in auc],
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1": f1_score(y, pred, average=None, zero_division=0).tolist(),
    }


def run(method, cfg, train, test):
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(int(os.environ.get("HEFL_THREADS", "4")))
    ex = cfg.extra
    clients = make_clients(train.patient, train.site, ex.get("patients_per_client", 75), cfg.seed)
    K = len(clients)
    q = ex.get("sample_rate", 0.1)
    pos = train.y.mean(0)
    pos_weight = torch.tensor(np.minimum((1 - pos) / np.maximum(pos, 1e-6), 10.0), dtype=torch.float32)
    model = EcgNet(width=cfg.width)
    dim = num_params(model)
    keep = max(1, int(round(dim * method.compress)))
    he = CKKS(cfg.poly_degree) if method.ckks else None
    memory = {}
    velocity = np.zeros(dim)
    gen = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng([cfg.seed, 11])
    noise_rng = np.random.default_rng([cfg.seed, 7])
    expected = q * K
    history = []
    for rnd in range(1, cfg.rounds + 1):
        g = flat_params(model).clone()
        chosen = np.flatnonzero(rng.random(K) < q)
        n_sel = len(chosen)
        idx = np.sort(np.random.default_rng([cfg.seed, rnd, 99]).choice(dim, keep, replace=False)) if keep < dim else np.arange(dim)
        sent, t_train = [], 0.0
        for k in chosen:
            t0 = time.perf_counter()
            ids = clients[k]
            xc = torch.from_numpy(train.x[ids].astype(np.float32))
            yc = torch.from_numpy(train.y[ids])
            local = EcgNet(width=cfg.width)
            set_flat_params(local, g)
            local.train()
            opt = torch.optim.SGD(local.parameters(), lr=cfg.lr, momentum=0.0)
            for _ in range(cfg.local_epochs):
                perm = torch.randperm(len(ids), generator=gen)
                for b in range(0, len(ids), cfg.batch_size):
                    bi = perm[b:b + cfg.batch_size]
                    loss = F.binary_cross_entropy_with_logits(local(xc[bi]), yc[bi], pos_weight=pos_weight)
                    if method.prox_mu > 0:
                        cur = torch.cat([p.reshape(-1) for p in local.parameters()])
                        loss = loss + 0.5 * method.prox_mu * ((cur - g) ** 2).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            delta = (flat_params(local) - g).double().numpy()
            acc = delta + memory.get(k, 0.0)
            msg = acc[idx].copy()
            if method.clip:
                msg = msg * min(1.0, cfg.clip_norm / max(np.linalg.norm(msg), 1e-12))
            if keep < dim:
                rest = acc.copy()
                rest[idx] -= msg
                memory[k] = rest
            if method.noise == "local":
                msg = msg + noise_rng.normal(0.0, cfg.sigma * cfg.clip_norm, keep)
            elif method.noise == "distributed":
                msg = msg + noise_rng.normal(0.0, cfg.sigma * cfg.clip_norm / np.sqrt(max(n_sel, 1)), keep)
            t_train += time.perf_counter() - t0
            sent.append(msg)
        info = {"round": rnd, "clients": int(n_sel), "train_s": t_train}
        if n_sel == 0:
            total = np.zeros(keep)
        elif he is not None:
            t0 = time.perf_counter()
            cts = [he.encrypt(m) for m in sent]
            info["encrypt_ms_per_client"] = (time.perf_counter() - t0) * 1000 / n_sel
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
        update[idx] = total / expected
        velocity = cfg.server_momentum * velocity + update
        set_flat_params(model, g + torch.from_numpy(velocity).float())
        if rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
            info.update(evaluate(model, test.x, test.y))
        if rnd == cfg.rounds:
            info["final_params"] = flat_params(model).numpy().copy()
        history.append(info)
    return history


def epsilon(sigma, rounds, sample_rate, delta=1e-5):
    import dp_accounting
    ev = dp_accounting.SelfComposedDpEvent(dp_accounting.PoissonSampledDpEvent(sample_rate, dp_accounting.GaussianDpEvent(sigma)), rounds)
    rdp = dp_accounting.rdp.RdpAccountant()
    rdp.compose(ev)
    pld = dp_accounting.pld.PLDAccountant()
    pld.compose(ev)
    return rdp.get_epsilon(delta), pld.get_epsilon(delta)


def sigma_for(eps_target, rounds, sample_rate, delta=1e-5):
    lo, hi = 0.3, 50.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if epsilon(mid, rounds, sample_rate, delta)[0] > eps_target:
            lo = mid
        else:
            hi = mid
    return hi
