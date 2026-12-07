import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from hefl.ecgfl import EcgNet, make_clients
from hefl.model import set_flat_params
from hefl.ptbxl import build

torch.set_num_threads(int(os.environ.get("HEFL_THREADS", "2")))
ROOT = os.path.join("results", "ptbxl")
MODELS = [f"{n}_seed={s}" for n in ("FedAvg", "HE-FL-IoT_without_DP", "Central_DP-FedAvg", "HE-FL-IoT") for s in range(3)]
MODELS += [f"privacy_eps={e}_{n}_seed={s}" for e in (1, 2, 4, 16) for n in ("Central_DP-FedAvg", "HE-FL-IoT") for s in range(3)]


def losses(params, x, y):
    m = EcgNet(width=32)
    set_flat_params(m, torch.from_numpy(params.astype(np.float32)))
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(y), 512):
            z = m(torch.from_numpy(x[i:i + 512].astype(np.float32)))
            out.append(F.binary_cross_entropy_with_logits(z, torch.from_numpy(y[i:i + 512]).float(), reduction="none").sum(1).numpy())
    return np.concatenate(out)


def group_scores(loss, groups):
    return np.array([loss[g].mean() for g in groups])


def main():
    d = build("data/ptbxl", "cache/ptbxl100.npz")
    tr, te = d.fold <= 8, d.fold == 10
    x = np.concatenate([d.x[tr], d.x[te]])
    y = np.concatenate([d.y[tr], d.y[te]])
    member = np.r_[np.ones(tr.sum()), np.zeros(te.sum())]
    pat_tr, site_tr = d.patient[tr], d.site[tr]
    pat_te, site_te = d.patient[te], d.site[te]
    del d
    out = os.path.join(ROOT, "mia_audit.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["model"] for l in open(out)}
    n_tr = int(member.sum())
    for name in MODELS:
        f = os.path.join(ROOT, "params", name + ".npy")
        if name in done or not os.path.exists(f):
            continue
        p = np.load(f)
        if not np.all(np.isfinite(p)):
            continue
        seed = int(name.rsplit("=", 1)[1])
        loss = losses(p, x, y)
        rec_auc = roc_auc_score(member, -loss)
        cl_tr = make_clients(pat_tr, site_tr, 75, seed)
        cl_te = [g + n_tr for g in make_clients(pat_te, site_te, 75, seed)]
        s = np.r_[group_scores(loss, cl_tr), group_scores(loss, cl_te)]
        lab = np.r_[np.ones(len(cl_tr)), np.zeros(len(cl_te))]
        dev_auc = roc_auc_score(lab, -s)
        gap = float(loss[n_tr:].mean() - loss[:n_tr].mean())
        row = {"model": name, "record_auc": float(rec_auc), "device_auc": float(dev_auc), "devices_member": len(cl_tr), "devices_nonmember": len(cl_te), "loss_gap": gap}
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(row, flush=True)


if __name__ == "__main__":
    main()
