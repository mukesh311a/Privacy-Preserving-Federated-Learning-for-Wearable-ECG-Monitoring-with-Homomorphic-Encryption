import json
import os
import sys

import numpy as np

from hefl import ecgfl, fl
from hefl.data import DS1, DS2, BeatSet, build
from hefl.fl import RunConfig
from hefl.protocol import Protocol

MIT_ROUNDS, MIT_EPS, DELTA = 100, 8.0, 1e-5
PTB_ROUNDS, PTB_RATE = 300, 0.1
BEAT_KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "se", "ppv", "confusion")
PTB_KEYS = ("macro_auc", "auc", "macro_f1", "f1")
PRIV_EPS = (1.0, 2.0, 4.0, 16.0)
PRIV_METHODS = ("Central DP-FedAvg", "HE-FL-IoT")


def subset(ds, records):
    m = np.isin(ds.record, [int(r) for r in records])
    return BeatSet(ds.x[m], ds.rr[m], ds.y[m], ds.record[m])


def mit_sigma():
    path = os.path.join("results", "mitbih", "sigma.json")
    with open(path) as f:
        return json.load(f)["sigma"]


def privacy(p, train, test, sigma_fn):
    from dataclasses import replace
    from hefl.protocol import rows
    with open(os.path.join(p.out, "selected.json")) as f:
        sel = json.load(f)
    log = os.path.join(p.out, "privacy_runs.jsonl")
    done = {r["key"] for r in rows(log)}
    pick = {m.name: (m, c) for m, c in p.plan(sel)}
    sigmas = {eps: sigma_fn(eps) for eps in PRIV_EPS}
    for seed in range(3):
        for eps in PRIV_EPS:
            for name in PRIV_METHODS:
                key = f"privacy eps={eps:g} {name} seed={seed}"
                if key in done:
                    continue
                m, c = pick[name]
                c = replace(c, sigma=sigmas[eps], seed=seed)
                p.execute(log, key, m, c, train, test, {"stage": "privacy", "seed": seed, "target_epsilon": eps, "epsilon_rdp_pld": list(p.eps_fn(c))})


def mitbih(stage, lo=0, hi=0):
    base = RunConfig(rounds=MIT_ROUNDS, num_clients=0)
    s = mit_sigma()
    p = Protocol(os.path.join("results", "mitbih"), fl.run, "macro_f1", BEAT_KEYS, base, s, lambda c: fl.epsilon(c.sigma, c.rounds, DELTA))
    ds1 = build("data/mitdb", DS1, "cache/ds1.npz")
    rng = np.random.default_rng(2026)
    pats = np.array(DS1)
    rng.shuffle(pats)
    if stage == "privacy":
        from hefl.fl import sigma_for
        privacy(p, ds1, build("data/mitdb", DS2, "cache/ds2.npz"), lambda e: sigma_for(e, MIT_ROUNDS, DELTA))
        return
    p.tune(subset(ds1, sorted(pats[5:])), subset(ds1, sorted(pats[:5])))
    if stage != "tune":
        p.final(ds1, build("data/mitdb", DS2, "cache/ds2.npz"), range(lo, hi))


def synthetic(stage):
    from hefl import synth
    from hefl.protocol import rows
    from dataclasses import replace
    base = RunConfig(rounds=MIT_ROUNDS, num_clients=0)
    s = mit_sigma()
    p = Protocol(os.path.join("results", "synthetic"), fl.run, "macro_f1", BEAT_KEYS, base, s, lambda c: fl.epsilon(c.sigma, c.rounds, DELTA))
    with open(os.path.join("results", "mitbih", "selected.json")) as f:
        sel = json.load(f)

    def data(snr=None):
        tag = "" if snr is None else f"_snr{snr}"
        return (synth.build(60, 600, 101, f"cache/synth_train{tag}.npz", 0, snr), synth.build(30, 600, 202, f"cache/synth_test{tag}.npz", 1000, snr))

    done = {r["key"] for r in rows(p.final_log)}
    plan = p.plan(sel)
    pick = {m.name: (m, c) for m, c in plan}

    def go(key, name, train, test, extra, **kw):
        if key in done:
            return
        m, c = pick[name]
        c = replace(c, **kw)
        eps = list(fl.epsilon(c.sigma, c.rounds, DELTA)) if m.noise != "none" else None
        p.execute(p.final_log, key, m, c, train, test, dict(extra, epsilon_rdp_pld=eps))

    if stage == "main":
        train, test = data()
        for seed in range(3):
            for m, _ in plan:
                go(f"main {m.name} seed={seed}", m.name, train, test, {"stage": "main", "seed": seed, "clients": 60}, seed=seed)
    if stage == "scale":
        train, test = data()
        for k in (10, 20, 30):
            for name in ("FedAvg", "Central DP-FedAvg", "HE-FL-IoT"):
                go(f"scale K={k} {name}", name, train, test, {"stage": "scale", "seed": 0, "clients": k}, num_clients=k)
    if stage == "scale2":
        train, test = data()
        for k in (10, 20, 30, 60):
            go(f"scale2 K={k} FedAvg beta=0.0 seed=0", "FedAvg", train, test, {"stage": "scale2", "seed": 0, "clients": k}, num_clients=k, server_momentum=0.0)
        for seed in (1, 2):
            for k in (10, 20, 30):
                for name in ("FedAvg", "Central DP-FedAvg", "HE-FL-IoT"):
                    mom = {"server_momentum": 0.0} if name == "FedAvg" else {}
                    go(f"scale2 K={k} {name} seed={seed}", name, train, test, {"stage": "scale2", "seed": seed, "clients": k}, num_clients=k, seed=seed, **mom)
    if stage == "devices":
        train, test = data()
        pats = np.unique(train.record)
        for k in (10, 20, 30, 45):
            part = subset(train, pats[:k])
            for seed in range(3):
                for name in ("FedAvg", "Central DP-FedAvg", "HE-FL-IoT"):
                    if name == "FedAvg" and seed > 0:
                        continue
                    go(f"devices K={k} {name} seed={seed}", name, part, test, {"stage": "devices", "seed": seed, "clients": k}, seed=seed)
    if stage == "snr":
        for snr in (5, 15, 25):
            train, test = data(snr)
            for name in ("FedAvg", "HE-FL-IoT"):
                go(f"snr={snr} {name}", name, train, test, {"stage": "snr", "seed": 0, "clients": 60, "snr_db": snr})


def ptbxl(stage, lo=0, hi=0):
    from hefl.ptbxl import EcgSet
    from hefl.ptbxl import build as pbuild
    base = RunConfig(rounds=PTB_ROUNDS, batch_size=32, width=32, eval_every=25, extra={"patients_per_client": 75, "sample_rate": PTB_RATE})
    with open(os.path.join("results", "ptbxl", "sigma.json")) as f:
        s = json.load(f)["sigma"]
    p = Protocol(os.path.join("results", "ptbxl"), ecgfl.run, "macro_auc", PTB_KEYS, base, s, lambda c: ecgfl.epsilon(c.sigma, c.rounds, PTB_RATE, DELTA))
    d = pbuild("data/ptbxl", "cache/ptbxl100.npz")

    def part(m):
        return EcgSet(d.x[m], d.y[m], d.patient[m], d.site[m], d.fold[m])

    train = part(d.fold <= 8)
    other = part(d.fold == (9 if stage == "tune" else 10))
    del d
    if stage == "privacy":
        privacy(p, train, other, lambda e: ecgfl.sigma_for(e, PTB_ROUNDS, PTB_RATE, DELTA))
    elif stage == "tune":
        p.tune(train, other)
    else:
        p.final(train, other, range(lo, hi))


if __name__ == "__main__":
    name, stage = sys.argv[1], sys.argv[2]
    if name == "mitbih":
        mitbih(stage, *[int(a) for a in sys.argv[3:]])
    elif name == "ptbxl":
        ptbxl(stage, *[int(a) for a in sys.argv[3:]])
    else:
        for s in sys.argv[2:]:
            synthetic(s)
