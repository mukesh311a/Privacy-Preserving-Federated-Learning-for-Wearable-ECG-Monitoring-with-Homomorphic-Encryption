import json
import os
import sys
from dataclasses import replace

import numpy as np

from hefl import ecgfl, fl
from hefl.fl import Method, RunConfig
from hefl.protocol import Protocol, rows
from run import BEAT_KEYS, DELTA, MIT_ROUNDS, PTB_KEYS, PTB_RATE, PTB_ROUNDS

MIT = os.path.join("results", "mitbih")
PTB = os.path.join("results", "ptbxl")
STREAM_A = ("HE-FL-IoT", "Central DP-FedAvg", "HE-FL-IoT without compression", "Local DP-FedAvg")
STREAM_B = ("FedAvg", "FedProx", "Compression only", "CKKS only", "HE-FL-IoT without DP")


def selected(root):
    with open(os.path.join(root, "selected.json")) as f:
        return json.load(f)


def mit_protocol():
    from run import mit_sigma
    base = RunConfig(rounds=MIT_ROUNDS, num_clients=0)
    return Protocol(MIT, fl.run, "macro_f1", BEAT_KEYS, base, mit_sigma(), lambda c: fl.epsilon(c.sigma, c.rounds, DELTA))


def mit_data():
    from hefl.data import DS1, DS2, build
    return build("data/mitdb", DS1, "cache/ds1.npz"), build("data/mitdb", DS2, "cache/ds2.npz")


def control(p, sel, log, train, test, eps_list, sigma_fn, eps_fn):
    done = {r["key"] for r in rows(log)}
    m0, c0 = {m.name: (m, c) for m, c in p.plan(sel)}["Central DP-FedAvg"]
    m = Method("Central DP-FedAvg with compression", noise="central", clip=True, compress=sel["compress"])
    for eps in eps_list:
        sigma = sel["sigma"] if eps == 8.0 else sigma_fn(eps)
        for seed in range(3):
            key = f"control eps={eps:g} {m.name} seed={seed}"
            if key in done:
                continue
            c = replace(c0, sigma=sigma, seed=seed)
            p.execute(log, key, m, c, train, test, {"stage": "control", "seed": seed, "target_epsilon": eps, "epsilon_rdp_pld": list(eps_fn(c))})


def seeds(p, sel, log, train, test, names):
    done = {r["key"] for r in rows(log)} | {r["key"] for r in rows(p.final_log)}
    pick = {m.name: (m, c) for m, c in p.plan(sel)}
    for seed in (3, 4):
        for name in names:
            key = f"{name} seed={seed}"
            if key in done:
                continue
            m, c = pick[name]
            eps = list(p.eps_fn(c)) if m.noise != "none" else None
            p.execute(log, key, m, replace(c, seed=seed), train, test, {"seed": seed, "epsilon_rdp_pld": eps})


def sensitivity(p, sel, log, train, test, ratios):
    done = {r["key"] for r in rows(log)}
    m0, c0 = {m.name: (m, c) for m, c in p.plan(sel)}["HE-FL-IoT"]
    for seed in range(3):
        for r in ratios:
            key = f"sensitivity r={r:g} HE-FL-IoT seed={seed}"
            if key in done:
                continue
            m = replace(m0, compress=r)
            c = replace(c0, seed=seed)
            p.execute(log, key, m, c, train, test, {"stage": "sensitivity", "seed": seed, "compress": r, "epsilon_rdp_pld": list(p.eps_fn(c))})


def calibrate(src, dst):
    from calibrate import apply
    from hefl.data import DS2, build
    from hefl.svdb import build as sbuild
    with open(os.path.join(MIT, "calibration_selection.json")) as f:
        ch = json.load(f)["chosen"]
    cal = sbuild("data/svdb", "cache/svdb.npz")
    ds2 = build("data/mitdb", DS2, "cache/ds2.npz")
    done = {r["key"] for r in rows(dst)}
    for row in rows(src):
        key = row["key"] + " +calibration"
        if key in done or "params_file" not in row:
            continue
        prm = np.load(os.path.join(MIT, "params", row["params_file"]))
        r = apply(prm, cal, ds2, ch["kind"], ch["epochs"], row["seed"])
        out = {"key": key, "base": row["key"], "seed": row["seed"], "calibration": ch, "final": {k: r[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "se", "ppv", "confusion")}}
        if "target_epsilon" in row:
            out["target_epsilon"] = row["target_epsilon"]
        with open(dst, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(key, round(r["macro_f1"], 4), flush=True)


def stream_a():
    from hefl.fl import sigma_for
    p, sel = mit_protocol(), selected(MIT)
    train, test = mit_data()
    log = os.path.join(MIT, "control_runs.jsonl")
    control(p, sel, log, train, test, (4.0, 8.0), lambda e: sigma_for(e, MIT_ROUNDS, DELTA), p.eps_fn)
    calibrate(log, os.path.join(MIT, "control_calibrated.jsonl"))
    log = os.path.join(MIT, "extra_seeds_a.jsonl")
    seeds(p, sel, log, train, test, STREAM_A)
    calibrate(log, os.path.join(MIT, "extra_calibrated_a.jsonl"))


def stream_ptb():
    from hefl.ptbxl import EcgSet
    from hefl.ptbxl import build as pbuild
    base = RunConfig(rounds=PTB_ROUNDS, batch_size=32, width=32, eval_every=25, extra={"patients_per_client": 75, "sample_rate": PTB_RATE})
    with open(os.path.join("results", "ptbxl", "sigma.json")) as f:
        s = json.load(f)["sigma"]
    eps_fn = lambda c: ecgfl.epsilon(c.sigma, c.rounds, PTB_RATE, DELTA)
    p = Protocol(PTB, ecgfl.run, "macro_auc", PTB_KEYS, base, s, eps_fn)
    d = pbuild("data/ptbxl", "cache/ptbxl100.npz")
    train = EcgSet(*(a[d.fold <= 8] for a in (d.x, d.y, d.patient, d.site, d.fold)))
    test = EcgSet(*(a[d.fold == 10] for a in (d.x, d.y, d.patient, d.site, d.fold)))
    del d
    if len(sys.argv) > 2 and sys.argv[2] == "sens":
        sensitivity(p, selected(PTB), os.path.join(PTB, "sensitivity_runs.jsonl"), train, test, (0.1, 0.25))
    else:
        control(p, selected(PTB), os.path.join(PTB, "control_runs.jsonl"), train, test, (8.0,), None, eps_fn)


def stream_mit_sens():
    p, sel = mit_protocol(), selected(MIT)
    train, test = mit_data()
    log = os.path.join(MIT, "sensitivity_runs.jsonl")
    sensitivity(p, sel, log, train, test, (0.1, 0.5))
    calibrate(log, os.path.join(MIT, "sensitivity_calibrated.jsonl"))


def stream_b():
    p, sel = mit_protocol(), selected(MIT)
    train, test = mit_data()
    log = os.path.join(MIT, "extra_seeds_b.jsonl")
    seeds(p, sel, log, train, test, STREAM_B)
    calibrate(log, os.path.join(MIT, "extra_calibrated_b.jsonl"))


if __name__ == "__main__":
    {"a": stream_a, "ptb": stream_ptb, "b": stream_b, "mitsens": stream_mit_sens}[sys.argv[1]]()
