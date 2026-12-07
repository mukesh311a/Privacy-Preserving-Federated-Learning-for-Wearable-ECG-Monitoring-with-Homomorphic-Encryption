import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from hefl import calib
from hefl.data import DS1, DS2, BeatSet, build
from hefl.fl import NUM_CLASSES, evaluate
from hefl.model import BeatNet
from hefl.protocol import rows
from hefl.svdb import build as sbuild

ROOT = os.path.join("results", "mitbih")
KINDS = ("offset", "head")
HEAD_EPOCHS = (1, 3, 10)


def subset(ds, records):
    m = np.isin(ds.record, [int(r) for r in records])
    return BeatSet(ds.x[m], ds.rr[m], ds.y[m], ds.record[m])


def apply(params, cal, test, kind, epochs, seed):
    model = calib.load_model(params)
    if kind == "offset":
        model = calib.fit_offsets(model, cal)
    elif kind == "head":
        model = calib.fit_head(model, cal, epochs=epochs, seed=seed)
    k = test.y < NUM_CLASSES
    return evaluate(model, test.x[k], test.rr[k], test.y[k])


def public_only(cal, test, seed, epochs=10, lr=1e-3):
    torch.manual_seed(seed)
    k = cal.y < NUM_CLASSES
    x, rr, y = torch.from_numpy(cal.x[k]), torch.from_numpy(cal.rr[k]), torch.from_numpy(cal.y[k])
    w = calib.class_weights(cal.y[k])
    model = BeatNet(NUM_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), 256):
            bi = perm[i:i + 256]
            loss = F.cross_entropy(model(x[bi], rr[bi]), y[bi], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    t = test.y < NUM_CLASSES
    return evaluate(model, test.x[t], test.rr[t], test.y[t])


def select(cal):
    ds1 = build("data/mitdb", DS1, "cache/ds1.npz")
    rng = np.random.default_rng(2026)
    pats = np.array(DS1)
    rng.shuffle(pats)
    val = subset(ds1, sorted(pats[:5]))
    with open(os.path.join(ROOT, "selected.json")) as f:
        sel = json.load(f)
    tune = rows(os.path.join(ROOT, "tuning_runs.jsonl"))
    np_row = max([r for r in tune if r["key"].startswith(("A ", "M "))], key=lambda r: r["final"]["macro_f1"])
    dp_row = max([r for r in tune if r["key"].startswith("DP ")], key=lambda r: r["final"]["macro_f1"])
    out, scores = [], {}
    for kind in KINDS:
        for e in (HEAD_EPOCHS if kind == "head" else (0,)):
            vals = []
            for row in (np_row, dp_row):
                p = np.load(os.path.join(ROOT, "params", row["params_file"]))
                r = apply(p, cal, val, kind, e, 0)
                vals.append(r["macro_f1"])
                out.append({"kind": kind, "epochs": e, "model": row["key"], "macro_f1": r["macro_f1"], "se": r["se"]})
            scores[(kind, e)] = float(np.mean(vals))
    best = max(scores, key=scores.get)
    pub = {e: public_only(cal, val, 0, epochs=e)["macro_f1"] for e in (3, 10, 30)}
    pub_e = max(pub, key=pub.get)
    with open(os.path.join(ROOT, "calibration_selection.json"), "w") as f:
        json.dump({"runs": out, "mean_macro_f1": {f"{k}:{e}": v for (k, e), v in scores.items()}, "chosen": {"kind": best[0], "epochs": best[1]}, "public_only_val": pub, "public_only_epochs": pub_e, "selected_settings": sel}, f, indent=2)
    return best


def final(cal, seeds):
    with open(os.path.join(ROOT, "calibration_selection.json")) as f:
        js = json.load(f)
    ch, pub_e = js["chosen"], js["public_only_epochs"]
    ds2 = build("data/mitdb", DS2, "cache/ds2.npz")
    log = os.path.join(ROOT, "final_calibrated.jsonl")
    done = {r["key"] for r in rows(log)}
    for row in rows(os.path.join(ROOT, "final_runs.jsonl")):
        key = row["key"] + " +calibration"
        if key in done or "params_file" not in row:
            continue
        p = np.load(os.path.join(ROOT, "params", row["params_file"]))
        r = apply(p, cal, ds2, ch["kind"], ch["epochs"], row["seed"])
        with open(log, "a") as f:
            f.write(json.dumps({"key": key, "base": row["key"], "seed": row["seed"], "calibration": ch, "final": {k: r[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "se", "ppv", "confusion")}}) + "\n")
        print(key, round(r["macro_f1"], 4), flush=True)
    for seed in seeds:
        key = f"Public data only seed={seed}"
        if key in done:
            continue
        r = public_only(cal, ds2, seed, epochs=pub_e)
        with open(log, "a") as f:
            f.write(json.dumps({"key": key, "seed": seed, "final": {k: r[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "se", "ppv", "confusion")}}) + "\n")
        print(key, round(r["macro_f1"], 4), flush=True)


def privacy(cal):
    with open(os.path.join(ROOT, "calibration_selection.json")) as f:
        ch = json.load(f)["chosen"]
    ds2 = build("data/mitdb", DS2, "cache/ds2.npz")
    log = os.path.join(ROOT, "privacy_calibrated.jsonl")
    done = {r["key"] for r in rows(log)}
    for row in rows(os.path.join(ROOT, "privacy_runs.jsonl")):
        key = row["key"] + " +calibration"
        if key in done or "params_file" not in row:
            continue
        p = np.load(os.path.join(ROOT, "params", row["params_file"]))
        r = apply(p, cal, ds2, ch["kind"], ch["epochs"], row["seed"])
        with open(log, "a") as f:
            f.write(json.dumps({"key": key, "base": row["key"], "seed": row["seed"], "target_epsilon": row["target_epsilon"], "calibration": ch, "final": {k: r[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "se", "ppv", "confusion")}}) + "\n")
        print(key, round(r["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    cal = sbuild("data/svdb", "cache/svdb.npz")
    if sys.argv[1] == "select":
        print(select(cal))
    elif sys.argv[1] == "privacy":
        privacy(cal)
    else:
        final(cal, range(5))
