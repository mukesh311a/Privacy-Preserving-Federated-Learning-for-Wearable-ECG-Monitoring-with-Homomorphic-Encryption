import os

import numpy as np

from .data import FS, HALF_AFTER, HALF_BEFORE, BeatSet, _bandpass

WAVES = {
    0: [("P", -0.18, 0.15, 0.025), ("Q", -0.03, -0.10, 0.010), ("R", 0.0, 1.10, 0.011), ("S", 0.03, -0.25, 0.011), ("T", 0.26, 0.30, 0.045)],
    1: [("P", -0.14, 0.08, 0.020), ("Q", -0.03, -0.10, 0.010), ("R", 0.0, 1.10, 0.011), ("S", 0.03, -0.25, 0.011), ("T", 0.26, 0.30, 0.045)],
    2: [("R", 0.0, 1.30, 0.035), ("S", 0.07, -0.50, 0.030), ("T", 0.32, -0.45, 0.070)],
}
RR_PRE = {0: 1.0, 1: 0.65, 2: 0.70, 3: 0.92}
PRESENCE = {1: (0.45, 0.01, 0.20), 2: (0.55, 0.01, 0.25), 3: (0.15, 0.005, 0.05)}


def patient_params(rng):
    p = {"hr": rng.uniform(55, 100), "gain": rng.uniform(0.6, 1.5), "snr_db": rng.uniform(8, 25)}
    p["waves"] = {}
    for c, waves in WAVES.items():
        p["waves"][c] = [(mu + rng.normal(0, 0.008), a * rng.lognormal(0, 0.2), w * rng.uniform(0.85, 1.2), name) for name, mu, a, w in waves]
    if rng.random() < 0.5:
        p["waves"][1][0] = (p["waves"][1][0][0], -abs(p["waves"][1][0][1]), p["waves"][1][0][2], "P")
    probs = np.zeros(4)
    for c, (has, lo, hi) in PRESENCE.items():
        if rng.random() < has:
            probs[c] = rng.uniform(lo, hi)
    probs[0] = 1.0 - probs[1:].sum()
    p["probs"] = probs
    p["wander"] = [(rng.uniform(0.05, 0.5), rng.uniform(0.02, 0.15), rng.uniform(0, 2 * np.pi)) for _ in range(2)]
    p["mains"] = rng.uniform(0.0, 0.05)
    return p


def beat_waves(p, c):
    if c == 3:
        n = [(mu, 0.5 * a, w) for mu, a, w, name in p["waves"][0] if name != "T"]
        v = [(mu, 0.5 * a, w) for mu, a, w, _ in p["waves"][2]]
        return n + v
    return [(mu, a, w) for mu, a, w, _ in p["waves"][c]]


def record(p, seconds, rng):
    base = 60.0 / p["hr"]
    labels, peaks, t = [], [], 1.0
    while t < seconds - 1.5:
        c = int(rng.choice(4, p=p["probs"])) if labels and labels[-1] == 0 else 0
        rr = base * (1 + 0.04 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.02))
        if c != 0:
            rr *= RR_PRE[c]
        t += rr
        labels.append(c)
        peaks.append(t)
        if c == 2:
            t += base * (2 - RR_PRE[2]) - base
        elif c == 1:
            t += base * 0.1
    n = int(seconds * FS)
    tt = np.arange(n) / FS
    sig = np.zeros(n)
    for i, (pk, c) in enumerate(zip(peaks, labels)):
        rr_pre = pk - peaks[i - 1] if i else base
        amp = p["gain"] * rng.lognormal(0, 0.05)
        lo, hi = int((pk - 0.4) * FS), int((pk + 0.6) * FS)
        lo, hi = max(lo, 0), min(hi, n)
        seg = tt[lo:hi] - pk
        for mu, a, w in beat_waves(p, c):
            if mu > 0.2:
                mu = mu * np.sqrt(rr_pre / base)
            sig[lo:hi] += amp * a * np.exp(-((seg - mu) ** 2) / (2 * w ** 2))
    power = np.mean(sig ** 2)
    noise = rng.normal(0, np.sqrt(power / 10 ** (p["snr_db"] / 10)), n)
    for f, a, ph in p["wander"]:
        noise += a * np.sin(2 * np.pi * f * tt + ph)
    noise += p["mains"] * np.sin(2 * np.pi * 50 * tt)
    return sig + noise, np.array([int(round(x * FS)) for x in peaks]), np.array(labels)


def segment(sig, peaks, labels):
    sig = _bandpass(sig)
    rr = np.diff(peaks) / FS
    beats, feats, ys = [], [], []
    for i in range(1, len(peaks) - 1):
        pk = peaks[i]
        if pk - HALF_BEFORE < 0 or pk + HALF_AFTER > len(sig):
            continue
        seg = sig[pk - HALF_BEFORE:pk + HALF_AFTER]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        pre, post = rr[i - 1], rr[i]
        local = rr[max(0, i - 10):i].mean()
        beats.append(seg.astype(np.float32))
        feats.append([pre, post, local, post / pre])
        ys.append(labels[i])
    feats = np.asarray(feats, dtype=np.float32)
    feats[:, :3] = feats[:, :3] / feats[:, 0].mean()
    return np.stack(beats)[:, None, :], feats, np.asarray(ys, dtype=np.int64)


def build(num_patients, seconds, seed, cache, first_id=0, snr_db=None):
    if os.path.exists(cache):
        d = np.load(cache)
        return BeatSet(d["x"], d["rr"], d["y"], d["record"])
    xs, rs, ys, recs = [], [], [], []
    for i in range(num_patients):
        rng = np.random.default_rng([seed, i])
        p = patient_params(rng)
        if snr_db is not None:
            p["snr_db"] = snr_db
        x, r, y = segment(*record(p, seconds, rng))
        xs.append(x)
        rs.append(r)
        ys.append(y)
        recs.append(np.full(len(y), first_id + i))
    out = BeatSet(np.concatenate(xs), np.concatenate(rs), np.concatenate(ys), np.concatenate(recs))
    np.savez(cache, x=out.x, rr=out.rr, y=out.y, record=out.record)
    return out
