import os

import numpy as np

from .data import AAMI, FS, BeatSet
from .synth import segment


def load(path):
    import wfdb
    from scipy.signal import resample_poly
    rec = wfdb.rdrecord(path, channels=[0])
    ann = wfdb.rdann(path, "atr")
    sig = resample_poly(rec.p_signal[:, 0].astype(np.float64), FS, rec.fs)
    keep = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in AAMI]
    peaks = np.array([int(round(s * FS / rec.fs)) for s, _ in keep])
    labels = np.array([AAMI[c] for _, c in keep])
    return segment(sig, peaks, labels)


def build(data_dir, cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return BeatSet(d["x"], d["rr"], d["y"], d["record"])
    names = sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".hea"))
    xs, rs, ys, recs = [], [], [], []
    for n in names:
        x, r, y = load(os.path.join(data_dir, n))
        xs.append(x)
        rs.append(r)
        ys.append(y)
        recs.append(np.full(len(y), int(n)))
    out = BeatSet(np.concatenate(xs), np.concatenate(rs), np.concatenate(ys), np.concatenate(recs))
    np.savez(cache, x=out.x, rr=out.rr, y=out.y, record=out.record)
    return out
