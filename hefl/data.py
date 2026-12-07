import os
from dataclasses import dataclass

import numpy as np
import wfdb

AAMI = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
    "/": 4, "f": 4, "Q": 4,
}
CLASS_NAMES = ["N", "S", "V", "F", "Q"]

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

HALF_BEFORE = 90
HALF_AFTER = 96
FS = 360


@dataclass
class BeatSet:
    x: np.ndarray
    rr: np.ndarray
    y: np.ndarray
    record: np.ndarray


def _bandpass(signal):
    from scipy.signal import butter, filtfilt
    b, a = butter(3, [0.5 / (FS / 2), 40.0 / (FS / 2)], btype="band")
    return filtfilt(b, a, signal)


def load_record(path):
    rec = wfdb.rdrecord(path, channels=[0])
    ann = wfdb.rdann(path, "atr")
    sig = _bandpass(rec.p_signal[:, 0].astype(np.float64))
    keep = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in AAMI]
    peaks = np.array([s for s, _ in keep])
    syms = [c for _, c in keep]
    rr = np.diff(peaks) / FS
    beats, feats, labels = [], [], []
    for i in range(1, len(peaks) - 1):
        p = peaks[i]
        if syms[i] not in AAMI:
            continue
        if p - HALF_BEFORE < 0 or p + HALF_AFTER > len(sig):
            continue
        seg = sig[p - HALF_BEFORE:p + HALF_AFTER]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        pre, post = rr[i - 1], rr[i]
        lo = max(0, i - 10)
        local = rr[lo:i].mean()
        beats.append(seg.astype(np.float32))
        feats.append([pre, post, local, post / pre])
        labels.append(AAMI[syms[i]])
    feats = np.asarray(feats, dtype=np.float32)
    rec_mean = feats[:, 0].mean()
    feats[:, :3] = feats[:, :3] / rec_mean
    return np.stack(beats)[:, None, :], feats, np.asarray(labels, dtype=np.int64)


def build(data_dir, records, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        return BeatSet(z["x"], z["rr"], z["y"], z["record"])
    xs, rrs, ys, rs = [], [], [], []
    for r in records:
        x, rr, y = load_record(os.path.join(data_dir, r))
        xs.append(x)
        rrs.append(rr)
        ys.append(y)
        rs.append(np.full(len(y), int(r)))
    out = BeatSet(np.concatenate(xs), np.concatenate(rrs), np.concatenate(ys), np.concatenate(rs))
    np.savez_compressed(cache, x=out.x, rr=out.rr, y=out.y, record=out.record)
    return out
