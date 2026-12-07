import ast
import os
from dataclasses import dataclass

import numpy as np

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


@dataclass
class EcgSet:
    x: np.ndarray
    y: np.ndarray
    patient: np.ndarray
    site: np.ndarray
    fold: np.ndarray


def labels(db, scp):
    diag = scp[scp["diagnostic"] == 1.0]["diagnostic_class"].to_dict()
    y = np.zeros((len(db), len(SUPERCLASSES)), dtype=np.float32)
    for i, codes in enumerate(db["scp_codes"]):
        for code in ast.literal_eval(codes):
            cls = diag.get(code)
            if cls in SUPERCLASSES:
                y[i, SUPERCLASSES.index(cls)] = 1.0
    return y


def build(root, cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return EcgSet(d["x"], d["y"], d["patient"], d["site"], d["fold"])
    import pandas as pd
    import wfdb
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    y = labels(db, scp)
    keep = y.sum(1) > 0
    db, y = db[keep], y[keep]
    x = np.empty((len(db), 12, 1000), dtype=np.float16)
    for i, f in enumerate(db["filename_lr"]):
        sig = wfdb.rdsamp(os.path.join(root, f))[0].T.astype(np.float32)
        sig = (sig - sig.mean(1, keepdims=True)) / (sig.std(1, keepdims=True) + 1e-6)
        x[i] = np.clip(sig, -20, 20)
    site = db["site"].fillna(-1).astype(int).to_numpy()
    out = EcgSet(x, y, db["patient_id"].astype(int).to_numpy(), site, db["strat_fold"].to_numpy())
    np.savez(cache, x=out.x, y=out.y, patient=out.patient, site=out.site, fold=out.fold)
    return out
