import json
import os
import time
from dataclasses import asdict, replace

import numpy as np

from .fl import Method

LRS = (0.05, 0.1, 0.2)
EPOCHS = (1, 2)
MOMENTA = (0.5, 0.9)
CLIPS = (0.03, 0.1, 0.3)
DP_MOMENTA = (0.0, 0.9)
RATIOS = (0.1, 0.25, 0.5)
MUS = (0.001, 0.01, 0.1)


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def overhead(hist):
    out = {}
    for k in ("train_s", "clients", "encrypt_ms_per_client", "aggregate_ms", "decrypt_ms", "upload_bytes_per_client", "ckks_abs_error"):
        v = [h[k] for h in hist if k in h]
        if v:
            out[k] = float(np.max(v)) if k == "ckks_abs_error" else float(np.mean(v))
    return out


class Protocol:
    def __init__(self, out_dir, runner, metric, final_keys, base_cfg, sigma, eps_fn):
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.tune_log = os.path.join(out_dir, "tuning_runs.jsonl")
        self.final_log = os.path.join(out_dir, "final_runs.jsonl")
        self.runner = runner
        self.metric = metric
        self.final_keys = final_keys
        self.base = base_cfg
        self.sigma = sigma
        self.eps_fn = eps_fn

    def execute(self, log, key, method, cfg, train, test, extra=None):
        t0 = time.perf_counter()
        hist = self.runner(method, cfg, train, test)
        last = hist[-1]
        row = {
            "key": key,
            "method": asdict(method),
            "config": asdict(cfg),
            "seconds": round(time.perf_counter() - t0, 1),
            "final": {k: last[k] for k in self.final_keys},
            "curve": [{"round": h["round"], self.metric: h[self.metric]} for h in hist if self.metric in h],
            "overhead": overhead(hist),
        }
        if extra:
            row.update(extra)
        if "final_params" in last:
            pdir = os.path.join(self.out, "params")
            os.makedirs(pdir, exist_ok=True)
            name = "".join(ch if ch.isalnum() or ch in "=.-" else "_" for ch in key)
            np.save(os.path.join(pdir, name + ".npy"), last["final_params"])
            row["params_file"] = name + ".npy"
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(key, round(last[self.metric], 4), row["seconds"], flush=True)
        return row

    def best(self, prefix):
        cand = [r for r in rows(self.tune_log) if r["key"].startswith(prefix)]
        return max(cand, key=lambda r: r["final"][self.metric])

    def tune(self, train, val):
        done = {r["key"] for r in rows(self.tune_log)}

        def go(key, method, cfg):
            if key not in done:
                self.execute(self.tune_log, key, method, cfg, train, val)

        for lr in LRS:
            for e in EPOCHS:
                go(f"A lr={lr} E={e}", Method("FedAvg"), replace(self.base, lr=lr, local_epochs=e))
        a = self.best("A ")["config"]
        for b in MOMENTA:
            go(f"M lr={a['lr']} E={a['local_epochs']} beta={b}", Method("FedAvg"), replace(self.base, lr=a["lr"], local_epochs=a["local_epochs"], server_momentum=b))
        for c in CLIPS:
            for b in DP_MOMENTA:
                go(f"DP C={c} beta={b}", Method("DP", noise="central", clip=True), replace(self.base, lr=a["lr"], local_epochs=a["local_epochs"], clip_norm=c, sigma=self.sigma, server_momentum=b))
        np_cfg = self.nonprivate()
        for r in RATIOS:
            go(f"COMP r={r}", Method("Compress", compress=r), np_cfg)
        if np_cfg.server_momentum > 0:
            for r in RATIOS:
                go(f"COMP r={r} beta=0.0", Method("Compress", compress=r), replace(np_cfg, server_momentum=0.0))
        for mu in MUS:
            go(f"PROX mu={mu}", Method("FedProx", prox_mu=mu), np_cfg)

    def nonprivate(self):
        cand = [r for r in rows(self.tune_log) if r["key"].startswith(("A ", "M "))]
        c = max(cand, key=lambda r: r["final"][self.metric])["config"]
        return replace(self.base, lr=c["lr"], local_epochs=c["local_epochs"], server_momentum=c["server_momentum"])

    def selected(self):
        np_cfg = self.nonprivate()
        dp = self.best("DP ")["config"]
        comp = self.best("COMP ")
        sel = {
            "lr": np_cfg.lr,
            "local_epochs": np_cfg.local_epochs,
            "server_momentum": np_cfg.server_momentum,
            "dp_clip_norm": dp["clip_norm"],
            "dp_server_momentum": dp["server_momentum"],
            "sigma": self.sigma,
            "compress": comp["method"]["compress"],
            "compress_server_momentum": comp["config"]["server_momentum"],
            "prox_mu": self.best("PROX ")["method"]["prox_mu"],
        }
        with open(os.path.join(self.out, "selected.json"), "w") as f:
            json.dump(sel, f, indent=2)
        return sel

    def plan(self, sel, base=None):
        base = base or self.base
        np_cfg = replace(base, lr=sel["lr"], local_epochs=sel["local_epochs"], server_momentum=sel["server_momentum"])
        dp_cfg = replace(np_cfg, clip_norm=sel["dp_clip_norm"], sigma=sel["sigma"], server_momentum=sel["dp_server_momentum"])
        comp_cfg = replace(np_cfg, server_momentum=sel.get("compress_server_momentum", sel["server_momentum"]))
        r, mu = sel["compress"], sel["prox_mu"]
        return [
            (Method("FedAvg"), np_cfg),
            (Method("FedProx", prox_mu=mu), np_cfg),
            (Method("Compression only", compress=r), comp_cfg),
            (Method("CKKS only", ckks=True), np_cfg),
            (Method("Central DP-FedAvg", noise="central", clip=True), dp_cfg),
            (Method("Local DP-FedAvg", noise="local", clip=True), dp_cfg),
            (Method("HE-FL-IoT without compression", noise="distributed", clip=True, ckks=True), dp_cfg),
            (Method("HE-FL-IoT without DP", compress=r, ckks=True), comp_cfg),
            (Method("HE-FL-IoT", noise="distributed", clip=True, compress=r, ckks=True), dp_cfg),
        ]

    def final(self, train, test, seeds):
        sel = self.selected()
        done = {r["key"] for r in rows(self.final_log)}
        for seed in seeds:
            for m, c in self.plan(sel):
                key = f"{m.name} seed={seed}"
                if key in done:
                    continue
                eps = list(self.eps_fn(c)) if m.noise != "none" else None
                self.execute(self.final_log, key, m, replace(c, seed=seed), train, test, {"seed": seed, "epsilon_rdp_pld": eps})
