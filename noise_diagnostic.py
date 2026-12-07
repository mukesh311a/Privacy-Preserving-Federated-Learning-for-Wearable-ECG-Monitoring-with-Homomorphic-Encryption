import json
import math
import os

from hefl.data import DS1
from hefl.ecgfl import EcgNet
from hefl.model import BeatNet, num_params
from hefl.protocol import rows
from run import MIT_ROUNDS, PTB_RATE, PTB_ROUNDS

RES = "results"


def sigmas(name):
    out = {r["target_epsilon"]: r["config"]["sigma"] for r in rows(os.path.join(RES, name, "privacy_runs.jsonl"))}
    with open(os.path.join(RES, name, "selected.json")) as f:
        sel = json.load(f)
    out[8.0] = sel["sigma"]
    return out, sel


def main():
    ptb_devices = rows(os.path.join(RES, "ptbxl", "mia_audit.jsonl"))[0]["devices_member"]
    settings = [
        ("mitbih", len(DS1), MIT_ROUNDS, num_params(BeatNet(4, width=16))),
        ("ptbxl", PTB_RATE * ptb_devices, PTB_ROUNDS, num_params(EcgNet(width=32))),
    ]
    table = []
    for name, k, rounds, dim in settings:
        sig, sel = sigmas(name)
        clip, ratio = sel["dp_clip_norm"], sel["compress"]
        for eps in sorted(sig):
            s = sig[eps]
            for method, frac in (("Central DP-FedAvg", 1.0), ("HE-FL-IoT", ratio)):
                table.append({
                    "dataset": name,
                    "eps": eps,
                    "sigma": s,
                    "method": method,
                    "per_round_coord_std": s * clip / k,
                    "accumulated_coord_std": s * clip / k * math.sqrt(rounds * frac),
                    "noise_to_signal_round": s * math.sqrt(round(frac * dim)) / k,
                })
                print(f"{name:7s} eps={eps:<4g} {method:18s} accumulated std {table[-1]['accumulated_coord_std']:.3f}")
    with open(os.path.join(RES, "noise_diagnostic.json"), "w") as f:
        json.dump(table, f, indent=1)


if __name__ == "__main__":
    main()
