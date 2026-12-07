import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

MM = 1 / 25.4
OUT = os.path.join("outputs", "figures")
RES = "results"
M = os.path.join(RES, "mitbih")
P = os.path.join(RES, "ptbxl")

BLUE, ORANGE, GREEN, PINK, SKY, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#7F7F7F"
STYLE = {
    "FedAvg": (BLUE, "o"),
    "Central DP-FedAvg": (ORANGE, "s"),
    "Local DP-FedAvg": (PINK, "v"),
    "HE-FL-IoT without compression": (SKY, "D"),
    "HE-FL-IoT": (GREEN, "^"),
}
SHORT = {"HE-FL-IoT without DP": "HE-FL-IoT without DP", "HE-FL-IoT without compression": "HE-FL-IoT without compression"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def group(path):
    out = {}
    for r in rows(path):
        name = re.sub(r" seed=\d+", "", r["key"])
        out.setdefault(name, []).append(r)
    return out


def merged(*paths):
    out = {}
    for p in paths:
        if os.path.exists(p):
            for k, v in group(p).items():
                seen = {r["seed"] for r in out.get(k, [])}
                out.setdefault(k, []).extend(r for r in v if r["seed"] not in seen)
    return out


def mitbih():
    return merged(os.path.join(M, "final_runs.jsonl"), os.path.join(M, "extra_seeds_a.jsonl"), os.path.join(M, "extra_seeds_b.jsonl"))


def mitbih_cal():
    return merged(os.path.join(M, "final_calibrated.jsonl"), os.path.join(M, "extra_calibrated_a.jsonl"), os.path.join(M, "extra_calibrated_b.jsonl"))


def ptbxl():
    return group(os.path.join(P, "final_runs.jsonl"))


def msd(vals):
    v = np.asarray(vals, float)
    return v.mean(axis=0), (v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros_like(v.mean(axis=0)))


def f1(rs):
    return [r["final"]["macro_f1"] for r in rs]


def auc(rs):
    return [r["final"]["macro_auc"] for r in rs]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"Title": name, "Creator": None, "Producer": None})
    fig.savefig(os.path.join(OUT, "png", name + ".png"), dpi=300)
    plt.close(fig)


def panel_label(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def tidy(ax, axis="y"):
    ax.grid(axis=axis, lw=0.4, color="0.9")
    ax.set_axisbelow(True)


def learning_curves():
    mit, ptb = mitbih(), ptbxl()
    names = ["FedAvg", "Central DP-FedAvg", "Local DP-FedAvg", "HE-FL-IoT without compression", "HE-FL-IoT"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(176 * MM, 62 * MM), gridspec_kw={"wspace": 0.24})
    for ax, src, metric, lab in ((a, mit, "macro_f1", "Macro-F1, MIT-BIH test set (DS2)"), (b, ptb, "macro_auc", "Macro-AUC, PTB-XL test fold")):
        for n in names:
            if src is mit and diverged(src[n]):
                continue
            col, mk = STYLE[n]
            curves = [r["curve"] for r in src[n]]
            rounds = np.array([c["round"] for c in curves[0]])
            mu, sd = msd([[c[metric] for c in cv] for cv in curves])
            ax.plot(rounds, mu, color=col, marker=mk, ms=3.5, markevery=max(1, len(rounds) // 6), label=n, lw=1.5 if n == "HE-FL-IoT" else 1.0)
            ax.fill_between(rounds, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        ax.set_xlabel("Communication round")
        ax.set_ylabel(lab)
        tidy(ax, "both")
    a.set_ylim(0, 0.7)
    b.set_ylim(0.5, 0.92)
    hs = [Line2D([], [], color=STYLE[n][0], marker=STYLE[n][1], ms=3.5, lw=1.5 if n == "HE-FL-IoT" else 1.0, label=n) for n in names]
    a.legend(handles=hs, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.1), ncol=5, fontsize=7.5, borderaxespad=0.0, columnspacing=1.3, handlelength=1.8)
    panel_label(a, "(a)")
    panel_label(b, "(b)")
    save(fig, "new_learning_curves")


def per_class():
    mit, cal, ptb = mitbih(), mitbih_cal(), ptbxl()
    fig, (a, b) = plt.subplots(1, 2, figsize=(176 * MM, 66 * MM), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.22})
    groups = [("FedAvg", mit["FedAvg"], BLUE, None), ("Central DP-FedAvg", mit["Central DP-FedAvg"], ORANGE, None), ("HE-FL-IoT", mit["HE-FL-IoT"], GREEN, None), ("HE-FL-IoT + calibration", cal["HE-FL-IoT +calibration"], GREEN, "////")]
    x = np.arange(4)
    w = 0.2
    for i, (lab, rs, col, hatch) in enumerate(groups):
        mu, sd = msd([np.array(r["final"]["se"]) * 100 for r in rs])
        a.bar(x + (i - 1.5) * w, mu, w, yerr=sd, color="white" if hatch else col, edgecolor=col if hatch else "0.2", hatch=hatch, lw=0.6, error_kw={"elinewidth": 0.6, "capsize": 1.2}, label=lab)
    a.set_xticks(x)
    a.set_xticklabels(["N", "S", "V", "F"])
    a.set_xlabel("Beat class (AAMI)")
    a.set_ylabel("Sensitivity (%)")
    a.set_ylim(0, 110)
    tidy(a)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, borderaxespad=0.3)
    panel_label(a, "(a)")
    names = ["FedAvg", "Central DP-FedAvg", "Local DP-FedAvg", "HE-FL-IoT"]
    x = np.arange(5)
    for i, n in enumerate(names):
        col, mk = STYLE[n]
        mu, sd = msd([r["final"]["auc"] for r in ptb[n]])
        b.errorbar(x + (i - 1.5) * 0.12, mu, yerr=sd, fmt=mk, color=col, ms=4.5, elinewidth=0.6, capsize=1.5, label=n)
    b.set_xticks(x)
    b.set_xticklabels(["NORM", "MI", "STTC", "CD", "HYP"])
    b.set_ylabel("AUC")
    b.set_ylim(0.55, 0.97)
    tidy(b)
    b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, borderaxespad=0.3)
    panel_label(b, "(b)")
    save(fig, "new_per_class")


def calibration():
    mit, cal = mitbih(), mitbih_cal()
    ctl = "control eps=8 Central DP-FedAvg with compression"
    cb = group(os.path.join(M, "control_runs.jsonl"))[ctl]
    cc = group(os.path.join(M, "control_calibrated.jsonl"))[ctl + " +calibration"]
    pub = f1(cal["Public data only (SVDB)"]) if "Public data only (SVDB)" in cal else [r["final"]["macro_f1"] for r in rows(os.path.join(M, "final_calibrated.jsonl")) if r["key"].startswith("Public data only")]
    items = [
        ("HE-FL-IoT", f1(mit["HE-FL-IoT"]), f1(cal["HE-FL-IoT +calibration"])),
        ("HE-FL-IoT without compression", f1(mit["HE-FL-IoT without compression"]), f1(cal["HE-FL-IoT without compression +calibration"])),
        ("Local DP-FedAvg", f1(mit["Local DP-FedAvg"]), f1(cal["Local DP-FedAvg +calibration"])),
        ("Central DP-FedAvg with compression", f1(cb), f1(cc)),
        ("Central DP-FedAvg", f1(mit["Central DP-FedAvg"]), f1(cal["Central DP-FedAvg +calibration"])),
    ]
    for n in ["HE-FL-IoT without DP", "CKKS only", "Compression only", "FedProx", "FedAvg"]:
        items.append((n, f1(mit[n]), f1(cal[n + " +calibration"])))
    y = np.array([0, 1, 2, 3, 4, 5.6, 6.6, 7.6, 8.6, 9.6])
    fig, ax = plt.subplots(figsize=(140 * MM, 76 * MM))
    pm, ps = msd(pub)
    ax.axvspan(pm - ps, pm + ps, color="0.92", zorder=0)
    ax.axvline(pm, color="0.4", lw=0.8, ls="--", zorder=1)
    ax.text(pm, 10.3, "public data only", fontsize=7, color="0.3", ha="center", va="bottom", bbox=dict(fc="0.92", ec="none", pad=0.6))
    ax.axhline(4.8, color="0.75", lw=0.5)
    ax.text(0.155, 4.62, "with differential privacy", fontsize=7, color="0.35", ha="left", va="top")
    ax.text(0.155, 4.98, "without differential privacy", fontsize=7, color="0.35", ha="left", va="bottom")
    runs = {"Local DP-FedAvg": mit["Local DP-FedAvg"]}
    for yi, (n, bv, cv) in zip(y, items):
        if n in runs and diverged(runs[n]):
            ax.plot([0.175], [yi], ls="", marker="x", color="0.35", ms=6, mew=1.4)
            ax.text(0.19, yi, "training diverged in all seeds", fontsize=7, color="0.35", va="center")
            continue
        bm, bs = msd(bv)
        cm, cs = msd(cv)
        hl = n == "HE-FL-IoT"
        col = GREEN if hl else "0.25"
        if abs(cm - bm) > 0.012:
            ax.annotate("", xy=(cm, yi), xytext=(bm, yi), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3 if hl else 0.8, mutation_scale=7, shrinkA=3, shrinkB=3))
        ax.errorbar(bm, yi, xerr=bs, fmt="o", mfc="white", mec=BLUE, ecolor=BLUE, ms=4.5, mew=1.0, elinewidth=0.6, capsize=1.5, zorder=3)
        ax.errorbar(cm, yi, xerr=cs, fmt="D", color=VERM, ms=4, elinewidth=0.6, capsize=1.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([n + ("$^{\\dagger}$" if "with compression" in n and "Central" in n else "") for n, _, _ in items])
    for t in ax.get_yticklabels():
        if t.get_text() == "HE-FL-IoT":
            t.set_fontweight("bold")
    ax.set_ylim(-0.6, 10.9)
    ax.set_xlim(0.15, 0.65)
    ax.set_xlabel("Macro-F1, MIT-BIH test set (DS2)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, "x")
    h1 = Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.0, ms=4.5, label="federated model")
    h2 = Line2D([], [], marker="D", ls="", color=VERM, ms=4, label="after public-data calibration")
    ax.legend(handles=[h1, h2], frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    save(fig, "new_calibration")


def diverged(rs, folder=M, all_runs=True):
    out = []
    for r in rs:
        w = np.load(os.path.join(folder, "params", r["params_file"]), allow_pickle=True)
        w = np.concatenate([np.ravel(w[k]) for k in w.files]) if hasattr(w, "files") else np.ravel(w)
        out.append(bool(np.isnan(w).any() or np.abs(w).max() > 1e3))
    return all(out) if all_runs else any(out)


def privacy_accuracy():
    mit, cal, ptb = mitbih(), mitbih_cal(), ptbxl()
    mp, mc, pp = group(os.path.join(M, "privacy_runs.jsonl")), group(os.path.join(M, "privacy_calibrated.jsonl")), group(os.path.join(P, "privacy_runs.jsonl"))
    eps = [1, 2, 4, 8, 16]
    fig, (a, b) = plt.subplots(1, 2, figsize=(176 * MM, 64 * MM), gridspec_kw={"wspace": 0.24})
    for j, n in enumerate(("Central DP-FedAvg", "HE-FL-IoT")):
        col, mk = STYLE[n]
        runs = [mit[n] if e == 8 else mp[f"privacy eps={e} {n}"] for e in eps]
        ok = [not diverged(rs) for rs in runs]
        base = [f1(mit[n]) if e == 8 else f1(mp[f"privacy eps={e} {n}"]) for e in eps]
        calv = [f1(cal[n + " +calibration"]) if e == 8 else f1(mc[f"privacy eps={e} {n} +calibration"]) for e in eps]
        ex = [e for e, g in zip(eps, ok) if g]
        for vals, filled, ls in ((base, False, "--"), (calv, True, "-")):
            st = [msd(v) for v, g in zip(vals, ok) if g]
            mu, sd = np.array([s[0] for s in st]), np.array([s[1] for s in st])
            a.errorbar(ex, mu, yerr=sd, color=col, marker=mk, ls=ls, mfc=col if filled else "white", mec=col, capsize=2, elinewidth=0.6, lw=1.4 if (n == "HE-FL-IoT" and filled) else 1.0)
        bad = [e for e, g in zip(eps, ok) if not g]
        if bad:
            a.plot(bad, [0.035 + 0.045 * j] * len(bad), ls="", marker="x", color=col, ms=6, mew=1.4)
        st = [msd(auc(ptb[n]) if e == 8 else auc(pp[f"privacy eps={e} {n}"])) for e in eps]
        b.errorbar(eps, [s[0] for s in st], yerr=[s[1] for s in st], color=col, marker=mk, capsize=2, elinewidth=0.6, lw=1.4 if n == "HE-FL-IoT" else 1.0, label=n)
    fm, _ = msd(f1(mit["FedAvg"]))
    fc, _ = msd(f1(cal["FedAvg +calibration"]))
    a.axhline(fm, color=BLUE, lw=0.8, ls=":")
    a.text(1.0, fm + 0.008, "FedAvg, no privacy", fontsize=7, color=BLUE, va="bottom")
    pa, _ = msd(auc(ptb["FedAvg"]))
    b.axhline(pa, color=BLUE, lw=0.8, ls=":")
    b.text(1.0, pa + 0.004, "FedAvg, no privacy", fontsize=7, color=BLUE, va="bottom")
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(eps)
        ax.set_xticklabels([str(e) for e in eps])
        ax.set_xlabel("Privacy budget $\\varepsilon$ ($\\delta = 10^{-5}$)")
        tidy(ax, "both")
    a.set_ylabel("Macro-F1, MIT-BIH test set (DS2)")
    a.set_ylim(0, 0.65)
    b.set_ylabel("Macro-AUC, PTB-XL test fold")
    b.set_ylim(0.6, 0.92)
    hs = [Line2D([], [], color=STYLE[n][0], marker=STYLE[n][1], label=n) for n in ("Central DP-FedAvg", "HE-FL-IoT")]
    hs += [Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", label="federated model"), Line2D([], [], color="0.3", ls="-", marker="o", label="after calibration"), Line2D([], [], color="0.3", ls="", marker="x", ms=6, mew=1.4, label="training diverged")]
    fig.legend(handles=hs, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=7.5, columnspacing=1.4, handlelength=2.2)
    panel_label(a, "(a)")
    panel_label(b, "(b)")
    save(fig, "new_privacy_accuracy")


def devices():
    data = {}
    syn = os.path.join(RES, "synthetic")
    for r in rows(os.path.join(syn, "final_runs.jsonl")):
        m = re.match(r"(devices K=(\d+)|main) (FedAvg|Central DP-FedAvg|HE-FL-IoT) seed=(\d)$", r["key"])
        if m:
            k = int(m.group(2)) if m.group(2) else 60
            data.setdefault(m.group(3), {}).setdefault(k, []).append(r)
    fig, ax = plt.subplots(figsize=(88 * MM, 62 * MM))
    for j, name in enumerate(("FedAvg", "Central DP-FedAvg", "HE-FL-IoT")):
        col, mk = STYLE[name]
        ks = sorted(data[name])
        bad = [k for k in ks if diverged(data[name][k], syn, all_runs=False)]
        good = [k for k in ks if k not in bad]
        st = [msd(f1(data[name][k])) for k in good]
        ax.errorbar(good, [s[0] for s in st], yerr=[s[1] for s in st], color=col, marker=mk, capsize=2, elinewidth=0.7, label="FedAvg (no privacy)" if name == "FedAvg" else name)
        if bad:
            ax.plot(bad, [0.05 + 0.07 * (j - 1)] * len(bad), ls="", marker="x", color=col, ms=6, mew=1.4)
    ax.plot([], [], ls="", marker="x", color="0.35", ms=6, mew=1.4, label="diverged in at least one seed")
    ax.axhline(0.25, color="0.6", lw=0.7, ls=":")
    ax.text(61, 0.255, "majority-class level", fontsize=7, color="0.4", ha="right", va="bottom")
    ax.set_xlabel("Number of participating devices $K$")
    ax.set_ylabel("Macro-F1 (synthetic ECG)")
    ax.set_xticks([10, 20, 30, 45, 60])
    ax.set_ylim(0, 1.05)
    tidy(ax)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    save(fig, "new_devices")


def compression():
    mit, cal, ptb = mitbih(), mitbih_cal(), ptbxl()
    ms_, mc_, ps_ = group(os.path.join(M, "sensitivity_runs.jsonl")), group(os.path.join(M, "sensitivity_calibrated.jsonl")), group(os.path.join(P, "sensitivity_runs.jsonl"))
    rs = [0.1, 0.25, 0.5, 1.0]

    def pick(r, main_r, main, sens, suffix=""):
        if r == main_r:
            return main["HE-FL-IoT" + suffix]
        if r == 1.0:
            return main["HE-FL-IoT without compression" + suffix]
        return sens[f"sensitivity r={r:g} HE-FL-IoT" + suffix]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(176 * MM, 58 * MM), gridspec_kw={"wspace": 0.42})
    col, mk = STYLE["HE-FL-IoT"]
    for vals, filled, ls, lab in (([f1(pick(r, 0.25, mit, ms_)) for r in rs], False, "--", "federated model"), ([f1(pick(r, 0.25, cal, mc_, " +calibration")) for r in rs], True, "-", "after calibration")):
        st = [msd(v) for v in vals]
        a.errorbar(rs, [s[0] for s in st], yerr=[s[1] for s in st], color=col, marker=mk, ls=ls, mfc=col if filled else "white", mec=col, capsize=2, elinewidth=0.6, label=lab)
    a.set_ylabel("Macro-F1, MIT-BIH (DS2)")
    a.set_ylim(0, 0.65)
    a.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=7)
    st = [msd(auc(pick(r, 0.5, ptb, ps_))) for r in rs]
    b.errorbar(rs, [s[0] for s in st], yerr=[s[1] for s in st], color=col, marker=mk, capsize=2, elinewidth=0.6)
    b.set_ylabel("Macro-AUC, PTB-XL test fold")
    b.set_ylim(0.80, 0.86)
    for ds, main, sens, main_r, colr, m2 in (("MIT-BIH", mit, ms_, 0.25, SKY, "o"), ("PTB-XL", ptb, ps_, 0.5, VERM, "s")):
        kb = [np.median([q["overhead"]["upload_bytes_per_client"] for q in pick(r, main_r, main, sens)]) / 1024 for r in rs]
        c.plot(rs, kb, color=colr, marker=m2, label=ds)
        sel = rs.index(main_r)
        c.plot([main_r], [kb[sel]], marker=m2, ms=8, mfc="none", mec="0.2", mew=0.8, ls="")
    for ax, sel in ((a, 0.25), (b, 0.5)):
        ax.axvline(sel, color="0.6", lw=0.7, ls=":")
        ax.text(sel, ax.get_ylim()[1], " selected", fontsize=7, color="0.4", va="top", ha="left")
    c.set_yscale("log")
    c.set_yticks([300, 500, 1000, 2000, 4000])
    c.set_yticklabels(["300", "500", "1000", "2000", "4000"])
    c.set_ylim(250, 5000)
    c.set_ylabel("Upload per device per round (KB)")
    c.legend(frameon=False, loc="upper left", fontsize=7)
    for ax, lab in zip((a, b, c), ("(a)", "(b)", "(c)")):
        ax.set_xscale("log")
        ax.set_xticks(rs)
        ax.set_xticklabels(["0.1", "0.25", "0.5", "1"])
        ax.minorticks_off()
        ax.set_xlabel("Coordinates sent, $r$")
        tidy(ax, "both")
        panel_label(ax, lab)
    save(fig, "new_compression")


def cost():
    srcs = [("MIT-BIH", mitbih()), ("PTB-XL", ptbxl())]
    names = ["FedAvg", "Compression only", "CKKS only", "HE-FL-IoT without compression", "HE-FL-IoT"]
    labels = ["FedAvg", "Compression\nonly", "CKKS\nonly", "Without\ncompression", "HE-FL-IoT"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(176 * MM, 66 * MM), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.22})
    x = np.arange(len(names))
    w = 0.38
    for j, (ds, src) in enumerate(srcs):
        v = [np.median([r["overhead"]["upload_bytes_per_client"] for r in src[n]]) / 1024 for n in names]
        a.bar(x + (j - 0.5) * w, v, w, color=[SKY, VERM][j], edgecolor="0.2", lw=0.5, hatch=["", "////"][j], label=ds)
        for xi, vi in zip(x + (j - 0.5) * w, v):
            a.text(xi, vi * 1.12, f"{vi:,.0f}" if vi >= 10 else f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    a.set_yscale("log")
    a.set_ylim(3, 3e4)
    a.set_xticks(x)
    a.set_xticklabels(labels, fontsize=7)
    a.set_ylabel("Upload per device per round (KB)")
    a.legend(frameon=False, loc="upper left")
    tidy(a)
    panel_label(a, "(a)")
    he = ["CKKS only", "HE-FL-IoT without compression", "HE-FL-IoT"]
    parts = [("encrypt_ms_per_client", "encryption (per device)", GREEN, ""), ("aggregate_ms", "homomorphic sum (server)", ORANGE, "...."), ("decrypt_ms", "decryption (key holder)", GREY, "xxx")]
    xs, xl, pos, top = [], [], 0, 0
    for ds, src in srcs:
        for n in he:
            bottom = 0
            for key, lab, col, hatch in parts:
                val = np.median([r["overhead"][key] for r in src[n]])
                b.bar(pos, val, 0.7, bottom=bottom, color=col, edgecolor="0.2", lw=0.5, hatch=hatch, label=lab if pos == 0 else None)
                bottom += val
            b.text(pos, bottom * 1.02 + 2, f"{bottom:.0f}", ha="center", fontsize=7)
            top = max(top, bottom)
            xs.append(pos)
            xl.append({"CKKS only": "CKKS\nonly", "HE-FL-IoT without compression": "Without\ncompr.", "HE-FL-IoT": "HE-FL-\nIoT"}[n])
            pos += 1
        pos += 0.6
    b.set_xticks(xs)
    b.set_xticklabels(xl, fontsize=6.5)
    b.text(1, -0.2, "MIT-BIH", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    b.text(4.6, -0.2, "PTB-XL", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    b.set_ylabel("Time per round (ms)")
    b.legend(frameon=False, loc="upper left", fontsize=7)
    tidy(b)
    b.set_ylim(0, top * 1.45)
    panel_label(b, "(b)")
    save(fig, "new_cost")


def confusion():
    mit, cal = mitbih(), mitbih_cal()
    sets = [("FedAvg", mit["FedAvg"]), ("Central DP-FedAvg", mit["Central DP-FedAvg"]), ("HE-FL-IoT", mit["HE-FL-IoT"]), ("HE-FL-IoT + calibration", cal["HE-FL-IoT +calibration"])]
    cls = ["N", "S", "V", "F"]
    fig, axes = plt.subplots(1, 4, figsize=(176 * MM, 52 * MM), gridspec_kw={"wspace": 0.12})
    for i, (ax, (lab, rs)) in enumerate(zip(axes, sets)):
        cm = np.sum([np.array(r["final"]["confusion"], float) for r in rs], axis=0)
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Greens", vmin=0, vmax=100)
        for t in range(4):
            for p in range(4):
                ax.text(p, t, f"{pct[t, p]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if pct[t, p] > 55 else "0.15")
        ax.set_xticks(range(4))
        ax.set_xticklabels(cls)
        ax.set_yticks(range(4))
        ax.set_yticklabels(cls if i == 0 else [])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("Predicted class")
        if i == 0:
            ax.set_ylabel("True class")
        panel_label(ax, f"({'abcd'[i]})", x=-0.02, y=1.1)
    save(fig, "new_confusion")


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
    learning_curves()
    per_class()
    calibration()
    privacy_accuracy()
    devices()
    compression()
    cost()
    confusion()
