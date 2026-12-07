import json
import os
import re

import numpy as np

OUT = os.path.join("outputs", "tables")
RES = "results"
METHODS = ["FedAvg", "FedProx", "Compression only", "CKKS only", "HE-FL-IoT without DP", "Central DP-FedAvg", "Local DP-FedAvg", "HE-FL-IoT without compression", "HE-FL-IoT"]
TRUST = {
    "FedAvg": "--", "FedProx": "--", "Compression only": "--", "CKKS only": "--", "HE-FL-IoT without DP": "--",
    "Central DP-FedAvg": "Yes", "Local DP-FedAvg": "No", "HE-FL-IoT without compression": "No", "HE-FL-IoT": "No",
}


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def group(path):
    out = {}
    for r in rows(path):
        m = re.match(r"(.*) seed=\d+( \+calibration)?$", r["key"])
        if m:
            out.setdefault(m.group(1) + (m.group(2) or ""), []).append(r)
    return out


def ms(v, d=3, pct=False):
    v = np.asarray(v, float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    if pct:
        return f"{v.mean():.1f} $\\pm$ {sd:.1f}"
    return f"{v.mean():.{d}f} $\\pm$ {sd:.{d}f}"


def merged(*paths):
    out = {}
    for p in paths:
        if os.path.exists(p):
            for k, v in group(p).items():
                seen = {r["seed"] for r in out.get(k, [])}
                out.setdefault(k, []).extend(r for r in v if r["seed"] not in seen)
    return out


WORDS = {3: "three", 4: "four", 5: "five"}


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)


VIEW = {
    "FedAvg": "Plaintext", "FedProx": "Plaintext", "Compression only": "Plaintext", "CKKS only": "Ciphertext", "HE-FL-IoT without DP": "Ciphertext",
    "Central DP-FedAvg": "Plaintext", "Local DP-FedAvg": "Noisy plaintext", "HE-FL-IoT without compression": "Ciphertext", "HE-FL-IoT": "Ciphertext",
}


def mm(v, d=3, pct=False):
    v = np.asarray(v, float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    d = 1 if pct else d
    return f"${v.mean():.{d}f} \\pm {sd:.{d}f}$"


def diverged(rs, folder):
    out = []
    for r in rs:
        w = np.ravel(np.load(os.path.join(folder, "params", r["params_file"]), allow_pickle=True))
        out.append(bool(np.isnan(w).any() or np.abs(w).max() > 1e3))
    return out


def main_table():
    M = os.path.join(RES, "mitbih")
    mit = merged(os.path.join(M, "final_runs.jsonl"), os.path.join(M, "extra_seeds_a.jsonl"), os.path.join(M, "extra_seeds_b.jsonl"))
    cal = merged(os.path.join(M, "final_calibrated.jsonl"), os.path.join(M, "extra_calibrated_a.jsonl"), os.path.join(M, "extra_calibrated_b.jsonl"))
    ptb = group(os.path.join(RES, "ptbxl", "final_runs.jsonl"))
    ctl = "control eps=8 Central DP-FedAvg with compression"
    cm = {k: v for k, v in group(os.path.join(M, "control_runs.jsonl")).items() if k == ctl}
    cc = {k: v for k, v in group(os.path.join(M, "control_calibrated.jsonl")).items() if k == ctl + " +calibration"}
    cp = {k: v for k, v in group(os.path.join(RES, "ptbxl", "control_runs.jsonl")).items() if k == ctl}
    pub = [r for r in rows(os.path.join(M, "final_calibrated.jsonl")) if r["key"].startswith("Public data only")]
    order = METHODS[:6] + ["CONTROL"] + METHODS[6:]
    lines, counts = [], set()
    for n in order:
        if n == "Central DP-FedAvg":
            lines.append("    \\midrule")
        if n == "CONTROL":
            src_m, src_c, src_p, name, view = cm[ctl], cc[ctl + " +calibration"], cp[ctl], "Central DP-FedAvg with compression$^{\\dagger}$", "Plaintext"
        else:
            src_m, src_c, src_p = mit[n], cal[n + " +calibration"], ptb[n]
            name = "\\textbf{\\HEFL{} (proposed)}" if n == "HE-FL-IoT" else n.replace("HE-FL-IoT", "\\HEFL{}")
            view = VIEW[n]
            counts.add(len(src_m))
        dm = diverged(src_m, M)
        if all(dm):
            mcells = [f"\\multicolumn{{3}}{{c}}{{Diverged in all {WORDS.get(len(dm), len(dm))} seeds}}"]
        else:
            assert not any(dm), n
            mcells = [mm([r["final"]["accuracy"] for r in src_m], pct=True), mm([r["final"]["macro_f1"] for r in src_m]), mm([r["final"]["macro_f1"] for r in src_c])]
        cells = [name, view] + mcells + [mm([r["final"]["macro_auc"] for r in src_p]), mm([r["final"]["macro_f1"] for r in src_p])]
        lines.append("    " + " & ".join(cells) + " \\\\")
    pf = [r["final"]["macro_f1"] for r in pub]
    lines.append("    \\midrule")
    lines.append(f"    Public data only (SVDB) & -- & -- & -- & {mm(pf)} & -- & -- \\\\")
    seeds = WORDS[max(counts)]
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{4.5pt}\n"
        f"  \\caption{{Test results, mean $\\pm$ standard deviation over {seeds} seeds on MIT-BIH and three on PTB-XL; methods in the middle block release an $(8, 10^{{-5}})$-DP model.}}\n"
        "  \\label{tab:main_results}\n"
        "  \\begin{tabular}{@{}llccccc@{}}\n"
        "  \\toprule\n"
        "  & & \\multicolumn{3}{c}{MIT-BIH} & \\multicolumn{2}{c}{PTB-XL} \\\\\n"
        "  \\cmidrule(lr){3-5} \\cmidrule(l){6-7}\n"
        "  Method & Server sees & Accuracy (\\%) & Macro-F1 & Calibrated macro-F1 & Macro-AUC & Macro-F1 \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines) + "\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "  \\smallskip\\par\\raggedright\\footnotesize Note: $^{\\dagger}$Control run with the compression ratio of \\HEFL{}, over three seeds on each dataset.\n"
        "\\end{table}\n"
    )
    write("Tab_main_results.tex", text)


def cost_table():
    M = os.path.join(RES, "mitbih")
    srcs = [("MIT-BIH", merged(os.path.join(M, "final_runs.jsonl"), os.path.join(M, "extra_seeds_a.jsonl"), os.path.join(M, "extra_seeds_b.jsonl"))), ("PTB-XL", group(os.path.join(RES, "ptbxl", "final_runs.jsonl")))]
    names = ["FedAvg", "Compression only", "CKKS only", "HE-FL-IoT without compression", "HE-FL-IoT"]
    lines = []
    for j, (ds, src) in enumerate(srcs):
        if j:
            lines.append("    \\midrule")
        base = np.median([r["overhead"]["upload_bytes_per_client"] for r in src["FedAvg"]])
        for i, n in enumerate(names):
            o = [r["overhead"] for r in src[n]]
            up = np.median([x["upload_bytes_per_client"] for x in o])
            cells = [ds if i == 0 else "", "\\HEFL{} (proposed)" if n == "HE-FL-IoT" else n.replace("HE-FL-IoT", "\\HEFL{}"), f"${up / 1024:,.1f}$".replace(",", "{,}"), f"${up / base:.2f}\\times$"]
            if "encrypt_ms_per_client" in o[0]:
                e = max(x["ckks_abs_error"] for x in o)
                mant, ex = f"{e:.1e}".split("e")
                cells += [f"${np.median([x['encrypt_ms_per_client'] for x in o]):.1f}$", f"${np.median([x['aggregate_ms'] for x in o]):.1f}$", f"${np.median([x['decrypt_ms'] for x in o]):.1f}$", f"${mant} \\times 10^{{{int(ex)}}}$"]
            else:
                cells += ["--"] * 4
            lines.append("    " + " & ".join(cells) + " \\\\")
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{5pt}\n"
        "  \\caption{Communication and cryptographic cost per round, as medians over five seeds on MIT-BIH and three on PTB-XL; the last column is the largest CKKS error in any coordinate.}\n"
        "  \\label{tab:cost}\n"
        "  \\begin{tabular}{@{}llrrrrrr@{}}\n"
        "  \\toprule\n"
        "  Dataset & Method & Upload (KB) & Ratio to FedAvg & Encrypt (ms) & Sum (ms) & Decrypt (ms) & CKKS error \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines) + "\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
    write("Tab_cost.tex", text)


def synth_table():
    data = {}
    folder = os.path.join(RES, "synthetic")
    for r in rows(os.path.join(folder, "final_runs.jsonl")):
        m = re.match(r"(devices K=(\d+)|main) (FedAvg|Central DP-FedAvg|HE-FL-IoT) seed=(\d)$", r["key"])
        if m:
            k = int(m.group(2)) if m.group(2) else 60
            data.setdefault(m.group(3), {}).setdefault(k, []).append(r)
    ks = [10, 20, 30, 45, 60]
    lines = []
    for n in ("FedAvg", "Central DP-FedAvg", "HE-FL-IoT"):
        cells = ["\\HEFL{} (proposed)" if n == "HE-FL-IoT" else n]
        for k in ks:
            rs = data[n][k]
            dv = diverged(rs, folder)
            v = [r["final"]["macro_f1"] for r in rs]
            if any(dv):
                cells.append(f"Diverged (${sum(dv)}/{len(dv)}$)")
            else:
                cells.append(f"${np.mean(v):.3f}$" if len(v) == 1 else f"${np.mean(v):.3f}$ (${np.median(v):.3f}$)")
        lines.append("    " + " & ".join(cells) + " \\\\")
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\caption{Synthetic ECG: macro-F1 against the number of devices $K$, one patient each, as mean (median) over three seeds; FedAvg uses one seed below $K = 60$.}\n"
        "  \\label{tab:synthetic}\n"
        "  \\begin{tabular}{@{}lccccc@{}}\n"
        "  \\toprule\n"
        "  Method & $K = 10$ & $K = 20$ & $K = 30$ & $K = 45$ & $K = 60$ \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines) + "\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
    write("Tab_synthetic.tex", text)


def setup_table():
    sm = json.load(open(os.path.join(RES, "mitbih", "selected.json")))
    sp = json.load(open(os.path.join(RES, "ptbxl", "selected.json")))
    mit = rows(os.path.join(RES, "mitbih", "final_runs.jsonl"))
    ptb = rows(os.path.join(RES, "ptbxl", "final_runs.jsonl"))
    em = next(r["epsilon_rdp_pld"] for r in mit if r["epsilon_rdp_pld"])
    ep = next(r["epsilon_rdp_pld"] for r in ptb if r["epsilon_rdp_pld"])
    kp = next(r for r in ptb if r["key"] == "FedAvg seed=0")["overhead"]["clients"]
    bs_m = next(r for r in mit if r["key"] == "FedAvg seed=0")["config"]["batch_size"]
    bs_p = next(r for r in ptb if r["key"] == "FedAvg seed=0")["config"]["batch_size"]
    d1, d2 = np.load(os.path.join("cache", "ds1.npz")), np.load(os.path.join("cache", "ds2.npz"))
    z = np.load(os.path.join("cache", "ptbxl100.npz"), allow_pickle=True)
    f = z["fold"]
    n = lambda x: f"{x:,}".replace(",", "{,}")
    from hefl.ecgfl import make_clients
    tr = f <= 8
    groups = make_clients(z["patient"][tr], z["site"][tr], 75, 0)
    per = [len(np.unique(z["patient"][tr][g])) for g in groups]
    ct = lambda r, d: int(np.ceil(r * d / 4096))
    mom = lambda q: f"${q['server_momentum']:g}$" if q['server_momentum'] == q['dp_server_momentum'] == q['compress_server_momentum'] else f"${q['server_momentum']:g}$ without compression or DP, else ${q['dp_server_momentum']:g}$"
    rws = [
        ("Training data", f"DS1: $22$ records, ${n(len(d1['y']))}$ beats", f"Folds $1$--$8$: ${n(int(tr.sum()))}$ recordings"),
        ("Validation (selection only)", "$5$ of the DS1 records", f"Fold $9$: ${n(int((f == 9).sum()))}$ recordings"),
        ("Test (never used for selection)", f"DS2: $22$ records, ${n(len(d2['y']))}$ beats", f"Fold $10$: ${n(int((f == 10).sum()))}$ recordings"),
        ("Classes", "N, S, V, F (AAMI)", "NORM, MI, STTC, CD, HYP"),
        ("Devices $K$", "$22$, one patient each", f"${len(groups)}$, median ${int(np.median(per))}$ patients each"),
        ("Participation per round", "All devices", f"Poisson, $q = 0.1$ (mean ${kp:.1f}$)"),
        ("Rounds $T$; batch size", f"$100$; ${bs_m}$", f"$300$; ${bs_p}$"),
        ("Learning rate $\\eta$; local epochs $E$", f"${sm['lr']}$; ${sm['local_epochs']}$", f"${sp['lr']}$; ${sp['local_epochs']}$"),
        ("Server momentum $\\beta$", mom(sm), mom(sp)),
        ("Clipping norm $C$; noise multiplier $\\sigma$", f"${sm['dp_clip_norm']}$; ${sm['sigma']:.3f}$", f"${sp['dp_clip_norm']}$; ${sp['sigma']:.3f}$"),
        ("$\\varepsilon$ of the released model (RDP / PLD)", f"${em[0]:.2f}$ / ${em[1]:.2f}$", f"${ep[0]:.2f}$ / ${ep[1]:.2f}$"),
        ("Compression ratio $r$; ciphertexts per upload", f"${sm['compress']}$; ${ct(sm['compress'], 8324)}$", f"${sp['compress']}$; ${ct(sp['compress'], 47013)}$"),
        ("FedProx $\\mu$", f"${sm['prox_mu']}$", f"${sp['prox_mu']}$"),
        ("Calibration", "SVDB, head only, $3$ epochs", "None"),
        ("CKKS", "$N = 8192$, $\\Delta = 2^{40}$, $128$-bit", "$N = 8192$, $\\Delta = 2^{40}$, $128$-bit"),
    ]
    body = "\n".join(f"    {a} & {b} & {c} \\\\" for a, b, c in rws)
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\caption{Experimental setup; all hyperparameters were selected on the validation data, and the test data were never used for selection.}\n"
        "  \\label{tab:setup}\n"
        "  \\begin{tabular}{@{}lll@{}}\n"
        "  \\toprule\n"
        "  Setting & MIT-BIH & PTB-XL \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
    write("Tab_setup.tex", text)


def noise_table():
    diag = {(e["dataset"], e["eps"], e["method"]): e for e in json.load(open(os.path.join(RES, "noise_diagnostic.json")))}
    M = os.path.join(RES, "mitbih")
    cal = {}
    for p in ("privacy_calibrated.jsonl", "final_calibrated.jsonl"):
        for r in rows(os.path.join(M, p)):
            m = re.match(r"(?:privacy eps=(\d+) )?(Central DP-FedAvg|HE-FL-IoT) seed=\d \+calibration$", r["key"])
            if m:
                cal.setdefault((float(m.group(1) or 8), m.group(2)), []).append(r["final"]["macro_f1"])
    ok = lambda e, n: f"{sum(v > 0.30 for v in cal[(e, n)])}/{len(cal[(e, n)])}"
    lines = []
    for e in (1.0, 2.0, 4.0, 8.0, 16.0):
        a, b = diag[("mitbih", e, "Central DP-FedAvg")], diag[("mitbih", e, "HE-FL-IoT")]
        c, d = diag[("ptbxl", e, "Central DP-FedAvg")], diag[("ptbxl", e, "HE-FL-IoT")]
        cells = [f"{e:g}", f"{a['sigma']:.3f}", f"{a['accumulated_coord_std']:.2f}", f"{b['accumulated_coord_std']:.2f}", ok(e, "Central DP-FedAvg"), ok(e, "HE-FL-IoT"), f"{c['sigma']:.3f}", f"{c['accumulated_coord_std']:.2f}", f"{d['accumulated_coord_std']:.2f}"]
        lines.append("    " + " & ".join(cells) + " \\\\")
    text = (
        "\\begin{table*}[t]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{5pt}\n"
        "  \\caption{Noise multiplier $\\sigma$ and accumulated noise per coordinate, $\\sigma C \\sqrt{rT}/\\bar{K}$, for each budget $\\varepsilon$ at $\\delta = 10^{-5}$; central DP-FedAvg uses $r = 1$, and \\HEFL{} the ratio $r$ shown.}\n"
        "  \\label{tab:noise}\n"
        "  \\begin{tabular}{@{}c*{8}{>{\\centering\\arraybackslash}p{1.65cm}}@{}}\n"
        "  \\toprule\n"
        "  & \\multicolumn{5}{c}{MIT-BIH ($K = 22$, $T = 100$, $C = 0.3$, $r = 0.25$)} & \\multicolumn{3}{c}{PTB-XL ($\\bar{K} = 23.6$, $T = 300$, $C = 0.1$, $r = 0.5$)} \\\\\n"
        "  \\cmidrule(lr){2-6} \\cmidrule(l){7-9}\n"
        "  & & \\multicolumn{2}{c}{Accumulated noise} & \\multicolumn{2}{c}{Trained} & & \\multicolumn{2}{c}{Accumulated noise} \\\\\n"
        "  \\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(l){8-9}\n"
        "  $\\varepsilon$ & $\\sigma$ & Central & \\HEFL{} & Central & \\HEFL{} & $\\sigma$ & Central & \\HEFL{} \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines) + "\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table*}\n"
    )
    write("Tab_noise.tex", text)


def mia_table():
    g = {}
    for r in rows(os.path.join(RES, "ptbxl", "mia_audit.jsonl")):
        m = re.match(r"(?:privacy_eps=(\d+)_)?(.*)_seed=\d$", r["model"])
        eps = m.group(1) or ("8" if "DP-FedAvg" in m.group(2) or m.group(2) == "HE-FL-IoT" else "--")
        g.setdefault((m.group(2).replace("_", " "), eps), []).append(r)
    order = [("FedAvg", "--"), ("HE-FL-IoT without DP", "--")] + [(n, e) for e in ("16", "8", "4", "2", "1") for n in ("Central DP-FedAvg", "HE-FL-IoT")]
    lines = []
    for n, e in order:
        v = g[(n, e)]
        if n == "Central DP-FedAvg" and e == "16":
            lines.append("    \\midrule")
        name = "\\HEFL{} (proposed)" if n == "HE-FL-IoT" else n.replace("HE-FL-IoT", "\\HEFL{}")
        cells = [name, "$\\infty$" if e == "--" else f"${e}$", mm([x["record_auc"] for x in v]), mm([x["device_auc"] for x in v]), mm([x["loss_gap"] for x in v])]
        lines.append("    " + " & ".join(cells) + " \\\\")
    n_dev = (v[0]["devices_member"], v[0]["devices_nonmember"])
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{4pt}\n"
        "  \\caption{Loss-threshold membership inference on PTB-XL, as mean $\\pm$ standard deviation over three seeds; an AUC of $0.5$ is chance level.}\n"
        "  \\label{tab:mia}\n"
        "  \\begin{tabular}{@{}lcccc@{}}\n"
        "  \\toprule\n"
        "  Method & $\\varepsilon$ & Record AUC & Device AUC & Loss gap \\\\\n"
        "  \\midrule\n"
        + "\n".join(lines) + "\n"
        "  \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
    write("Tab_mia.tex", text)


def collusion_table():
    import math
    from hefl import ecgfl, fl
    from run import DELTA, MIT_ROUNDS, PTB_RATE, PTB_ROUNDS
    sm = json.load(open(os.path.join(RES, "mitbih", "selected.json")))["sigma"]
    sp = json.load(open(os.path.join(RES, "ptbxl", "selected.json")))["sigma"]
    n_ptb = int(round(PTB_RATE * PTB_ROUNDS))
    em = lambda s: fl.epsilon(s, MIT_ROUNDS, DELTA)
    ep = lambda s: ecgfl.epsilon(s, PTB_ROUNDS, PTB_RATE, DELTA)
    ek = lambda s: fl.epsilon(s, n_ptb, DELTA)
    fmt = lambda e: f"${e[0]:.2f}$ / ${e[1]:.2f}$" if e[1] < 100 else f"$>{int(e[1] // 50 * 50)}$"
    rws = [
        ("Key holder or outside observer", "Decrypted noisy sums and released models", "$\\sigma$", fmt(em(sm)), fmt(ep(sp))),
        ("Aggregation server", "The above, plus the sampled sets", "$\\sigma$", fmt(em(sm)), fmt(ek(sp))),
        ("Server with $25\\%$ of participants", "The above, plus the colluders' messages and noise shares", "$\\sigma\\sqrt{3/4}$", fmt(em(sm * math.sqrt(0.75))), fmt(ek(sp * math.sqrt(0.75)))),
        ("Server with $50\\%$ of participants", "The above, plus the colluders' messages and noise shares", "$\\sigma\\sqrt{1/2}$", fmt(em(sm * math.sqrt(0.5))), fmt(ek(sp * math.sqrt(0.5)))),
        ("Server with key holder", "Every device message, decrypted", "$\\sigma/\\sqrt{|S_t|}$", fmt(em(sm / math.sqrt(22))), fmt(ek(sp / math.sqrt(PTB_RATE * 236)))),
    ]
    body = "\n".join("  " + " & ".join(r) + " \\\\" for r in rws)
    text = (
        "\\begin{table}[!htbp]\n"
        "  \\centering\n"
        "  \\footnotesize\n"
        "  \\setlength{\\tabcolsep}{4.5pt}\n"
        "  \\caption{Client-level privacy budget $\\varepsilon$ (RDP / PLD, $\\delta = 10^{-5}$) of an honest device against each observer or coalition; PTB-XL values for observers that know $S_t$ assume $n = 30$ rounds.}\n"
        "  \\label{tab:collusion}\n"
        "  \\begin{tabularx}{\\textwidth}{@{}l >{\\raggedright\\arraybackslash}X ccc@{}}\n"
        "  \\toprule\n"
        "  Observer or coalition & What it observes in plaintext & Effective multiplier & $\\varepsilon$ on MIT-BIH & $\\varepsilon$ on PTB-XL \\\\\n"
        "  \\midrule\n"
        f"{body}\n"
        "  \\bottomrule\n"
        "  \\end{tabularx}\n"
        "\\end{table}\n"
    )
    write("Tab_collusion.tex", text)


if __name__ == "__main__":
    main_table()
    cost_table()
    synth_table()
    if all(os.path.exists(os.path.join("cache", f)) for f in ("ds1.npz", "ds2.npz", "ptbxl100.npz")):
        setup_table()
    else:
        print("Tab_setup.tex skipped: the preprocessed datasets in cache/ are needed for it")
    noise_table()
    mia_table()
    collusion_table()
