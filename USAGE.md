# Using the code

All commands are run from the repository root.

## 1. Installation

The code was developed with Python 3.11 and runs on CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the article. If no TenSEAL wheel is available for your Python version, use Python 3.11. On Linux, the CPU build of PyTorch can be installed with `pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu` before installing the other requirements.

## 2. Rebuilding the tables and figures

The folder `results/` holds every run reported in the article, so no training is needed:

```bash
python make_figures.py
python make_tables.py
```

Figures are written to `outputs/figures/` as PDF files, with PNG previews in `outputs/figures/png/`. Tables are written to `outputs/tables/` as LaTeX files. The tables use the macro `\HEFL{}`; add `\newcommand{\HEFL}{\textsc{HE-FL-IoT}}` to the preamble of a document that includes them. `make_tables.py` recomputes the privacy budgets of the collusion table with the accountant, which takes about a minute.

The setup table (`Tab_setup.tex`) reports dataset sizes, so it needs the preprocessed datasets (Section 3). If they are absent, `make_tables.py` skips this one table and writes all the others.

The two diagrams are compiled from their TikZ sources:

```bash
cd diagrams
pdflatex new_architecture.tex
pdflatex new_training_round.tex
```

## 3. Datasets

| Dataset | Use | Folder |
|---|---|---|
| [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) | training and test (inter-patient DS1/DS2 division) | `data/mitdb` |
| [MIT-BIH Supraventricular Arrhythmia Database 1.0.0](https://physionet.org/content/svdb/1.0.0/) | public data for calibration | `data/svdb` |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | training (folds 1 to 8), validation (fold 9), test (fold 10) | `data/ptbxl` |

```bash
python download_data.py              # all three datasets
python download_data.py mitdb svdb   # only the two smaller ones
```

PTB-XL is downloaded as a 1.8 GB archive, of which only the 100 Hz records and the two metadata files are kept; add `--keep-zip` to keep the archive. Datasets that are already available locally can be placed in the folders above instead.

On first use, each dataset is preprocessed once and stored in `cache/` (about 1 GB in total). Delete `cache/` to preprocess again.

## 4. Rerunning the experiments

Each stage appends one JSON line per finished run to a log in `results/` and skips runs that are already in the log. A stage can therefore be interrupted and restarted, and a stage that has finished does nothing. To rerun an experiment from scratch, move its log out of `results/` first.

A single run took 30 to 75 minutes on the laptop used for the article (AMD Ryzen 7 3700U, four cores). The number of PyTorch threads per run is set by the environment variable `HEFL_THREADS` (default 4, and 2 for the membership inference audit). Stages within the same step are independent and can run in parallel.

**Step 1. Validation tuning and selection.** On MIT-BIH, five DS1 patients chosen by a fixed shuffle serve as validation patients; on PTB-XL, fold 9 is the validation set. The test sets are never used for selection.

```bash
python run.py mitbih tune
python run.py ptbxl tune
```

**Step 2. Final runs, seeds 0 to 2.** The selected settings are stored in `results/<dataset>/selected.json`.

```bash
python run.py mitbih final 0 3
python run.py ptbxl final 0 3
```

**Step 3. Calibration on MIT-BIH.** `select` chooses the calibration variant and the number of epochs on the validation patients; `final` applies it to every final model and trains the public-data baseline.

```bash
python calibrate.py select
python calibrate.py final
```

**Step 4. Privacy sweep** at ε = 1, 2, 4, and 16 for central DP-FedAvg and HE-FL-IoT (ε = 8 is covered by the final runs), followed by calibration of the MIT-BIH models.

```bash
python run.py mitbih privacy
python calibrate.py privacy
python run.py ptbxl privacy
```

**Step 5. Additional runs.** Seeds 3 and 4 on MIT-BIH, the control with the compression ratio of HE-FL-IoT, and the compression sensitivity study. Each stage calibrates its own MIT-BIH models.

```bash
python extra.py a          # MIT-BIH: control at ε = 4 and 8; seeds 3 and 4 of the private methods
python extra.py b          # MIT-BIH: seeds 3 and 4 of the non-private methods
python extra.py ptb        # PTB-XL: control at ε = 8
python extra.py ptb sens   # PTB-XL: HE-FL-IoT with r = 0.1 and 0.25
python extra.py mitsens    # MIT-BIH: HE-FL-IoT with r = 0.1 and 0.5
```

**Step 6. Synthetic ECG study.** Requires `results/mitbih/selected.json` from step 2.

```bash
python run.py synthetic main devices snr
```

The stages `scale` and `scale2` were earlier versions of the device-count study. Their runs remain in the log but are not used in the article.

**Step 7. Audit and noise diagnostic.**

```bash
python audit_mia.py
python noise_diagnostic.py
```

**Step 8. Tables and figures,** as in Section 2.

## 5. Settings

| | MIT-BIH | PTB-XL |
|---|---|---|
| Task | 4 AAMI beat classes (N, S, V, F) | 5 diagnostic superclasses, multi-label |
| Devices | 22, one per DS1 patient, all participate | 236 groups of up to 76 patients within a site, Poisson sampling with q = 0.1 |
| Rounds | 100 | 300 |
| Test set | DS2 (22 other records) | fold 10 |
| Seeds | 5 (0 to 4) | 3 (0 to 2) |
| Main metric | macro-F1 | macro-AUC |

Privacy is client-level (ε, δ)-DP with δ = 10⁻⁵ and ε = 8 in the main experiments. The noise multiplier σ is found by bisection so that the RDP accountant of `dp-accounting` reports the target ε; the PLD bound is logged as well. On PTB-XL the accountant includes Poisson subsampling. The noise multipliers at ε = 8 are stored in `results/<dataset>/sigma.json`.

CKKS uses TenSEAL with polynomial modulus degree 8192, coefficient modulus bit sizes (60, 40, 40, 60), and scale 2⁴⁰, which gives 4096 slots per ciphertext.

The compared methods are defined in `Protocol.plan` in `hefl/protocol.py`, except the control with compression, which is defined in `extra.py`. The tuning grids are at the top of `hefl/protocol.py`. The fixed constants of the experiments are at the top of `run.py`.

| Method | Noise | Clipping | Shared coordinates | CKKS |
|---|---|---|---|---|
| FedAvg | none | no | no | no |
| FedProx | none | no | no | no |
| Compression only | none | no | yes | no |
| CKKS only | none | no | no | yes |
| HE-FL-IoT without DP | none | no | yes | yes |
| Central DP-FedAvg | added by the server | yes | no | no |
| Central DP-FedAvg with compression | added by the server | yes | yes | no |
| Local DP-FedAvg | full noise on every device | yes | no | no |
| HE-FL-IoT without compression | shared among devices | yes | no | yes |
| HE-FL-IoT | shared among devices | yes | yes | yes |

## 6. Result files

Each run is one line of a `.jsonl` log:

| Field | Content |
|---|---|
| `key` | name of the run, for example `HE-FL-IoT seed=3` |
| `method`, `config` | method definition and run configuration |
| `final` | test metrics after the last round (MIT-BIH: accuracy, macro-F1, per-class sensitivity `se` and precision `ppv`, confusion matrix; PTB-XL: macro-AUC, per-class AUC, macro-F1) |
| `curve` | main metric during training |
| `overhead` | upload per device, encryption, aggregation, and decryption time, largest CKKS error |
| `epsilon_rdp_pld` | privacy budget from the RDP and PLD accountants |
| `params_file` | final model parameters, stored in `results/<dataset>/params/` |

Calibrated results are in the matching `*_calibrated.jsonl` files, the membership inference audit in `results/ptbxl/mia_audit.jsonl`, and the noise diagnostic in `results/noise_diagnostic.json`. A run counts as diverged when its final parameters contain undefined values or exceed 10³ in absolute value; such runs are marked as diverged in the tables and figures.

## 7. Source of each table and figure

| Output | Content | Logs |
|---|---|---|
| `Tab_setup.tex` | datasets, splits, and settings | `selected.json` of both datasets, preprocessed data |
| `Tab_main_results.tex` | main comparison at ε = 8 | `final_runs`, `extra_seeds_*`, `control_runs`, and their calibrated files |
| `Tab_cost.tex` | communication and cryptographic cost | `final_runs`, `extra_seeds_*` |
| `Tab_noise.tex` | accumulated noise per coordinate | `noise_diagnostic.json`, `privacy_calibrated`, `final_calibrated` |
| `Tab_mia.tex` | membership inference audit | `mia_audit.jsonl` |
| `Tab_collusion.tex` | privacy against each observer and coalition | recomputed with the accountant |
| `Tab_synthetic.tex` | synthetic device-count study | `results/synthetic/final_runs.jsonl` |
| `new_learning_curves.pdf` | test metric over the rounds | `final_runs`, `extra_seeds_*` |
| `new_per_class.pdf` | per-class sensitivity and AUC | `final_runs`, `final_calibrated` |
| `new_confusion.pdf` | MIT-BIH confusion matrices | `final_runs`, `final_calibrated` |
| `new_calibration.pdf` | macro-F1 before and after calibration | MIT-BIH final and control logs |
| `new_privacy_accuracy.pdf` | performance from ε = 1 to 16 | `privacy_runs`, `privacy_calibrated`, final logs |
| `new_devices.pdf` | synthetic device-count study | `results/synthetic/final_runs.jsonl` |
| `new_compression.pdf` | performance and upload against the compression ratio | `sensitivity_runs`, `sensitivity_calibrated`, final logs |
| `new_cost.pdf` | upload and cryptographic time | `final_runs` |

## 8. Notes

- All devices, the aggregation server, and the key holder are simulated in one process. Encryption, homomorphic addition, and decryption are real TenSEAL operations, and the reported times and ciphertext sizes are measured.
- The key holder's rounding of the decrypted sum to a precision of 10⁻⁶ (the countermeasure of Section 4.3 of the article) is not applied in the simulations. Its effect is at most 5 × 10⁻⁷ per coordinate, far below the privacy noise per coordinate and round (0.087 on MIT-BIH and 0.0058 on PTB-XL).
- The privacy cost of hyperparameter selection is not included in ε.
- The class `Method` has a `masks` option (pairwise additive masking) that no experiment in the article uses.
- All runs are seeded. Small numerical differences can still appear on other processors or library versions, because of the order of floating-point operations in PyTorch and the approximate arithmetic of CKKS.
