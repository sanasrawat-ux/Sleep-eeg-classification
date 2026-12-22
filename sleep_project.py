"""
Mini-project: Sleep-stage classification from EEG band power (Sleep-EDF),
and how well it generalises to people the model has never seen.

Run:  python sleep_project.py
Outputs: figures/ folder + results.txt
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne.datasets import sleep_physionet
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay)

# ----------------------------- settings ---------------------------------
N_SUBJECTS = 10            # use 0..9 from the Sleep-EDF "age" dataset
STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
ANNOT_TO_ID = {
    "Sleep stage W": 1, "Sleep stage 1": 2, "Sleep stage 2": 3,
    "Sleep stage 3": 4, "Sleep stage 4": 4,   # N3 = stages 3 and 4 merged
    "Sleep stage R": 5,
}
EVENT_ID = {"Wake": 1, "N1": 2, "N2": 3, "N3": 4, "REM": 5}
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12),
         "sigma": (12, 16), "beta": (16, 30)}
os.makedirs("figures", exist_ok=True)


# ------------------- Step 1: load one recording -> features --------------
def features_from_recording(psg_file, hyp_file):
    raw = mne.io.read_raw_edf(psg_file, preload=True, verbose="ERROR")
    annot = mne.read_annotations(hyp_file)
    # keep only 30 min of wake before/after sleep so Wake doesn't dominate
    annot.crop(annot[1]["onset"] - 30 * 60, annot[-2]["onset"] + 30 * 60)
    raw.set_annotations(annot)
    raw.pick(["EEG Fpz-Cz", "EEG Pz-Oz"])  # the 2 real EEG channels                           # 2 EEG channels

    events, _ = mne.events_from_annotations(
        raw, event_id=ANNOT_TO_ID, chunk_duration=30.0, verbose="ERROR")
    epochs = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=0.0,
                        tmax=30.0 - 1.0 / raw.info["sfreq"],
                        baseline=None, preload=True, verbose="ERROR")

    spec = epochs.compute_psd(fmin=0.5, fmax=30.0, verbose="ERROR")
    psd, freqs = spec.get_data(return_freqs=True)  # (epochs, channels, freqs)

    band_power = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        band_power.append(psd[:, :, mask].sum(axis=2))
    band_power = np.stack(band_power, axis=1)      # (epochs, bands, channels)
    rel = band_power / band_power.sum(axis=1, keepdims=True)  # relative power
    y = epochs.events[:, 2]
    return rel, y


# ------------------------- Step 2: build dataset -------------------------
cache = "features.npz"
if os.path.exists(cache):
    d = np.load(cache)
    REL, Y, GROUPS = d["REL"], d["Y"], d["GROUPS"]
else:
    files = sleep_physionet.age.fetch_data(
        subjects=list(range(N_SUBJECTS)), recording=[1])
    rel_list, y_list, g_list = [], [], []
    for i, (psg, hyp) in enumerate(files):
        print(f"Processing subject {i} ...")
        rel, y = features_from_recording(psg, hyp)
        rel_list.append(rel)
        y_list.append(y)
        g_list.append(np.full(len(y), i))
    REL = np.concatenate(rel_list)
    Y = np.concatenate(y_list)
    GROUPS = np.concatenate(g_list)
    np.savez(cache, REL=REL, Y=Y, GROUPS=GROUPS)

X = REL.reshape(len(REL), -1)   # all bands x channels as features
print("Epochs:", X.shape[0], "Features:", X.shape[1])

# --------------- Step 3: figure 1 - band power per stage -----------------
fig, ax = plt.subplots(figsize=(8, 4.5))
width = 0.16
for k, stage in enumerate(STAGE_NAMES):
    sel = Y == (k + 1)
    means = REL[sel, :, 0].mean(axis=0)            # channel 0 (Fpz-Cz)
    ax.bar(np.arange(len(BANDS)) + k * width, means, width, label=stage)
ax.set_xticks(np.arange(len(BANDS)) + 2 * width)
ax.set_xticklabels(BANDS.keys())
ax.set_ylabel("Mean relative band power")
ax.set_title("EEG band power by sleep stage (Fpz-Cz)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/fig1_band_power_by_stage.png", dpi=200)
plt.close()

# ------------- Step 4: classification, two evaluation schemes ------------
clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                             n_jobs=-1, random_state=0)

# (a) Random split: epochs from the SAME person can be in train and test
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
pred_random = cross_val_predict(clf, X, Y, cv=skf)

# (b) Leave-one-subject-out: test person is completely unseen
pred_loso = cross_val_predict(clf, X, Y, cv=LeaveOneGroupOut(), groups=GROUPS)

res = {
    "Random split": (accuracy_score(Y, pred_random),
                     balanced_accuracy_score(Y, pred_random)),
    "Leave-one-subject-out": (accuracy_score(Y, pred_loso),
                              balanced_accuracy_score(Y, pred_loso)),
}
with open("results.txt", "w") as f:
    for name, (acc, bacc) in res.items():
        line = f"{name}: accuracy={acc:.3f}, balanced accuracy={bacc:.3f}"
        print(line)
        f.write(line + "\n")

# Per-subject accuracy for the honest scheme
per_subj = [accuracy_score(Y[GROUPS == g], pred_loso[GROUPS == g])
            for g in np.unique(GROUPS)]
print("Per-subject LOSO accuracy:", np.round(per_subj, 2))
with open("results.txt", "a") as f:
    f.write("Per-subject LOSO accuracy: " + str(np.round(per_subj, 2)) + "\n")

# --------------- Step 5: figures 2 and 3 ---------------------------------
fig, ax = plt.subplots(figsize=(5, 4))
names = list(res.keys())
ax.bar(names, [res[n][1] for n in names], color=["#9ecae1", "#3182bd"])
ax.set_ylabel("Balanced accuracy")
ax.set_ylim(0, 1)
ax.set_title("Same-person leakage vs unseen-person test")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("figures/fig2_random_vs_loso.png", dpi=200)
plt.close()

cm = confusion_matrix(Y, pred_loso, normalize="true")
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(cm, display_labels=STAGE_NAMES).plot(
    ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
ax.set_title("Leave-one-subject-out confusion matrix")
plt.tight_layout()
plt.savefig("figures/fig3_confusion_matrix_loso.png", dpi=200)
plt.close()

print("Done. See the figures/ folder and results.txt")