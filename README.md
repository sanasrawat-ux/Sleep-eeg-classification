# Sleep-Stage Classification from EEG Band Power: Same-Person Leakage vs. Unseen-Person Testing

A small independent analysis project using public sleep EEG data. It asks how well sleep stages can be predicted from simple EEG frequency-band features, and how much the answer depends on whether the test person was seen during training.

**Author:** Sana Rawat
**Status:** Completed mini-project (not a full research study)

## Question

1. How do EEG frequency bands differ across sleep stages?
2. Does a simple classifier trained on band-power features still work on a person it has never seen, compared with a standard random train-test split?

## Data

- **Dataset:** Sleep-EDF Expanded (Sleep Cassette study), loaded via MNE-Python's `sleep_physionet` module.
- **Subjects:** 10 (subject indices 0-9, first recording night).
- **Epochs:** 9,913 thirty-second epochs.
- **Channels:** 2 EEG channels (Fpz-Cz, Pz-Oz).
- **Labels:** Wake, N1, N2, N3, REM. Sleep stages 3 and 4 were merged into N3. Wake was limited to 30 minutes before and after the sleep period so it does not dominate the dataset.

## Method

1. Cut each recording into 30-second epochs labelled by sleep stage.
2. Compute the power spectrum of each epoch (0.5-30 Hz).
3. Sum power in five bands: delta (0.5-4 Hz), theta (4-8 Hz), alpha (8-12 Hz), sigma (12-16 Hz), beta (16-30 Hz).
4. Convert to relative band power (each band as a share of the total across the five bands).
5. This gives 10 features per epoch (5 bands x 2 channels).
6. Train a random forest (200 trees, balanced class weights, fixed random seed) and evaluate it two ways:
   - **Random split:** stratified 5-fold cross-validation over all epochs. Epochs from the same person can appear in both training and test sets.
   - **Leave-one-subject-out (LOSO):** train on 9 people, test on the held-out person, repeat for all 10.

## Results

| Evaluation | Accuracy | Balanced accuracy |
|---|---|---|
| Random split | 0.837 | 0.804 |
| Leave-one-subject-out | 0.785 | 0.738 |

Per-subject LOSO accuracy: 0.77, 0.79, 0.68, 0.82, 0.73, 0.83, 0.84, 0.83, 0.82, 0.77 (range 0.68-0.84).

### Figures

**Figure 1: Band power by sleep stage** (`figures/fig1_band_power_by_stage.png`)
Delta power is highest in N3 and sigma power peaks in N2, as expected from sleep physiology (slow-wave activity and spindles). Theta is highest in REM and N1. Wake shows relatively high delta power, which I did not expect; I did not test the cause (possible explanations include artefacts in the frontal channel or how relative power behaves, but these are untested).

**Figure 2: Random split vs. unseen-person test** (`figures/fig2_random_vs_loso.png`)
Balanced accuracy was about 0.80 under a random split and 0.74 for unseen individuals.

**Figure 3: LOSO confusion matrix** (`figures/fig3_confusion_matrix_loso.png`)
Wake (0.90), N3 (0.85) and N2 (0.79) were classified well. N1 was the weakest stage (0.39), most often mislabelled as REM (0.28) or Wake (0.23). N2 and N3 were also confused with each other.

## Interpretation

- Testing on unseen people lowered balanced accuracy by about 7 points relative to a random split. The gap is modest, and per-subject accuracy varied from 0.68 to 0.84, which is consistent with some individual variability in the EEG signal.
- Errors concentrated in N1. N1 is a transitional stage, and in Figure 1 it resembles REM in theta power, so band power alone may not contain enough information to separate it. This is a hypothesis, not something this project tested. Information such as eye movements, muscle tone or the surrounding sequence of epochs might help.

## Limitations

- Only 10 healthy subjects from a single dataset and one recording night each.
- Simple features (relative band power) and a single untuned classifier.
- One run per setting, with no confidence intervals, so the size of the gap between the two evaluation methods is uncertain.
- Neighbouring 30-second epochs are not independent, which may contribute to the higher random-split score. I did not test this.
- I did not investigate why Wake shows high relative delta power.

## Reproducing this

```bash
pip install mne scikit-learn matplotlib numpy
python sleep_project.py
```

The first run downloads the data to `~/mne_data` (about 500 MB) and caches the extracted features in `features.npz`. Delete that file if you change the feature extraction. Outputs: `figures/` and `results.txt`. The script was written for a recent MNE release.

## Possible extensions

- Add more subjects and report confidence intervals across subjects.
- Add features such as spectral entropy or temporal context from neighbouring epochs.
- Test whether the same-person advantage persists with time-blocked splits.

## Data and references

- Kemp B, et al. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185-1194.
- Mourtazaev MS, Kemp B, Zwinderman AH, Kamphuisen HAC (1995). Age and gender affect different characteristics of slow waves in the sleep EEG. *Sleep*, 18(7), 557-564.
- Goldberger AL, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.
- Gramfort A, et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
