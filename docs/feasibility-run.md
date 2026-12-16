# Unmarked BUS-BRA feasibility run

This run checks whether a small pretrained DINOv2 encoder and a trained linear head can distinguish benign from malignant lesions on patient-disjoint development data. It also measures feature extraction time, head training time, peak GPU memory, and the ability to save and read back checkpoints in Drive.

## Dataset and split

The [BUS-BRA release](https://doi.org/10.5281/zenodo.8231412) is pinned by archive size, MD5 and SHA-256. `Case` identifies the patient and the lesion in this release. Image ID suffixes identify views. The loader groups the views before partitioning and screens for cross-patient exact and close image matches. The published fold assignments are checked independently. The study uses a deterministic, stratified split to reserve five distinct roles.

| Role | Patients | Images |
| --- | ---: | ---: |
| Train | 638 | 1,112 |
| Development | 159 | 276 |
| Calibration | 106 | 196 |
| Paired pilot | 106 | 189 |
| Confirmation | 55 | 102 |

The feasibility run uses only the first two roles for fitting and evaluation. The audited split has SHA-256 `0850ab41d2a8c2ccc5866ab0b562f667e6481ef17ed192e4c6bf6d9cee8daddf`. The similarity screen flagged zero cross-patient pairs under its thresholds. That screen covers close copies and leaves subtler overlap possible.

## Run and decision

The fixed run command starts `scripts/run_feasibility.sh` in a GPU-enabled Colab runtime with its Google Drive identity authorized. The runtime's private settings provide the restricted Drive folder ID and the full Git commit SHA for the run. The configuration pins the pretrained revision, uses one seed and three epochs, and writes a verified Drive archive and receipt before continuing past each completed epoch. The trainer averages views by lesion and selects the head by development log loss.

The clean-model gate needs development AUROC of at least 0.60 and log loss better than the constant probability estimated from the training lesions. This is a practical screen for the clean ultrasound task. Record the actual runtime resource use before scheduling any paired-cue model fits. The held-out pilot and confirmation partitions are reserved for that later study.

See the [checkpoint workflow](colab-checkpoints.md) for storage and integrity checks.
