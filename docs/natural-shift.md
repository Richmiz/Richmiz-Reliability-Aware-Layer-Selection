# Step 2 | Natural distribution shift

Test whether choosing adapter placement by the largest **calibrated log loss** across development cohorts improves probability predictions in an independent cohort. The main comparison uses mean development AUROC. The implementation has separate preparation, audit, training and evaluation commands. Every operation uses unmarked images.

## Before training

1. Finish confirmation and record the decision to proceed. Keep the actual confirmation report in private storage. The program checks its SHA-256 against the plan. Scientific review of the confirmation result belongs to the investigator.
2. Copy `configs/natural_plan.example.json` into private storage as `plan.json`. Complete every cohort's release, diagnosis verification, globally consistent patient mapping, storage terms, qualification decision and manifest SHA-256. Resolve cross-site patient overlap and near-duplicates first. Use two or more independent source environments and at least one external cohort. Name the primary external cohort in advance.
3. Before examining external performance set `min_nll_gain` in natural-log units and `max_auroc_drop` on the 0-1 scale. Enter the confirmation file digest under `confirmation_sha256`. The example is incomplete by design. Use a unique run ID and one writer per run. Preserve the exact source bundle, input releases, plan, manifests and confirmation evidence for recovery.
4. Use Python 3.11 or newer with PyTorch 2.6 or newer for your hardware. Install the additional dependencies with `python -m pip install -r requirements-natural.txt`. Run from the extracted bundle root. The Colab notebook in `notebooks/` accepts this bundle directly. For local runs choose an output directory on durable private storage. Keep at least 16 GiB free for default checkpoints plus space for the input data and caches.

## Prepare independent data

Place one folder per cohort under the private data root. Folder names must match the keys in the plan. Keep external preparation separate from the model team. A data custodian can provide the external manifest hash in advance and make the files accessible only for evaluation. Training and audit read source manifests and images only.

**BUS-BRA.** The importer uses the verified Zenodo release and the existing pilot split algorithm. Place the original archive under `private/data/BUS-BRA/` or let this command retrieve it. Training, calibration and selection reuse the original train, calibration and development partitions. Pilot and confirmation patients remain excluded.

```
python -m src.layer_reliability.natural_shift busbra --data private/data
```

**Other cohorts.** Create a verified CSV or XLSX with one row per view. Required columns are `path,patient_id,lesion_id,label`. Paths are relative to the cohort folder, with forward slashes. Preserve identifiers as text. Use a consistent pseudonymous patient key across related sources, with one lesion key per distinct lesion. A patient with two lesions can have two labels. Use benign or 0 and malignant or 1. Normal images are excluded. Resolve ambiguous diagnoses and multi-lesion images before import. The program uses the full scan. Avoid assigning separate diagnoses to the same full frame. Record how each included scan maps to the index lesion.

Use this private mapping for a normalized source table.

```json
{
  "cohort": "BUSI-WHU",
  "role": "source",
  "table": "verified.csv"
}
```

Change the role to `external` for a held-out cohort. For XLSX supply the exact `sheet` name and optionally a `columns` object mapping the four required fields to original header names. The optional `prefix` field namespaces patient IDs only when independent patient identity is already verified. For each mapping run

```
python -m src.layer_reliability.natural_shift prepare --data private/data --mapping private/mapping.json
```

This writes a new `manifest.csv` inside that cohort and prints its digest. The manifest columns in order are `path,patient_id,lesion_id,label,split,sha256`. A manually prepared manifest with this schema is also accepted. All rows of an external cohort use the external split. New development cohorts receive approximately 70% training, 15% calibration and 15% selection patients, stratified by presence of malignancy. The audit requires both classes in every partition. It verifies image hashes, shared patient keys, per-lesion labels, decoded image equality and potential near-duplicates across patients. Manual review of identifiers and labels remains necessary.

## Run in order

```
python -m src.layer_reliability.natural_shift audit --data private/data --plan private/plan.json --confirmation private/confirmation.pdf
python -m src.layer_reliability.natural_shift train --data private/data --plan private/plan.json --confirmation private/confirmation.pdf --output private/results
python -m src.layer_reliability.natural_shift evaluate --data private/data --plan private/plan.json --confirmation private/confirmation.pdf --output private/results --selection-sha256 SELECTION_DIGEST
```

Use the exact digest printed by training. Evaluation verifies the lock and the identities of every fit before opening the external manifests. Keep the same protocol and data, including the source images for the cross-cohort duplicate check. The lock prevents accidental evaluation with changed inputs. Access control over the external files remains with the custodian.

## What is compared

- Train DINOv2-Small with five paired seeds. Use pooled source training views, identical order and head initialization per seed, AdamW, a cosine schedule and the final epoch for every arm. The default is eight epochs, batch size 16, learning rate 0.0003 and 0.00001 for the full fine-tuning reference. All four LoRA arms adapt query and value with scale 1. The frozen head and full fine-tuning references sit outside the matched search.
- Average view logits within lesion. Fit one positive temperature per model on pooled calibration lesions. Select on separate patients. Give each site equal weight for mean scores. For every seed maximize mean AUROC or mean accuracy at 0.5, or minimize mean or worst-site log loss, each raw or calibrated. Exact ties favor early, middle, late, then uniform. Fixed late, uniform, frozen and full references use the same evaluation procedure.
- Freeze the candidate choices and source temperatures. Score the selected models on each external cohort without refitting. Average per-seed metrics. The primary difference is worst calibrated NLL selection minus mean AUROC selection. A lower NLL and higher AUROC favor the proposed rule. The primary cohort passes the predefined decision criterion if the upper 95% NLL difference bound is below the negative minimum gain and the lower AUROC difference bound is at least the negative allowed drop. Other comparisons are descriptive.
- Report per-seed paired changes and 2,000 paired patient-bootstrap replicates with all lesions retained. Intervals condition on these fits. Single-class resamples have undefined AUROC and are counted separately. Calibration slope and intercept are joint logistic estimates, with null for unstable estimates. ECE uses ten equal-width bins. Training times exclude data loading, model initialization and storage overhead.
- Results live under the run ID. Each fit has immutable epoch snapshots. The selection snapshot contains scores, counts, temperatures, agreement and cost. The external snapshot contains the selection lock, audit, protocol, per-lesion predictions and per-cohort metrics in `external.json`. All predictions and checkpoints belong in private storage.

## Recovery

In Colab use a dedicated unshared My Drive folder ID for the checkpoint API. The notebook checks authentication, quota, remote readback and a disposable archive round trip. Every epoch includes trainable weights, optimizer, scheduler, random states, training history, protocol and provenance. The pinned backbone supplies frozen weights. The last epoch adds all calibration and selection predictions. Failures stop the loop. Keep the runtime available if verification fails. Re-run training with the same code, software versions, device type, run ID, plan, input hashes and checkpoint folder. Recreate missing caches from the original releases. Only a verified boundary is resumable. Work after that boundary may repeat. Re-running evaluation with a completed receipt reopens the saved report.

For an offline check use `python -m unittest discover -s tests -v`. The tests use generated images and a miniature encoder. They provide implementation checks only.

## Original releases

- [BUS-BRA](https://zenodo.org/records/8231412)
- [BUSI-WHU version 3](https://data.mendeley.com/datasets/k6cpmwybk3/3)
- [BrEaST](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/)
