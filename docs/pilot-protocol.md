# Pilot protocol

## Decision and scope

The one-source pilot asks a question about model behavior under a controlled cue.

> At the same low-rank budget, does adapter depth change how much a model
> relies on an irrelevant visual cue, and does that difference survive the same
> source-only calibration procedure?

Interpret the effect for the specified backbone, data, cue, and training recipe.
Natural-cohort selection and transfer are a secondary study. The original
worst-site log-loss rule is a comparator there.

## Fixed pilot design

Start with one qualified source cohort, initially BUS-BRA if its patient
mapping, labels, and release terms pass the data gate. Use one pinned DINOv2
ViT-S/14 checkpoint and a benign-versus-malignant lesion task. Keep all images,
views, and lesions from a patient in one split.

The four model arms are:

1. Early LoRA in blocks 1–4, with rank 3 on query and value projections.
2. Late LoRA in blocks 9–12, with rank 3 on those same projections.
3. Uniform LoRA with rank 1 across all 12 blocks.
4. Frozen encoder with the same classification head trained for the task.

Count actual trainable parameters, including the head. Match optimizer,
schedule, examples, augmentations, head initialization, LoRA scaling, update
count, and checkpoint rule. Defer middle placement, full fine-tuning, AdaLoRA,
and broad rank searches.

Use the same training examples in two seeded regimes:

- **Correlated cue.** The binary border cue matches the label at a fixed
  rate. The draft rate is 85% within each class.
- **Randomized cue.** Assign the same cue independently of the label,
  while matching its marginal frequencies and visual properties.

Add the cue after resizing and cropping. Fix its location, size, area, and
contrast, and verify that the central diagnostic pixels are unchanged. The
four arms by two regimes by three paired seeds require 24 fits. Use the same
seed values across regimes and arms to measure variation across training runs.

## Gates before expansion

**Gate 0 - data and leakage.** Before training, record the release version,
license, patient and lesion identifiers, labels, view multiplicity, scanner or
site fields, exclusions, and image hashes. Check exact and near-duplicate
overlap and resolve patient-to-lesion mapping. If grouping, labels, or legal
use cannot be verified, use a documented vision benchmark for the cue study.

**Gate 1 - one-source unmarked viability and timing.** Run one short,
development-only unmarked model check. It must show usable task learning, the
intended cue must remain visible after preprocessing, and one measured run must
fit the available resource cap. Lock the cap after timing. Fix data or code
issues on development data. Stop or narrow the ultrasound pilot if clean-task
learning, cue visibility, or timing fails.

Schedule the 24-fit pilot after Gates 0 and 1 pass.

## Patient-level analysis

Use patient-disjoint training, development, calibration, paired-test, and fresh
confirmation partitions. For each paired-test image, create aligned and
reversed cue versions without changing the underlying lesion. Include random-cue
and unmarked controls. A marker-only classifier or direct cue-assignment check
confirms the cue was available during training. The randomized regime controls
for general sensitivity to the marker when it carries no label information.

Fit one positive temperature per trained model on a separate, patient-disjoint
source calibration split with one common, fixed cue-mixture protocol. Lock the
temperatures before viewing paired-test results, use the same temperature for
both members of each aligned/reversed pair, and report both calibrated and
uncalibrated results.

For placement $p$ and regime $t$, define

$$
R(p,t)=\operatorname{mean}_{\text{lesion}}[\mathrm{NLL}(\text{reversed})-
\mathrm{NLL}(\text{aligned})].
$$

The primary contrast is

$$
[R(\mathrm{early},\mathrm{correlated})-R(\mathrm{early},\mathrm{randomized})]
-[R(\mathrm{late},\mathrm{correlated})-R(\mathrm{late},\mathrm{randomized})].
$$

A positive value means correlated training adds more reversal penalty for early
placement under this setup. Calculate uncertainty by resampling patients,
carrying all lesions, views, cue versions, and model predictions together.
Prespecify view aggregation and how the three seeds are averaged. Show every
seed separately. Use calibrated negative log likelihood (NLL), or log loss,
for the primary contrast. Report the signed malignant-logit response, Brier
score, and calibration summaries as secondary diagnostics. Use AUROC to check
that the models still distinguish the classes on unmarked inputs.

## Confirmation and stop rules

The numerical minimum useful NLL effect, acceptable AUROC loss, and precision
target are placeholders pending the smoke run. Set them after smoke timing and
development variability are known and before opening the paired-test results.

Advance to confirmation only if the cue manipulation works and the early--late
interaction is plausibly useful across the paired seeds. Then use fresh
patients and a distinct cue family, with the effect direction and margins
locked from development. If the interaction is small with useful precision,
report that the placements show similar reliance at the chosen margin. If the
interaction disappears after matched calibration, report dependence on the raw
confidence scale. If uncertainty remains wide, report an unresolved result.
Inspect continuous probabilities and logits even when the predicted class stays
the same.

## Separate natural-transfer study

Only after the mechanism pilot earns expansion may the project test practical
selection value on unmarked images. That study needs at least two admissible
development environments for source selection and genuinely independent
external patients for transfer. Fit the same candidate bank and source-only
calibration, lock the policy once, and compare it with calibrated fixed late,
uniform LoRA, and frozen-encoder references on the same external cases. Report
each cohort separately, paired per-case log loss, AUROC harm, and search cost.

Within-hospital scanner holdouts support a device-shift claim for that hospital.
One qualified external cohort supports an evaluation for that cohort. Confirm
patient independence, provenance, duplicates, labels, and lesion mapping before
making any transfer claim.

## Colab preservation requirement

Follow the [Colab checkpoint workflow](colab-checkpoints.md) for the storage
preflight, required files, epoch verification, and recovery.
