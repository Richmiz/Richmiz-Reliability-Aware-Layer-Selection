# LoRA depth and shortcut reliance under distribution shift

This study tests whether early and late LoRA adapters learn to rely on a planted visual cue differently when they have the same parameter budget. The first test uses breast ultrasound images. A separate, later evaluation can test performance on unmodified scans from an independent source.

## Start here

1. Read the [pilot protocol](docs/pilot-protocol.md) and use the [data intake checklist](data/README.md) to qualify BUS-BRA.
2. Open [Run study](notebooks/01_run_study.ipynb) in Google Colab (with a GPU runtime) to run Gate 1 (unmarked feasibility + cue visibility), Stage 2 (the 24-fit paired cue pilot), and Stage 3 (patient-level bootstrap analysis) — no GitHub token required.
3. For the one-model trial, see the [feasibility run](docs/feasibility-run.md). The setup notebook checks Drive storage. The run script repeats that check from the training runtime before fitting the head.

## Project layout

| Path | Contents |
| --- | --- |
| `configs/pilot.toml` | Model, cue, and repetition settings for the paired pilot study |
| `configs/confirmation.toml` | Locked settings for the sealed 55-patient corner-marker confirmation run |
| `configs/natural_shift.toml` | Step 2 multi-cohort natural distribution shift configuration |
| `configs/natural_plan.example.json` | Template private plan for Step 2 source and external cohorts |
| `configs/feasibility.toml` | Fixed settings for the short, unmarked model check |
| `data/README.md` | Dataset provenance, grouping, and split checklist |
| `docs/pilot-protocol.md` | Scientific question, evaluation, and decisions after each stage |
| `docs/natural-shift.md` | Step 2 natural distribution shift protocol, intake, audit, and recovery |
| `docs/colab-checkpoints.md` | Storage preflight, epoch checkpoint, and recovery requirements |
| `notebooks/00_colab_setup.ipynb` | Public repo checkout and optional Drive preflight |
| `notebooks/01_run_study.ipynb` | End-to-end Gate 1 + 24-fit paired pilot Colab runner |
| `notebooks/02_run_confirmation.ipynb` | Sealed 55-patient corner-marker confirmation Colab runner |
| `notebooks/03_natural_shift.ipynb` | Step 2 natural distribution shift audit, training, and external evaluation |
| `src/layer_reliability/` | Python source for feasibility, pilot/confirmation, and natural-shift studies |
| `tests/test_natural_shift.py` | Offline unit tests for the Step 2 natural-shift pipeline |
| `scripts/run_feasibility.sh` | Entry point for the tracked Colab feasibility run |

Keep code, notebooks with cleared outputs, and draft settings in Git. Keep image data, patient-level metadata and predictions, checkpoints, and run outputs in private storage permitted for each release. Use the pinned commit and exact data release to record provenance.
