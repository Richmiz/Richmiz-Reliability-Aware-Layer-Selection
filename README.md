# LoRA depth and shortcut reliance under distribution shift

This study tests whether early and late LoRA adapters learn to rely on a planted visual cue differently when they have the same parameter budget. The first test uses breast ultrasound images. A separate, later evaluation can test performance on unmodified scans from an independent source.

## Start here

1. Read the [pilot protocol](docs/pilot-protocol.md) and use the [data intake checklist](data/README.md) to qualify BUS-BRA.
2. Open [Colab setup](notebooks/00_colab_setup.ipynb) in a trusted Colab notebook. Use the GitHub repository URL and the full commit SHA you intend to use. For a private repository, an optional `GITHUB_READ_TOKEN` Colab Secret with read access to that repository authenticates the clone. Keep the secret in Colab and omit it for a public repository.
3. For the one-model trial, see the [feasibility run](docs/feasibility-run.md). The setup notebook checks Drive storage. The run script repeats that check from the training runtime before fitting the head.

## Project layout

| Path | Contents |
| --- | --- |
| `configs/pilot.toml` | Draft model, cue, and repetition settings for the first paired study |
| `configs/feasibility.toml` | Fixed settings for the short, unmarked model check |
| `data/README.md` | Dataset provenance, grouping, and split checklist |
| `docs/pilot-protocol.md` | Scientific question, evaluation, and decisions after each stage |
| `docs/colab-checkpoints.md` | Storage preflight, epoch checkpoint, and recovery requirements |
| `notebooks/00_colab_setup.ipynb` | Commit-pinned source checkout and live Drive preflight |
| `src/layer_reliability/` | Python source, starting with the Drive preflight |
| `scripts/run_feasibility.sh` | Entry point for the tracked Colab feasibility run |
| `Reliability_Aware_Layer_Selection_Research_Proposal.md` | Original proposal |

Keep code, notebooks with cleared outputs, and draft settings in Git. Keep image data, patient-level metadata and predictions, checkpoints, and run outputs in private storage permitted for each release. Use the pinned commit and exact data release to record provenance.
