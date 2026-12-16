# Colab storage and recovery

## Before a long run

Choose a dedicated folder in My Drive with general access set to Restricted. Confirm that each named account with access is authorized to see the files you plan to save. Use the folder ID in the [setup notebook](../notebooks/00_colab_setup.ipynb). The preflight signs in, checks write permissions and restricted access, checks available storage against your required bytes, then uploads a small probe through the Drive API and reads it back to verify its size and SHA-256. The probe contains random bytes. It remains in the folder as a record of the check.

Estimate required storage from a measured checkpoint size, the number of retained epochs and runs, final artifacts, and headroom. Use a short feasibility run to measure the size before launching the long run. Verify permitted storage for dataset-derived files. Workspace accounts can report pooled quota. If Drive rejects a write, treat that as a save failure even after a successful quota check.

The preflight covers storage access and the probe. A future trainer must exercise the real epoch-save and restore path with disposable test data before it starts a long training run.

## At every completed epoch

1. Stage a complete recovery checkpoint, the selected model so far, full training and validation history to that epoch, and configuration and provenance. Include model and optimizer state, scheduler and mixed-precision state when used, random states, data-order or sampler state, and epoch and step counters. Save protocol, code, and data release and split hashes. Keep required predictions or final result files when available and permitted.
2. Create a manifest of expected paths, byte sizes, and SHA-256 hashes. Upload to a new run-and-epoch location and keep prior verified checkpoints intact. Read the remote bytes back and check the manifest and every expected file. Verify the manifest against the local bytes as well.
3. Write the verified receipt after all checks pass. It must identify the current run, epoch, protocol and source hashes, remote object IDs, and current manifest hash. Save the receipt durably before starting the next epoch. If saving or verification fails, stop training at that boundary and keep the runtime alive while preserving authorized outputs.

## Restore or finish

- In a fresh session, restore the latest verified boundary whose run, code, data, and protocol match. Recheck the manifest and contents, then restore full state and continue within the original budget. Work since that boundary may need to repeat. Recreate the dataset cache from the matching release if necessary.
- At completion, verify the selected model, recovery checkpoint when needed, complete histories, required predictions and results, provenance, and integrity manifest. Automatic shutdown, if added later, must check the durable receipt for the current run and current final hashes. A complete verified local copy suffices to preserve finished work.

References: [Colab external data and Drive API](https://colab.research.google.com/notebooks/io.ipynb) and [Drive storage quota fields](https://developers.google.com/workspace/drive/api/reference/rest/v3/about).
