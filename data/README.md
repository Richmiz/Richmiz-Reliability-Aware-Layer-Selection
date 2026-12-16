# Dataset intake

Start with the [BUS-BRA release](https://doi.org/10.5281/zenodo.8231412). Before training, record the release DOI, archive checksum, usage and storage terms, label definitions, and the mapping from images and lesions to patient groups. Audit exact and near-duplicate images and record unresolved matches. Count patients and lesions after applying the eligibility rules.

Keep all views and lesions from a patient together. Store the immutable train, development, calibration, pilot test, and fresh confirmation manifests in permitted private storage. Record the manifest checksum and release checksum with the experiment. Use only the development portion to decide preprocessing and training settings. Keep any independent natural evaluation cohort separate from this workflow until the evaluation is locked.

Keep raw archives, extracted images, patient identifiers, and row-level manifests outside Git. This directory tracks only the intake instructions.
