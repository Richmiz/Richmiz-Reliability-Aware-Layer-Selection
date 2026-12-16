#!/usr/bin/env bash
set -euo pipefail

runtime_root="/content/reliability-bus-bra"
settings="$runtime_root/run.env"
if [[ -f "$settings" ]]; then
    # The private runtime settings carry the folder ID and immutable source revision.
    source "$settings"
fi
: "${COLAB_DRIVE_FOLDER_ID:?Set the restricted Drive folder in the runtime settings.}"
: "${STUDY_SOURCE_COMMIT:?Record the committed source revision in the runtime settings.}"

printf '%s\n' '::orx:: {"phase":"install"}'
environment="$runtime_root/feasibility-env"
if [[ ! -x "$environment/bin/python" ]]; then
    python3 -m venv --system-site-packages --without-pip "$environment"
fi
python3 -m pip --python "$environment/bin/python" install --disable-pip-version-check -r requirements-feasibility.txt
export PYTHONUNBUFFERED=1
exec "$environment/bin/python" -m src.layer_reliability.feasibility \
    --cache-dir "$runtime_root/cache" --output-root "$runtime_root/runs" \
    --drive-folder-id "$COLAB_DRIVE_FOLDER_ID" --source-commit "$STUDY_SOURCE_COMMIT"
