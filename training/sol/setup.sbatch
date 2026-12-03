#!/bin/bash -l
#SBATCH --job-name=nextlab-setup
#SBATCH --partition=lightwork
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -eo pipefail
scratch_dir=${1:?Missing scratch directory}
mkdir -p "$scratch_dir"
export CONDA_PKGS_DIRS="$scratch_dir/conda-pkgs"
export HF_HOME="$scratch_dir/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONNOUSERSITE=1 PIP_NO_INPUT=1 PIP_NO_CACHE_DIR=1

module load mamba/latest
mamba create -y -p "$scratch_dir/env" -c conda-forge python=3.12 pip
source activate "$scratch_dir/env"

python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1+cu126'
python -m pip install 'transformers==5.24.0' 'peft==0.22.0' 'accelerate==1.16.0' 'huggingface_hub==2.4.0'
python -m pip check

python - "$scratch_dir" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo = "Qwen/Qwen3.5-0.8B"
revision = "2fc06364715b967f1860aea9cf38778875588b17"
snapshot = snapshot_download(
    repo,
    revision=revision,
    allow_patterns=["*.json", "*.jinja", "*.safetensors", "merges.txt"],
    max_workers=2,
)
info = {"repo": repo, "revision": revision, "snapshot": snapshot}
Path(sys.argv[1], "model.json").write_text(json.dumps(info) + "\n")
print(f"Ready to train {repo} at {revision}.")
PY
