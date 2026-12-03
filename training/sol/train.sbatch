#!/bin/bash -l
#SBATCH --job-name=nextlab-lora
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -eo pipefail
scratch_dir=${1:?Missing scratch directory}
export HF_HOME="$scratch_dir/hf" HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

module load mamba/latest
source activate "$scratch_dir/env"

python - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Training needs an allocated NVIDIA GPU with BF16 support.")
print("GPU:", torch.cuda.get_device_name(0))
PY

model_info="$scratch_dir/model.json"
snapshot=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$model_info")

python -u training/train_qlora.py \
    --method lora \
    --model "$snapshot" \
    --train-file training/data/gen_sft_train.jsonl \
    --val-file training/data/gen_sft_val.jsonl \
    --run-dir results \
    --epochs 2 \
    --max-len 4096

python - "$model_info" <<'PY'
import json
import sys
from pathlib import Path

info = json.loads(Path(sys.argv[1]).read_text())
results = Path("results")
for config_path in sorted(results.glob("adapter-epoch*/adapter_config.json")):
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = info["repo"]
    config["revision"] = info["revision"]
    config_path.write_text(json.dumps(config, indent=2) + "\n")
summary_path = results / "run-summary.json"
summary = json.loads(summary_path.read_text())
summary.update(model_id=info["repo"], model_revision=info["revision"])
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
PY

tar -czf nextlab-lora-results.tar.gz.tmp results
mv nextlab-lora-results.tar.gz.tmp nextlab-lora-results.tar.gz
printf 'Download %s/nextlab-lora-results.tar.gz\n' "$PWD"
