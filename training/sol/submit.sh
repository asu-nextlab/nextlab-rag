#!/usr/bin/env bash
set -euo pipefail

run_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$run_dir"
scratch_dir="${SCRATCH:-/scratch/$USER}/nextlab-sol/${run_dir##*/}"

if [[ -e sol-jobs.txt ]]; then
    printf 'Job IDs already recorded in %s/sol-jobs.txt.\n' "$run_dir" >&2
    exit 1
fi

account=()
if [[ -n ${NEXTLAB_SOL_ACCOUNT:-} ]]; then
    account=(--account="$NEXTLAB_SOL_ACCOUNT")
fi
qos=${NEXTLAB_SOL_QOS:-public}
case "$qos" in
    public) setup_partition=lightwork; train_partition=htc ;;
    class) setup_partition=public; train_partition=public ;;
    grp_*) setup_partition=general; train_partition=general ;;
    *)
        printf 'Use NEXTLAB_SOL_QOS=public, class, or the allocated grp_ QoS.\n' >&2
        exit 2
        ;;
esac

if ! setup_ticket=$(sbatch --parsable "${account[@]}" --qos="$qos" \
    --partition="$setup_partition" --chdir="$run_dir" \
    --output="$run_dir/setup.log" --mail-user="$USER@asu.edu" --mail-type=FAIL \
    training/sol/setup.sbatch "$scratch_dir"); then
    printf 'Setup submission failed for QoS %s. Check which account and QoS cover this project.\n' "$qos" >&2
    myaccounts -p >&2 || true
    exit 1
fi
setup_job=${setup_ticket%%;*}
printf '%s\n' "$setup_job" > sol-jobs.txt
printf 'Setup job %s. Output directory is %s.\n' "$setup_job" "$run_dir"

if ! train_ticket=$(sbatch --parsable "${account[@]}" --qos="$qos" \
    --partition="$train_partition" --chdir="$run_dir" \
    --output="$run_dir/train.log" --dependency="afterok:$setup_job" \
    --kill-on-invalid-dep=yes --mail-user="$USER@asu.edu" --mail-type=END,FAIL \
    training/sol/train.sbatch "$scratch_dir"); then
    scancel "$setup_job"
    printf 'Training was rejected. The setup job was canceled.\n' >&2
    exit 1
fi
train_job=${train_ticket%%;*}
printf '%s\n' "$train_job" >> sol-jobs.txt
printf 'Training job %s will start after setup succeeds.\n' "$train_job"
printf 'Status command: sacct -X -j %s,%s -o JobID,JobName,State,ExitCode,Elapsed\n' "$setup_job" "$train_job"
printf 'Download after completion: %s/nextlab-lora-results.tar.gz\n' "$run_dir"
