#!/bin/bash
# Memory watchdog for the QLoRA shakeout. Logs RAM/VRAM every 10s to $LOG.
# Kills $TRAIN_PID if available RAM drops below 400 MiB or used VRAM exceeds 3950 MiB.
LOG="/home/satyal/nextlab-dataset/training/runs/run-0001/mem-watch.log"
TRAIN_PID="$1"
echo "watchdog start pid=$TRAIN_PID $(date -Is)" >> "$LOG"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  ram_avail=$(free -m | awk '/^Mem:/{print $7}')
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  echo "$(date -Is) ram_avail_mb=$ram_avail vram_used_mb=$vram" >> "$LOG"
  if [ "$ram_avail" -lt 400 ]; then
    echo "$(date -Is) KILL: low RAM ($ram_avail MiB available)" >> "$LOG"
    kill -9 "$TRAIN_PID" 2>/dev/null
    exit 1
  fi
  if [ "$vram" -gt 3950 ]; then
    echo "$(date -Is) KILL: VRAM near full ($vram MiB used)" >> "$LOG"
    kill -9 "$TRAIN_PID" 2>/dev/null
    exit 2
  fi
  sleep 10
done
echo "watchdog end: training process exited $(date -Is)" >> "$LOG"
