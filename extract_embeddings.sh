#!/bin/bash

BASE_PATH="PATH/TO/DATASET/"
SCRIPT="extract_emo_emb.py" 

IDS=(
  '074', '104', '140', '165', '175', '210', '218', '238', '253', '264', '302', '304', '306'
)

SEQ_TYPES=(
  'EMO-1', 'EMO-2', 'EMO-3', 'EMO-4', 'EXP-2', 'EXP-3', 'EXP-4', 'EXP-5', 'EXP-8', 'EXP-9', 'FREE'
)

for ID in "${IDS[@]}"; do
  for SEQ in "${SEQ_TYPES[@]}"; do
    echo "======================================"
    echo "Processing ID=${ID}, SEQ_TYPE=${SEQ}"
    echo "======================================"

    python ${SCRIPT} \
      --base_path "${BASE_PATH}" \
      --id "${ID}" \
      --seq_type "${SEQ}"

    if [ $? -ne 0 ]; then
      echo "[ERROR] Failed for ID=${ID}, SEQ=${SEQ}"
      exit 1
    fi
  done
done