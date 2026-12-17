#!/usr/bin/env bash
# Regenerates every result file and figure of the paper.
# Expected wall time on 2 vCPUs: about 4.5 hours.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
bash scripts/get_data.sh
cd experiments
python3 accuracy.py Adult 30 2
python3 accuracy.py Power 20 2
python3 accuracy.py Covertype 20 2
python3 accuracy.py MiniBooNE 20 2
python3 channel.py
python3 ablation.py traces
python3 attacks.py Adult 10
python3 attacks.py Power 10
python3 defenses.py Adult 10
python3 defenses.py Power 10
python3 queries.py Adult 10
python3 queries.py Power 10
python3 queries.py MiniBooNE 10
python3 ablation.py Adult 5
python3 ablation.py Power 5
python3 bits.py Adult 10
python3 bits.py Power 6
python3 shift.py 10
python3 dim.py 5
python3 runtime.py all
python3 figures.py ../figures
python3 tables.py > ../results/tables.txt
python3 defense_tables.py
