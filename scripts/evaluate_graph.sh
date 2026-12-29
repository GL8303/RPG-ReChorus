#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
mkdir -p logs
for seed in 2024 2025 2026; do
    for dataset in Grocery_and_Gourmet_Food MovieLens_1M; do
        sourcefile="results/$dataset/RPG16/$seed/metrics.json"
        if [[ ${WAIT_FOR_TRAINING:-0} == 1 ]]; then
            for i in {1..450}; do
                [[ -s "$sourcefile" ]] && break
                sleep 2
            done
        fi
        python -u scripts/graph.py --dataset "$dataset" --gpu "${GPU-0}" --seeds "$seed" \
            > "logs/graph_${dataset}_${seed}.log" 2>&1
    done
done
