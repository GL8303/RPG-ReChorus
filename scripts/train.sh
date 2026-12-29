#!/usr/bin/env bash
# One model family per invocation. GPU="" selects the CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
mkdir -p logs
PYTHON=${PYTHON:-python}
gpu=${GPU-0}
run_model() {
    local dataset="$1" model="$2" seed="$3" digits="$4" tag="$2"
    shift 4
    if [[ $model == RPG ]]; then tag="RPG$digits"; fi
    if [[ "${1-}" == --shuffle-codes ]]; then tag="${tag}shuffle"; fi
    if [[ -f "results/$dataset/$tag/$seed/metrics.json" && -f "results/$dataset/$tag/$seed/best.pt" && "${FORCE:-0}" != 1 ]]; then
        echo "Already complete: $dataset $tag $seed"
        return
    fi
    echo "Training $dataset $tag $seed on $gpu"
    "$PYTHON" -u scripts/experiment.py --model "$model" --dataset "$dataset" --gpu "$gpu" \
        --digits "$digits" --seed "$seed" "$@" > "logs/${dataset}_${tag}_${seed}.log" 2>&1
}
for family in "${@:-all}"; do
    case "$family" in
    all) bash scripts/train.sh GRU4Rec SASRec RPG ablate movie4 movie32 ;;
    GRU4Rec|SASRec|RPG)
        for seed in 2024 2025 2026; do
            for ds in Grocery_and_Gourmet_Food MovieLens_1M; do
                run_model "$ds" "$family" "$seed" 16
            done
        done ;;
    movie4|movie32) run_model MovieLens_1M RPG 2024 "${family#movie}" ;;
    ablate)
        for m in 4 32; do run_model Grocery_and_Gourmet_Food RPG 2024 "$m"; done
        run_model Grocery_and_Gourmet_Food RPG 2024 16 --shuffle-codes ;;
    *) echo "Unknown family $family" >&2; exit 2 ;;
    esac
done
