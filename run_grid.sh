#!/bin/bash
# Budget grid for RelGNN with the tuned hyperparameters; layers = hops.
# (2, 10) and (2, all) with 2 layers are already in results/final.csv.
# Usage: bash run_grid.sh [python]
PY=${1:-python}
HP="--scaling standard --lr 0.003 --hidden 128 --dropout 0.5"

for budget in "1 5" "1 10" "1 20" "1 50" "1 -1" "2 5" "2 20" "2 50" \
              "3 5" "3 10" "3 20" "3 50" "3 -1"; do
    k=${budget% *}
    echo "=== START k,f = $budget  $(date +%H:%M)"
    $PY -W ignore src/run_gnn.py --budget $budget --layers $k $HP --out results/grid.csv \
        || echo "=== FAILED $budget"
done
echo "=== ALL DONE $(date +%H:%M)"
