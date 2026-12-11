#!/usr/bin/env bash
# Reproduce both frozen holdout windows from the versioned dataset snapshots.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi
output=$1
mkdir -p "$output"
output=$(cd -- "$output" && pwd)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python_bin=${PYTHON:-python}
public=data/raw/Dataset/external
fresh=outputs/r40_public
emb=outputs/r40_finbert/headlines.npz

score_window() {
    local first=$1 last=$2 forecast=$3 rank=$4
    local date_args=(--first-target "$first" --last-target "$last")
    "$python_bin" scripts/analysis/r40_frozen_holdout.py --public "$public" --fresh "$fresh" \
        --representations "$emb" "${date_args[@]}" --out "$output/$forecast"
    "$python_bin" scripts/analysis/r47_frozen_rank.py --public "$public" --fresh "$fresh" \
        --emb "$emb" "${date_args[@]}" --out "$output/$rank"
}

score_window 2026-11-09 2026-11-27 r40_fresh_finbert.csv r47_frozen_rank
score_window 2026-11-30 2026-12-10 r59_fresh_finbert.csv r59_fresh_rank
"$python_bin" scripts/analysis/r59_combine_holdouts.py --reports "$output" \
    --out "$output/r59_holdout_summary"
