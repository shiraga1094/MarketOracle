#!/bin/bash
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}
$PY classify.py --tag pilot1000 --sample 1000 --seed 0 & P=$!; ./gpu_peak.sh $P out/peak_classify_v2.txt; wait $P
$PY profiles.py --redo & P=$!; ./gpu_peak.sh $P out/peak_profiles_v2.txt; wait $P
echo V2 DONE
