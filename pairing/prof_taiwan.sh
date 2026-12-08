#!/bin/bash
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export PAIR_MODEL=${PAIR_MODEL:-yentinglin/Llama-3-Taiwan-8B-Instruct}
export PAIR_MEM_GB=14.0 PAIR_QUANT=fp8
${PY:-python} profiles.py --redo > out/profiles_taiwan.log 2>&1
echo exit $? >> out/profiles_taiwan.log
