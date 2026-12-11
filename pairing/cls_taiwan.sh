#!/bin/bash
cd "$(dirname "$0")"
mkdir -p out
export PYTHONUNBUFFERED=1
export PAIR_MODEL=${PAIR_MODEL:-yentinglin/Llama-3-Taiwan-8B-Instruct}
export PAIR_MEM_GB=12.7 PAIR_QUANT=fp8
${PY:-python} classify.py --tag all_taiwan > out/classify_taiwan.log 2>&1
echo exit $? >> out/classify_taiwan.log
