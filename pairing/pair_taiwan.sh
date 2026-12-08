#!/bin/bash
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}
$PY retrieve.py --tag all_taiwan > out/retrieve_taiwan.log 2>&1 || { echo exit retrieve failed >> out/retrieve_taiwan.log; exit 1; }
export PAIR_MODEL=${PAIR_MODEL:-yentinglin/Llama-3-Taiwan-8B-Instruct}
export PAIR_MEM_GB=12.7 PAIR_QUANT=fp8
$PY label.py --tag all_taiwan > out/label_taiwan.log 2>&1
echo exit $? >> out/label_taiwan.log
