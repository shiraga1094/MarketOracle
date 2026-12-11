#!/bin/bash
cd "$(dirname "$0")"
mkdir -p out
export PYTHONUNBUFFERED=1
export PAIR_MODEL=${PAIR_MODEL:-yentinglin/Llama-3-Taiwan-8B-Instruct}
export PAIR_MEM_GB=14.8 PAIR_QUANT=fp8 PAIR_MAXLEN=1024 PAIR_BATCH_TOK=1024 PAIR_MAX_SEQS=64
${PY:-python} label.py --tag all_taiwan > out/label_taiwan.log 2>&1
echo exit $? >> out/label_taiwan.log
