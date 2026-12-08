#!/bin/bash
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PAIR_MAXLEN=1024
PY=${PY:-python}
H=$HF_HOME/hub
for X in qwen25_14b_awq:models--Qwen--Qwen2.5-14B-Instruct-AWQ qwen3_14b_awq:models--Qwen--Qwen3-14B-AWQ; do
  NAME=${X%%:*}; DIR=${X##*:}
  export PAIR_MODEL=$(ls -d $H/$DIR/snapshots/*) PAIR_MEM_GB=14.6
  $PY eval_gold.py $NAME > out/compare_$NAME.log 2>&1 & J=$!
  ./gpu_peak.sh $J out/peak_$NAME.txt; wait $J
  if [ $? -ne 0 ]; then echo "| $NAME | run failed again |" >> out/model_compare.md
  else sed -i "\$ s/\$/ $(cat out/peak_$NAME.txt) |/" out/model_compare.md; fi
done
touch out/RETRY_DONE
