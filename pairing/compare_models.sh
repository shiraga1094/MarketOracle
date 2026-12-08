#!/bin/bash
# Download each candidate LLM and score it on out/gold300.csv (eval_gold.py). One model at a time.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}
echo "| model | acc | macro-F1 | F1 macro / sector / company | sector acc (n) | predicted counts | titles/s | peak MiB |" > out/model_compare.md
echo "|---|---|---|---|---|---|---|---|" >> out/model_compare.md
# name  repo  mem_gb  quant
while read NAME REPO MEM QUANT; do
  echo "=== $NAME $(date '+%F %T')"
  P=$(HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; print(s('$REPO', allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.py','*.tiktoken']))" 2>>out/compare_dl.log | tail -1)
  [ -d "$P" ] || { echo "| $NAME | download failed |" >> out/model_compare.md; continue; }
  export PAIR_MODEL=$P PAIR_MEM_GB=$MEM HF_HUB_OFFLINE=1
  if [ "$QUANT" = "-" ]; then unset PAIR_QUANT; else export PAIR_QUANT=$QUANT; fi
  $PY eval_gold.py $NAME > out/compare_$NAME.log 2>&1 & J=$!
  ./gpu_peak.sh $J out/peak_$NAME.txt; wait $J
  if [ $? -ne 0 ]; then echo "| $NAME | run failed (see compare_$NAME.log) |" >> out/model_compare.md
  else sed -i "\$ s/\$/ $(cat out/peak_$NAME.txt) |/" out/model_compare.md; fi
done <<EOF
qwen25_7b_awq Qwen/Qwen2.5-7B-Instruct-AWQ 10.2 -
qwen3_8b_awq Qwen/Qwen3-8B-AWQ 11.2 -
qwen25_14b_awq Qwen/Qwen2.5-14B-Instruct-AWQ 15.2 -
qwen3_14b_awq Qwen/Qwen3-14B-AWQ 15.2 -
llama3_taiwan_8b yentinglin/Llama-3-Taiwan-8B-Instruct 12.7 fp8
breeze2_8b MediaTek-Research/Llama-Breeze2-8B-Instruct 12.7 fp8
EOF
touch out/COMPARE_DONE
