#!/usr/bin/env bash
# Run one experiment config: prepare data (once), train, test report, validation comparison with a parent.
#
#   bash scripts/run_exp.sh configs/experiments/r36_peer_after_close/r36.yaml outputs/r26_peers_only/results_r26
#
# Environment:
#   PY=python            interpreter of the marketoracle environment
#   SEEDS="0 1 2 3 4"    training seeds (the 20-seed checks use $(seq 0 19))
#   PRICE_FROM=<dir>     results dir whose price-only and baseline runs are reused (symlinked); only the news model is trained
#   RUN_ARGS="..."       extra arguments for run_experiments.py, e.g. "--folds 2024H1 --backbones lstm"
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=$1
PARENT=${2:-}
PY=${PY:-python}
SEEDS=${SEEDS:-"0 1 2 3 4"}
export PYTHONUNBUFFERED=1

# 1. prices, news.pkl and FinBERT embeddings in data/processed (skipped when they already exist)
$PY - "$CFG" <<'PYP'
import sys
from marketoracle.config import load_config, resolve
from marketoracle.pipeline import _emb_name, prepare
cfg = load_config(sys.argv[1])
p = resolve(cfg, "processed")
need = [p / "news.pkl", p / "taiex.csv", p / f"prices_{cfg['data']['price_source']}.csv", p / f"{_emb_name(cfg)}.npy"]
if not all(f.exists() for f in need):
    if "bge" in cfg["finbert"]["model"].lower():
        sys.exit("bge-m3 embeddings: run scripts/encode_news.py --config " + sys.argv[1] + " first")
    prepare(cfg)
PYP

RES=$($PY -c "import sys; from marketoracle.config import load_config, resolve; print(resolve(load_config(sys.argv[1]), 'results'))" "$CFG")

# 2. train
if [ -n "${PRICE_FROM:-}" ]; then
  mkdir -p "$RES/runs"
  for d in price_lstm price_transformer naive_baseline mean_baseline ridge_baseline; do
    [ -e "$RES/runs/$d" ] || ln -s "$(realpath "$PRICE_FROM/runs/$d")" "$RES/runs/$d"
  done
  $PY scripts/run_experiments.py --config "$CFG" --variants news --no-baselines --seeds $SEEDS ${RUN_ARGS:-}
else
  $PY scripts/run_experiments.py --config "$CFG" --seeds $SEEDS ${RUN_ARGS:-}
fi

# 3. test report; validation comparison with the parent (paired by seed, fold and backbone)
$PY scripts/analyze.py --config "$CFG"
if [ -n "$PARENT" ]; then
  $PY scripts/compare_val.py "$RES" "$PARENT" "$(basename "$RES") vs $(basename "$PARENT")" | tee "$RES/compare_parent.txt"
fi
