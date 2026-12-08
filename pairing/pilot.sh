#!/bin/bash
Pilot only (no full run): Sec 3.2 on 1000 random titles + one month; profiles; Sec 3.3 for 3 stocks on that month.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}
$PY classify.py --tag pilot1000 --sample 1000 --seed 0
$PY classify.py --tag m202610 --month 2026-10
$PY profiles.py
$PY retrieve.py --tag m202610 --stocks 2330,2317,2603
$PY label.py --tag m202610 --stocks 2330,2317,2603
echo PILOT DONE
