#!/bin/bash
# usage: gpu_peak.sh <pid-of-job> <outfile>: record peak GPU memory (MiB) used by our processes (all pids of user) every 1 s
peak=0
while kill -0 $1 2>/dev/null; do
  m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=', ' read p u; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && echo $u; done | awk '{s+=$1} END{print s+0}')
  [ "$m" -gt "$peak" ] && peak=$m && echo $peak > $2
  sleep 1
done
