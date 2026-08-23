#!/bin/bash
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python
for cad in 6month monthly weekly; do
  $PY build_c1c2s15s20b_screened_cadence.py "$cad" > "cron_logs/c1c2s15s20b_${cad}.log" 2>&1
  if grep -q "^DONE$" "cron_logs/c1c2s15s20b_${cad}.log"; then
    echo "[$(date '+%F %T')] $cad 완료" >> cron_logs/c1c2s15s20b_chain.log
  else
    echo "C1C2S15S20B_CHAIN_FAILED $cad" >> cron_logs/c1c2s15s20b_chain.log
    exit 1
  fi
done
echo "C1C2S15S20B_ALL_DONE" >> cron_logs/c1c2s15s20b_chain.log
