#!/bin/bash
# run_s10b17b_chain.sh — S21/22/25/26(weekly까지) 끝난 뒤 이어서 S10b/S17b
# (맞춤청산) 6개월->월간->주간 순차 실행. 동시 실행 방지(자원 절약).
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python

until grep -qE "S2125_ALL_DONE|S2125_CHAIN_FAILED" cron_logs/s2125_chain.log 2>/dev/null; do
  sleep 30
done
echo "[$(date '+%F %T')] S21/22/25/26 완료 확인, S10b/S17b 시작" >> cron_logs/s10b17b_chain.log

for cad in 6month monthly weekly; do
  $PY build_s10b17b_screened_cadence.py "$cad" > "cron_logs/s10b17b_${cad}.log" 2>&1
  if grep -q "^DONE$" "cron_logs/s10b17b_${cad}.log"; then
    echo "[$(date '+%F %T')] $cad 완료" >> cron_logs/s10b17b_chain.log
  else
    echo "S10B17B_CHAIN_FAILED $cad" >> cron_logs/s10b17b_chain.log
    exit 1
  fi
done
echo "S10B17B_ALL_DONE" >> cron_logs/s10b17b_chain.log
