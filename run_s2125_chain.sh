#!/bin/bash
# run_s2125_chain.sh — monthly가 끝나면 자동으로 weekly를 이어서 실행(사용자
# 지시 "한단계가 끝나면 자동으로 다음 단계를 진행해줘"). monthly는 이미
# 별도로 실행 중이므로 그 로그에 DONE이 찍히길 기다렸다가 weekly를 시작한다.
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python

until grep -qE "^DONE$|Traceback \(most recent" cron_logs/s2125_monthly.log 2>/dev/null; do
  sleep 15
done
if ! grep -q "^DONE$" cron_logs/s2125_monthly.log; then
  echo "S2125_CHAIN_FAILED monthly" >> cron_logs/s2125_chain.log
  exit 1
fi
echo "[$(date '+%F %T')] monthly 완료, weekly 시작" >> cron_logs/s2125_chain.log

$PY build_s2125_screened_cadence.py weekly > cron_logs/s2125_weekly.log 2>&1

if grep -q "^DONE$" cron_logs/s2125_weekly.log; then
  echo "[$(date '+%F %T')] weekly 완료" >> cron_logs/s2125_chain.log
  echo "S2125_ALL_DONE" >> cron_logs/s2125_chain.log
else
  echo "S2125_CHAIN_FAILED weekly" >> cron_logs/s2125_chain.log
fi
