#!/bin/bash
# run_full16y_paced.sh — 2026-08-11, 사용자 지시 "30분마다 5분씩 쉬게해줘"(발열
# 방지). monthly/weekly/daily를 순차 실행하되, 각 프로세스를 setsid로 자기 프로
# 세스그룹 리더로 띄우고 SIGSTOP/SIGCONT로 진짜 일시정지(스크립트 재시작이 아님
# — 메모리 상태 그대로 유지, CPU만 안 씀)한다. 30분 실행 후 5분 정지를 그
# 프로세스가 끝날 때까지 반복.
set -uo pipefail
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python
DRIVER_LOG=cron_logs/rescreen_full16y_pace_driver.log

pace_run () {
  local label="$1" cmd="$2" logfile="$3"
  echo "[$(date '+%F %T')] START $label" >> "$DRIVER_LOG"
  setsid $cmd > "$logfile" 2>&1 &
  local pid=$!
  echo "[$(date '+%F %T')] $label pid=$pid" >> "$DRIVER_LOG"
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1800 &
    wait $! 2>/dev/null
    if kill -0 "$pid" 2>/dev/null; then
      kill -STOP -"$pid" 2>/dev/null
      echo "[$(date '+%F %T')] $label PAUSE(5min)" >> "$DRIVER_LOG"
      sleep 300 &
      wait $! 2>/dev/null
      if kill -0 "$pid" 2>/dev/null; then
        kill -CONT -"$pid" 2>/dev/null
        echo "[$(date '+%F %T')] $label RESUME" >> "$DRIVER_LOG"
      fi
    fi
  done
  wait "$pid" 2>/dev/null
  echo "[$(date '+%F %T')] DONE $label" >> "$DRIVER_LOG"
}

pace_run monthly "$PY build_rescreen_cadence_full16y.py monthly" cron_logs/rescreen_full16y_monthly.log
pace_run weekly  "$PY build_rescreen_cadence_full16y.py weekly"  cron_logs/rescreen_full16y_weekly.log
pace_run daily   "$PY build_rescreen_cadence_full16y.py daily"   cron_logs/rescreen_full16y_daily.log

echo "[$(date '+%F %T')] ALL_CADENCES_DONE" >> "$DRIVER_LOG"
