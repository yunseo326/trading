#!/bin/bash
# run_daily_full16y_paced.sh — monthly/weekly full16y already DONE(성공). daily만
# 재시작(원인: screen_surge_universe가 매 에폭마다 벤치마크를 다른 end로 재요청해
# 캐시미스->네트워크 반복호출, 결국 SSL EOF로 크래시 — build_rescreen_cadence_full16y.py에
# 메모이즈 패치로 수정함). 동일 30분실행/5분휴식(SIGSTOP/SIGCONT) 페이싱 유지.
set -uo pipefail
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python
DRIVER_LOG=cron_logs/rescreen_full16y_pace_driver.log
LOGFILE=cron_logs/rescreen_full16y_daily.log

echo "[$(date '+%F %T')] START daily(재시도, 벤치마크 메모이즈 패치 적용)" >> "$DRIVER_LOG"
setsid $PY build_rescreen_cadence_full16y.py daily > "$LOGFILE" 2>&1 &
pid=$!
echo "[$(date '+%F %T')] daily pid=$pid" >> "$DRIVER_LOG"
while kill -0 "$pid" 2>/dev/null; do
  sleep 1800 &
  wait $! 2>/dev/null
  if kill -0 "$pid" 2>/dev/null; then
    kill -STOP -"$pid" 2>/dev/null
    echo "[$(date '+%F %T')] daily PAUSE(5min)" >> "$DRIVER_LOG"
    sleep 300 &
    wait $! 2>/dev/null
    if kill -0 "$pid" 2>/dev/null; then
      kill -CONT -"$pid" 2>/dev/null
      echo "[$(date '+%F %T')] daily RESUME" >> "$DRIVER_LOG"
    fi
  fi
done
wait "$pid" 2>/dev/null
exitcode=$?
if [ $exitcode -eq 0 ] && grep -q "^DONE$" "$LOGFILE"; then
  echo "[$(date '+%F %T')] DONE daily" >> "$DRIVER_LOG"
  echo "[$(date '+%F %T')] ALL_CADENCES_DONE" >> "$DRIVER_LOG"
else
  echo "[$(date '+%F %T')] FAILED daily (exit=$exitcode, DONE 마커 없음 — 로그 확인 필요)" >> "$DRIVER_LOG"
fi
