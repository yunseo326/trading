#!/bin/bash
# cron_stage1_rerun_grid.sh — 2026-08-08, 사용자 지시 "엔진버그를 고치고
# 지금계산부터는 제대로해줘. 단 전부 재실행은 오늘 새벽 02시와 04시에
# 예약해서 실행줘"
#
# 02:00 실행분: engine.py의 MIN_STOP_DIST_PCT 수정을 반영해 S21-S24 12-그리드
# (run_new_strategies.py)를 처음부터 재실행 — new_strategies_trades.pkl 등
# 원본 산출물을 전부 교체한다. 04:00분(cron_stage2)이 이 결과에 의존하므로
# 반드시 먼저 끝나야 함.
set -uo pipefail
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python
LOG=/home/yunseo326/trading/cron_logs/stage1_$(date +%Y%m%d_%H%M%S).log
MARKER_DONE=/home/yunseo326/trading/cron_logs/stage1_done
MARKER_FAILED=/home/yunseo326/trading/cron_logs/stage1_failed
rm -f "$MARKER_DONE" "$MARKER_FAILED"

{
  echo "=== stage1 시작 $(date) ==="
  echo "--- engine.py MIN_STOP_DIST_PCT 확인 ---"
  $PY -c "import engine as eng; print('MIN_STOP_DIST_PCT =', eng.MIN_STOP_DIST_PCT)"

  echo "--- 유닛테스트(엔진 회귀 확인) ---"
  $PY -m pytest -q test_engine.py test_strategies.py test_swing_screens.py
  TEST_RC=$?
  if [ $TEST_RC -ne 0 ]; then
    echo "!!! 유닛테스트 실패 — 재실행 중단"
    exit 1
  fi

  echo "--- run_new_strategies.py (S21-S24 12-그리드 재계산) ---"
  $PY -u run_new_strategies.py
  RC1=$?
  if [ $RC1 -ne 0 ]; then
    echo "!!! run_new_strategies.py 실패 (exit $RC1)"
    exit 1
  fi

  echo "--- analyze_new_strategies.py (walk-forward/연도별/거래대금3분위 재집계) ---"
  $PY -u analyze_new_strategies.py
  RC2=$?
  if [ $RC2 -ne 0 ]; then
    echo "!!! analyze_new_strategies.py 실패 (exit $RC2)"
    exit 1
  fi

  echo "=== stage1 완료 $(date) ==="
} > "$LOG" 2>&1

if [ $? -eq 0 ] && grep -q "stage1 완료" "$LOG"; then
  date > "$MARKER_DONE"
  echo "$LOG" >> "$MARKER_DONE"
else
  date > "$MARKER_FAILED"
  echo "$LOG" >> "$MARKER_FAILED"
fi
