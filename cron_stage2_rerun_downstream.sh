#!/bin/bash
# cron_stage2_rerun_downstream.sh — 2026-08-08. stage1(엔진 수정 반영 S21-S24
# 12-그리드 재계산) 완료를 전제로, 하위 분석(시가총액3분위/거래빈도/하루1종목/
# 동시보유그리드) 전체를 재실행하고 아티팩트 HTML을 artifact_build/에 조립해둔다.
# Artifact 발행 자체(Claude 세션 전용 도구)는 여기서 하지 않는다 — 준비만 완료.
set -uo pipefail
cd /home/yunseo326/trading
PY=/home/yunseo326/miniconda3/envs/trading/bin/python
LOG=/home/yunseo326/trading/cron_logs/stage2_$(date +%Y%m%d_%H%M%S).log
MARKER_DONE=/home/yunseo326/trading/cron_logs/stage2_done
MARKER_FAILED=/home/yunseo326/trading/cron_logs/stage2_failed
STAGE1_DONE=/home/yunseo326/trading/cron_logs/stage1_done
rm -f "$MARKER_DONE" "$MARKER_FAILED"

{
  echo "=== stage2 시작 $(date) ==="

  if [ ! -f "$STAGE1_DONE" ]; then
    echo "!!! stage1_done 마커 없음 — stage1이 아직 안 끝났거나 실패. 중단."
    exit 1
  fi
  echo "stage1 완료 확인됨: $(cat $STAGE1_DONE)"

  echo "--- build_market_cap_panel.py 는 trades.pkl에 의존 안 함(shares x close) — 재실행 불필요, 스킵 ---"

  echo "--- analyze_market_cap_tercile.py ---"
  $PY -u analyze_market_cap_tercile.py || { echo "!!! 실패"; exit 1; }

  echo "--- trade_frequency_analysis.py (§8-1 재계산, best-surviving config가 바뀔 수 있음) ---"
  $PY -u trade_frequency_analysis.py || { echo "!!! 실패"; exit 1; }

  echo "--- analyze_day_selection_market_cap.py (§8-3, 필터는 이제 회귀점검용) ---"
  $PY -u analyze_day_selection_market_cap.py || { echo "!!! 실패"; exit 1; }

  echo "--- analyze_capacity_grid.py (§8-4, 5/10/15 x 5기준 x 2사이징모드 = 120행, 무거움) ---"
  $PY -u analyze_capacity_grid.py || { echo "!!! 실패"; exit 1; }

  echo "--- build_report_data.py ---"
  $PY -u build_report_data.py || { echo "!!! 실패"; exit 1; }

  echo "--- build_capacity_artifact_json.py ---"
  $PY -u build_capacity_artifact_json.py || { echo "!!! 실패"; exit 1; }

  echo "--- assemble_artifact_html.py ---"
  $PY -u assemble_artifact_html.py || { echo "!!! 실패"; exit 1; }

  echo "=== stage2 완료 $(date) ==="
} > "$LOG" 2>&1

if [ $? -eq 0 ] && grep -q "stage2 완료" "$LOG"; then
  date > "$MARKER_DONE"
  echo "$LOG" >> "$MARKER_DONE"
else
  date > "$MARKER_FAILED"
  echo "$LOG" >> "$MARKER_FAILED"
fi
