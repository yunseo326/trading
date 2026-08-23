"""
build_cadence_comparison_json.py — 2026-08-11, 사용자 지시 "재스크리닝 주기 비교
결과를 아티팩트에 최신화해줘"에 따라 rescreen_cadence_comparison.csv(scope=recent1y,
2025-08-10~2026-08-10)와 존재하면 rescreen_cadence_full16y.csv(scope=full16y,
2010-01-01~현재)를 합쳐 artifact_build_all/rescreen_cadence.json으로 저장.

이 스크립트는 phase마다(1년 daily/weekly/monthly -> 1년 +6개월 -> 전체16년) 반복
재실행되며, 그 시점에 존재하는 CSV만큼만 반영한다(존재하지 않는 파일은 건너뜀).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path("artifact_build_all/rescreen_cadence.json")


def load(path: str, scope: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["scope"] = scope
    return df


def main():
    frames = []
    if Path("rescreen_cadence_comparison.csv").exists():
        frames.append(load("rescreen_cadence_comparison.csv", "recent1y"))
    if Path("rescreen_cadence_full16y.csv").exists():
        frames.append(load("rescreen_cadence_full16y.csv", "full16y"))
    if not frames:
        raise SystemExit("no cadence CSV found")
    df = pd.concat(frames, ignore_index=True)
    # 재실행으로 같은 (scope,cadence,strategy,variant) 조합이 중복 append될 수
    # 있음(예: monthly 중단 후 재실행) — 가장 마지막(최신) 값만 남긴다.
    df = df.drop_duplicates(subset=["scope", "cadence", "strategy", "variant"], keep="last")
    rows = df.to_dict("records")
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(rows)} rows ({df['scope'].value_counts().to_dict()}) -> {OUT}")


if __name__ == "__main__":
    main()
