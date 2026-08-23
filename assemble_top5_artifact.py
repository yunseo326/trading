"""
assemble_top5_artifact.py — 2026-08-17. artifact_build_top5/top5_report.html
템플릿 + 4개 JSON을 합쳐 최종 HTML을 만들고 검증한다
(assemble_unified_artifact.py와 동일 검증 패턴 — NaN/Infinity 리터럴 거부,
플레이스홀더 잔존 검사, div/table/script 균형, 16MB 제한, script 블록별 재파싱).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BUILD_DIR = Path("artifact_build_top5")


def load(name: str) -> str:
    return (BUILD_DIR / name).read_text(encoding="utf-8")


def main() -> int:
    template = load("top5_report.html")
    rr_unscreened = load("top5_rr_sweep_unscreened.json")
    rr_monthly = load("top5_rr_sweep_monthly.json")
    regime_tagging = load("top5_regime_tagging_comparison.json")
    regime_tercile = load("top5_regime_tercile_breakdown.json")
    live_signals = load("top5_live_signals.json")
    historical_10day = load("top5_historical_10day.json")

    for name, s in [("rr_unscreened", rr_unscreened), ("rr_monthly", rr_monthly),
                    ("regime_tagging", regime_tagging), ("regime_tercile", regime_tercile),
                    ("live_signals", live_signals), ("historical_10day", historical_10day)]:
        json.loads(s)
        if re.search(r":\s*(NaN|-?Infinity)\b", s):
            print(f"FAIL: {name} contains non-standard JSON literal (NaN/Infinity) — "
                  f"JS JSON.parse will reject this and break the whole page")
            return 1
        print(f"{name}: JSON OK")

    out = (template
           .replace("__RRSWEEP_UNSCREENED_JSON__", rr_unscreened, 1)
           .replace("__RRSWEEP_MONTHLY_JSON__", rr_monthly, 1)
           .replace("__REGIME_TAGGING_JSON__", regime_tagging, 1)
           .replace("__REGIME_TERCILE_JSON__", regime_tercile, 1)
           .replace("__LIVE_SIGNALS_JSON__", live_signals, 1)
           .replace("__HISTORICAL_10DAY_JSON__", historical_10day, 1))

    for marker in ["__RRSWEEP_UNSCREENED_JSON__", "__RRSWEEP_MONTHLY_JSON__",
                   "__REGIME_TAGGING_JSON__", "__REGIME_TERCILE_JSON__", "__LIVE_SIGNALS_JSON__",
                   "__HISTORICAL_10DAY_JSON__"]:
        if marker in out:
            print(f"FAIL: leftover placeholder {marker}")
            return 1

    n_div_open, n_div_close = out.count("<div"), out.count("</div>")
    n_table_open, n_table_close = out.count("<table"), out.count("</table>")
    n_script_open, n_script_close = out.count("<script"), out.count("</script>")
    if n_div_open != n_div_close:
        print(f"FAIL: div mismatch {n_div_open} vs {n_div_close}")
        return 1
    if n_table_open != n_table_close:
        print(f"FAIL: table mismatch {n_table_open} vs {n_table_close}")
        return 1
    if n_script_open != n_script_close:
        print(f"FAIL: script mismatch {n_script_open} vs {n_script_close}")
        return 1

    size_bytes = len(out.encode("utf-8"))
    if size_bytes > 16 * 1024 * 1024:
        print(f"FAIL: size {size_bytes} exceeds 16MB limit")
        return 1

    for sid in ["rrsweep-unscreened-data", "rrsweep-monthly-data",
               "regime-tagging-data", "regime-tercile-data", "live-signals-data",
               "historical-10day-data"]:
        m = re.search(r'<script type="application/json" id="' + sid + r'">(.*?)</script>', out, re.S)
        if not m:
            print(f"FAIL: script block {sid} not found in assembled output")
            return 1
        json.loads(m.group(1))

    out_path = BUILD_DIR / "top5_strategy_deployment_guide.html"
    out_path.write_text(out, encoding="utf-8")
    print(f"OK: assembled {out_path} ({size_bytes:,} bytes, div={n_div_open}, "
         f"table={n_table_open}, script={n_script_open})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
