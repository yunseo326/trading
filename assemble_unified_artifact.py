"""
assemble_unified_artifact.py — 2026-08-09, Phase D5. artifact_build_all/
unified_report.html 템플릿 + 5개 JSON을 합쳐 최종 HTML을 만들고 검증한다
(assemble_artifact_html.py와 동일 패턴).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BUILD_DIR = Path("artifact_build_all")


def load(name: str) -> str:
    return (BUILD_DIR / name).read_text(encoding="utf-8")


def main() -> int:
    template = load("unified_report.html")
    summary = load("unified_summary.json")
    capgrid = load("unified_capacity_grid.json")
    krw5m = load("unified_krw5m.json")
    stoprr = load("unified_stoprr_breakdown.json")
    equity = load("top_equity_curves.json")
    yearregime = load("unified_yearly_regime.json")
    tercile = load("unified_mktcap_tercile.json")
    screening = load("screening_folds.json")
    recentjournal = load("recent_1y_journal.json")
    cadence = load("rescreen_cadence.json")
    todaysrec = load("todays_recommendations.json")
    timelines = load("random_trade_timelines.json")
    reversionexp = load("reversion_experiments.json")
    masteruncon = load("master_unconstrained.json")
    mastercap = load("master_capacity.json")
    top10guide = load("top10_guide.json")
    pyramid = load("pyramid_experiment.json")

    for name, s in [("summary", summary), ("capgrid", capgrid), ("krw5m", krw5m),
                    ("stoprr", stoprr), ("equity", equity), ("yearregime", yearregime), ("tercile", tercile),
                    ("screening", screening), ("recentjournal", recentjournal), ("cadence", cadence),
                    ("todaysrec", todaysrec), ("timelines", timelines), ("reversionexp", reversionexp),
                    ("masteruncon", masteruncon), ("mastercap", mastercap), ("top10guide", top10guide),
                    ("pyramid", pyramid)]:
        json.loads(s)
        # 2026-08-13: Python json.loads는 NaN/Infinity 리터럴을 비표준
        # 확장으로 허용해 통과시키지만 JS의 JSON.parse는 거부한다 — 그
        # 경우 이 파일 하나 때문에 아티팩트의 <script> 안 그 이후 모든
        # JSON.parse/초기화 함수가 연쇄로 죽어 페이지의 다른 표·그래프까지
        # 전부 사라져 보이는 버그가 났었다(사용자 지적으로 발견, §build_
        # master_comparison_tables.py 참고). 여기서 미리 잡는다.
        if re.search(r":\s*(NaN|-?Infinity)\b", s):
            print(f"FAIL: {name} contains non-standard JSON literal (NaN/Infinity) — "
                  f"JS JSON.parse will reject this and break the whole page")
            return 1
        print(f"{name}: JSON OK")

    out = (template
           .replace("__SUMMARY_JSON__", summary, 1)
           .replace("__CAPGRID_JSON__", capgrid, 1)
           .replace("__KRW5M_JSON__", krw5m, 1)
           .replace("__STOPRR_JSON__", stoprr, 1)
           .replace("__EQUITY_JSON__", equity, 1)
           .replace("__YEARREGIME_JSON__", yearregime, 1)
           .replace("__TERCILE_JSON__", tercile, 1)
           .replace("__SCREENING_JSON__", screening, 1)
           .replace("__RECENTJOURNAL_JSON__", recentjournal, 1)
           .replace("__CADENCE_JSON__", cadence, 1)
           .replace("__TODAYSREC_JSON__", todaysrec, 1)
           .replace("__TIMELINES_JSON__", timelines, 1)
           .replace("__REVERSIONEXP_JSON__", reversionexp, 1)
           .replace("__MASTERUNCON_JSON__", masteruncon, 1)
           .replace("__MASTERCAP_JSON__", mastercap, 1)
           .replace("__TOP10GUIDE_JSON__", top10guide, 1)
           .replace("__PYRAMID_JSON__", pyramid, 1))

    for marker in ["__SUMMARY_JSON__", "__CAPGRID_JSON__", "__KRW5M_JSON__", "__STOPRR_JSON__", "__EQUITY_JSON__",
                   "__YEARREGIME_JSON__", "__TERCILE_JSON__", "__SCREENING_JSON__", "__RECENTJOURNAL_JSON__",
                   "__CADENCE_JSON__", "__TODAYSREC_JSON__", "__TIMELINES_JSON__", "__REVERSIONEXP_JSON__",
                   "__MASTERUNCON_JSON__", "__MASTERCAP_JSON__", "__TOP10GUIDE_JSON__", "__PYRAMID_JSON__"]:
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

    for sid in ["summary-data", "capgrid-data", "krw5m-data", "stoprr-data", "equity-data",
               "yearregime-data", "tercile-data", "screening-data", "recentjournal-data", "cadence-data",
               "todaysrec-data", "timelines-data", "reversionexp-data", "masteruncon-data", "mastercap-data",
               "top10guide-data", "pyramid-data"]:
        m = re.search(r'<script type="application/json" id="' + sid + r'">(.*?)</script>', out, re.S)
        if not m:
            print(f"FAIL: script block {sid} not found in assembled output")
            return 1
        json.loads(m.group(1))

    out_path = BUILD_DIR / "unified_strategy_dashboard.html"
    out_path.write_text(out, encoding="utf-8")
    print(f"OK: assembled {out_path} ({size_bytes:,} bytes, div={n_div_open}, table={n_table_open}, script={n_script_open})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
