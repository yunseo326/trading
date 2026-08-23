"""
assemble_artifact_html.py — 2026-08-08. artifact_build/report_template.html +
5개 JSON(report_data/freq/capgrid/capjournal/sizingcmp)을 합쳐 최종
artifact_build/s21_s24_report.html을 만들고, JSON 파싱·div/table 균형·플레이스홀더
잔존 여부·용량(16MB)을 검증한다. 실패 시 non-zero exit(cron_stage2가 이를 보고
"발행 준비 실패"로 표시). 이 스크립트 자체는 Artifact 발행을 하지 않는다(그건
Claude 세션에서만 가능) — 파일만 준비해둔다.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BUILD_DIR = Path("artifact_build")


def load(name: str) -> str:
    return (BUILD_DIR / name).read_text(encoding="utf-8")


def main() -> int:
    template = load("report_template.html")
    report_data = load("report_data.json")
    freq_data = load("real_trades_export.json")
    capgrid_data = load("capacity_grid_summary.json")
    capjournal_data = load("capacity_journal_best.json")
    sizingcmp_data = load("sizing_mode_comparison.json")
    krw5m_data = load("krw5m_recommendation.json")
    s22mdd_data = load("s22_mdd_chart.json")
    krw5meq_data = load("krw5m_equity_curves.json")

    for name, s in [("report_data", report_data), ("freq_data", freq_data),
                    ("capgrid_data", capgrid_data), ("capjournal_data", capjournal_data),
                    ("sizingcmp_data", sizingcmp_data), ("krw5m_data", krw5m_data),
                    ("s22mdd_data", s22mdd_data), ("krw5meq_data", krw5meq_data)]:
        json.loads(s)  # raises if invalid
        print(f"{name}: JSON OK")

    out = (template
           .replace("__REPORT_DATA_JSON__", report_data, 1)
           .replace("__FREQ_DATA_JSON__", freq_data, 1)
           .replace("__CAPGRID_DATA_JSON__", capgrid_data, 1)
           .replace("__CAPJOURNAL_DATA_JSON__", capjournal_data, 1)
           .replace("__SIZINGCMP_DATA_JSON__", sizingcmp_data, 1)
           .replace("__KRW5M_DATA_JSON__", krw5m_data, 1)
           .replace("__S22MDD_DATA_JSON__", s22mdd_data, 1)
           .replace("__KRW5MEQ_DATA_JSON__", krw5meq_data, 1))

    for marker in ["__REPORT_DATA_JSON__", "__FREQ_DATA_JSON__", "__CAPGRID_DATA_JSON__",
                  "__CAPJOURNAL_DATA_JSON__", "__SIZINGCMP_DATA_JSON__", "__KRW5M_DATA_JSON__",
                  "__S22MDD_DATA_JSON__", "__KRW5MEQ_DATA_JSON__"]:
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

    # re-parse each embedded JSON script block from the assembled output as a final check
    for sid in ["report-data", "freq-data", "capgrid-data", "capjournal-data", "sizingcmp-data", "krw5m-data", "s22mdd-data", "krw5meq-data"]:
        m = re.search(r'<script id="' + sid + r'" type="application/json">(.*?)</script>', out, re.S)
        if not m:
            print(f"FAIL: script block {sid} not found in assembled output")
            return 1
        json.loads(m.group(1))

    out_path = BUILD_DIR / "s21_s24_report.html"
    out_path.write_text(out, encoding="utf-8")
    print(f"OK: assembled {out_path} ({size_bytes:,} bytes, div={n_div_open}, table={n_table_open}, script={n_script_open})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
