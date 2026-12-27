"""Exportable session reports (CSV, printable HTML/PDF, JSON)."""

from __future__ import annotations

import csv
import html
import io
import json
from typing import Any


def build_csv_report(clip: dict[str, Any], analysis: dict[str, Any] | None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)

    w.writerow(["ClassVision AI Session Report"])
    w.writerow(["Clip ID", clip.get("id")])
    w.writerow(["Title", clip.get("title") or clip.get("filename")])
    w.writerow(["Filename", clip.get("filename")])
    w.writerow(["Classroom ID", clip.get("classroom_id")])
    w.writerow(["Subject", clip.get("subject") or ""])
    w.writerow(["Instructor", clip.get("instructor_name") or ""])
    w.writerow(["Tags", ", ".join(clip.get("tags") or [])])
    w.writerow(["Created At", clip.get("created_at")])
    w.writerow(["Detector", clip.get("detector")])
    w.writerow(["Duration (s)", clip.get("duration_sec")])
    w.writerow(["Avg Headcount", clip.get("avg_headcount")])
    w.writerow(["Peak Headcount", clip.get("peak_headcount")])
    w.writerow(["Avg Engagement %", clip.get("avg_engagement_score")])
    w.writerow(["Avg Attention %", clip.get("avg_attention_score")])
    w.writerow(["Class Score %", clip.get("class_score")])
    w.writerow(["Excluded Teachers/Adults", (analysis or {}).get("excluded_teachers_count", 0)])
    w.writerow(["Dominant Expression", (analysis or {}).get("dominant_expression", "unknown")])
    w.writerow([])

    w.writerow(["Student Roster"])
    w.writerow(["Student ID", "Label", "Avg Engagement", "Avg Attention", "Overall", "Frames Seen", "Status", "Zone", "Dominant Expression"])
    for s in (analysis or {}).get("students", []):
        w.writerow([
            s.get("student_id"),
            s.get("label"),
            s.get("avg_engagement"),
            s.get("avg_attention"),
            s.get("overall_score"),
            s.get("frames_seen"),
            s.get("dominant_status"),
            s.get("zone"),
            s.get("dominant_expression", "unknown"),
        ])

    w.writerow([])
    w.writerow(["Timeline"])
    w.writerow(["Frame", "Timestamp (s)", "Headcount", "Excluded", "Engagement", "Attention", "Class Score", "Activity", "Expression"])
    for f in (analysis or {}).get("timeline", []):
        w.writerow([
            f.get("frame_index"),
            f.get("timestamp_sec"),
            f.get("headcount"),
            f.get("excluded_count", 0),
            f.get("engagement_score"),
            f.get("attention_score"),
            f.get("class_score"),
            f.get("dominant_activity"),
            f.get("dominant_expression", "unknown"),
        ])

    return buf.getvalue()


def build_html_report(clip: dict[str, Any], analysis: dict[str, Any] | None) -> str:
    title = html.escape(str(clip.get("title") or clip.get("filename") or "Session Report"))
    tags = ", ".join(html.escape(str(t)) for t in (clip.get("tags") or [])) or "None"
    students = (analysis or {}).get("students", [])
    expr_dist = (analysis or {}).get("expression_distribution", {})
    excluded = (analysis or {}).get("excluded_teachers_count", 0)

    expr_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>"
        for k, v in expr_dist.items()
    ) or "<tr><td colspan='2'>No expression data</td></tr>"

    student_rows = "".join(
        f"<tr><td>{html.escape(str(s.get('student_id')))}</td>"
        f"<td>{s.get('avg_engagement')}%</td>"
        f"<td>{s.get('avg_attention')}%</td>"
        f"<td><b>{s.get('overall_score')}%</b></td>"
        f"<td>{html.escape(str(s.get('dominant_status')))}</td>"
        f"<td>{html.escape(str(s.get('dominant_expression', 'unknown')))}</td>"
        f"<td>{html.escape(str(s.get('zone')))}</td>"
        f"<td>{s.get('frames_seen')}</td></tr>"
        for s in students
    ) or "<tr><td colspan='8'>No students tracked</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title} — ClassVision AI Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #111827; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #6b7280; margin-bottom: 24px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .card {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; }}
  .card .k {{ font-size: 12px; color: #6b7280; text-transform: uppercase; }}
  .card .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 28px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; text-align: left; padding: 8px 10px; }}
  th {{ background: #f3f4f6; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 12px; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;cursor:pointer;">Print / Save as PDF</button>
  <h1>{title}</h1>
  <div class="sub">
    File: {html.escape(str(clip.get('filename')))} &middot;
    Subject: {html.escape(str(clip.get('subject') or '—'))} &middot;
    Instructor: {html.escape(str(clip.get('instructor_name') or '—'))} &middot;
    Tags: {tags} &middot;
    Detector: {html.escape(str(clip.get('detector')))}
  </div>
  <div class="grid">
    <div class="card"><div class="k">Class Score</div><div class="v">{clip.get('class_score')}%</div></div>
    <div class="card"><div class="k">Avg Engagement</div><div class="v">{clip.get('avg_engagement_score')}%</div></div>
    <div class="card"><div class="k">Avg Attention</div><div class="v">{clip.get('avg_attention_score')}%</div></div>
    <div class="card"><div class="k">Peak / Avg Headcount</div><div class="v">{clip.get('peak_headcount')} / {clip.get('avg_headcount')}</div></div>
  </div>
  <p><b>Dominant Expression:</b> {html.escape(str((analysis or {}).get('dominant_expression', 'unknown')))} &nbsp;|&nbsp;
     <b>Excluded Teachers/Adults (Heuristic):</b> {excluded} &nbsp;|&nbsp;
     <b>Duration:</b> {clip.get('duration_sec')}s</p>
  <h2>Expression Distribution</h2>
  <table><thead><tr><th>Expression</th><th>Observations</th></tr></thead><tbody>{expr_rows}</tbody></table>
  <h2>Student Roster</h2>
  <table>
    <thead><tr><th>ID</th><th>Engagement</th><th>Attention</th><th>Overall</th><th>Status</th><th>Expression</th><th>Zone</th><th>Frames</th></tr></thead>
    <tbody>{student_rows}</tbody>
  </table>
</body>
</html>"""


def build_json_report(clip: dict[str, Any], analysis: dict[str, Any] | None) -> str:
    return json.dumps({"clip": clip, "analysis": analysis or {}}, indent=2, default=str)
