"""Placement-only counts for the campaign dashboards."""

from collections import Counter
from html import escape
import json
from pathlib import Path
from urllib.parse import quote


PLACEMENT_COLUMNS = ("On target", "Fallback", "Unconfirmed")
PLACEMENT_START = "<!-- BEGIN PLACEMENT SUMMARY -->"
PLACEMENT_END = "<!-- END PLACEMENT SUMMARY -->"


def placement_bucket(case):
    """Classify a completed inference using its recorded attribution."""
    if case.get("executed"):
        placement = case.get("placement")
        if placement == "DIRECT":
            return "On target"
        if placement in {"FALLBACK", "MIXED"}:
            return "Fallback"
    return "Unconfirmed"


def summarize_placement(cases):
    counts = Counter(placement_bucket(case) for case in cases)
    total = sum(counts.values())
    return [total, *(f"{counts[label]} ({counts[label] / total:.1%})" if total else "—" for label in PLACEMENT_COLUMNS)]


def render_opset_placement(opset_dir):
    """Render the two operator domains from structured first-pass evidence."""
    reports = [
        (path.parent.name, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(Path(opset_dir).glob("*/inference.json"))
    ]
    if not reports:
        return ""
    lines = [
        PLACEMENT_START,
        "<p>Counts come from the first inference pass. Percentages use all listed cases in each domain. "
        "<strong>On target</strong> means a completed run attributed entirely to the requested provider. "
        "<strong>Fallback</strong> includes runs with some or all compute on another provider. "
        "<strong>Unconfirmed</strong> includes runs without proven placement or a completed inference. "
        "Each provider report gives the numerical checks and individual outcomes.</p>",
    ]
    headers = ("Execution Provider", "ORT", "Listed", *PLACEMENT_COLUMNS)
    for domain, custom in (("ONNX Core Operators", False), ("Microsoft Custom Operators", True)):
        lines.extend((
            "",
            f"<h3>{domain}</h3>",
            "",
            '<table border="1" cellpadding="6" cellspacing="0">',
            "  <thead>",
            "    <tr>" + "".join(f"<th>{header}</th>" for header in headers) + "</tr>",
            "  </thead>",
            "  <tbody>",
        ))
        for name, report in reports:
            cases = [case for case in report["cases"] if case["operator"].startswith("com.microsoft.") == custom]
            provider_link = f'<a href="./{quote(name)}/" target="_blank">{escape(name)}</a>'
            cells = (provider_link, escape(report["onnxruntime"]), *summarize_placement(cases))
            lines.append("    <tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
        lines.extend(("  </tbody>", "</table>"))
    return "\n".join((*lines, PLACEMENT_END))
