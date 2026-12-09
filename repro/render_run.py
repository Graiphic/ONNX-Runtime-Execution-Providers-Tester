"""Render the journal from a typed run as an English provider README."""

import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.parse import quote


COLORS = {"DIRECT_VALIDATED": "00AA44", "FALLBACK_VALIDATED": "FFAA00", "MIXED_VALIDATED": "D98932",
          "UNATTRIBUTED_VALIDATED": "777777", "UNVERIFIED": "5074A8", "OUTPUT_MISMATCH": "DC3333",
          "SESSION_ERROR": "D63F3F", "EXECUTION_ERROR": "D63F3F", "PROCESS_TERMINATED": "D63F3F",
          "FIXTURE_TIMEOUT": "D63F3F"}


def badge(status):
    text = status.replace("_", " ")
    return f"![{text}](https://img.shields.io/badge/{quote(text)}-{COLORS.get(status, '7777CC')}?style=flat&logoColor=white)"


def operator_link(name):
    if name.startswith("com.microsoft."):
        return f"[`{name}`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#{name})"
    return f"[`{name}`](https://onnx.ai/onnx/operators/onnx__{name}.html)"


def render(directory):
    manifest = json.loads((directory / "environment.json").read_bytes())
    journal = (directory / "results.jsonl").read_bytes()
    if not journal.endswith(b"\n"):
        raise ValueError("The result journal is empty or ends with an incomplete row")
    rows = [json.loads(line) for line in journal.splitlines()]
    if any(row.get("run_sha256") != manifest["run_sha256"] for row in rows) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The result journal contains foreign or duplicate rows")
    sections = [
        f"# ONNXRuntime Test Results — Provider: `{manifest['provider']}`", "", "## Test Methodology", "",
        "The runner records target node placement separately from numerical output validation.", "",
        "## Environment and Installation Details", "",
        f"- **Model opset:** {manifest['opset']}", f"- **ONNX version:** {manifest['onnx']}",
        f"- **ONNXRuntime version:** {manifest['onnxruntime']}", f"- **Graph optimization:** `{manifest['graph_optimization_level']}`", "",
    ]
    for domain, heading in [(False, "Basic ONNX Nodes"), (True, "Microsoft Custom Nodes")]:
        sections.extend([f"## {heading}", "", "| ONNX Node | Fixture | Inference |", "| --- | --- | --- |"])
        selected = [row for row in rows if row["operator"].startswith("com.microsoft.") == domain]
        for row in sorted(selected, key=lambda item: (item["operator"], item["id"])):
            sections.append(f"| {operator_link(row['operator'])} | `{row['id'].partition(':')[2]}` | {badge(row['status'])} |")
        if not selected:
            sections.append("| — | No fixtures in this run | — |")
        sections.extend(["", "### Inference Summary", "", f"- **Cases listed:** {len(selected)}"])
        for status, amount in sorted(Counter(row["status"] for row in selected).items()):
            sections.append(f"- **{status}:** {amount}")
        sections.append("")
    sections.extend(["## README Generation", "", "[Run environment](./environment.json) · [Per-fixture evidence](./results.jsonl)", ""])
    (directory / "README.md").write_text("\n".join(sections), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    render(parser.parse_args().run)
