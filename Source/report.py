# report.py

import os
import re
import subprocess
from datetime import datetime
import openpyxl
from openpyxl.styles import PatternFill, Border, Side
from openpyxl.chart import Reference
from openpyxl.chart.pie_chart import PieChart
from openpyxl.chart.series import DataPoint, GraphicalProperties
from openpyxl.chart.label import DataLabelList
from openpyxl.drawing.colors import ColorChoice
from openpyxl.utils import get_column_letter
from openpyxl.chart.layout import Layout, ManualLayout
from collections import Counter
import onnx
import onnxruntime as ort
import platform
import urllib.parse



try:
    import cpuinfo  # To get a more readable CPU name
except ImportError:
    cpuinfo = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


INFERENCE_COLORS = {
    "SUCCESS": "00AA44",
    "FALLBACK": "FFAA00",
    "MIXED": "CC7700",
    "UNVERIFIED": "7788AA",
    "UNKNOWN": "DEDEDE",
    "NOT TESTED": "4D7CFE",
    "SKIPPED": "CCCCCC",
    "FAIL": "FF0000",
}


def inference_bucket(status):
    if status.startswith("SUCCESS WITH FALLBACK"):
        return "FALLBACK"
    return next((label for label in INFERENCE_COLORS if status.startswith(label)), "UNKNOWN")


# --------------------------------------------------
# Excel Report Generation: Detailed (non-aggregated)
# --------------------------------------------------

def generate_report(results, provider, profiling_dir, models_dir):
    """
    Generates an Excel file report_{provider}.xlsx from the `results` list.
    Status categories handled:
      - SUCCESS
      - SUCCESS (via decomposition)
      - SUCCESS WITH FALLBACK
      - SUCCESS WITH FALLBACK (via decomposition)
      - UNKNOWN (no Node event)
      - NOT TESTED
      - SKIPPED
      - FAIL
    """

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Report"
    ws.append(["op", "provider", "used_provider", "status"])

    for row in results:
        op_name, provider_used, used_provider, status = row
        display_status = "SUCCESS" if status.startswith("SUCCESS (with complexification)") else status
        ws.append([op_name, provider_used, used_provider or "", display_status])
        ws.cell(row=ws.max_row, column=4).fill = PatternFill("solid", fgColor=INFERENCE_COLORS[inference_bucket(status)])

    for col_idx in range(1, 5):
        max_len = max(len(str(cell.value)) for cell in ws[get_column_letter(col_idx)] if cell.value)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 2, 80)

    border = Border(left=Side(style="thin"), right=Side(style="thin"),
                    top=Side(style="thin"), bottom=Side(style="thin"))
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row, min_col=1, max_col=4):
        for cell in row:
            cell.border = border

    counter = Counter(inference_bucket(status) for _, _, _, status in results)

    ws_data = wb.create_sheet("Data_PieChart")
    ws_data.append(["Category", "Count", "Percentage"])
    total = sum(counter.values()) or 1

    ordered_keys = list(INFERENCE_COLORS)
    for key in ordered_keys:
        count = counter.get(key, 0)
        percent = round(100 * count / total, 1)
        ws_data.append([key, count, percent])

    ws_data.cell(row=ws_data.max_row + 1, column=1, value="Report generated on")
    ws_data.cell(row=ws_data.max_row, column=2, value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    for col_idx in range(1, 4):
        max_len = max(len(str(cell.value)) for cell in ws_data[get_column_letter(col_idx)] if cell.value)
        ws_data.column_dimensions[get_column_letter(col_idx)].width = max_len + 2

    chart = PieChart()
    chart.title = "Status Distribution"
    chart.width = 20
    chart.height = 12
    chart.legend.position = 'r'

    cats = Reference(ws_data, min_col=1, min_row=2, max_row=len(ordered_keys) + 1)
    vals = Reference(ws_data, min_col=2, min_row=2, max_row=len(ordered_keys) + 1)
    chart.add_data(vals, titles_from_data=False)
    chart.set_categories(cats)

    series = chart.series[0]
    for idx, key in enumerate(ordered_keys):
        dp = DataPoint(idx=idx, spPr=GraphicalProperties(solidFill=ColorChoice(srgbClr=INFERENCE_COLORS[key])))
        series.dPt.append(dp)

    chart.dataLabels = DataLabelList()
    chart.dataLabels.showPercent = True
    chart.plot_area.layout = Layout(manualLayout=ManualLayout(x=0.00, y=0.20, w=0.50, h=0.60))
    ws.add_chart(chart, "F2")

    report_path = os.path.join(profiling_dir, f"report_{provider}.xlsx")
    wb.save(report_path)
    print("Report generated:", report_path)
    print(f" • Optimized models are in '{models_dir}/'")


# --------------------------------------------------
# Excel Report Generation: Aggregated
# --------------------------------------------------

def generate_report_aggregated(results, provider, profiling_dir, models_dir):
    """
    Generates an Excel file report_{provider}_aggregated.xlsx from the `results` list.
    Aggregated categories:
      - SUCCESS
      - SUCCESS WITH FALLBACK
      - UNKNOWN (no Node event)
      - NOT TESTED
      - SKIPPED
      - FAIL
    """

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Report"
    ws.append(["op", "provider", "used_provider", "status"])

    for row in results:
        op_name, provider_used, used_provider, status = row
        display_status = "SUCCESS" if status.startswith("SUCCESS (with complexification)") else status
        ws.append([op_name, provider_used, used_provider or "", display_status])
        ws.cell(row=ws.max_row, column=4).fill = PatternFill("solid", fgColor=INFERENCE_COLORS[inference_bucket(status)])

    for col_idx in range(1, 5):
        max_len = max(len(str(cell.value)) for cell in ws[get_column_letter(col_idx)] if cell.value)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 2, 80)

    border = Border(left=Side(style="thin"), right=Side(style="thin"),
                    top=Side(style="thin"), bottom=Side(style="thin"))
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row, min_col=1, max_col=4):
        for cell in row:
            cell.border = border

    counter_agg = Counter(inference_bucket(status) for _, _, _, status in results)

    ws_data = wb.create_sheet("Data_PieChart")
    ws_data.append(["Category", "Count", "Percentage"])

    ordered_keys = list(INFERENCE_COLORS)
    total_agg = sum(counter_agg.values()) or 1
    for key in ordered_keys:
        count = counter_agg.get(key, 0)
        percent = round(100 * count / total_agg, 1)
        ws_data.append([key, count, percent])

    ts_row = ws_data.max_row + 1
    ws_data.cell(row=ts_row, column=1, value="Report generated on")
    ws_data.cell(row=ts_row, column=2, value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    for col_idx in range(1, 4):
        max_len = max(len(str(cell.value)) for cell in ws_data[get_column_letter(col_idx)] if cell.value)
        ws_data.column_dimensions[get_column_letter(col_idx)].width = max_len + 2

    chart = PieChart()
    chart.title = "Status Distribution (aggregated)"
    chart.width = 20
    chart.height = 12
    chart.legend.position = 'r'

    cats = Reference(ws_data, min_col=1, min_row=2, max_row=len(ordered_keys) + 1)
    vals = Reference(ws_data, min_col=2, min_row=2, max_row=len(ordered_keys) + 1)
    chart.add_data(vals, titles_from_data=False)
    chart.set_categories(cats)

    series = chart.series[0]
    for idx, key in enumerate(ordered_keys):
        dp = DataPoint(idx=idx, spPr=GraphicalProperties(solidFill=ColorChoice(srgbClr=INFERENCE_COLORS[key])))
        series.dPt.append(dp)

    chart.dataLabels = DataLabelList()
    chart.dataLabels.showPercent = True
    chart.plot_area.layout = Layout(manualLayout=ManualLayout(x=0.00, y=0.20, w=0.50, h=0.60))
    ws.add_chart(chart, "F2")

    report_path = os.path.join(profiling_dir, f"report_{provider}_aggregated.xlsx")
    wb.save(report_path)

    print("Aggregated report generated:", report_path)
    print(f" • Optimized models are in '{models_dir}/'")



# --------------------------------------------------
# Utility functions to retrieve cuDNN and TensorRT versions
# --------------------------------------------------

def parse_cudnn_header(header_path):
    """
    Reads the cudnn_version.h or cudnn.h file and extracts CUDNN_MAJOR, CUDNN_MINOR, CUDNN_PATCHLEVEL.
    Returns "X.Y.Z" if found, otherwise None.
    """
    try:
        with open(header_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return None

    major = re.search(r"#define\s+CUDNN_MAJOR\s+(\d+)", content)
    minor = re.search(r"#define\s+CUDNN_MINOR\s+(\d+)", content)
    patch = re.search(r"#define\s+CUDNN_PATCHLEVEL\s+(\d+)", content)
    if major and minor and patch:
        return f"{major.group(1)}.{minor.group(1)}.{patch.group(1)}"
    return None


def get_cudnn_version():
    """
    Searches multiple possible locations to find cudnn_version.h or cudnn.h under the CUDA toolkit
    and returns the version formatted as "X.Y.Z" if found.
    """
    cuda_candidates = []

    # 1) If CUDA_PATH is set, add it
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env:
        cuda_candidates.append(cuda_env)
        # If CUDA_PATH ends with "vX.Y", also check the parent directory
        if os.path.basename(cuda_env).lower().startswith("v"):
            cuda_candidates.append(os.path.dirname(cuda_env))

    # 2) Standard installation path under Program Files on Windows
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    default_root = os.path.join(prog_files, "NVIDIA GPU Computing Toolkit", "CUDA")
    cuda_candidates.append(default_root)

    # 3) Iterate through each candidate directory to detect cudnn_version.h or cudnn.h
    for base in cuda_candidates:
        if not os.path.isdir(base):
            continue

        # 3.a) Check if base/include contains cudnn_version.h or cudnn.h
        include_dir = os.path.join(base, "include")
        if os.path.isdir(include_dir):
            for filename in ("cudnn_version.h", "cudnn.h"):
                path_h = os.path.join(include_dir, filename)
                if os.path.isfile(path_h):
                    version = parse_cudnn_header(path_h)
                    if version:
                        return version

        # 3.b) Otherwise, search each subdirectory (e.g., v11.8, v12.5, etc.)
        for sub in os.listdir(base):
            sub_include = os.path.join(base, sub, "include")
            if not os.path.isdir(sub_include):
                continue
            for filename in ("cudnn_version.h", "cudnn.h"):
                path_h = os.path.join(sub_include, filename)
                if os.path.isfile(path_h):
                    version = parse_cudnn_header(path_h)
                    if version:
                        return version

    return "Unknown"


def get_tensorrt_version():
    """
    Attempts to call 'trtexec' to retrieve the TensorRT version.
    - If 'trtexec' prints a string like 'TensorRT.trtexec [TensorRT v100900]',
      extract '100900' and convert it to '10.9.0'.
    - If 'trtexec --version' already returns 'TensorRT v10.9.0', return '10.9.0' directly.
    - On error or if nothing is found, return 'Unknown'.
    """
    # Allow either a dot or a space between "TensorRT" and "trtexec"
    version_pattern = re.compile(r"TensorRT[.\s]+trtexec\s+\[TensorRT\s+v([\d\.]+)\]", re.IGNORECASE)

    def normalize(raw: str) -> str:
        # If the string already contains dots, return it as-is
        if "." in raw:
            return raw
        # If it's a 6-digit number like "100900", split into major, minor, patch
        if raw.isdigit() and len(raw) == 6:
            major = int(raw[0:2])
            minor = int(raw[2:4])
            patch = int(raw[4:6])
            return f"{major}.{minor}.{patch}"
        return raw

    try:
        # 1) Call "trtexec" without check=True to allow non-zero return codes
        proc = subprocess.run(
            ["trtexec"],
            capture_output=True,
            text=True
        )
        output = proc.stdout + proc.stderr

        match = version_pattern.search(output)
        if match:
            return normalize(match.group(1))

        # 2) If not found, try with "--version"
        proc2 = subprocess.run(
            ["trtexec", "--version"],
            capture_output=True,
            text=True
        )
        output2 = proc2.stdout + proc2.stderr
        match2 = version_pattern.search(output2)
        if match2:
            return normalize(match2.group(1))

    except FileNotFoundError:
        return "Unknown"
    except Exception:
        return "Unknown"

    return "Unknown"


# --------------------------------------------------
# Main function to generate the README in English
# --------------------------------------------------


def generate_readme_split(results, provider, output_dir, training_status_map=None, opset_version=None, inference_cases=()):

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    onnx_ver = onnx.__version__
    ort_ver = ort.__version__

    try:
        cpu_name = cpuinfo.get_cpu_info().get("brand_raw", platform.processor())
    except Exception:
        cpu_name = platform.processor() or "Unknown"

    gpu_list = []
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True)
        gpu_list = [g.strip() for g in res.stdout.strip().split("\n") if g.strip()]
    except Exception:
        pass

    cuda_version = "Unknown"
    try:
        res = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if "release" in line:
                cuda_version = line.split("release")[-1].split(",")[0].strip()
                break
    except Exception:
        pass

    cudnn_version = get_cudnn_version()
    trt_version = get_tensorrt_version()

    install_cmd = {
        "CUDAExecutionProvider": "pip install onnxruntime-gpu",
        "OpenVINOExecutionProvider": "pip install onnxruntime-openvino",
        "DmlExecutionProvider": "pip install onnxruntime-directml",
        "TensorrtExecutionProvider": "pip install onnxruntime-gpu  # Also install the compatible TensorRT and CUDA libraries",
        "DnnlExecutionProvider": "manual build from source (oneDNN included, no pre-install needed)"
    }
    install_info = install_cmd.get(provider, "Installation method not specified")

    def summarize(subset, tag):
        counts = Counter(inference_bucket(status) for _, _, _, status in subset)
        total = len(subset)
        pie_path = os.path.join(output_dir, f"stats_{provider}_{tag}.png")

        fig, ax = plt.subplots(figsize=(6, 6))
        labels = [f"{k}: {counts[k]}" for k in counts]
        colors = ["#" + INFERENCE_COLORS[k] for k in counts]

        if total > 0:
            ax.pie(counts.values(), labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
            ax.axis('equal')
        else:
            ax.text(0.5, 0.5, "No nodes tested", ha='center', va='center', fontsize=12, color='gray')
            ax.axis('off')

        plt.savefig(pie_path, bbox_inches="tight")
        plt.close(fig)

        return counts, total, pie_path
    
    def summarize_training_subset(status_map, subset_ops, tag):
        """
        Filtre status_map sur subset_ops et génère un camembert (SUCCESS/FAIL/SKIPPED).
        NOT IMPLEMENTED est agrégé dans FAIL. Retourne (counts, total, png_path).
        """
        if not status_map or not subset_ops:
            return None, 0, None

        from collections import Counter
        import matplotlib.pyplot as plt

        def bucket(s):
            if s is None:
                return "SKIPPED"  # prudence si absence
            if s.startswith("OK") or s == "SUCCESS":
                return "SUCCESS"
            if s.startswith("NOT TESTED") or s.startswith("NOT_TESTED"):
                return "NOT_TESTED"
            if s.startswith("SKIPPED"):
                return "SKIPPED"
            # NOT IMPLEMENTED + autres => FAIL
            return "FAIL"

        # filtre sur le sous-ensemble
        filtered = {k: v for k, v in status_map.items() if k in subset_ops}
        if not filtered:
            return None, 0, None

        counter = Counter(bucket(v) for v in filtered.values())
        total = sum(counter.values()) or 1

        ordered = ["SUCCESS", "FAIL", "SKIPPED", "NOT_TESTED"]
        labels = [f"{k}: {counter.get(k, 0)}" for k in ordered if counter.get(k, 0) > 0]
        values = [counter.get(k, 0) for k in ordered if counter.get(k, 0) > 0]
        colors_map = {
            "SUCCESS": "#00AA44",
            "FAIL": "#FF0000",
            "SKIPPED": "#CCCCCC",
            "NOT_TESTED": "#4D7CFE",
        }
        colors = [colors_map[k] for k in ordered if counter.get(k, 0) > 0]

        pie_path = os.path.join(output_dir, f"training_stats_{provider}_{tag}.png")

        fig, ax = plt.subplots(figsize=(6, 6))
        if sum(values) > 0:
            ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
            ax.axis('equal')
        else:
            ax.text(0.5, 0.5, "No training results", ha='center', va='center', fontsize=12, color='gray')
            ax.axis('off')
        plt.savefig(pie_path, bbox_inches="tight")
        plt.close(fig)

        return counter, total, pie_path

    def _doc_link(op_name: str) -> str:
        # Microsoft Contrib: ancre GitHub = nom exact, ex: #com.microsoft.Attention
        if op_name.startswith("com.microsoft."):
            return f"https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#{op_name}"
        # ONNX core
        return f"https://onnx.ai/onnx/operators/onnx__{op_name}.html"

    def render_section(title, subset, tag):
        has_training = training_status_map is not None
        if has_training:
            lines = [f"## {title}", "", "| ONNX Node | Inference | Training |", "|:---------:|:---------:|:--------:|"]
        else:
            lines = [f"## {title}", "", "| ONNX Node | Inference |", "|:---------:|:---------:|"]
    
        def badge(label):
            color = {
                "SUCCESS": "00AA44",
                "FALLBACK": "FFAA00",
                "MIXED": "CC7700",
                "UNVERIFIED": "7788AA",
                "FAIL": "FF0000",
                "NOT TESTED": "7777CC",
                "SKIPPED": "999999",
                "UNKNOWN": "AAAAAA",
                "OK": "00AA44",
                "NOT IMPLEMENTED": "7777CC"
            }.get(label, "000000")
            return f"![{label}](https://img.shields.io/badge/{label.replace(' ', '%20')}-{color}?style=flat&logoColor=white)"
    
        for op_name, _, _, status in subset:
            exec_badge = badge(inference_bucket(status))
            link = _doc_link(op_name)
    
            if has_training:
                t_raw = training_status_map.get(op_name)
                if t_raw is None:
                    t_label = "SKIPPED"  # ex: pas de training pour cet EP → SKIPPED par défaut
                else:
                    if t_raw.startswith("OK") or t_raw == "SUCCESS":
                        t_label = "SUCCESS"
                    elif t_raw.startswith("NOT TESTED") or t_raw.startswith("NOT_TESTED"):
                        t_label = "NOT TESTED"
                    elif t_raw.startswith("SKIPPED"):
                        t_label = "SKIPPED"
                    elif t_raw.startswith("NOT IMPLEMENTED"):
                        t_label = "FAIL"
                    elif t_raw.startswith("FAIL"):
                        t_label = "FAIL"
                    else:
                        t_label = "UNKNOWN"

                t_badge = badge(t_label)
                lines.append(f"| [`{op_name}`]({link}) | {exec_badge} | {t_badge} |")
            else:
                lines.append(f"| [`{op_name}`]({link}) | {exec_badge} |")
    
        counts, total, pie_path = summarize(subset, tag)
        names = {op_name for op_name, _, _, _ in subset}
        completed = sum(bool(c.get("executed")) for c in inference_cases if c["operator"] in names)
        labels = {
            "SUCCESS": "Executable directly (SUCCESS)",
            "FALLBACK": "Executable via FALLBACK",
            "MIXED": "MIXED",
            "UNVERIFIED": "UNVERIFIED",
            "UNKNOWN": "UNKNOWN (target attribution unproven)",
            "NOT TESTED": "NOT TESTED",
            "SKIPPED": "SKIPPED",
            "FAIL": "FAIL",
        }
        lines += [
            "",
            "### Inference Summary",
            f"- **Cases listed:** {total}",
            f"- **Cases with completed execution:** {completed}",
            *(f"- **{label}:** {counts[key]} ({100 * counts[key] / max(total, 1):.1f}%)"
              for key, label in labels.items()),
            "",
            f"![Pie Chart](./{os.path.basename(pie_path)})",
            ""
        ]
        return lines


    basic_results = [r for r in results if not r[0].startswith("com.microsoft.")]
    ms_results = [r for r in results if r[0].startswith("com.microsoft.")]

    os.makedirs(output_dir, exist_ok=True)
    lines = []
    lines.append(f"# ONNXRuntime Test Results — Provider: `{provider}`\n")
    lines.append(f"**Test Date:** {now}\n")
    # --- Test Methodology (split: Inference / Training) ---
    lines.append("## Test Methodology\n")
    
    lines += [
        "### Inference",
        "The report checks the named target node in the ORT profile with graph optimizations enabled. "
        "`SUCCESS` requires validated outputs and all observed compute on the target provider. "
        "`MIXED` and `FALLBACK` require validated outputs and show where compute ran. "
        "`UNVERIFIED` means placement was observed and output validation was unavailable. "
        "`UNKNOWN` means the profile did not prove target attribution.",
        "",
        "The [case evidence](./inference.json) records model imports, input types and shapes, the profile, "
        "and the result against the ONNX ReferenceEvaluator. Alternate OpenVINO and TensorRT graphs have "
        "their own results in the same file.",
        "",
    ]
    if training_status_map is not None:
        lines += ["### Training", "The optional legacy training check records completion of one optimization step.", ""]


    lines.append("### Test Configuration\n")
    lines.append(f"- **Model ONNX opset:** {opset_version}")
    lines.append("- **Operator schema and IR version:** Recorded per case in `inference.json`.")
    lines.append("- **Input coverage:** The existing fixtures generally exercise one configuration per operator, often `float32`.\n")

    lines.append("## Environment and Installation Details\n")
    lines.append(f"- **ONNX version:** {onnx_ver}")
    lines.append(f"- **ONNXRuntime version:** {ort_ver}")
    lines.append(f"- **Target provider:** {provider}")
    lines.append(f"- **Installation command:**\n```bash\n{install_info}\n```")
    lines.append("### Hardware and Software Versions\n")
    lines.append(f"- **CPU:** {cpu_name}")
    if provider in ["CUDAExecutionProvider", "TensorrtExecutionProvider"] and gpu_list:
        lines.append(f"- **GPU(s):** {', '.join(gpu_list)}")
        lines.append(f"- **CUDA version:** {cuda_version}")
        lines.append(f"- **cuDNN version:** {cudnn_version}")
        if provider == "TensorrtExecutionProvider":
            lines.append(f"- **TensorRT version:** {trt_version}")
    lines.append("")

    lines += render_section("Basic ONNX Nodes", basic_results, "basic")
    
    # --- Training summary pour Basic ONNX Nodes ---
    if training_status_map:
        basic_ops_names = [op_name for (op_name, _, _, _) in basic_results]
        tr_counts, tr_total, tr_pie = summarize_training_subset(training_status_map, basic_ops_names, "basic")
        if tr_counts:
            s_ok    = tr_counts.get("SUCCESS", 0)
            s_fail  = tr_counts.get("FAIL", 0)
            s_skip  = tr_counts.get("SKIPPED", 0)
            s_nt    = tr_counts.get("NOT_TESTED", 0)
            
            rel_pie = f"./{os.path.basename(tr_pie)}" if tr_pie else None
            
            lines += [
                "### Training Summary",
                f"- **Total nodes tested :** {tr_total}",
                f"- **SUCCESS:** {s_ok}",
                f"- **FAIL:** {s_fail}",
                f"- **SKIPPED (inférence FAIL|FALLBACK / no attempt):** {s_skip}",
                f"- **NOT TESTED (GRU/LSTM because it crash python kernel):** {s_nt}",
                f"![Pie Chart]({rel_pie})" if rel_pie else "",
                ""
            ]

    lines += render_section("Microsoft Custom Nodes", ms_results, "ms")
    
    # --- Training summary pour Microsoft Custom Nodes ---
    if training_status_map:
        ms_ops_names = [op_name for (op_name, _, _, _) in ms_results]
        tr_counts, tr_total, tr_pie = summarize_training_subset(training_status_map, ms_ops_names, "ms")
        if tr_counts:
            s_ok    = tr_counts.get("SUCCESS", 0)
            s_fail  = tr_counts.get("FAIL", 0)
            s_skip  = tr_counts.get("SKIPPED", 0)
            s_nt    = tr_counts.get("NOT_TESTED", 0)
            
            rel_pie = f"./{os.path.basename(tr_pie)}" if tr_pie else None
            
            lines += [
                "### Training Summary",
                f"- **Total nodes tested :** {tr_total}",
                f"- **SUCCESS:** {s_ok}",
                f"- **FAIL:** {s_fail}",
                f"- **SKIPPED (inférence FAIL|FALLBACK / no attempt):** {s_skip}",
                f"- **NOT TESTED (GRU/LSTM because it crash python kernel):** {s_nt}",
                f"![Pie Chart]({rel_pie})" if rel_pie else "",
                ""
            ]

    skipped = [op for op, _, _, st in results if "SKIPPED" in st]
    not_tested = [op for op, _, _, st in results if st.startswith("NOT TESTED")]

    if not_tested:
        lines.append("## Nodes not tested\n")
        lines.append("These nodes couldn't be tested due to lack of valid minimal ONNX model.\n")
        lines.append(", ".join(f"`{n}`" for n in sorted(not_tested)))
        lines.append("")
    if skipped:
        lines.append("### Nodes skipped due to runtime errors\n")
        lines.append(", ".join(f"`{n}`" for n in sorted(skipped)))
        lines.append("")

    lines.append("## README Generation\n")
    lines.append("This file was generated automatically by `report.py`.\n")
    lines.append("- Generated ONNX models: `models/<provider>/`")
    lines.append("- Profiling JSON files: `profiling/<provider>/`")
    lines.append("- Scripts: `main.py`, `report.py`, `utils.py`, `ops/*`")
    lines.append("_End of README_")

    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Split README written to: {readme_path}")


def generate_full_readme_for_opset(opset: int):
    """
    Génère un README global **par opset** dans:
        <project_root>/opset_{opset}/README.md
    en agrégeant les README de chaque EP dans:
        <project_root>/opset_{opset}/<EP>/README.md
    """
    import urllib.parse
    source_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(source_dir)
    opset_dir    = os.path.join(project_root, f"opset_{opset}")
    output_path  = os.path.join(opset_dir, "README.md")

    if not os.path.isdir(opset_dir):
        print(f"[WARN] opset dir not found: {opset_dir}")
        return

    # --- Compteurs d'une section (ordonnés) ---
    # On inclut UNKNOWN dans le total (comme dans les README d’EP)
    regex = {
        "SUCCESS": re.compile(r"\*\*Executable directly \(SUCCESS\):\*\*\s*(\d+)", re.IGNORECASE),
        "SUCCESS (with complexification)": re.compile(r"\*\*Executable directly \(SUCCESS with complexification\):\*\*\s*(\d+)", re.IGNORECASE),
        "FALLBACK": re.compile(r"\*\*Executable via FALLBACK:\*\*\s*(\d+)", re.IGNORECASE),
        "UNKNOWN": re.compile(r"\*\*UNKNOWN(?: \([^)]*\))?:\*\*\s*(\d+)", re.IGNORECASE),
        "MIXED": re.compile(r"\*\*MIXED:\*\*\s*(\d+)", re.IGNORECASE),
        "UNVERIFIED": re.compile(r"\*\*UNVERIFIED:\*\*\s*(\d+)", re.IGNORECASE),
        "NOT TESTED": re.compile(r"\*\*NOT TESTED:\*\*\s*(\d+)", re.IGNORECASE),
        "SKIPPED": re.compile(r"\*\*SKIPPED:\*\*\s*(\d+)", re.IGNORECASE),
        "FAIL": re.compile(r"\*\*FAIL:\*\*\s*(\d+)", re.IGNORECASE),
    }

    def parse_section(readme: str, title: str) -> tuple[Counter, int | None]:
        """
        Extrait les compteurs d'inférence UNIQUEMENT depuis le bloc '### Statistics'
        à l'intérieur de la section '## {title}'.
        On évite ainsi de compter les lignes du bloc '### Training Summary (...)'.
        """
        # 1) isole la section H2 exacte
        h2_pat = re.compile(rf"^##\s+{re.escape(title)}\s*$", re.IGNORECASE | re.MULTILINE)
        m = h2_pat.search(readme)
        if not m:
            return Counter(), None
        sec_start = m.end()
        nxt_h2 = re.search(r"^##\s+", readme[sec_start:], re.MULTILINE)
        sec_end = sec_start + (nxt_h2.start() if nxt_h2 else 0) if nxt_h2 else len(readme)
        section = readme[sec_start:sec_end]
    
        # 2) à l'intérieur, isole le sous-bloc '### Statistics'
        h3_stats = re.compile(r"^###\s+(Inference Summary|Statistics)\s*$", re.IGNORECASE | re.MULTILINE)
        ms = h3_stats.search(section)
        if not ms:
            return Counter(), None
        st_start = ms.end()
        nxt_h3_or_h2 = re.search(r"^(###|##)\s+", section[st_start:], re.MULTILINE)
        st_end = st_start + (nxt_h3_or_h2.start() if nxt_h3_or_h2 else 0) if nxt_h3_or_h2 else len(section)
        stats_block = section[st_start:st_end]
    
        # 3) compte les catégories dans ce bloc uniquement
        completed = re.search(r"\*\*Cases with completed execution:\*\*\s*(\d+)", stats_block)
        counts = Counter({key: sum(map(int, pat.findall(stats_block))) for key, pat in regex.items()})
        return counts, int(completed.group(1)) if completed else None


    # --- Training : on ne l’affiche que pour CPU / CUDA, et séparément Basic/MS ---
    tr_re_total   = re.compile(r"\*\*Total nodes tested.*?:\*\*\s*(\d+)", re.IGNORECASE)
    tr_re_success = re.compile(r"\*\*SUCCESS:\*\*\s*(\d+)", re.IGNORECASE)

    def slice_training_block(readme: str, header_text: str) -> str:
        # 1) Essai strict: "### Training Summary (Basic|Microsoft)"
        pat = re.compile(rf"^###\s+Training Summary\s*\({re.escape(header_text)}\)\s*$",
                         re.IGNORECASE | re.MULTILINE)
        m = pat.search(readme)
        if m:
            start = m.end()
            nxt = re.search(r"^###\s+", readme[start:], re.MULTILINE)
            end = start + (nxt.start() if nxt else 0) if nxt else len(readme)
            return readme[m.start():end]
    
        # 2) Fallback: chercher dans la section H2 correspondante un "### Training Summary" générique
        h2_pat = re.compile(rf"^##\s+{re.escape(header_text)}\s*$", re.IGNORECASE | re.MULTILINE)
        mh2 = h2_pat.search(readme or "")
        if not mh2:
            return ""
        sec_start = mh2.end()
        nxt_h2 = re.compile(r"^##\s+", re.MULTILINE).search(readme, sec_start)
        sec_end = nxt_h2.start() if nxt_h2 else len(readme)
        section = readme[sec_start:sec_end]
    
        h3_pat = re.compile(r"^###\s+Training Summary\s*$", re.IGNORECASE | re.MULTILINE)
        mh3 = h3_pat.search(section)
        if not mh3:
            return ""
        st = mh3.end()
        nxt = re.compile(r"^(###|##)\s+", re.MULTILINE).search(section, st)
        ed = nxt.start() if nxt else len(section)
        return section[mh3.start():ed]


    def parse_training_counts(readme: str, kind: str) -> tuple[int, int]:
        header = "Basic ONNX Nodes" if kind == "basic" else "Microsoft Custom Nodes"
        block = slice_training_block(readme or "", header)
        if not block:
            return (0, 0)
        mt, ms = tr_re_total.search(block), tr_re_success.search(block)
        tot  = int(mt.group(1)) if mt else 0
        succ = int(ms.group(1)) if ms else 0
        if tot < succ:
            tot = succ
        return succ, tot

    # --- EP folders ---
    ep_folders = sorted(
        d for d in os.listdir(opset_dir)
        if os.path.isdir(os.path.join(opset_dir, d))
        and os.path.isfile(os.path.join(opset_dir, d, "README.md"))
    )

    rows_basic, rows_ms = [], []

    columns = ("SUCCESS", "FALLBACK", "MIXED", "UNVERIFIED", "UNKNOWN", "FAIL", "NOT TESTED", "SKIPPED")

    def fmt_row(counts, completed):
        total = sum(counts.values())
        counts["SUCCESS"] += counts["SUCCESS (with complexification)"]

        def percent(amount):
            return f"{amount} ({100 * amount / total:.1f}%)" if total else "—"

        return [str(total), percent(completed) if completed is not None else "—", *(percent(counts[key]) for key in columns)]

    for ep in ep_folders:
        path = os.path.join(opset_dir, ep, "README.md")
        with open(path, encoding="utf-8") as f:
            content = f.read()

        for rows, title, kind in (
            (rows_basic, "Basic ONNX Nodes", "basic"),
            (rows_ms, "Microsoft Custom Nodes", "ms"),
        ):
            success, total = parse_training_counts(content, kind)
            training = f"{success} ({100 * success / total:.1f}%)" if total else None
            counts, completed = parse_section(content, title)
            rows.append((ep, fmt_row(counts, completed), training))

    def write_table(out, title, rows):
        has_training = any(training is not None for _, _, training in rows)
        out.write(f"<h3>{title}</h3>\n")
        headers = ("Execution Provider", "Listed", "Returned outputs", *columns, *(("TRAINING",) if has_training else ()))
        out.write('<table border="1" cellpadding="6" cellspacing="0">\n<thead><tr>')
        out.write("".join(f"<th>{header}</th>" for header in headers))
        out.write("</tr></thead>\n<tbody>\n")
        for ep, cells, training in rows:
            ep_link = f'<a href="./{urllib.parse.quote(ep)}/" target="_blank">{ep}</a>'
            out.write(f"<tr><td>{ep_link}</td>")
            out.write("".join(f"<td>{cell}</td>" for cell in cells))
            if has_training:
                out.write(f"<td>{training or '—'}</td>")
            out.write("</tr>\n")
        out.write("</tbody></table>\n")

    # Ecriture du README d’opset
    with open(output_path, "w", encoding="utf-8") as out:
        out.write(f"""<div style="font-family:Arial, sans-serif; line-height:1.6; max-width:900px; margin:auto; padding:20px;">

<p align="center">
  <img src="https://github.com/microsoft/onnxruntime/raw/main/docs/images/ONNX_Runtime_logo_dark.png" alt="ONNX Runtime Logo" width="320"/>
</p>

<h1>ONNX Runtime — EP Coverage (Opset {opset})</h1>

<h2>🧪 What’s Tested</h2>
<ul>
  <li>Each ONNX operator is tested in isolation across all available EPs.</li>
  <li>Outcomes include direct success, fallback, mixed placement, unverified outputs, unknown attribution and failures.</li>
  <li>Per-EP datasets include logs, optional optimized models, and a README with details.</li>
</ul>

<h2>📐 How’s Tested</h2>
<h3>Inference</h3>
<p>
  Minimal one-node ONNX model per op. A small “complexification” (e.g., extra <code>Mul</code>/<code>And</code>)
  can be added to trigger some compilers (OpenVINO/TensorRT) and reveal actual EP coverage.
</p>
<p>
  The provider reports specify the runtime version, hardware and validation criteria used for each run.
  Historical reports can use earlier success criteria.
</p>

<h2>📦 EPs with results in this opset</h2>
<ul>
""")
        for ep in ep_folders:
            out.write(f'<li><a href="./{urllib.parse.quote(ep)}/" target="_blank">{ep}</a></li>\n')
        out.write("</ul>\n")

        out.write("""<p>
  Both operator tables use the same verdicts and percentages use the number of listed cases in that domain.
  <code>Returned outputs</code> includes all completed inferences. In current reports, <code>SUCCESS</code> requires
  validated outputs and direct attribution. A case that returns outputs without a reference is <code>UNVERIFIED</code>.
  An executed TensorRT kernel can identify its target through the dumped partition. Missing attribution remains <code>UNKNOWN</code>.
</p>
""")
        write_table(out, "ONNX Core Operators", rows_basic)
        write_table(out, "Microsoft Custom Operators", rows_ms)

        out.write("""
<h2>🧭 Related Tools</h2>
<p>
  For a complementary and more aggregated perspective on backend compliance, we encourage you to also visit the official 
  <a href="https://onnx.ai/backend-scoreboard/" target="_blank"><strong>ONNX Backend Scoreboard</strong></a>.
</p>
<p>
  While the Scoreboard provides a high-level view of backend support based on ONNX's internal test suite, our initiative focuses 
  on operator-level validation and runtime behavior analysis — especially fallback detection — across Execution Providers. 
  Together, both efforts help build a clearer, more actionable picture of ONNX Runtime capabilities.
</p>

<h2>🤝 Maintainer</h2>
<p>
  This project is maintained by <strong><a href="https://graiphic.io/" target="_blank">Graiphic</a></strong> 
  as part of the <a href="https://graiphic.io/download/" target="_blank"><strong>SOTA</strong></a> initiative.
</p>
<p>
  We welcome collaboration, community feedback, and open contribution to make ONNX Runtime stronger and more widely adopted.
</p>

<p style="margin-top:20px;">
  📬 <strong>Contact:</strong> <a href="mailto:contact@graiphic.io">contact@graiphic.io</a><br>
  🌐 <strong>Website:</strong> <a href="https://graiphic.io/" target="_blank">graiphic.io</a><br>
  🧠 <strong>Learn more about SOTA:</strong> <a href="https://graiphic.io/download/" target="_blank">graiphic.io/download</a>
</p>


</div>""")

    print(f"Full README (opset {opset}) written to: {output_path}")



def generate_full_readme(opsets: list[int] | None = None):
    """
    Compat : si `opsets` est fourni -> génère un README dans chaque 'opset_<N>/'.
    Sinon, auto-découvre tous les dossiers 'opset_*'.
    """
    source_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(source_dir)

    if opsets is None:
        opsets = []
        for d in sorted(os.listdir(project_root)):
            if d.startswith("opset_"):
                try:
                    opsets.append(int(d.split("_", 1)[1]))
                except Exception:
                    pass

    for opset in sorted(set(opsets)):
        generate_full_readme_for_opset(opset)


def generate_root_readme():
    """
    Génère un README **global** à la racine du repo (Execution Providers Tester/README.md)
    en conservant toutes les sections de l'ancien README global SAUF :
      - 'Currently Supported Execution Providers'
      - 'Summary of ONNX Execution Provider Results'
    Un court paragraphe renvoie vers 'opset_*/README.md' pour les détails.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path  = os.path.join(project_root, "README.md")

    with open(output_path, "w", encoding="utf-8") as out:
        out.write(f"""<div style="font-family:Arial, sans-serif; line-height:1.6; max-width:900px; margin:auto; padding:20px;">

<p align="center">
  <img src="https://github.com/microsoft/onnxruntime/raw/main/docs/images/ONNX_Runtime_logo_dark.png" alt="ONNX Runtime Logo" width="320"/>
</p>

<h1>Welcome to the ONNX Runtime – Execution Provider Coverage Tester</h1>

<p>
  This open source initiative, led by <strong><a href="https://graiphic.io/" target="_blank">Graiphic</a></strong>, provides 
  a detailed, real-world coverage map of ONNX operator support for each <strong>Execution Provider (EP)</strong> in 
  <strong><a href="https://github.com/microsoft/onnxruntime" target="_blank">ONNX Runtime</a></strong>.
</p>

<p>
  It is part of our broader effort to democratize AI deployment through 
  <a href="https://graiphic.io/download/" target="_blank"><strong>SOTA</strong></a> — 
  an ONNX-native orchestration framework designed for engineers, researchers, and industrial use cases.
</p>

<h2>🎯 Project Objectives</h2>
<ul>
  <li>Systematically test and report ONNX operator coverage per Execution Provider.</li>
  <li>Deliver up-to-date insights to guide industrial and academic ONNX Runtime adoption.</li>
  <li>Help developers, maintainers, and hardware vendors prioritize missing or broken operator support.</li>
</ul>

<h2>🧪 What’s Tested</h2>
<ul>
  <li>Each ONNX operator is tested in isolation using a minimal single-node model.</li>
  <li>Outcomes include direct success, fallback, mixed placement, unverified outputs, unknown attribution and failures.</li>
  <li>Per-EP datasets include logs, optimized models (when applicable), and a README.</li>
</ul>

<h2>📐 Inference methodology</h2>
<p>
  Each run targets an ONNX opset at the model level. ONNX resolves the schema revision of each operator from the
  model's imports. Fixtures with incompatible imports are listed separately from executable cases.
</p>
<p>
  ORT profiling tracks each named target node and the providers that ran the graph. The ONNX ReferenceEvaluator checks
  output types, shapes and values on supported fixtures. A case requires both attribution and validation to count as a
  direct success. Each provider report links to the placement and validation evidence for individual cases.
</p>
<p>
  Inference is the default. The separate legacy training check is opt-in via <code>--training</code> on eligible builds.
  Existing fixtures generally cover one input configuration per operator.
</p>
<h3>Running a coverage pass</h3>
<p>
  Install <code>onnx[reference]</code>, the ORT wheel for the target provider, openpyxl and matplotlib in an isolated Python environment.
  In the <code>Source</code> folder, run the following command after making the GPU runtime libraries available.
</p>
<pre><code>python main.py --eps CUDAExecutionProvider --opsets 28 22 20</code></pre>
<p>
  The runner checks each requested model opset before testing operators. An opset the installed runtime cannot load
  is reported as blocked, and other accepted opsets can still run. Coverage results stay tied to the package and provider
  reported for that run.
</p>

<p><em>For detailed results and EP lists, please navigate to the per-opset dashboards:</em></p>
<ul>
""")
        # liste des dossiers opset_*/ existants
        for d in sorted(os.listdir(project_root)):
            if d.startswith("opset_") and os.path.isdir(os.path.join(project_root, d)):
                out.write(f'  <li><a href="./{d}/" target="_blank">{d}</a></li>\n')

        out.write("""</ul>

<h2>🧭 Related Tools</h2>
<p>
  For a complementary and more aggregated perspective on backend compliance, we encourage you to also visit the official 
  <a href="https://onnx.ai/backend-scoreboard/" target="_blank"><strong>ONNX Backend Scoreboard</strong></a>.
</p>
<p>
  While the Scoreboard provides a high-level view of backend support based on ONNX's internal test suite, our initiative focuses 
  on operator-level validation and runtime behavior analysis — especially fallback detection — across Execution Providers. 
  Together, both efforts help build a clearer, more actionable picture of ONNX Runtime capabilities.
</p>

<h2>🤝 Maintainer</h2>
<p>
  This project is maintained by <strong><a href="https://graiphic.io/" target="_blank">Graiphic</a></strong> 
  as part of the <a href="https://graiphic.io/download/" target="_blank"><strong>SOTA</strong></a> initiative.
</p>
<p>
  We welcome collaboration, community feedback, and open contribution to make ONNX Runtime stronger and more widely adopted.
</p>

<p style="margin-top:20px;">
  📬 <strong>Contact:</strong> <a href="mailto:contact@graiphic.io">contact@graiphic.io</a><br>
  🌐 <strong>Website:</strong> <a href="https://graiphic.io/" target="_blank">graiphic.io</a><br>
  🧠 <strong>Learn more about SOTA:</strong> <a href="https://graiphic.io/download/" target="_blank">graiphic.io/download</a>
</p>

</div>""")

    print(f"Global root README written to: {output_path}")
