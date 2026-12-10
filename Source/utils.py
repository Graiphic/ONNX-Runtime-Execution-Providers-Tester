# utils.py — refactor clean & conditional training
import sys
from pathlib import Path
import os
import json
import pkgutil
import importlib
from collections import defaultdict
from uuid import uuid4
from zlib import crc32


import numpy as np
import onnx
import onnx.helper
import onnxruntime as ort

from inference import ATOL, RTOL, capture_tensorrt_partitions, name_targets, read_placement, validate_outputs
from report import (
    generate_report,
    generate_report_aggregated,
    generate_readme_split,
)

# ---------------------------------------------------------------------
# Constants & registries
# ---------------------------------------------------------------------

ONNX_RUNTIME_IR_VERSION = 10
ONNX_OPSET_VERSION = 22

SpecialModelBuilders = {}
SpecialInputGenerators = {}

def _reset_registries():
    SpecialModelBuilders.clear()
    SpecialInputGenerators.clear()

def _reload_ops_package():
    """
    Décharge puis recharge tous les modules du package 'ops'.
    L'import de chaque module ré-enregistrera SpecialModelBuilders/InputGenerators.
    """
    pkg_name = "ops"
    to_delete = [m for m in list(sys.modules.keys()) if m == pkg_name or m.startswith(pkg_name + ".")]
    for m in to_delete:
        del sys.modules[m]
    importlib.invalidate_caches()
    importlib.import_module(pkg_name)
    pkg = sys.modules[pkg_name]
    for _, name, _ in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg_name}.{name}")

def configure_opset(opset: int):
    """
    Met à jour ONNX_OPSET_VERSION puis recharge 'ops/*' pour que les sous-modules
    relisent la constante via `from utils import ONNX_OPSET_VERSION`.
    """
    global ONNX_OPSET_VERSION
    ONNX_OPSET_VERSION = int(opset)
    _reset_registries()
    _reload_ops_package()


# ---------------------------------------------------------------------
# Training availability
# ---------------------------------------------------------------------

def has_ort_training() -> bool:
    """
    Returns True iff onnxruntime-training is available in this environment.
    """
    try:
        import onnxruntime.training as _ortt  # noqa: F401
        import onnxruntime.training.artifacts as _art  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------
# Config inputs (skip / untested)
# ---------------------------------------------------------------------

def load_skip_table(path: str = "skip_nodes.json") -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def load_not_tested_table(path: str = "untested_nodes.json") -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


# ---------------------------------------------------------------------
# EP mapping (folder names)
# ---------------------------------------------------------------------

def map_execution_provider(provider_name: str) -> str:
    mapping = {
        "CPUExecutionProvider": "CPU",
        "CUDAExecutionProvider":       "NVIDIA - CUDA",
        "TensorrtExecutionProvider":   "NVIDIA - TensorRT",
        "OpenVINOExecutionProvider":   "Intel - OpenVINO™",
        "DnnlExecutionProvider":       "Intel - oneDNN",
        "DmlExecutionProvider":        "Windows - DirectML",
        "QNNExecutionProvider":        "Qualcomm - QNN",
        "NnapiExecutionProvider":      "Android - NNAPI",
        "CoreMLExecutionProvider":     "Apple - CoreML",
        "XnnpackExecutionProvider":    "XNNPACK",
        "ROCMExecutionProvider":       "AMD - ROCm",
        "MIGraphXExecutionProvider":   "AMD - MIGraphX",
        "VitisAIExecutionProvider":    "AMD - Vitis AI",
        "AzureExecutionProvider":      "Cloud - Azure",
        "ACLExecutionProvider":        "Arm - ACL",
        "ArmNNExecutionProvider":      "Arm - Arm NN",
        "TVMExecutionProvider":        "Apache - TVM",
        "RknpuExecutionProvider":      "Rockchip - RKNPU",
        "CANNExecutionProvider":       "Huawei - CANN",
    }
    return mapping.get(provider_name, "Unknown")


# ---------------------------------------------------------------------
# Default builders & generators
# ---------------------------------------------------------------------

class FixtureUnavailable(ValueError):
    """The operator needs a fixture beyond the default unary float model."""


def default_model_builder(op_type: str, cfg=None) -> onnx.ModelProto:
    """
    Creates a minimal ONNX model with a single node of type `op_type`.
    Input: tensor 'X' [1,1] float
    Output: 'Y' (shape inferred by ORT)
    """
    if "." in op_type:
        raise FixtureUnavailable("No registered builder for this domain")
    schema = onnx.defs.get_schema(op_type, ONNX_OPSET_VERSION, "")
    if not (schema.min_input <= 1 <= schema.max_input and schema.min_output <= 1 <= schema.max_output):
        raise FixtureUnavailable("The schema does not accept a single input and output")
    if any(attribute.required for attribute in schema.attributes.values()):
        raise FixtureUnavailable("The schema requires attributes")
    dtype = onnx.TensorProto.FLOAT
    inp = onnx.helper.make_tensor_value_info("X", dtype, [1, 1])
    out = onnx.helper.make_tensor_value_info("Y", dtype, None)
    node = onnx.helper.make_node(op_type, [inp.name], [out.name])
    graph = onnx.helper.make_graph([node], f"{op_type}_graph", [inp], [out])
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_operatorsetid("", ONNX_OPSET_VERSION)]
    )
    model.ir_version = ONNX_RUNTIME_IR_VERSION
    return model


def default_input_generator(session: ort.InferenceSession) -> dict:
    """
    Generates random inputs for the given session.
    int64 -> randint; otherwise float32.
    Symbolic dims are replaced with 1.
    """
    feed = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        if inp.type == "tensor(int64)":
            feed[inp.name] = np.random.randint(0, 10, size=shape, dtype=np.int64)
        else:
            feed[inp.name] = np.random.rand(*shape).astype(np.float32)
    return feed


class OpTest:
    """
    Encapsulates building, saving, and running a single-operator ONNX model.
    """

    def __init__(self, op_type: str):
        self.op_type = op_type

    def generate_model(self) -> onnx.ModelProto:
        builder = SpecialModelBuilders.get(self.op_type, default_model_builder)
        previous_rng = np.random.get_state()
        try:
            np.random.seed(crc32(self.op_type.encode("utf-8")))
            return builder(self.op_type)
        finally:
            np.random.set_state(previous_rng)

    def generate_input(self, session: ort.InferenceSession) -> dict:
        gen = SpecialInputGenerators.get(self.op_type, default_input_generator)
        return gen(session)

    def save_model(self, model: onnx.ModelProto, directory: str = "models") -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.op_type}.onnx")
        onnx.save(model, path)
        return path


# ---------------------------------------------------------------------
# Test list loader
# ---------------------------------------------------------------------

def load_ops(path: str):
    """
    Returns two sorted lists:
      - basic_ops: onnx core operators
      - microsoft_ops: custom nodes with prefix 'com.microsoft.'
    Lines empty or starting with '#' are ignored.
    """
    basic_ops, microsoft_ops = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name or name.startswith("#"):
                continue
            (microsoft_ops if name.startswith("com.microsoft.") else basic_ops).append(name)
    return sorted(basic_ops), sorted(microsoft_ops)


# ---------------------------------------------------------------------
# OpenVINO / TensorRT complexification helpers
# ---------------------------------------------------------------------

def complexify_model_for_openvino(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Adds a chain of Mul/And nodes on the first graph input to encourage
    OpenVINO/TensorRT to compile the subgraph fully in its own EP.
    """
    from onnx import helper, TensorProto

    graph = model.graph
    input0 = graph.input[0]
    dtype = input0.type.tensor_type.elem_type
    input_name = input0.name

    # new scalar input
    noise_name = "noise"
    noise_vi = helper.make_tensor_value_info(noise_name, dtype, [])
    graph.input.append(noise_vi)

    numeric_types = {
        TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE,
        TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64,
        TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64,
    }
    op_type = "Mul" if dtype in numeric_types else "And"

    new_nodes = []
    prev_out = None
    for i in range(10):
        in0 = input_name if i == 0 else prev_out
        out_name = f"{op_type.lower()}_{i}"
        node = helper.make_node(op_type, inputs=[in0, noise_name], outputs=[out_name])
        new_nodes.append(node)
        prev_out = out_name

    # rewire first input usages
    for node in graph.node:
        for idx, name in enumerate(node.input):
            if name == input_name:
                node.input[idx] = prev_out

    for node in reversed(new_nodes):
        graph.node.insert(0, node)

    return model


# ---------------------------------------------------------------------
# Training graph injections (kept minimal & local imports)
# ---------------------------------------------------------------------

def add_training_scale(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Injects a trainable scalar (__train_C = 1.0) via a Mul on the first input
    of the first node. Only supports float-like first inputs.
    """
    from onnx import helper, numpy_helper, TensorProto

    g = model.graph
    if not g.node:
        raise ValueError("Empty model.")

    target = g.node[0]
    if not target.input:
        raise ValueError(f"Node {target.op_type} has no editable input.")

    original = target.input[0]
    inp_vi = next((i for i in g.input if i.name == original), None)
    if inp_vi is None:
        # we only handle raw graph inputs as first input for training injection
        raise ValueError(f"Cannot find graph.input for '{original}'.")

    elem_type = inp_vi.type.tensor_type.elem_type
    float_types = {
        onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16, onnx.TensorProto.DOUBLE
    }
    if elem_type not in float_types:
        raise NotImplementedError(
            f"Training scaling unsupported for non-float first input (got {onnx.TensorProto.DataType.Name(elem_type)})."
        )

    scale_name = "__train_C"
    g.initializer.extend([numpy_helper.from_array(np.array(1.0, dtype=np.float32), scale_name)])

    mul_out = f"{original}_scaled"
    mul_node = helper.make_node("Mul", [original, scale_name], [mul_out])

    # rewire target first input
    target.input[0] = mul_out
    # insert Mul at the beginning
    g.node.insert(0, mul_node)

    # prune graph.input that are actually initializers
    init_names = {init.name for init in g.initializer}
    new_inputs = [vi for vi in g.input if vi.name not in init_names]
    del g.input[:]
    g.input.extend(new_inputs)

    # ensure base opset is present
    if "" not in {op.domain for op in model.opset_import}:
        model.opset_import.extend([helper.make_operatorsetid("", ONNX_OPSET_VERSION)])
    return model


# ---------------------------------------------------------------------
# Training Excel (SUCCESS/FAIL/SKIPPED only)
# ---------------------------------------------------------------------

def write_training_results_to_excel(results, filename="training_results.xlsx"):
    """
    results: list[(op, status, msg)] where status can be "OK", "FAIL ...", "SKIPPED", etc.
    Produces an Excel file with a table and a pie chart sheet (SUCCESS/FAIL/SKIPPED).
    """
    from collections import Counter
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill
    from openpyxl.chart import Reference
    from openpyxl.chart.pie_chart import PieChart
    from openpyxl.chart.series import DataPoint, GraphicalProperties
    from openpyxl.chart.label import DataLabelList
    from openpyxl.drawing.colors import ColorChoice
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Training Results"
    ws.append(["Operator", "Status", "Message"])

    green = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    red   = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    gray  = PatternFill(start_color="EEEEEE", end_color="EEEEEE", fill_type="solid")   # SKIPPED
    blue  = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")   # NOT_TESTED

    def bucket(s):
        if s.startswith("OK") or s == "SUCCESS":
            return "SUCCESS"
        if s.startswith("NOT_TESTED") or s.startswith("NOT TESTED"):
            return "NOT_TESTED"
        if s.startswith("SKIPPED"):
            return "SKIPPED"
        return "FAIL"


    counts = Counter()
    for op, status, msg in results:
        ws.append([op, status, msg])
        b = bucket(status)
        counts[b] += 1
        fill = green if b == "SUCCESS" else red if b == "FAIL" else blue if b == "NOT_TESTED" else gray
        for c in ws[ws.max_row]:
            c.fill = fill

    # autosize
    for col in range(1, 4):
        max_len = max(len(str(cell.value)) for cell in ws[get_column_letter(col)] if cell.value)
        ws.column_dimensions[get_column_letter(col)].width = min(max_len + 2, 100)

    # Pie sheet
    ws_data = wb.create_sheet("Data_PieChart")
    ws_data.append(["Category", "Count", "Percentage"])
    ordered = ["SUCCESS", "FAIL", "SKIPPED", "NOT_TESTED"]  # <<< 4 catégories
    total = sum(counts.values()) or 1
    for k in ordered:
        c = counts.get(k, 0)
        p = round(100 * c / total, 1)
        ws_data.append([k, c, p])

    color_map = {"SUCCESS": "00AA44", "FAIL": "FF0000", "SKIPPED": "CCCCCC", "NOT_TESTED": "4D7CFE"}
    chart = PieChart()
    chart.title = "Training Status Distribution"
    chart.width = 20
    chart.height = 12
    chart.legend.position = "r"

    cats = Reference(ws_data, min_col=1, min_row=2, max_row=1 + len(ordered))
    vals = Reference(ws_data, min_col=2, min_row=2, max_row=1 + len(ordered))
    chart.add_data(vals, titles_from_data=False)
    chart.set_categories(cats)

    series = chart.series[0]
    for i, k in enumerate(ordered, start=2):
        c = counts.get(k, 0)
        if c == 0:
            continue
        dp = DataPoint(idx=i-2)
        dp.graphicalProperties = GraphicalProperties(solidFill=color_map[k])
        series.dPt.append(dp)

    chart.dataLabels = DataLabelList()
    chart.dataLabels.showPercent = True
    ws.add_chart(chart, "E2")

    wb.save(filename)
    print(f"📊 Training Excel saved: {filename}")


# ---------------------------------------------------------------------
# Training runner (isolated imports inside)
# ---------------------------------------------------------------------

def _run_training_for_provider(
    provider: str,
    ops_to_test: list,
    models_dir: str,
    base_output_dir: str,
    artifacts_root: str,
    inference_outcome_map: dict | None = None,  # <<< renommé / tri-état
):
    """
    Minimal 1-step training per op by injecting 'Scale' (Mul with __train_C).
    Only runs on CPU/CUDA if onnxruntime-training is present.
    Returns:
      results: list[(op, status, msg)]
      status_map: dict[op] -> "SUCCESS" | "FAIL" | "SKIPPED"
    """
    # provider filter first
    if provider not in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        return [], {}

    # env availability
    if not has_ort_training():
        return [], {}

    # late imports (only if available)
    from onnx import TensorProto
    import onnxruntime as ort
    import onnxruntime.training.artifacts as artifacts
    from onnxruntime.training.api import Module, CheckpointState, Optimizer

    # Local definition to avoid import at module-import time
    try:
        import onnxruntime.training.onnxblock as onnxblock

        class FirstOutputMSELoss(onnxblock.Block):
            def __init__(self, target_name: str = "target"):
                super().__init__()
                self._mse = onnxblock.loss.MSELoss()
                self._target = target_name
            def build(self, first_output_name, *other_output_names):
                return self._mse(first_output_name, target_name=self._target)
    except Exception as e:
        print(f"[training] onnxblock not available: {e}")
        return [], {}

    os.makedirs(artifacts_root, exist_ok=True)
    device = "cuda" if provider == "CUDAExecutionProvider" else "cpu"

    results = []
    status_map = {}
    skip_ops = {"GRU", "LSTM"}  # explicit RNN skip

    def _force_output_shapes(model: onnx.ModelProto, outputs: list):
        """
        Patch graph.output shapes explicitly based on a sample run outputs.
        """
        def _set(vi, shp):
            vi.type.tensor_type.elem_type = vi.type.tensor_type.elem_type or TensorProto.FLOAT
            vi.type.tensor_type.ClearField("shape")
            for d in shp:
                dim = vi.type.tensor_type.shape.dim.add()
                if d is None:
                    dim.dim_param = "unk"
                else:
                    dim.dim_value = int(d)

        if len(model.graph.output) == len(outputs):
            for vi, arr in zip(model.graph.output, outputs):
                if not vi.type.tensor_type.HasField("shape"):
                    _set(vi, arr.shape)

    for op in ops_to_test:
        if op in skip_ops:
            results.append((op, "NOT_TESTED", "Not tested because it crash python kernel"))
            status_map[op] = "NOT_TESTED"
            continue
        # 2.2) Si l’inférence a échoué pour cet op, on n’essaie PAS le training
        if inference_outcome_map is not None:
            outcome = inference_outcome_map.get(op, "FAIL")
        if outcome == "FAIL":
            results.append((op, "SKIPPED", "Training not attempted: inference FAIL"))
            status_map[op] = "SKIPPED"
            continue
        if outcome == "SUCCESS_WITH_FALLBACK":
            results.append((op, "SKIPPED", "Training not attempted: inference FALLBACK"))
            status_map[op] = "SKIPPED"
            continue

        tester = OpTest(op)

        # 1) build base + inject scale
        try:
            base_model = tester.generate_model()
            model = add_training_scale(base_model)
            # infer sample output shapes on CPU
            tmp_sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            feed_shape = tester.generate_input(tmp_sess)
            outs = tmp_sess.run(None, feed_shape)
            _force_output_shapes(model, outs)
            onnx.save(model, os.path.join(models_dir, f"{op}_train.onnx"))
        except NotImplementedError as e:
            results.append((op, "FAIL not implemented", f"{e}"))
            status_map[op] = "FAIL"
            continue
        except Exception as e:
            results.append((op, "FAIL model gen", f"{e}"))
            status_map[op] = "FAIL"
            continue

        # 2) artifacts & single step
        try:
            art_dir = os.path.join(artifacts_root, op)
            os.makedirs(art_dir, exist_ok=True)

            loss_block = FirstOutputMSELoss(target_name="target")
            artifacts.generate_artifacts(
                model=model,
                requires_grad=["__train_C"],
                loss=loss_block,
                optimizer=artifacts.OptimType.AdamW,
                artifact_directory=art_dir,
            )

            module = Module(
                train_model_uri=os.path.join(art_dir, "training_model.onnx"),
                eval_model_uri=os.path.join(art_dir, "eval_model.onnx"),
                state=CheckpointState.load_checkpoint(os.path.join(art_dir, "checkpoint")),
                device=device,
            )

            # create feed
            inf_sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            inputs = tester.generate_input(inf_sess)
            predicted = inf_sess.run(None, inputs)[0].astype(np.float32)

            # detect expected non-initializer inputs for training_model
            train_model = onnx.load(os.path.join(art_dir, "training_model.onnx"))
            init_names = {init.name for init in train_model.graph.initializer}
            expected_inputs = [i.name for i in train_model.graph.input if i.name not in init_names]

            # find target name (prefer ...::target or 'target'; otherwise 1st unknown)
            target_name = None
            for cand in expected_inputs:
                if cand.endswith("::target") or cand == "target":
                    target_name = cand
                    break
            if target_name is None:
                for cand in expected_inputs:
                    if cand not in inputs:
                        target_name = cand
                        break

            feed_dict = dict(inputs)
            if target_name:
                feed_dict[target_name] = predicted

            ordered = [feed_dict[n] for n in expected_inputs if n in feed_dict]

            optimizer = Optimizer(os.path.join(art_dir, "optimizer_model.onnx"), module)
            module.train()
            module(*ordered)
            optimizer.step()
            module.lazy_reset_grad()

            results.append((op, "OK", "Training step completed"))
            status_map[op] = "SUCCESS"

        except Exception as e:
            msg = str(e)
            # All failures are reported as FAIL (you decided to merge NOT IMPLEMENTED into FAIL visually)
            results.append((op, "FAIL training", msg))
            status_map[op] = "FAIL"

    # write training Excel per provider folder
    xlsx_path = os.path.join(base_output_dir, f"training_{provider}.xlsx")
    write_training_results_to_excel(results, filename=xlsx_path)
    return results, status_map


# ---------------------------------------------------------------------
# Main test runner (inference + reports + optional training)
# ---------------------------------------------------------------------

def run_inference_case(model, targets, provider, profile_prefix, make_feed, optimized_path=None):
    profile_prefix = Path(profile_prefix).resolve()
    optimized_path = Path(optimized_path).resolve() if optimized_path is not None else None
    with capture_tensorrt_partitions(provider) as partition_dir:
        return _run_inference_case(model, targets, provider, profile_prefix, make_feed, optimized_path, partition_dir)


def _run_inference_case(model, targets, provider, profile_prefix, make_feed, optimized_path, partition_dir):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_prefix)
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 4
    if optimized_path is not None:
        options.optimized_model_filepath = str(optimized_path)
    if provider == "DmlExecutionProvider":
        options.enable_mem_pattern = False

    providers = [provider]
    if provider == "OpenVINOExecutionProvider":
        providers = [(provider, {"device_type": "CPU"})]
    elif provider == "TensorrtExecutionProvider":
        providers = [(provider, {"trt_dump_subgraphs": "True"}), "CUDAExecutionProvider", "CPUExecutionProvider"]

    result = {"target_nodes": targets, "executed": False}
    stage = "session creation"
    try:
        session = ort.InferenceSession(model.SerializeToString(), options, providers=providers)
        session.disable_fallback()
        result["session_providers"] = session.get_providers()
        if provider not in result["session_providers"]:
            result["status"] = "NOT TESTED (requested provider failed to initialize)"
            session.end_profiling()
            return result

        try:
            stage = "generate_input"
            feed = dict(make_feed(session))
            callback = feed.pop("__iobinding__", None)
            result["inputs"] = {
                name: {"dtype": str(value.dtype), "shape": list(value.shape)}
                for name, value in feed.items() if isinstance(value, np.ndarray)
            }
            stage = "run"
            actual = callback(session) if callback else session.run(None, feed)
            result["executed"] = True
            result["validation"] = validate_outputs(model, None if callback else feed, actual)
        finally:
            result["profile"] = session.end_profiling()
    except Exception as error:
        result["status"] = f"FAIL {stage}: {error}"
        return result

    try:
        result.update(read_placement(result["profile"], targets, provider, model=model, partition_dir=partition_dir))
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.update(placement="UNKNOWN", profile_error=str(error))

    validation = result["validation"]["result"]
    placement = result["placement"]
    if validation == "MISMATCH":
        result["status"] = "FAIL (reference output mismatch)"
    elif placement == "UNKNOWN":
        result["status"] = "UNKNOWN (target attribution unproven)"
    elif validation == "UNVERIFIED":
        result["status"] = f"UNVERIFIED ({placement})"
    else:
        result["status"] = {"DIRECT": "SUCCESS", "FALLBACK": "SUCCESS WITH FALLBACK", "MIXED": "MIXED"}[placement]
    return result


def run_tests_and_generate_reports(
    provider: str = "DnnlExecutionProvider",
    test_file: str = "test.txt",
    profiling_dir: str = "profiling",
    models_dir: str = "models",
    enable_training: bool = False,
):
    """Run inference for the selected provider and optionally run legacy training."""
    if provider == "OpenVINOExecutionProvider":
        try:
            import onnxruntime.tools.add_openvino_win_libs as ov_utils
            ov_utils.add_openvino_libs_to_path()
        except ImportError:
            print(f"[warn] OpenVINO helper not found for provider '{provider}'.")

    profiling_dir = Path(profiling_dir) / uuid4().hex[:12]
    profiling_dir.mkdir(parents=True)
    skip_table = load_skip_table()
    untested_table = load_not_tested_table()
    skip_list = set(skip_table.get("ALL", [])) | set(skip_table.get(provider, []))
    untested_list = set(untested_table.get("ALL", [])) | set(untested_table.get(provider, []))

    import ops
    for _, name, _ in pkgutil.iter_modules(ops.__path__):
        importlib.import_module(f"ops.{name}")

    basic_ops, microsoft_ops = load_ops(test_file)
    ops_to_test = basic_ops + microsoft_ops
    missing_fixtures = set()
    if Path(test_file).resolve() == Path(__file__).with_name("test.txt").resolve():
        schemas = {schema.name for schema in onnx.defs.get_all_schemas_with_history()
                   if schema.domain == "" and schema.since_version <= ONNX_OPSET_VERSION}
        missing_fixtures = {
            name for name in schemas.difference(basic_ops)
            if not onnx.defs.get_schema(name, ONNX_OPSET_VERSION, "").deprecated
        }
        ops_to_test = sorted(set(basic_ops) | missing_fixtures) + microsoft_ops
    cases = []
    skip_optimized = provider in {"OpenVINOExecutionProvider", "TensorrtExecutionProvider", "DnnlExecutionProvider"}

    for index, op in enumerate(ops_to_test):
        case = {"operator": op}
        cases.append(case)
        if op in skip_list:
            case["status"] = "SKIPPED (known crash)"
            continue
        if op in untested_list:
            case["status"] = "NOT TESTED (model unavailable)"
            continue
        if op in missing_fixtures:
            case["status"] = "NOT TESTED (no repository fixture)"
            continue

        tester = OpTest(op)
        try:
            model = tester.generate_model()
            targets = name_targets(model, op)
            imports = {entry.domain or "ai.onnx": entry.version for entry in model.opset_import}
            if op.startswith("com.microsoft.") and "ai.onnx" not in imports:
                model.opset_import.append(onnx.helper.make_opsetid("", ONNX_OPSET_VERSION))
                imports["ai.onnx"] = ONNX_OPSET_VERSION
            case.update(opset_imports=imports, ir_version=model.ir_version)
            if imports.get("ai.onnx") != ONNX_OPSET_VERSION:
                case["status"] = "NOT TESTED (fixture uses a different model opset)"
                continue
            if not op.startswith("com.microsoft."):
                schema = onnx.defs.get_schema(op, ONNX_OPSET_VERSION, "")
                case["schema_since_version"] = schema.since_version
                if schema.deprecated:
                    case["status"] = "NOT TESTED (schema is deprecated in this model opset)"
                    continue
            case["model"] = tester.save_model(model, directory=models_dir)
        except onnx.defs.SchemaError as error:
            case["status"] = f"NOT TESTED (no schema in requested model opset: {error})"
            continue
        except FixtureUnavailable as error:
            case["status"] = f"NOT TESTED (fixture unavailable: {error})"
            continue
        except Exception as error:
            case["status"] = f"FAIL generate_model: {error}"
            continue

        case["input_seed"] = crc32(op.encode("utf-8"))
        np.random.seed(case["input_seed"])
        optimized_path = None if skip_optimized else Path(models_dir) / f"{op}_optimized.onnx"
        profile_prefix = profiling_dir / f"{index}_{op}"
        case.update(run_inference_case(model, targets, provider, profile_prefix, tester.generate_input, optimized_path))

        if provider in {"OpenVINOExecutionProvider", "TensorrtExecutionProvider"} and case.get("placement") in {"FALLBACK", "MIXED"}:
            try:
                complex_model = onnx.ModelProto()
                complex_model.CopyFrom(model)
                complexify_model_for_openvino(complex_model)
                onnx.save(complex_model, Path(models_dir) / f"{op}_complex.onnx")

                def complex_feed(session):
                    feed = dict(tester.generate_input(session))
                    ref = feed[model.graph.input[0].name]
                    feed["noise"] = np.array(1, dtype=ref.dtype)
                    return feed

                np.random.seed(case["input_seed"])
                case["complexification"] = run_inference_case(
                    complex_model, targets, provider, f"{profile_prefix}_complex", complex_feed,
                )
            except Exception as error:
                case["complexification"] = {"status": f"FAIL complexification: {error}"}

    project_root = Path(__file__).resolve().parent.parent
    base_output_dir = project_root / f"opset_{ONNX_OPSET_VERSION}" / map_execution_provider(provider)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    with (base_output_dir / "inference.json").open("w", encoding="utf-8") as stream:
        json.dump({
            "model_opset": ONNX_OPSET_VERSION,
            "provider": provider,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "ort_build": ort.get_build_info(),
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "validation_tolerance": {"rtol": RTOL, "atol": ATOL},
            "cases": cases,
        }, stream, indent=2, ensure_ascii=False)

    results = [(c["operator"], provider, ",".join(c.get("providers", [])), c["status"]) for c in cases]
    print(f"Profiles written to {profiling_dir}")
    generate_report(results, provider, base_output_dir, models_dir)
    generate_report_aggregated(results, provider, base_output_dir, models_dir)

    training_status_map = None
    if enable_training and provider in {"CPUExecutionProvider", "CUDAExecutionProvider"}:
        if has_ort_training():
            inference_outcome_map = {
                c["operator"]: {"DIRECT": "SUCCESS", "FALLBACK": "SUCCESS_WITH_FALLBACK", "MIXED": "SUCCESS_WITH_FALLBACK"}.get(c.get("placement"), "FAIL")
                for c in cases if not c["status"].startswith("FAIL")
            }
            _, training_status_map = _run_training_for_provider(
                provider=provider,
                ops_to_test=ops_to_test,
                models_dir=models_dir,
                base_output_dir=base_output_dir,
                artifacts_root=base_output_dir / "training_artifacts",
                inference_outcome_map=inference_outcome_map,
            )
        else:
            print(f"[warn] Training requested but unavailable for {provider} in this environment.")

    generate_readme_split(
        results, provider, base_output_dir, training_status_map=training_status_map,
        opset_version=ONNX_OPSET_VERSION, inference_cases=cases,
    )


def run_all_providers_and_generate_reports(
    test_file: str = "test.txt",
    base_profiling_dir: str = "profiling",
    base_models_dir: str = "models",
    enable_training: bool = False,
):
    """
    Detects available providers and runs the test suite (inference + optional training) for each.
    """
    providers = ort.get_available_providers()
    if not providers:
        print("No ONNXRuntime execution providers found.")
        return

    for provider in providers:
        profiling_dir = os.path.join(base_profiling_dir, provider)
        models_dir = os.path.join(base_models_dir, provider)
        print(f"\n=== Running tests with provider: {provider} ===")
        run_tests_and_generate_reports(
            provider=provider,
            test_file=test_file,
            profiling_dir=profiling_dir,
            models_dir=models_dir,
            enable_training=enable_training,
        )

# === ADD: exécution ciblée sur une liste d'EP et une liste d'opsets ===
def run_selected_providers_and_generate_reports(
    providers_to_run: list[str],
    test_file: str = "test.txt",
    base_profiling_dir: str = "profiling",
    base_models_dir: str = "models",
    opsets: list[int] = (22,),
    enable_training: bool = False,
):
    """
    Exécute la suite pour une sélection d'EP (noms ORT exacts) et pour N opsets.
    - Sans modifier les builders ops/* : on commute l'opset via configure_opset()
    """
    available = set(ort.get_available_providers())
    to_run = [p for p in providers_to_run if p in available]
    missing = [p for p in providers_to_run if p not in available]
    if missing:
        print(f"[warn] Skipping unavailable providers: {missing}")

    if not to_run:
        print("[info] No matching providers to run in this environment.")
        return

    for opset in opsets:
        print(f"\n=== Configure opset={opset} ===")
        configure_opset(opset)
        for provider in to_run:
            profiling_dir = os.path.join(base_profiling_dir, f"opset_{opset}", provider)
            models_dir = os.path.join(base_models_dir, f"opset_{opset}", provider)
            os.makedirs(profiling_dir, exist_ok=True)
            os.makedirs(models_dir, exist_ok=True)
            print(f"\n=== Running tests with provider: {provider} (opset={opset}) ===")
            run_tests_and_generate_reports(
                provider=provider,
                test_file=test_file,
                profiling_dir=profiling_dir,
                models_dir=models_dir,
                enable_training=enable_training,
            )
