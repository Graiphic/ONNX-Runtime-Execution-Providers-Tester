"""Run typed fixtures and record provider placement separately from numerical validation."""

import argparse
import base64
import ctypes
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
import time

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort

from inference import ATOL, RTOL, capture_tensorrt_partitions, check_model_opset, compare_outputs, name_targets, read_placement
from microsoft_reference import microsoft_reference
from numerical_tolerance import absolute_tolerance, single_operator
from typed_fixtures import decode_value
from typed_state import canonical_json, digest_bytes, lock_output, prepare_output, read_manifest, write_atomic
from utils import load_skip_table


SOURCE = Path(__file__).resolve().parent
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"
OPENVINO = "OpenVINOExecutionProvider"
DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"
NATIVE_NUMPY_TYPES = {TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BOOL, TensorProto.STRING,
                      TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64,
                      TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64}
LOW_FLOAT_NAMES = {"bfloat16", "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz", "float8_e8m0fnu", "float4_e2m1fn"}
DXGI_DEVICE_ERRORS = {"887a0005": "DXGI_ERROR_DEVICE_REMOVED", "887a0006": "DXGI_ERROR_DEVICE_HUNG",
                      "887a0007": "DXGI_ERROR_DEVICE_RESET", "887a0020": "DXGI_ERROR_DRIVER_INTERNAL_ERROR"}


class BindingUnavailable(ValueError):
    """The Python API cannot transfer this fixture's tensor or container types."""


def bound_session_run(session, model, feeds):
    binding = session.io_binding()
    storage = []
    for value in model.graph.input:
        if not value.type.HasField("tensor_type"):
            raise BindingUnavailable("Typed I/O binding requires tensor inputs")
        dtype = value.type.tensor_type.elem_type
        array = np.asarray(feeds[value.name])
        if dtype == TensorProto.STRING:
            raise BindingUnavailable("Mixed string and non-native tensor types require the normal Python runner")
        tensor = numpy_helper.from_array(array)
        if not tensor.HasField("raw_data"):
            raise BindingUnavailable(f"No packed tensor buffer for {value.name}")
        data = np.frombuffer(tensor.raw_data, dtype=np.uint8)
        # A zero-element tensor still needs an address accepted by the binding API.
        if not data.size:
            data = np.empty(1, dtype=np.uint8)
        storage.append(data)
        binding.bind_input(value.name, "cpu", 0, dtype, array.shape, data.ctypes.data)
    for value in model.graph.output:
        if not value.type.HasField("tensor_type") or value.type.tensor_type.elem_type == TensorProto.STRING:
            raise BindingUnavailable("Typed I/O binding requires numeric tensor outputs")
        binding.bind_output(value.name, "cpu")

    session.run_with_iobinding(binding)
    outputs = []
    for value in binding.get_outputs():
        if not value.is_tensor() or value.device_name() != "cpu":
            raise BindingUnavailable("The runtime did not return a CPU tensor buffer")
        if value.element_type() in NATIVE_NUMPY_TYPES:
            outputs.append(value.numpy())
            continue
        size = value.tensor_size_in_bytes()
        pointer = value.data_ptr()
        if size and not pointer:
            raise BindingUnavailable("The runtime returned a null output pointer")
        contents = ctypes.string_at(pointer, size) if size else b""
        tensor = TensorProto(data_type=value.element_type(), dims=value.shape(), raw_data=contents)
        outputs.append(numpy_helper.to_array(tensor))
    return outputs


def needs_typed_binding(model):
    def has_non_native_tensor(typ):
        kind = typ.WhichOneof("value")
        if kind == "tensor_type":
            return typ.tensor_type.elem_type not in NATIVE_NUMPY_TYPES
        if kind in {"sequence_type", "optional_type"}:
            return has_non_native_tensor(getattr(typ, kind).elem_type)
        return False

    return any(has_non_native_tensor(value.type) for value in (*model.graph.input, *model.graph.output))


def compare_typed(actual, expected, *, operator=None):
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise AssertionError("Sequence length differs")
        for output, reference in zip(actual, expected, strict=True):
            compare_typed(output, reference, operator=operator)
    elif isinstance(expected, np.ndarray) and expected.dtype.name in LOW_FLOAT_NAMES:
        if not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype or actual.shape != expected.shape:
            raise AssertionError("Low-precision tensor dtype or shape differs")
        relative = max(RTOL, 2 * float(ml_dtypes.finfo(expected.dtype).eps))
        tolerance = absolute_tolerance(operator, expected.dtype, ATOL)
        np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32), rtol=relative, atol=tolerance, equal_nan=True)
    else:
        compare_outputs(actual, expected, operator=operator)


def session_config(provider, profile_prefix):
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_prefix)
    providers = [provider]
    if provider == TRT:
        providers = [(provider, {"trt_builder_optimization_level": "0", "trt_dump_subgraphs": "True"}), CUDA, CPU]
    elif provider == OPENVINO:
        providers = [(provider, {"device_type": "CPU"}), CPU]
    elif provider == DML:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options, providers


def clean_error(error):
    message = str(error)
    if isinstance(error, UnicodeDecodeError):
        # A Windows EP can put a native-code-page diagnostic into ORT's UTF-8 exception.
        native = error.object.decode("mbcs" if os.name == "nt" else "utf-8", errors="replace")
        message = f"{message}. Original diagnostic: {native}"
    detail = re.sub(r"[A-Za-z]:[\\/][^\s]+", "<local path>", message).strip()
    return " ".join(line.strip() for line in (detail or type(error).__name__).splitlines())[:1600]


def execute(record, provider, profile_prefix, mark_phase=None):
    profile_prefix = Path(profile_prefix).resolve()
    with capture_tensorrt_partitions(provider) as partition_dir:
        return _execute(record, provider, profile_prefix, mark_phase, partition_dir)


def _execute(record, provider, profile_prefix, mark_phase, partition_dir):
    result = {key: record[key] for key in ("id", "operator", "schema_since_version", "types", "oracle")}
    result["executed"] = False
    model = onnx.ModelProto.FromString(base64.b64decode(record["model"]))
    targets = name_targets(model, record["operator"])
    feeds = {name: decode_value(value) for name, value in record["inputs"].items()}
    expected = None if record["expected"] is None else [decode_value(value) for value in record["expected"]]
    if expected is None and record["operator"].startswith("com.microsoft."):
        expected, result["oracle"] = microsoft_reference(model, feeds)
    options, providers = session_config(provider, profile_prefix)
    if mark_phase:
        mark_phase("session_creation")
    try:
        # Prevent the Python constructor from retrying a failed session on CPU. Normal graph partitioning stays enabled.
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=providers, enable_fallback=False)
        session.disable_fallback()
    except Exception as error:
        result.update(status="SESSION_ERROR", failure_phase="session_creation", error_type=type(error).__name__, detail=clean_error(error))
        return result
    profile = None
    try:
        if provider not in session.get_providers():
            result.update(status="PROVIDER_UNAVAILABLE", failure_phase="session_creation", providers=session.get_providers(),
                          detail=f"Requested execution provider {provider} was absent from the initialized session")
            return result
        if mark_phase:
            mark_phase("inference")
        actual = bound_session_run(session, model, feeds) if needs_typed_binding(model) else session.run(None, feeds)
        result["executed"] = True
    except BindingUnavailable as error:
        result.update(status="PYTHON_BINDING_UNAVAILABLE", failure_phase="inference", detail=clean_error(error))
        return result
    except Exception as error:
        result.update(status="EXECUTION_ERROR", failure_phase="inference", error_type=type(error).__name__, detail=clean_error(error))
        return result
    finally:
        try:
            if mark_phase:
                mark_phase("profiling")
            profile = Path(session.end_profiling())
            if result["executed"]:
                result.update(read_placement(profile, targets, provider, model=model, partition_dir=partition_dir))
        except Exception as error:
            if result["executed"]:
                result.update(placement="UNKNOWN", profile_error=clean_error(error))
        finally:
            if profile and profile.is_file():
                profile.unlink()

    if mark_phase:
        mark_phase("validation")
    if expected is None:
        result.update(validation="UNVERIFIED", status="UNVERIFIED")
    else:
        try:
            compare_typed(actual, expected, operator=single_operator(model))
        except (AssertionError, TypeError, ValueError) as error:
            result.update(validation="MISMATCH", status="OUTPUT_MISMATCH", detail=clean_error(error))
        else:
            placement = result["placement"]
            result.update(validation="PASS", status={"DIRECT": "DIRECT_VALIDATED", "FALLBACK": "FALLBACK_VALIDATED",
                                                    "MIXED": "MIXED_VALIDATED", "UNKNOWN": "UNATTRIBUTED_VALIDATED"}[placement])
    return result


def run(fixtures, output, provider, selected=None, runtime_context=None, restart_on_device_error=False):
    output = output.resolve()
    inventory, records, identities = read_manifest(fixtures)
    check_model_opset(inventory["model_opset"], ort)
    if provider not in ort.get_available_providers():
        raise ValueError(f"Provider is missing from this ORT wheel: {provider}")
    results_path = output / "results.jsonl"
    skip = load_skip_table(SOURCE / "skip_nodes.json")
    excluded = set(skip.get("ALL", ())) | set(skip.get(provider, ()))
    options, providers = session_config(provider, output / "profile")
    manifest = {
        "provider": provider, "opset": inventory["model_opset"], "onnxruntime": ort.__version__, "onnx": onnx.__version__,
        "build": ort.get_build_info(), "graph_optimization_level": options.graph_optimization_level.name,
        "tensorrt_builder_optimization_level": 0 if provider == TRT else None,
        "provider_chain": [list(value) if isinstance(value, tuple) else value for value in providers],
        "fixture_manifest_sha256": digest_bytes(canonical_json(identities)), "operators": sorted(selected) if selected is not None else None,
        "python": sys.version.split()[0], "numpy": np.__version__, "ml_dtypes": ml_dtypes.__version__,
        "platform": platform.platform(), "processor": platform.processor(), "skip_operators": sorted(excluded),
        "code_sha256": {name: digest_bytes((SOURCE / name).read_bytes()) for name in
                        ("typed_coverage.py", "typed_state.py", "inference.py", "typed_fixtures.py", "microsoft_reference.py",
                         "microsoft_reference_math.py", "microsoft_reference_quantized.py", "numerical_tolerance.py")},
        "ort_settings": {name: os.environ[name] for name in ("CUDA_VISIBLE_DEVICES", "ORT_LOAD_CONFIG_FROM_MODEL") if name in os.environ},
        "runtime_context": runtime_context, "restart_on_device_error": restart_on_device_error,
    }
    current = output / "current.json"
    with lock_output(output):
        run_id, done = prepare_output(output, manifest, identities)
        with TemporaryDirectory(prefix="ort-typed-") as temp, results_path.open("ab") as results:
            for index, record in enumerate(records):
                name, case_id = record["operator"], record["id"]
                if case_id in done or (selected is not None and name not in selected):
                    continue
                identity = {key: record[key] for key in ("id", "operator", "schema_since_version", "types", "oracle")}
                identity.update(fixture_sha256=identities[case_id], run_sha256=run_id)
                started = time.monotonic_ns()

                def mark_phase(phase):
                    write_atomic(current, {**identity, "failure_phase": phase, "started_monotonic_ns": started})

                mark_phase("fixture_preparation")
                if name in excluded:
                    result = {"status": "SKIPPED_KNOWN_CRASH", "executed": False}
                else:
                    result = execute(record, provider, Path(temp) / f"typed-{index}", mark_phase)
                device_error = None
                if provider == DML and result["status"] in {"SESSION_ERROR", "EXECUTION_ERROR"}:
                    diagnostic = result["detail"].lower()
                    device_error = next((name for code, name in DXGI_DEVICE_ERRORS.items() if code in diagnostic), None)
                    if device_error:
                        result["provider_device_error"] = device_error
                results.write(canonical_json({**identity, **result}) + b"\n")
                results.flush()
                if device_error and restart_on_device_error:
                    current.unlink(missing_ok=True)
                    return True
                if (index + 1) % 100 == 0:
                    print(f"{provider}: processed fixture {index + 1}", flush=True)
        current.unlink(missing_ok=True)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operators", nargs="+")
    args = parser.parse_args()
    run(args.fixtures, args.output, args.provider, set(args.operators) if args.operators else None)
