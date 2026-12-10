"""Evidence for provider placement and output validation."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx.reference import ReferenceEvaluator

from microsoft_reference import microsoft_reference
from numerical_tolerance import absolute_tolerance, single_operator


COPY_NODES = {"MemcpyFromHost", "MemcpyToHost"}
TENSORRT = "TensorrtExecutionProvider"
_DUMP_DIRECTORY_LOCK = Lock()
STOCHASTIC_OPS = {
    "Bernoulli", "Dropout", "Multinomial", "RandomNormal", "RandomNormalLike",
    "RandomUniform", "RandomUniformLike",
}
RTOL = 1e-3
ATOL = 1e-7


def walk_nodes(nodes):
    for node in nodes:
        yield node
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield from walk_nodes(attribute.g.node)
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for graph in attribute.graphs:
                    yield from walk_nodes(graph.node)


def name_targets(model, qualified_op):
    domain, _, op_type = qualified_op.rpartition(".")
    targets = {}
    existing = {node.name for node in walk_nodes(model.graph.node)}
    for function in model.functions:
        existing.update(node.name for node in walk_nodes(function.node))
    for index, node in enumerate(model.graph.node):
        node_domain = "" if node.domain == "ai.onnx" else node.domain
        if node.op_type != op_type or node_domain != domain:
            continue
        name = f"__coverage_target_{index}"
        while name in existing:
            name += "_"
        node.name = name
        targets[name] = op_type
    return targets


@contextmanager
def capture_tensorrt_partitions(provider):
    if provider != TENSORRT:
        yield None
        return
    # The TensorRT EP writes its dumps relative to the process working directory.
    # Each worker uses a fresh directory per inference, including after a retry.
    with _DUMP_DIRECTORY_LOCK, TemporaryDirectory(prefix="ort-trt-partitions-") as temp:
        previous = Path.cwd()
        try:
            os.chdir(temp)
            yield Path(temp)
        finally:
            os.chdir(previous)


def tensorrt_matches(events, model, targets, directory):
    domain = lambda node: "" if node.domain == "ai.onnx" else node.domain
    originals = {(node.name, domain(node), node.op_type) for node in model.graph.node if targets.get(node.name) == node.op_type}
    evidence = []
    for event, operation, provider in sorted(events):
        if provider != TENSORRT or not event.startswith(f"{TENSORRT}_TRTKernel_") or Path(event).name != event:
            continue
        try:
            data = (directory / f"{event}.onnx").read_bytes()
            partition = onnx.ModelProto.FromString(data)
        except (OSError, DecodeError):
            continue
        members = {(node.name, domain(node), node.op_type) for node in partition.graph.node}
        if matched := sorted(originals & members):
            evidence.append({
                "event": event, "op": operation, "provider": provider, "partition_sha256": hashlib.sha256(data).hexdigest(),
                "targets": [{"name": name, "domain": namespace, "op": operator} for name, namespace, operator in matched],
            })
    return evidence


def read_placement(profile_path, targets, provider, *, model=None, partition_dir=None):
    root = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    events = root["traceEvents"] if isinstance(root, dict) else root
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        raise ValueError("Invalid list of profiling events")
    nodes = set()
    for event in events:
        name = event.get("name", "")
        if event.get("cat") != "Node" or not name.endswith("_kernel_time"):
            continue
        args = event.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError("Invalid kernel event arguments")
        op_type = args.get("op_name") or ""
        if op_type not in COPY_NODES:
            nodes.add((name.removesuffix("_kernel_time"), op_type, args.get("provider") or ""))
    observed = {node[2] for node in nodes} - {""}
    matched = {name for name, op, ep in nodes if ep and targets.get(name) == op}
    partitions = []
    if provider == TENSORRT and partition_dir is not None and model is not None:
        partitions = tensorrt_matches(nodes, model, targets, Path(partition_dir))
        matched.update(target["name"] for partition in partitions for target in partition["targets"])
    if not targets or matched != targets.keys() or any(not ep for _, _, ep in nodes):
        placement = "UNKNOWN"
    elif observed == {provider}:
        placement = "DIRECT"
    elif provider in observed:
        placement = "MIXED"
    else:
        placement = "FALLBACK"
    result = {
        "placement": placement,
        "providers": sorted(observed),
        "matched_targets": sorted(matched),
        "kernel_events": [{"node": n, "op": o, "provider": p} for n, o, p in sorted(nodes)],
    }
    if partitions:
        result["tensorrt_partitions"] = partitions
    return result


def compare_outputs(actual, expected, *, operator=None):
    if expected is None:
        if actual is not None:
            raise AssertionError("Expected an empty optional")
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise AssertionError("Sequence length differs")
        for value, reference in zip(actual, expected):
            compare_outputs(value, reference, operator=operator)
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError("Map keys differ")
        for key in expected:
            compare_outputs(actual[key], expected[key], operator=operator)
    else:
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        if actual.shape != expected.shape:
            raise AssertionError(f"Shape {actual.shape} differs from {expected.shape}")
        if expected.dtype.kind in "OUS" and actual.dtype.kind in "OUS":
            np.testing.assert_array_equal(actual.astype(str), expected.astype(str))
        else:
            if actual.dtype != expected.dtype:
                raise AssertionError(f"Dtype {actual.dtype} differs from {expected.dtype}")
            if expected.dtype.kind in "fc":
                tolerance = absolute_tolerance(operator, expected.dtype, ATOL)
                np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=tolerance, equal_nan=True)
            else:
                np.testing.assert_array_equal(actual, expected)


def validate_outputs(model, feed, actual):
    if actual is None or feed is None:
        return {"result": "UNVERIFIED", "detail": "No comparable outputs or feeds from the fixture"}
    nodes = list(walk_nodes(model.graph.node))
    if any(node.domain == "com.microsoft" for node in nodes):
        expected, oracle = microsoft_reference(model, feed)
        if expected is None:
            return {"result": "UNVERIFIED", "detail": oracle}
    else:
        if any(n.domain not in {"", "ai.onnx", "ai.onnx.ml"} or n.op_type in STOCHASTIC_OPS for n in nodes):
            return {"result": "UNVERIFIED", "detail": "Custom or stochastic operator has no configured oracle"}
        oracle = "ONNX ReferenceEvaluator"
        try:
            output_names = [output.name for output in model.graph.output]
            expected = ReferenceEvaluator(model).run(output_names, feed)
        except Exception as error:
            return {"result": "UNVERIFIED", "detail": f"ONNX ReferenceEvaluator: {error}"}
    try:
        compare_outputs(actual, expected, operator=single_operator(model))
    except (AssertionError, TypeError, ValueError) as error:
        return {"result": "MISMATCH", "oracle": oracle, "detail": str(error)}
    return {"result": "PASS", "oracle": oracle}


def check_model_opset(opset, ort):
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "opset_check",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)
    ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
