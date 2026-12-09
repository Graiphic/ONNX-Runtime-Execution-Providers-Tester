"""Evidence for provider placement and output validation."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


COPY_NODES = {"MemcpyFromHost", "MemcpyToHost"}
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


def read_placement(profile_path, targets, provider):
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
    if not targets or matched != targets.keys() or any(not ep for _, _, ep in nodes):
        placement = "UNKNOWN"
    elif observed == {provider}:
        placement = "DIRECT"
    elif provider in observed:
        placement = "MIXED"
    else:
        placement = "FALLBACK"
    return {
        "placement": placement,
        "providers": sorted(observed),
        "matched_targets": sorted(matched),
        "kernel_events": [{"node": n, "op": o, "provider": p} for n, o, p in sorted(nodes)],
    }


def compare_outputs(actual, expected):
    if expected is None:
        if actual is not None:
            raise AssertionError("Expected an empty optional")
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise AssertionError("Sequence length differs")
        for value, reference in zip(actual, expected):
            compare_outputs(value, reference)
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError("Map keys differ")
        for key in expected:
            compare_outputs(actual[key], expected[key])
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
                np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
            else:
                np.testing.assert_array_equal(actual, expected)


def validate_outputs(model, feed, actual):
    if actual is None or feed is None:
        return {"result": "UNVERIFIED", "detail": "No comparable outputs or feeds from the fixture"}
    nodes = walk_nodes(model.graph.node)
    if any(n.domain not in {"", "ai.onnx", "ai.onnx.ml"} or n.op_type in STOCHASTIC_OPS for n in nodes):
        return {"result": "UNVERIFIED", "detail": "Custom or stochastic operator has no configured oracle"}
    try:
        output_names = [output.name for output in model.graph.output]
        expected = ReferenceEvaluator(model).run(output_names, feed)
    except Exception as error:
        return {"result": "UNVERIFIED", "detail": f"ONNX ReferenceEvaluator: {error}"}
    try:
        compare_outputs(actual, expected)
    except (AssertionError, TypeError, ValueError) as error:
        return {"result": "MISMATCH", "detail": str(error)}
    return {"result": "PASS", "oracle": "ONNX ReferenceEvaluator"}


def check_model_opset(opset, ort):
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "opset_check",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)
    ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
