"""Exercise schema types in optional, sequence and control-flow operator fixtures."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import TensorProto, defs, helper

from precision_fixtures import make_fixture, simple_tensor_info, tensor
from typed_fixtures import declared_types, exercised_types, fixture_record


OPERATORS = {"Identity", "If", "Loop", "Optional", "OptionalGetElement", "OptionalHasElement", "Scan", "SequenceEmpty"}


def build_case(operator, opset, signature):
    base = re.search(r"tensor\(([^()]+)\)", signature).group(1)
    dtype = TensorProto.DataType.Value(base.upper())
    inner = np.array(["a", "b"] if dtype == TensorProto.STRING else [0, 1], dtype=helper.tensor_dtype_to_np_dtype(dtype))
    is_optional = signature.startswith("optional(")
    is_sequence = signature.startswith("seq(") or signature.startswith("optional(seq(")
    typ = helper.make_tensor_type_proto(dtype, inner.shape)
    value = inner
    if is_sequence:
        value = [inner, inner[::-1].copy()]
        typ = helper.make_sequence_type_proto(typ)
    if is_optional:
        typ = helper.make_optional_type_proto(typ)

    def info(name):
        return helper.make_value_info(name, deepcopy(typ))

    input_types = {"X": info("X")}
    inputs = {"X": value}
    outputs = [info("Y")]
    expected = [value]
    attrs = {}
    if operator == "Optional":
        if typ.HasField("optional_type"):
            return None
        outputs = [helper.make_value_info("Y", helper.make_optional_type_proto(typ))]
    elif operator == "OptionalGetElement":
        if is_optional:
            outputs = [helper.make_value_info("Y", typ.optional_type.elem_type)]
    elif operator == "OptionalHasElement":
        expected = [np.array(True)]
        outputs = [simple_tensor_info("Y", expected[0])]
    elif operator == "SequenceEmpty":
        if not is_sequence or is_optional:
            return None
        inputs, expected = {}, [[]]
        attrs = {"dtype": dtype}
    elif operator == "If":
        inputs = {"condition": np.array(True), **inputs}
        for branch in ("then_branch", "else_branch"):
            attrs[branch] = helper.make_graph([helper.make_node("Identity", ["X"], ["out"])], branch, [], [info("out")])
        fixture = make_fixture(operator, opset, dtype, inputs, outputs, expected, attrs, input_types, node_inputs=["condition"])
    elif operator == "Loop":
        inputs = {"iterations": np.array(2, dtype=np.int64), "condition": np.array(True), **inputs}
        attrs["body"] = helper.make_graph([
            helper.make_node("Identity", ["alive"], ["alive_out"]),
            helper.make_node("Identity", ["state"], ["state_out"]),
        ], "carry", [tensor("iteration", TensorProto.INT64, ()), tensor("alive", TensorProto.BOOL, ()), info("state")],
            [tensor("alive_out", TensorProto.BOOL, ()), info("state_out")])
    elif operator == "Scan":
        if is_optional or is_sequence:
            return None
        scan = np.stack((inner, inner[::-1]))
        inputs["scan"] = scan
        outputs.append(simple_tensor_info("Z", scan))
        expected.append(scan)
        attrs = {"num_scan_inputs": 1, "body": helper.make_graph([
            helper.make_node("Identity", ["state"], ["state_out"]),
            helper.make_node("Identity", ["item"], ["item_out"]),
        ], "scan", [info("state"), info("item")], [info("state_out"), info("item_out")])}

    if operator != "If":
        fixture = make_fixture(operator, opset, dtype, inputs, outputs, expected, attrs, input_types)
    fixture.name = "nested_" + signature.replace("(", "_").replace(")", "")
    return fixture


def prepare(inventories, output):
    original = json.loads(inventories[0].read_bytes())
    opset = original["model_opset"]
    prior = defaultdict(set)
    for path in inventories:
        inventory = json.loads(path.read_bytes())
        assert inventory["model_opset"] == opset
        for row in inventory["operators"]:
            prior[row["operator"]].update(tuple(pair) for pair in row["with_fixture"])
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    outcomes = []
    with (output / "fixtures.jsonl").open("w", encoding="utf-8") as file:
        for operator in sorted(OPERATORS):
            schema = defs.get_schema(operator, opset, "")
            missing = declared_types(schema) - prior[operator]
            signatures = sorted({signature for _, signature in missing if "tensor(" in signature})
            if operator == "Optional":
                signatures = sorted({signature.removeprefix("optional(")[:-1] if signature.startswith("optional(") else signature for signature in signatures})
            covered = set()
            for signature in signatures:
                try:
                    fixture = build_case(operator, opset, signature)
                    if fixture is None:
                        continue
                    exercised = exercised_types(fixture, schema)
                    new_types = (exercised & missing) - covered
                    if not new_types:
                        continue
                    record = fixture_record(operator, schema, fixture, exercised)
                except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError, KeyError, ValueError, TypeError):
                    continue
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
                covered.update(new_types)
                count += 1
            outcomes.append({"operator": operator, "with_fixture": sorted(covered), "without_fixture": sorted(missing - covered)})
    payload = {"onnx": onnx.__version__, "model_opset": opset, "fixture_count": count, "operators": outcomes}
    (output / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Opset {opset}: {count} nested and control-flow fixtures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inventory, args.output)
