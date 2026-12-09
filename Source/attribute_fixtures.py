"""Exercise schema types selected by attributes or coupled across input and output ports."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import TensorProto, defs, helper, numpy_helper

from precision_fixtures import container_case, make_fixture, precision_case, simple_tensor_info, tensor
from typed_fixtures import declared_types, exercised_types, fixture_record


WINDOWS = {"BlackmanWindow", "HammingWindow", "HannWindow"}
OPERATORS = WINDOWS | {"BitCast", "Cast", "CastLike", "ConstantOfShape", "Shape", "Size", "SequenceMap"}


def dtype_code(signature):
    return TensorProto.DataType.Value(re.search(r"tensor\(([^()]+)\)", signature)[1].upper())


def bitcast_case(opset, source, target):
    data = np.ones(8, dtype=helper.tensor_dtype_to_np_dtype(source))
    target_data = numpy_helper.from_array(np.ones(data.shape, dtype=helper.tensor_dtype_to_np_dtype(target)))
    source_data = numpy_helper.from_array(data)
    if len(source_data.raw_data) != len(target_data.raw_data):
        return None
    target_data.raw_data = source_data.raw_data
    if target == TensorProto.BOOL and any(byte not in (0, 1) for byte in target_data.raw_data):
        return None
    return make_fixture("BitCast", opset, source, {"X": data}, [tensor("Y", target, data.shape)],
                        [numpy_helper.to_array(target_data)], {"to": target})


def cast_case(operator, opset, source, target):
    def ones(dtype):
        return np.full((2,), "1" if dtype == TensorProto.STRING else 1, dtype=helper.tensor_dtype_to_np_dtype(dtype))

    inputs = {"X": ones(source)}
    attrs = {"to": target} if operator == "Cast" else {}
    expected = ones(target)
    if operator == "CastLike":
        inputs["like"] = expected
    return make_fixture(operator, opset, source, inputs, [tensor("Y", target, expected.shape)], [expected], attrs)


def sequence_map_case(opset, dtype):
    value = np.array(["a", "b"] if dtype == TensorProto.STRING else [0, 1], dtype=helper.tensor_dtype_to_np_dtype(dtype))
    a = [np.array([3], dtype=np.float32), np.array([4], dtype=np.float32)]
    b = [value, value[::-1].copy()]
    inputs = {"A": a, "B": b}
    seq = helper.make_tensor_sequence_value_info
    body = helper.make_graph([helper.make_node("Identity", ["b"], ["out"])], "select_second",
                             [tensor("a", TensorProto.FLOAT, (1,)), tensor("b", dtype, value.shape)],
                             [tensor("out", dtype, value.shape)])
    return make_fixture("SequenceMap", opset, dtype, inputs, [seq("Y", dtype, value.shape)], [b], {"body": body},
                        {"A": seq("A", TensorProto.FLOAT, (1,)), "B": seq("B", dtype, value.shape)})


def build_case(operator, opset, source, target):
    if operator == "BitCast":
        return bitcast_case(opset, source, target)
    if operator in {"Cast", "CastLike"}:
        return cast_case(operator, opset, source, target)
    if operator in WINDOWS:
        return precision_case(operator, opset, target)
    if operator == "ConstantOfShape":
        value = np.array([1], dtype=helper.tensor_dtype_to_np_dtype(target))
        expected = np.tile(value, (2, 4))
        return make_fixture(operator, opset, target, {"shape": np.array([2, 4], dtype=np.int64)},
                            [tensor("Y", target, expected.shape)], [expected], {"value": numpy_helper.from_array(value)})
    if operator == "SequenceMap":
        return sequence_map_case(opset, target)
    value = np.ones((2, 4), dtype=helper.tensor_dtype_to_np_dtype(target))
    expected = np.array((2, 4) if operator == "Shape" else 8, dtype=np.int64)
    return make_fixture(operator, opset, target, {"X": value}, [simple_tensor_info("Y", expected)], [expected])


def candidates(operator, allowed, missing):
    if operator not in {"BitCast", "Cast", "CastLike"}:
        return [(None, dtype) for dtype in sorted({dtype_code(signature) for _, signature in missing})]
    sources = sorted({dtype_code(signature) for group, signature in allowed if group == "T1"})
    targets = sorted({dtype_code(signature) for group, signature in allowed if group == "T2"})
    if operator != "BitCast":
        return sorted({(dtype_code(signature), TensorProto.FLOAT) if group == "T1" else (TensorProto.FLOAT, dtype_code(signature))
                       for group, signature in missing})
    return [(source, target) for source, target in product(sources, targets) if source != target]


def prepare(inventories, output):
    original = json.loads(inventories[0].read_bytes())
    opset = original["model_opset"]
    prior = defaultdict(set)
    for path in inventories:
        original = json.loads(path.read_bytes())
        assert original["model_opset"] == opset
        for row in original["operators"]:
            prior[row["operator"]].update(tuple(pair) for pair in row["with_fixture"])
    output.mkdir(parents=True, exist_ok=True)
    outcomes = []
    count = 0
    with (output / "fixtures.jsonl").open("w", encoding="utf-8") as file:
        for operator in sorted(OPERATORS):
            try:
                schema = defs.get_schema(operator, opset, "")
            except defs.SchemaError:
                continue
            allowed = declared_types(schema)
            missing = allowed - prior[operator]
            covered = set()
            for source, target in candidates(operator, allowed, missing):
                try:
                    fixture = build_case(operator, opset, source, target)
                    if fixture is None:
                        continue
                    exercised = exercised_types(fixture, schema)
                    new_types = (exercised & missing) - covered
                    if not new_types:
                        continue
                    fixture.name = f"attribute_{source or 0}_{target}"
                    record = fixture_record(operator, schema, fixture, exercised)
                except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError, KeyError, ValueError, TypeError):
                    continue
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
                covered.update(new_types)
                count += 1
            outcomes.append({"operator": operator, "with_fixture": sorted(covered), "without_fixture": sorted(missing - covered)})
    payload = {"onnx": onnx.__version__, "model_opset": opset, "fixture_count": count, "operators": outcomes}
    (output / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Opset {opset}: {count} attribute and coupled-port fixtures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inventory, args.output)
