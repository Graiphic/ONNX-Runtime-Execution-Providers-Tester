"""Deterministic fixtures for type parameters that need shaped or nested test graphs."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import TensorProto, checker, defs, helper, numpy_helper

from typed_fixtures import Fixture, declared_types, exercised_types, fixture_record


CONTAINERS = {
    "ConcatFromSequence", "SequenceAt", "SequenceConstruct", "SequenceErase", "SequenceInsert", "SequenceLength",
    "SequenceMap", "SplitToSequence", "Optional", "OptionalGetElement", "OptionalHasElement",
}
PRECISION_OPERATORS = {
    "AffineGrid", "BitCast", "BlackmanWindow", "ConstantOfShape", "DequantizeLinear", "Det", "GlobalLpPool", "HammingWindow",
    "HannWindow", "If", "LayerNormalization", "Loop", "MaxRoiPool", "MaxUnpool", "MeanVarianceNormalization",
    "ReduceLogSum", "ReduceLogSumExp", "RMSNormalization", "Scan", "Unsqueeze",
}
FOLLOWUP_OPERATORS = {"MaxUnpool", "ReduceLogSum", "ReduceLogSumExp", "Unsqueeze"}


def tensor(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def simple_tensor_info(name, value):
    array = np.asarray(value)
    return tensor(name, numpy_helper.from_array(array).data_type, array.shape)


def make_fixture(operator, opset, dtype, inputs, outputs, expected, attributes=None, input_types=None, allow_function_probe=False, node_inputs=None):
    attrs = attributes or {}
    types = input_types or {}
    graph_inputs = [types[name] if name in types else simple_tensor_info(name, value) for name, value in inputs.items()]
    node = helper.make_node(operator, list(inputs) if node_inputs is None else node_inputs, [value.name for value in outputs], **attrs)
    graph = helper.make_graph([node], f"{operator}_precision", graph_inputs, outputs)
    model = helper.make_model_gen_version(graph, opset_imports=[helper.make_opsetid("", opset)])
    try:
        checker.check_model(model, full_check=True)
    except onnx.shape_inference.InferenceError as error:
        # The schema permits these inputs. The published function body uses a float constant in its Add.
        if not allow_function_probe or operator != "MeanVarianceNormalization" or "B has inconsistent type tensor(float)" not in str(error):
            raise
        checker.check_model(model)
        model.doc_string = "The ONNX function body fails strict shape inference for this declared input type."
    return Fixture(f"explicit_{TensorProto.DataType.Name(dtype).lower()}", model, inputs, expected,
                   "independent expected outputs for the explicit fixture")


def container_case(operator, opset, dtype, followup=False):
    target = helper.tensor_dtype_to_np_dtype(dtype)
    values = ("a", "b") if dtype == TensorProto.STRING else (0, 1)
    a = np.array(values, dtype=target)
    b = a[::-1].copy()
    seq = lambda name, shape=a.shape: helper.make_tensor_sequence_value_info(name, dtype, shape)
    opt = lambda name: helper.make_value_info(name, helper.make_optional_type_proto(helper.make_tensor_type_proto(dtype, a.shape)))
    scalar = np.array(0, dtype=np.int64)
    attrs = {}
    input_types = {}
    sequence_input = {"S": [a, b]}
    sequence_type = {"S": seq("S")}
    if operator == "ConcatFromSequence":
        inputs, input_types, expected = sequence_input, sequence_type, np.concatenate((a, b))
        output = tensor("Y", dtype, expected.shape)
        attrs = {"axis": 0}
    elif operator == "SequenceAt":
        inputs, input_types, expected = {**sequence_input, "index": scalar}, sequence_type, a
        output = tensor("Y", dtype, a.shape)
    elif operator == "SequenceConstruct":
        inputs, expected, output = {"X": a, "Z": b}, [a, b], seq("Y")
    elif operator == "SequenceErase":
        inputs, input_types, expected, output = {**sequence_input, "index": scalar}, sequence_type, [b], seq("Y")
    elif operator == "SequenceInsert":
        inputs, input_types, expected, output = {"S": [a], "X": b}, sequence_type, [a, b], seq("Y")
    elif operator == "SequenceLength":
        inputs, input_types, expected = sequence_input, sequence_type, np.array(2, dtype=np.int64)
        output = simple_tensor_info("Y", expected)
    elif operator == "SequenceMap":
        inputs, input_types, expected, output = sequence_input, sequence_type, [a, b], seq("Y")
        body_inputs = [tensor("item", dtype, a.shape)]
        source = "item"
        if followup:
            inputs = {**sequence_input, "extra": b}
            expected = [b, b]
            body_inputs.append(tensor("extra", dtype, b.shape))
            source = "extra"
        attrs = {"body": helper.make_graph([helper.make_node("Identity", [source], ["mapped"])], "identity",
                                           body_inputs, [tensor("mapped", dtype, b.shape)])}
    elif operator == "SplitToSequence":
        inputs = {"X": np.stack((a, b)), "split": np.array([1, 1], dtype=np.int64)}
        expected, output = [a[None, :], b[None, :]], seq("Y", (1, a.size))
    elif operator == "Optional":
        inputs, expected, output = {"X": a}, a, opt("Y")
    elif operator == "OptionalGetElement":
        inputs, input_types, expected, output = {"X": a}, {"X": opt("X")}, a, tensor("Y", dtype, a.shape)
    else:
        inputs, expected = {"X": a}, np.array(True, dtype=bool)
        input_types = {} if followup else {"X": opt("X")}
        output = simple_tensor_info("Y", expected)
    return make_fixture(operator, opset, dtype, inputs, [output], [expected], attrs, input_types)


def precision_case(operator, opset, dtype, followup=False):
    target = helper.tensor_dtype_to_np_dtype(dtype)
    def array(values):
        return np.asarray(values, dtype=target)

    if operator in {"BlackmanWindow", "HammingWindow", "HannWindow"}:
        phase = np.arange(4, dtype=np.float64) * (np.pi / 2)
        if operator == "BlackmanWindow":
            if np.issubdtype(target, np.integer):
                # The four periodic samples are exactly 0, 0.34, 1, 0.34 before the integer cast.
                # Evaluating the cosine formula in binary floating point can put sample 2 just below 1.
                output = array([0, 0, 1, 0])
            else:
                output = array(0.42 - 0.5 * np.cos(phase) + 0.08 * np.cos(2 * phase))
        elif operator == "HammingWindow":
            output = array(25 / 46 - (21 / 46) * np.cos(phase))
        else:
            output = array(0.5 - 0.5 * np.cos(phase))
        return make_fixture(operator, opset, dtype, {"size": np.array(4, dtype=np.int64)}, [simple_tensor_info("Y0", output)],
                            [output], {"output_datatype": dtype, "periodic": 1})

    attrs = {}
    expected = None
    vector = array([-1, 1])
    if operator == "AffineGrid":
        inputs = {"theta": array([[[1, 0, 0], [0, 1, 0]]]), "size": np.array([1, 1, 2, 2], dtype=np.int64)}
        output = array([[[[-0.5, -0.5], [0.5, -0.5]], [[-0.5, 0.5], [0.5, 0.5]]]])
    elif operator == "BitCast":
        inputs, output = {"X": vector.view(np.uint16)}, vector
        attrs = {"to": dtype}
    elif operator == "ConstantOfShape":
        inputs, output = {"shape": np.array([2, 3], dtype=np.int64)}, np.full((2, 3), 2, dtype=target)
        attrs = {"value": numpy_helper.from_array(array([2]))}
    elif operator == "DequantizeLinear":
        inputs = {"X": np.array([0, 2, 4], dtype=np.uint8), "scale": array(0.5), "zero_point": np.array(0, dtype=np.uint8)}
        output = array([0, 1, 2])
    elif operator == "Det":
        inputs, output = {"X": array([[3, 1], [2, 4]])}, array(10)
    elif operator == "GlobalLpPool":
        inputs, output = {"X": np.ones((1, 1, 2, 2), dtype=target)}, array([[[[2]]]])
    elif operator == "MaxRoiPool":
        inputs, output = {"X": array([[[[1, 2], [3, 4]]]]), "rois": array([[0, 0, 0, 1, 1]])}, array([[[[4]]]])
        attrs = {"pooled_shape": [1, 1]}
    elif operator == "MaxUnpool":
        inputs = {"X": array([[[[2]]]]), "indices": np.array([[[[3]]]], dtype=np.int64)}
        output = array([[[[0, 0], [0, 2]]]])
        attrs = {"kernel_shape": [2, 2]}
    elif operator == "MeanVarianceNormalization":
        output = array([[[[-1, 1], [-1, 1]], [[1, -1], [1, -1]]]])
        inputs = {"X": output}
    elif operator in {"RMSNormalization", "LayerNormalization"}:
        x = vector.reshape((1, 2))
        inputs = {"X": x, "scale": array([1, 1])}
        output = array(x.astype(np.float32) / np.sqrt(1 + 1e-5))
    elif operator in {"ReduceLogSum", "ReduceLogSumExp"}:
        inputs = {"X": array([1, 1]) if operator == "ReduceLogSum" else array([0, 0])}
        output = array(np.log(2.0))
        attrs = {"keepdims": 0}
    elif operator == "Unsqueeze":
        inputs, output = {"X": vector, "axes": np.array([0], dtype=np.int64)}, vector[None, :]
    elif operator == "If":
        inputs, output = {"condition": np.array(True, dtype=bool)}, vector
        for branch, values in (("then_branch", vector), ("else_branch", -vector)):
            node = helper.make_node("Constant", [], ["Y"], value=numpy_helper.from_array(values))
            attrs[branch] = helper.make_graph([node], branch, [], [tensor("Y", dtype, (2,))])
    elif operator == "Loop":
        inputs = {"iterations": np.array(2, dtype=np.int64), "condition": np.array(True, dtype=bool), "X": vector}
        output = vector
        attrs = {"body": helper.make_graph([
            helper.make_node("Identity", ["cond"], ["cond_out"]), helper.make_node("Identity", ["state"], ["state_out"]),
        ], "loop_body", [tensor("iteration", TensorProto.INT64, ()), tensor("cond", TensorProto.BOOL, ()), tensor("state", dtype, (2,))],
            [tensor("cond_out", TensorProto.BOOL, ()), tensor("state_out", dtype, (2,))])}
    else:
        scan_values = array([[1, 0], [0, 1]])
        inputs = {"X": vector, "scan": scan_values}
        output = vector
        expected = [vector, scan_values]
        attrs = {"num_scan_inputs": 1, "body": helper.make_graph([
            helper.make_node("Identity", ["state"], ["state_out"]), helper.make_node("Identity", ["item"], ["item_out"]),
        ], "scan_body", [tensor("state", dtype, (2,)), tensor("item", dtype, (2,))],
            [tensor("state_out", dtype, (2,)), tensor("item_out", dtype, (2,))])}
    expected = expected or [output]
    graph_outputs = [simple_tensor_info(f"Y{index}", value) for index, value in enumerate(expected)]
    return make_fixture(operator, opset, dtype, inputs, graph_outputs, expected, attrs, allow_function_probe=followup)


def prepare(inventory_file, output, previous_inventory=None):
    original = json.loads(inventory_file.read_bytes())
    prior = {} if previous_inventory is None else {
        row["operator"]: {tuple(pair) for pair in row["with_fixture"]}
        for row in json.loads(previous_inventory.read_bytes())["operators"]
    }
    opset = original["model_opset"]
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    outcomes = []
    with (output / "fixtures.jsonl").open("w", encoding="utf-8") as file:
        for entry in original["operators"]:
            operator = entry["operator"]
            if operator not in CONTAINERS | PRECISION_OPERATORS:
                continue
            if previous_inventory is None and operator in FOLLOWUP_OPERATORS:
                continue
            schema = defs.get_schema(operator, opset, "")
            missed = {tuple(item) for item in entry["without_fixture"]} - prior.get(operator, set())
            dtypes = {dtype for _, typ in missed for dtype in re.findall(r"tensor\(([^()]+)\)", typ)}
            if operator not in CONTAINERS:
                dtypes &= {"float16", "bfloat16"}
            covered = set()
            for name in sorted(dtypes):
                try:
                    dtype = TensorProto.DataType.Value(name.upper())
                    build = container_case if operator in CONTAINERS else precision_case
                    fixture = build(operator, opset, dtype, followup=previous_inventory is not None)
                    if previous_inventory:
                        fixture.name = "followup_" + fixture.name
                    types = exercised_types(fixture, schema)
                    new_types = (types & declared_types(schema) & missed) - covered
                    if not new_types:
                        continue
                    record = fixture_record(operator, schema, fixture, types)
                    file.write(json.dumps(record, separators=(",", ":")) + "\n")
                    covered.update(new_types)
                    count += 1
                except Exception:
                    continue
            outcomes.append({"operator": operator, "with_fixture": sorted(covered), "without_fixture": sorted(missed - covered)})
    payload = {"onnx": onnx.__version__, "model_opset": opset, "fixture_count": count, "operators": outcomes}
    (output / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Opset {opset}: {count} explicit fixtures for previously uncovered types", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--previous-inventory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inventory, args.output, args.previous_inventory)
