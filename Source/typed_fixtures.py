"""Build a reproducible sweep of the type parameters declared by ONNX schemas."""

import argparse
import base64
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import onnx
from onnx import TensorProto, checker, defs, helper, numpy_helper
from onnx.backend.test.case.node import collect_testcases
from onnx.reference import ReferenceEvaluator
from onnxruntime.capi import _pybind_state

from inference import STOCHASTIC_OPS, walk_nodes
from microsoft_reference import microsoft_reference
import utils


SOURCE = Path(__file__).resolve().parent
LOW_PRECISION = {"tensor(float16)", "tensor(bfloat16)"}
FIXED_STANDARD_MODELS = {"Attention", "RMSNormalization", "RotaryEmbedding", "DequantizeLinear"}


@dataclass
class Fixture:
    name: str
    model: onnx.ModelProto
    inputs: dict
    expected: list | None
    oracle: str


def encoded(message):
    return base64.b64encode(message.SerializeToString()).decode("ascii")


def encode_value(value):
    if value is None:
        return None
    if isinstance(value, TensorProto):
        return {"tensor": encoded(value)}
    if isinstance(value, onnx.SequenceProto):
        value = numpy_helper.to_list(value)
    elif isinstance(value, onnx.OptionalProto):
        return encode_value(numpy_helper.to_optional(value))
    if isinstance(value, (list, tuple)):
        return {"sequence": [encode_value(item) for item in value]}
    return {"tensor": encoded(numpy_helper.from_array(np.asarray(value)))}


def decode_value(value):
    if value is None:
        return None
    if "sequence" in value:
        return [decode_value(item) for item in value["sequence"]]
    tensor = TensorProto.FromString(base64.b64decode(value["tensor"]))
    return numpy_helper.to_array(tensor)


def tensor_name(dtype):
    return f"tensor({TensorProto.DataType.Name(dtype).lower()})"


def type_name(typ):
    kind = typ.WhichOneof("value")
    if kind == "tensor_type" and typ.tensor_type.elem_type:
        return tensor_name(typ.tensor_type.elem_type)
    if kind == "sequence_type":
        return f"seq({type_name(typ.sequence_type.elem_type)})"
    if kind == "optional_type":
        return f"optional({type_name(typ.optional_type.elem_type)})"
    return "unknown"


def active_schemas(opset):
    standard = {
        schema.name: defs.get_schema(schema.name, opset, "")
        for schema in defs.get_all_schemas_with_history()
        if not schema.domain and schema.since_version <= opset
    }
    standard = {name: schema for name, schema in standard.items() if not schema.deprecated}
    _, microsoft = utils.load_ops(SOURCE / "test.txt")
    contrib = {
        f"com.microsoft.{schema.name}": schema for schema in _pybind_state.get_all_operator_schema()
        if schema.domain == "com.microsoft" and schema.since_version == 1 and not schema.deprecated
    }
    return standard | {name: contrib[name] for name in microsoft if name in contrib}


def port_groups(fixture, schema):
    node, = fixture.model.graph.node
    groups = defaultdict(list)
    for names, formals in ((node.input, schema.inputs), (node.output, schema.outputs)):
        for index, name in enumerate(names):
            if name and formals:
                parameter = formals[min(index, len(formals) - 1)]
                group = getattr(parameter, "type_str", None) or parameter.typeStr
                groups[group].append(name)
    return groups


def graph_types(model):
    graph = model.graph
    return {value.name: type_name(value.type) for value in (*graph.input, *graph.output, *graph.value_info)} | {
        tensor.name: tensor_name(tensor.data_type) for tensor in graph.initializer
    }


def exercised_types(fixture, schema):
    signatures = set()
    values = graph_types(fixture.model)
    for group, names in port_groups(fixture, schema).items():
        for name in names:
            if name in values:
                signatures.add((group, values[name]))
    return signatures


def declared_types(schema):
    return {(constraint.type_param_str, dtype) for constraint in schema.type_constraints for dtype in constraint.allowed_type_strs}


def standard_opset(fixture, opset):
    model = deepcopy(fixture.model)
    if model.functions or len(model.graph.node) != 1:
        return None
    old_imports = {entry.domain: entry.version for entry in model.opset_import}
    if "" not in old_imports:
        return None
    for node in walk_nodes(model.graph.node):
        if node.domain:
            return None
        try:
            old_schema = defs.get_schema(node.op_type, old_imports[""], "")
            new_schema = defs.get_schema(node.op_type, opset, "")
        except defs.SchemaError:
            return None
        if old_schema.since_version != new_schema.since_version:
            return None
    for entry in model.opset_import:
        if not entry.domain:
            entry.version = opset
    return Fixture(fixture.name, model, fixture.inputs, fixture.expected, fixture.oracle)


def upstream_fixtures():
    by_operator = defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cases = collect_testcases()
    for test in sorted(cases, key=lambda case: case.name):
        model = test.model
        if model is None or len(model.graph.node) != 1 or "_expanded" in test.name:
            continue
        node = model.graph.node[0]
        if node.domain:
            continue
        for index, (inputs, outputs) in enumerate(test.data_sets):
            feed = dict(zip([x.name for x in model.graph.input], inputs, strict=True))
            is_stochastic = any(n.op_type in STOCHASTIC_OPS for n in walk_nodes(model.graph.node))
            expected = None if is_stochastic else list(outputs)
            oracle = "none (stochastic operator)" if is_stochastic else "ONNX Backend Test expected outputs"
            by_operator[node.op_type].append(Fixture(f"{test.name}_{index}", model, feed, expected, oracle))
    return by_operator


def tensor_metadata(value):
    typ = value.type.tensor_type
    shape = [dim.dim_value if dim.HasField("dim_value") else (dim.dim_param or None) for dim in typ.shape.dim]
    return SimpleNamespace(name=value.name, shape=shape if typ.HasField("shape") else None, type=type_name(value.type))


def repository_fixture(name, opset, schema):
    tester = utils.OpTest(name)
    model = tester.generate_model()
    if len(model.graph.node) != 1:
        return None
    node = model.graph.node[0]
    if ".".join(filter(None, (node.domain, node.op_type))) != name:
        return None
    if not any(not entry.domain for entry in model.opset_import):
        model.opset_import.append(helper.make_opsetid("", opset))
    if next(entry.version for entry in model.opset_import if not entry.domain) != opset:
        return None
    if not (schema.min_input <= len(node.input) <= schema.max_input and schema.min_output <= len(node.output) <= schema.max_output):
        return None
    meta = SimpleNamespace(
        get_inputs=lambda: [tensor_metadata(value) for value in model.graph.input],
        get_outputs=lambda: [tensor_metadata(value) for value in model.graph.output],
    )
    rng_state = np.random.get_state()
    try:
        np.random.seed(42)
        inputs = tester.generate_input(meta)
    finally:
        np.random.set_state(rng_state)
    if not isinstance(inputs, dict) or set(inputs) != {x.name for x in model.graph.input}:
        return None
    for value in model.graph.input:
        if value.type.HasField("tensor_type"):
            if numpy_helper.from_array(np.asarray(inputs[value.name])).data_type != value.type.tensor_type.elem_type:
                return None
    if not node.domain:
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        checker.check_model(model, full_check=True)
    elif node.domain == "com.microsoft":
        checker.check_model(model)
    expected, oracle = reference(model, inputs)
    return Fixture(f"repository_{name}", model, inputs, expected, oracle)


def reference(model, inputs):
    if any(node.domain == "com.microsoft" for node in model.graph.node):
        return microsoft_reference(model, inputs)
    if any(n.domain or n.op_type in STOCHASTIC_OPS for n in walk_nodes(model.graph.node)):
        return None, "no independent reference for this custom or stochastic fixture"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = ReferenceEvaluator(model).run(None, inputs)
    for value, actual in zip(model.graph.output, expected, strict=True):
        if value.type.HasField("tensor_type") and numpy_helper.from_array(np.asarray(actual)).data_type != value.type.tensor_type.elem_type:
            raise ValueError(f"Reference output {value.name} does not match the declared type")
    return expected, "ONNX ReferenceEvaluator (recomputed for this fixture)"


def change_dtype(value, dtype):
    array = np.asarray(value)
    wanted = helper.tensor_dtype_to_np_dtype(dtype)
    if dtype == TensorProto.STRING:
        return array.astype(str).astype(object)
    if array.dtype.kind in "OUS" or (array.dtype.kind == "c" and wanted.kind != "c"):
        raise ValueError("No semantics-preserving conversion for this donor")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        retargeted = array.astype(wanted)
    return retargeted


def adapt_tensor_type(donor, schema, group, new_type, allow_unverified=False):
    if not new_type.startswith("tensor(") or not new_type.endswith(")"):
        return None
    dtype = TensorProto.DataType.Value(new_type[7:-1].upper())
    targets = set(port_groups(donor, schema).get(group, ()))
    types = graph_types(donor.model)
    if not targets or any(not types.get(name, "").startswith("tensor(") for name in targets):
        return None
    model = deepcopy(donor.model)
    feed = dict(donor.inputs)
    graph = model.graph
    for value in (*graph.input, *graph.output, *graph.value_info):
        if value.name in targets:
            value.type.tensor_type.elem_type = dtype
    input_targets = targets.intersection(feed)
    for name in input_targets:
        feed[name] = change_dtype(feed[name], dtype)
    for tensor in graph.initializer:
        if tensor.name in targets:
            tensor.CopyFrom(numpy_helper.from_array(change_dtype(numpy_helper.to_array(tensor), dtype), tensor.name))
            input_targets.add(tensor.name)
    node = graph.node[0]
    if not input_targets:
        # Some operators choose an output dtype using an attribute rather than an input tensor.
        output_targets = targets.intersection(node.output)
        if not output_targets or len(output_targets) != len([name for name in node.output if name]):
            return None
        if node.op_type == "Constant":
            value = next((attribute for attribute in node.attribute if attribute.name == "value"), None)
            if value is None:
                return None
            value.t.CopyFrom(numpy_helper.from_array(change_dtype(numpy_helper.to_array(value.t), dtype)))
        else:
            attribute_name = "to" if node.op_type == "Cast" else "dtype"
            if attribute_name not in schema.attributes:
                return None
            retained = [deepcopy(a) for a in node.attribute if a.name != attribute_name]
            del node.attribute[:]
            node.attribute.extend([*retained, helper.make_attribute(attribute_name, dtype)])
    if not node.domain:
        checker.check_model(model, full_check=True)
    try:
        expected, oracle = reference(model, feed)
    except Exception:
        if not allow_unverified:
            raise
        expected, oracle = None, "Schema-checked fixture without a working numerical reference for this dtype"
    return Fixture(f"{donor.name}__{group}_{TensorProto.DataType.Name(dtype).lower()}", model, feed, expected, oracle)


def type_priority(item):
    group, dtype = item
    return dtype not in LOW_PRECISION, group, dtype


def fixture_record(operator, schema, fixture, types):
    return {
        "id": f"{operator}:{fixture.name}", "operator": operator, "schema_since_version": schema.since_version,
        "types": sorted(types), "model": encoded(fixture.model),
        "inputs": {name: encode_value(value) for name, value in fixture.inputs.items()},
        "expected": None if fixture.expected is None else [encode_value(value) for value in fixture.expected],
        "oracle": fixture.oracle,
    }


def prepare(opset, output, previous_inventories=(), allow_unverified=False):
    utils.configure_opset(opset)
    schemas = active_schemas(opset)
    upstream = upstream_fixtures()
    skip = set(utils.load_skip_table(SOURCE / "skip_nodes.json").get("ALL", ()))
    prior = defaultdict(set)
    for path in previous_inventories:
        for row in json.loads(path.read_bytes())["operators"]:
            prior[row["operator"]].update(tuple(item) for item in row["with_fixture"])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    inventory = []
    generated = 0
    with (out / "fixtures.jsonl").open("w", encoding="utf-8") as file:
        for operator, schema in sorted(schemas.items()):
            declared = declared_types(schema) - prior[operator]
            if previous_inventories and not declared:
                continue
            candidates = []
            for candidate in upstream.get(operator, ()):
                adjusted = standard_opset(candidate, opset)
                if adjusted is not None:
                    candidates.append(adjusted)
            # Always exercise the repaired repository fixtures and fill operators with no matching upstream case.
            if operator not in skip and (operator in FIXED_STANDARD_MODELS or not candidates):
                try:
                    custom = repository_fixture(operator, opset, schema)
                except Exception:
                    custom = None
                if custom is not None:
                    candidates.insert(0, custom)
            if operator in skip:
                candidates.clear()

            selected = []
            covered = set()
            for candidate in candidates:
                try:
                    if not candidate.model.graph.node[0].domain:
                        checker.check_model(candidate.model)
                    types = exercised_types(candidate, schema)
                    if (not previous_inventories and not selected) or (types & declared) - covered:
                        if previous_inventories:
                            candidate = replace(candidate, name="remaining_" + candidate.name)
                        selected.append(fixture_record(operator, schema, candidate, types))
                        covered.update(types)
                except Exception:
                    continue

            for group, dtype in sorted(declared - covered, key=type_priority):
                if (group, dtype) in covered:
                    continue
                # Try several input shapes or attributes for the same type parameter.
                donors = [c for c in candidates if group in port_groups(c, schema)][:4]
                for donor in donors:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            alternative = adapt_tensor_type(donor, schema, group, dtype, allow_unverified)
                        if alternative is None:
                            continue
                        types = exercised_types(alternative, schema)
                        if (group, dtype) not in types:
                            continue
                        if previous_inventories:
                            alternative.name = "remaining_" + alternative.name
                        selected.append(fixture_record(operator, schema, alternative, types))
                        covered.update(types)
                        break
                    except Exception:
                        continue

            for record in selected:
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
                generated += 1
            inventory.append({"operator": operator, "schema_since_version": schema.since_version, "declared": sorted(declared),
                              "with_fixture": sorted(declared & covered), "without_fixture": sorted(declared - covered),
                              "fixture_count": len(selected), "skip_list": operator in skip})
    payload = {"onnx": onnx.__version__, "model_opset": opset, "operators": inventory, "fixture_count": generated}
    (out / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Opset {opset}: {generated} fixtures, {len(schemas)} operators inventoried", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opset", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-inventory", type=Path, action="append", default=[])
    parser.add_argument("--allow-unverified", action="store_true", help="Run schema-checked cases when the numerical reference cannot evaluate the dtype")
    options = parser.parse_args()
    prepare(options.opset, options.output, options.previous_inventory, options.allow_unverified)
