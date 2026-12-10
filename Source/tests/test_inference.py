import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from onnx import TensorProto, helper

from inference import name_targets, read_placement, validate_outputs


CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"


def kernel(node, op, provider):
    return {"cat": "Node", "name": f"{node}_kernel_time", "args": {"op_name": op, "provider": provider}}


class PlacementTests(unittest.TestCase):
    def placement(self, events, targets=None):
        if targets is None:
            targets = {"target": "Add"}
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.json"
            profile.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            return read_placement(profile, targets, CUDA)["placement"]

    def test_copies_do_not_count_as_compute(self):
        self.assertEqual(self.placement([kernel("target", "Add", CUDA), kernel("copy", "MemcpyToHost", CPU)]), "DIRECT")

    def test_fallback_is_observed_on_the_named_target(self):
        self.assertEqual(self.placement([kernel("target", "Add", CPU)]), "FALLBACK")

    def test_both_target_instances_are_required(self):
        targets = {"target": "Add", "second": "Add"}
        events = [kernel("target", "Add", CUDA)]
        self.assertEqual(self.placement(events, targets), "UNKNOWN")
        self.assertEqual(self.placement(events + [kernel("second", "Add", CPU)], targets), "MIXED")

    def test_empty_fused_and_same_type_unrelated_profiles_are_unknown(self):
        for events in ([], [kernel("target", "FusedAdd", CUDA)], [kernel("helper", "Add", CUDA)]):
            with self.subTest(events=events):
                self.assertEqual(self.placement(events), "UNKNOWN")

    def test_missing_provider_is_unknown(self):
        self.assertEqual(self.placement([kernel("target", "Add", None)]), "UNKNOWN")

    def test_tensorrt_joins_executed_partitions_to_named_targets(self):
        event = f"{TRT}_TRTKernel_graph_example_0_0"
        target = helper.make_node("Add", ["X", "Y"], ["Z"], name="target")
        original = helper.make_model(helper.make_graph([target], "fixture", [], []))
        same_name_other_domain = helper.make_node("Add", ["X", "Y"], ["Z"], name="target", domain="com.microsoft")
        helper_node = helper.make_node("Add", ["X", "Y"], ["Z"], name="helper")
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            profile = folder / "profile.json"
            profile.write_text(json.dumps([kernel(event, "TRTKernel_graph_example_0", TRT)]), encoding="utf-8")

            def placement():
                return read_placement(profile, {"target": "Add"}, TRT, model=original, partition_dir=folder)

            dump = folder / f"{event}.onnx"
            (folder / "some_unexecuted_partition.onnx").write_bytes(original.SerializeToString())
            self.assertEqual(placement()["placement"], "UNKNOWN")
            for unrelated in (same_name_other_domain, helper_node):
                dump.write_bytes(helper.make_model(helper.make_graph([unrelated], "unrelated", [], [])).SerializeToString())
                self.assertEqual(placement()["placement"], "UNKNOWN")
            dump.write_bytes(b"corrupt dump")
            self.assertEqual(placement()["placement"], "UNKNOWN")
            dump.write_bytes(original.SerializeToString())
            result = placement()
            self.assertEqual(result["placement"], "DIRECT")
            self.assertEqual(result["matched_targets"], ["target"])
            self.assertEqual(result["tensorrt_partitions"][0]["event"], event)
            profile.write_text(json.dumps([kernel(event, "TRTKernel_graph_example_0", TRT), kernel("aux", "Relu", CPU)]), encoding="utf-8")
            self.assertEqual(placement()["placement"], "MIXED")
            profile.write_text(json.dumps([kernel("target", "Add", CUDA)]), encoding="utf-8")
            self.assertEqual(placement()["placement"], "FALLBACK")
            self.assertNotIn("tensorrt_partitions", placement())


class ValidationTests(unittest.TestCase):
    def test_output_must_match_shape_dtype_and_values(self):
        value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        node = helper.make_node("Relu", ["x"], ["y"])
        model = helper.make_model(helper.make_graph([node], "relu", [value], [output]),
                                  opset_imports=[helper.make_opsetid("", 22)], ir_version=10)
        self.assertEqual(name_targets(model, "Relu"), {"__coverage_target_0": "Relu"})
        feed = {"x": np.array([-1, 2], dtype=np.float32)}
        expected = np.array([0, 2], dtype=np.float32)
        self.assertEqual(validate_outputs(model, feed, [expected])["result"], "PASS")
        for actual in (expected + 1, expected.astype(np.float64), expected.reshape(1, 2)):
            with self.subTest(actual=actual):
                self.assertEqual(validate_outputs(model, feed, [actual])["result"], "MISMATCH")
        self.assertEqual(validate_outputs(model, feed, None)["result"], "UNVERIFIED")

    def test_microsoft_reference_checks_outputs_with_the_same_verdicts(self):
        value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])
        output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])
        node = helper.make_node("Gelu", ["x"], ["y"], domain="com.microsoft")
        model = helper.make_model(helper.make_graph([node], "contrib", [value], [output]),
                                  opset_imports=[helper.make_opsetid("", 28), helper.make_opsetid("com.microsoft", 1)], ir_version=10)
        feed = {"x": np.array([-1, 0, 1], dtype=np.float32)}
        expected = np.array([-0.15865525, 0, 0.84134475], dtype=np.float32)
        self.assertEqual(validate_outputs(model, feed, [expected])["result"], "PASS")
        self.assertEqual(validate_outputs(model, feed, [expected + 1])["result"], "MISMATCH")
        model.opset_import[-1].version = 2
        self.assertEqual(validate_outputs(model, feed, [expected])["result"], "UNVERIFIED")
