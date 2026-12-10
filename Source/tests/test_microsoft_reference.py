import importlib
from pathlib import Path
import unittest

import ml_dtypes
import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

import ops
from inference import compare_outputs, validate_outputs
from microsoft_reference import microsoft_reference
from typed_coverage import compare_typed
from utils import OpTest, SpecialModelBuilders, configure_opset


def fixture(op, feeds, outputs, **attrs):
    node = helper.make_node(op, list(feeds), [name for name, _ in outputs], domain="com.microsoft", **attrs)
    graph_inputs = [
        helper.make_tensor_value_info(name, numpy_helper.from_array(value).data_type, value.shape)
        for name, value in feeds.items()
    ]
    graph_outputs = [helper.make_tensor_value_info(name, dtype, None) for name, dtype in outputs]
    graph = helper.make_graph([node], op, graph_inputs, graph_outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22), helper.make_opsetid("com.microsoft", 1)])


class MicrosoftReferenceTests(unittest.TestCase):
    def test_registered_microsoft_generators_declare_output_ranks(self):
        configure_opset(28)
        for module in Path(ops.__file__).parent.glob("microsoft_*.py"):
            importlib.import_module(f"ops.{module.stem}")
        for operator in sorted(SpecialModelBuilders):
            # Sampling relies on an external model, and the Whisper fixture contains a separate decoder subgraph.
            if not operator.startswith("com.microsoft.") or operator in {"com.microsoft.Sampling", "com.microsoft.WhisperBeamSearch"}:
                continue
            with self.subTest(operator=operator):
                model = OpTest(operator).generate_model()
                checker.check_model(model)
                for output in model.graph.output:
                    if output.type.HasField("tensor_type"):
                        self.assertTrue(output.type.tensor_type.HasField("shape"), output.name)

    def test_absolute_tolerance_is_scoped_to_operator_and_dtype(self):
        reference = np.array([0], dtype=np.float16)
        close = np.array([0.0007], dtype=np.float16)
        compare_outputs([close], [reference], operator="com.microsoft.BiasAdd")
        compare_typed([close], [reference], operator="com.microsoft.BiasAdd")
        with self.assertRaises(AssertionError):
            compare_typed(close, reference, operator="com.microsoft.ComplexMul")
        with self.assertRaises(AssertionError):
            compare_outputs(close.astype(np.float32), reference.astype(np.float32), operator="com.microsoft.BiasAdd")
        with self.assertRaises(AssertionError):
            compare_outputs(np.array([0.02], dtype=np.float16), reference, operator="com.microsoft.BiasAdd")

    def test_low_precision_override_keeps_mask_exact(self):
        reference = np.array([0], dtype=ml_dtypes.bfloat16)
        actual = np.array([0.006], dtype=ml_dtypes.bfloat16)
        kept = np.array([True])
        compare_typed([actual, kept], [reference, kept], operator="com.microsoft.BiasDropout")
        with self.assertRaises(AssertionError):
            compare_typed([actual, ~kept], [reference, kept], operator="com.microsoft.BiasDropout")

    def test_first_pass_uses_the_same_qualified_operator(self):
        feeds = {name: np.zeros((1, 1), dtype=np.float16) for name in ("X", "bias", "residual")}
        model = fixture("BiasAdd", feeds, [("Y", TensorProto.FLOAT16)])
        self.assertEqual(validate_outputs(model, feeds, [np.array([[0.0007]], dtype=np.float16)])["result"], "PASS")
        self.assertEqual(validate_outputs(model, feeds, [np.array([[0.02]], dtype=np.float16)])["result"], "MISMATCH")

    def test_multi_output_fixture_checks_counts_and_first_occurrence_order(self):
        feeds = {"X": np.array([4, 2, 4, 3, 2], dtype=np.float32)}
        model = fixture("Unique", feeds, [("Y", TensorProto.FLOAT), ("indices", TensorProto.INT64), ("counts", TensorProto.INT64)])
        expected, oracle = microsoft_reference(model, feeds)
        self.assertIn("com.microsoft.Unique", oracle)
        np.testing.assert_array_equal(expected[0], np.array([4, 2, 3], dtype=np.float32), strict=True)
        np.testing.assert_array_equal(expected[1], np.array([0, 1, 0, 2, 1], dtype=np.int64), strict=True)
        np.testing.assert_array_equal(expected[2], np.array([2, 2, 1], dtype=np.int64), strict=True)

    def test_scalar_quantization_rounds_even_and_saturates(self):
        feeds = {
            "X": np.array([-1000, -3, -1, 1, 3, 1000], dtype=np.float32),
            "scale": np.array(2, dtype=np.float32),
            "zero": np.array(1, dtype=np.int8),
        }
        model = fixture("QuantizeLinear", feeds, [("Y", TensorProto.INT8)])
        expected, _ = microsoft_reference(model, feeds)
        np.testing.assert_array_equal(expected[0], np.array([-128, -1, 1, 1, 3, 127], dtype=np.int8), strict=True)
        unsupported = dict(feeds, scale=np.array([2], dtype=np.float32))
        self.assertIsNone(microsoft_reference(model, unsupported)[0])

    def test_four_bit_weights_decode_low_nibble_first_and_trim_padding(self):
        feeds = {
            "A": np.array([[2, 3, 5]], dtype=np.float32),
            "B": np.array([[[0x98, 0xFB, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]]], dtype=np.uint8),
            "scale": np.array([[0.5]], dtype=np.float32),
        }
        model = fixture("MatMulNBits", feeds, [("Y", TensorProto.FLOAT)], K=3, N=1, bits=4, block_size=16)
        expected, _ = microsoft_reference(model, feeds)
        np.testing.assert_array_equal(expected[0], np.array([[9]], dtype=np.float32), strict=True)

    def test_bias_dropout_reference_rejects_stochastic_training(self):
        feeds = {
            "X": np.array([[1, 2]], dtype=np.float32),
            "bias": np.array([1, 3], dtype=np.float32),
            "residual": np.array([[2, 4]], dtype=np.float32),
            "ratio": np.array(0.5, dtype=np.float32),
            "training": np.array(False),
        }
        model = fixture("BiasDropout", feeds, [("Y", TensorProto.FLOAT), ("mask", TensorProto.BOOL)])
        expected, _ = microsoft_reference(model, feeds)
        np.testing.assert_array_equal(expected[0], np.array([[4, 9]], dtype=np.float32), strict=True)
        np.testing.assert_array_equal(expected[1], np.array([[True, True]]), strict=True)
        self.assertIsNone(microsoft_reference(model, dict(feeds, training=np.array(True)))[0])
