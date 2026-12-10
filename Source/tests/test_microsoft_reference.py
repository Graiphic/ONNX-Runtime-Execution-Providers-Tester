import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from microsoft_reference import microsoft_reference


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
