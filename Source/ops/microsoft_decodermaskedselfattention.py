import numpy as np
from onnx import TensorProto, helper

from utils import ONNX_RUNTIME_IR_VERSION, SpecialInputGenerators, SpecialModelBuilders


OPERATOR = "DecoderMaskedSelfAttention"
NUM_HEADS = 2
HEAD_SIZE = 32
HIDDEN_SIZE = NUM_HEADS * HEAD_SIZE
CACHE_SHAPE = (2, 1, NUM_HEADS, 4, HEAD_SIZE)


def build_model(_op_type):
    shapes = {
        "X": (1, 1, HIDDEN_SIZE), "weights": (HIDDEN_SIZE, 3 * HIDDEN_SIZE),
        "bias": (3 * HIDDEN_SIZE,), "past": CACHE_SHAPE,
    }
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in shapes.items()]
    inputs.append(helper.make_tensor_value_info("past_sequence_length", TensorProto.INT32, (1,)))
    outputs = [
        helper.make_tensor_value_info("Y", TensorProto.FLOAT, (1, 1, HIDDEN_SIZE)),
        helper.make_tensor_value_info("present", TensorProto.FLOAT, CACHE_SHAPE),
    ]
    node = helper.make_node(
        OPERATOR, ["X", "weights", "bias", "", "past", "", "past_sequence_length"], ["Y", "present"],
        domain="com.microsoft", num_heads=NUM_HEADS, past_present_share_buffer=1,
    )
    graph = helper.make_graph([node], OPERATOR, inputs, outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)], ir_version=ONNX_RUNTIME_IR_VERSION)


def generate_inputs(_session):
    rng = np.random.default_rng(42)
    return {
        "X": rng.standard_normal((1, 1, HIDDEN_SIZE), dtype=np.float32),
        "weights": rng.standard_normal((HIDDEN_SIZE, 3 * HIDDEN_SIZE), dtype=np.float32) * 0.1,
        "bias": np.zeros(3 * HIDDEN_SIZE, dtype=np.float32),
        "past": np.zeros(CACHE_SHAPE, dtype=np.float32),
        "past_sequence_length": np.array([0], dtype=np.int32),
    }


SpecialModelBuilders[f"com.microsoft.{OPERATOR}"] = build_model
SpecialInputGenerators[f"com.microsoft.{OPERATOR}"] = generate_inputs
