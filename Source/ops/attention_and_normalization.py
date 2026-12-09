import numpy as np
import onnx
from onnx import TensorProto, helper

from utils import ONNX_OPSET_VERSION, ONNX_RUNTIME_IR_VERSION, SpecialInputGenerators, SpecialModelBuilders


ATTENTION_SHAPE = (1, 2, 3, 8)


def make_model(op_type, inputs, output_shape):
    onnx.defs.get_schema(op_type, ONNX_OPSET_VERSION, "")
    graph_inputs = [helper.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in inputs]
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)
    node = helper.make_node(op_type, [value.name for value in graph_inputs], [output.name])
    graph = helper.make_graph([node], op_type, graph_inputs, [output])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET_VERSION)], ir_version=ONNX_RUNTIME_IR_VERSION)


def attention_model(op_type):
    inputs = [(name, TensorProto.FLOAT, ATTENTION_SHAPE) for name in ("Q", "K", "V")]
    return make_model(op_type, inputs, ATTENTION_SHAPE)


def attention_inputs(_session):
    rng = np.random.default_rng(42)
    return {name: rng.standard_normal(ATTENTION_SHAPE, dtype=np.float32) for name in ("Q", "K", "V")}


def rms_model(op_type):
    inputs = [("X", TensorProto.FLOAT, (2, 3, 8)), ("scale", TensorProto.FLOAT, (8,))]
    return make_model(op_type, inputs, (2, 3, 8))


def rms_inputs(_session):
    rng = np.random.default_rng(42)
    return {"X": rng.standard_normal((2, 3, 8), dtype=np.float32), "scale": np.linspace(0.5, 1.5, 8, dtype=np.float32)}


def rotary_model(op_type):
    inputs = [
        ("X", TensorProto.FLOAT, ATTENTION_SHAPE), ("cos_cache", TensorProto.FLOAT, (6, 4)),
        ("sin_cache", TensorProto.FLOAT, (6, 4)), ("position_ids", TensorProto.INT64, (1, 3)),
    ]
    return make_model(op_type, inputs, ATTENTION_SHAPE)


def rotary_inputs(_session):
    rng = np.random.default_rng(42)
    angles = np.arange(6, dtype=np.float32)[:, None] * np.array([1.0, 0.1, 0.01, 0.001], dtype=np.float32)
    return {
        "X": rng.standard_normal(ATTENTION_SHAPE, dtype=np.float32), "cos_cache": np.cos(angles),
        "sin_cache": np.sin(angles), "position_ids": np.array([[0, 2, 4]], dtype=np.int64),
    }


SpecialModelBuilders.update(Attention=attention_model, RMSNormalization=rms_model, RotaryEmbedding=rotary_model)
SpecialInputGenerators.update(Attention=attention_inputs, RMSNormalization=rms_inputs, RotaryEmbedding=rotary_inputs)
