"""Scalar-quantization references, independent of ONNX Runtime kernels."""

import numpy as np
from onnx import helper

from microsoft_reference_math import floating, optional, require, softmax, standard_op


UNARY = {"QLinearLeakyRelu", "QLinearSigmoid", "QLinearReduceMean", "QLinearSoftmax",
         "QLinearAveragePool", "QLinearGlobalAveragePool"}
QUANTIZED = UNARY | {"QuantizeLinear", "DequantizeLinear", "QLinearAdd", "QLinearMul", "QLinearWhere", "QLinearConcat",
                     "QLinearConv", "MatMulIntegerToFloat", "DynamicQuantizeMatMul", "QGemm", "MatMulNBits",
                     "DequantizeWithOrder"}


def scalar_scale(value):
    require(value is not None and value.ndim == 0 and floating(value))
    scale = float(value.item())
    require(np.isfinite(scale) and scale > 0)
    return scale


def dequantize(value, scale, zero=None):
    require(value is not None and value.dtype.kind in "iu")
    require(zero is None or (zero.ndim == 0 and zero.dtype == value.dtype))
    return (value.astype(np.float64) - (zero.item() if zero is not None else 0)) * scalar_scale(scale)


def quantize(value, scale, zero):
    require(zero is not None and zero.ndim == 0 and zero.dtype in (np.int8, np.uint8))
    limits = np.iinfo(zero.dtype)
    return np.clip(np.rint(value / scalar_scale(scale)) + zero.item(), limits.min, limits.max).astype(zero.dtype)


def unary(op, values, attrs):
    require(len(values) == 5)
    x = dequantize(*values[:3])
    if op == "QLinearLeakyRelu":
        require(set(attrs) <= {"alpha"})
        y = np.where(x >= 0, x, x * attrs.get("alpha", 0.01))
    elif op == "QLinearSigmoid":
        require(not attrs)
        y = np.exp(-np.logaddexp(0.0, -x))
    elif op == "QLinearReduceMean":
        require(set(attrs) <= {"axes", "keepdims"})
        axis = tuple(attrs["axes"]) if "axes" in attrs else None
        y = np.mean(x, axis=axis, keepdims=bool(attrs.get("keepdims", 1)))
    elif op == "QLinearSoftmax":
        require(set(attrs) <= {"axis", "opset"})
        opset = attrs.get("opset", 13)
        axis = attrs.get("axis", -1 if opset >= 13 else 1)
        if opset >= 13:
            y = softmax(x, axis)
        else:
            require(-x.ndim <= axis < x.ndim)
            axis %= x.ndim
            width = int(np.prod(x.shape[axis:]))
            y = softmax(x.reshape(-1, width), -1).reshape(x.shape)
    else:
        options = dict(attrs)
        channels_last = bool(options.pop("channels_last", 0))
        if channels_last:
            x = np.moveaxis(x, -1, 1)
        if op == "QLinearGlobalAveragePool":
            require(not options and x.ndim >= 3)
            y = np.mean(x, axis=tuple(range(2, x.ndim)), keepdims=True)
        else:
            require(set(options) <= {"auto_pad", "ceil_mode", "count_include_pad", "kernel_shape", "pads", "strides"})
            y = standard_op("AveragePool", [x], options)
        if channels_last:
            y = np.moveaxis(y, 1, -1)
    return quantize(y, values[3], values[4])


def matmul(op, values, attrs):
    if op == "MatMulIntegerToFloat":
        require(4 <= len(values) <= 7 and not attrs)
        a = dequantize(values[0], values[2], optional(values, 4))
        b = dequantize(values[1], values[3], optional(values, 5))
        bias = optional(values, 6)
        return (a @ b + (bias if bias is not None else 0)).astype(values[2].dtype)
    if op == "DynamicQuantizeMatMul":
        require(3 <= len(values) <= 5 and not attrs and values[0].dtype == np.float32 and np.isfinite(values[0]).all())
        a = values[0].astype(np.float64)
        minimum, maximum = min(float(a.min()), 0), max(float(a.max()), 0)
        require(maximum > minimum)
        scale = np.float32((maximum - minimum) / 255)
        zero = np.uint8(np.clip(np.rint(-minimum / scale), 0, 255))
        a = dequantize(quantize(a, np.asarray(scale), np.asarray(zero)), np.asarray(scale), np.asarray(zero))
        b = dequantize(values[1], values[2], optional(values, 3))
        bias = optional(values, 4)
        return (a @ b + (bias if bias is not None else 0)).astype(np.float32)
    require(op == "QGemm" and 6 <= len(values) <= 9 and set(attrs) <= {"alpha", "transA", "transB"})
    # The fixture variants have no quantized bias; that path depends on the accumulator scaling rules.
    require(optional(values, 6) is None)
    a, b = dequantize(*values[:3]), dequantize(*values[3:6])
    require(a.ndim == b.ndim == 2)
    if attrs.get("transA", 0):
        a = a.T
    if attrs.get("transB", 0):
        b = b.T
    y = (a @ b) * attrs.get("alpha", 1.0)
    if optional(values, 7) is None:
        return y.astype(np.float32)
    return quantize(y, values[7], optional(values, 8))


def matmul_nbits(values, attrs):
    require(3 <= len(values) <= 6 and set(attrs) <= {"K", "N", "block_size", "bits", "weight_prepacked", "accuracy_level"})
    require(attrs.get("bits", 4) == 4 and attrs.get("weight_prepacked", 0) == 0 and attrs.get("accuracy_level", 0) in (0, 1))
    a, packed, scales = values[:3]
    size, k, n = attrs["block_size"], attrs["K"], attrs["N"]
    require(size >= 16 and size & (size - 1) == 0 and k > 0 and n > 0 and a.shape[-1] == k and floating(a))
    blocks = (k + size - 1) // size
    require(packed.dtype == np.uint8 and packed.shape == (n, blocks, size // 2) and scales.shape == (n, blocks))
    require(optional(values, 3) is None and optional(values, 4) is None)
    unpacked = np.stack((packed & 15, packed >> 4), axis=-1).reshape(n, blocks, size).astype(np.float64)
    weights = ((unpacked - 8) * scales[..., None]).reshape(n, blocks * size)[:, :k]
    bias = optional(values, 5)
    require(bias is None or bias.shape == (n,))
    return (a.astype(np.float64) @ weights.T + (bias if bias is not None else 0)).astype(a.dtype)


def quantized_reference(op, values, attrs):
    if op == "MatMulNBits":
        return matmul_nbits(values, attrs)
    if op == "DequantizeWithOrder":
        require(len(values) == 2 and set(attrs) == {"order_input", "order_output", "to"})
        require(attrs["order_input"] == attrs["order_output"] == 1 and attrs["to"] in {1, 10} and values[0].dtype == np.int8)
        return dequantize(*values).astype(helper.tensor_dtype_to_np_dtype(attrs["to"]))
    if op == "QuantizeLinear":
        require(len(values) in {2, 3} and set(attrs) <= {"axis"} and floating(values[0]))
        zero = optional(values, 2)
        return quantize(values[0].astype(np.float64), values[1], zero if zero is not None else np.array(0, dtype=np.uint8))
    if op == "DequantizeLinear":
        require(len(values) in {2, 3} and set(attrs) <= {"axis"})
        return dequantize(values[0], values[1], optional(values, 2)).astype(values[1].dtype)
    if op in UNARY:
        return unary(op, values, attrs)
    if op in {"MatMulIntegerToFloat", "DynamicQuantizeMatMul", "QGemm"}:
        return matmul(op, values, attrs)
    if op in {"QLinearAdd", "QLinearMul", "QLinearWhere"}:
        condition = values[0] if op == "QLinearWhere" else None
        args = values[1:] if condition is not None else values
        require(len(args) == 8 and not attrs)
        a, b = dequantize(*args[:3]), dequantize(*args[3:6])
        if condition is not None:
            require(condition.dtype == np.bool_)
            y = np.where(condition, a, b)
        else:
            y = a + b if op == "QLinearAdd" else a * b
        return quantize(y, args[6], args[7])
    if op == "QLinearConcat":
        require(len(values) >= 5 and (len(values) - 2) % 3 == 0 and set(attrs) == {"axis"})
        parts = [dequantize(*values[i:i + 3]) for i in range(2, len(values), 3)]
        return quantize(np.concatenate(parts, axis=attrs["axis"]), values[0], values[1])
    require(op == "QLinearConv" and len(values) in {8, 9})
    options = dict(attrs)
    require(options.pop("channels_last", 0) == 0)
    require(set(options) <= {"auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"})
    args = [dequantize(*values[:3]), dequantize(*values[3:6])]
    if optional(values, 8) is not None:
        args.append(values[8].astype(np.float64) * scalar_scale(values[1]) * scalar_scale(values[4]))
    return quantize(standard_op("Conv", args, options), values[6], values[7])
