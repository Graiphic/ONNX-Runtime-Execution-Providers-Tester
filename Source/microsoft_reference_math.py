"""Array and standard-ONNX references for Microsoft contrib fixture signatures."""

import math

import numpy as np
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator


SIMPLE = {"BiasAdd", "BiasDropout", "BiasSoftmax", "BiasSplitGelu", "CDist", "ComplexMul", "ComplexMulConj", "CropAndResize", "ExpandDims",
          "NGramRepeatBlock", "SampleOp", "TorchEmbedding", "UnfoldTensor", "Unique", "RemovePadding", "RestorePadding",
          "Rfft", "Irfft", "ReduceSumInteger", "MatMulInteger16", "Tokenizer"}
FUSED = {"FusedConv", "FusedGemm", "FusedMatMulActivation", "TransposeMatMul", "GemmFastGelu", "GemmFloat8",
         "ConvTransposeWithDynamicPads", "NhwcMaxPool"}
NORM = {"GroupNorm", "SkipGroupNorm", "SkipLayerNormalization", "SkipSimplifiedLayerNormalization", "RotaryEmbedding"}
ATTENTION = {"Attention", "MultiHeadAttention", "QAttention"}


class ReferenceUnavailable(ValueError):
    """The fixture uses a signature that the independent reference does not implement."""


def require(condition):
    if not condition:
        raise ReferenceUnavailable("Unsupported attributes, shape or dtype for the independent reference")


def floating(value):
    return value.dtype.kind == "f" or value.dtype.name == "bfloat16"


def optional(values, index):
    return values[index] if len(values) > index else None


def softmax(x, axis):
    weights = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return weights / np.sum(weights, axis=axis, keepdims=True)


def gelu(x, fast=False):
    if fast:
        inner = np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))
    else:
        inner = np.vectorize(math.erf, otypes=[np.float64])(x / math.sqrt(2))
    return 0.5 * x * (1 + inner)


def standard_op(op, inputs, attrs):
    """Evaluate one standard ONNX operator independently of ONNX Runtime."""
    names = [f"X{i}" for i in range(len(inputs))]
    value_infos = [helper.make_tensor_value_info(name, numpy_helper.from_array(value).data_type, value.shape)
                   for name, value in zip(names, inputs, strict=True)]
    node = helper.make_node(op, names, ["Y"], **attrs)
    output = helper.make_tensor_value_info("Y", value_infos[0].type.tensor_type.elem_type, None)
    graph = helper.make_graph([node], "standard_reference", value_infos, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10)
    return ReferenceEvaluator(model).run(None, dict(zip(names, inputs, strict=True)))[0]


def simple_reference(op, values, attrs):
    x = values[0]
    if op in {"BiasAdd", "BiasSoftmax", "BiasSplitGelu"}:
        require(floating(x) and floating(values[1]))
        combined = x.astype(np.float64) + values[1]
        if op == "BiasAdd":
            require(len(values) == 3 and not attrs and values[2].shape == x.shape)
            return (combined + values[2]).astype(x.dtype)
        if op == "BiasSoftmax":
            require(len(values) == 2 and combined.shape == x.shape and set(attrs) <= {"axis", "is_inner_broadcast"}
                    and (values[1].shape == x.shape or attrs.get("is_inner_broadcast", 0) == 0))
            axis = attrs.get("axis", -1)
            require(-x.ndim <= axis < x.ndim)
            width = math.prod(x.shape[axis % x.ndim:])
            return softmax(combined.reshape(-1, width), -1).reshape(x.shape).astype(x.dtype)
        require(len(values) == 2 and not attrs and combined.shape[-1] % 2 == 0)
        left, right = np.split(combined, 2, axis=-1)
        return (left * gelu(right)).astype(x.dtype)
    if op == "BiasDropout":
        require(2 <= len(values) <= 5 and set(attrs) <= {"seed"} and floating(x))
        require(values[1].shape in {x.shape, (x.shape[-1],)} and values[1].dtype == x.dtype)
        ratio, training = optional(values, 3), optional(values, 4)
        require(training is None or not training.item() or (ratio is not None and ratio.item() == 0))
        residual = optional(values, 2)
        require(residual is None or (residual.shape == x.shape and residual.dtype == x.dtype))
        result = (x + values[1]).astype(x.dtype)
        if residual is not None:
            result = (result + residual).astype(x.dtype)
        return [result, np.ones(x.shape, dtype=np.bool_)]
    if op == "Tokenizer":
        return tokenize(values, attrs)
    if op == "CDist":
        require(len(values) == 2 and set(attrs) <= {"metric"} and floating(x) and values[1].dtype == x.dtype)
        require(x.ndim == values[1].ndim == 2 and x.shape[-1] == values[1].shape[-1])
        difference = x[:, None, :].astype(np.float64) - values[1][None, :, :]
        distance = np.sum(difference**2, axis=-1)
        metric = attrs.get("metric", b"sqeuclidean")
        require(metric in {b"euclidean", b"sqeuclidean"})
        return (np.sqrt(distance) if metric == b"euclidean" else distance).astype(x.dtype)
    if op in {"ComplexMul", "ComplexMulConj"}:
        require(len(values) == 2 and not attrs and floating(x) and values[1].dtype == x.dtype)
        require(x.shape[-1] == values[1].shape[-1] == 2)
        a, b = [v[..., 0].astype(np.float64) + 1j * v[..., 1] for v in values]
        z = a * (np.conjugate(b) if op == "ComplexMulConj" else b)
        return np.stack((z.real, z.imag), axis=-1).astype(x.dtype)
    if op == "CropAndResize":
        return crop_and_resize(values, attrs)
    if op == "ExpandDims":
        require(len(values) == 2 and not attrs and values[1].size == 1 and values[1].dtype.kind == "i")
        return np.expand_dims(x, int(values[1].item()))
    if op == "SampleOp":
        require(len(values) == 1 and not attrs)
        return x.copy()
    if op == "TorchEmbedding":
        require(len(values) == 2 and not attrs and x.ndim == 2 and values[1].dtype.kind == "i")
        require(np.all((values[1] >= 0) & (values[1] < x.shape[0])))
        return x[values[1]]
    if op == "UnfoldTensor":
        require(len(values) == 1 and set(attrs) == {"dim", "size", "step"} and attrs["size"] > 0 and attrs["step"] > 0)
        axis = attrs["dim"] % x.ndim
        require(-x.ndim <= attrs["dim"] < x.ndim)
        view = np.lib.stride_tricks.sliding_window_view(x, attrs["size"], axis=axis)
        slices = (slice(None),) * axis + (slice(None, None, attrs["step"]),)
        return view[slices].copy()
    if op == "Unique":
        require(len(values) == 1 and not attrs and x.ndim == 1 and (not floating(x) or np.isfinite(x).all()))
        items, first, inverse, count = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
        order = np.argsort(first)
        mapping = np.argsort(order)
        return [items[order], mapping[inverse].astype(np.int64), count[order].astype(np.int64)]
    if op == "RemovePadding":
        require(len(values) == 2 and not attrs and x.ndim == 3 and floating(x))
        lengths = values[1]
        batch, sequence, width = x.shape
        require(lengths.dtype == np.int32 and lengths.shape == (batch,) and np.all((lengths >= 0) & (lengths <= sequence)))
        keep = (np.arange(sequence) < lengths[:, None]).reshape(-1)
        offsets = np.concatenate((np.flatnonzero(keep), np.flatnonzero(~keep))).reshape(batch, sequence).astype(np.int32)
        cumulative = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        return [x.reshape(-1, width)[keep], offsets, cumulative, np.array([lengths.max()], dtype=np.int32)]
    if op == "RestorePadding":
        require(len(values) == 2 and not attrs and x.ndim == 2 and floating(x))
        offsets = values[1]
        require(offsets.ndim == 2 and offsets.dtype == np.int32 and x.shape[0] <= offsets.size)
        flat = offsets.ravel()
        require(np.array_equal(np.sort(flat), np.arange(offsets.size)))
        restored = np.zeros((offsets.size, x.shape[-1]), dtype=x.dtype)
        restored[flat[:x.shape[0]]] = x
        return restored.reshape(*offsets.shape, x.shape[-1])
    if op == "NGramRepeatBlock":
        require(len(values) == 2 and set(attrs) == {"ngram_size"} and attrs["ngram_size"] > 0)
        scores = values[1].copy()
        require(x.ndim == scores.ndim == 2 and x.shape[0] == scores.shape[0] and x.dtype.kind == "i" and floating(scores))
        size = attrs["ngram_size"]
        for i, sequence in enumerate(x):
            suffix = sequence[-(size - 1):] if size > 1 else sequence[:0]
            for j in range(len(sequence) - size + 1):
                if np.array_equal(sequence[j:j + size - 1], suffix):
                    token = sequence[j + size - 1]
                    require(0 <= token < scores.shape[1])
                    scores[i, token] = -np.inf
        return scores
    if op in {"Rfft", "Irfft"}:
        require(len(values) == 1 and floating(x) and set(attrs) <= {"signal_ndim", "onesided", "normalized"})
        require(attrs.get("signal_ndim", 1) == 1 and attrs.get("onesided", 1) == 1 and attrs.get("normalized", 0) in (0, 1))
        mode = "ortho" if attrs.get("normalized", 0) else "backward"
        if op == "Rfft":
            z = np.fft.rfft(x.astype(np.float64), axis=-1, norm=mode)
            return np.stack((z.real, z.imag), axis=-1).astype(x.dtype)
        require(x.ndim >= 2 and x.shape[-1] == 2 and x.shape[-2] > 1)
        z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
        return np.fft.irfft(z, axis=-1, norm=mode).astype(x.dtype)
    if op == "ReduceSumInteger":
        require(len(values) == 1 and set(attrs) <= {"axes", "keepdims"} and x.dtype in (np.int8, np.uint8))
        dtype = np.int32 if x.dtype == np.int8 else np.uint32
        axes = tuple(attrs["axes"]) if "axes" in attrs else None
        return x.sum(axis=axes, keepdims=bool(attrs.get("keepdims", 1)), dtype=dtype)
    require(op == "MatMulInteger16" and len(values) == 2 and not attrs)
    require(x.dtype in (np.int16, np.uint16) and values[1].dtype == x.dtype)
    dtype = np.int32 if x.dtype == np.int16 else np.uint32
    return (x.astype(np.int64) @ values[1].astype(np.int64)).astype(dtype)


def crop_and_resize(values, attrs):
    require(len(values) == 4 and set(attrs) <= {"mode", "extrapolation_value"} and attrs.get("mode", b"bilinear") == b"bilinear")
    x, rois, indices, window = values
    require(floating(x) and x.ndim == 4 and rois.ndim == 2 and rois.shape[1] == 4)
    require(indices.shape == (len(rois),) and indices.dtype.kind == "i" and window.shape == (2,) and window.dtype.kind == "i")
    require(np.isfinite(rois).all() and np.all((indices >= 0) & (indices < x.shape[0])) and np.all(window > 0))
    _, channels, height, width = x.shape
    out_h, out_w = map(int, window)
    data = x.astype(np.float64)
    expected = np.full((len(rois), channels, out_h, out_w), attrs.get("extrapolation_value", 0.0), dtype=x.dtype)
    for i, (y0, x0, y1, x1) in enumerate(rois.astype(np.float64)):
        ys = np.linspace(y0, y1, out_h) if out_h > 1 else [(y0 + y1) / 2]
        xs = np.linspace(x0, x1, out_w) if out_w > 1 else [(x0 + x1) / 2]
        for r, ny in enumerate(ys):
            for c, nx in enumerate(xs):
                y, x_pos = ny * (height - 1), nx * (width - 1)
                if 0 <= y <= height - 1 and 0 <= x_pos <= width - 1:
                    iy, ix = math.floor(y), math.floor(x_pos)
                    fy, fx = y - iy, x_pos - ix
                    yy, xx = min(iy + 1, height - 1), min(ix + 1, width - 1)
                    image = data[indices[i]]
                    upper = image[:, iy, ix] * (1 - fx) + image[:, iy, xx] * fx
                    lower = image[:, yy, ix] * (1 - fx) + image[:, yy, xx] * fx
                    expected[i, :, r, c] = upper * (1 - fy) + lower * fy
    return expected


def tokenize(values, attrs):
    require(len(values) == 1 and set(attrs) == {"mark", "mincharnum", "pad_value", "separators"})
    require(attrs["separators"] == [b" "] and attrs["mark"] in {0, 1} and attrs["mincharnum"] >= 1)
    x = values[0]
    require(x.ndim in {1, 2} and x.dtype.kind in "OU")
    if not x.size:
        return x.copy()
    require(all(isinstance(value, str) for value in x.flat))
    tokens = [[token for token in value.split(" ") if len(token) >= attrs["mincharnum"]] for value in x.flat]
    depth = max(map(len, tokens))
    if not depth:
        return np.empty((*x.shape, 0), dtype=object)
    if attrs["mark"]:
        tokens = [["\x02", *items, "\x03"] for items in tokens]
        depth += 2
    pad = attrs["pad_value"].decode("utf-8")
    return np.asarray([items + [pad] * (depth - len(items)) for items in tokens], dtype=object).reshape(*x.shape, depth)


def fused_reference(op, values, attrs):
    x = values[0]
    if op in {"FusedConv", "ConvTransposeWithDynamicPads", "NhwcMaxPool"}:
        options = dict(attrs)
        if op == "NhwcMaxPool":
            require(len(values) == 1 and x.ndim >= 3 and x.dtype in (np.int8, np.uint8))
            return np.moveaxis(standard_op("MaxPool", [np.moveaxis(x, -1, 1)], options), 1, -1)
        require(len(values) >= 2 and floating(x))
        if op == "FusedConv":
            require(options.pop("activation", b"") in {b"Relu", b""} and "activation_params" not in options)
            inputs = [value.astype(np.float64) for value in values if value is not None]
            result = standard_op("Conv", inputs, options)
            return (np.maximum(result, 0) if attrs.get("activation") == b"Relu" else result).astype(x.dtype)
        require(len(values) in {3, 4} and values[2].ndim == 1 and "pads" not in options)
        options["pads"] = values[2].astype(int).tolist()
        inputs = [value.astype(np.float64) for i, value in enumerate(values) if i != 2 and value is not None]
        return standard_op("ConvTranspose", inputs, options).astype(x.dtype)

    require(len(values) >= 2 and floating(x) and floating(values[1]))
    a, b = [value.astype(np.float64) for value in values[:2]]
    if op in {"FusedGemm", "GemmFloat8"}:
        require(set(attrs) <= {"activation", "alpha", "beta", "transA", "transB", "dtype"})
        require(a.ndim == b.ndim == 2 and not any(value is not None for value in values[3:]))
    elif op == "GemmFastGelu":
        require(not attrs and len(values) in {2, 3})
    else:
        require(set(attrs) <= {"alpha", "transA", "transB", "transBatchA", "transBatchB", "activation"})
        require(len(values) == 2 and not attrs.get("transBatchA", 0) and not attrs.get("transBatchB", 0))
    if attrs.get("transA", 0):
        a = a.swapaxes(-1, -2)
    if attrs.get("transB", 0):
        b = b.swapaxes(-1, -2)
    result = attrs.get("alpha", 1.0) * (a @ b)
    if optional(values, 2) is not None:
        result += attrs.get("beta", 1.0) * values[2]
    if op == "GemmFastGelu":
        result = gelu(result, fast=True)
    activation = attrs.get("activation", b"")
    require(activation in {b"", b"NONE", b"Relu"})
    if activation == b"Relu":
        result = np.maximum(result, 0)
    dtype = helper.tensor_dtype_to_np_dtype(attrs.get("dtype", 1)) if op == "GemmFloat8" else x.dtype
    return result.astype(dtype)


def normalization(op, values, attrs):
    source = values[0]
    require(floating(source))
    if op == "RotaryEmbedding":
        require(len(values) == 4 and set(attrs) <= {"interleaved", "is_packed_batching", "num_heads", "rotary_embedding_dim", "scale"})
        require(source.ndim == 4 and not attrs.get("is_packed_batching", 0) and attrs.get("scale", 1.0) == 1.0)
        data, positions, cos, sin = values
        width = attrs.get("rotary_embedding_dim", 0) or data.shape[-1]
        require(positions.shape == (data.shape[0], data.shape[2]) and positions.dtype.kind == "i")
        require(cos.shape == sin.shape and cos.ndim == 2 and 0 < width <= data.shape[-1] and width == 2 * cos.shape[-1])
        require(np.all((positions >= 0) & (positions < cos.shape[0])))
        first = data[..., :width].astype(np.float64)
        cos, sin = cos[positions][:, None], sin[positions][:, None]
        if attrs.get("interleaved", 0):
            real, imag = first[..., ::2], first[..., 1::2]
            rotated = np.stack((real * cos - imag * sin, real * sin + imag * cos), axis=-1).reshape(first.shape)
        else:
            real, imag = np.split(first, 2, axis=-1)
            rotated = np.concatenate((real * cos - imag * sin, real * sin + imag * cos), axis=-1)
        return np.concatenate((rotated.astype(data.dtype), data[..., width:]), axis=-1)
    if op in {"GroupNorm", "SkipGroupNorm"}:
        require(set(attrs) <= {"groups", "epsilon", "activation", "channels_last"} and attrs.get("activation", 0) == 0)
        require(len(values) == 3 if op == "GroupNorm" else len(values) in (4, 5))
        x, gamma, beta = values[:3]
        x = x.astype(np.float64)
        if op == "SkipGroupNorm":
            x += values[3]
            if optional(values, 4) is not None:
                require(attrs.get("channels_last", 1) == 1)
                x += values[4]
        channels_last = bool(attrs.get("channels_last", 1))
        if channels_last:
            x = np.moveaxis(x, -1, 1)
        groups = attrs["groups"]
        require(x.ndim >= 3 and groups > 0 and x.shape[1] % groups == 0 and gamma.shape == beta.shape == (x.shape[1],))
        grouped = x.reshape(x.shape[0], groups, -1)
        centered = grouped - grouped.mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + attrs.get("epsilon", 1e-5))
        affine_shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
        result = normalized.reshape(x.shape) * gamma.reshape(affine_shape) + beta.reshape(affine_shape)
        return (np.moveaxis(result, 1, -1) if channels_last else result).astype(source.dtype)

    require(set(attrs) <= {"epsilon"} and source.ndim >= 2 and values[1].shape == source.shape)
    require(values[2].shape == (source.shape[-1],))
    x = source.astype(np.float64) + values[1]
    rms_only = op == "SkipSimplifiedLayerNormalization"
    beta = None if rms_only else optional(values, 3)
    bias = optional(values, 3 if rms_only else 4)
    require(len(values) <= (4 if rms_only else 5) and (bias is None or bias.shape == values[2].shape))
    if bias is not None:
        x += bias
    centered = x if rms_only else x - x.mean(axis=-1, keepdims=True)
    result = centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + attrs.get("epsilon", 1e-5)) * values[2]
    return (result + beta if beta is not None else result).astype(source.dtype)


def attention(op, values, attrs):
    require(set(attrs) <= {"num_heads", "scale", "mask_filter_value", "qkv_hidden_sizes", "unidirectional", "do_rotary"})
    require(not attrs.get("unidirectional", 0) and not attrs.get("do_rotary", 0))
    heads = attrs["num_heads"]
    require(heads > 0)
    while values and values[-1] is None:
        values = values[:-1]
    if op == "MultiHeadAttention":
        require(len(values) == 3 and all(value.ndim == 3 and value.dtype == values[0].dtype for value in values))
        q, k, v = [value.astype(np.float64) for value in values]
        dtype = values[0].dtype
    else:
        require(len(values) == (5 if op == "QAttention" else 3))
        x, w, bias = values[:3]
        dtype = bias.dtype
        require(x.ndim == 3 and w.ndim == 2 and bias.ndim == 1 and floating(bias))
        x, w = x.astype(np.float64), w.astype(np.float64)
        if op == "QAttention":
            require(all(value.ndim == 0 and value.item() > 0 for value in values[3:]))
            x *= values[3]
            w *= values[4]
        projected = x @ w + bias
        sizes = attrs.get("qkv_hidden_sizes", [projected.shape[-1] // 3] * 3)
        require(len(sizes) == 3 and sum(sizes) == projected.shape[-1])
        q, k, v = np.split(projected, np.cumsum(sizes)[:-1], axis=-1)
    require((dtype.kind == "f" or dtype.name == "bfloat16") and q.shape[-1] == k.shape[-1] and k.shape[:2] == v.shape[:2])
    require(all(value.shape[-1] % heads == 0 and value.shape[-1] > 0 for value in (q, k, v)))
    q, k, v = [value.reshape(*value.shape[:2], heads, -1).swapaxes(1, 2) for value in (q, k, v)]
    scores = (q @ k.swapaxes(-1, -2)) * (attrs.get("scale", 0.0) or 1.0 / math.sqrt(q.shape[-1]))
    return (softmax(scores, axis=-1) @ v).swapaxes(1, 2).reshape(q.shape[0], q.shape[2], -1).astype(dtype)
