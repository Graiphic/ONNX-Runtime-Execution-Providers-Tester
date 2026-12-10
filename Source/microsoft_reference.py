"""Independent numerical references for supported single-node Microsoft contrib fixtures."""

import math

import numpy as np
from onnx import helper, numpy_helper

from microsoft_reference_math import (
    ATTENTION, FUSED, NORM, SIMPLE, attention, floating, fused_reference, gelu, normalization, require, simple_reference,
)
from microsoft_reference_quantized import QUANTIZED, quantized_reference


ACTIVATIONS = {"BiasGelu", "FastGelu", "Gelu", "QuickGelu"}
ORIGINAL_OPERATORS = ACTIVATIONS | {"FusedMatMul", "GatherND", "GridSample", "Inverse", "Pad", "Range", "Trilu"}
SUPPORTED_OPERATORS = ORIGINAL_OPERATORS | SIMPLE | FUSED | NORM | ATTENTION | QUANTIZED


def activation(op, values, attrs):
    source = values[0]
    require(floating(source))
    x = source.astype(np.float64)
    if op == "QuickGelu":
        require(len(values) == 1 and set(attrs) <= {"alpha"})
        alpha = attrs.get("alpha", 1.702)
        scaled = alpha * x
        # Stable sigmoid for large positive or negative activations.
        sig = np.exp(-np.logaddexp(0.0, -scaled))
        return (x * sig).astype(source.dtype)
    require(not attrs and len(values) in ({1, 2} if op == "FastGelu" else {2} if op == "BiasGelu" else {1}))
    if len(values) == 2:
        bias = values[1]
        require(x.ndim > 0 and bias.shape == (x.shape[-1],) and bias.dtype == source.dtype)
        x = x + bias
    return gelu(x, fast=op == "FastGelu").astype(source.dtype)


def grid_sample(values, attrs):
    require(len(values) == 2 and attrs == {"align_corners": 1, "mode": b"bilinear", "padding_mode": b"zeros"})
    data, grid = values
    require(data.ndim == grid.ndim == 4 and grid.shape[0] == data.shape[0] and grid.shape[-1] == 2)
    require(floating(data) and floating(grid) and np.isfinite(grid).all())
    n, channels, height, width = data.shape
    expected = np.empty((n, channels, *grid.shape[1:3]), dtype=data.dtype)
    data = data.astype(np.float64)
    for batch, row, column in np.ndindex(grid.shape[:3]):
        gx, gy = map(float, grid[batch, row, column])
        ix, iy = (gx + 1) * (width - 1) / 2, (gy + 1) * (height - 1) / 2
        left, top = math.floor(ix), math.floor(iy)
        wx, wy = ix - left, iy - top
        point = np.zeros(channels, dtype=np.float64)
        for px, x_weight in ((left, 1 - wx), (left + 1, wx)):
            for py, y_weight in ((top, 1 - wy), (top + 1, wy)):
                if 0 <= px < width and 0 <= py < height:
                    point += x_weight * y_weight * data[batch, :, py, px]
        expected[batch, :, row, column] = point
    return expected


def evaluate(op, values, attrs):
    if op in ACTIVATIONS:
        return activation(op, values, attrs)
    if op == "GatherND":
        require(len(values) == 2 and set(attrs) <= {"batch_dims"} and attrs.get("batch_dims", 0) == 0)
        data, indices = values
        require(indices.dtype.kind == "i" and indices.ndim > 0 and 0 < indices.shape[-1] <= data.ndim)
        return data[tuple(np.moveaxis(indices, -1, 0))]
    if op == "GridSample":
        return grid_sample(values, attrs)
    if op == "Pad":
        require(len(values) in {2, 3} and set(attrs) <= {"mode"} and attrs.get("mode", b"constant") == b"constant")
        data, pads = values[:2]
        require(pads.dtype.kind == "i" and pads.shape == (2 * data.ndim,) and np.all(pads >= 0))
        if len(values) == 3:
            require(values[2].ndim == 0 and values[2].dtype == data.dtype)
        before, after = np.split(pads, 2)
        return np.pad(data, tuple(zip(before, after, strict=True)), constant_values=values[2].item() if len(values) == 3 else 0)
    if op == "Range":
        require(len(values) == 3 and not attrs and all(value.ndim == 0 and value.dtype == values[0].dtype for value in values))
        start, limit, step = [value.item() for value in values]
        # Integral scalar values avoid rounding ambiguity at a fractional limit.
        require(all(math.isfinite(value) and value == int(value) for value in (start, limit, step)) and step != 0)
        return np.arange(int(start), int(limit), int(step)).astype(values[0].dtype)
    if op == "Trilu":
        upper = attrs.get("upper", 1)
        require(len(values) in {1, 2} and set(attrs) <= {"upper"} and upper in {0, 1} and values[0].ndim >= 2)
        if len(values) == 2:
            require(values[1].ndim == 0 and values[1].dtype.kind == "i")
        k = values[1].item() if len(values) == 2 else 0
        return (np.triu if upper else np.tril)(values[0], k=k)
    if op == "Inverse":
        require(len(values) == 1 and not attrs and floating(values[0]) and values[0].ndim >= 2)
        return np.linalg.inv(values[0].astype(np.float64)).astype(values[0].dtype)
    if op == "FusedMatMul":
        require(len(values) == 2 and set(attrs) <= {"alpha", "transA", "transB", "transBatchA", "transBatchB"})
        require(not attrs.get("transBatchA", 0) and not attrs.get("transBatchB", 0))
        a, b = values
        require(a.ndim >= 2 and b.ndim >= 2 and floating(a) and a.dtype == b.dtype)
        left, right = a.astype(np.float64), b.astype(np.float64)
        if attrs.get("transA", 0):
            left = left.swapaxes(-1, -2)
        if attrs.get("transB", 0):
            right = right.swapaxes(-1, -2)
        return (attrs.get("alpha", 1.0) * (left @ right)).astype(a.dtype)
    raise ValueError(f"No independent numerical reference for {op}")


def evaluate_expanded(op, values, attrs):
    if op in SIMPLE:
        return simple_reference(op, values, attrs)
    if op in FUSED:
        return fused_reference(op, values, attrs)
    if op in NORM:
        return normalization(op, values, attrs)
    if op in ATTENTION:
        return attention(op, values, attrs)
    return quantized_reference(op, values, attrs)


def microsoft_reference(model, feeds):
    """Return expected outputs and an oracle label, or no reference outside the supported signatures."""
    unavailable = "No independent numerical reference for this Microsoft fixture"
    if len(model.graph.node) != 1:
        return None, unavailable
    node = model.graph.node[0]
    if node.domain != "com.microsoft" or node.op_type not in SUPPORTED_OPERATORS:
        return None, unavailable
    if not any(item.domain == "com.microsoft" and item.version == 1 for item in model.opset_import):
        return None, unavailable
    if not node.output or not all(node.output) or [value.name for value in model.graph.output] != list(node.output):
        return None, unavailable
    initializers = {item.name: item for item in model.graph.initializer}
    try:
        values = [None if not name else np.asarray(feeds[name] if name in feeds else numpy_helper.to_array(initializers[name]))
                  for name in node.input]
        attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if node.op_type in ORIGINAL_OPERATORS:
            require(all(value is not None for value in values))
            result = evaluate(node.op_type, values, attributes)
        else:
            result = evaluate_expanded(node.op_type, values, attributes)
        expected = [np.asarray(value) for value in result] if isinstance(result, list) else [np.asarray(result)]
        require(len(expected) == len(model.graph.output))
        for output, value in zip(model.graph.output, expected, strict=True):
            declared = output.type.tensor_type.elem_type
            require(declared != 0 and numpy_helper.from_array(value).data_type == declared)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError, OverflowError, FloatingPointError):
        return None, unavailable
    label = "Independent NumPy reference" if node.op_type in ORIGINAL_OPERATORS else "Independent numerical reference"
    return expected, f"{label} for com.microsoft.{node.op_type}"
