"""Independent numerical references for supported single-node Microsoft contrib fixtures."""

import math

import numpy as np
from onnx import helper, numpy_helper


ACTIVATIONS = {"BiasGelu", "FastGelu", "Gelu", "QuickGelu"}
SUPPORTED_OPERATORS = ACTIVATIONS | {"FusedMatMul", "GatherND", "GridSample", "Inverse", "Pad", "Range", "Trilu"}


class ReferenceUnavailable(ValueError):
    """The fixture uses a signature that the independent reference does not implement."""


def require(condition):
    if not condition:
        raise ReferenceUnavailable("Unsupported attributes, shape or dtype for the independent reference")


def floating(value):
    return value.dtype.kind == "f" or value.dtype.name == "bfloat16"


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
    if op == "FastGelu":
        inner = np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))
    else:
        inner = np.vectorize(math.erf, otypes=[np.float64])(x / math.sqrt(2))
    return (0.5 * x * (1 + inner)).astype(source.dtype)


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
    raise ReferenceUnavailable("No independent numerical reference for this operator")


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
    if len(node.output) != 1 or [value.name for value in model.graph.output] != list(node.output):
        return None, unavailable
    initializers = {item.name: item for item in model.graph.initializer}
    try:
        values = [np.asarray(feeds[name] if name in feeds else numpy_helper.to_array(initializers[name])) for name in node.input if name]
        attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        expected = np.asarray(evaluate(node.op_type, values, attributes))
        declared = model.graph.output[0].type.tensor_type.elem_type
        require(declared != 0 and numpy_helper.from_array(expected).data_type == declared)
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, np.linalg.LinAlgError, FloatingPointError):
        return None, unavailable
    return [expected], f"Independent NumPy reference for com.microsoft.{node.op_type}"
