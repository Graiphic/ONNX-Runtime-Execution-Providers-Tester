"""Absolute tolerance overrides for calibrated Microsoft fixture signatures."""


# The default relative tolerance remains in force. Each entry is keyed by the
# qualified operator and its output dtype. See audit/MICROSOFT_TOLERANCES.md.
ABSOLUTE_TOLERANCES = {
    ("com.microsoft.BiasAdd", "float16"): 1e-3,
    ("com.microsoft.BiasDropout", "bfloat16"): 8e-3,
    ("com.microsoft.BiasDropout", "float16"): 1e-3,
    ("com.microsoft.BiasSplitGelu", "float16"): 2.5e-3,
    ("com.microsoft.ConvTransposeWithDynamicPads", "float16"): 2.5e-3,
    ("com.microsoft.CropAndResize", "float32"): 1e-6,
    ("com.microsoft.GroupNorm", "float16"): 7.5e-4,
    ("com.microsoft.MultiHeadAttention", "float16"): 1e-3,
    ("com.microsoft.Rfft", "float16"): 5e-4,
    ("com.microsoft.RotaryEmbedding", "bfloat16"): 3.5e-3,
    ("com.microsoft.RotaryEmbedding", "float16"): 2.5e-4,
    ("com.microsoft.SkipGroupNorm", "float16"): 2.5e-3,
    ("com.microsoft.SkipLayerNormalization", "bfloat16"): 7.5e-3,
    ("com.microsoft.SkipLayerNormalization", "float16"): 2e-3,
}


def single_operator(model):
    """Return a qualified operator only when it describes the entire fixture."""
    if len(model.graph.node) == 1:
        node = model.graph.node[0]
        if node.domain:
            return f"{node.domain}.{node.op_type}"
    return None


def absolute_tolerance(operator, dtype, default):
    return ABSOLUTE_TOLERANCES.get((operator, dtype.name), default)
