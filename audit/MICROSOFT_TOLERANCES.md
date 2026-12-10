# Microsoft Output Shapes and Numerical Tolerances

[Microsoft results by provider](../MICROSOFT_RESULTS.md) · [Previous numerical replay](MICROSOFT_VALIDATION.md) · [Tolerance implementation](../Source/numerical_tolerance.py) · [Calibration measurements](microsoft-tolerance-calibration.json) · [Replay records](microsoft-shape-tolerance-replay.jsonl)

The Microsoft generators now declare tensor output ranks. Dimensions determined by runtime inputs remain unknown in the model metadata. The replay applied the corrected shape declarations to archived models and kept their input values and node attributes. The DequantizeBFP fixture declares two elements on its shape and stride inputs, matching its generated data and two-dimensional output. The typed generator also runs the ONNX checker on the repository's Microsoft models. [ONNX IR specification](https://onnx.ai/onnx/repo-docs/IR.html)

## Numerical Comparison

The comparison allows an elementwise error of `atol + rtol × abs(reference)`. It still checks output count, shape and dtype. Integer, Boolean and string outputs require exact equality. The default `atol` is `1e-7`. The table overrides only the absolute term for the listed single-node Microsoft operator and output dtype. The relative term remains `1e-3` for FP32 and FP16 and `0.015625` for BF16 in the typed runner. Provider placement uses the shared verdict criteria. [NumPy comparison semantics](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html)

Calibration used the targeted opset 22 fixtures on the observed execution provider. For each seed, NumPy's default generator drew a replacement for the first input from a normal distribution with that input's mean and standard deviation. Values were clipped to [-3.5, 3.5] and cast to the fixture dtype. Other feeds and attributes stayed fixed. The thresholds cover the 216 calibration comparisons and the targeted archived round-off cases. The disjoint seed set passed 143 of 144 comparisons. The held-out failure remained outside the frozen threshold for `BiasSplitGelu`/float16 on DmlExecutionProvider (seed 1831).

| Microsoft operator | Output dtype | Absolute tolerance | Largest minimum atol in calibration | Held-out passes |
| --- | --- | --- | --- | --- |
| `BiasAdd` | `float16` | `0.001` | 0.000786 | 16/16 |
| `BiasDropout` | `bfloat16` | `0.008` | 0.00635 | 8/8 |
| `BiasDropout` | `float16` | `0.001` | 0.000787 | 8/8 |
| `BiasSplitGelu` | `float16` | `0.0025` | 0.00221 | 7/8 |
| `ConvTransposeWithDynamicPads` | `float16` | `0.0025` | 0.00213 | 8/8 |
| `CropAndResize` | `float32` | `1e-06` | 5.55e-07 | 8/8 |
| `GroupNorm` | `float16` | `0.00075` | 0.000525 | 8/8 |
| `MultiHeadAttention` | `float16` | `0.001` | 0.000796 | 16/16 |
| `Rfft` | `float16` | `0.0005` | 0.000456 | 8/8 |
| `RotaryEmbedding` | `bfloat16` | `0.0035` | 0.00292 | 8/8 |
| `RotaryEmbedding` | `float16` | `0.00025` | 0.000107 | 16/16 |
| `SkipGroupNorm` | `float16` | `0.0025` | 0.00215 | 8/8 |
| `SkipLayerNormalization` | `bfloat16` | `0.0075` | 0.00642 | 8/8 |
| `SkipLayerNormalization` | `float16` | `0.002` | 0.00185 | 16/16 |

`MatMulNBits` and `MatMulIntegerToFloat` retain the default thresholds. The calibration applies to the tested signatures and input scale.

## Replay Results

On 2026-12-10, the campaign replayed **4,974 existing rows** across **15 provider/opset configurations**, including shape fixes for **60 operators** in the typed campaign. Archived first-pass rows with unavailable models or incompatible node definitions retain their previous verdicts.

| Campaign | Replayed | Output shape repaired | Outputs validated | Numerical mismatches |
| --- | --- | --- | --- | --- |
| Typed | 4095 | 3930 | 1620 | 48 |
| First pass | 879 | 879 | 471 | 27 |

Of the 184 numerical mismatches in the previous expansion, **94** now match the reference and **90** still mismatch. One of the 94, the first-pass `FusedConv` with CUDA fallback, had already passed repeated checks at the original tolerance. All **81** previously diagnosed CUDA complex multiplication, CPU quantized saturation and DirectML simplified layer normalization discrepancies remain `FAIL`. The main replay covers **72** of those guard cases. A separate DirectML control reran the other nine. The updated comparator also rejected all 81 captured outputs.
