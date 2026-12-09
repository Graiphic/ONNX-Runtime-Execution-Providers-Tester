# Model Generation Audit

[Campaign overview](../README.md) · [Coverage and input types](../COVERAGE.md) · [Detailed audit JSON](model-generation.json)

The static audit checked **4,339 original exported models** across **1,161 distinct model-opset/operator pairs**. Repeated runs across providers are included in the exported-model count. The audit matched each saved model with the generator recorded at the verified source revision and checked its declared imports, standard ONNX operator signatures and structural validity using ONNX 1.23.2. Only original exported fixtures are counted here. The ORT-optimized and alternate graphs belong to the runtime profile evidence.

| Check outcome | Saved models |
| --- | ---: |
| Passed as saved | 885 |
| Passed after shape inference | 2230 |
| Shape still undeclared or unresolved | 1204 |
| Error during strict shape inference or subsequent check | 20 |

The shape check first used the saved model. Where a shape was missing, it tried strict inference and checked the inferred copy. Unresolved annotations remain inconclusive. The ONNX checker can inspect standard nodes inside contrib fixtures, while Microsoft-specific kernel availability and attribution are assessed at runtime.

## Confirmed Fixture Issues

| Fixture | Finding | Effect on interpretation |
|---|---|---|
| `Attention`, `RMSNormalization`, `RotaryEmbedding` | The default generator gives each of these operators one input. Their schemas require at least three, two, and three inputs, respectively. | A load failure for these fixtures cannot establish EP coverage. |
| `DequantizeLinear` at opset 20 | The builder emits `block_size`, which is absent from the schema selected by model opset 20. | The fixture fails model validation before provider placement. |
| `com.microsoft.DecoderMaskedSelfAttention` | The module registers `DecoderMaskedMultiHeadAttention`. The requested name falls through to the generic generator. | The generated target is invalid in the standard domain. |
| `com.microsoft.QOrderedLongformerAttention` | Random initializers are generated before the fixed input seed is applied. Different model binaries were observed across providers at model opsets 20, 22 and 28. | Those comparisons used different model weights. |

The campaign preserves runtime verdicts for the fixtures that were actually run. Separate checks using upstream ONNX fixtures confirmed direct CUDA execution with validated outputs for `Attention` in opset 23 and `RMSNormalization` and `RotaryEmbedding` in opset 28. [Control cases](../RESULTS.md) · [ONNX Backend Test fixtures](https://github.com/onnx/onnx/tree/v1.23.2/onnx/backend/test/case/node)

## Generator Fixes

[Typed campaign results](../TYPED_RESULTS.md#generator-corrections) describe the generator corrections and their measured outcomes. The audit above describes the original exported models.
