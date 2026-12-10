# Microsoft Numerical Validation

[Microsoft results by provider](../MICROSOFT_RESULTS.md) · [Typed results](../TYPED_RESULTS.md) · [Expanded replay evidence](microsoft-expanded-reference-replay.json) · [Initial replay evidence](microsoft-reference-replay.json) · [Independent references](../Source/microsoft_reference.py)

This page records the initial and expanded numerical reference replays. The current provider reports include a later replay with corrected output shapes and calibrated tolerances. [Latest replay](MICROSOFT_TOLERANCES.md)

The first-pass and typed runners compare compatible `com.microsoft` version 1 fixtures with independent NumPy calculations and decompositions into standard operators evaluated by ONNX ReferenceEvaluator. The comparisons cover output count, shape, dtype and values. The same placement and output criteria apply to both domains.

On 2026-12-10, the expanded run replayed **3,678 existing cases** across **15 provider/opset configurations**. The typed replay kept the original model and input digests and selected fixtures with an applicable reference. The first-pass replay reused the serialized archived models and input seeds for cases that had previously returned outputs. TensorRT placement uses named events or matches the target to an executed partition. Correct outputs can also receive `FALLBACK` or `UNKNOWN`, depending on the placement evidence.

| Replay | Campaign | Replayed | Outputs validated | Direct and validated | Output mismatches | Unverified outputs |
| --- | --- | --- | --- | --- | --- | --- |
| Initial | First pass | 165 | 162 | 75 | 3 | 0 |
| Initial | Typed | 915 | 702 | 279 | 27 | 0 |
| Expanded | First pass | 603 | 569 | 168 | 28 | 6 |
| Expanded | Typed | 3075 | 1416 | 411 | 156 | 0 |

## Reference Scope

- **11 initial references** cover `BiasGelu`, `FastGelu`, `FusedMatMul`, `GatherND`, `Gelu`, `GridSample`, `Inverse`, `Pad`, `QuickGelu`, `Range`, `Trilu`.
- **55 additional references** cover `Attention`, `BiasAdd`, `BiasDropout`, `BiasSoftmax`, `BiasSplitGelu`, `CDist`, `ComplexMul`, `ComplexMulConj`, `ConvTransposeWithDynamicPads`, `CropAndResize`, `DequantizeLinear`, `DequantizeWithOrder`, `DynamicQuantizeMatMul`, `ExpandDims`, `FusedConv`, `FusedGemm`, `FusedMatMulActivation`, `GemmFastGelu`, `GemmFloat8`, `GroupNorm`, `Irfft`, `MatMulInteger16`, `MatMulIntegerToFloat`, `MatMulNBits`, `MultiHeadAttention`, `NGramRepeatBlock`, `NhwcMaxPool`, `QAttention`, `QGemm`, `QLinearAdd`, `QLinearAveragePool`, `QLinearConcat`, `QLinearConv`, `QLinearGlobalAveragePool`, `QLinearLeakyRelu`, `QLinearMul`, `QLinearReduceMean`, `QLinearSigmoid`, `QLinearSoftmax`, `QLinearWhere`, `QuantizeLinear`, `ReduceSumInteger`, `RemovePadding`, `RestorePadding`, `Rfft`, `RotaryEmbedding`, `SampleOp`, `SkipGroupNorm`, `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`, `Tokenizer`, `TorchEmbedding`, `TransposeMatMul`, `UnfoldTensor`, `Unique`.
- The expansion replayed typed fixtures for **54 additional operators** and compared returned outputs for **49 additional operators** across the two campaigns. The archived `RestorePadding` fixtures contain repeated offsets. The reference requires a permutation of the token and padding positions.
- **35 operators with typed fixtures** still lack an integrated reference. These include `BeamSearch`, `BifurcationDetector`, `BitmaskBiasDropout`, `BitmaskDropout`, `DecoderAttention`, `DecoderMaskedMultiHeadAttention`, `DecoderMaskedSelfAttention`, `DequantizeBFP`, `DynamicQuantizeLSTM`, `DynamicTimeWarping`, `EmbedLayerNormalization`, `GatedRelativePositionBias`, `GatherBlockQuantized`, `GemmaRotaryEmbedding`, `GreedySearch`, `GroupQueryAttention`, `LongformerAttention`, `MatMulBnb4`, `MatMulFpQ4`, `MaxpoolWithMask`, `MoE`, `MurmurHash3`, `NhwcConv`, `PackedAttention`, `PackedMultiHeadAttention`, `QMoE`, `QOrderedAttention`, `QOrderedGelu`, `QOrderedLayerNormalization`, `QOrderedLongformerAttention`, `QOrderedMatMul`, `QuantizeBFP`, `QuantizeWithOrder`, `RelativePositionBias`, `Snpe`. Six listed operators still lack a fixture. [Operators without a fixture](../MICROSOFT_RESULTS.md#operators-without-a-fixture)

The new references cover the implemented signatures only. Masked or cached attention, additional packing layouts, and stochastic training variants need their own reference or validation strategy. [ORT contrib operator definitions](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/ContribOperators.md)

## Output Mismatches

The expanded replay retains **184 numerical mismatches** at the campaign's existing tolerances. The per-case evidence includes the output differences and observed placement. An output mismatch records a disagreement with the reference for that fixture and tolerance. The counts include repeated cases at different model opsets.

At model opset 28, CUDA runs the FP32 `DequantizeWithOrder` fixture directly and matches the reference. The same fixture matches under TensorRT after fallback to CUDA. CUDA also runs the FP32 `ComplexMul` fixture directly, with 14 of 16 scalar components differing from the reference at the current tolerance. That case receives `FAIL` in the shared report legend. [CUDA typed report](../opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md#microsoft-custom-nodes) · [TensorRT typed report](../opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md#microsoft-custom-nodes)

| Operator | Replay mismatches |
| --- | --- |
| `BiasAdd` | 9 |
| `BiasDropout` | 12 |
| `BiasSplitGelu` | 3 |
| `ComplexMul` | 18 |
| `ComplexMulConj` | 18 |
| `ConvTransposeWithDynamicPads` | 3 |
| `CropAndResize` | 12 |
| `DynamicQuantizeMatMul` | 24 |
| `FusedConv` | 1 |
| `GroupNorm` | 3 |
| `MatMulIntegerToFloat` | 3 |
| `MatMulNBits` | 6 |
| `MultiHeadAttention` | 9 |
| `QAttention` | 12 |
| `Rfft` | 6 |
| `RotaryEmbedding` | 15 |
| `SkipGroupNorm` | 6 |
| `SkipLayerNormalization` | 15 |
| `SkipSimplifiedLayerNormalization` | 9 |
