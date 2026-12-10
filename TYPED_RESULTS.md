# Typed ONNX Runtime Coverage

[Campaign overview](README.md) · [First-pass results](RESULTS.md) · [Microsoft custom placement](MICROSOFT_RESULTS.md) · [Typed summary JSON](typed-summary.json) · [Reproduction](repro/README.md)

The typed campaign recorded **38,446 fixture outcomes** across **15 provider/opset configurations**, including FP16 and BF16 cases.

## Placement by Provider

**On target** means a completed run attributed entirely to the requested provider. **Fallback** includes runs with some or all compute on another provider. **Unconfirmed** covers uncertain placement and cases without a completed inference. Percentages use all listed cases. Provider reports contain the numerical checks.

| Execution provider | Opset | Listed | On target | Fallback | Unconfirmed |
| --- | --- | --- | --- | --- | --- |
| [CPU](opset_20/CPU/TYPED_RESULTS.md) | 20 | 2377 | 1530 (64.4%) | 0 (0.0%) | 847 (35.6%) |
| [CPU](opset_22/CPU/TYPED_RESULTS.md) | 22 | 2517 | 1520 (60.4%) | 0 (0.0%) | 997 (39.6%) |
| [CPU](opset_28/CPU/TYPED_RESULTS.md) | 28 | 2880 | 1442 (50.1%) | 0 (0.0%) | 1438 (49.9%) |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 20 | 2377 | 1144 (48.1%) | 547 (23.0%) | 686 (28.9%) |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 22 | 2517 | 1128 (44.8%) | 588 (23.4%) | 801 (31.8%) |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 28 | 2880 | 1148 (39.9%) | 495 (17.2%) | 1237 (43.0%) |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 20 | 2377 | 594 (25.0%) | 1019 (42.9%) | 764 (32.1%) |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 22 | 2517 | 603 (24.0%) | 1035 (41.1%) | 879 (34.9%) |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 28 | 2880 | 577 (20.0%) | 981 (34.1%) | 1322 (45.9%) |
| [DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 20 | 2377 | 319 (13.4%) | 646 (27.2%) | 1412 (59.4%) |
| [DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 22 | 2517 | 317 (12.6%) | 706 (28.0%) | 1494 (59.4%) |
| [DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 25 | 2668 | 242 (9.1%) | 881 (33.0%) | 1545 (57.9%) |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 20 | 2377 | 0 (0.0%) | 989 (41.6%) | 1388 (58.4%) |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 22 | 2517 | 0 (0.0%) | 969 (38.5%) | 1548 (61.5%) |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 25 | 2668 | 0 (0.0%) | 998 (37.4%) | 1670 (62.6%) |

![Typed fixture placement by provider at model opset 22](typed-providers-opset-22.png)

## FP16 and BF16 Comparison

Each cell counts standard ONNX operators with at least one completed run on the requested provider, out of the operators with a fixture exercising that type.

| Execution provider | Opset | FP16 on target | BF16 on target |
| --- | --- | --- | --- |
| [CPU](opset_20/CPU/TYPED_RESULTS.md) | 20 | 143/164 | 24/102 |
| [CPU](opset_22/CPU/TYPED_RESULTS.md) | 22 | 137/166 | 25/150 |
| [CPU](opset_28/CPU/TYPED_RESULTS.md) | 28 | 135/178 | 32/172 |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 20 | 121/164 | 56/102 |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 22 | 114/166 | 68/150 |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 28 | 112/178 | 74/172 |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 20 | 123/164 | 2/102 |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 22 | 123/166 | 6/150 |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 28 | 120/178 | 6/172 |
| [DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 20 | 34/164 | 0/102 |
| [DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 22 | 31/166 | 0/150 |
| [DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 25 | 24/171 | 0/157 |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 20 | 0/164 | 0/102 |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 22 | 0/166 | 0/150 |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 25 | 0/171 | 0/157 |

## Fixture Inventory

| Opset | Domain | Operators | Operators with fixture | Schema type-parameter pairs | Pairs with fixture |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 | ONNX | 190 | 190 | 2276 | 2197 |
| 20 | Microsoft contrib | 107 | 101 | 551 | 465 |
| 22 | ONNX | 191 | 191 | 2427 | 2338 |
| 22 | Microsoft contrib | 107 | 101 | 551 | 465 |
| 25 | ONNX | 196 | 196 | 2594 | 2503 |
| 25 | Microsoft contrib | 107 | 101 | 551 | 465 |
| 28 | ONNX | 201 | 201 | 2863 | 2782 |
| 28 | Microsoft contrib | 107 | 101 | 551 | 465 |

A pair is one type accepted by a named schema type parameter for an operator. The inventory includes standard ONNX schemas and Microsoft contrib schemas listed by the Graiphic tester and available in ONNX Runtime 1.32.0. The opset dashboards link to the raw inventory of covered and missing pairs. The totals count fixture availability independently of the provider verdict.

## Method and Evidence

Model opsets 20, 22 and 28 were tested on CPU, CUDA and TensorRT. DirectML and OpenVINO CPU used opsets 20, 22 and 25. The typed runner disables ORT graph optimizations. TensorRT attribution uses the executed partition. [Methodology](METHODOLOGY.md) · [TensorRT partition controls](audit/TENSORRT_COVERAGE.md#partition-aware-replay) · [Targeted rechecks](audit/TYPED_RECHECKS.md) · [Numerical tolerances](audit/MICROSOFT_TOLERANCES.md)

<details>
<summary>Generator corrections and fixture checks</summary>

- `Attention`, `RMSNormalization` and `RotaryEmbedding` now have dedicated fixtures with their required inputs and compatible shapes.
- The per-tensor `DequantizeLinear` fixture omits the later `block_size` attribute, so the same fixture can be checked at opset 20.
- `DecoderMaskedSelfAttention` registers its own kernel name and declares the required projection, cache inputs, and two outputs.
- Model generation is seeded before invoking the builder. The randomized `QOrderedLongformerAttention` initializers were confirmed reproducible across repeated generation.
- The generic generator marks cases that require a dedicated fixture as unavailable.

| Corrected fixture | Model opset | CUDA verdict |
| --- | --- | ---: |
| `DequantizeLinear` | 20 | DIRECT_VALIDATED (DIRECT) |
| `Attention` | 28 | UNATTRIBUTED_VALIDATED (UNKNOWN) |
| `RMSNormalization` | 28 | DIRECT_VALIDATED (DIRECT) |
| `RotaryEmbedding` | 28 | DIRECT_VALIDATED (DIRECT) |
| `com.microsoft.DecoderMaskedSelfAttention` | 28 | UNVERIFIED (DIRECT) |
| `com.microsoft.QOrderedLongformerAttention` | 28 | UNVERIFIED (DIRECT) |

</details>
