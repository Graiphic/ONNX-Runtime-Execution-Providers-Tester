# Typed ONNX Runtime Coverage

[Microsoft numerical validation in this campaign](audit/MICROSOFT_VALIDATION.md) · [Microsoft shape and tolerance replay](audit/MICROSOFT_TOLERANCES.md)

[Shared inference verdicts](METHODOLOGY.md#inference-verdicts) · [Validated ONNX and Microsoft controls](audit/REFERENCE_CONTROLS.md)

[TensorRT campaign and verified partitions](audit/TENSORRT_COVERAGE.md) · [Microsoft custom coverage by provider and operator](MICROSOFT_RESULTS.md)

[Campaign overview](README.md) · [Original inference results](RESULTS.md) · [Typed summary JSON](typed-summary.json) · [Reproduction](repro/README.md)

The typed campaign recorded **38,446 fixture outcomes** across **15 provider/opset configurations**, including **25,727 cases that returned outputs**. CPU, CUDA and TensorRT were tested in model opsets 20, 22 and 28. DirectML and OpenVINO CPU were tested in opsets 20, 22 and 25. The opset 29 load refusals are recorded in the [compatibility dashboard](opset_29/README.md).

The campaign includes **618 rechecked outcomes**, with corrected integer `BlackmanWindow` references and retained provider diagnostics. [Targeted rechecks](audit/TYPED_RECHECKS.md).

![Validated CUDA execution across FP16 and BF16 standard ONNX operators](cuda-fp16-bf16.png)

![Typed outcomes across execution providers at model opset 22](typed-providers-opset-22.png)

## FP16 and BF16 Comparison

| Execution provider | Opset | Type | Declared | With fixture | Returned outputs | Direct and validated | Fallback and validated | Mixed and validated | Validated, attribution unknown |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](opset_20/CPU/TYPED_RESULTS.md) | 20 | FP16 | 164 | 164 | 158 | 130 | 0 | 0 | 13 |
| [CPU](opset_20/CPU/TYPED_RESULTS.md) | 20 | BF16 | 102 | 102 | 27 | 24 | 0 | 0 | 2 |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 20 | FP16 | 164 | 164 | 160 | 110 | 28 | 0 | 7 |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 20 | BF16 | 102 | 102 | 62 | 55 | 0 | 0 | 5 |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 20 | FP16 | 164 | 164 | 158 | 110 | 27 | 0 | 3 |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 20 | BF16 | 102 | 102 | 7 | 2 | 3 | 0 | 1 |
| [DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 20 | FP16 | 164 | 164 | 156 | 29 | 14 | 2 | 96 |
| [DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 20 | BF16 | 102 | 102 | 26 | 0 | 22 | 1 | 2 |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 20 | FP16 | 164 | 164 | 154 | 0 | 40 | 1 | 98 |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 20 | BF16 | 102 | 102 | 26 | 0 | 22 | 1 | 2 |
| [CPU](opset_22/CPU/TYPED_RESULTS.md) | 22 | FP16 | 166 | 166 | 152 | 132 | 0 | 0 | 13 |
| [CPU](opset_22/CPU/TYPED_RESULTS.md) | 22 | BF16 | 150 | 150 | 28 | 25 | 0 | 0 | 3 |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 22 | FP16 | 166 | 166 | 158 | 107 | 31 | 0 | 8 |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 22 | BF16 | 150 | 150 | 77 | 63 | 0 | 0 | 8 |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 22 | FP16 | 166 | 166 | 158 | 112 | 28 | 0 | 3 |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 22 | BF16 | 150 | 150 | 16 | 3 | 7 | 0 | 1 |
| [DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 22 | FP16 | 166 | 166 | 148 | 29 | 42 | 2 | 66 |
| [DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 22 | BF16 | 150 | 150 | 25 | 0 | 22 | 1 | 2 |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 22 | FP16 | 166 | 166 | 150 | 0 | 39 | 1 | 100 |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 22 | BF16 | 150 | 150 | 25 | 0 | 22 | 1 | 2 |
| [DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 25 | FP16 | 171 | 171 | 149 | 22 | 58 | 0 | 59 |
| [DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 25 | BF16 | 157 | 157 | 25 | 0 | 23 | 0 | 2 |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 25 | FP16 | 171 | 171 | 152 | 0 | 40 | 1 | 100 |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 25 | BF16 | 157 | 157 | 25 | 0 | 22 | 1 | 2 |
| [CPU](opset_28/CPU/TYPED_RESULTS.md) | 28 | FP16 | 178 | 178 | 157 | 129 | 0 | 0 | 20 |
| [CPU](opset_28/CPU/TYPED_RESULTS.md) | 28 | BF16 | 172 | 172 | 40 | 32 | 0 | 0 | 8 |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 28 | FP16 | 178 | 178 | 162 | 104 | 32 | 0 | 13 |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 28 | BF16 | 172 | 172 | 92 | 69 | 4 | 0 | 13 |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 28 | FP16 | 178 | 178 | 160 | 109 | 31 | 0 | 6 |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 28 | BF16 | 172 | 172 | 25 | 3 | 15 | 0 | 1 |

Each count is the number of distinct standard ONNX operators. “Declared” means that at least one schema parameter accepts the exact tensor type in that row. A model output or metadata input can exercise a type independently of the main data input. For operators with several fixtures, validated direct and fallback outcomes can both occur. Per-provider reports include all declared type names, including sequence and optional types.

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

## Generator Corrections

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

## Method and Evidence

Fixtures use the expected outputs from ONNX 1.23.2 Backend Test cases where the selected operator schema matches. The sweep adds schema-checked tensor variants, explicit low-precision, container, control-flow and attribute-driven fixtures, and selected ONNX ReferenceEvaluator checks. When a schema-checked fixture lacks a usable numerical reference, it is executed and reported as `UNVERIFIED` if it returns outputs.

This sweep varies individual schema type parameters on selected shapes and attributes. It records gaps when a usable fixture is missing. ORT uses `ORT_DISABLE_ALL` here to reduce optimizer effects. TensorRT uses builder optimization level 0 and matches executed TensorRT kernels to dumped partitions. The summary incorporates the partition replay for cases that previously showed TensorRT compute. [Replay and method](audit/TENSORRT_COVERAGE.md). A validated unattributed result confirms the numerical output while leaving the original node's placement unknown. Provider attribution describes the model's declared I/O types and observed execution provider. Internal arithmetic precision is outside the scope of the measurement. These measurements supplement the original optimized-graph campaign.

`SESSION_ERROR` and `EXECUTION_ERROR` describe the failing stage for a particular model and environment. `PYTHON_BINDING_UNAVAILABLE` records a transfer limitation such as a low-precision tensor inside an unsupported container. `PROCESS_TERMINATED` and `FIXTURE_TIMEOUT` mark isolated cases where the worker exited or exceeded the 120-second limit. Remaining fixtures resume in a fresh worker. `OUTPUT_MISMATCH` indicates a failed comparison with that fixture's reference. For FP16 and FP32, comparison uses relative tolerance `1e-3` and absolute tolerance `1e-7`. For BF16 and other low-precision floating formats the relative tolerance is the greater of `1e-3` and twice the format's machine epsilon.
