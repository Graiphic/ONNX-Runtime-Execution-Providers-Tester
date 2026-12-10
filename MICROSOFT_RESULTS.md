# Microsoft Custom Operators

[Shared inference verdicts](METHODOLOGY.md#inference-verdicts) · [Validated ONNX and Microsoft controls](audit/REFERENCE_CONTROLS.md)

[Campaign overview](README.md) · [Full typed results](TYPED_RESULTS.md) · [TensorRT campaign and controls](audit/TENSORRT_COVERAGE.md)

## Numerical Validation

The runners provide independent output references for compatible signatures of **66 Microsoft operators**. The first-pass provider reports count one case per listed operator. The table below counts typed fixtures, so an operator can contribute several cases. The same verdicts and percentages apply to ONNX Core and Microsoft Custom Operators. [Reference coverage and replay evidence](audit/MICROSOFT_VALIDATION.md)

The latest replay uses corrected shape declarations and calibrated absolute tolerances for selected operator and dtype pairs. [Shape and tolerance replay](audit/MICROSOFT_TOLERANCES.md)

| Model opset | Execution Provider | Listed | Returned outputs | SUCCESS | FALLBACK | MIXED | UNVERIFIED | UNKNOWN | FAIL | NOT TESTED | SKIPPED | Output validated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | [CPU](opset_20/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 124 (32.0%) | 0 (0.0%) | 0 (0.0%) | 23 (5.9%) | 5 (1.3%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 129 (33.2%) |
| 20 | [Intel - OpenVINO™](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 87 (22.4%) | 0 (0.0%) | 20 (5.2%) | 43 (11.1%) | 238 (61.3%) | 0 (0.0%) | 0 (0.0%) | 130 (33.5%) |
| 20 | [NVIDIA - CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 94 (24.2%) | 84 (21.6%) | 0 (0.0%) | 47 (12.1%) | 0 (0.0%) | 163 (42.0%) | 0 (0.0%) | 0 (0.0%) | 178 (45.9%) |
| 20 | [NVIDIA - TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 150 (38.7%) | 0 (0.0%) | 45 (11.6%) | 0 (0.0%) | 168 (43.3%) | 0 (0.0%) | 3 (0.8%) | 172 (44.3%) |
| 20 | [Windows - DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 156 (40.2%) | 2 (0.5%) | 78 (20.1%) | 0 (0.0%) | 22 (5.7%) | 48 (12.4%) | 234 (60.3%) | 0 (0.0%) | 4 (1.0%) | 128 (33.0%) |
| 22 | [CPU](opset_22/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 124 (32.0%) | 0 (0.0%) | 0 (0.0%) | 23 (5.9%) | 5 (1.3%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 129 (33.2%) |
| 22 | [Intel - OpenVINO™](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 87 (22.4%) | 0 (0.0%) | 20 (5.2%) | 43 (11.1%) | 238 (61.3%) | 0 (0.0%) | 0 (0.0%) | 130 (33.5%) |
| 22 | [NVIDIA - CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 94 (24.2%) | 84 (21.6%) | 0 (0.0%) | 47 (12.1%) | 0 (0.0%) | 163 (42.0%) | 0 (0.0%) | 0 (0.0%) | 178 (45.9%) |
| 22 | [NVIDIA - TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 150 (38.7%) | 0 (0.0%) | 45 (11.6%) | 0 (0.0%) | 168 (43.3%) | 0 (0.0%) | 3 (0.8%) | 172 (44.3%) |
| 22 | [Windows - DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 156 (40.2%) | 2 (0.5%) | 78 (20.1%) | 0 (0.0%) | 22 (5.7%) | 48 (12.4%) | 234 (60.3%) | 0 (0.0%) | 4 (1.0%) | 128 (33.0%) |
| 25 | [Intel - OpenVINO™](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 87 (22.4%) | 0 (0.0%) | 20 (5.2%) | 43 (11.1%) | 238 (61.3%) | 0 (0.0%) | 0 (0.0%) | 130 (33.5%) |
| 25 | [Windows - DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 160 (41.2%) | 2 (0.5%) | 78 (20.1%) | 0 (0.0%) | 26 (6.7%) | 48 (12.4%) | 230 (59.3%) | 0 (0.0%) | 4 (1.0%) | 128 (33.0%) |
| 28 | [CPU](opset_28/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 124 (32.0%) | 0 (0.0%) | 0 (0.0%) | 23 (5.9%) | 5 (1.3%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 129 (33.2%) |
| 28 | [NVIDIA - CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 94 (24.2%) | 84 (21.6%) | 0 (0.0%) | 47 (12.1%) | 0 (0.0%) | 163 (42.0%) | 0 (0.0%) | 0 (0.0%) | 178 (45.9%) |
| 28 | [NVIDIA - TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 150 (38.7%) | 0 (0.0%) | 45 (11.6%) | 0 (0.0%) | 168 (43.3%) | 0 (0.0%) | 3 (0.8%) | 172 (44.3%) |

`UNVERIFIED` applies to returned outputs whose exact signature has no independent reference. `SUCCESS` requires both matching outputs and direct attribution to the requested provider. [Shared inference verdicts](METHODOLOGY.md#inference-verdicts)

## Operators Without a Fixture

`com.microsoft.MulInteger`, `com.microsoft.NhwcFusedConv`, `com.microsoft.Sampling`, `com.microsoft.SparseAttention`, `com.microsoft.SparseToDenseMatMul`, `com.microsoft.WhisperBeamSearch`

The inventories list schema type and parameter combinations that still need suitable test cases. [Opset 28 inventory](opset_28/typed-inventory.json)
