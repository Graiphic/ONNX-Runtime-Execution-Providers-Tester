# Microsoft Custom Operators

[Shared inference verdicts](METHODOLOGY.md#inference-verdicts) · [Validated ONNX and Microsoft controls](audit/REFERENCE_CONTROLS.md)

[Campaign overview](README.md) · [Full typed results](TYPED_RESULTS.md) · [TensorRT campaign and controls](audit/TENSORRT_COVERAGE.md)

## Numerical Validation

The campaign now validates compatible single-node Microsoft fixtures with independent NumPy references for `BiasGelu`, `FastGelu`, `FusedMatMul`, `GatherND`, `Gelu`, `GridSample`, `Inverse`, `Pad`, `QuickGelu`, `Range`, `Trilu`. The same placement and output criteria apply to both ONNX core and Microsoft operators. The table records validation on the main campaign cases after replay. [Reference coverage and replay evidence](audit/MICROSOFT_VALIDATION.md)

| Model opset | Execution Provider | Listed | Returned outputs | SUCCESS | FALLBACK | MIXED | UNVERIFIED | UNKNOWN | FAIL | NOT TESTED | SKIPPED | Output validated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | [CPU](opset_20/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 36 (9.3%) | 0 (0.0%) | 0 (0.0%) | 113 (29.1%) | 5 (1.3%) | 234 (60.3%) | 0 (0.0%) | 0 (0.0%) | 41 (10.6%) |
| 20 | [Intel - OpenVINO™](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 22 (5.7%) | 0 (0.0%) | 106 (27.3%) | 24 (6.2%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 46 (11.9%) |
| 20 | [NVIDIA - CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 35 (9.0%) | 21 (5.4%) | 0 (0.0%) | 176 (45.4%) | 0 (0.0%) | 156 (40.2%) | 0 (0.0%) | 0 (0.0%) | 56 (14.4%) |
| 20 | [NVIDIA - TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 31 (8.0%) | 0 (0.0%) | 171 (44.1%) | 0 (0.0%) | 161 (41.5%) | 0 (0.0%) | 3 (0.8%) | 53 (13.7%) |
| 20 | [Windows - DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 148 (38.1%) | 0 (0.0%) | 28 (7.2%) | 0 (0.0%) | 107 (27.6%) | 10 (2.6%) | 239 (61.6%) | 0 (0.0%) | 4 (1.0%) | 38 (9.8%) |
| 22 | [CPU](opset_22/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 36 (9.3%) | 0 (0.0%) | 0 (0.0%) | 113 (29.1%) | 5 (1.3%) | 234 (60.3%) | 0 (0.0%) | 0 (0.0%) | 41 (10.6%) |
| 22 | [Intel - OpenVINO™](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 22 (5.7%) | 0 (0.0%) | 106 (27.3%) | 24 (6.2%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 46 (11.9%) |
| 22 | [NVIDIA - CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 35 (9.0%) | 21 (5.4%) | 0 (0.0%) | 176 (45.4%) | 0 (0.0%) | 156 (40.2%) | 0 (0.0%) | 0 (0.0%) | 56 (14.4%) |
| 22 | [NVIDIA - TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 31 (8.0%) | 0 (0.0%) | 171 (44.1%) | 0 (0.0%) | 161 (41.5%) | 0 (0.0%) | 3 (0.8%) | 53 (13.7%) |
| 22 | [Windows - DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 148 (38.1%) | 0 (0.0%) | 28 (7.2%) | 0 (0.0%) | 107 (27.6%) | 10 (2.6%) | 239 (61.6%) | 0 (0.0%) | 4 (1.0%) | 38 (9.8%) |
| 25 | [Intel - OpenVINO™](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 153 (39.4%) | 0 (0.0%) | 22 (5.7%) | 0 (0.0%) | 106 (27.3%) | 24 (6.2%) | 236 (60.8%) | 0 (0.0%) | 0 (0.0%) | 46 (11.9%) |
| 25 | [Windows - DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 160 (41.2%) | 0 (0.0%) | 28 (7.2%) | 0 (0.0%) | 119 (30.7%) | 10 (2.6%) | 227 (58.5%) | 0 (0.0%) | 4 (1.0%) | 38 (9.8%) |
| 28 | [CPU](opset_28/CPU/TYPED_RESULTS.md) | 388 | 155 (39.9%) | 36 (9.3%) | 0 (0.0%) | 0 (0.0%) | 113 (29.1%) | 5 (1.3%) | 234 (60.3%) | 0 (0.0%) | 0 (0.0%) | 41 (10.6%) |
| 28 | [NVIDIA - CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 234 (60.3%) | 35 (9.0%) | 21 (5.4%) | 0 (0.0%) | 176 (45.4%) | 0 (0.0%) | 156 (40.2%) | 0 (0.0%) | 0 (0.0%) | 56 (14.4%) |
| 28 | [NVIDIA - TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 226 (58.2%) | 22 (5.7%) | 31 (8.0%) | 0 (0.0%) | 171 (44.1%) | 0 (0.0%) | 161 (41.5%) | 0 (0.0%) | 3 (0.8%) | 53 (13.7%) |

`UNVERIFIED` still applies to returned outputs whose exact signature has no independent reference. `SUCCESS` requires both a valid output and direct attribution to the requested provider. The earlier success percentages used execution and profiling without comparing values. [Shared inference verdicts](METHODOLOGY.md#inference-verdicts)

## Operators Without a Fixture

`com.microsoft.MulInteger`, `com.microsoft.NhwcFusedConv`, `com.microsoft.Sampling`, `com.microsoft.SparseAttention`, `com.microsoft.SparseToDenseMatMul`, `com.microsoft.WhisperBeamSearch`

The inventories list schema type and parameter combinations that still need suitable test cases. [Opset 28 inventory](opset_28/typed-inventory.json)
