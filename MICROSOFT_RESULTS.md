# Microsoft Custom Operators

[Campaign overview](README.md) · [ONNX core placement](RESULTS.md) · [Typed provider reports](TYPED_RESULTS.md) · [Test methodology](METHODOLOGY.md)

## Typed Placement

**On target** means a completed run attributed entirely to the requested provider. **Fallback** includes runs with some or all compute on another provider. **Unconfirmed** covers uncertain placement and cases without a completed inference. Percentages use all listed cases. Provider reports contain the numerical checks.

| Execution provider | Opset | Listed | On target | Fallback | Unconfirmed |
| --- | --- | --- | --- | --- | --- |
| [CPU](opset_20/CPU/TYPED_RESULTS.md) | 20 | 388 | 150 (38.7%) | 0 (0.0%) | 238 (61.3%) |
| [CPU](opset_22/CPU/TYPED_RESULTS.md) | 22 | 388 | 150 (38.7%) | 0 (0.0%) | 238 (61.3%) |
| [CPU](opset_28/CPU/TYPED_RESULTS.md) | 28 | 388 | 150 (38.7%) | 0 (0.0%) | 238 (61.3%) |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 20 | 388 | 136 (35.1%) | 98 (25.3%) | 154 (39.7%) |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 22 | 388 | 136 (35.1%) | 98 (25.3%) | 154 (39.7%) |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 28 | 388 | 136 (35.1%) | 98 (25.3%) | 154 (39.7%) |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 20 | 388 | 22 (5.7%) | 204 (52.6%) | 162 (41.8%) |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 22 | 388 | 22 (5.7%) | 204 (52.6%) | 162 (41.8%) |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 28 | 388 | 22 (5.7%) | 204 (52.6%) | 162 (41.8%) |
| [DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 20 | 388 | 3 (0.8%) | 98 (25.3%) | 287 (74.0%) |
| [DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 22 | 388 | 3 (0.8%) | 98 (25.3%) | 287 (74.0%) |
| [DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 25 | 388 | 3 (0.8%) | 100 (25.8%) | 285 (73.5%) |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 20 | 388 | 0 (0.0%) | 101 (26.0%) | 287 (74.0%) |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 22 | 388 | 0 (0.0%) | 101 (26.0%) | 287 (74.0%) |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 25 | 388 | 0 (0.0%) | 101 (26.0%) | 287 (74.0%) |

[First-pass dashboards](README.md#opset-dashboards) · [Microsoft reference coverage](audit/MICROSOFT_VALIDATION.md) · [Numerical tolerances and replay](audit/MICROSOFT_TOLERANCES.md)

## Operators Without a Fixture

`com.microsoft.MulInteger`, `com.microsoft.NhwcFusedConv`, `com.microsoft.Sampling`, `com.microsoft.SparseAttention`, `com.microsoft.SparseToDenseMatMul`, `com.microsoft.WhisperBeamSearch`

The inventories list schema type and parameter combinations that still need suitable test cases. [Opset 28 inventory](opset_28/typed-inventory.json)
