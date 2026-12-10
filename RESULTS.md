# Campaign Results

[Campaign overview](README.md) · [Coverage and input types](COVERAGE.md) · [Model audit](audit/README.md) · [Machine-readable summary](summary.json)

## Standard ONNX Results

**On target** means a completed run attributed entirely to the requested provider. **Fallback** includes runs with some or all compute on another provider. **Unconfirmed** covers uncertain placement and cases without a completed inference. Percentages use all listed cases. Provider reports contain the numerical checks.

| Execution provider | Opset | Listed | On target | Fallback | Unconfirmed |
| --- | --- | --- | --- | --- | --- |
| [CPU](opset_20/CPU/) | 20 | 196 | 175 (89.3%) | 0 (0.0%) | 21 (10.7%) |
| [CPU](opset_22/CPU/) | 22 | 196 | 168 (85.7%) | 0 (0.0%) | 28 (14.3%) |
| [CPU](opset_28/CPU/) | 28 | 203 | 161 (79.3%) | 0 (0.0%) | 42 (20.7%) |
| [CUDA](opset_20/NVIDIA%20-%20CUDA/) | 20 | 196 | 136 (69.4%) | 40 (20.4%) | 20 (10.2%) |
| [CUDA](opset_22/NVIDIA%20-%20CUDA/) | 22 | 196 | 130 (66.3%) | 44 (22.4%) | 22 (11.2%) |
| [CUDA](opset_28/NVIDIA%20-%20CUDA/) | 28 | 203 | 126 (62.1%) | 41 (20.2%) | 36 (17.7%) |
| [TensorRT](opset_20/NVIDIA%20-%20TensorRT/) | 20 | 196 | 129 (65.8%) | 49 (25.0%) | 18 (9.2%) |
| [TensorRT](opset_22/NVIDIA%20-%20TensorRT/) | 22 | 196 | 130 (66.3%) | 48 (24.5%) | 18 (9.2%) |
| [TensorRT](opset_28/NVIDIA%20-%20TensorRT/) | 28 | 203 | 130 (64.0%) | 42 (20.7%) | 31 (15.3%) |
| [DirectML](opset_20/Windows%20-%20DirectML/) | 20 | 196 | 144 (73.5%) | 32 (16.3%) | 20 (10.2%) |
| [DirectML](opset_22/Windows%20-%20DirectML/) | 22 | 196 | 110 (56.1%) | 58 (29.6%) | 28 (14.3%) |
| [DirectML](opset_25/Windows%20-%20DirectML/) | 25 | 198 | 96 (48.5%) | 71 (35.9%) | 31 (15.7%) |
| [OpenVINO CPU](opset_20/Intel%20-%20OpenVINO%E2%84%A2/) | 20 | 196 | 0 (0.0%) | 63 (32.1%) | 133 (67.9%) |
| [OpenVINO CPU](opset_22/Intel%20-%20OpenVINO%E2%84%A2/) | 22 | 196 | 0 (0.0%) | 56 (28.6%) | 140 (71.4%) |
| [OpenVINO CPU](opset_25/Intel%20-%20OpenVINO%E2%84%A2/) | 25 | 198 | 0 (0.0%) | 56 (28.3%) | 142 (71.7%) |

[Microsoft custom placement](MICROSOFT_RESULTS.md) · [Model-opset compatibility](README.md#opset-dashboards) · [Typed results](TYPED_RESULTS.md)

## Upstream Fixture Controls

<details>
<summary>ONNX reference controls</summary>

| Operator | Fixture | Model opset | EP | Placement | Output check |
| --- | --- | ---: | ---: | ---: | ---: |
| `Attention` | `test_attention_4d` | 23 | CPU | DIRECT | PASS |
| `Attention` | `test_attention_4d` | 23 | CUDA | DIRECT | PASS |
| `RMSNormalization` | `test_rms_normalization_default_axis` | 28 | CPU | DIRECT | PASS |
| `RMSNormalization` | `test_rms_normalization_default_axis` | 28 | CUDA | DIRECT | PASS |
| `RotaryEmbedding` | `test_rotary_embedding` | 28 | CPU | DIRECT | PASS |
| `RotaryEmbedding` | `test_rotary_embedding` | 28 | CUDA | DIRECT | PASS |

The controls used saved inputs and expected outputs from ONNX 1.23.2. The model imports for `RMSNormalization` and `RotaryEmbedding` were raised to 28 because their operator schema revisions remained the same. `Attention` kept its fixture’s original opset. These controls are recorded separately from the benchmark counts. [ONNX Backend Test fixtures](https://github.com/onnx/onnx/tree/v1.23.2/onnx/backend/test/case/node)

</details>
