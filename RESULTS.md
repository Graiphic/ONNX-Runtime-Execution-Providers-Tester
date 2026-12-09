# Campaign Results

[Campaign overview](README.md) · [Coverage and input types](COVERAGE.md) · [Model audit](audit/README.md) · [Machine-readable summary](summary.json)

## Standard ONNX Results

| EP | Opset | Listed | Returned outputs | Direct | Fallback | Mixed | Unknown attribution | Fail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 29 | Rejected | — | — | — | — | — | — |
| CPU | 28 | 203 | 174 | 157 | 0 | 0 | 13 | 19 |
| CPU | 22 | 196 | 179 | 162 | 0 | 0 | 11 | 13 |
| CPU | 20 | 196 | 186 | 162 | 0 | 0 | 11 | 5 |
| CUDA | 29 | Rejected | — | — | — | — | — | — |
| CUDA | 28 | 203 | 180 | 121 | 38 | 0 | 13 | 13 |
| CUDA | 22 | 196 | 185 | 125 | 39 | 0 | 11 | 7 |
| CUDA | 20 | 196 | 186 | 130 | 33 | 0 | 10 | 5 |
| TensorRT | 29 | Rejected | — | — | — | — | — | — |
| TensorRT | 28 | 203 | 178 | 0 | 39 | 0 | 135 | 16 |
| TensorRT | 22 | 196 | 184 | 0 | 43 | 0 | 135 | 9 |
| TensorRT | 20 | 196 | 184 | 0 | 42 | 0 | 134 | 8 |
| DirectML | 29 | Rejected | — | — | — | — | — | — |
| DirectML | 28 | Rejected | — | — | — | — | — | — |
| DirectML | 22 | 196 | 177 | 108 | 52 | 2 | 9 | 15 |
| DirectML | 20 | 196 | 185 | 140 | 21 | 2 | 9 | 6 |
| DirectML | 25 | 198 | 177 | 94 | 65 | 2 | 10 | 18 |
| OpenVINO CPU | 29 | Rejected | — | — | — | — | — | — |
| OpenVINO CPU | 28 | Rejected | — | — | — | — | — | — |
| OpenVINO CPU | 22 | 196 | 176 | 0 | 49 | 1 | 120 | 16 |
| OpenVINO CPU | 20 | 196 | 182 | 0 | 50 | 1 | 119 | 9 |
| OpenVINO CPU | 25 | 198 | 176 | 0 | 49 | 1 | 120 | 19 |

The dashboard for each opset contains the full status distribution and separate Microsoft contrib results. [Opset dashboards](README.md#opset-dashboards)

## Upstream Fixture Controls

| Operator | Fixture | Model opset | EP | Placement | Output check |
| --- | --- | ---: | ---: | ---: | ---: |
| `Attention` | `test_attention_4d` | 23 | CPU | DIRECT | PASS |
| `Attention` | `test_attention_4d` | 23 | CUDA | DIRECT | PASS |
| `RMSNormalization` | `test_rms_normalization_default_axis` | 28 | CPU | DIRECT | PASS |
| `RMSNormalization` | `test_rms_normalization_default_axis` | 28 | CUDA | DIRECT | PASS |
| `RotaryEmbedding` | `test_rotary_embedding` | 28 | CPU | DIRECT | PASS |
| `RotaryEmbedding` | `test_rotary_embedding` | 28 | CUDA | DIRECT | PASS |

The controls used saved inputs and expected outputs from ONNX 1.23.2. The model imports for `RMSNormalization` and `RotaryEmbedding` were raised to 28 because their operator schema revisions remained the same. `Attention` kept its fixture’s original opset. These controls are recorded separately from the benchmark counts. [ONNX Backend Test fixtures](https://github.com/onnx/onnx/tree/v1.23.2/onnx/backend/test/case/node)
