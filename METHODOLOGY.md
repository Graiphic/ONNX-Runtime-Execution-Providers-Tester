# Test Methodology

[Campaign overview](README.md) · [Results](RESULTS.md) · [Coverage and input types](COVERAGE.md)

## Inference Environment

| Configuration | Version and hardware |
|---|---|
| Operating system and Python | Windows x86-64, Python 3.12 |
| ONNX | 1.23.2 |
| GPU | NVIDIA GeForce RTX 2070, driver 610.88, compute capability 7.5 |
| CPU, CUDA and TensorRT | ONNX Runtime 1.32.0 |
| CUDA libraries | CUDA 13, cuDNN 9.19 |
| TensorRT libraries | NVIDIA CUDA 13 wheel 10.13.3.9 with standard plugins registered |
| DirectML | ONNX Runtime DirectML 1.24.4 |
| OpenVINO | ONNX Runtime OpenVINO 1.24.1, OpenVINO 2025.4.1, `device_type=CPU` |

The campaign used the [Graiphic tester](https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester) with local changes to validation and profiling. The exact source fingerprints are recorded in [the summary](summary.json). The campaign covers inference.

## From Model Import to Verdict

```mermaid
flowchart TD
  A[Load a minimal model at the requested opset] --> B{Model loads}
  B -- No --> C[Record a model-opset rejection]
  B -- Yes --> D[Run the fixture with ORT profiling]
  D --> E[Identify the target node and executing providers]
  D --> F[Compare outputs against the ONNX reference]
  E --> G[Report placement and validation]
  F --> G
```

The model-level opset determines the applicable schema revision in each domain. Both values are recorded separately. ORT graph optimizations were enabled. The runner matches named target nodes to profiled compute events and excludes memory-copy events from provider attribution. Alternate OpenVINO and TensorRT graphs are logged separately in the case data.

| Status | Meaning |
|---|---|
| `SUCCESS` | The target is identified, all observed compute is on the requested EP, and the outputs match. |
| `FALLBACK` | The target is identified, observed compute runs on another EP, and the outputs match. |
| `MIXED` | The target is identified, compute is observed across EPs, and the outputs match. |
| `UNVERIFIED` | Placement is identified and numerical validation is unavailable. |
| `UNKNOWN` | The profile does not establish attribution of the original target node. |
| `FAIL` | A step failed or an output disagreed with the reference. |
| `NOT TESTED` / `SKIPPED` | The case lacked a suitable fixture or was excluded. |

The numerical comparison checks output shapes, types and values. Floating-point comparisons use `rtol=1e-3` and `atol=1e-7`. Deterministic fixtures with an available ONNX reference are checked against the ONNX ReferenceEvaluator. The separate upstream controls use their expected outputs. [ONNX ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html)

## Typed Sweep

[Typed campaign methodology](TYPED_RESULTS.md#method-and-evidence) records the fixture selection, tolerances and provider settings for the type sweep.
