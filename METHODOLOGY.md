# Test Methodology

[Campaign overview](README.md) · [Results](RESULTS.md) · [Coverage and input types](COVERAGE.md)

## Placement in the Dashboards

The dashboards summarize completed inferences from the recorded placement. **On target** means the target was identified and all observed compute ran on the requested provider. **Fallback** includes complete fallback and runs with compute split across providers. **Unconfirmed** includes uncertain attribution and cases without a completed inference. Percentages use all listed fixture cases for that provider and operator domain.

## Inference Verdicts

The detailed provider reports record the inference verdict alongside the placement. Their numerical checks confirm output correctness for fixtures with an applicable reference.

| Verdict | Meaning |
| --- | --- |
| `SUCCESS` | Outputs match the reference, the target is attributed, and all observed compute runs on the requested provider. TensorRT attribution accepts the original target in the dumped partition for an executed kernel. |
| `FALLBACK` | Outputs match the reference, the target is attributed, and observed compute runs on other providers. |
| `MIXED` | Outputs match the reference, the target is attributed, and both the requested provider and another provider execute compute. |
| `UNVERIFIED` | The runtime returned outputs and a numerical reference was unavailable. Placement evidence is recorded separately. |
| `UNKNOWN` | The trace leaves placement of the original target uncertain. The typed results distinguish cases with validated outputs as `UNATTRIBUTED_VALIDATED`. |
| `FAIL` | Session creation or execution failed, output comparison failed, or a worker was interrupted or timed out. Detailed results retain the original failure category. |
| `NOT TESTED` | A suitable fixture, provider session, or Python I/O path was unavailable. |
| `SKIPPED` | The runner excluded the fixture according to its skip list. |

[TensorRT partition attribution and replay](audit/TENSORRT_COVERAGE.md#partition-aware-replay) · [Worked examples](audit/TENSORRT_COVERAGE.md#worked-examples) · [Shared numerical controls](audit/REFERENCE_CONTROLS.md)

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

The model-level opset determines the applicable schema revision in each domain. Both values are recorded separately. The original inference pass enabled ORT graph optimizations. The runner matches named target nodes to profiled compute events and excludes memory-copy events from provider attribution. Alternate OpenVINO and TensorRT graphs are logged separately in the case data.

The numerical comparison checks output shapes, types and values. Floating-point comparisons use `atol + rtol × abs(reference)` with default `rtol=1e-3` and `atol=1e-7`. The typed runner uses a dtype-specific relative tolerance for BF16 and other low-precision formats. Selected single-node Microsoft operator and output dtype pairs use a calibrated absolute tolerance. Integer, Boolean and string outputs require exact equality. [Calibrated tolerances and held-out results](audit/MICROSOFT_TOLERANCES.md)

Deterministic fixtures with an available ONNX reference are checked against the ONNX ReferenceEvaluator. The separate upstream controls use their expected outputs. [ONNX ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html)

Both runners compare compatible single-node `com.microsoft` fixtures with independent NumPy calculations or decompositions into standard operators run with ONNX ReferenceEvaluator. This covers the implemented signatures only. Returned outputs without an applicable reference keep their placement evidence and receive `UNVERIFIED`. [Supported references and replay evidence](audit/MICROSOFT_VALIDATION.md)

## Typed Sweep

[Typed campaign methodology](TYPED_RESULTS.md#method-and-evidence) records the fixture selection, tolerances and provider settings for the type sweep.
