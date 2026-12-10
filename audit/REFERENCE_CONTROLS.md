# Shared Numerical Controls

[Campaign overview](../README.md) · [Inference verdicts](../METHODOLOGY.md#inference-verdicts) · [Case evidence](reference-controls.json) · [TensorRT partition evidence](tensorrt-controls.json)

These seven selected fixtures were checked in each of the 15 measured provider/opset configurations. **All 105 output comparisons passed**, including **90 Microsoft cases**. These controls cover one input configuration per operator. The tables use the same verdicts and listed-case denominator as the broader campaign.

The ONNX core control is `Add` with its ONNX Backend Test output. Independent NumPy references cover `com.microsoft.GatherND`, `com.microsoft.Gelu`, `com.microsoft.GridSample`, `com.microsoft.Pad`, `com.microsoft.Range` and `com.microsoft.Trilu`. TensorRT `SUCCESS` also required the target node to appear in the dumped partition for the executed event. For other providers, the trace used the usual named target checks. [Reproduction](../repro/README.md#verify-the-shared-numerical-controls)

| Model opset | Execution Provider | Domain | Listed | Returned outputs | SUCCESS | FALLBACK | MIXED | UNVERIFIED | UNKNOWN | FAIL | NOT TESTED | SKIPPED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | CPU | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | CPU | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | CUDA | Microsoft Custom | 6 | 6 (100.0%) | 3 (50.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | CUDA | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | DirectML | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 5 (83.3%) | 0 (0.0%) | 0 (0.0%) | 1 (16.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | DirectML | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | OpenVINO CPU | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | OpenVINO CPU | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | TensorRT | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 20 | TensorRT | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | CPU | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | CPU | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | CUDA | Microsoft Custom | 6 | 6 (100.0%) | 3 (50.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | CUDA | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | DirectML | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 5 (83.3%) | 0 (0.0%) | 0 (0.0%) | 1 (16.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | DirectML | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | OpenVINO CPU | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | OpenVINO CPU | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | TensorRT | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 22 | TensorRT | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 25 | DirectML | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 5 (83.3%) | 0 (0.0%) | 0 (0.0%) | 1 (16.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 25 | DirectML | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 25 | OpenVINO CPU | Microsoft Custom | 6 | 6 (100.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 25 | OpenVINO CPU | ONNX Core | 1 | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | CPU | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | CPU | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | CUDA | Microsoft Custom | 6 | 6 (100.0%) | 3 (50.0%) | 3 (50.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | CUDA | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | TensorRT | Microsoft Custom | 6 | 6 (100.0%) | 6 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 28 | TensorRT | ONNX Core | 1 | 1 (100.0%) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
