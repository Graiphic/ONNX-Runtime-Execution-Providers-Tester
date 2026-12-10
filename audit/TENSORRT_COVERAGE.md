# NVIDIA TensorRT Coverage

[Campaign overview](../README.md) · [Typed results](../TYPED_RESULTS.md) · [Microsoft custom operators](../MICROSOFT_RESULTS.md) · [Control evidence](tensorrt-controls.json)

## Typed Inference Campaign

The December 9 campaign recorded **7,774 fixture outcomes** with `TensorrtExecutionProvider` requested. It allowed CUDA and CPU fallback and used ONNX Runtime 1.32.0, TensorRT 10.13.3.9 and a GeForce RTX 2070. Each opset included **388 Microsoft custom fixtures** for **101 distinct `com.microsoft` operators**.

| Model opset | All fixtures | Microsoft fixtures | Microsoft returned outputs | Standard outputs with a TensorRT event | Standard outputs validated with a TensorRT event | Microsoft outputs with a TensorRT event |
| --- | --- | --- | --- | --- | --- | --- |
| [20](../opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 2377 | 388 | 226 | 640 | 596 | 22 |
| [22](../opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 2517 | 388 | 226 | 645 | 589 | 22 |
| [28](../opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 2880 | 388 | 226 | 630 | 573 | 22 |

The TensorRT columns count completed cases with at least one TensorRT compute event in the profile. A compiled event can cover a fused partition. To assign a verdict to a particular target operator, the original attribution logic needed to match the named target event. The original FP16/BF16 tables report zero *directly attributed and numerically validated* TensorRT operators under that convention. The table above measures the observed compute separately from attribution of the original node.

The Microsoft cases that returned outputs in the typed campaign lack an independent numerical reference and carry the `UNVERIFIED` verdict. Their placement and fallback evidence is available in the linked provider reports. The independent controls below were run separately.

## Executed Partition Controls

On December 10, all **21 control cases** validated their outputs, including **18 Microsoft cases**. Each control used a model and inputs from the published campaign. The tracer matched the exact name of the executed TensorRT kernel to its dumped ONNX partition and checked that the original named node, domain and operator appeared in that partition. Every control recorded only TensorRT compute events.

| Operator | Model opsets | Validated with target in executed partition |
| --- | --- | --- |
| `Add` | 20, 22, 28 | 3 |
| `com.microsoft.GatherND` | 20, 22, 28 | 3 |
| `com.microsoft.Gelu` | 20, 22, 28 | 3 |
| `com.microsoft.GridSample` | 20, 22, 28 | 3 |
| `com.microsoft.Pad` | 20, 22, 28 | 3 |
| `com.microsoft.Range` | 20, 22, 28 | 3 |
| `com.microsoft.Trilu` | 20, 22, 28 | 3 |

`Add` uses the saved ONNX Backend Test output. The Microsoft controls use independent NumPy outputs. `GridSample` uses bilinear interpolation for the archived aligned, in-bounds grid, and the other Microsoft controls use the corresponding array operation or analytical GELU expression. The evidence records the fixture, numerical reference and partition digests. [Control evidence](tensorrt-controls.json) · [Reproduction](../repro/README.md#verify-tensorrt-partition-controls) · [TensorRT partition dump option](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#trt_dump_subgraphs)
