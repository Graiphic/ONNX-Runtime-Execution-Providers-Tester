# Microsoft Custom Operators

[Shared inference verdicts](METHODOLOGY.md#inference-verdicts) · [Validated ONNX and Microsoft controls](audit/REFERENCE_CONTROLS.md)

[Campaign overview](README.md) · [Full typed results](TYPED_RESULTS.md) · [TensorRT campaign and controls](audit/TENSORRT_COVERAGE.md)

## Why the Success Percentages Changed

The historical report counted a successful `sess.run` with the requested provider observed in profiling as success. The current report requires an independent comparison of shape, type and values for `SUCCESS`. The current typed campaign ran Microsoft custom fixtures with placement evidence and marked returned outputs `UNVERIFIED` when a numerical reference was missing. The two percentages therefore use different rules. [Historical tester source](https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester/blob/22c6901b0af3dd62065ea70671d9197f5d2b2395/Source/utils.py#L720-L750)

## Typed Inference Results

Each provider/opset configuration includes **388 fixtures** for **101 of 107 listed `com.microsoft` operators**. Every returned output below carries the `UNVERIFIED` verdict in this campaign. The placement columns partition those returned cases and include attribution via executed TensorRT partitions. A fallback is measured by tracing the executed providers. Unknown placement includes cases where a fused event could not be tied to the original target node.

| Model opset | Execution Provider | Fixtures | Operators with a fixture | Returned outputs | Direct | Fallback | Mixed | Unknown placement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | [CPU](opset_20/CPU/TYPED_RESULTS.md) | 388 | 101 | 155 | 150 | 0 | 0 | 5 |
| 20 | [Intel - OpenVINO™](opset_20/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 101 | 153 | 0 | 101 | 0 | 52 |
| 20 | [NVIDIA - CUDA](opset_20/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 101 | 234 | 136 | 98 | 0 | 0 |
| 20 | [NVIDIA - TensorRT](opset_20/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 101 | 226 | 22 | 204 | 0 | 0 |
| 20 | [Windows - DirectML](opset_20/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 101 | 148 | 3 | 98 | 0 | 47 |
| 22 | [CPU](opset_22/CPU/TYPED_RESULTS.md) | 388 | 101 | 155 | 150 | 0 | 0 | 5 |
| 22 | [Intel - OpenVINO™](opset_22/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 101 | 153 | 0 | 101 | 0 | 52 |
| 22 | [NVIDIA - CUDA](opset_22/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 101 | 234 | 136 | 98 | 0 | 0 |
| 22 | [NVIDIA - TensorRT](opset_22/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 101 | 226 | 22 | 204 | 0 | 0 |
| 22 | [Windows - DirectML](opset_22/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 101 | 148 | 3 | 98 | 0 | 47 |
| 25 | [Intel - OpenVINO™](opset_25/Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md) | 388 | 101 | 153 | 0 | 101 | 0 | 52 |
| 25 | [Windows - DirectML](opset_25/Windows%20-%20DirectML/TYPED_RESULTS.md) | 388 | 101 | 160 | 3 | 100 | 0 | 57 |
| 28 | [CPU](opset_28/CPU/TYPED_RESULTS.md) | 388 | 101 | 155 | 150 | 0 | 0 | 5 |
| 28 | [NVIDIA - CUDA](opset_28/NVIDIA%20-%20CUDA/TYPED_RESULTS.md) | 388 | 101 | 234 | 136 | 98 | 0 | 0 |
| 28 | [NVIDIA - TensorRT](opset_28/NVIDIA%20-%20TensorRT/TYPED_RESULTS.md) | 388 | 101 | 226 | 22 | 204 | 0 | 0 |

## Numerically Validated TensorRT Controls

Six Microsoft custom operators were replayed with independent NumPy references at each of opsets 20, 22, and 28. All **18 custom controls** returned validated outputs and had their named nodes matched to the executed TensorRT partitions. The control evidence is reported alongside the original campaign. [Validated operators and evidence](audit/TENSORRT_COVERAGE.md#executed-partition-controls)

## Operators Without a Fixture

`com.microsoft.MulInteger`, `com.microsoft.NhwcFusedConv`, `com.microsoft.Sampling`, `com.microsoft.SparseAttention`, `com.microsoft.SparseToDenseMatMul`, `com.microsoft.WhisperBeamSearch`

The inventories list schema type and parameter combinations that still need suitable test cases. [Opset 28 inventory](opset_28/typed-inventory.json)
