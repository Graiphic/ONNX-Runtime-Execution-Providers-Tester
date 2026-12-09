# Coverage and Input Types

[Campaign overview](README.md) · [Full inventory and recorded input types](audit/inventory.json) · [Model audit](audit/README.md)

## Operator Inventory

Every standard ONNX operator with an active schema at each accepted opset was listed. The inventory includes cases without fixtures, cases rejected by ORT, and cases that returned outputs through another provider. The counts below exclude Microsoft contrib operators and the separate ONNX ML domain.

| EP | Opset | Active standard schemas | Listed | Returned outputs | Direct and validated |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | 20 | 190 | 190 | 186 | 162 |
| CUDA | 20 | 190 | 190 | 186 | 130 |
| TensorRT | 20 | 190 | 190 | 184 | 0 |
| DirectML | 20 | 190 | 190 | 185 | 140 |
| OpenVINO CPU | 20 | 190 | 190 | 182 | 0 |
| CPU | 22 | 191 | 191 | 179 | 162 |
| CUDA | 22 | 191 | 191 | 185 | 125 |
| TensorRT | 22 | 191 | 191 | 184 | 0 |
| DirectML | 22 | 191 | 191 | 177 | 108 |
| OpenVINO CPU | 22 | 191 | 191 | 176 | 0 |
| DirectML | 25 | 196 | 196 | 177 | 94 |
| OpenVINO CPU | 25 | 196 | 196 | 176 | 0 |
| CPU | 28 | 201 | 201 | 174 | 157 |
| CUDA | 28 | 201 | 201 | 180 | 121 |
| TensorRT | 28 | 201 | 201 | 178 | 0 |

## Inputs Actually Exercised

Each row counts standard ONNX cases that returned outputs, including fallback. The input categories describe the NumPy arrays provided to the model. Index or shape tensors count as input arrays, so a recorded `int64` index does not establish support for `int64` data of the same operator. Cases with sequence inputs or embedded constants may record no NumPy tensor input.

| EP | Opset | Returned outputs | Float32 only | Float32 and another dtype | Other dtypes only | No NumPy tensor recorded |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 20 | 186 | 112 | 41 | 27 | 6 |
| CUDA | 20 | 186 | 112 | 41 | 27 | 6 |
| TensorRT | 20 | 184 | 112 | 40 | 27 | 5 |
| DirectML | 20 | 185 | 111 | 41 | 27 | 6 |
| OpenVINO CPU | 20 | 182 | 111 | 39 | 27 | 5 |
| CPU | 22 | 179 | 107 | 41 | 27 | 4 |
| CUDA | 22 | 185 | 110 | 42 | 27 | 6 |
| TensorRT | 22 | 184 | 111 | 41 | 27 | 5 |
| DirectML | 22 | 177 | 105 | 41 | 27 | 4 |
| OpenVINO CPU | 22 | 176 | 107 | 39 | 27 | 3 |
| DirectML | 25 | 177 | 105 | 41 | 27 | 4 |
| OpenVINO CPU | 25 | 176 | 107 | 39 | 27 | 3 |
| CPU | 28 | 174 | 103 | 40 | 27 | 4 |
| CUDA | 28 | 180 | 106 | 41 | 27 | 6 |
| TensorRT | 28 | 178 | 107 | 39 | 27 | 5 |

At CUDA opset 28, the tested data included `uint32` for `BitShift`, `int32` for `BitwiseAnd`, Boolean for `And`, `uint8` for `QLinearMatMul`, and strings for `StringConcat`. The first three had direct, validated CUDA results. The latter two had validated CPU fallback.

No standard ONNX case that returned outputs recorded an FP16 or BF16 input. Two Microsoft contrib cases with FP16 inputs ran with direct CUDA attribution and unverified outputs. `GemmaRotaryEmbedding` used FP16 data inputs, and `QOrderedLongformerAttention` used an FP16 mask alongside an INT8 data input. The campaign exercises the specific fixture shapes, types and attributes shown in the per-case data.

## Typed Follow-up

[Typed results](TYPED_RESULTS.md) document the FP16, BF16 and other schema-type variants added after this original campaign.
