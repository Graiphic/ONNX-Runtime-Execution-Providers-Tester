# Typed Inference Results — `TensorrtExecutionProvider`

[Original inference report](README.md) · [Typed campaign](../../TYPED_RESULTS.md) · [Per-fixture evidence](typed-results.jsonl) · [Declared type inventory](../typed-inventory.json)

**Model opset 28** · **ONNX Runtime 1.32.0** · **2,880 fixture outcomes**

The report includes **22 rechecked outcomes**. [Recheck methodology and transitions](../../audit/TYPED_RECHECKS.md).

## Test Methodology

Profiling tracks target operator placement. A direct, mixed, fallback or unknown-placement badge requires an output validated against a reference. `UNVERIFIED` means the fixture returned outputs without a usable reference. The records include the exact schema type parameters exercised in each fixture.

## Standard ONNX Operators by Schema Type

| Schema type | Declared | With fixture | Returned outputs | Direct and validated | Fallback and validated | Mixed and validated | Validated, attribution unknown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tensor(float16)` | 178 | 178 | 160 | 109 | 31 | 0 | 6 |
| `tensor(bfloat16)` | 172 | 172 | 25 | 3 | 15 | 0 | 1 |
| `optional(seq(tensor(bfloat16)))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(bool)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(complex128)))` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(complex64)))` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(double)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(float)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(float16)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(float4e2m1)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float6e2m3)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float6e3m2)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float8e4m3fn)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float8e4m3fnuz)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float8e5m2)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float8e5m2fnuz)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(float8e8m0)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(int16)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(int2)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(int32)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(int4)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(int64)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(int8)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(string)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(uint16)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(uint2)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(uint32)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(uint4)))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(seq(tensor(uint64)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(seq(tensor(uint8)))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(bfloat16))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(bool))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(complex128))` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(complex64))` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(double))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(float))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(float16))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(float4e2m1))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float6e2m3))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float6e3m2))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float8e4m3fn))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float8e4m3fnuz))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float8e5m2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float8e5m2fnuz))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(float8e8m0))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(int16))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(int2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(int32))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(int4))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(int64))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(int8))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(string))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(uint16))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(uint2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(uint32))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(uint4))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `optional(tensor(uint64))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `optional(tensor(uint8))` | 6 | 6 | 3 | 0 | 2 | 1 | 0 |
| `seq(tensor(bfloat16))` | 6 | 4 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(bool))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(complex128))` | 15 | 15 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(complex64))` | 15 | 15 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(double))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(float))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(float16))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(float4e2m1))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float6e2m3))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float6e3m2))` | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float8e4m3fn))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float8e4m3fnuz))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float8e5m2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float8e5m2fnuz))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(float8e8m0))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(int16))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `seq(tensor(int2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(int32))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(int4))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(int64))` | 15 | 15 | 11 | 0 | 10 | 1 | 0 |
| `seq(tensor(int8))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `seq(tensor(string))` | 15 | 15 | 9 | 0 | 9 | 0 | 0 |
| `seq(tensor(uint16))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `seq(tensor(uint2))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(uint32))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `seq(tensor(uint4))` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `seq(tensor(uint64))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `seq(tensor(uint8))` | 15 | 15 | 10 | 0 | 9 | 1 | 0 |
| `tensor(bool)` | 70 | 70 | 60 | 39 | 21 | 1 | 4 |
| `tensor(complex128)` | 49 | 48 | 0 | 0 | 0 | 0 | 0 |
| `tensor(complex64)` | 49 | 49 | 0 | 0 | 0 | 0 | 0 |
| `tensor(double)` | 172 | 168 | 151 | 108 | 28 | 0 | 4 |
| `tensor(float)` | 180 | 178 | 165 | 114 | 39 | 0 | 6 |
| `tensor(float4e2m1)` | 23 | 23 | 1 | 0 | 0 | 0 | 1 |
| `tensor(float6e2m3)` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `tensor(float6e3m2)` | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| `tensor(float8e4m3fn)` | 27 | 27 | 1 | 0 | 0 | 0 | 1 |
| `tensor(float8e4m3fnuz)` | 27 | 27 | 12 | 0 | 9 | 1 | 2 |
| `tensor(float8e5m2)` | 27 | 27 | 12 | 0 | 9 | 1 | 2 |
| `tensor(float8e5m2fnuz)` | 27 | 27 | 12 | 0 | 9 | 1 | 2 |
| `tensor(float8e8m0)` | 23 | 22 | 3 | 0 | 1 | 0 | 2 |
| `tensor(int16)` | 90 | 89 | 61 | 0 | 55 | 1 | 2 |
| `tensor(int2)` | 22 | 19 | 3 | 0 | 2 | 0 | 1 |
| `tensor(int32)` | 116 | 111 | 97 | 58 | 35 | 0 | 4 |
| `tensor(int4)` | 23 | 22 | 1 | 0 | 0 | 0 | 1 |
| `tensor(int64)` | 115 | 114 | 106 | 58 | 61 | 1 | 4 |
| `tensor(int8)` | 96 | 95 | 28 | 0 | 26 | 0 | 2 |
| `tensor(string)` | 55 | 55 | 33 | 0 | 31 | 0 | 1 |
| `tensor(uint16)` | 87 | 86 | 58 | 0 | 52 | 1 | 2 |
| `tensor(uint2)` | 22 | 21 | 3 | 0 | 2 | 0 | 1 |
| `tensor(uint32)` | 98 | 97 | 66 | 0 | 59 | 1 | 2 |
| `tensor(uint4)` | 23 | 22 | 3 | 0 | 2 | 0 | 1 |
| `tensor(uint64)` | 98 | 97 | 66 | 0 | 59 | 1 | 2 |
| `tensor(uint8)` | 96 | 95 | 73 | 8 | 61 | 0 | 2 |

The table counts distinct standard ONNX operators. A type may be declared for a data input, a metadata input, an output, or a container. The same operator can appear in more than one outcome column when different fixtures use that type. Per-fixture input and output types, shapes, providers, and validation are recorded in the JSONL file.

## Fixture Outcomes

Both domains use the [shared verdict legend](../../METHODOLOGY.md#inference-verdicts). **61 Microsoft fixtures** were replayed with independent NumPy references. [Reference replay](../../audit/MICROSOFT_VALIDATION.md). [TensorRT partition replay](../../audit/TENSORRT_COVERAGE.md#partition-aware-replay).

| Operator domain | Listed | Returned outputs | SUCCESS | FALLBACK | MIXED | UNVERIFIED | UNKNOWN | FAIL | NOT TESTED | SKIPPED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ONNX Core | 2492 | 1411 (56.6%) | 508 (20.4%) | 693 (27.8%) | 45 (1.8%) | 66 (2.6%) | 62 (2.5%) | 1116 (44.8%) | 2 (0.1%) | 0 (0.0%) |
| Microsoft Custom | 388 | 226 (58.2%) | 22 (5.7%) | 31 (8.0%) | 0 (0.0%) | 171 (44.1%) | 0 (0.0%) | 161 (41.5%) | 0 (0.0%) | 3 (0.8%) |

### Detailed Runtime Outcomes

| Outcome | Fixtures |
| --- | --- |
| `DIRECT_VALIDATED` | 530 |
| `EXECUTION_ERROR` | 86 |
| `FALLBACK_VALIDATED` | 724 |
| `FIXTURE_TIMEOUT` | 4 |
| `MIXED_VALIDATED` | 45 |
| `OUTPUT_MISMATCH` | 39 |
| `PROCESS_TERMINATED` | 10 |
| `PYTHON_BINDING_UNAVAILABLE` | 2 |
| `SESSION_ERROR` | 1138 |
| `SKIPPED_KNOWN_CRASH` | 3 |
| `UNATTRIBUTED_VALIDATED` | 62 |
| `UNVERIFIED` | 237 |

## Corrected Repository Fixtures

| Fixture | Observed result |
| --- | --- |
| `Attention` | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) `UNATTRIBUTED_VALIDATED (UNKNOWN)` |
| `DequantizeLinear` | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) `SESSION_ERROR` |
| `RMSNormalization` | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) `FALLBACK_VALIDATED (FALLBACK)` |
| `RotaryEmbedding` | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) `FALLBACK_VALIDATED (FALLBACK)` |
| `com.microsoft.DecoderMaskedSelfAttention` | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) `UNVERIFIED (FALLBACK)` |
| `com.microsoft.QOrderedLongformerAttention` | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) `UNVERIFIED (FALLBACK)` |

## Basic ONNX Nodes — FP16 and BF16

Each badge corresponds to an observed outcome. More than one badge means multiple fixtures produced different outcomes. A dash means the schema has no parameter with that exact tensor type.

| ONNX Node | FP16 | BF16 |
| --- | --- | --- |
| [`Abs`](https://onnx.ai/onnx/operators/onnx__Abs.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Acos`](https://onnx.ai/onnx/operators/onnx__Acos.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Acosh`](https://onnx.ai/onnx/operators/onnx__Acosh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Add`](https://onnx.ai/onnx/operators/onnx__Add.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`AffineGrid`](https://onnx.ai/onnx/operators/onnx__AffineGrid.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ArgMax`](https://onnx.ai/onnx/operators/onnx__ArgMax.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ArgMin`](https://onnx.ai/onnx/operators/onnx__ArgMin.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Asin`](https://onnx.ai/onnx/operators/onnx__Asin.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Asinh`](https://onnx.ai/onnx/operators/onnx__Asinh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Atan`](https://onnx.ai/onnx/operators/onnx__Atan.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Atanh`](https://onnx.ai/onnx/operators/onnx__Atanh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Attention`](https://onnx.ai/onnx/operators/onnx__Attention.html) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`AveragePool`](https://onnx.ai/onnx/operators/onnx__AveragePool.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`BatchNormalization`](https://onnx.ai/onnx/operators/onnx__BatchNormalization.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Bernoulli`](https://onnx.ai/onnx/operators/onnx__Bernoulli.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`BitCast`](https://onnx.ai/onnx/operators/onnx__BitCast.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`BlackmanWindow`](https://onnx.ai/onnx/operators/onnx__BlackmanWindow.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Cast`](https://onnx.ai/onnx/operators/onnx__Cast.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) |
| [`CastLike`](https://onnx.ai/onnx/operators/onnx__CastLike.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) |
| [`CausalConvWithState`](https://onnx.ai/onnx/operators/onnx__CausalConvWithState.html) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Ceil`](https://onnx.ai/onnx/operators/onnx__Ceil.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Celu`](https://onnx.ai/onnx/operators/onnx__Celu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`CenterCropPad`](https://onnx.ai/onnx/operators/onnx__CenterCropPad.html) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Clip`](https://onnx.ai/onnx/operators/onnx__Clip.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Col2Im`](https://onnx.ai/onnx/operators/onnx__Col2Im.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Compress`](https://onnx.ai/onnx/operators/onnx__Compress.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Concat`](https://onnx.ai/onnx/operators/onnx__Concat.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ConcatFromSequence`](https://onnx.ai/onnx/operators/onnx__ConcatFromSequence.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | — |
| [`Constant`](https://onnx.ai/onnx/operators/onnx__Constant.html) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) |
| [`ConstantOfShape`](https://onnx.ai/onnx/operators/onnx__ConstantOfShape.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Conv`](https://onnx.ai/onnx/operators/onnx__Conv.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ConvTranspose`](https://onnx.ai/onnx/operators/onnx__ConvTranspose.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Cos`](https://onnx.ai/onnx/operators/onnx__Cos.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Cosh`](https://onnx.ai/onnx/operators/onnx__Cosh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`CumProd`](https://onnx.ai/onnx/operators/onnx__CumProd.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`CumSum`](https://onnx.ai/onnx/operators/onnx__CumSum.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`DFT`](https://onnx.ai/onnx/operators/onnx__DFT.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`DeformConv`](https://onnx.ai/onnx/operators/onnx__DeformConv.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`DepthToSpace`](https://onnx.ai/onnx/operators/onnx__DepthToSpace.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`DequantizeLinear`](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Det`](https://onnx.ai/onnx/operators/onnx__Det.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Div`](https://onnx.ai/onnx/operators/onnx__Div.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Dropout`](https://onnx.ai/onnx/operators/onnx__Dropout.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Einsum`](https://onnx.ai/onnx/operators/onnx__Einsum.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Elu`](https://onnx.ai/onnx/operators/onnx__Elu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Equal`](https://onnx.ai/onnx/operators/onnx__Equal.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Erf`](https://onnx.ai/onnx/operators/onnx__Erf.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Exp`](https://onnx.ai/onnx/operators/onnx__Exp.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Expand`](https://onnx.ai/onnx/operators/onnx__Expand.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`EyeLike`](https://onnx.ai/onnx/operators/onnx__EyeLike.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Flatten`](https://onnx.ai/onnx/operators/onnx__Flatten.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Floor`](https://onnx.ai/onnx/operators/onnx__Floor.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GRU`](https://onnx.ai/onnx/operators/onnx__GRU.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Gather`](https://onnx.ai/onnx/operators/onnx__Gather.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GatherElements`](https://onnx.ai/onnx/operators/onnx__GatherElements.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GatherND`](https://onnx.ai/onnx/operators/onnx__GatherND.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Gelu`](https://onnx.ai/onnx/operators/onnx__Gelu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Gemm`](https://onnx.ai/onnx/operators/onnx__Gemm.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GlobalAveragePool`](https://onnx.ai/onnx/operators/onnx__GlobalAveragePool.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GlobalLpPool`](https://onnx.ai/onnx/operators/onnx__GlobalLpPool.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GlobalMaxPool`](https://onnx.ai/onnx/operators/onnx__GlobalMaxPool.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Greater`](https://onnx.ai/onnx/operators/onnx__Greater.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GreaterOrEqual`](https://onnx.ai/onnx/operators/onnx__GreaterOrEqual.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GridSample`](https://onnx.ai/onnx/operators/onnx__GridSample.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`GroupNormalization`](https://onnx.ai/onnx/operators/onnx__GroupNormalization.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`HammingWindow`](https://onnx.ai/onnx/operators/onnx__HammingWindow.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`HannWindow`](https://onnx.ai/onnx/operators/onnx__HannWindow.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`HardSigmoid`](https://onnx.ai/onnx/operators/onnx__HardSigmoid.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`HardSwish`](https://onnx.ai/onnx/operators/onnx__HardSwish.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Hardmax`](https://onnx.ai/onnx/operators/onnx__Hardmax.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Identity`](https://onnx.ai/onnx/operators/onnx__Identity.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`If`](https://onnx.ai/onnx/operators/onnx__If.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`InstanceNormalization`](https://onnx.ai/onnx/operators/onnx__InstanceNormalization.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`IsInf`](https://onnx.ai/onnx/operators/onnx__IsInf.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`IsNaN`](https://onnx.ai/onnx/operators/onnx__IsNaN.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LRN`](https://onnx.ai/onnx/operators/onnx__LRN.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LSTM`](https://onnx.ai/onnx/operators/onnx__LSTM.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LayerNormalization`](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LeakyRelu`](https://onnx.ai/onnx/operators/onnx__LeakyRelu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Less`](https://onnx.ai/onnx/operators/onnx__Less.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LessOrEqual`](https://onnx.ai/onnx/operators/onnx__LessOrEqual.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LinearAttention`](https://onnx.ai/onnx/operators/onnx__LinearAttention.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Log`](https://onnx.ai/onnx/operators/onnx__Log.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LogSoftmax`](https://onnx.ai/onnx/operators/onnx__LogSoftmax.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Loop`](https://onnx.ai/onnx/operators/onnx__Loop.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`LpNormalization`](https://onnx.ai/onnx/operators/onnx__LpNormalization.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`LpPool`](https://onnx.ai/onnx/operators/onnx__LpPool.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MatMul`](https://onnx.ai/onnx/operators/onnx__MatMul.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Max`](https://onnx.ai/onnx/operators/onnx__Max.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MaxPool`](https://onnx.ai/onnx/operators/onnx__MaxPool.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MaxRoiPool`](https://onnx.ai/onnx/operators/onnx__MaxRoiPool.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MaxUnpool`](https://onnx.ai/onnx/operators/onnx__MaxUnpool.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Mean`](https://onnx.ai/onnx/operators/onnx__Mean.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MeanVarianceNormalization`](https://onnx.ai/onnx/operators/onnx__MeanVarianceNormalization.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`MelWeightMatrix`](https://onnx.ai/onnx/operators/onnx__MelWeightMatrix.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Min`](https://onnx.ai/onnx/operators/onnx__Min.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Mish`](https://onnx.ai/onnx/operators/onnx__Mish.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Mod`](https://onnx.ai/onnx/operators/onnx__Mod.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Mul`](https://onnx.ai/onnx/operators/onnx__Mul.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Multinomial`](https://onnx.ai/onnx/operators/onnx__Multinomial.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Neg`](https://onnx.ai/onnx/operators/onnx__Neg.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`NegativeLogLikelihoodLoss`](https://onnx.ai/onnx/operators/onnx__NegativeLogLikelihoodLoss.html) | ![UNKNOWN](https://img.shields.io/badge/UNKNOWN-777777?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`NonZero`](https://onnx.ai/onnx/operators/onnx__NonZero.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`OneHot`](https://onnx.ai/onnx/operators/onnx__OneHot.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Optional`](https://onnx.ai/onnx/operators/onnx__Optional.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`OptionalGetElement`](https://onnx.ai/onnx/operators/onnx__OptionalGetElement.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`OptionalHasElement`](https://onnx.ai/onnx/operators/onnx__OptionalHasElement.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`PRelu`](https://onnx.ai/onnx/operators/onnx__PRelu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Pad`](https://onnx.ai/onnx/operators/onnx__Pad.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Pow`](https://onnx.ai/onnx/operators/onnx__Pow.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`QLinearMatMul`](https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`QuantizeLinear`](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`RMSNormalization`](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`RNN`](https://onnx.ai/onnx/operators/onnx__RNN.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`RandomNormal`](https://onnx.ai/onnx/operators/onnx__RandomNormal.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) |
| [`RandomNormalLike`](https://onnx.ai/onnx/operators/onnx__RandomNormalLike.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) |
| [`RandomUniform`](https://onnx.ai/onnx/operators/onnx__RandomUniform.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) |
| [`RandomUniformLike`](https://onnx.ai/onnx/operators/onnx__RandomUniformLike.html) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) |
| [`Range`](https://onnx.ai/onnx/operators/onnx__Range.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Reciprocal`](https://onnx.ai/onnx/operators/onnx__Reciprocal.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceL1`](https://onnx.ai/onnx/operators/onnx__ReduceL1.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceL2`](https://onnx.ai/onnx/operators/onnx__ReduceL2.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceLogSum`](https://onnx.ai/onnx/operators/onnx__ReduceLogSum.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceLogSumExp`](https://onnx.ai/onnx/operators/onnx__ReduceLogSumExp.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceMax`](https://onnx.ai/onnx/operators/onnx__ReduceMax.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceMean`](https://onnx.ai/onnx/operators/onnx__ReduceMean.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`ReduceMin`](https://onnx.ai/onnx/operators/onnx__ReduceMin.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceProd`](https://onnx.ai/onnx/operators/onnx__ReduceProd.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReduceSum`](https://onnx.ai/onnx/operators/onnx__ReduceSum.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`ReduceSumSquare`](https://onnx.ai/onnx/operators/onnx__ReduceSumSquare.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Relu`](https://onnx.ai/onnx/operators/onnx__Relu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Reshape`](https://onnx.ai/onnx/operators/onnx__Reshape.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Resize`](https://onnx.ai/onnx/operators/onnx__Resize.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ReverseSequence`](https://onnx.ai/onnx/operators/onnx__ReverseSequence.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`RoiAlign`](https://onnx.ai/onnx/operators/onnx__RoiAlign.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`RotaryEmbedding`](https://onnx.ai/onnx/operators/onnx__RotaryEmbedding.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Round`](https://onnx.ai/onnx/operators/onnx__Round.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`STFT`](https://onnx.ai/onnx/operators/onnx__STFT.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Scan`](https://onnx.ai/onnx/operators/onnx__Scan.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ScatterElements`](https://onnx.ai/onnx/operators/onnx__ScatterElements.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`ScatterND`](https://onnx.ai/onnx/operators/onnx__ScatterND.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Selu`](https://onnx.ai/onnx/operators/onnx__Selu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`SequenceAt`](https://onnx.ai/onnx/operators/onnx__SequenceAt.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | — |
| [`SequenceConstruct`](https://onnx.ai/onnx/operators/onnx__SequenceConstruct.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | — |
| [`SequenceInsert`](https://onnx.ai/onnx/operators/onnx__SequenceInsert.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | — |
| [`SequenceMap`](https://onnx.ai/onnx/operators/onnx__SequenceMap.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | — |
| [`Shape`](https://onnx.ai/onnx/operators/onnx__Shape.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) |
| [`Shrink`](https://onnx.ai/onnx/operators/onnx__Shrink.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | — |
| [`Sigmoid`](https://onnx.ai/onnx/operators/onnx__Sigmoid.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Sign`](https://onnx.ai/onnx/operators/onnx__Sign.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Sin`](https://onnx.ai/onnx/operators/onnx__Sin.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Sinh`](https://onnx.ai/onnx/operators/onnx__Sinh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Size`](https://onnx.ai/onnx/operators/onnx__Size.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) |
| [`Slice`](https://onnx.ai/onnx/operators/onnx__Slice.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Softmax`](https://onnx.ai/onnx/operators/onnx__Softmax.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`SoftmaxCrossEntropyLoss`](https://onnx.ai/onnx/operators/onnx__SoftmaxCrossEntropyLoss.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Softplus`](https://onnx.ai/onnx/operators/onnx__Softplus.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Softsign`](https://onnx.ai/onnx/operators/onnx__Softsign.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`SpaceToDepth`](https://onnx.ai/onnx/operators/onnx__SpaceToDepth.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Split`](https://onnx.ai/onnx/operators/onnx__Split.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`SplitToSequence`](https://onnx.ai/onnx/operators/onnx__SplitToSequence.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Sqrt`](https://onnx.ai/onnx/operators/onnx__Sqrt.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Squeeze`](https://onnx.ai/onnx/operators/onnx__Squeeze.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Sub`](https://onnx.ai/onnx/operators/onnx__Sub.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Sum`](https://onnx.ai/onnx/operators/onnx__Sum.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`SwiGLU`](https://onnx.ai/onnx/operators/onnx__SwiGLU.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Swish`](https://onnx.ai/onnx/operators/onnx__Swish.html) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Tan`](https://onnx.ai/onnx/operators/onnx__Tan.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Tanh`](https://onnx.ai/onnx/operators/onnx__Tanh.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`TensorScatter`](https://onnx.ai/onnx/operators/onnx__TensorScatter.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`ThresholdedRelu`](https://onnx.ai/onnx/operators/onnx__ThresholdedRelu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Tile`](https://onnx.ai/onnx/operators/onnx__Tile.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`TopK`](https://onnx.ai/onnx/operators/onnx__TopK.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Transpose`](https://onnx.ai/onnx/operators/onnx__Transpose.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Trilu`](https://onnx.ai/onnx/operators/onnx__Trilu.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |
| [`Unique`](https://onnx.ai/onnx/operators/onnx__Unique.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Unsqueeze`](https://onnx.ai/onnx/operators/onnx__Unsqueeze.html) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) |
| [`Where`](https://onnx.ai/onnx/operators/onnx__Where.html) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) |

## Microsoft Custom Nodes

**388 fixtures** exercised **101 of 107 listed operators**. **226** returned outputs, **53** matched an independent reference, and **22** satisfied `SUCCESS`. `UNVERIFIED` remains for returned outputs without an applicable reference. [Numerical reference coverage](../../audit/MICROSOFT_VALIDATION.md).

| Microsoft custom node | Listed | Returned outputs | Verdicts | Placement of unverified outputs |
| --- | --- | --- | --- | --- |
| [`com.microsoft.Attention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Attention) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.BeamSearch`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BeamSearch) | 4 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 4 | — |
| [`com.microsoft.BiasAdd`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BiasAdd) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.BiasDropout`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BiasDropout) | 4 | 4 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 4 | `FALLBACK` 4 |
| [`com.microsoft.BiasGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BiasGelu) | 4 | 4 (100.0%) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.BiasSoftmax`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BiasSoftmax) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.BiasSplitGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BiasSplitGelu) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.BifurcationDetector`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BifurcationDetector) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.BitmaskBiasDropout`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BitmaskBiasDropout) | 4 | 4 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 4 | `FALLBACK` 4 |
| [`com.microsoft.BitmaskDropout`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.BitmaskDropout) | 7 | 7 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 7 | `FALLBACK` 7 |
| [`com.microsoft.CDist`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.CDist) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.ComplexMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.ComplexMul) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.ComplexMulConj`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.ComplexMulConj) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.ConvTransposeWithDynamicPads`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.ConvTransposeWithDynamicPads) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.CropAndResize`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.CropAndResize) | 3 | 0 (0.0%) | ![SKIPPED](https://img.shields.io/badge/SKIPPED-7777CC?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.DecoderAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DecoderAttention) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.DecoderMaskedMultiHeadAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DecoderMaskedMultiHeadAttention) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.DecoderMaskedSelfAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DecoderMaskedSelfAttention) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.DequantizeBFP`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DequantizeBFP) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.DequantizeLinear`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DequantizeLinear) | 8 | 6 (75.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 6 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 6 |
| [`com.microsoft.DequantizeWithOrder`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DequantizeWithOrder) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.DynamicQuantizeLSTM`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DynamicQuantizeLSTM) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.DynamicQuantizeMatMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DynamicQuantizeMatMul) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.DynamicTimeWarping`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.DynamicTimeWarping) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.EmbedLayerNormalization`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.EmbedLayerNormalization) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.ExpandDims`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.ExpandDims) | 15 | 13 (86.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 13 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 13 |
| [`com.microsoft.FastGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.FastGelu) | 4 | 4 (100.0%) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 4 | — |
| [`com.microsoft.FusedConv`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.FusedConv) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.FusedGemm`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.FusedGemm) | 7 | 2 (28.6%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 5 | `FALLBACK` 2 |
| [`com.microsoft.FusedMatMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.FusedMatMul) | 4 | 4 (100.0%) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 4 | — |
| [`com.microsoft.FusedMatMulActivation`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.FusedMatMulActivation) | 4 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 4 | — |
| [`com.microsoft.GatedRelativePositionBias`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GatedRelativePositionBias) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.GatherBlockQuantized`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GatherBlockQuantized) | 11 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 11 | — |
| [`com.microsoft.GatherND`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GatherND) | 16 | 13 (81.2%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 7 ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 6 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.Gelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Gelu) | 4 | 3 (75.0%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 3 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | — |
| [`com.microsoft.GemmFastGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GemmFastGelu) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.GemmFloat8`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GemmFloat8) | 15 | 1 (6.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 14 | `FALLBACK` 1 |
| [`com.microsoft.GemmaRotaryEmbedding`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GemmaRotaryEmbedding) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.GreedySearch`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GreedySearch) | 1 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | — |
| [`com.microsoft.GridSample`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GridSample) | 15 | 1 (6.7%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 1 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 14 | — |
| [`com.microsoft.GroupNorm`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GroupNorm) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.GroupQueryAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GroupQueryAttention) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.Inverse`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Inverse) | 3 | 3 (100.0%) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.Irfft`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Irfft) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.LongformerAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.LongformerAttention) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.MatMulBnb4`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulBnb4) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.MatMulFpQ4`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulFpQ4) | 1 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | — |
| [`com.microsoft.MatMulInteger16`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulInteger16) | 3 | 1 (33.3%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 1 |
| [`com.microsoft.MatMulIntegerToFloat`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulIntegerToFloat) | 4 | 3 (75.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 3 |
| [`com.microsoft.MatMulNBits`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulNBits) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.MaxpoolWithMask`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MaxpoolWithMask) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.MoE`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MoE) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.MulInteger`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MulInteger) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
| [`com.microsoft.MultiHeadAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MultiHeadAttention) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.MurmurHash3`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MurmurHash3) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.NGramRepeatBlock`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.NGramRepeatBlock) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.NhwcConv`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.NhwcConv) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.NhwcFusedConv`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.NhwcFusedConv) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
| [`com.microsoft.NhwcMaxPool`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.NhwcMaxPool) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.PackedAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.PackedAttention) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.PackedMultiHeadAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.PackedMultiHeadAttention) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.Pad`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Pad) | 3 | 3 (100.0%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.QAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QAttention) | 4 | 3 (75.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 3 |
| [`com.microsoft.QGemm`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QGemm) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.QLinearAdd`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearAdd) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearAveragePool`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearAveragePool) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearConcat`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearConcat) | 3 | 1 (33.3%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 1 |
| [`com.microsoft.QLinearConv`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearConv) | 4 | 2 (50.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearGlobalAveragePool`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearGlobalAveragePool) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearLeakyRelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearLeakyRelu) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearMul) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearReduceMean`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearReduceMean) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.QLinearSigmoid`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearSigmoid) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearSoftmax`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearSoftmax) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QLinearWhere`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QLinearWhere) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QMoE`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QMoE) | 8 | 1 (12.5%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 7 | `FALLBACK` 1 |
| [`com.microsoft.QOrderedAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QOrderedAttention) | 1 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | — |
| [`com.microsoft.QOrderedGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QOrderedGelu) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.QOrderedLayerNormalization`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QOrderedLayerNormalization) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QOrderedLongformerAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QOrderedLongformerAttention) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.QOrderedMatMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QOrderedMatMul) | 1 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | — |
| [`com.microsoft.QuantizeBFP`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QuantizeBFP) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.QuantizeLinear`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QuantizeLinear) | 7 | 6 (85.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 6 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 6 |
| [`com.microsoft.QuantizeWithOrder`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QuantizeWithOrder) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.QuickGelu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QuickGelu) | 4 | 4 (100.0%) | ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 4 | — |
| [`com.microsoft.Range`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Range) | 5 | 5 (100.0%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 2 ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.ReduceSumInteger`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.ReduceSumInteger) | 2 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.RelativePositionBias`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RelativePositionBias) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.RemovePadding`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RemovePadding) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.RestorePadding`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RestorePadding) | 2 | 2 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 | `FALLBACK` 2 |
| [`com.microsoft.Rfft`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Rfft) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.RotaryEmbedding`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RotaryEmbedding) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.SampleOp`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SampleOp) | 7 | 2 (28.6%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 5 | `FALLBACK` 2 |
| [`com.microsoft.Sampling`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Sampling) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
| [`com.microsoft.SkipGroupNorm`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SkipGroupNorm) | 3 | 2 (66.7%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 1 | `FALLBACK` 2 |
| [`com.microsoft.SkipLayerNormalization`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SkipLayerNormalization) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.SkipSimplifiedLayerNormalization`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SkipSimplifiedLayerNormalization) | 3 | 3 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 3 | `FALLBACK` 3 |
| [`com.microsoft.Snpe`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Snpe) | 3 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | — |
| [`com.microsoft.SparseAttention`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SparseAttention) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
| [`com.microsoft.SparseToDenseMatMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SparseToDenseMatMul) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
| [`com.microsoft.Tokenizer`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Tokenizer) | 1 | 1 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 1 | `FALLBACK` 1 |
| [`com.microsoft.TorchEmbedding`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.TorchEmbedding) | 12 | 0 (0.0%) | ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 12 | — |
| [`com.microsoft.TransposeMatMul`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.TransposeMatMul) | 4 | 4 (100.0%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 4 | `FALLBACK` 4 |
| [`com.microsoft.Trilu`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Trilu) | 13 | 11 (84.6%) | ![SUCCESS](https://img.shields.io/badge/SUCCESS-00AA44?style=flat&logoColor=white) 6 ![FALLBACK](https://img.shields.io/badge/FALLBACK-FFAA00?style=flat&logoColor=white) 5 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 2 | — |
| [`com.microsoft.UnfoldTensor`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.UnfoldTensor) | 16 | 13 (81.2%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 13 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 3 | `FALLBACK` 13 |
| [`com.microsoft.Unique`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.Unique) | 15 | 2 (13.3%) | ![UNVERIFIED](https://img.shields.io/badge/UNVERIFIED-5074A8?style=flat&logoColor=white) 2 ![FAIL](https://img.shields.io/badge/FAIL-D63F3F?style=flat&logoColor=white) 13 | `FALLBACK` 2 |
| [`com.microsoft.WhisperBeamSearch`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.WhisperBeamSearch) | 0 | — | ![NOT TESTED](https://img.shields.io/badge/NOT%20TESTED-7777CC?style=flat&logoColor=white) | — |
