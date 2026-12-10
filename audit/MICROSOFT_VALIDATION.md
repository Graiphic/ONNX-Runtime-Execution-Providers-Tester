# Microsoft Numerical Validation

[Microsoft results by provider](../MICROSOFT_RESULTS.md) · [Typed results](../TYPED_RESULTS.md) · [Replay evidence](microsoft-reference-replay.json) · [Independent references](../Source/microsoft_reference.py)

The main runner previously left Microsoft outputs unverified because its reference path covered the standard ONNX domain. Earlier independent controls were published separately. This replay integrates checks for applicable signatures in the main inference and typed reports without changing the common success criteria.

On 2026-12-10, the runner replayed **1,080 existing cases**. The typed replay reused the serialized models and inputs. The first-pass replay loaded the saved models and regenerated inputs from their recorded seeds. The runner compares values, shapes and dtypes against independent NumPy references. TensorRT continues to require matched executed partitions or named target events for attribution. Placement can remain unknown or indicate fallback even when the numerical comparison passes.

| Campaign | Replayed | Outputs validated | Direct and validated | Output mismatches |
| --- | --- | --- | --- | --- |
| First pass | 165 | 162 | 75 | 3 |
| Typed | 915 | 702 | 279 | 27 |

The independent references cover the currently supported signatures of **11 operators** in `com.microsoft` version 1. Additional attributes, multi-node graphs, and other operators need independent references before their outputs can receive a validation verdict. Reported mismatches are disagreements at the current comparison tolerance. [ORT contrib operator definitions](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/ContribOperators.md)
