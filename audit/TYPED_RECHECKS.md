# Typed Coverage Rechecks

[Typed results](../TYPED_RESULTS.md) · [Per-fixture transitions](typed-rechecks.jsonl) · [Run environments](typed-recheck-environments.json) · [Reproduction](../repro/)

The December 9, 2026 recheck replayed **618 existing outcomes** with the same model binaries and inputs. It corrected the integer `BlackmanWindow` expected outputs and tested the prior DirectML provider-unavailable results, native process terminations, and fixture timeouts from fresh output directories. The campaign totals replace those measured outcomes in place.

## Numerical Reference

The four periodic `BlackmanWindow` samples are `0`, `0.34`, `1`, and `0.34` before conversion to integers. The check now uses `[0, 0, 1, 0]` for these fixtures. **120 of 120 revised cases validated their outputs**. ONNX ReferenceEvaluator and ORT CPU agreed on the integer outputs in the comparison across opsets 20, 22, 25 and 28.

## DirectML Diagnostics

The runner disables Python session retry at construction while preserving graph partitioning and ordinary node fallback. It decodes the original diagnostic bytes when the Python binding fails to decode UTF-8. After a DirectML device error it records the affected case and starts a fresh worker for the next fixture. **2 of the 337 prior provider-unavailable cases reported `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`)** after this change, and **292 returned outputs**. Device errors leave operator coverage undetermined for the affected fixture. The original diagnostic may use the Windows system language. [Microsoft DXGI error codes](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/dxgi-error)

## Outcome Transitions

| Previous outcome | Recheck outcome | Cases |
| --- | --- | ---: |
| `FIXTURE_TIMEOUT` | `FIXTURE_TIMEOUT` | 8 |
| `OUTPUT_MISMATCH` | `DIRECT_VALIDATED` | 24 |
| `OUTPUT_MISMATCH` | `FALLBACK_VALIDATED` | 96 |
| `PROCESS_TERMINATED` | `EXECUTION_ERROR` | 1 |
| `PROCESS_TERMINATED` | `PROCESS_TERMINATED` | 152 |
| `PROVIDER_UNAVAILABLE` | `EXECUTION_ERROR` | 32 |
| `PROVIDER_UNAVAILABLE` | `SESSION_ERROR` | 13 |
| `PROVIDER_UNAVAILABLE` | `UNVERIFIED` | 292 |

## Interrupted Workers by Phase

| Outcome | Last recorded phase | Cases |
| --- | --- | ---: |
| `FIXTURE_TIMEOUT` | `session_creation` | 8 |
| `PROCESS_TERMINATED` | `inference` | 149 |
| `PROCESS_TERMINATED` | `profiling` | 3 |

The case journal records the fixture and run digests, the last recorded phase, and the worker exit code. The run identity covers the fixture manifest, provider chain, software versions, and runner code. A mismatched run requires a fresh output directory.

## Clean Checkout Verification

- Applied the source patch to a clean checkout of Graiphic commit `22c6901b0af3dd62065ea70671d9197f5d2b2395` and created fresh CPU and CUDA Python environments. All 16 regression tests passed.
- Regenerated all 2,880 opset 28 fixtures. The regenerated manifests matched the campaign apart from the eight corrected integer `BlackmanWindow` expected outputs.
- Ran a small CPU and CUDA manifest twice. The second execution preserved each result journal byte for byte. CUDA validated `Add` in FP16 and BF16 directly, and validated `Acos` with fallback. The per-run English README was generated in both environments.
- Ran the original `main.py` reporting path with `Add` and `com.microsoft.Gelu` on CPU at opset 22. It regenerated the provider report, the opset dashboard, the root README and both inference charts.
