# Reproducing the Typed Campaign

[Typed results](../TYPED_RESULTS.md) · [Targeted rechecks](../audit/TYPED_RECHECKS.md) · [Test methodology](../METHODOLOGY.md) · [Tester source](../Source/)

## Source and Python Environments

Use the checkout of the [Graiphic tester](https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester) that contains this guide. The tester source is distributed under the [Apache 2.0 license](../LICENSE). Run the commands from `Source`.

```powershell
git clone https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester.git
Set-Location ONNX-Runtime-Execution-Providers-Tester/Source
```

Use separate Windows x64 Python 3.12 environments for the four ORT wheels. Generate the same manifests with the CPU or GPU ORT 1.32.0 environment, then reuse those manifests in each provider environment.

| Target EP | Package | NumPy | Model opsets |
| --- | --- | --- | --- |
| CPU | `onnxruntime==1.32.0` | `2.5.5` | 20, 22, 28 |
| CUDA and TensorRT | `onnxruntime-gpu==1.32.0` | `2.5.5` | 20, 22, 28 |
| DirectML | `onnxruntime-directml==1.24.4` | `2.5.5` | 20, 22, 25 |
| OpenVINO CPU | `onnxruntime-openvino==1.24.1`, `openvino==2025.4.1` | `2.3.5` | 20, 22, 25 |

The campaign used `onnx==1.23.2`, `ml_dtypes==0.7.0`, and `protobuf==7.36.2`. The NVIDIA runs used a GeForce RTX 2070 with driver 610.88, CUDA 13, and cuDNN 9.19. TensorRT used the CUDA 13 build of TensorRT 10.13.3.9 with its standard plugins registered. The original model-opset probes are in the [compatibility dashboard](../opset_29/README.md).

For a fresh CPU environment, set the Python executable for the commands below. The CUDA environment uses the same dependencies with `onnxruntime-gpu==1.32.0` in a separate virtual environment. `openpyxl` and `matplotlib` support the original inference report and chart generator.

```powershell
py -3.12 -m venv .venv-cpu
$python = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
& $python -m pip install onnxruntime==1.32.0 onnx==1.23.2 numpy==2.5.5 ml_dtypes==0.7.0 protobuf==7.36.2 openpyxl==3.1.5 matplotlib==3.11.2
& $python -m pip check
```

## Generate the Fixtures

From `Source`, use a fresh output directory per model opset. These commands produce the six manifests used by the typed campaign. Replace `28` to reproduce another model opset.

```powershell
$opset = 28
$cases = "typed-opset-$opset"
& $python typed_fixtures.py --opset $opset --output "$cases/base"
& $python precision_fixtures.py --inventory "$cases/base/inventory.json" --output "$cases/precision"
& $python precision_fixtures.py --inventory "$cases/base/inventory.json" --previous-inventory "$cases/precision/inventory.json" --output "$cases/followup"
& $python typed_fixtures.py --opset $opset --previous-inventory "$cases/base/inventory.json" --previous-inventory "$cases/precision/inventory.json" --previous-inventory "$cases/followup/inventory.json" --allow-unverified --output "$cases/remaining"
& $python nested_fixtures.py --inventory "$cases/base/inventory.json" --inventory "$cases/precision/inventory.json" --inventory "$cases/followup/inventory.json" --inventory "$cases/remaining/inventory.json" --output "$cases/nested"
& $python attribute_fixtures.py --inventory "$cases/base/inventory.json" --inventory "$cases/precision/inventory.json" --inventory "$cases/followup/inventory.json" --inventory "$cases/remaining/inventory.json" --inventory "$cases/nested/inventory.json" --output "$cases/attributes"
& $python -m unittest discover -s tests -q
```

`fixtures.jsonl` contains the serialized ONNX models, input values, and expected outputs where available. `inventory.json` records the types available at that stage. `sha256` in the published evidence fingerprints the serialized model. `fixture_sha256` also covers serialized inputs, the expected outputs and the fixture metadata.

## Run a Provider

Use the Python environment that matches the provider. Run each manifest with a separate output directory. The [Windows launcher](run_windows.py) preloads the relevant libraries and uses a separate worker process. It saves results incrementally in `results.jsonl` and reports the active fixture, phase and exit code if a worker terminates or stays on a case for more than 120 seconds. After a reported DirectML device loss it starts a fresh worker for the next fixture.

Resume by using the same command and output directory. The runner compares the fixture manifest, including models, inputs and expected outputs, and the runtime configuration with the recorded identity. A revised fixture or runtime configuration requires a fresh output directory. The probe preserves ordinary node fallback and prevents Python from replacing a failed session with a CPU-only session.

```powershell
$launcher = '../repro/run_windows.py'
foreach ($stage in 'base', 'precision', 'followup', 'remaining', 'nested', 'attributes') {
    & $python $launcher --source . --provider CPUExecutionProvider --fixtures "$cases/$stage" --output "$cases/cpu/$stage"
}
& $python '../repro/render_run.py' --run "$cases/cpu/base"
```

For `CUDAExecutionProvider`, pass `--cuda-dlls` and `--cudnn-dlls` with their Windows DLL directories. For `TensorrtExecutionProvider`, also pass `--tensorrt-dlls` with the directory containing `nvinfer_10.dll` and `nvinfer_plugin_10.dll`. The equivalent provider names for the other environments are `DmlExecutionProvider` and `OpenVINOExecutionProvider`. The runner checks the exact model opset against each installed ORT wheel before executing the fixtures.

## Verify TensorRT Partition Controls

Both inference runners enable TensorRT partition dumps in a fresh temporary directory for each case. The profile's executed kernel name identifies the dump, and the original node name, operator type and domain establish target attribution inside it. The JSON result records matched `tensorrt_partitions` and their digests. The original model's output comparison continues to determine numerical validity. [Replay and method](../audit/TENSORRT_COVERAGE.md#partition-aware-replay)

Use the NVIDIA Python environment and the `base` manifest for opset 20, 22 or 28. Set `$cudaDlls`, `$cudnnDlls` and `$tensorrtDlls` to the corresponding Windows DLL directories. The script compares numerical outputs and matches the named original operator in the partition whose kernel actually ran. [Measured controls](../audit/TENSORRT_COVERAGE.md#executed-partition-controls)

```powershell
& $python '../repro/tensorrt_controls.py' --source . --fixtures "$cases/base" `
    --output "$cases/tensorrt-controls.json" --cuda-dlls $cudaDlls --cudnn-dlls $cudnnDlls --tensorrt-dlls $tensorrtDlls
```

## Verify the Shared Numerical Controls

Both runners evaluate compatible Microsoft cases using independent NumPy calculations and standard operator decompositions evaluated by ONNX ReferenceEvaluator. For older manifests, the typed runner supplies the expected result for a supported signature when the manifest has no reference. Use a fresh result directory when upgrading the runner so its updated reference and result identities are recorded. [Microsoft validation replay](../audit/MICROSOFT_VALIDATION.md)

Regenerate the manifests to use the current Microsoft output shape declarations. The runner applies calibrated absolute thresholds only to matching single-node Microsoft operators at the listed output dtypes. [Shape and tolerance replay](../audit/MICROSOFT_TOLERANCES.md)

The [shared controls](../audit/REFERENCE_CONTROLS.md) reuse `Add` and the six Microsoft fixtures selected in the TensorRT control script. Prepare a manifest from the base fixtures, then pass it to the ordinary provider launcher. The command below uses CPU. Use the corresponding provider environment and DLL arguments for CUDA, DirectML or OpenVINO. Use the partition control above for TensorRT attribution.

```powershell
& $python '../repro/prepare_reference_controls.py' --source . --fixtures "$cases/base" --output "$cases/controls"
& $python '../repro/run_windows.py' --source . --provider CPUExecutionProvider --fixtures "$cases/controls" --output "$cases/control-cpu"
```
